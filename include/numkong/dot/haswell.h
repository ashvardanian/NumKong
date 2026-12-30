/**
 *  @file include/numkong/dot/haswell.h
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief SIMD-accelerated dot products for Haswell.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_haswell_instructions Key AVX2/FMA Dot Product Instructions
 *
 *  @verbatim
 *  Intrinsic           Instruction                Haswell    Genoa
 *  _mm256_fmadd_ps/pd  VFMADD (YMM, YMM, YMM)     5cy @ p01  4cy @ p01
 *  _mm256_mul_ps/pd    VMULPS/PD (YMM, YMM, YMM)  5cy @ p01  3cy @ p01
 *  _mm256_add_ps/pd    VADDPS/PD (YMM, YMM, YMM)  3cy @ p01  3cy @ p23
 *  _mm256_cvtph_ps     VCVTPH2PS (YMM, XMM)       5cy @ p01  4cy @ p12+p23
 *  _mm256_cvtps_pd     VCVTPS2PD (YMM, XMM)       2cy @ p01  4cy @ p12+p23
 *  @endverbatim
 *
 *  For small numeric types — F16, BF16, E4M3, E5M2 — we use F32 accumulators. For F32 dot products,
 *  upcasting to F64 and downcasting back is faster than stable summation algorithms. For F64 we use
 *  the Ogita-Rump-Oishi 2005 Dot2 algorithm for compensated accumulation via TwoSum/TwoProd. For
 *  F32 complex dot products, upcasting to F64 absorbs the deferred sign-flip error. BF16c and F16c
 *  use the same deferred sign-flip with F32 accumulators.
 *
 *  @section dot_haswell_stateful Stateful Streaming Logic
 *
 *  To build memory-optimal tiled algorithms, this file defines following structures and
 *  force-inlined @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_state_f64x4 with Dot2 stable dot-products,
 *  - nk_dot_state_f32x4 with double-precision numerics,
 *  - nk_dot_state_through_f32 for 16-, 8-, and 6-bit float inputs with single-precision numerics,
 *  - nk_dot_state_through_i32 for 8-bit signed and unsigned integer inputs,
 *  - nk_dot_i4x32 for 4-bit signed integer products,
 *  - nk_dot_u4x32 for 4-bit unsigned integer products.
 *
 *  @code{.c}
 *  nk_dot_state_through_i32_haswell_t_ state_first, state_second, state_third, state_fourth;
 *  nk_b128_vec_t query_i8x16, target_first_i8x16, target_second_i8x16, target_third_i8x16, target_fourth_i8x16,
 *  nk_dot_init_through_i32_haswell_(&state_first);
 *  nk_dot_init_through_i32_haswell_(&state_second);
 *  nk_dot_init_through_i32_haswell_(&state_third);
 *  nk_dot_init_through_i32_haswell_(&state_fourth);
 *  for (nk_size_t index = 0; index + 16 <= depth; index += 16) {
 *      query_i8x16.xmm = _mm_loadu_si128(query_ptr + index);
 *      target_first_i8x16.xmm = _mm_loadu_si128(target_first_ptr + index);
 *      target_second_i8x16.xmm = _mm_loadu_si128(target_second_ptr + index);
 *      target_third_i8x16.xmm = _mm_loadu_si128(target_third_ptr + index);
 *      target_fourth_i8x16.xmm = _mm_loadu_si128(target_fourth_ptr + index);
 *      nk_dot_update_i8x16_haswell(&state_first, query_i8x16, target_first_i8x16, index, 16);
 *      nk_dot_update_i8x16_haswell(&state_second, query_i8x16, target_second_i8x16, index, 16);
 *      nk_dot_update_i8x16_haswell(&state_third, query_i8x16, target_third_i8x16, index, 16);
 *      nk_dot_update_i8x16_haswell(&state_fourth, query_i8x16, target_fourth_i8x16, index, 16);
 *  }
 *  nk_b128_vec_t results_i32x4;
 *  nk_dot_finalize_through_i32_haswell_(&state_first, &state_second, &state_third, &state_fourth,
 *      depth, &results_i32x4);
 *  @endcode
 *
 *  Not every numeric type has dedicated dot-product SIMD circuitry on each ISA. Smaller float types
 *  like f16, bf16, e4m3, e5m2, e2m3, and e3m2 on Haswell use ISA-specific upcasting to f32 combined
 *  with native FMA instructions, sharing the @c nk_dot_update_through_f32 accumulation logic:
 *
 *  @code{.c}
 *  nk_dot_state_through_f32_haswell_t_ state_first, state_second, state_third, state_fourth;
 *  nk_b256_vec_t query_f32x8, target_first_f32x8, target_second_f32x8, target_third_f32x8, target_fourth_f32x8;
 *  nk_dot_init_through_f32_haswell_(&state_first);
 *  nk_dot_init_through_f32_haswell_(&state_second);
 *  nk_dot_init_through_f32_haswell_(&state_third);
 *  nk_dot_init_through_f32_haswell_(&state_fourth);
 *  for (nk_size_t index = 0; index + 8 <= depth; index += 8) {
 *      query_f32x8.ymm_ps = nk_e4m3x8_to_f32x8_haswell_(_mm_loadl_epi64(query_ptr + index));
 *      target_first_f32x8.ymm_ps = nk_e4m3x8_to_f32x8_haswell_(_mm_loadl_epi64(target_first_ptr + index));
 *      target_second_f32x8.ymm_ps = nk_e4m3x8_to_f32x8_haswell_(_mm_loadl_epi64(target_second_ptr + index));
 *      target_third_f32x8.ymm_ps = nk_e4m3x8_to_f32x8_haswell_(_mm_loadl_epi64(target_third_ptr + index));
 *      target_fourth_f32x8.ymm_ps = nk_e4m3x8_to_f32x8_haswell_(_mm_loadl_epi64(target_fourth_ptr + index));
 *      nk_dot_update_through_f32_haswell_(&state_first, query_f32x8, target_first_f32x8, index, 8);
 *      nk_dot_update_through_f32_haswell_(&state_second, query_f32x8, target_second_f32x8, index, 8);
 *      nk_dot_update_through_f32_haswell_(&state_third, query_f32x8, target_third_f32x8, index, 8);
 *      nk_dot_update_through_f32_haswell_(&state_fourth, query_f32x8, target_fourth_f32x8, index, 8);
 *  }
 *  nk_b128_vec_t results_f32x4;
 *  nk_dot_finalize_through_f32_haswell_(&state_first, &state_second, &state_third, &state_fourth,
 *      depth, &results_f32x4);
 *  @endcode
 */
#ifndef NUMKONG_DOT_HASWELL_H
#define NUMKONG_DOT_HASWELL_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/types.h"          // `nk_u8_t`
#include "numkong/dot/serial.h"     // `nk_dot_f16c_serial_`
#include "numkong/reduce/haswell.h" // `nk_reduce_add_f32x8_haswell_`
#include "numkong/cast/haswell.h" // `nk_f32x8_to_bf16x8_haswell_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "popcnt")
#endif

/**
 *  @brief Compensated horizontal sum of 4 f64 lanes via TwoSum tree reduction.
 *  @sa nk_reduce_sum_f64_serial_ for the serial equivalent
 */
NUMKONG_INLINE nk_f64_t nk_dot_stable_sum_f64x4_haswell_(__m256d sum_f64x4, __m256d compensation_f64x4) {
    // Zero NaN compensation lanes, which overflow leaves beside infinite sums
    compensation_f64x4 = _mm256_and_pd(compensation_f64x4,
                                       _mm256_cmp_pd(compensation_f64x4, compensation_f64x4, _CMP_ORD_Q));
    // Stage 0: TwoSum merge of sum + compensation (4-wide, parallel)
    __m256d tentative_sum_f64x4 = _mm256_add_pd(sum_f64x4, compensation_f64x4);
    __m256d virtual_addend_f64x4 = _mm256_sub_pd(tentative_sum_f64x4, sum_f64x4);
    __m256d rounding_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(sum_f64x4, _mm256_sub_pd(tentative_sum_f64x4, virtual_addend_f64x4)),
        _mm256_sub_pd(compensation_f64x4, virtual_addend_f64x4));

    // Stage 1: TwoSum halving 4→2
    __m128d lower_sum_f64x2 = _mm256_castpd256_pd128(tentative_sum_f64x4);
    __m128d upper_sum_f64x2 = _mm256_extractf128_pd(tentative_sum_f64x4, 1);
    __m128d tentative_sum_f64x2 = _mm_add_pd(lower_sum_f64x2, upper_sum_f64x2);
    __m128d virtual_addend_f64x2 = _mm_sub_pd(tentative_sum_f64x2, lower_sum_f64x2);
    __m128d rounding_error_f64x2 = _mm_add_pd(
        _mm_sub_pd(lower_sum_f64x2, _mm_sub_pd(tentative_sum_f64x2, virtual_addend_f64x2)),
        _mm_sub_pd(upper_sum_f64x2, virtual_addend_f64x2));
    // Accumulate errors: stage 0 errors (halved) + stage 1 rounding error
    __m128d lower_error_f64x2 = _mm256_castpd256_pd128(rounding_error_f64x4);
    __m128d upper_error_f64x2 = _mm256_extractf128_pd(rounding_error_f64x4, 1);
    __m128d accumulated_error_f64x2 = _mm_add_pd(_mm_add_pd(lower_error_f64x2, upper_error_f64x2),
                                                 rounding_error_f64x2);

    // Stage 2: Scalar TwoSum 2→1
    nk_f64_t lower_sum = _mm_cvtsd_f64(tentative_sum_f64x2);
    nk_f64_t upper_sum = _mm_cvtsd_f64(_mm_unpackhi_pd(tentative_sum_f64x2, tentative_sum_f64x2));
    nk_f64_t lower_error = _mm_cvtsd_f64(accumulated_error_f64x2);
    nk_f64_t upper_error = _mm_cvtsd_f64(_mm_unpackhi_pd(accumulated_error_f64x2, accumulated_error_f64x2));
    nk_f64_t tentative_sum = lower_sum + upper_sum;
    nk_f64_t virtual_addend = tentative_sum - lower_sum;
    nk_f64_t rounding_error = (lower_sum - (tentative_sum - virtual_addend)) + (upper_sum - virtual_addend);
    return nk_f64_compensated_sum_(tentative_sum, lower_error + upper_error + rounding_error);
}

/** Dot2 step, sum += a × b, mirroring @c nk_dot2_f64_serial_: TwoProd through FMA, then TwoSum. */
NUMKONG_INLINE void nk_dot2_f64x4_haswell_(__m256d *sum_f64x4, __m256d *compensation_f64x4, __m256d a_f64x4,
                                           __m256d b_f64x4) {
    __m256d product_f64x4 = _mm256_mul_pd(a_f64x4, b_f64x4);
    __m256d product_error_f64x4 = _mm256_fmsub_pd(a_f64x4, b_f64x4, product_f64x4);
    __m256d tentative_sum_f64x4 = _mm256_add_pd(*sum_f64x4, product_f64x4);
    __m256d virtual_addend_f64x4 = _mm256_sub_pd(tentative_sum_f64x4, *sum_f64x4);
    __m256d sum_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(*sum_f64x4, _mm256_sub_pd(tentative_sum_f64x4, virtual_addend_f64x4)),
        _mm256_sub_pd(product_f64x4, virtual_addend_f64x4));
    *sum_f64x4 = tentative_sum_f64x4;
    *compensation_f64x4 = _mm256_add_pd(*compensation_f64x4, _mm256_add_pd(sum_error_f64x4, product_error_f64x4));
}

#pragma region F32 and F64 Floats

/** Dot product of F32 vectors, widened to and accumulated in F64. */
NUMKONG_INLINE void nk_dot_f32_through_f64_haswell_(nk_f32_t const *a_scalars, nk_f32_t const *b_scalars,
                                                    nk_size_t count_scalars, nk_f64_t *result) {
    __m256d sum_f64x4 = _mm256_setzero_pd();
    nk_size_t idx_scalars = 0;
    for (; idx_scalars + 4 <= count_scalars; idx_scalars += 4) {
        __m128 a_f32x4 = _mm_loadu_ps(a_scalars + idx_scalars);
        __m128 b_f32x4 = _mm_loadu_ps(b_scalars + idx_scalars);
        __m256d a_f64x4 = _mm256_cvtps_pd(a_f32x4);
        __m256d b_f64x4 = _mm256_cvtps_pd(b_f32x4);
        sum_f64x4 = _mm256_fmadd_pd(a_f64x4, b_f64x4, sum_f64x4);
    }
    nk_f64_t sum = nk_reduce_add_f64x4_haswell_(sum_f64x4);
    for (; idx_scalars < count_scalars; ++idx_scalars) sum += (nk_f64_t)a_scalars[idx_scalars] * b_scalars[idx_scalars];
    *result = sum;
}

/**
 *  @brief Running state for 256-bit dot accumulation over f64 scalars on Haswell.
 *
 *  Uses the Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated dot product.
 */
typedef struct nk_dot_state_f64x4_haswell_t {
    __m256d sum_f64x4;
    __m256d compensation_f64x4; // Error accumulator for Dot2
} nk_dot_state_f64x4_haswell_t;

NUMKONG_INLINE void nk_dot_init_f64x4_haswell(nk_dot_state_f64x4_haswell_t *state) {
    state->sum_f64x4 = _mm256_setzero_pd();
    state->compensation_f64x4 = _mm256_setzero_pd();
}

NUMKONG_INLINE void nk_dot_update_f64x4_haswell(nk_dot_state_f64x4_haswell_t *state, nk_b256_vec_t a, nk_b256_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m256d sum_f64x4 = state->sum_f64x4;
    __m256d compensation_f64x4 = state->compensation_f64x4;
    __m256d a_f64x4 = a.ymm_pd;
    __m256d b_f64x4 = b.ymm_pd;

    // TwoProd: h = a * b, r = fma(a, b, -h) captures the rounding error
    __m256d product_f64x4 = _mm256_mul_pd(a_f64x4, b_f64x4);
    __m256d product_error_f64x4 = _mm256_fmsub_pd(a_f64x4, b_f64x4, product_f64x4);

    // TwoSum: (t, q) = TwoSum(sum, h) where t = sum + h rounded, q = error
    __m256d tentative_sum_f64x4 = _mm256_add_pd(sum_f64x4, product_f64x4);
    __m256d virtual_addend_f64x4 = _mm256_sub_pd(tentative_sum_f64x4, sum_f64x4);
    __m256d sum_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(sum_f64x4, _mm256_sub_pd(tentative_sum_f64x4, virtual_addend_f64x4)),
        _mm256_sub_pd(product_f64x4, virtual_addend_f64x4));

    // Update: sum = t, compensation += q + r
    state->sum_f64x4 = tentative_sum_f64x4;
    state->compensation_f64x4 = _mm256_add_pd(compensation_f64x4, _mm256_add_pd(sum_error_f64x4, product_error_f64x4));
}

NUMKONG_INLINE void nk_dot_finalize_f64x4_haswell(                                            //
    nk_dot_state_f64x4_haswell_t const *state_a, nk_dot_state_f64x4_haswell_t const *state_b, //
    nk_dot_state_f64x4_haswell_t const *state_c, nk_dot_state_f64x4_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    // Compensated horizontal reduction preserving Dot2 error tracking per state
    result->f64s[0] = nk_dot_stable_sum_f64x4_haswell_(state_a->sum_f64x4, state_a->compensation_f64x4);
    result->f64s[1] = nk_dot_stable_sum_f64x4_haswell_(state_b->sum_f64x4, state_b->compensation_f64x4);
    result->f64s[2] = nk_dot_stable_sum_f64x4_haswell_(state_c->sum_f64x4, state_c->compensation_f64x4);
    result->f64s[3] = nk_dot_stable_sum_f64x4_haswell_(state_d->sum_f64x4, state_d->compensation_f64x4);
}

typedef struct nk_dot_state_f32x4_haswell_t {
    __m256d sum_f64x4;
} nk_dot_state_f32x4_haswell_t;

NUMKONG_INLINE void nk_dot_init_f32x4_haswell(nk_dot_state_f32x4_haswell_t *state) {
    state->sum_f64x4 = _mm256_setzero_pd();
}

NUMKONG_INLINE void nk_dot_update_f32x4_haswell(nk_dot_state_f32x4_haswell_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Upcast 4 f32s to f64s for high-precision accumulation
    __m256d a_f64x4 = _mm256_cvtps_pd(_mm_castsi128_ps(a.xmm));
    __m256d b_f64x4 = _mm256_cvtps_pd(_mm_castsi128_ps(b.xmm));
    // FMA accumulation in f64
    state->sum_f64x4 = _mm256_fmadd_pd(a_f64x4, b_f64x4, state->sum_f64x4);
}

NUMKONG_INLINE void nk_dot_finalize_f32x4_haswell(                                            //
    nk_dot_state_f32x4_haswell_t const *state_a, nk_dot_state_f32x4_haswell_t const *state_b, //
    nk_dot_state_f32x4_haswell_t const *state_c, nk_dot_state_f32x4_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    // Horizontal reduction: 4 f64s → 1 f64 for each state
    __m256d sum_a_f64x4 = state_a->sum_f64x4;
    __m256d sum_b_f64x4 = state_b->sum_f64x4;
    __m256d sum_c_f64x4 = state_c->sum_f64x4;
    __m256d sum_d_f64x4 = state_d->sum_f64x4;

    // 4 → 2: add high 128-bit lane to low lane
    __m128d sum_a_f64x2 = _mm_add_pd(_mm256_castpd256_pd128(sum_a_f64x4), _mm256_extractf128_pd(sum_a_f64x4, 1));
    __m128d sum_b_f64x2 = _mm_add_pd(_mm256_castpd256_pd128(sum_b_f64x4), _mm256_extractf128_pd(sum_b_f64x4, 1));
    __m128d sum_c_f64x2 = _mm_add_pd(_mm256_castpd256_pd128(sum_c_f64x4), _mm256_extractf128_pd(sum_c_f64x4, 1));
    __m128d sum_d_f64x2 = _mm_add_pd(_mm256_castpd256_pd128(sum_d_f64x4), _mm256_extractf128_pd(sum_d_f64x4, 1));

    // 2 → 1: horizontal add
    __m128d sum_ab_f64x2 = _mm_hadd_pd(sum_a_f64x2, sum_b_f64x2); // [sum_a, sum_b]
    __m128d sum_cd_f64x2 = _mm_hadd_pd(sum_c_f64x2, sum_d_f64x2); // [sum_c, sum_d]

    // Combine into __m256d and convert to f32
    __m256d sum_abcd_f64x4 = _mm256_set_m128d(sum_cd_f64x2, sum_ab_f64x2);
    result->ymm_pd = sum_abcd_f64x4;
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

/** Dot product of BF16 vectors, widened to and accumulated in F32. */
NUMKONG_INLINE void nk_dot_bf16_through_f32_haswell_(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                                     nk_size_t count_scalars, nk_f32_t *result) {
    __m256i a_bf16_i16x16, b_bf16_i16x16;
    __m256 sum_f32x8 = _mm256_setzero_ps();
    __m256i mask_high_u32x8 = _mm256_set1_epi32((int)0xFFFF0000);
nk_dot_bf16_haswell_cycle:
    if (count_scalars < 16) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b16x16_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b16x16_haswell_(b_scalars, &b_vec, count_scalars);
        a_bf16_i16x16 = a_vec.ymm;
        b_bf16_i16x16 = b_vec.ymm;
        count_scalars = 0;
    }
    else {
        a_bf16_i16x16 = _mm256_loadu_si256((__m256i const *)a_scalars);
        b_bf16_i16x16 = _mm256_loadu_si256((__m256i const *)b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }
    __m256 a_even_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(a_bf16_i16x16, 16));
    __m256 b_even_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(b_bf16_i16x16, 16));
    sum_f32x8 = _mm256_fmadd_ps(a_even_f32x8, b_even_f32x8, sum_f32x8);
    __m256 a_odd_f32x8 = _mm256_castsi256_ps(_mm256_and_si256(a_bf16_i16x16, mask_high_u32x8));
    __m256 b_odd_f32x8 = _mm256_castsi256_ps(_mm256_and_si256(b_bf16_i16x16, mask_high_u32x8));
    sum_f32x8 = _mm256_fmadd_ps(a_odd_f32x8, b_odd_f32x8, sum_f32x8);
    if (count_scalars) goto nk_dot_bf16_haswell_cycle;
    *result = (nk_f32_t)nk_reduce_add_f32x8_haswell_(sum_f32x8);
}

/** Dot product of F16 vectors, widened to and accumulated in F32. */
NUMKONG_INLINE void nk_dot_f16_through_f32_haswell_(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars,
                                                    nk_size_t count_scalars, nk_f32_t *result) {
    __m256 a_f32x8, b_f32x8;
    __m256 sum_f32x8 = _mm256_setzero_ps();
nk_dot_f16_haswell_cycle:
    if (count_scalars < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_f16x8_to_f32x8_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_f16x8_to_f32x8_haswell_(b_scalars, &b_vec, count_scalars);
        a_f32x8 = a_vec.ymm_ps;
        b_f32x8 = b_vec.ymm_ps;
        count_scalars = 0;
    }
    else {
        a_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)a_scalars));
        b_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)b_scalars));
        count_scalars -= 8, a_scalars += 8, b_scalars += 8;
    }
    sum_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, sum_f32x8);
    if (count_scalars) goto nk_dot_f16_haswell_cycle;
    *result = (nk_f32_t)nk_reduce_add_f32x8_haswell_(sum_f32x8);
}

/**
 *  @brief Internal helper state for dot-products of low-precision types, where 32-bit
 *      accumulation is enough.
 *  @sa nk_dot_state_bf16x16_haswell_t
 */
typedef struct nk_dot_state_through_f32_haswell_t_ {
    __m256 sum_f32x8;
} nk_dot_state_through_f32_haswell_t_;

/**
 *  @brief Initializes 32-bit accumulators for low-precision dot-products.
 *  @sa nk_dot_init_bf16x16_haswell
 */
NUMKONG_INLINE void nk_dot_init_through_f32_haswell_(nk_dot_state_through_f32_haswell_t_ *state) {
    state->sum_f32x8 = _mm256_setzero_ps();
}

/**
 *  @brief Fuses 32-bit multiplication and accumulation for low-precision dot-products.
 *  @sa nk_dot_update_bf16x16_haswell, nk_dot_update_e4m3x32_haswell_,
 *      nk_dot_update_e5m2x32_haswell_
 */
NUMKONG_INLINE void nk_dot_update_through_f32_haswell_(nk_dot_state_through_f32_haswell_t_ *state, nk_b256_vec_t a,
                                                       nk_b256_vec_t b, nk_size_t depth_offset,
                                                       nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->sum_f32x8 = _mm256_fmadd_ps(a.ymm_ps, b.ymm_ps, state->sum_f32x8);
}

/** Loads 8 E5M2 codes as F16, whose high byte each code matches, for a pack to store. */
NUMKONG_INLINE void nk_load_e5m2x8_to_f16x8_haswell_(void const *src, nk_b128_vec_t *dst) {
    dst->xmm = _mm_unpacklo_epi8(_mm_setzero_si128(), _mm_loadl_epi64((__m128i const *)src));
}

NUMKONG_INLINE void nk_partial_load_e5m2x8_to_f16x8_haswell_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_haswell_(src, &codes_vec, n);
    dst->xmm = _mm_unpacklo_epi8(_mm_setzero_si128(), codes_vec.xmm);
}

/** Loads 8 E5M2 codes as F32, through the same F16 bit pattern. */
NUMKONG_INLINE void nk_load_e5m2x8_to_f32x8_haswell_(void const *src, nk_b256_vec_t *dst) {
    nk_b128_vec_t codes_vec;
    nk_load_e5m2x8_to_f16x8_haswell_(src, &codes_vec);
    dst->ymm_ps = _mm256_cvtph_ps(codes_vec.xmm);
}

/** E5M2 byte-batched update: consumes 32 raw E5M2 bytes per call and widens inline. Two independent
 *  FMA chains (each 2-deep) merge into the single __m256 state accumulator. */
NUMKONG_INLINE void nk_dot_update_e5m2x32_haswell_(nk_dot_state_through_f32_haswell_t_ *state, nk_b256_vec_t a_bytes,
                                                   nk_b256_vec_t b_bytes, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m128i const zero_u8x16 = _mm_setzero_si128();
    __m128i a_low_u8x16 = _mm256_castsi256_si128(a_bytes.ymm);
    __m128i a_high_u8x16 = _mm256_extracti128_si256(a_bytes.ymm, 1);
    __m128i b_low_u8x16 = _mm256_castsi256_si128(b_bytes.ymm);
    __m128i b_high_u8x16 = _mm256_extracti128_si256(b_bytes.ymm, 1);
    __m128i a_first_f16x8 = _mm_unpacklo_epi8(zero_u8x16, a_low_u8x16);
    __m128i a_second_f16x8 = _mm_unpackhi_epi8(zero_u8x16, a_low_u8x16);
    __m128i a_third_f16x8 = _mm_unpacklo_epi8(zero_u8x16, a_high_u8x16);
    __m128i a_fourth_f16x8 = _mm_unpackhi_epi8(zero_u8x16, a_high_u8x16);
    __m128i b_first_f16x8 = _mm_unpacklo_epi8(zero_u8x16, b_low_u8x16);
    __m128i b_second_f16x8 = _mm_unpackhi_epi8(zero_u8x16, b_low_u8x16);
    __m128i b_third_f16x8 = _mm_unpacklo_epi8(zero_u8x16, b_high_u8x16);
    __m128i b_fourth_f16x8 = _mm_unpackhi_epi8(zero_u8x16, b_high_u8x16);
    __m256 a_first_f32x8 = _mm256_cvtph_ps(a_first_f16x8);
    __m256 a_second_f32x8 = _mm256_cvtph_ps(a_second_f16x8);
    __m256 a_third_f32x8 = _mm256_cvtph_ps(a_third_f16x8);
    __m256 a_fourth_f32x8 = _mm256_cvtph_ps(a_fourth_f16x8);
    __m256 b_first_f32x8 = _mm256_cvtph_ps(b_first_f16x8);
    __m256 b_second_f32x8 = _mm256_cvtph_ps(b_second_f16x8);
    __m256 b_third_f32x8 = _mm256_cvtph_ps(b_third_f16x8);
    __m256 b_fourth_f32x8 = _mm256_cvtph_ps(b_fourth_f16x8);
    __m256 first_chain_f32x8 = _mm256_mul_ps(a_first_f32x8, b_first_f32x8);
    __m256 second_chain_f32x8 = _mm256_mul_ps(a_second_f32x8, b_second_f32x8);
    first_chain_f32x8 = _mm256_fmadd_ps(a_third_f32x8, b_third_f32x8, first_chain_f32x8);
    second_chain_f32x8 = _mm256_fmadd_ps(a_fourth_f32x8, b_fourth_f32x8, second_chain_f32x8);
    state->sum_f32x8 = _mm256_add_ps(state->sum_f32x8, _mm256_add_ps(first_chain_f32x8, second_chain_f32x8));
}

/** E4M3 byte-batched update: consumes 32 raw E4M3 bytes per call. Widens through the Giesen cast
 *  helper. Two independent FMA chains merge into the single state accumulator. */
NUMKONG_INLINE void nk_dot_update_e4m3x32_haswell_(nk_dot_state_through_f32_haswell_t_ *state, nk_b256_vec_t a_bytes,
                                                   nk_b256_vec_t b_bytes, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m128i a_low_u8x16 = _mm256_castsi256_si128(a_bytes.ymm);
    __m128i a_high_u8x16 = _mm256_extracti128_si256(a_bytes.ymm, 1);
    __m128i b_low_u8x16 = _mm256_castsi256_si128(b_bytes.ymm);
    __m128i b_high_u8x16 = _mm256_extracti128_si256(b_bytes.ymm, 1);
    __m256 a_first_f32x8 = nk_e4m3x8_to_f32x8_haswell_(a_low_u8x16);
    __m256 a_second_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_unpackhi_epi64(a_low_u8x16, a_low_u8x16));
    __m256 a_third_f32x8 = nk_e4m3x8_to_f32x8_haswell_(a_high_u8x16);
    __m256 a_fourth_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_unpackhi_epi64(a_high_u8x16, a_high_u8x16));
    __m256 b_first_f32x8 = nk_e4m3x8_to_f32x8_haswell_(b_low_u8x16);
    __m256 b_second_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_unpackhi_epi64(b_low_u8x16, b_low_u8x16));
    __m256 b_third_f32x8 = nk_e4m3x8_to_f32x8_haswell_(b_high_u8x16);
    __m256 b_fourth_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_unpackhi_epi64(b_high_u8x16, b_high_u8x16));
    __m256 first_chain_f32x8 = _mm256_mul_ps(a_first_f32x8, b_first_f32x8);
    __m256 second_chain_f32x8 = _mm256_mul_ps(a_second_f32x8, b_second_f32x8);
    first_chain_f32x8 = _mm256_fmadd_ps(a_third_f32x8, b_third_f32x8, first_chain_f32x8);
    second_chain_f32x8 = _mm256_fmadd_ps(a_fourth_f32x8, b_fourth_f32x8, second_chain_f32x8);
    state->sum_f32x8 = _mm256_add_ps(state->sum_f32x8, _mm256_add_ps(first_chain_f32x8, second_chain_f32x8));
}

/**
 *  @brief Finalizes 4x low-precision dot-products placing them into 4x consecutive 32-bit slots.
 *  @sa nk_dot_finalize_bf16x16_haswell
 *
 *  The goal of this kernel is simple - compute 4x horizontal reductions, each involving 8x
 *  floats. The lack of vectorized horizontal instruction implies many consecutive shuffles
 *  producing a tree-like reduction. This kernel allows combining some of those operations between
 *  different dot products.
 */
NUMKONG_INLINE void nk_dot_finalize_through_f32_haswell_(                                                   //
    nk_dot_state_through_f32_haswell_t_ const *state_a, nk_dot_state_through_f32_haswell_t_ const *state_b, //
    nk_dot_state_through_f32_haswell_t_ const *state_c, nk_dot_state_through_f32_haswell_t_ const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);

    __m256 const sum_a_f32x8 = state_a->sum_f32x8, sum_b_f32x8 = state_b->sum_f32x8, sum_c_f32x8 = state_c->sum_f32x8,
                 sum_d_f32x8 = state_d->sum_f32x8;

    // ILP-optimized 4-way horizontal reduction for f32 in AVX2
    __m128 sum_a_f32x4 = _mm_add_ps(_mm256_castps256_ps128(sum_a_f32x8), _mm256_extractf128_ps(sum_a_f32x8, 1));
    __m128 sum_b_f32x4 = _mm_add_ps(_mm256_castps256_ps128(sum_b_f32x8), _mm256_extractf128_ps(sum_b_f32x8, 1));
    __m128 sum_c_f32x4 = _mm_add_ps(_mm256_castps256_ps128(sum_c_f32x8), _mm256_extractf128_ps(sum_c_f32x8, 1));
    __m128 sum_d_f32x4 = _mm_add_ps(_mm256_castps256_ps128(sum_d_f32x8), _mm256_extractf128_ps(sum_d_f32x8, 1));
    __m128 transpose_ab_low_f32x4 = _mm_unpacklo_ps(sum_a_f32x4, sum_b_f32x4);
    __m128 transpose_cd_low_f32x4 = _mm_unpacklo_ps(sum_c_f32x4, sum_d_f32x4);
    __m128 transpose_ab_high_f32x4 = _mm_unpackhi_ps(sum_a_f32x4, sum_b_f32x4);
    __m128 transpose_cd_high_f32x4 = _mm_unpackhi_ps(sum_c_f32x4, sum_d_f32x4);
    __m128 sum_lane0_f32x4 = _mm_movelh_ps(transpose_ab_low_f32x4, transpose_cd_low_f32x4);
    __m128 sum_lane1_f32x4 = _mm_movehl_ps(transpose_cd_low_f32x4, transpose_ab_low_f32x4);
    __m128 sum_lane2_f32x4 = _mm_movelh_ps(transpose_ab_high_f32x4, transpose_cd_high_f32x4);
    __m128 sum_lane3_f32x4 = _mm_movehl_ps(transpose_cd_high_f32x4, transpose_ab_high_f32x4);
    __m128 final_sum_f32x4 = _mm_add_ps(_mm_add_ps(sum_lane0_f32x4, sum_lane1_f32x4),
                                        _mm_add_ps(sum_lane2_f32x4, sum_lane3_f32x4));
    result->xmm = _mm_castps_si128(final_sum_f32x4);
}

/**
 *  @brief Running state for 256-bit dot accumulation over bf16 scalars on Haswell.
 *  @note Processes 16 bf16 per tile step via unpack(zero, bf16) → 2×8 f32 FMA.
 */
typedef struct nk_dot_state_through_f32_haswell_t_ nk_dot_state_bf16x16_haswell_t;

NUMKONG_INLINE void nk_dot_init_bf16x16_haswell(nk_dot_state_bf16x16_haswell_t *state) {
    nk_dot_init_through_f32_haswell_(state);
}

NUMKONG_INLINE void nk_dot_update_bf16x16_haswell(nk_dot_state_bf16x16_haswell_t *state, nk_b256_vec_t a,
                                                  nk_b256_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m256i mask_high_u32x8 = _mm256_set1_epi32((int)0xFFFF0000);
    __m256 a_even_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(a.ymm, 16));
    __m256 b_even_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(b.ymm, 16));
    state->sum_f32x8 = _mm256_fmadd_ps(a_even_f32x8, b_even_f32x8, state->sum_f32x8);
    __m256 a_odd_f32x8 = _mm256_castsi256_ps(_mm256_and_si256(a.ymm, mask_high_u32x8));
    __m256 b_odd_f32x8 = _mm256_castsi256_ps(_mm256_and_si256(b.ymm, mask_high_u32x8));
    state->sum_f32x8 = _mm256_fmadd_ps(a_odd_f32x8, b_odd_f32x8, state->sum_f32x8);
}

NUMKONG_INLINE void nk_dot_finalize_bf16x16_haswell(                                              //
    nk_dot_state_bf16x16_haswell_t const *state_a, nk_dot_state_bf16x16_haswell_t const *state_b, //
    nk_dot_state_bf16x16_haswell_t const *state_c, nk_dot_state_bf16x16_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_f32_haswell_(state_a, state_b, state_c, state_d, total_dimensions, result);
}

/** Integer LUT batch state for e2m3 dot-products on Haswell (AVX2). Uses VPMADDUBSW (u8 × i8 → i16)
 *  + VPMADDWD (i16 → i32) instead of Sierra's VPDPBUSD. */
typedef struct nk_dot_state_e2m3x32_haswell_t {
    __m256i sum_i32x8;
} nk_dot_state_e2m3x32_haswell_t;

NUMKONG_INLINE void nk_dot_init_e2m3x32_haswell(nk_dot_state_e2m3x32_haswell_t *state) {
    state->sum_i32x8 = _mm256_setzero_si256();
}

NUMKONG_INLINE void nk_dot_update_e2m3x32_haswell(nk_dot_state_e2m3x32_haswell_t *state, nk_b256_vec_t a,
                                                  nk_b256_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m256i const lut_low_u8x32 = _mm256_set_epi8(                 //
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, //
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    __m256i const lut_high_u8x32 = _mm256_set_epi8(                        //
        120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32, //
        120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const magnitude_mask_u8x32 = _mm256_set1_epi8(0x1F);
    __m256i const half_select_u8x32 = _mm256_set1_epi8(0x10);
    __m256i const sign_mask_u8x32 = _mm256_set1_epi8(0x20);
    __m256i const ones_i16x16 = _mm256_set1_epi16(1);

    __m256i a_e2m3_u8x32 = a.ymm;
    __m256i b_e2m3_u8x32 = b.ymm;

    // Extract 5-bit magnitude, split into low 4 bits and bit 4
    __m256i a_magnitude_u8x32 = _mm256_and_si256(a_e2m3_u8x32, magnitude_mask_u8x32);
    __m256i b_magnitude_u8x32 = _mm256_and_si256(b_e2m3_u8x32, magnitude_mask_u8x32);
    __m256i a_shuffle_index_u8x32 = _mm256_and_si256(a_magnitude_u8x32, nibble_mask_u8x32);
    __m256i b_shuffle_index_u8x32 = _mm256_and_si256(b_magnitude_u8x32, nibble_mask_u8x32);
    __m256i a_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(a_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);
    __m256i b_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(b_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);

    // Dual VPSHUFB + blend
    __m256i a_unsigned_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_u8x32, a_shuffle_index_u8x32),
                                                  _mm256_shuffle_epi8(lut_high_u8x32, a_shuffle_index_u8x32),
                                                  a_high_select_u8x32);
    __m256i b_unsigned_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_u8x32, b_shuffle_index_u8x32),
                                                  _mm256_shuffle_epi8(lut_high_u8x32, b_shuffle_index_u8x32),
                                                  b_high_select_u8x32);

    // Combined sign + conditional negate
    __m256i sign_combined_u8x32 = _mm256_and_si256(_mm256_xor_si256(a_e2m3_u8x32, b_e2m3_u8x32), sign_mask_u8x32);
    __m256i negate_mask_u8x32 = _mm256_cmpeq_epi8(sign_combined_u8x32, sign_mask_u8x32);
    __m256i b_negated_u8x32 = _mm256_sub_epi8(_mm256_setzero_si256(), b_unsigned_u8x32);
    __m256i b_signed_i8x32 = _mm256_blendv_epi8(b_unsigned_u8x32, b_negated_u8x32, negate_mask_u8x32);

    // VPMADDUBSW + VPMADDWD: u8 × i8 → i16 → i32
    __m256i products_i16x16 = _mm256_maddubs_epi16(a_unsigned_u8x32, b_signed_i8x32);
    __m256i products_i32x8 = _mm256_madd_epi16(products_i16x16, ones_i16x16);
    state->sum_i32x8 = _mm256_add_epi32(state->sum_i32x8, products_i32x8);
}

NUMKONG_INLINE void nk_dot_finalize_e2m3x32_haswell(                                              //
    nk_dot_state_e2m3x32_haswell_t const *state_a, nk_dot_state_e2m3x32_haswell_t const *state_b, //
    nk_dot_state_e2m3x32_haswell_t const *state_c, nk_dot_state_e2m3x32_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *results) {
    nk_unused_(total_dimensions);

    // ILP-optimized 4-way horizontal reduction: i32x8 → scalar i32, then → f32 with ÷ 256
    __m128i sum_a_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_a->sum_i32x8),
                                        _mm256_extracti128_si256(state_a->sum_i32x8, 1));
    __m128i sum_b_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_b->sum_i32x8),
                                        _mm256_extracti128_si256(state_b->sum_i32x8, 1));
    __m128i sum_c_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_c->sum_i32x8),
                                        _mm256_extracti128_si256(state_c->sum_i32x8, 1));
    __m128i sum_d_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_d->sum_i32x8),
                                        _mm256_extracti128_si256(state_d->sum_i32x8, 1));

    // Transpose for SIMD reduction
    __m128i transpose_ab_low_i32x4 = _mm_unpacklo_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_low_i32x4 = _mm_unpacklo_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i transpose_ab_high_i32x4 = _mm_unpackhi_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_high_i32x4 = _mm_unpackhi_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i lane0_i32x4 = _mm_unpacklo_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i lane1_i32x4 = _mm_unpackhi_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i lane2_i32x4 = _mm_unpacklo_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i lane3_i32x4 = _mm_unpackhi_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i sum_i32x4 = _mm_add_epi32(_mm_add_epi32(lane0_i32x4, lane1_i32x4), _mm_add_epi32(lane2_i32x4, lane3_i32x4));

    // Convert i32 → f32 and scale by 1/256
    __m128 sum_f32x4 = _mm_mul_ps(_mm_cvtepi32_ps(sum_i32x4), _mm_set1_ps(1.0f / 256.0f));
    results->xmm = _mm_castps_si128(sum_f32x4);
}

/** Integer LUT batch state for e2m1 dot-products on Haswell (AVX2), 64 nibbles per update. */
typedef struct nk_dot_state_e2m1x64_haswell_t {
    __m256i sum_i32x8;
} nk_dot_state_e2m1x64_haswell_t;

NUMKONG_INLINE void nk_dot_init_e2m1x64_haswell(nk_dot_state_e2m1x64_haswell_t *state) {
    state->sum_i32x8 = _mm256_setzero_si256();
}

/** Looks up twice every E2M1 value by its full nibble, sign bit included. VPMADDUBSW wants u8 × i8,
 *  so the sign of @p a moves onto @p b; products ≤ 144 keep pairs in i16. */
NUMKONG_INLINE void nk_dot_update_e2m1x64_haswell(nk_dot_state_e2m1x64_haswell_t *state, nk_b256_vec_t a,
                                                  nk_b256_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m256i const lut_i8x32 = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, //
                                               0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i a_low_i8x32 = _mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(a.ymm, nibble_mask_u8x32));
    __m256i a_high_i8x32 = _mm256_shuffle_epi8(lut_i8x32,
                                               _mm256_and_si256(_mm256_srli_epi16(a.ymm, 4), nibble_mask_u8x32));
    __m256i b_low_i8x32 = _mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(b.ymm, nibble_mask_u8x32));
    __m256i b_high_i8x32 = _mm256_shuffle_epi8(lut_i8x32,
                                               _mm256_and_si256(_mm256_srli_epi16(b.ymm, 4), nibble_mask_u8x32));
    __m256i low_i16x16 = _mm256_maddubs_epi16(_mm256_abs_epi8(a_low_i8x32), _mm256_sign_epi8(b_low_i8x32, a_low_i8x32));
    __m256i high_i16x16 = _mm256_maddubs_epi16(_mm256_abs_epi8(a_high_i8x32),
                                               _mm256_sign_epi8(b_high_i8x32, a_high_i8x32));
    __m256i products_i32x8 = _mm256_madd_epi16(_mm256_add_epi16(low_i16x16, high_i16x16), _mm256_set1_epi16(1));
    state->sum_i32x8 = _mm256_add_epi32(state->sum_i32x8, products_i32x8);
}

NUMKONG_INLINE void nk_dot_finalize_e2m1x64_haswell(                                              //
    nk_dot_state_e2m1x64_haswell_t const *state_a, nk_dot_state_e2m1x64_haswell_t const *state_b, //
    nk_dot_state_e2m1x64_haswell_t const *state_c, nk_dot_state_e2m1x64_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *results) {
    nk_unused_(total_dimensions);
    __m128i sum_a_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_a->sum_i32x8),
                                        _mm256_extracti128_si256(state_a->sum_i32x8, 1));
    __m128i sum_b_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_b->sum_i32x8),
                                        _mm256_extracti128_si256(state_b->sum_i32x8, 1));
    __m128i sum_c_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_c->sum_i32x8),
                                        _mm256_extracti128_si256(state_c->sum_i32x8, 1));
    __m128i sum_d_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_d->sum_i32x8),
                                        _mm256_extracti128_si256(state_d->sum_i32x8, 1));
    __m128i transpose_ab_low_i32x4 = _mm_unpacklo_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_low_i32x4 = _mm_unpacklo_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i transpose_ab_high_i32x4 = _mm_unpackhi_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_high_i32x4 = _mm_unpackhi_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i lane0_i32x4 = _mm_unpacklo_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i lane1_i32x4 = _mm_unpackhi_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i lane2_i32x4 = _mm_unpacklo_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i lane3_i32x4 = _mm_unpackhi_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i sum_i32x4 = _mm_add_epi32(_mm_add_epi32(lane0_i32x4, lane1_i32x4), _mm_add_epi32(lane2_i32x4, lane3_i32x4));
    // Doubled operands make every product 4× too large
    results->xmm = _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(sum_i32x4), _mm_set1_ps(0.25f)));
}

#pragma endregion F16 and BF16 Floats

#pragma region I8 and U8 Integers

/**
 *  @brief Internal helper state for dot-products of integer types, where 32-bit
 *      accumulation is enough.
 *  @sa nk_dot_state_i8x16_haswell_t, nk_dot_state_u8x16_haswell_t
 */
typedef struct nk_dot_state_through_i32_haswell_t_ {
    __m256i sum_i32x8;
} nk_dot_state_through_i32_haswell_t_;

/**
 *  @brief Initializes 32-bit accumulators for integer dot-products.
 *  @sa nk_dot_update_i8x16_haswell, nk_dot_update_u8x16_haswell
 */
NUMKONG_INLINE void nk_dot_init_through_i32_haswell_(nk_dot_state_through_i32_haswell_t_ *state) {
    state->sum_i32x8 = _mm256_setzero_si256();
}

/**
 *  @brief Finalizes 4x integer dot-products placing them into 4x consecutive 32-bit slots.
 *  @sa nk_dot_update_i8x16_haswell, nk_dot_update_u8x16_haswell
 */
NUMKONG_INLINE void nk_dot_finalize_through_i32_haswell_(                                                   //
    nk_dot_state_through_i32_haswell_t_ const *state_a, nk_dot_state_through_i32_haswell_t_ const *state_b, //
    nk_dot_state_through_i32_haswell_t_ const *state_c, nk_dot_state_through_i32_haswell_t_ const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // ILP-optimized 4-way horizontal reduction for i32 in AVX2
    // 8 → 4 for all 4 states
    __m128i sum_a_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_a->sum_i32x8),
                                        _mm256_extracti128_si256(state_a->sum_i32x8, 1));
    __m128i sum_b_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_b->sum_i32x8),
                                        _mm256_extracti128_si256(state_b->sum_i32x8, 1));
    __m128i sum_c_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_c->sum_i32x8),
                                        _mm256_extracti128_si256(state_c->sum_i32x8, 1));
    __m128i sum_d_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_d->sum_i32x8),
                                        _mm256_extracti128_si256(state_d->sum_i32x8, 1));
    // Transpose 4×4 matrix
    __m128i transpose_ab_low_i32x4 = _mm_unpacklo_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_low_i32x4 = _mm_unpacklo_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i transpose_ab_high_i32x4 = _mm_unpackhi_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_high_i32x4 = _mm_unpackhi_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i sum_lane0_i32x4 = _mm_unpacklo_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i sum_lane1_i32x4 = _mm_unpackhi_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i sum_lane2_i32x4 = _mm_unpacklo_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i sum_lane3_i32x4 = _mm_unpackhi_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    // Vertical sum and store as i32
    __m128i sum_i32x4 = _mm_add_epi32(_mm_add_epi32(sum_lane0_i32x4, sum_lane1_i32x4),
                                      _mm_add_epi32(sum_lane2_i32x4, sum_lane3_i32x4));
    result->xmm = sum_i32x4;
}

/**
 *  @brief Running state for 128-bit dot accumulation over i8 scalars on Haswell.
 *  @note Alias of nk_dot_state_through_i32_haswell_t_
 */
typedef struct nk_dot_state_through_i32_haswell_t_ nk_dot_state_i8x16_haswell_t;

NUMKONG_INLINE void nk_dot_init_i8x16_haswell(nk_dot_state_i8x16_haswell_t *state) {
    nk_dot_init_through_i32_haswell_(state);
}

NUMKONG_INLINE void nk_dot_update_i8x16_haswell(nk_dot_state_i8x16_haswell_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m256i a_i16x16 = _mm256_cvtepi8_epi16(a.xmm);
    __m256i b_i16x16 = _mm256_cvtepi8_epi16(b.xmm);
    state->sum_i32x8 = _mm256_add_epi32(state->sum_i32x8, _mm256_madd_epi16(a_i16x16, b_i16x16));
}

NUMKONG_INLINE void nk_dot_finalize_i8x16_haswell(                                            //
    nk_dot_state_i8x16_haswell_t const *state_a, nk_dot_state_i8x16_haswell_t const *state_b, //
    nk_dot_state_i8x16_haswell_t const *state_c, nk_dot_state_i8x16_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_i32_haswell_(state_a, state_b, state_c, state_d, total_dimensions, result);
}

/**
 *  @brief Running state for 128-bit dot accumulation over u8 scalars on Haswell.
 *  @note Alias of nk_dot_state_through_i32_haswell_t_
 */
typedef struct nk_dot_state_through_i32_haswell_t_ nk_dot_state_u8x16_haswell_t;

NUMKONG_INLINE void nk_dot_init_u8x16_haswell(nk_dot_state_u8x16_haswell_t *state) {
    nk_dot_init_through_i32_haswell_(state);
}

NUMKONG_INLINE void nk_dot_update_u8x16_haswell(nk_dot_state_u8x16_haswell_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m256i a_i16x16 = _mm256_cvtepu8_epi16(a.xmm);
    __m256i b_i16x16 = _mm256_cvtepu8_epi16(b.xmm);
    state->sum_i32x8 = _mm256_add_epi32(state->sum_i32x8, _mm256_madd_epi16(a_i16x16, b_i16x16));
}

NUMKONG_INLINE void nk_dot_finalize_u8x16_haswell(                                            //
    nk_dot_state_u8x16_haswell_t const *state_a, nk_dot_state_u8x16_haswell_t const *state_b, //
    nk_dot_state_u8x16_haswell_t const *state_c, nk_dot_state_u8x16_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_i32_haswell_(state_a, state_b, state_c, state_d, total_dimensions, result);
}

/**
 *  @brief Running state for 32-nibble dot accumulation over i4 scalars on Haswell.
 *  @note Alias of nk_dot_state_through_i32_haswell_t_
 */
typedef struct nk_dot_state_through_i32_haswell_t_ nk_dot_state_i4x32_haswell_t;

NUMKONG_INLINE void nk_dot_init_i4x32_haswell(nk_dot_state_i4x32_haswell_t *state) {
    nk_dot_init_through_i32_haswell_(state);
}

NUMKONG_INLINE void nk_dot_update_i4x32_haswell(nk_dot_state_i4x32_haswell_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m256i a_i16x16 = _mm256_cvtepi8_epi16(a.xmm);
    __m256i b_i16x16 = _mm256_cvtepi8_epi16(b.xmm);
    __m256i a_low_i16x16 = _mm256_srai_epi16(_mm256_slli_epi16(a_i16x16, 12), 12);
    __m256i b_low_i16x16 = _mm256_srai_epi16(_mm256_slli_epi16(b_i16x16, 12), 12);
    __m256i a_high_i16x16 = _mm256_srai_epi16(a_i16x16, 4);
    __m256i b_high_i16x16 = _mm256_srai_epi16(b_i16x16, 4);
    state->sum_i32x8 = _mm256_add_epi32(state->sum_i32x8, _mm256_madd_epi16(a_low_i16x16, b_low_i16x16));
    state->sum_i32x8 = _mm256_add_epi32(state->sum_i32x8, _mm256_madd_epi16(a_high_i16x16, b_high_i16x16));
}

NUMKONG_INLINE void nk_dot_finalize_i4x32_haswell(                                            //
    nk_dot_state_i4x32_haswell_t const *state_a, nk_dot_state_i4x32_haswell_t const *state_b, //
    nk_dot_state_i4x32_haswell_t const *state_c, nk_dot_state_i4x32_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_i32_haswell_(state_a, state_b, state_c, state_d, total_dimensions, result);
}

/** State for batched u4 dot products on Haswell. Processes 32 nibbles (16 bytes) per update
 *  iteration for optimal ILP. */
typedef struct nk_dot_state_u4x32_haswell_t {
    __m256i product_sum_i32x8;
} nk_dot_state_u4x32_haswell_t;

NUMKONG_INLINE void nk_dot_init_u4x32_haswell(nk_dot_state_u4x32_haswell_t *state) {
    state->product_sum_i32x8 = _mm256_setzero_si256();
}

NUMKONG_INLINE void nk_dot_update_u4x32_haswell(nk_dot_state_u4x32_haswell_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    // Process 32 nibbles (16 bytes) from the full 128-bit vector
    // No algebraic transformation needed for unsigned values
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);

    __m128i const nibble_mask_u8x16 = _mm_set1_epi8(0x0F);

    __m128i a_u4x32 = a.xmm;
    __m128i b_u4x32 = b.xmm;

    // Extract low and high nibbles
    __m128i a_low_u8x16 = _mm_and_si128(a_u4x32, nibble_mask_u8x16);
    __m128i a_high_u8x16 = _mm_and_si128(_mm_srli_epi16(a_u4x32, 4), nibble_mask_u8x16);
    __m128i b_low_u8x16 = _mm_and_si128(b_u4x32, nibble_mask_u8x16);
    __m128i b_high_u8x16 = _mm_and_si128(_mm_srli_epi16(b_u4x32, 4), nibble_mask_u8x16);

    // Widen u8 to i16
    __m256i a_low_i16x16 = _mm256_cvtepu8_epi16(a_low_u8x16);
    __m256i a_high_i16x16 = _mm256_cvtepu8_epi16(a_high_u8x16);
    __m256i b_low_i16x16 = _mm256_cvtepu8_epi16(b_low_u8x16);
    __m256i b_high_i16x16 = _mm256_cvtepu8_epi16(b_high_u8x16);

    // Multiply and accumulate
    state->product_sum_i32x8 = _mm256_add_epi32(state->product_sum_i32x8,
                                                _mm256_madd_epi16(a_low_i16x16, b_low_i16x16));
    state->product_sum_i32x8 = _mm256_add_epi32(state->product_sum_i32x8,
                                                _mm256_madd_epi16(a_high_i16x16, b_high_i16x16));
}

NUMKONG_INLINE void nk_dot_finalize_u4x32_haswell(                                            //
    nk_dot_state_u4x32_haswell_t const *state_a, nk_dot_state_u4x32_haswell_t const *state_b, //
    nk_dot_state_u4x32_haswell_t const *state_c, nk_dot_state_u4x32_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);

    // 4-way ILP-optimized reduction (no algebraic correction needed for unsigned)
    // Reduce main products from ymm (i32x8) to xmm (i32x4)
    __m128i product_a_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_a->product_sum_i32x8),
                                            _mm256_extracti128_si256(state_a->product_sum_i32x8, 1));
    __m128i product_b_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_b->product_sum_i32x8),
                                            _mm256_extracti128_si256(state_b->product_sum_i32x8, 1));
    __m128i product_c_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_c->product_sum_i32x8),
                                            _mm256_extracti128_si256(state_c->product_sum_i32x8, 1));
    __m128i product_d_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(state_d->product_sum_i32x8),
                                            _mm256_extracti128_si256(state_d->product_sum_i32x8, 1));

    // 4-way transpose to get [a,b,c,d] in lanes
    __m128i transpose_ab_low_i32x4 = _mm_unpacklo_epi32(product_a_i32x4, product_b_i32x4);
    __m128i transpose_cd_low_i32x4 = _mm_unpacklo_epi32(product_c_i32x4, product_d_i32x4);
    __m128i transpose_ab_high_i32x4 = _mm_unpackhi_epi32(product_a_i32x4, product_b_i32x4);
    __m128i transpose_cd_high_i32x4 = _mm_unpackhi_epi32(product_c_i32x4, product_d_i32x4);
    __m128i product_lane0_i32x4 = _mm_unpacklo_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i product_lane1_i32x4 = _mm_unpackhi_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i product_lane2_i32x4 = _mm_unpacklo_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i product_lane3_i32x4 = _mm_unpackhi_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);

    // Sum product lanes
    result->xmm = _mm_add_epi32(_mm_add_epi32(product_lane0_i32x4, product_lane1_i32x4),
                                _mm_add_epi32(product_lane2_i32x4, product_lane3_i32x4));
}

/** E3M2 values times sixteen as signed halfwords, magnitudes up to 448: the low byte through dual
 *  VPSHUFB, the high byte through a compare. */
NUMKONG_INLINE void nk_e3m2x32_to_i16x16x2_haswell_(__m256i codes_u8x32, __m256i *low_i16x16, __m256i *high_i16x16) {
    __m256i const lut_first_u8x32 = _mm256_set_epi8( //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0, 28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __m256i const lut_second_u8x32 = _mm256_set_epi8(                                                             //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32, //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32);
    __m256i magnitude_u8x32 = _mm256_and_si256(codes_u8x32, _mm256_set1_epi8(0x1F));
    // Bit 4 of the magnitude moves to the top of its byte, where VPBLENDVB reads it
    __m256i low_byte_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_first_u8x32, magnitude_u8x32),
                                                _mm256_shuffle_epi8(lut_second_u8x32, magnitude_u8x32),
                                                _mm256_slli_epi16(magnitude_u8x32, 3));
    __m256i high_byte_u8x32 = _mm256_and_si256(_mm256_cmpgt_epi8(magnitude_u8x32, _mm256_set1_epi8(27)),
                                               _mm256_set1_epi8(1));
    __m256i sign_mask_u8x32 = _mm256_set1_epi8(0x20);
    __m256i negate_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(codes_u8x32, sign_mask_u8x32), sign_mask_u8x32);
    __m256i negate_low_i16x16 = _mm256_unpacklo_epi8(negate_u8x32, negate_u8x32);
    __m256i negate_high_i16x16 = _mm256_unpackhi_epi8(negate_u8x32, negate_u8x32);
    __m256i magnitude_low_i16x16 = _mm256_unpacklo_epi8(low_byte_u8x32, high_byte_u8x32);
    __m256i magnitude_high_i16x16 = _mm256_unpackhi_epi8(low_byte_u8x32, high_byte_u8x32);
    *low_i16x16 = _mm256_sub_epi16(_mm256_xor_si256(magnitude_low_i16x16, negate_low_i16x16), negate_low_i16x16);
    *high_i16x16 = _mm256_sub_epi16(_mm256_xor_si256(magnitude_high_i16x16, negate_high_i16x16), negate_high_i16x16);
}

/** Loads 32 E3M2 codes as the signed halfwords @c nk_dot_update_e3m2x32_haswell multiplies, in
 *  memory order: unpacking interleaves within 128-bit lanes, so the middle quadwords swap first. */
NUMKONG_INLINE void nk_load_e3m2x32_to_i16x32_haswell_(void const *src, nk_b512_vec_t *dst) {
    __m256i const codes_u8x32 = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i const *)src), 0xD8);
    nk_e3m2x32_to_i16x16x2_haswell_(codes_u8x32, &dst->ymms[0], &dst->ymms[1]);
}

NUMKONG_INLINE void nk_partial_load_e3m2x32_to_i16x32_haswell_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    nk_b256_vec_t codes_vec;
    nk_partial_load_b8x32_haswell_(src, &codes_vec, n);
    nk_e3m2x32_to_i16x16x2_haswell_(_mm256_permute4x64_epi64(codes_vec.ymm, 0xD8), &dst->ymms[0], &dst->ymms[1]);
}

/**
 *  @brief Running state for 32-value dot accumulation over decoded e3m2 scalars on Haswell.
 *  @note Alias of nk_dot_state_through_i32_haswell_t_
 */
typedef struct nk_dot_state_through_i32_haswell_t_ nk_dot_state_e3m2x32_haswell_t;

NUMKONG_INLINE void nk_dot_init_e3m2x32_haswell(nk_dot_state_e3m2x32_haswell_t *state) {
    nk_dot_init_through_i32_haswell_(state);
}

NUMKONG_INLINE void nk_dot_update_e3m2x32_haswell(nk_dot_state_e3m2x32_haswell_t *state, nk_b512_vec_t a,
                                                  nk_b512_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m256i sum_i32x8 = _mm256_add_epi32(state->sum_i32x8, _mm256_madd_epi16(a.ymms[0], b.ymms[0]));
    state->sum_i32x8 = _mm256_add_epi32(sum_i32x8, _mm256_madd_epi16(a.ymms[1], b.ymms[1]));
}

NUMKONG_INLINE void nk_dot_finalize_e3m2x32_haswell(                                              //
    nk_dot_state_e3m2x32_haswell_t const *state_a, nk_dot_state_e3m2x32_haswell_t const *state_b, //
    nk_dot_state_e3m2x32_haswell_t const *state_c, nk_dot_state_e3m2x32_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_i32_haswell_(state_a, state_b, state_c, state_d, total_dimensions, result);
    __m128 sum_f32x4 = _mm_mul_ps(_mm_cvtepi32_ps(result->xmm), _mm_set1_ps(1.0f / 256.0f));
    result->xmm = _mm_castps_si128(sum_f32x4);
}

#pragma endregion I8 and U8 Integers

#pragma region Binary

typedef struct nk_dot_state_u1x128_haswell_t {
    nk_u32_t dot_count;
} nk_dot_state_u1x128_haswell_t;

NUMKONG_INLINE void nk_dot_init_u1x128_haswell(nk_dot_state_u1x128_haswell_t *state) { state->dot_count = 0; }

NUMKONG_INLINE void nk_dot_update_u1x128_haswell(nk_dot_state_u1x128_haswell_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->dot_count += (nk_u32_t)_mm_popcnt_u64(a.u64s[0] & b.u64s[0]);
    state->dot_count += (nk_u32_t)_mm_popcnt_u64(a.u64s[1] & b.u64s[1]);
}

NUMKONG_INLINE void nk_dot_finalize_u1x128_haswell( //
    nk_dot_state_u1x128_haswell_t const *state_a, nk_dot_state_u1x128_haswell_t const *state_b,
    nk_dot_state_u1x128_haswell_t const *state_c, nk_dot_state_u1x128_haswell_t const *state_d,
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // One register, as four word stores read back as a vector stall on store forwarding
    result->xmm = _mm_setr_epi32((nk_i32_t)state_a->dot_count, (nk_i32_t)state_b->dot_count,
                                 (nk_i32_t)state_c->dot_count, (nk_i32_t)state_d->dot_count);
}

#pragma endregion Binary

#pragma region Block Scaled Floats

/** Widens 8 UE4M3 scales to F32 of value × 2⁻⁸ through F16C, exactly, 0x7F staying NaN. */
NUMKONG_INLINE __m256 nk_ue4m3x8_to_f32x8_shifted_haswell_(__m128i scales_u8x8) {
    __m128i const codes_u8x16 = _mm_and_si128(scales_u8x8, _mm_set1_epi8(0x7F));
    // The NaN code 0x7F becomes 0xFF, which shifts into the F16 NaN 0x7F80
    __m128i const marked_u8x16 = _mm_or_si128(codes_u8x16, _mm_cmpeq_epi8(codes_u8x16, _mm_set1_epi8(0x7F)));
    return _mm256_cvtph_ps(_mm_slli_epi16(_mm_cvtepu8_epi16(marked_u8x16), 7));
}

/** 128 NVFP4 values as doubled signed bytes, two 64-value halves with even elements in @c low_i8x32
 *  and odd ones in @c high_i8x32, and eight scales times 2⁻⁸. */
typedef struct nk_dot_operand_nvfp4x128_haswell_t {
    __m256i low_i8x32[2], high_i8x32[2];
    __m256 scales_f32x8;
} nk_dot_operand_nvfp4x128_haswell_t;

/** Block partials times their scale products, relative to both tensor scales, times 2⁻¹⁴. */
typedef struct nk_dot_state_nvfp4x128_haswell_t {
    __m256 sum_f32x8;
} nk_dot_state_nvfp4x128_haswell_t;

/** Lifts 64 code bytes and 8 scale bytes into the operand both loaders fill. */
NUMKONG_INLINE void nk_nvfp4x128_to_operand_haswell_(__m256i leading_u8x32, __m256i trailing_u8x32, __m128i scales_u8x8,
                                                     nk_dot_operand_nvfp4x128_haswell_t *destination) {
    __m256i const lut_i8x32 = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, //
                                               0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    destination->low_i8x32[0] = _mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(leading_u8x32, nibble_mask_u8x32));
    destination->low_i8x32[1] = _mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(trailing_u8x32, nibble_mask_u8x32));
    destination->high_i8x32[0] = _mm256_shuffle_epi8(
        lut_i8x32, _mm256_and_si256(_mm256_srli_epi16(leading_u8x32, 4), nibble_mask_u8x32));
    destination->high_i8x32[1] = _mm256_shuffle_epi8(
        lut_i8x32, _mm256_and_si256(_mm256_srli_epi16(trailing_u8x32, 4), nibble_mask_u8x32));
    destination->scales_f32x8 = nk_ue4m3x8_to_f32x8_shifted_haswell_(scales_u8x8);
}

NUMKONG_INLINE void nk_load_nvfp4x128_haswell_(nk_nvfp4_cref_t source,
                                               nk_dot_operand_nvfp4x128_haswell_t *destination) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    nk_nvfp4x128_to_operand_haswell_(_mm256_loadu_si256((__m256i const *)codes),
                                     _mm256_loadu_si256((__m256i const *)(codes + 32)),
                                     _mm_loadl_epi64((__m128i const *)source.scales), destination);
}

/** The first @p dimensions of a step, a multiple of 16; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_nvfp4x128_haswell_(nk_nvfp4_cref_t source,
                                                       nk_dot_operand_nvfp4x128_haswell_t *destination,
                                                       nk_size_t dimensions) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    nk_size_t const code_bytes = dimensions / 2;
    nk_b256_vec_t leading_vec, trailing_vec;
    nk_b64_vec_t scales_vec;
    nk_partial_load_b8x32_haswell_(codes, &leading_vec, code_bytes < 32 ? code_bytes : 32);
    nk_partial_load_b8x32_haswell_(codes + 32, &trailing_vec, code_bytes > 32 ? code_bytes - 32 : 0);
    nk_partial_load_b8x8_haswell_(source.scales, &scales_vec, dimensions / 16);
    nk_nvfp4x128_to_operand_haswell_(leading_vec.ymm, trailing_vec.ymm, _mm_cvtsi64_si128((long long)scales_vec.u64),
                                     destination);
}

NUMKONG_INLINE void nk_dot_init_nvfp4x128_haswell(nk_dot_state_nvfp4x128_haswell_t *state) {
    state->sum_f32x8 = _mm256_setzero_ps();
}

/** Lane j of each half holds products of block j / 2; HADD leaves blocks [0, 1, 4, 5 | 2, 3, 6, 7],
 *  so the scale products follow that order. Doubled products pair up to 288, within VPMADDUBSW. */
NUMKONG_INLINE void nk_dot_update_nvfp4x128_haswell(nk_dot_state_nvfp4x128_haswell_t *state,
                                                    nk_dot_operand_nvfp4x128_haswell_t a,
                                                    nk_dot_operand_nvfp4x128_haswell_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    __m256i const ones_i16x16 = _mm256_set1_epi16(1);
    __m256i const leading_i16x16 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(a.low_i8x32[0]), _mm256_sign_epi8(b.low_i8x32[0], a.low_i8x32[0])),
        _mm256_maddubs_epi16(_mm256_abs_epi8(a.high_i8x32[0]), _mm256_sign_epi8(b.high_i8x32[0], a.high_i8x32[0])));
    __m256i const trailing_i16x16 = _mm256_add_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(a.low_i8x32[1]), _mm256_sign_epi8(b.low_i8x32[1], a.low_i8x32[1])),
        _mm256_maddubs_epi16(_mm256_abs_epi8(a.high_i8x32[1]), _mm256_sign_epi8(b.high_i8x32[1], a.high_i8x32[1])));
    __m256i const blocks_i32x8 = _mm256_hadd_epi32(_mm256_madd_epi16(leading_i16x16, ones_i16x16),
                                                   _mm256_madd_epi16(trailing_i16x16, ones_i16x16));
    __m256 const scales_f32x8 = _mm256_permutevar8x32_ps(_mm256_mul_ps(a.scales_f32x8, b.scales_f32x8),
                                                         _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
    state->sum_f32x8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(blocks_i32x8), scales_f32x8, state->sum_f32x8);
}

NUMKONG_INLINE void nk_dot_finalize_nvfp4x128_haswell(                                                //
    nk_dot_state_nvfp4x128_haswell_t const *state_a, nk_dot_state_nvfp4x128_haswell_t const *state_b, //
    nk_dot_state_nvfp4x128_haswell_t const *state_c, nk_dot_state_nvfp4x128_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    __m256 const ab_f32x8 = _mm256_hadd_ps(state_a->sum_f32x8, state_b->sum_f32x8);
    __m256 const cd_f32x8 = _mm256_hadd_ps(state_c->sum_f32x8, state_d->sum_f32x8);
    __m256 const abcd_f32x8 = _mm256_hadd_ps(ab_f32x8, cd_f32x8);
    __m128 const sums_f32x4 = _mm_add_ps(_mm256_castps256_ps128(abcd_f32x8), _mm256_extractf128_ps(abcd_f32x8, 1));
    // Doubled codes give 4, and scales held at 2⁻⁸ give 2⁻¹⁶: 2¹⁶ / 4
    result->xmm_ps = _mm_mul_ps(sums_f32x4, _mm_set1_ps(16384.0f));
}

/** Adds a step's squared differences to @p squares_f32x8: elements are doubled codes under block
 *  scales held at 2⁻⁸ and times @p a_factor or @p b_factor, so the sum is 2⁻¹⁴ of the squares.
 *  Blocks whose scaled scales match square their exact integer code differences times the scale
 *  squared; the rest subtract exact F32 elements once. The step sums apart from the total. */
NUMKONG_INLINE void nk_dot_update_differences_nvfp4x128_haswell(__m256 *squares_f32x8,
                                                                nk_dot_operand_nvfp4x128_haswell_t a,
                                                                nk_dot_operand_nvfp4x128_haswell_t b, nk_f32_t a_factor,
                                                                nk_f32_t b_factor) {
    __m256 const a_scales_f32x8 = _mm256_mul_ps(a.scales_f32x8, _mm256_set1_ps(a_factor));
    __m256 const b_scales_f32x8 = _mm256_mul_ps(b.scales_f32x8, _mm256_set1_ps(b_factor));
    __m256 const matched_f32x8 = _mm256_cmp_ps(a_scales_f32x8, b_scales_f32x8, _CMP_EQ_OQ);
    nk_u32_t const differing_bits = ~(nk_u32_t)_mm256_movemask_ps(matched_f32x8);
    __m256i const ones_i16x16 = _mm256_set1_epi16(1);
    __m256i code_squares_i32x8[2], low_i8x32, high_i8x32;
    low_i8x32 = _mm256_abs_epi8(_mm256_sub_epi8(a.low_i8x32[0], b.low_i8x32[0]));
    high_i8x32 = _mm256_abs_epi8(_mm256_sub_epi8(a.high_i8x32[0], b.high_i8x32[0]));
    code_squares_i32x8[0] = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(low_i8x32, low_i8x32), _mm256_maddubs_epi16(high_i8x32, high_i8x32)),
        ones_i16x16);
    low_i8x32 = _mm256_abs_epi8(_mm256_sub_epi8(a.low_i8x32[1], b.low_i8x32[1]));
    high_i8x32 = _mm256_abs_epi8(_mm256_sub_epi8(a.high_i8x32[1], b.high_i8x32[1]));
    code_squares_i32x8[1] = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(low_i8x32, low_i8x32), _mm256_maddubs_epi16(high_i8x32, high_i8x32)),
        ones_i16x16);
    // Pairwise adds leave blocks 0, 1, 4, 5 | 2, 3, 6, 7; the 64-bit permute restores block order
    __m256i const block_squares_i32x8 = _mm256_permute4x64_epi64(
        _mm256_hadd_epi32(code_squares_i32x8[0], code_squares_i32x8[1]), 0xD8);
    __m256 step_f32x8 = _mm256_and_ps(matched_f32x8, _mm256_mul_ps(_mm256_cvtepi32_ps(block_squares_i32x8),
                                                                   _mm256_mul_ps(a_scales_f32x8, a_scales_f32x8)));
    __m256 a_scale_f32x8, b_scale_f32x8, difference_f32x8;
    __m128i a_codes_i8x16, b_codes_i8x16;
    if (differing_bits & 0x01) {
        a_scale_f32x8 = _mm256_permutevar8x32_ps(a_scales_f32x8, _mm256_set1_epi32(0));
        b_scale_f32x8 = _mm256_permutevar8x32_ps(b_scales_f32x8, _mm256_set1_epi32(0));
        a_codes_i8x16 = _mm256_castsi256_si128(a.low_i8x32[0]), b_codes_i8x16 = _mm256_castsi256_si128(b.low_i8x32[0]);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
        a_codes_i8x16 = _mm256_castsi256_si128(a.high_i8x32[0]),
        b_codes_i8x16 = _mm256_castsi256_si128(b.high_i8x32[0]);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
    }
    if (differing_bits & 0x02) {
        a_scale_f32x8 = _mm256_permutevar8x32_ps(a_scales_f32x8, _mm256_set1_epi32(1));
        b_scale_f32x8 = _mm256_permutevar8x32_ps(b_scales_f32x8, _mm256_set1_epi32(1));
        a_codes_i8x16 = _mm_srli_si128(_mm256_castsi256_si128(a.low_i8x32[0]), 8),
        b_codes_i8x16 = _mm_srli_si128(_mm256_castsi256_si128(b.low_i8x32[0]), 8);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
        a_codes_i8x16 = _mm_srli_si128(_mm256_castsi256_si128(a.high_i8x32[0]), 8),
        b_codes_i8x16 = _mm_srli_si128(_mm256_castsi256_si128(b.high_i8x32[0]), 8);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
    }
    if (differing_bits & 0x04) {
        a_scale_f32x8 = _mm256_permutevar8x32_ps(a_scales_f32x8, _mm256_set1_epi32(2));
        b_scale_f32x8 = _mm256_permutevar8x32_ps(b_scales_f32x8, _mm256_set1_epi32(2));
        a_codes_i8x16 = _mm256_extracti128_si256(a.low_i8x32[0], 1),
        b_codes_i8x16 = _mm256_extracti128_si256(b.low_i8x32[0], 1);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
        a_codes_i8x16 = _mm256_extracti128_si256(a.high_i8x32[0], 1),
        b_codes_i8x16 = _mm256_extracti128_si256(b.high_i8x32[0], 1);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
    }
    if (differing_bits & 0x08) {
        a_scale_f32x8 = _mm256_permutevar8x32_ps(a_scales_f32x8, _mm256_set1_epi32(3));
        b_scale_f32x8 = _mm256_permutevar8x32_ps(b_scales_f32x8, _mm256_set1_epi32(3));
        a_codes_i8x16 = _mm_srli_si128(_mm256_extracti128_si256(a.low_i8x32[0], 1), 8),
        b_codes_i8x16 = _mm_srli_si128(_mm256_extracti128_si256(b.low_i8x32[0], 1), 8);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
        a_codes_i8x16 = _mm_srli_si128(_mm256_extracti128_si256(a.high_i8x32[0], 1), 8),
        b_codes_i8x16 = _mm_srli_si128(_mm256_extracti128_si256(b.high_i8x32[0], 1), 8);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
    }
    if (differing_bits & 0x10) {
        a_scale_f32x8 = _mm256_permutevar8x32_ps(a_scales_f32x8, _mm256_set1_epi32(4));
        b_scale_f32x8 = _mm256_permutevar8x32_ps(b_scales_f32x8, _mm256_set1_epi32(4));
        a_codes_i8x16 = _mm256_castsi256_si128(a.low_i8x32[1]), b_codes_i8x16 = _mm256_castsi256_si128(b.low_i8x32[1]);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
        a_codes_i8x16 = _mm256_castsi256_si128(a.high_i8x32[1]),
        b_codes_i8x16 = _mm256_castsi256_si128(b.high_i8x32[1]);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
    }
    if (differing_bits & 0x20) {
        a_scale_f32x8 = _mm256_permutevar8x32_ps(a_scales_f32x8, _mm256_set1_epi32(5));
        b_scale_f32x8 = _mm256_permutevar8x32_ps(b_scales_f32x8, _mm256_set1_epi32(5));
        a_codes_i8x16 = _mm_srli_si128(_mm256_castsi256_si128(a.low_i8x32[1]), 8),
        b_codes_i8x16 = _mm_srli_si128(_mm256_castsi256_si128(b.low_i8x32[1]), 8);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
        a_codes_i8x16 = _mm_srli_si128(_mm256_castsi256_si128(a.high_i8x32[1]), 8),
        b_codes_i8x16 = _mm_srli_si128(_mm256_castsi256_si128(b.high_i8x32[1]), 8);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
    }
    if (differing_bits & 0x40) {
        a_scale_f32x8 = _mm256_permutevar8x32_ps(a_scales_f32x8, _mm256_set1_epi32(6));
        b_scale_f32x8 = _mm256_permutevar8x32_ps(b_scales_f32x8, _mm256_set1_epi32(6));
        a_codes_i8x16 = _mm256_extracti128_si256(a.low_i8x32[1], 1),
        b_codes_i8x16 = _mm256_extracti128_si256(b.low_i8x32[1], 1);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
        a_codes_i8x16 = _mm256_extracti128_si256(a.high_i8x32[1], 1),
        b_codes_i8x16 = _mm256_extracti128_si256(b.high_i8x32[1], 1);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
    }
    if (differing_bits & 0x80) {
        a_scale_f32x8 = _mm256_permutevar8x32_ps(a_scales_f32x8, _mm256_set1_epi32(7));
        b_scale_f32x8 = _mm256_permutevar8x32_ps(b_scales_f32x8, _mm256_set1_epi32(7));
        a_codes_i8x16 = _mm_srli_si128(_mm256_extracti128_si256(a.low_i8x32[1], 1), 8),
        b_codes_i8x16 = _mm_srli_si128(_mm256_extracti128_si256(b.low_i8x32[1], 1), 8);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
        a_codes_i8x16 = _mm_srli_si128(_mm256_extracti128_si256(a.high_i8x32[1], 1), 8),
        b_codes_i8x16 = _mm_srli_si128(_mm256_extracti128_si256(b.high_i8x32[1], 1), 8);
        difference_f32x8 = _mm256_fnmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_codes_i8x16)), b_scale_f32x8,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a_codes_i8x16)), a_scale_f32x8));
        step_f32x8 = _mm256_fmadd_ps(difference_f32x8, difference_f32x8, step_f32x8);
    }
    *squares_f32x8 = _mm256_add_ps(*squares_f32x8, step_f32x8);
}

/** The operand of 128 values of 1 under unit scales, whose dot with a row sums the row. */
NUMKONG_INLINE void nk_nvfp4x128_ones_haswell_(nk_dot_operand_nvfp4x128_haswell_t *destination) {
    __m256i const twos_i8x32 = _mm256_set1_epi8(2);
    destination->low_i8x32[0] = destination->low_i8x32[1] = twos_i8x32;
    destination->high_i8x32[0] = destination->high_i8x32[1] = twos_i8x32;
    destination->scales_f32x8 = _mm256_set1_ps(0x1p-8f);
}

/** Lane i is two to the power of lane i of @p exponents_i32x4, each in [−126, 127]. */
NUMKONG_INLINE __m128 nk_f32x4_powers_of_two_haswell_(__m128i exponents_i32x4) {
    return _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(exponents_i32x4, _mm_set1_epi32(127)), 23));
}

/** Squared norms as mantissas times four to the power of @p halves_i32x4, clamped to [−63, 63]:
 *  normal norms take mantissas in [1, 4), and zeros, NaNs and infinities stay themselves. */
NUMKONG_INLINE __m128 nk_f32x4_split_squares_haswell_(__m128 squares_f32x4, __m128i *halves_i32x4) {
    __m128i const biased_i32x4 = _mm_and_si128(_mm_srli_epi32(_mm_castps_si128(squares_f32x4), 23),
                                               _mm_set1_epi32(0xFF));
    __m128i const exponents_i32x4 = _mm_srai_epi32(_mm_sub_epi32(biased_i32x4, _mm_set1_epi32(127)), 1);
    *halves_i32x4 = _mm_max_epi32(_mm_min_epi32(exponents_i32x4, _mm_set1_epi32(63)), _mm_set1_epi32(-63));
    return _mm_mul_ps(squares_f32x4, nk_f32x4_powers_of_two_haswell_(
                                         _mm_sub_epi32(_mm_setzero_si128(), _mm_slli_epi32(*halves_i32x4, 1))));
}

/*  Finishers of four relative sums, as on NEON: lane i's dot is values[i] · mantissa ·
 *  2^(row_exponent + column_exponents[i]), and its squared norms are row_norm · 4^row_exponent and
 *  column_norms[i] · 4^column_exponents[i]. */

/** Dot products in three power-of-two steps, so only subnormal results round twice; the norms go
 *  unused. */
NUMKONG_INLINE void nk_dot_f32x4_from_relative_haswell_(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t row_exponent,
                                                        nk_i32_t const *column_exponents, nk_f32_t row_norm,
                                                        nk_f32_t const *column_norms) {
    nk_unused_(row_norm), nk_unused_(column_norms);
    __m128i const lowest_i32x4 = _mm_set1_epi32(-126), highest_i32x4 = _mm_set1_epi32(127);
    __m128i exponents_i32x4 = _mm_add_epi32(_mm_loadu_si128((__m128i const *)column_exponents),
                                            _mm_set1_epi32(row_exponent));
    exponents_i32x4 = _mm_max_epi32(_mm_min_epi32(exponents_i32x4, _mm_set1_epi32(381)), _mm_set1_epi32(-378));
    __m128 values_f32x4 = _mm_mul_ps(values->xmm_ps, _mm_set1_ps(mantissa));
    __m128i part_i32x4 = _mm_max_epi32(_mm_min_epi32(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values_f32x4 = _mm_mul_ps(values_f32x4, nk_f32x4_powers_of_two_haswell_(part_i32x4));
    exponents_i32x4 = _mm_sub_epi32(exponents_i32x4, part_i32x4);
    part_i32x4 = _mm_max_epi32(_mm_min_epi32(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values_f32x4 = _mm_mul_ps(values_f32x4, nk_f32x4_powers_of_two_haswell_(part_i32x4));
    exponents_i32x4 = _mm_sub_epi32(exponents_i32x4, part_i32x4);
    part_i32x4 = _mm_max_epi32(_mm_min_epi32(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values->xmm_ps = _mm_mul_ps(values_f32x4, nk_f32x4_powers_of_two_haswell_(part_i32x4));
}

/** Angular distances, where the exponents cancel: 0 for two zero vectors, else 1 for a zero dot,
 *  else max(0, 1 − cosine); NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_relative_haswell_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                            nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                            nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    __m128 const zeros_f32x4 = _mm_setzero_ps(), ones_f32x4 = _mm_set1_ps(1);
    __m128 const row_norms_f32x4 = _mm_set1_ps(row_norm), column_norms_f32x4 = _mm_loadu_ps(column_norms);
    __m128i row_halves_i32x4, column_halves_i32x4;
    __m128 const row_mantissas_f32x4 = nk_f32x4_split_squares_haswell_(row_norms_f32x4, &row_halves_i32x4);
    __m128 const column_mantissas_f32x4 = nk_f32x4_split_squares_haswell_(column_norms_f32x4, &column_halves_i32x4);
    __m128 const dots_f32x4 = _mm_mul_ps(values->xmm_ps, _mm_set1_ps(mantissa));
    // Over both halves the dot is the cosine times the root of the mantissas' product, at most 4
    __m128 const scaled_f32x4 = _mm_mul_ps(
        dots_f32x4, nk_f32x4_powers_of_two_haswell_(
                        _mm_sub_epi32(_mm_setzero_si128(), _mm_add_epi32(row_halves_i32x4, column_halves_i32x4))));
    __m128 const cosines_f32x4 = _mm_div_ps(scaled_f32x4,
                                            _mm_sqrt_ps(_mm_mul_ps(row_mantissas_f32x4, column_mantissas_f32x4)));
    // The maximum passes a NaN in its second operand
    __m128 angular_f32x4 = _mm_max_ps(zeros_f32x4, _mm_sub_ps(ones_f32x4, cosines_f32x4));
    angular_f32x4 = _mm_blendv_ps(angular_f32x4, ones_f32x4, _mm_cmpeq_ps(dots_f32x4, zeros_f32x4));
    __m128 const empty_f32x4 = _mm_and_ps(_mm_cmpeq_ps(row_norms_f32x4, zeros_f32x4),
                                          _mm_cmpeq_ps(column_norms_f32x4, zeros_f32x4));
    values->xmm_ps = _mm_blendv_ps(angular_f32x4, zeros_f32x4, empty_f32x4);
}

/** Angular distances from relative dots and prepared lines, the inverse square roots of their
 *  squared norms, whose exponents cancel: 0 for two zero vectors, 1 for a zero dot, else one fused
 *  step per cell, clamped at zero; NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_prepared_haswell_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                            nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                            nk_f32_t row_inverse, nk_f32_t const *column_inverses) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    __m128 const zeros_f32x4 = _mm_setzero_ps(), ones_f32x4 = _mm_set1_ps(1);
    __m128 const infinities_f32x4 = _mm_set1_ps(NUMKONG_F32_INF);
    __m128 const column_inverses_f32x4 = _mm_loadu_ps(column_inverses), dots_f32x4 = values->xmm_ps;
    __m128 const angular_f32x4 = _mm_fnmadd_ps(_mm_mul_ps(dots_f32x4, _mm_set1_ps(mantissa * row_inverse)),
                                               column_inverses_f32x4, ones_f32x4);
    __m128 const empty_f32x4 = _mm_and_ps(_mm_cmpeq_ps(_mm_set1_ps(row_inverse), infinities_f32x4),
                                          _mm_cmpeq_ps(column_inverses_f32x4, infinities_f32x4));
    // The maximum passes a NaN in its second operand
    values->xmm_ps = _mm_blendv_ps(_mm_max_ps(zeros_f32x4, angular_f32x4),
                                   _mm_blendv_ps(ones_f32x4, zeros_f32x4, empty_f32x4),
                                   _mm_cmpeq_ps(dots_f32x4, zeros_f32x4));
}

/** Euclidean distances from dots over the leading squared norm's even power of two, clamped
 *  at zero, with the root scaled back by half that power and rounded once. A NaN in any
 *  operand gives NaN. */
NUMKONG_INLINE void nk_euclidean_f32x4_from_relative_haswell_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                              nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                              nk_f32_t row_norm, nk_f32_t const *column_norms) {
    __m128 const zeros_f32x4 = _mm_setzero_ps();
    __m128 const row_norms_f32x4 = _mm_set1_ps(row_norm), column_norms_f32x4 = _mm_loadu_ps(column_norms);
    __m128i row_halves_i32x4, column_halves_i32x4;
    __m128 const row_mantissas_f32x4 = nk_f32x4_split_squares_haswell_(row_norms_f32x4, &row_halves_i32x4);
    __m128 const column_mantissas_f32x4 = nk_f32x4_split_squares_haswell_(column_norms_f32x4, &column_halves_i32x4);
    // Squared norms are their mantissas times 2^powers, even powers, and zero norms never lead
    __m128i const lowest_i32x4 = _mm_set1_epi32(-126), floor_i32x4 = _mm_set1_epi32(-(1 << 20));
    __m128i const row_powers_i32x4 = _mm_castps_si128(_mm_blendv_ps(
        _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(_mm_set1_epi32(row_exponent), row_halves_i32x4), 1)),
        _mm_castsi128_ps(floor_i32x4), _mm_cmpeq_ps(row_norms_f32x4, zeros_f32x4)));
    __m128i const column_powers_i32x4 = _mm_castps_si128(
        _mm_blendv_ps(_mm_castsi128_ps(_mm_slli_epi32(
                          _mm_add_epi32(_mm_loadu_si128((__m128i const *)column_exponents), column_halves_i32x4), 1)),
                      _mm_castsi128_ps(floor_i32x4), _mm_cmpeq_ps(column_norms_f32x4, zeros_f32x4)));
    __m128i const top_i32x4 = _mm_max_epi32(row_powers_i32x4, column_powers_i32x4);
    // Each term over 2^top is at most 8, so shifts clamped at 2^-126 only drop negligible bits
    __m128 const row_terms_f32x4 = _mm_mul_ps(
        row_mantissas_f32x4,
        nk_f32x4_powers_of_two_haswell_(_mm_max_epi32(_mm_sub_epi32(row_powers_i32x4, top_i32x4), lowest_i32x4)));
    __m128 const column_terms_f32x4 = _mm_mul_ps(
        column_mantissas_f32x4,
        nk_f32x4_powers_of_two_haswell_(_mm_max_epi32(_mm_sub_epi32(column_powers_i32x4, top_i32x4), lowest_i32x4)));
    __m128i const mean_powers_i32x4 = _mm_srai_epi32(_mm_add_epi32(row_powers_i32x4, column_powers_i32x4), 1);
    __m128 dot_terms_f32x4 = _mm_mul_ps(values->xmm_ps, _mm_set1_ps(2 * mantissa));
    dot_terms_f32x4 = _mm_mul_ps(
        dot_terms_f32x4, nk_f32x4_powers_of_two_haswell_(
                             _mm_sub_epi32(_mm_setzero_si128(), _mm_add_epi32(row_halves_i32x4, column_halves_i32x4))));
    dot_terms_f32x4 = _mm_mul_ps(dot_terms_f32x4, nk_f32x4_powers_of_two_haswell_(_mm_max_epi32(
                                                      _mm_sub_epi32(mean_powers_i32x4, top_i32x4), lowest_i32x4)));
    // The maximum passes a NaN in its second operand
    __m128 const squares_f32x4 = _mm_max_ps(
        zeros_f32x4, _mm_sub_ps(_mm_add_ps(row_terms_f32x4, column_terms_f32x4), dot_terms_f32x4));
    // Nonzero roots lie in 2^-75 … 4, so two powers of two reach every finite result
    __m128i const halves_i32x4 = _mm_max_epi32(_mm_min_epi32(_mm_srai_epi32(top_i32x4, 1), _mm_set1_epi32(254)),
                                               _mm_set1_epi32(-252));
    __m128i const first_i32x4 = _mm_max_epi32(_mm_min_epi32(halves_i32x4, _mm_set1_epi32(127)), lowest_i32x4);
    __m128 const roots_f32x4 = _mm_mul_ps(_mm_sqrt_ps(squares_f32x4), nk_f32x4_powers_of_two_haswell_(first_i32x4));
    values->xmm_ps = _mm_mul_ps(roots_f32x4, nk_f32x4_powers_of_two_haswell_(_mm_sub_epi32(halves_i32x4, first_i32x4)));
}

#pragma endregion Block Scaled Floats

#pragma region MX One To One

/*  One-to-one MX kits: four 32-element blocks per step, every element widened exactly to F32, each
 *  block's F32 sum exact for MXFP4 and MXFP6 and rounded for MXFP8, added to lane j as a wide sum:
 *  an F32 sum relative to two to the power of its lane's largest scale-code sum so far. */

/** 128 MX values widened to F32, registers 4j to 4j + 3 in block j, and the four scale codes. */
typedef struct nk_dot_operand_ue8m0_f32x128_haswell_t {
    __m256 values_f32x8[16];
    __m128i scales_i32x4;
} nk_dot_operand_ue8m0_f32x128_haswell_t;

/** Lane j sums the partials of the blocks at position j of every step, relative to two to the power
 *  of its exponent, the largest code sum of its nonzero partials, less 254. */
typedef struct nk_dot_state_ue8m0_haswell_t {
    __m128 sums_f32x4;
    __m128i exponents_i32x4;
} nk_dot_state_ue8m0_haswell_t;

/** The four UE8M0 codes at @p scales, past @p blocks of them zero, widened to words. */
NUMKONG_INLINE __m128i nk_partial_load_ue8m0x4_haswell_(nk_ue8m0_t const *scales, nk_size_t blocks) {
    nk_b64_vec_t scales_vec;
    nk_partial_load_b8x8_haswell_(scales, &scales_vec, blocks);
    return _mm_cvtepu8_epi32(_mm_cvtsi64_si128((long long)scales_vec.u64));
}

NUMKONG_INLINE __m128i nk_load_ue8m0x4_haswell_(nk_ue8m0_t const *scales) {
    return _mm_cvtepu8_epi32(_mm_loadu_si32(scales));
}

/** Widens a 128-element MXFP4 step at @p codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp4x128_to_operand_haswell_(nk_u8_t const *codes, __m128i scales_i32x4,
                                                     nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    for (nk_size_t index = 0; index != 16; ++index)
        destination->values_f32x8[index] = nk_e2m1x8_to_f32x8_haswell_(_mm_loadu_si32(codes + 4 * index));
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp4x128_haswell_(nk_mxfp4_cref_t source,
                                               nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    nk_mxfp4x128_to_operand_haswell_((nk_u8_t const *)source.elements, nk_load_ue8m0x4_haswell_(source.scales),
                                     destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp4x128_haswell_(nk_mxfp4_cref_t source,
                                                       nk_dot_operand_ue8m0_f32x128_haswell_t *destination,
                                                       nk_size_t dimensions) {
    nk_b256_vec_t codes_vec[2];
    for (nk_size_t offset = 0; offset != 64; offset += 32)
        nk_partial_load_b8x32_haswell_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 32],
                                       offset < dimensions / 2 ? dimensions / 2 - offset : 0);
    nk_mxfp4x128_to_operand_haswell_((nk_u8_t const *)codes_vec,
                                     nk_partial_load_ue8m0x4_haswell_(source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP6 E2M3 step at @p codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp6e2m3x128_to_operand_haswell_(nk_u8_t const *codes, __m128i scales_i32x4,
                                                         nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    destination->values_f32x8[0] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 0)));
    destination->values_f32x8[1] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 8)));
    destination->values_f32x8[2] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 16)));
    destination->values_f32x8[3] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 24)));
    destination->values_f32x8[4] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 32)));
    destination->values_f32x8[5] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 40)));
    destination->values_f32x8[6] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 48)));
    destination->values_f32x8[7] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 56)));
    destination->values_f32x8[8] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 64)));
    destination->values_f32x8[9] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 72)));
    destination->values_f32x8[10] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 80)));
    destination->values_f32x8[11] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 88)));
    destination->values_f32x8[12] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 96)));
    destination->values_f32x8[13] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 104)));
    destination->values_f32x8[14] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 112)));
    destination->values_f32x8[15] = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 120)));
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_t source,
                                                   nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    nk_mxfp6e2m3x128_to_operand_haswell_((nk_u8_t const *)source.elements, nk_load_ue8m0x4_haswell_(source.scales),
                                         destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_t source,
                                                           nk_dot_operand_ue8m0_f32x128_haswell_t *destination,
                                                           nk_size_t dimensions) {
    nk_b256_vec_t codes_vec[4];
    for (nk_size_t offset = 0; offset != 128; offset += 32)
        nk_partial_load_b8x32_haswell_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 32],
                                       offset < dimensions ? dimensions - offset : 0);
    nk_mxfp6e2m3x128_to_operand_haswell_((nk_u8_t const *)codes_vec,
                                         nk_partial_load_ue8m0x4_haswell_(source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP6 E3M2 step at @p codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp6e3m2x128_to_operand_haswell_(nk_u8_t const *codes, __m128i scales_i32x4,
                                                         nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    destination->values_f32x8[0] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 0)));
    destination->values_f32x8[1] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 8)));
    destination->values_f32x8[2] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 16)));
    destination->values_f32x8[3] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 24)));
    destination->values_f32x8[4] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 32)));
    destination->values_f32x8[5] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 40)));
    destination->values_f32x8[6] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 48)));
    destination->values_f32x8[7] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 56)));
    destination->values_f32x8[8] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 64)));
    destination->values_f32x8[9] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 72)));
    destination->values_f32x8[10] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 80)));
    destination->values_f32x8[11] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 88)));
    destination->values_f32x8[12] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 96)));
    destination->values_f32x8[13] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 104)));
    destination->values_f32x8[14] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 112)));
    destination->values_f32x8[15] = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(codes + 120)));
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_t source,
                                                   nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    nk_mxfp6e3m2x128_to_operand_haswell_((nk_u8_t const *)source.elements, nk_load_ue8m0x4_haswell_(source.scales),
                                         destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_t source,
                                                           nk_dot_operand_ue8m0_f32x128_haswell_t *destination,
                                                           nk_size_t dimensions) {
    nk_b256_vec_t codes_vec[4];
    for (nk_size_t offset = 0; offset != 128; offset += 32)
        nk_partial_load_b8x32_haswell_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 32],
                                       offset < dimensions ? dimensions - offset : 0);
    nk_mxfp6e3m2x128_to_operand_haswell_((nk_u8_t const *)codes_vec,
                                         nk_partial_load_ue8m0x4_haswell_(source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP8 E4M3 step at @p codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp8e4m3x128_to_operand_haswell_(nk_u8_t const *codes, __m128i scales_i32x4,
                                                         nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    for (nk_size_t index = 0; index != 16; ++index)
        destination->values_f32x8[index] = nk_e4m3x8_to_f32x8_haswell_(
            _mm_loadl_epi64((__m128i const *)(codes + 8 * index)));
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_t source,
                                                   nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    nk_mxfp8e4m3x128_to_operand_haswell_((nk_u8_t const *)source.elements, nk_load_ue8m0x4_haswell_(source.scales),
                                         destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_t source,
                                                           nk_dot_operand_ue8m0_f32x128_haswell_t *destination,
                                                           nk_size_t dimensions) {
    nk_b256_vec_t codes_vec[4];
    for (nk_size_t offset = 0; offset != 128; offset += 32)
        nk_partial_load_b8x32_haswell_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 32],
                                       offset < dimensions ? dimensions - offset : 0);
    nk_mxfp8e4m3x128_to_operand_haswell_((nk_u8_t const *)codes_vec,
                                         nk_partial_load_ue8m0x4_haswell_(source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP8 E5M2 step at @p codes into the operand both loaders fill: each
 *  code is the top byte of its F16, NaN codes stay NaN, so a shift and F16C convert it. */
NUMKONG_INLINE void nk_mxfp8e5m2x128_to_operand_haswell_(nk_u8_t const *codes, __m128i scales_i32x4,
                                                         nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    for (nk_size_t index = 0; index != 16; ++index) {
        __m128i const codes_u8x8 = _mm_loadl_epi64((__m128i const *)(codes + 8 * index));
        destination->values_f32x8[index] = _mm256_cvtph_ps(_mm_slli_epi16(_mm_cvtepu8_epi16(codes_u8x8), 8));
    }
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_t source,
                                                   nk_dot_operand_ue8m0_f32x128_haswell_t *destination) {
    nk_mxfp8e5m2x128_to_operand_haswell_((nk_u8_t const *)source.elements, nk_load_ue8m0x4_haswell_(source.scales),
                                         destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_t source,
                                                           nk_dot_operand_ue8m0_f32x128_haswell_t *destination,
                                                           nk_size_t dimensions) {
    nk_b256_vec_t codes_vec[4];
    for (nk_size_t offset = 0; offset != 128; offset += 32)
        nk_partial_load_b8x32_haswell_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 32],
                                       offset < dimensions ? dimensions - offset : 0);
    nk_mxfp8e5m2x128_to_operand_haswell_((nk_u8_t const *)codes_vec,
                                         nk_partial_load_ue8m0x4_haswell_(source.scales, dimensions / 32), destination);
}

NUMKONG_INLINE void nk_dot_init_ue8m0_haswell(nk_dot_state_ue8m0_haswell_t *state) {
    state->sums_f32x4 = _mm_setzero_ps(), state->exponents_i32x4 = _mm_setzero_si128();
}

/** Adds block j's partial in lane j of @p partials_f32x4 at the sum of its scale codes, rescaling
 *  the lane to the larger exponent by powers of two clamped at 2⁻¹²⁶, so each add rounds once:
 *  0x00 codes zero their block, 0xFF codes make it NaN, and zero partials keep the exponent. */
NUMKONG_INLINE void nk_dot_flush_ue8m0_haswell_(nk_dot_state_ue8m0_haswell_t *state, __m128 partials_f32x4,
                                                __m128i a_scales_i32x4, __m128i b_scales_i32x4) {
    __m128i const zero_i32x4 = _mm_setzero_si128(), lowest_i32x4 = _mm_set1_epi32(-126);
    __m128i const nan_code_i32x4 = _mm_set1_epi32(0xFF);
    __m128i const zeroed_i32x4 = _mm_or_si128(_mm_cmpeq_epi32(a_scales_i32x4, zero_i32x4),
                                              _mm_cmpeq_epi32(b_scales_i32x4, zero_i32x4));
    __m128i const undefined_i32x4 = _mm_or_si128(_mm_cmpeq_epi32(a_scales_i32x4, nan_code_i32x4),
                                                 _mm_cmpeq_epi32(b_scales_i32x4, nan_code_i32x4));
    partials_f32x4 = _mm_andnot_ps(_mm_castsi128_ps(zeroed_i32x4), partials_f32x4);
    partials_f32x4 = _mm_blendv_ps(partials_f32x4, _mm_castsi128_ps(_mm_set1_epi32(0x7FC00000)),
                                   _mm_castsi128_ps(undefined_i32x4));
    __m128i const exponents_i32x4 = _mm_add_epi32(a_scales_i32x4, b_scales_i32x4);
    // An empty lane takes the block's exponent, so cancelled blocks never clamp later ones
    __m128i const raised_i32x4 = _mm_blendv_epi8(_mm_max_epi32(state->exponents_i32x4, exponents_i32x4),
                                                 exponents_i32x4,
                                                 _mm_castps_si128(_mm_cmpeq_ps(state->sums_f32x4, _mm_setzero_ps())));
    __m128i const top_i32x4 = _mm_blendv_epi8(raised_i32x4, state->exponents_i32x4,
                                              _mm_castps_si128(_mm_cmpeq_ps(partials_f32x4, _mm_setzero_ps())));
    __m128 const kept_f32x4 = _mm_mul_ps(
        state->sums_f32x4,
        nk_f32x4_powers_of_two_haswell_(
            _mm_max_epi32(_mm_min_epi32(_mm_sub_epi32(state->exponents_i32x4, top_i32x4), zero_i32x4), lowest_i32x4)));
    state->sums_f32x4 = _mm_fmadd_ps(
        partials_f32x4,
        nk_f32x4_powers_of_two_haswell_(
            _mm_max_epi32(_mm_min_epi32(_mm_sub_epi32(exponents_i32x4, top_i32x4), zero_i32x4), lowest_i32x4)),
        kept_f32x4);
    state->exponents_i32x4 = top_i32x4;
}

/** Exact F32 products, 4 FMA chains per block, then three HADD levels: each block sum is exact for
 *  MXFP4 and MXFP6 and rounds for MXFP8. */
NUMKONG_INLINE void nk_dot_update_ue8m0_f32x128_haswell(nk_dot_state_ue8m0_haswell_t *state,
                                                        nk_dot_operand_ue8m0_f32x128_haswell_t a,
                                                        nk_dot_operand_ue8m0_f32x128_haswell_t b,
                                                        nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    __m256 first_f32x8 = _mm256_mul_ps(a.values_f32x8[0], b.values_f32x8[0]);
    __m256 second_f32x8 = _mm256_mul_ps(a.values_f32x8[4], b.values_f32x8[4]);
    __m256 third_f32x8 = _mm256_mul_ps(a.values_f32x8[8], b.values_f32x8[8]);
    __m256 fourth_f32x8 = _mm256_mul_ps(a.values_f32x8[12], b.values_f32x8[12]);
    first_f32x8 = _mm256_fmadd_ps(a.values_f32x8[1], b.values_f32x8[1], first_f32x8);
    second_f32x8 = _mm256_fmadd_ps(a.values_f32x8[5], b.values_f32x8[5], second_f32x8);
    third_f32x8 = _mm256_fmadd_ps(a.values_f32x8[9], b.values_f32x8[9], third_f32x8);
    fourth_f32x8 = _mm256_fmadd_ps(a.values_f32x8[13], b.values_f32x8[13], fourth_f32x8);
    first_f32x8 = _mm256_fmadd_ps(a.values_f32x8[2], b.values_f32x8[2], first_f32x8);
    second_f32x8 = _mm256_fmadd_ps(a.values_f32x8[6], b.values_f32x8[6], second_f32x8);
    third_f32x8 = _mm256_fmadd_ps(a.values_f32x8[10], b.values_f32x8[10], third_f32x8);
    fourth_f32x8 = _mm256_fmadd_ps(a.values_f32x8[14], b.values_f32x8[14], fourth_f32x8);
    first_f32x8 = _mm256_fmadd_ps(a.values_f32x8[3], b.values_f32x8[3], first_f32x8);
    second_f32x8 = _mm256_fmadd_ps(a.values_f32x8[7], b.values_f32x8[7], second_f32x8);
    third_f32x8 = _mm256_fmadd_ps(a.values_f32x8[11], b.values_f32x8[11], third_f32x8);
    fourth_f32x8 = _mm256_fmadd_ps(a.values_f32x8[15], b.values_f32x8[15], fourth_f32x8);
    __m256 const halves_f32x8 = _mm256_hadd_ps(_mm256_hadd_ps(first_f32x8, second_f32x8),
                                               _mm256_hadd_ps(third_f32x8, fourth_f32x8));
    nk_dot_flush_ue8m0_haswell_(
        state, _mm_add_ps(_mm256_castps256_ps128(halves_f32x8), _mm256_extractf128_ps(halves_f32x8, 1)), a.scales_i32x4,
        b.scales_i32x4);
}

/** Each state's lanes added in descending exponent order by the flush's rule, so lanes that cancel
 *  exactly empty the sum before smaller ones join: @p sums gets the sums and @p exponents their
 *  powers of two, the code sums less 254. */
NUMKONG_INLINE void nk_dot_finalize_ue8m0_haswell(                                            //
    nk_dot_state_ue8m0_haswell_t const *state_a, nk_dot_state_ue8m0_haswell_t const *state_b, //
    nk_dot_state_ue8m0_haswell_t const *state_c, nk_dot_state_ue8m0_haswell_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *sums, nk_b128_vec_t *exponents) {
    nk_unused_(total_dimensions);
    nk_dot_state_ue8m0_haswell_t const *states[4] = {state_a, state_b, state_c, state_d};
    for (nk_size_t index = 0; index != 4; ++index) {
        nk_b128_vec_t lane_sums_vec, lane_exponents_vec;
        lane_sums_vec.xmm_ps = states[index]->sums_f32x4, lane_exponents_vec.xmm = states[index]->exponents_i32x4;
        // Sorting network of 4 lanes by descending exponent
        nk_size_t order[4] = {0, 1, 2, 3}, swap;
        if (lane_exponents_vec.i32s[order[0]] < lane_exponents_vec.i32s[order[1]])
            swap = order[0], order[0] = order[1], order[1] = swap;
        if (lane_exponents_vec.i32s[order[2]] < lane_exponents_vec.i32s[order[3]])
            swap = order[2], order[2] = order[3], order[3] = swap;
        if (lane_exponents_vec.i32s[order[0]] < lane_exponents_vec.i32s[order[2]])
            swap = order[0], order[0] = order[2], order[2] = swap;
        if (lane_exponents_vec.i32s[order[1]] < lane_exponents_vec.i32s[order[3]])
            swap = order[1], order[1] = order[3], order[3] = swap;
        if (lane_exponents_vec.i32s[order[1]] < lane_exponents_vec.i32s[order[2]])
            swap = order[1], order[1] = order[2], order[2] = swap;
        nk_f32_t sum = 0;
        nk_i32_t exponent = 0;
        for (nk_size_t rank = 0; rank != 4; ++rank) {
            nk_f32_t const lane_sum = lane_sums_vec.f32s[order[rank]];
            nk_i32_t const lane_exponent = lane_exponents_vec.i32s[order[rank]];
            if (lane_sum == 0) continue;
            if (sum == 0) {
                sum = lane_sum, exponent = lane_exponent;
                continue;
            }
            nk_i32_t const shift = lane_exponent - exponent < -126 ? -126 : lane_exponent - exponent;
            nk_fui32_t factor;
            factor.u = (nk_u32_t)(shift + 127) << 23;
            sum += lane_sum * factor.f;
        }
        sums->f32s[index] = sum, exponents->i32s[index] = exponent - 254;
    }
}

/** Squared differences of four blocks: both blocks of each lane align to its larger scale code, so
 *  each difference subtracts before it rounds, and the sums of squares join the wide sums at twice
 *  that code; a 0x00 scale reads its block as zeros and 0xFF makes the lane NaN. */
NUMKONG_INLINE void nk_dot_update_differences_ue8m0_f32x128_haswell(nk_dot_state_ue8m0_haswell_t *state,
                                                                    nk_dot_operand_ue8m0_f32x128_haswell_t a,
                                                                    nk_dot_operand_ue8m0_f32x128_haswell_t b,
                                                                    nk_size_t depth_offset,
                                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    __m128i const larger_i32x4 = _mm_max_epi32(a.scales_i32x4, b.scales_i32x4);
    __m128i const lowest_i32x4 = _mm_set1_epi32(-126), zero_i32x4 = _mm_setzero_si128();
    nk_b128_vec_t a_factors_vec, b_factors_vec;
    a_factors_vec.xmm_ps = _mm_andnot_ps(
        _mm_castsi128_ps(_mm_cmpeq_epi32(a.scales_i32x4, zero_i32x4)),
        nk_f32x4_powers_of_two_haswell_(_mm_max_epi32(_mm_sub_epi32(a.scales_i32x4, larger_i32x4), lowest_i32x4)));
    b_factors_vec.xmm_ps = _mm_andnot_ps(
        _mm_castsi128_ps(_mm_cmpeq_epi32(b.scales_i32x4, zero_i32x4)),
        nk_f32x4_powers_of_two_haswell_(_mm_max_epi32(_mm_sub_epi32(b.scales_i32x4, larger_i32x4), lowest_i32x4)));
    __m256 const a_first_factor_f32x8 = _mm256_set1_ps(a_factors_vec.f32s[0]);
    __m256 const b_first_factor_f32x8 = _mm256_set1_ps(b_factors_vec.f32s[0]);
    __m256 const a_second_factor_f32x8 = _mm256_set1_ps(a_factors_vec.f32s[1]);
    __m256 const b_second_factor_f32x8 = _mm256_set1_ps(b_factors_vec.f32s[1]);
    __m256 const a_third_factor_f32x8 = _mm256_set1_ps(a_factors_vec.f32s[2]);
    __m256 const b_third_factor_f32x8 = _mm256_set1_ps(b_factors_vec.f32s[2]);
    __m256 const a_fourth_factor_f32x8 = _mm256_set1_ps(a_factors_vec.f32s[3]);
    __m256 const b_fourth_factor_f32x8 = _mm256_set1_ps(b_factors_vec.f32s[3]);
    __m256 first_f32x8 = _mm256_setzero_ps(), first_difference_f32x8;
    __m256 second_f32x8 = _mm256_setzero_ps(), second_difference_f32x8;
    __m256 third_f32x8 = _mm256_setzero_ps(), third_difference_f32x8;
    __m256 fourth_f32x8 = _mm256_setzero_ps(), fourth_difference_f32x8;
    first_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[0], b_first_factor_f32x8,
                                              _mm256_mul_ps(a.values_f32x8[0], a_first_factor_f32x8));
    first_f32x8 = _mm256_fmadd_ps(first_difference_f32x8, first_difference_f32x8, first_f32x8);
    second_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[4], b_second_factor_f32x8,
                                               _mm256_mul_ps(a.values_f32x8[4], a_second_factor_f32x8));
    second_f32x8 = _mm256_fmadd_ps(second_difference_f32x8, second_difference_f32x8, second_f32x8);
    third_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[8], b_third_factor_f32x8,
                                              _mm256_mul_ps(a.values_f32x8[8], a_third_factor_f32x8));
    third_f32x8 = _mm256_fmadd_ps(third_difference_f32x8, third_difference_f32x8, third_f32x8);
    fourth_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[12], b_fourth_factor_f32x8,
                                               _mm256_mul_ps(a.values_f32x8[12], a_fourth_factor_f32x8));
    fourth_f32x8 = _mm256_fmadd_ps(fourth_difference_f32x8, fourth_difference_f32x8, fourth_f32x8);
    first_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[1], b_first_factor_f32x8,
                                              _mm256_mul_ps(a.values_f32x8[1], a_first_factor_f32x8));
    first_f32x8 = _mm256_fmadd_ps(first_difference_f32x8, first_difference_f32x8, first_f32x8);
    second_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[5], b_second_factor_f32x8,
                                               _mm256_mul_ps(a.values_f32x8[5], a_second_factor_f32x8));
    second_f32x8 = _mm256_fmadd_ps(second_difference_f32x8, second_difference_f32x8, second_f32x8);
    third_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[9], b_third_factor_f32x8,
                                              _mm256_mul_ps(a.values_f32x8[9], a_third_factor_f32x8));
    third_f32x8 = _mm256_fmadd_ps(third_difference_f32x8, third_difference_f32x8, third_f32x8);
    fourth_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[13], b_fourth_factor_f32x8,
                                               _mm256_mul_ps(a.values_f32x8[13], a_fourth_factor_f32x8));
    fourth_f32x8 = _mm256_fmadd_ps(fourth_difference_f32x8, fourth_difference_f32x8, fourth_f32x8);
    first_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[2], b_first_factor_f32x8,
                                              _mm256_mul_ps(a.values_f32x8[2], a_first_factor_f32x8));
    first_f32x8 = _mm256_fmadd_ps(first_difference_f32x8, first_difference_f32x8, first_f32x8);
    second_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[6], b_second_factor_f32x8,
                                               _mm256_mul_ps(a.values_f32x8[6], a_second_factor_f32x8));
    second_f32x8 = _mm256_fmadd_ps(second_difference_f32x8, second_difference_f32x8, second_f32x8);
    third_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[10], b_third_factor_f32x8,
                                              _mm256_mul_ps(a.values_f32x8[10], a_third_factor_f32x8));
    third_f32x8 = _mm256_fmadd_ps(third_difference_f32x8, third_difference_f32x8, third_f32x8);
    fourth_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[14], b_fourth_factor_f32x8,
                                               _mm256_mul_ps(a.values_f32x8[14], a_fourth_factor_f32x8));
    fourth_f32x8 = _mm256_fmadd_ps(fourth_difference_f32x8, fourth_difference_f32x8, fourth_f32x8);
    first_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[3], b_first_factor_f32x8,
                                              _mm256_mul_ps(a.values_f32x8[3], a_first_factor_f32x8));
    first_f32x8 = _mm256_fmadd_ps(first_difference_f32x8, first_difference_f32x8, first_f32x8);
    second_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[7], b_second_factor_f32x8,
                                               _mm256_mul_ps(a.values_f32x8[7], a_second_factor_f32x8));
    second_f32x8 = _mm256_fmadd_ps(second_difference_f32x8, second_difference_f32x8, second_f32x8);
    third_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[11], b_third_factor_f32x8,
                                              _mm256_mul_ps(a.values_f32x8[11], a_third_factor_f32x8));
    third_f32x8 = _mm256_fmadd_ps(third_difference_f32x8, third_difference_f32x8, third_f32x8);
    fourth_difference_f32x8 = _mm256_fnmadd_ps(b.values_f32x8[15], b_fourth_factor_f32x8,
                                               _mm256_mul_ps(a.values_f32x8[15], a_fourth_factor_f32x8));
    fourth_f32x8 = _mm256_fmadd_ps(fourth_difference_f32x8, fourth_difference_f32x8, fourth_f32x8);
    __m256 const halves_f32x8 = _mm256_hadd_ps(_mm256_hadd_ps(first_f32x8, second_f32x8),
                                               _mm256_hadd_ps(third_f32x8, fourth_f32x8));
    nk_dot_flush_ue8m0_haswell_(
        state, _mm_add_ps(_mm256_castps256_ps128(halves_f32x8), _mm256_extractf128_ps(halves_f32x8, 1)), larger_i32x4,
        larger_i32x4);
}

#pragma endregion MX One To One

#if NUMKONG_TARGET_HASWELL
#if NUMKONG_FAMILY_DOT

NUMKONG_API nk_status_t nk_dot_f32_haswell(nk_f32_t const *a_scalars, nk_f32_t const *b_scalars,
                                           nk_size_t count_scalars, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_f32_through_f64_haswell_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f32c_haswell(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                            nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Flipping the sign bit lets FMA also handle the subtractions.
    __m256d sum_real_f64x4 = _mm256_setzero_pd();
    __m256d sum_imag_f64x4 = _mm256_setzero_pd();
    __m256i sign_flip_i64x4 = _mm256_set_epi64x(0x8000000000000000, 0, 0x8000000000000000, 0);
    nk_size_t idx_pairs = 0;
    for (; idx_pairs + 2 <= count_pairs; idx_pairs += 2) {
        __m128 a_f32x4 = _mm_loadu_ps((nk_f32_t const *)(a_pairs + idx_pairs));
        __m128 b_f32x4 = _mm_loadu_ps((nk_f32_t const *)(b_pairs + idx_pairs));
        __m256d a_f64x4 = _mm256_cvtps_pd(a_f32x4);
        __m256d b_f64x4 = _mm256_cvtps_pd(b_f32x4);
        __m256d b_swapped_f64x4 = _mm256_permute_pd(b_f64x4, 0x5); // 0b0101: swap adjacent pairs
        sum_real_f64x4 = _mm256_fmadd_pd(a_f64x4, b_f64x4, sum_real_f64x4);
        sum_imag_f64x4 = _mm256_fmadd_pd(a_f64x4, b_swapped_f64x4, sum_imag_f64x4);
    }
    // Flip the sign bit in every second f64 before accumulation:
    sum_real_f64x4 = _mm256_castsi256_pd(_mm256_xor_si256(_mm256_castpd_si256(sum_real_f64x4), sign_flip_i64x4));
    nk_f64_t sum_real = nk_reduce_add_f64x4_haswell_(sum_real_f64x4);
    nk_f64_t sum_imag = nk_reduce_add_f64x4_haswell_(sum_imag_f64x4);
    for (; idx_pairs != count_pairs; ++idx_pairs) {
        nk_f32c_t a_pair = a_pairs[idx_pairs], b_pair = b_pairs[idx_pairs];
        sum_real += (nk_f64_t)a_pair.real * b_pair.real - (nk_f64_t)a_pair.imag * b_pair.imag;
        sum_imag += (nk_f64_t)a_pair.real * b_pair.imag + (nk_f64_t)a_pair.imag * b_pair.real;
    }
    result->real = sum_real;
    result->imag = sum_imag;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f32c_haswell(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                             nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256d sum_real_f64x4 = _mm256_setzero_pd();
    __m256d sum_imag_f64x4 = _mm256_setzero_pd();
    __m256i sign_flip_i64x4 = _mm256_set_epi64x(0x8000000000000000, 0, 0x8000000000000000, 0);
    nk_size_t idx_pairs = 0;
    for (; idx_pairs + 2 <= count_pairs; idx_pairs += 2) {
        __m128 a_f32x4 = _mm_loadu_ps((nk_f32_t const *)(a_pairs + idx_pairs));
        __m128 b_f32x4 = _mm_loadu_ps((nk_f32_t const *)(b_pairs + idx_pairs));
        __m256d a_f64x4 = _mm256_cvtps_pd(a_f32x4);
        __m256d b_f64x4 = _mm256_cvtps_pd(b_f32x4);
        sum_real_f64x4 = _mm256_fmadd_pd(a_f64x4, b_f64x4, sum_real_f64x4);
        __m256d b_swapped_f64x4 = _mm256_permute_pd(b_f64x4, 0x5); // 0b0101: swap adjacent pairs
        sum_imag_f64x4 = _mm256_fmadd_pd(a_f64x4, b_swapped_f64x4, sum_imag_f64x4);
    }
    // Flip the sign bit in every second f64 before accumulation:
    sum_imag_f64x4 = _mm256_castsi256_pd(_mm256_xor_si256(_mm256_castpd_si256(sum_imag_f64x4), sign_flip_i64x4));
    nk_f64_t sum_real = nk_reduce_add_f64x4_haswell_(sum_real_f64x4);
    nk_f64_t sum_imag = nk_reduce_add_f64x4_haswell_(sum_imag_f64x4);
    for (; idx_pairs != count_pairs; ++idx_pairs) {
        nk_f32c_t a_pair = a_pairs[idx_pairs], b_pair = b_pairs[idx_pairs];
        sum_real += (nk_f64_t)a_pair.real * b_pair.real + (nk_f64_t)a_pair.imag * b_pair.imag;
        sum_imag += (nk_f64_t)a_pair.real * b_pair.imag - (nk_f64_t)a_pair.imag * b_pair.real;
    }
    result->real = sum_real;
    result->imag = sum_imag;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64_haswell(nk_f64_t const *a_scalars, nk_f64_t const *b_scalars,
                                           nk_size_t count_scalars, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated dot product
    __m256d sum_f64x4 = _mm256_setzero_pd();
    __m256d compensation_f64x4 = _mm256_setzero_pd();
    __m256d a_f64x4, b_f64x4;

nk_dot_f64_haswell_cycle:
    if (count_scalars < 4) {
        nk_b256_vec_t a_tail, b_tail;
        nk_partial_load_b64x4_haswell_(a_scalars, &a_tail, count_scalars);
        nk_partial_load_b64x4_haswell_(b_scalars, &b_tail, count_scalars);
        a_f64x4 = a_tail.ymm_pd;
        b_f64x4 = b_tail.ymm_pd;
        count_scalars = 0;
    }
    else {
        a_f64x4 = _mm256_loadu_pd(a_scalars);
        b_f64x4 = _mm256_loadu_pd(b_scalars);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }

    // TwoProd: h = a * b, r = fma(a, b, -h) captures the rounding error
    __m256d product_f64x4 = _mm256_mul_pd(a_f64x4, b_f64x4);
    __m256d product_error_f64x4 = _mm256_fmsub_pd(a_f64x4, b_f64x4, product_f64x4);
    // TwoSum: (t, q) = TwoSum(sum, h) where t = sum + h rounded, q = error
    __m256d tentative_sum_f64x4 = _mm256_add_pd(sum_f64x4, product_f64x4);
    __m256d virtual_addend_f64x4 = _mm256_sub_pd(tentative_sum_f64x4, sum_f64x4);
    __m256d sum_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(sum_f64x4, _mm256_sub_pd(tentative_sum_f64x4, virtual_addend_f64x4)),
        _mm256_sub_pd(product_f64x4, virtual_addend_f64x4));
    // Update: sum = t, compensation += q + r
    sum_f64x4 = tentative_sum_f64x4;
    compensation_f64x4 = _mm256_add_pd(compensation_f64x4, _mm256_add_pd(sum_error_f64x4, product_error_f64x4));

    if (count_scalars) goto nk_dot_f64_haswell_cycle;
    // Compensated horizontal reduction preserving Dot2 error tracking
    *result = nk_dot_stable_sum_f64x4_haswell_(sum_f64x4, compensation_f64x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64c_haswell(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                            nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated complex dot product
    __m256d sum_real_f64x4 = _mm256_setzero_pd();
    __m256d sum_imag_f64x4 = _mm256_setzero_pd();
    __m256d compensation_real_f64x4 = _mm256_setzero_pd();
    __m256d compensation_imag_f64x4 = _mm256_setzero_pd();
    __m256i sign_flip_i64x4 = _mm256_set_epi64x(0x8000000000000000, 0, 0x8000000000000000, 0);
    __m256d a_f64x4, b_f64x4;

nk_dot_f64c_haswell_cycle:
    if (count_pairs < 2) {
        nk_b256_vec_t a_tail, b_tail;
        nk_partial_load_b64x4_haswell_(a_pairs, &a_tail, count_pairs * 2);
        nk_partial_load_b64x4_haswell_(b_pairs, &b_tail, count_pairs * 2);
        a_f64x4 = a_tail.ymm_pd;
        b_f64x4 = b_tail.ymm_pd;
        count_pairs = 0;
    }
    else {
        a_f64x4 = _mm256_loadu_pd((nk_f64_t const *)a_pairs);
        b_f64x4 = _mm256_loadu_pd((nk_f64_t const *)b_pairs);
        a_pairs += 2, b_pairs += 2, count_pairs -= 2;
    }

    __m256d b_swapped_f64x4 = _mm256_permute_pd(b_f64x4, 0x5); // 0b0101: swap adjacent pairs

    // TwoProd for real part: a * b
    __m256d product_real_f64x4 = _mm256_mul_pd(a_f64x4, b_f64x4);
    __m256d product_real_error_f64x4 = _mm256_fmsub_pd(a_f64x4, b_f64x4, product_real_f64x4);
    // TwoSum for real part
    __m256d tentative_sum_real_f64x4 = _mm256_add_pd(sum_real_f64x4, product_real_f64x4);
    __m256d virtual_addend_real_f64x4 = _mm256_sub_pd(tentative_sum_real_f64x4, sum_real_f64x4);
    __m256d sum_real_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(sum_real_f64x4, _mm256_sub_pd(tentative_sum_real_f64x4, virtual_addend_real_f64x4)),
        _mm256_sub_pd(product_real_f64x4, virtual_addend_real_f64x4));
    sum_real_f64x4 = tentative_sum_real_f64x4;
    compensation_real_f64x4 = _mm256_add_pd(compensation_real_f64x4,
                                            _mm256_add_pd(sum_real_error_f64x4, product_real_error_f64x4));

    // TwoProd for imag part: a * b_swapped
    __m256d product_imag_f64x4 = _mm256_mul_pd(a_f64x4, b_swapped_f64x4);
    __m256d product_imag_error_f64x4 = _mm256_fmsub_pd(a_f64x4, b_swapped_f64x4, product_imag_f64x4);
    // TwoSum for imag part
    __m256d tentative_sum_imag_f64x4 = _mm256_add_pd(sum_imag_f64x4, product_imag_f64x4);
    __m256d virtual_addend_imag_f64x4 = _mm256_sub_pd(tentative_sum_imag_f64x4, sum_imag_f64x4);
    __m256d sum_imag_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(sum_imag_f64x4, _mm256_sub_pd(tentative_sum_imag_f64x4, virtual_addend_imag_f64x4)),
        _mm256_sub_pd(product_imag_f64x4, virtual_addend_imag_f64x4));
    sum_imag_f64x4 = tentative_sum_imag_f64x4;
    compensation_imag_f64x4 = _mm256_add_pd(compensation_imag_f64x4,
                                            _mm256_add_pd(sum_imag_error_f64x4, product_imag_error_f64x4));

    if (count_pairs) goto nk_dot_f64c_haswell_cycle;
    // Flip sign in every second f64 for real part (to get a_r*b_r - a_i*b_i)
    sum_real_f64x4 = _mm256_castsi256_pd(_mm256_xor_si256(_mm256_castpd_si256(sum_real_f64x4), sign_flip_i64x4));
    compensation_real_f64x4 = _mm256_castsi256_pd(
        _mm256_xor_si256(_mm256_castpd_si256(compensation_real_f64x4), sign_flip_i64x4));
    // Compensated horizontal reduction preserving Dot2 error tracking
    result->real = nk_dot_stable_sum_f64x4_haswell_(sum_real_f64x4, compensation_real_f64x4);
    result->imag = nk_dot_stable_sum_f64x4_haswell_(sum_imag_f64x4, compensation_imag_f64x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f64c_haswell(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                             nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated conjugate dot product
    __m256d sum_real_f64x4 = _mm256_setzero_pd();
    __m256d sum_imag_f64x4 = _mm256_setzero_pd();
    __m256d compensation_real_f64x4 = _mm256_setzero_pd();
    __m256d compensation_imag_f64x4 = _mm256_setzero_pd();
    __m256i sign_flip_i64x4 = _mm256_set_epi64x(0x8000000000000000, 0, 0x8000000000000000, 0);
    __m256d a_f64x4, b_f64x4;

nk_vdot_f64c_haswell_cycle:
    if (count_pairs < 2) {
        nk_b256_vec_t a_tail, b_tail;
        nk_partial_load_b64x4_haswell_(a_pairs, &a_tail, count_pairs * 2);
        nk_partial_load_b64x4_haswell_(b_pairs, &b_tail, count_pairs * 2);
        a_f64x4 = a_tail.ymm_pd;
        b_f64x4 = b_tail.ymm_pd;
        count_pairs = 0;
    }
    else {
        a_f64x4 = _mm256_loadu_pd((nk_f64_t const *)a_pairs);
        b_f64x4 = _mm256_loadu_pd((nk_f64_t const *)b_pairs);
        a_pairs += 2, b_pairs += 2, count_pairs -= 2;
    }

    __m256d b_swapped_f64x4 = _mm256_permute_pd(b_f64x4, 0x5); // 0b0101: swap adjacent pairs

    // TwoProd for real part: a * b
    __m256d product_real_f64x4 = _mm256_mul_pd(a_f64x4, b_f64x4);
    __m256d product_real_error_f64x4 = _mm256_fmsub_pd(a_f64x4, b_f64x4, product_real_f64x4);
    // TwoSum for real part
    __m256d tentative_sum_real_f64x4 = _mm256_add_pd(sum_real_f64x4, product_real_f64x4);
    __m256d virtual_addend_real_f64x4 = _mm256_sub_pd(tentative_sum_real_f64x4, sum_real_f64x4);
    __m256d sum_real_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(sum_real_f64x4, _mm256_sub_pd(tentative_sum_real_f64x4, virtual_addend_real_f64x4)),
        _mm256_sub_pd(product_real_f64x4, virtual_addend_real_f64x4));
    sum_real_f64x4 = tentative_sum_real_f64x4;
    compensation_real_f64x4 = _mm256_add_pd(compensation_real_f64x4,
                                            _mm256_add_pd(sum_real_error_f64x4, product_real_error_f64x4));

    // TwoProd for imag part: a * b_swapped
    __m256d product_imag_f64x4 = _mm256_mul_pd(a_f64x4, b_swapped_f64x4);
    __m256d product_imag_error_f64x4 = _mm256_fmsub_pd(a_f64x4, b_swapped_f64x4, product_imag_f64x4);
    // TwoSum for imag part
    __m256d tentative_sum_imag_f64x4 = _mm256_add_pd(sum_imag_f64x4, product_imag_f64x4);
    __m256d virtual_addend_imag_f64x4 = _mm256_sub_pd(tentative_sum_imag_f64x4, sum_imag_f64x4);
    __m256d sum_imag_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(sum_imag_f64x4, _mm256_sub_pd(tentative_sum_imag_f64x4, virtual_addend_imag_f64x4)),
        _mm256_sub_pd(product_imag_f64x4, virtual_addend_imag_f64x4));
    sum_imag_f64x4 = tentative_sum_imag_f64x4;
    compensation_imag_f64x4 = _mm256_add_pd(compensation_imag_f64x4,
                                            _mm256_add_pd(sum_imag_error_f64x4, product_imag_error_f64x4));

    if (count_pairs) goto nk_vdot_f64c_haswell_cycle;
    // Flip sign in every second f64 for imag part (to get a_r*b_i - a_i*b_r)
    sum_imag_f64x4 = _mm256_castsi256_pd(_mm256_xor_si256(_mm256_castpd_si256(sum_imag_f64x4), sign_flip_i64x4));
    compensation_imag_f64x4 = _mm256_castsi256_pd(
        _mm256_xor_si256(_mm256_castpd_si256(compensation_imag_f64x4), sign_flip_i64x4));
    // Compensated horizontal reduction preserving Dot2 error tracking
    result->real = nk_dot_stable_sum_f64x4_haswell_(sum_real_f64x4, compensation_real_f64x4);
    result->imag = nk_dot_stable_sum_f64x4_haswell_(sum_imag_f64x4, compensation_imag_f64x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_bf16_haswell(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_bf16_through_f32_haswell_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f16_haswell(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars,
                                           nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_f16_through_f32_haswell_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_bf16c_haswell(nk_bf16c_t const *a_pairs, nk_bf16c_t const *b_pairs,
                                             nk_size_t count_pairs, nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Convert BF16 to F32, then use F32 complex dot product with sign-flipping optimization.
    // Uses same XOR trick as f32c to double throughput by deferring sign flips until after loop.
    __m128i a_bf16_i16x8, b_bf16_i16x8;
    __m256 sum_real_f32x8 = _mm256_setzero_ps();
    __m256 sum_imag_f32x8 = _mm256_setzero_ps();
    __m256i const sign_flip_i64x4 = _mm256_set1_epi64x(0x8000000000000000);
    __m256i const swap_adjacent_i8x32 = _mm256_set_epi8( //
        11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);

nk_dot_bf16c_haswell_cycle:
    if (count_pairs < 4) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b32x4_haswell_(a_pairs, &a_vec, count_pairs);
        nk_partial_load_b32x4_haswell_(b_pairs, &b_vec, count_pairs);
        a_bf16_i16x8 = a_vec.xmm;
        b_bf16_i16x8 = b_vec.xmm;
        count_pairs = 0;
    }
    else {
        a_bf16_i16x8 = _mm_loadu_si128((__m128i const *)a_pairs);
        b_bf16_i16x8 = _mm_loadu_si128((__m128i const *)b_pairs);
        a_pairs += 4, b_pairs += 4, count_pairs -= 4;
    }

    // Convert BF16 to F32
    __m256 a_f32x8 = nk_bf16x8_to_f32x8_haswell_(a_bf16_i16x8);
    __m256 b_f32x8 = nk_bf16x8_to_f32x8_haswell_(b_bf16_i16x8);

    // Complex multiply-accumulate: swap b for imaginary part
    __m256 b_swapped_f32x8 = _mm256_castsi256_ps(
        _mm256_shuffle_epi8(_mm256_castps_si256(b_f32x8), swap_adjacent_i8x32));
    sum_real_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, sum_real_f32x8);
    sum_imag_f32x8 = _mm256_fmadd_ps(a_f32x8, b_swapped_f32x8, sum_imag_f32x8);

    if (count_pairs) goto nk_dot_bf16c_haswell_cycle;

    // Flip the sign bit in every second scalar (real part: a_r*b_r - a_i*b_i)
    sum_real_f32x8 = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(sum_real_f32x8), sign_flip_i64x4));

    result->real = nk_reduce_add_f32x8_haswell_(sum_real_f32x8);
    result->imag = nk_reduce_add_f32x8_haswell_(sum_imag_f32x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_bf16c_haswell(nk_bf16c_t const *a_pairs, nk_bf16c_t const *b_pairs,
                                              nk_size_t count_pairs, nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Conjugate complex dot product: conj(a) * b
    __m128i a_bf16_i16x8, b_bf16_i16x8;
    __m256 sum_real_f32x8 = _mm256_setzero_ps();
    __m256 sum_imag_f32x8 = _mm256_setzero_ps();
    __m256i const sign_flip_i64x4 = _mm256_set1_epi64x(0x8000000000000000);
    __m256i const swap_adjacent_i8x32 = _mm256_set_epi8( //
        11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);

nk_vdot_bf16c_haswell_cycle:
    if (count_pairs < 4) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b32x4_haswell_(a_pairs, &a_vec, count_pairs);
        nk_partial_load_b32x4_haswell_(b_pairs, &b_vec, count_pairs);
        a_bf16_i16x8 = a_vec.xmm;
        b_bf16_i16x8 = b_vec.xmm;
        count_pairs = 0;
    }
    else {
        a_bf16_i16x8 = _mm_loadu_si128((__m128i const *)a_pairs);
        b_bf16_i16x8 = _mm_loadu_si128((__m128i const *)b_pairs);
        a_pairs += 4, b_pairs += 4, count_pairs -= 4;
    }

    // Convert BF16 to F32
    __m256 a_f32x8 = nk_bf16x8_to_f32x8_haswell_(a_bf16_i16x8);
    __m256 b_f32x8 = nk_bf16x8_to_f32x8_haswell_(b_bf16_i16x8);

    // Conjugate complex multiply-accumulate
    sum_real_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, sum_real_f32x8);
    __m256 b_swapped_f32x8 = _mm256_castsi256_ps(
        _mm256_shuffle_epi8(_mm256_castps_si256(b_f32x8), swap_adjacent_i8x32));
    sum_imag_f32x8 = _mm256_fmadd_ps(a_f32x8, b_swapped_f32x8, sum_imag_f32x8);

    if (count_pairs) goto nk_vdot_bf16c_haswell_cycle;

    // Flip the sign bit in every second scalar (imag part: a_r*b_i - a_i*b_r)
    sum_imag_f32x8 = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(sum_imag_f32x8), sign_flip_i64x4));

    result->real = nk_reduce_add_f32x8_haswell_(sum_real_f32x8);
    result->imag = nk_reduce_add_f32x8_haswell_(sum_imag_f32x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f16c_haswell(nk_f16c_t const *a_pairs, nk_f16c_t const *b_pairs, nk_size_t count_pairs,
                                            nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 sum_real_f32x8 = _mm256_setzero_ps();
    __m256 sum_imag_f32x8 = _mm256_setzero_ps();
    __m256i sign_flip_i64x4 = _mm256_set1_epi64x(0x8000000000000000);
    __m256i swap_adjacent_i8x32 = _mm256_set_epi8( //
        11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    while (count_pairs >= 4) {
        __m256 a_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)a_pairs));
        __m256 b_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)b_pairs));
        __m256 b_swapped_f32x8 = _mm256_castsi256_ps(
            _mm256_shuffle_epi8(_mm256_castps_si256(b_f32x8), swap_adjacent_i8x32));
        sum_real_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, sum_real_f32x8);
        sum_imag_f32x8 = _mm256_fmadd_ps(a_f32x8, b_swapped_f32x8, sum_imag_f32x8);
        count_pairs -= 4, a_pairs += 4, b_pairs += 4;
    }
    // Flip the sign bit in every second scalar before accumulation:
    sum_real_f32x8 = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(sum_real_f32x8), sign_flip_i64x4));
    nk_f32c_t tail_result;
    nk_dot_f16c_serial_(a_pairs, b_pairs, count_pairs, &tail_result);
    result->real = tail_result.real + (nk_f32_t)nk_reduce_add_f32x8_haswell_(sum_real_f32x8);
    result->imag = tail_result.imag + (nk_f32_t)nk_reduce_add_f32x8_haswell_(sum_imag_f32x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f16c_haswell(nk_f16c_t const *a_pairs, nk_f16c_t const *b_pairs, nk_size_t count_pairs,
                                             nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 sum_real_f32x8 = _mm256_setzero_ps();
    __m256 sum_imag_f32x8 = _mm256_setzero_ps();
    __m256i sign_flip_i64x4 = _mm256_set1_epi64x(0x8000000000000000);
    __m256i swap_adjacent_i8x32 = _mm256_set_epi8( //
        11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    while (count_pairs >= 4) {
        __m256 a_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)a_pairs));
        __m256 b_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)b_pairs));
        sum_real_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, sum_real_f32x8);
        b_f32x8 = _mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_castps_si256(b_f32x8), swap_adjacent_i8x32));
        sum_imag_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, sum_imag_f32x8);
        count_pairs -= 4, a_pairs += 4, b_pairs += 4;
    }
    // Flip the sign bit in every second scalar before accumulation:
    sum_imag_f32x8 = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(sum_imag_f32x8), sign_flip_i64x4));
    nk_f32c_t tail_result;
    nk_vdot_f16c_serial_(a_pairs, b_pairs, count_pairs, &tail_result);
    result->real = tail_result.real + (nk_f32_t)nk_reduce_add_f32x8_haswell_(sum_real_f32x8);
    result->imag = tail_result.imag + (nk_f32_t)nk_reduce_add_f32x8_haswell_(sum_imag_f32x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e4m3_haswell(nk_e4m3_t const *a_scalars, nk_e4m3_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 a_f32x8, b_f32x8;
    __m256 sum_f32x8 = _mm256_setzero_ps();
nk_dot_e4m3_haswell_cycle:
    if (count_scalars < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_e4m3x8_to_f32x8_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_e4m3x8_to_f32x8_haswell_(b_scalars, &b_vec, count_scalars);
        a_f32x8 = a_vec.ymm_ps;
        b_f32x8 = b_vec.ymm_ps;
        count_scalars = 0;
    }
    else {
        a_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)a_scalars));
        b_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)b_scalars));
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    sum_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, sum_f32x8);
    if (count_scalars) goto nk_dot_e4m3_haswell_cycle;
    *result = (nk_f32_t)nk_reduce_add_f32x8_haswell_(sum_f32x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_haswell(nk_e5m2_t const *a_scalars, nk_e5m2_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // E5M2 shares F16 bias; inline the free-shift unpack for the two 8-lane halves.
    __m256 first_chain_f32x8 = _mm256_setzero_ps();
    __m256 second_chain_f32x8 = _mm256_setzero_ps();
    __m128i const zero_u8x16 = _mm_setzero_si128();
    __m128i a_u8x16, b_u8x16;

nk_dot_e5m2_haswell_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_haswell_(b_scalars, &b_vec, count_scalars);
        a_u8x16 = a_vec.xmm;
        b_u8x16 = b_vec.xmm;
        count_scalars = 0;
    }
    else {
        a_u8x16 = _mm_loadu_si128((__m128i const *)a_scalars);
        b_u8x16 = _mm_loadu_si128((__m128i const *)b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }
    __m128i a_even_f16x8 = _mm_unpacklo_epi8(zero_u8x16, a_u8x16);
    __m128i a_odd_f16x8 = _mm_unpackhi_epi8(zero_u8x16, a_u8x16);
    __m128i b_even_f16x8 = _mm_unpacklo_epi8(zero_u8x16, b_u8x16);
    __m128i b_odd_f16x8 = _mm_unpackhi_epi8(zero_u8x16, b_u8x16);
    __m256 a_first_f32x8 = _mm256_cvtph_ps(a_even_f16x8);
    __m256 a_second_f32x8 = _mm256_cvtph_ps(a_odd_f16x8);
    __m256 b_first_f32x8 = _mm256_cvtph_ps(b_even_f16x8);
    __m256 b_second_f32x8 = _mm256_cvtph_ps(b_odd_f16x8);
    first_chain_f32x8 = _mm256_fmadd_ps(a_first_f32x8, b_first_f32x8, first_chain_f32x8);
    second_chain_f32x8 = _mm256_fmadd_ps(a_second_f32x8, b_second_f32x8, second_chain_f32x8);
    if (count_scalars) goto nk_dot_e5m2_haswell_cycle;

    *result = (nk_f32_t)nk_reduce_add_f32x8_haswell_(_mm256_add_ps(first_chain_f32x8, second_chain_f32x8));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e2m3_haswell(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Integer dot product for e2m3 using dual-VPSHUFB (LUT) + VPMADDUBSW (unsigned × signed).
    // Every e2m3 value × 16 is an exact integer in [-120, +120].
    // Result = i32_dot / 256.0f (exact, no rounding error).
    //
    // 32-entry LUT split into two 16-entry halves for VPSHUFB (which indexes 0-15):
    //   lut_lower[0..15]: {0,2,4,6,8,10,12,14, 16,18,20,22,24,26,28,30}
    //   lut_upper[0..15]: {32,36,40,44,48,52,56,60, 64,72,80,88,96,104,112,120}
    //
    __m256i const lut_low_u8x32 = _mm256_set_epi8(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, 30, 28, 26,
                                                  24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    __m256i const lut_high_u8x32 = _mm256_set_epi8(120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32,
                                                   120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const magnitude_mask_u8x32 = _mm256_set1_epi8(0x1F);
    __m256i const half_select_u8x32 = _mm256_set1_epi8(0x10);
    __m256i const sign_mask_u8x32 = _mm256_set1_epi8(0x20);
    __m256i const ones_i16x16 = _mm256_set1_epi16(1);
    __m256i sum_i32x8 = _mm256_setzero_si256();
    __m256i a_e2m3_u8x32, b_e2m3_u8x32;

nk_dot_e2m3_haswell_cycle:
    if (count_scalars < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x32_haswell_(b_scalars, &b_vec, count_scalars);
        a_e2m3_u8x32 = a_vec.ymm;
        b_e2m3_u8x32 = b_vec.ymm;
        count_scalars = 0;
    }
    else {
        a_e2m3_u8x32 = _mm256_loadu_si256((__m256i const *)a_scalars);
        b_e2m3_u8x32 = _mm256_loadu_si256((__m256i const *)b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }

    // The low four magnitude bits index VPSHUFB; bit four selects the table half.
    __m256i a_magnitude_u8x32 = _mm256_and_si256(a_e2m3_u8x32, magnitude_mask_u8x32);
    __m256i b_magnitude_u8x32 = _mm256_and_si256(b_e2m3_u8x32, magnitude_mask_u8x32);
    __m256i a_shuffle_index_u8x32 = _mm256_and_si256(a_magnitude_u8x32, nibble_mask_u8x32);
    __m256i b_shuffle_index_u8x32 = _mm256_and_si256(b_magnitude_u8x32, nibble_mask_u8x32);
    __m256i a_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(a_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);
    __m256i b_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(b_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);

    // Dual VPSHUFB: lookup in both halves, blend based on bit 4
    __m256i a_unsigned_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_u8x32, a_shuffle_index_u8x32),
                                                  _mm256_shuffle_epi8(lut_high_u8x32, a_shuffle_index_u8x32),
                                                  a_high_select_u8x32);
    __m256i b_unsigned_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_u8x32, b_shuffle_index_u8x32),
                                                  _mm256_shuffle_epi8(lut_high_u8x32, b_shuffle_index_u8x32),
                                                  b_high_select_u8x32);

    // Combined sign: (a ^ b) & 0x20, negate b where signs differ
    __m256i sign_combined_u8x32 = _mm256_and_si256(_mm256_xor_si256(a_e2m3_u8x32, b_e2m3_u8x32), sign_mask_u8x32);
    __m256i negate_mask_u8x32 = _mm256_cmpeq_epi8(sign_combined_u8x32, sign_mask_u8x32);
    __m256i b_negated_u8x32 = _mm256_sub_epi8(_mm256_setzero_si256(), b_unsigned_u8x32);
    __m256i b_signed_i8x32 = _mm256_blendv_epi8(b_unsigned_u8x32, b_negated_u8x32, negate_mask_u8x32);

    // Signed 16-bit pairs fit because twice the largest product is 28,800.
    __m256i products_i16x16 = _mm256_maddubs_epi16(a_unsigned_u8x32, b_signed_i8x32);
    // VPMADDWD with ones: i16 pairs → i32
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, _mm256_madd_epi16(products_i16x16, ones_i16x16));

    if (count_scalars) goto nk_dot_e2m3_haswell_cycle;
    *result = (nk_f32_t)nk_reduce_add_i32x8_haswell_(sum_i32x8) / 256.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e3m2_haswell(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Integer dot product for e3m2 using dual-VPSHUFB (low-byte LUT) + VPMADDWD (i16 × i16 → i32).
    // Every e3m2 value × 16 is an exact integer, but magnitudes reach 448, requiring i16.
    // Result = i32_dot / 256.0f (exact, no rounding error).
    //
    // Split the magnitude table for two byte shuffles; indices 28–31 also need a high byte.
    //
    __m256i const lut_low_byte_first_u8x32 = _mm256_set_epi8(  //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0, //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __m256i const lut_low_byte_second_u8x32 = _mm256_set_epi8(                                                    //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32, //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const magnitude_mask_u8x32 = _mm256_set1_epi8(0x1F);
    __m256i const half_select_u8x32 = _mm256_set1_epi8(0x10);
    __m256i const sign_mask_u8x32 = _mm256_set1_epi8(0x20);
    __m256i const high_threshold_u8x32 = _mm256_set1_epi8(27);
    __m256i const ones_u8x32 = _mm256_set1_epi8(1);
    __m256i const ones_i16x16 = _mm256_set1_epi16(1);
    __m256i sum_i32x8 = _mm256_setzero_si256();
    __m256i a_e3m2_u8x32, b_e3m2_u8x32;

nk_dot_e3m2_haswell_cycle:
    if (count_scalars < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x32_haswell_(b_scalars, &b_vec, count_scalars);
        a_e3m2_u8x32 = a_vec.ymm;
        b_e3m2_u8x32 = b_vec.ymm;
        count_scalars = 0;
    }
    else {
        a_e3m2_u8x32 = _mm256_loadu_si256((__m256i const *)a_scalars);
        b_e3m2_u8x32 = _mm256_loadu_si256((__m256i const *)b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }

    // Extract 5-bit magnitude, split into low 4 bits and bit 4
    __m256i a_magnitude_u8x32 = _mm256_and_si256(a_e3m2_u8x32, magnitude_mask_u8x32);
    __m256i b_magnitude_u8x32 = _mm256_and_si256(b_e3m2_u8x32, magnitude_mask_u8x32);
    __m256i a_shuffle_index_u8x32 = _mm256_and_si256(a_magnitude_u8x32, nibble_mask_u8x32);
    __m256i b_shuffle_index_u8x32 = _mm256_and_si256(b_magnitude_u8x32, nibble_mask_u8x32);
    __m256i a_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(a_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);
    __m256i b_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(b_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);

    // Dual VPSHUFB: lookup low bytes in both halves, blend based on bit 4
    __m256i a_low_byte_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_byte_first_u8x32, a_shuffle_index_u8x32),
                                                  _mm256_shuffle_epi8(lut_low_byte_second_u8x32, a_shuffle_index_u8x32),
                                                  a_high_select_u8x32);
    __m256i b_low_byte_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_byte_first_u8x32, b_shuffle_index_u8x32),
                                                  _mm256_shuffle_epi8(lut_low_byte_second_u8x32, b_shuffle_index_u8x32),
                                                  b_high_select_u8x32);

    // High byte: 1 iff magnitude >= 28 (signed compare safe: 27 < 128)
    __m256i a_high_byte_u8x32 = _mm256_and_si256(_mm256_cmpgt_epi8(a_magnitude_u8x32, high_threshold_u8x32),
                                                 ones_u8x32);
    __m256i b_high_byte_u8x32 = _mm256_and_si256(_mm256_cmpgt_epi8(b_magnitude_u8x32, high_threshold_u8x32),
                                                 ones_u8x32);

    // Interleave low and high bytes into i16 (little-endian: low byte first)
    __m256i a_low_i16x16 = _mm256_unpacklo_epi8(a_low_byte_u8x32, a_high_byte_u8x32);
    __m256i a_high_i16x16 = _mm256_unpackhi_epi8(a_low_byte_u8x32, a_high_byte_u8x32);
    __m256i b_low_i16x16 = _mm256_unpacklo_epi8(b_low_byte_u8x32, b_high_byte_u8x32);
    __m256i b_high_i16x16 = _mm256_unpackhi_epi8(b_low_byte_u8x32, b_high_byte_u8x32);

    // Combined sign: (a ^ b) & 0x20, widen to i16 via unpack, create +1/-1 sign vector
    __m256i sign_combined_u8x32 = _mm256_and_si256(_mm256_xor_si256(a_e3m2_u8x32, b_e3m2_u8x32), sign_mask_u8x32);
    __m256i negate_mask_u8x32 = _mm256_cmpeq_epi8(sign_combined_u8x32, sign_mask_u8x32);
    __m256i negate_low_i16x16 = _mm256_unpacklo_epi8(negate_mask_u8x32, negate_mask_u8x32);
    __m256i negate_high_i16x16 = _mm256_unpackhi_epi8(negate_mask_u8x32, negate_mask_u8x32);
    __m256i sign_low_i16x16 = _mm256_or_si256(negate_low_i16x16, ones_i16x16);
    __m256i sign_high_i16x16 = _mm256_or_si256(negate_high_i16x16, ones_i16x16);
    __m256i b_signed_low_i16x16 = _mm256_sign_epi16(b_low_i16x16, sign_low_i16x16);
    __m256i b_signed_high_i16x16 = _mm256_sign_epi16(b_high_i16x16, sign_high_i16x16);

    // VPMADDWD: a_unsigned_i16 × b_signed_i16 → i32 accumulator
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, _mm256_madd_epi16(a_low_i16x16, b_signed_low_i16x16));
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, _mm256_madd_epi16(a_high_i16x16, b_signed_high_i16x16));

    if (count_scalars) goto nk_dot_e3m2_haswell_cycle;
    *result = (nk_f32_t)nk_reduce_add_i32x8_haswell_(sum_i32x8) / 256.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e2m1_haswell(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_state_e2m1x64_haswell_t state;
    nk_dot_init_e2m1x64_haswell(&state);
    nk_b256_vec_t a_vec, b_vec;
    for (; n >= 64; n -= 64, a += 32, b += 32) {
        a_vec.ymm = _mm256_loadu_si256((__m256i const *)a);
        b_vec.ymm = _mm256_loadu_si256((__m256i const *)b);
        nk_dot_update_e2m1x64_haswell(&state, a_vec, b_vec, 0, 64);
    }
    if (n) {
        nk_partial_load_b4x64_haswell_(a, &a_vec, n);
        nk_partial_load_b4x64_haswell_(b, &b_vec, n);
        nk_dot_update_e2m1x64_haswell(&state, a_vec, b_vec, 0, n);
    }
    *result = (nk_f32_t)nk_reduce_add_i32x8_haswell_(state.sum_i32x8) * 0.25f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_i8_haswell(nk_i8_t const *a_scalars, nk_i8_t const *b_scalars, nk_size_t count_scalars,
                                          nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256i sum_low_i32x8 = _mm256_setzero_si256();
    __m256i sum_high_i32x8 = _mm256_setzero_si256();
    nk_size_t idx_scalars = 0;
    // Use two 128-bit loads instead of 256-bit load + extract to avoid Port 5 contention.
    // VEXTRACTI128 uses Port 5; two smaller loads use Port 2/3 (2 ports available).
    for (; idx_scalars + 32 <= count_scalars; idx_scalars += 32) {
        __m128i a_low_i8x16 = _mm_loadu_si128((__m128i const *)(a_scalars + idx_scalars));
        __m128i a_high_i8x16 = _mm_loadu_si128((__m128i const *)(a_scalars + idx_scalars + 16));
        __m128i b_low_i8x16 = _mm_loadu_si128((__m128i const *)(b_scalars + idx_scalars));
        __m128i b_high_i8x16 = _mm_loadu_si128((__m128i const *)(b_scalars + idx_scalars + 16));
        // Upcast `int8` to `int16` - no extracts needed
        __m256i a_low_i16x16 = _mm256_cvtepi8_epi16(a_low_i8x16);
        __m256i a_high_i16x16 = _mm256_cvtepi8_epi16(a_high_i8x16);
        __m256i b_low_i16x16 = _mm256_cvtepi8_epi16(b_low_i8x16);
        __m256i b_high_i16x16 = _mm256_cvtepi8_epi16(b_high_i8x16);
        // Multiply and accumulate at `int16` level, accumulate at `int32` level
        sum_low_i32x8 = _mm256_add_epi32(sum_low_i32x8, _mm256_madd_epi16(a_low_i16x16, b_low_i16x16));
        sum_high_i32x8 = _mm256_add_epi32(sum_high_i32x8, _mm256_madd_epi16(a_high_i16x16, b_high_i16x16));
    }
    nk_u32_t sum = (nk_u32_t)nk_reduce_add_i32x8_haswell_(_mm256_add_epi32(sum_low_i32x8, sum_high_i32x8));
    for (; idx_scalars < count_scalars; ++idx_scalars)
        sum += (nk_u32_t)(a_scalars[idx_scalars] * b_scalars[idx_scalars]);
    *result = (nk_i32_t)sum;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u8_haswell(nk_u8_t const *a_scalars, nk_u8_t const *b_scalars, nk_size_t count_scalars,
                                          nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256i sum_low_i32x8 = _mm256_setzero_si256();
    __m256i sum_high_i32x8 = _mm256_setzero_si256();
    __m256i const zeros_i8x32 = _mm256_setzero_si256();
    nk_size_t idx_scalars = 0;
    for (; idx_scalars + 32 <= count_scalars; idx_scalars += 32) {
        __m256i a_u8x32 = _mm256_loadu_si256((__m256i const *)(a_scalars + idx_scalars));
        __m256i b_u8x32 = _mm256_loadu_si256((__m256i const *)(b_scalars + idx_scalars));
        // Upcast `uint8` to `int16`. Unpacking is faster than extracts.
        __m256i a_low_i16x16 = _mm256_unpacklo_epi8(a_u8x32, zeros_i8x32);
        __m256i a_high_i16x16 = _mm256_unpackhi_epi8(a_u8x32, zeros_i8x32);
        __m256i b_low_i16x16 = _mm256_unpacklo_epi8(b_u8x32, zeros_i8x32);
        __m256i b_high_i16x16 = _mm256_unpackhi_epi8(b_u8x32, zeros_i8x32);
        // Multiply and accumulate at `int16` level, accumulate at `int32` level
        sum_low_i32x8 = _mm256_add_epi32(sum_low_i32x8, _mm256_madd_epi16(a_low_i16x16, b_low_i16x16));
        sum_high_i32x8 = _mm256_add_epi32(sum_high_i32x8, _mm256_madd_epi16(a_high_i16x16, b_high_i16x16));
    }
    nk_u32_t sum = (nk_u32_t)nk_reduce_add_i32x8_haswell_(_mm256_add_epi32(sum_low_i32x8, sum_high_i32x8));
    for (; idx_scalars < count_scalars; ++idx_scalars) sum += (nk_u32_t)a_scalars[idx_scalars] * b_scalars[idx_scalars];
    *result = sum;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_i4_haswell(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // i4 values are packed as nibbles: two 4-bit signed values per byte.
    //
    // Algorithm: For signed i4, we use an algebraic transformation (similar to Ice Lake).
    // Let ax, bx be the unsigned [0,15] representation of signed values a, b in [-8,7].
    // Then: a = ax - 8, b = bx - 8 (the XOR trick gives signed = (unsigned ^ 8) - 8)
    // So: a * b = (ax - 8)(bx - 8) = ax * bx - 8 * ax - 8 * bx + 64
    //
    // We compute ax * bx using widening multiply, then apply the correction:
    //   signed_dot = unsigned_dot - 8 * (sum_ax + sum_bx) + 64 * n
    //
    // Optimization: Process 16 bytes (32 nibbles) per iteration and use SAD for correction sums.
    // Benchmark shows 16-byte approach is 2× faster than 8-byte (10.7 GB/s vs 5.3 GB/s).
    // Better ILP and amortized loop overhead with wider operations.
    //
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    __m128i const nibble_mask_u8x16 = _mm_set1_epi8(0x0F);
    __m128i const xor_mask_u8x16 = _mm_set1_epi8(0x08);
    __m128i const zeros_u8x16 = _mm_setzero_si128();
    __m256i sum_cd_i32x8 = _mm256_setzero_si256();
    __m128i sum_cx_i64x2 = _mm_setzero_si128(); // Use i64 for SAD results
    __m128i sum_dx_i64x2 = _mm_setzero_si128();
    __m128i a_i4x32, b_i4x32;

nk_dot_i4_haswell_cycle:
    // Process 16 bytes (32 nibbles) per iteration
    if (n_bytes < 16) {
        // Zero-padded partial load: zero nibbles XOR 8 = 8, which contributes to cd_dot
        // and correction sums. Extend `n` to cover padding so `+64*n` cancels it out.
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n_bytes);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n_bytes);
        a_i4x32 = a_vec.xmm;
        b_i4x32 = b_vec.xmm;
        n += (16 - n_bytes) * 2;
        n_bytes = 0;
    }
    else {
        a_i4x32 = _mm_loadu_si128((__m128i const *)a); // Load full 16 bytes
        b_i4x32 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    // Extract low and high nibbles
    __m128i a_low_u8x16 = _mm_and_si128(a_i4x32, nibble_mask_u8x16);
    __m128i a_high_u8x16 = _mm_and_si128(_mm_srli_epi16(a_i4x32, 4), nibble_mask_u8x16);
    __m128i b_low_u8x16 = _mm_and_si128(b_i4x32, nibble_mask_u8x16);
    __m128i b_high_u8x16 = _mm_and_si128(_mm_srli_epi16(b_i4x32, 4), nibble_mask_u8x16);

    // XOR with 8 to get cx, dx values for the algebraic transformation
    __m128i c_low_u8x16 = _mm_xor_si128(a_low_u8x16, xor_mask_u8x16);
    __m128i c_high_u8x16 = _mm_xor_si128(a_high_u8x16, xor_mask_u8x16);
    __m128i d_low_u8x16 = _mm_xor_si128(b_low_u8x16, xor_mask_u8x16);
    __m128i d_high_u8x16 = _mm_xor_si128(b_high_u8x16, xor_mask_u8x16);

    // Widen u8 to i16 and multiply using MADD (2× instead of 4×)
    __m256i c_low_i16x16 = _mm256_cvtepu8_epi16(c_low_u8x16);
    __m256i c_high_i16x16 = _mm256_cvtepu8_epi16(c_high_u8x16);
    __m256i d_low_i16x16 = _mm256_cvtepu8_epi16(d_low_u8x16);
    __m256i d_high_i16x16 = _mm256_cvtepu8_epi16(d_high_u8x16);

    // Multiply i16 × i16 and accumulate to i32 using MADD
    sum_cd_i32x8 = _mm256_add_epi32(sum_cd_i32x8, _mm256_madd_epi16(c_low_i16x16, d_low_i16x16));
    sum_cd_i32x8 = _mm256_add_epi32(sum_cd_i32x8, _mm256_madd_epi16(c_high_i16x16, d_high_i16x16));

    // Optimization: Use SAD for correction sums (5cy vs 24cy for 8× widenings)
    // PSADBW sums 8× u8 values to a single i64 in each 64-bit lane
    sum_cx_i64x2 = _mm_add_epi64(sum_cx_i64x2, _mm_sad_epu8(c_low_u8x16, zeros_u8x16));
    sum_cx_i64x2 = _mm_add_epi64(sum_cx_i64x2, _mm_sad_epu8(c_high_u8x16, zeros_u8x16));
    sum_dx_i64x2 = _mm_add_epi64(sum_dx_i64x2, _mm_sad_epu8(d_low_u8x16, zeros_u8x16));
    sum_dx_i64x2 = _mm_add_epi64(sum_dx_i64x2, _mm_sad_epu8(d_high_u8x16, zeros_u8x16));

    if (n_bytes) goto nk_dot_i4_haswell_cycle;

    // Reduce and apply algebraic correction
    nk_i32_t cd_dot = nk_reduce_add_i32x8_haswell_(sum_cd_i32x8);

    // Extract SAD results (already summed across 8 bytes per lane)
    nk_i64_t cx_sum = (nk_i64_t)_mm_extract_epi64(sum_cx_i64x2, 0) + (nk_i64_t)_mm_extract_epi64(sum_cx_i64x2, 1);
    nk_i64_t dx_sum = (nk_i64_t)_mm_extract_epi64(sum_dx_i64x2, 0) + (nk_i64_t)_mm_extract_epi64(sum_dx_i64x2, 1);

    *result = (nk_i32_t)(cd_dot - 8 * (cx_sum + dx_sum) + 64 * (nk_i64_t)n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u4_haswell(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // u4 values are packed as nibbles: two 4-bit unsigned values per byte.
    // Values are ∈ [0,15], so we can use direct unpacking and multiplication.
    //
    // Optimization: Process 16 bytes (32 nibbles) per iteration for better ILP.
    // Benchmark shows 16-byte approach provides best performance.
    //
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    __m128i const nibble_mask_u8x16 = _mm_set1_epi8(0x0F);
    __m256i sum_i32x8 = _mm256_setzero_si256();
    __m128i a_u4x32, b_u4x32;

nk_dot_u4_haswell_cycle:
    // Process 16 bytes (32 nibbles) per iteration
    if (n_bytes < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n_bytes);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n_bytes);
        a_u4x32 = a_vec.xmm;
        b_u4x32 = b_vec.xmm;
        n_bytes = 0;
    }
    else {
        a_u4x32 = _mm_loadu_si128((__m128i const *)a); // Load full 16 bytes
        b_u4x32 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    // Extract low and high nibbles
    __m128i a_low_u8x16 = _mm_and_si128(a_u4x32, nibble_mask_u8x16);
    __m128i a_high_u8x16 = _mm_and_si128(_mm_srli_epi16(a_u4x32, 4), nibble_mask_u8x16);
    __m128i b_low_u8x16 = _mm_and_si128(b_u4x32, nibble_mask_u8x16);
    __m128i b_high_u8x16 = _mm_and_si128(_mm_srli_epi16(b_u4x32, 4), nibble_mask_u8x16);

    // Widen u8 to i16
    __m256i a_low_i16x16 = _mm256_cvtepu8_epi16(a_low_u8x16);
    __m256i a_high_i16x16 = _mm256_cvtepu8_epi16(a_high_u8x16);
    __m256i b_low_i16x16 = _mm256_cvtepu8_epi16(b_low_u8x16);
    __m256i b_high_i16x16 = _mm256_cvtepu8_epi16(b_high_u8x16);

    // Multiply i16 × i16 and accumulate to i32 using MADD
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, _mm256_madd_epi16(a_low_i16x16, b_low_i16x16));
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, _mm256_madd_epi16(a_high_i16x16, b_high_i16x16));

    if (n_bytes) goto nk_dot_u4_haswell_cycle;

    *result = (nk_u32_t)nk_reduce_add_i32x8_haswell_(sum_i32x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u1_haswell(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n_bits / NUMKONG_BITS_PER_BYTE;
    nk_u32_t dot = 0;
    for (; n_bytes >= 8; n_bytes -= 8, a += 8, b += 8)
        dot += (nk_u32_t)_mm_popcnt_u64(*(nk_u64_t const *)a & *(nk_u64_t const *)b);
    for (; n_bytes; --n_bytes, ++a, ++b) dot += (nk_u32_t)_mm_popcnt_u32(*a & *b);
    *result = dot;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_nvfp4_haswell(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_dot_state_nvfp4x128_haswell_t state;
    nk_dot_operand_nvfp4x128_haswell_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_init_nvfp4x128_haswell(&state);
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
        nk_dot_update_nvfp4x128_haswell(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_finalize_nvfp4x128_haswell(&state, &state, &state, &state, n, &sums_vec);
    *result = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_mxfp4_haswell(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_state_ue8m0_haswell_t state;
    nk_dot_operand_ue8m0_f32x128_haswell_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_init_ue8m0_haswell(&state);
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
        nk_dot_update_ue8m0_f32x128_haswell(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_finalize_ue8m0_haswell(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_haswell_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_haswell(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_state_ue8m0_haswell_t state;
    nk_dot_operand_ue8m0_f32x128_haswell_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_init_ue8m0_haswell(&state);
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
        nk_dot_update_ue8m0_f32x128_haswell(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_finalize_ue8m0_haswell(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_haswell_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_haswell(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_state_ue8m0_haswell_t state;
    nk_dot_operand_ue8m0_f32x128_haswell_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_init_ue8m0_haswell(&state);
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
        nk_dot_update_ue8m0_f32x128_haswell(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_finalize_ue8m0_haswell(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_haswell_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_haswell(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_state_ue8m0_haswell_t state;
    nk_dot_operand_ue8m0_f32x128_haswell_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_init_ue8m0_haswell(&state);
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
        nk_dot_update_ue8m0_f32x128_haswell(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_finalize_ue8m0_haswell(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_haswell_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_haswell(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_state_ue8m0_haswell_t state;
    nk_dot_operand_ue8m0_f32x128_haswell_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_init_ue8m0_haswell(&state);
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
        nk_dot_update_ue8m0_f32x128_haswell(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_finalize_ue8m0_haswell(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_haswell_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_nvfp4_haswell(            //
    nk_nvfp4_cref_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(count, nk_nvfp4_k);
    // Sums dot the run with ones and squares dot it with itself; other strides step one block
    nk_dot_state_nvfp4x128_haswell_t sum_state, sumsq_state;
    nk_dot_operand_nvfp4x128_haswell_t ones_operand, operand;
    nk_b128_vec_t sums_vec;
    nk_nvfp4x128_ones_haswell_(&ones_operand);
    nk_dot_init_nvfp4x128_haswell(&sum_state), nk_dot_init_nvfp4x128_haswell(&sumsq_state);
    nk_size_t const step_dimensions = stride == 8 ? 128 : 16;
    for (nk_size_t dimensions = 0; dimensions < count; dimensions += step_dimensions) {
        nk_size_t const active_dimensions = count - dimensions < step_dimensions ? count - dimensions : step_dimensions;
        nk_nvfp4_cref_t source;
        source.elements = data->elements + dimensions / 16 * stride;
        source.scales = data->scales + dimensions / 16 * (stride / 8), source.tensor_scale = data->tensor_scale;
        if (active_dimensions == 128) nk_load_nvfp4x128_haswell_(source, &operand);
        else nk_partial_load_nvfp4x128_haswell_(source, &operand, active_dimensions);
        nk_dot_update_nvfp4x128_haswell(&sum_state, operand, ones_operand, dimensions, active_dimensions);
        nk_dot_update_nvfp4x128_haswell(&sumsq_state, operand, operand, dimensions, active_dimensions);
    }
    nk_dot_finalize_nvfp4x128_haswell(&sum_state, &sumsq_state, &sum_state, &sumsq_state, count, &sums_vec);
    *sum_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], data->tensor_scale, NUMKONG_NULL);
    *sumsq_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], data->tensor_scale, data->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE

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
#endif // NUMKONG_DOT_HASWELL_H
