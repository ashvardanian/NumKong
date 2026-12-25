/**
 *  @file include/numkong/dot/skylake.h
 *  @author Ash Vardanian
 *  @date October 7, 2023
 *  @brief SIMD-accelerated dot products for Skylake.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_skylake_instructions Key AVX-512 Instructions
 *
 *  @verbatim
 *  Intrinsic             Instruction                  Skylake-X  Genoa
 *  _mm512_madd_epi16     VPMADDWD (ZMM, ZMM, ZMM)     5cy @ p05  3cy @ p01
 *  _mm512_add_epi32      VPADDD (ZMM, ZMM, ZMM)       1cy @ p05  1cy @ p0123
 *  _mm512_fmadd_ps       VFMADD132PS (ZMM, ZMM, ZMM)  4cy @ p05  4cy @ p01
 *  _mm512_cvtepi8_epi16  VPMOVSXBW (ZMM, YMM)         3cy @ p5   4cy @ p12
 *  @endverbatim
 *
 *  Skylake-X server chips feature dual 512-bit FMA units on ports 0 and 5, enabling 0.5cy
 *  throughput for VFMADD and arithmetic operations. Client Skylake variants have only one FMA unit
 *  with 1cy throughput. Without VNNI support, integer dot products use VPMADDWD for i16 pair
 *  multiplication with i32 accumulation.
 *
 *  @section dot_skylake_stateful Stateful Streaming Logic
 *
 *  To build memory-optimal tiled algorithms, this file defines following structures and
 *  force-inlined @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_f64x8 state with Dot2 stable dot-products,
 *  - nk_dot_f32x8 state with double-precision numerics,
 *  - nk_dot_through_f32 state for 16-bit float inputs with single-precision numerics.
 *
 *  @code{.c}
 *  nk_dot_f64x8_state_skylake_t state_first, state_second, state_third, state_fourth;
 *  nk_b512_vec_t query_f64x8, target_first_f64x8, target_second_f64x8, target_third_f64x8, target_fourth_f64x8;
 *  nk_dot_f64x8_init_skylake(&state_first);
 *  nk_dot_f64x8_init_skylake(&state_second);
 *  nk_dot_f64x8_init_skylake(&state_third);
 *  nk_dot_f64x8_init_skylake(&state_fourth);
 *  for (nk_size_t index = 0; index + 8 <= depth; index += 8) {
 *      query_f64x8.zmm_pd = _mm512_loadu_pd(query_ptr + index);
 *      target_first_f64x8.zmm_pd = _mm512_loadu_pd(target_first_ptr + index);
 *      target_second_f64x8.zmm_pd = _mm512_loadu_pd(target_second_ptr + index);
 *      target_third_f64x8.zmm_pd = _mm512_loadu_pd(target_third_ptr + index);
 *      target_fourth_f64x8.zmm_pd = _mm512_loadu_pd(target_fourth_ptr + index);
 *      nk_dot_f64x8_update_skylake(&state_first, query_f64x8, target_first_f64x8, index, 8);
 *      nk_dot_f64x8_update_skylake(&state_second, query_f64x8, target_second_f64x8, index, 8);
 *      nk_dot_f64x8_update_skylake(&state_third, query_f64x8, target_third_f64x8, index, 8);
 *      nk_dot_f64x8_update_skylake(&state_fourth, query_f64x8, target_fourth_f64x8, index, 8);
 *  }
 *  nk_b256_vec_t results_f64x4;
 *  nk_dot_f64x8_finalize_skylake(&state_first, &state_second, &state_third, &state_fourth, depth, &results_f64x4);
 *  @endcode
 *
 *  Smaller float types like f16 and bf16 on Skylake use ISA-specific upcasting to f32 combined with
 *  native FMA instructions, sharing the @c nk_dot_through_f32 accumulation logic:
 *
 *  @code{.c}
 *  nk_dot_through_f32_state_skylake_t_ state_first, state_second, state_third, state_fourth;
 *  nk_b512_vec_t query_f32x16, target_first_f32x16, target_second_f32x16, target_third_f32x16, target_fourth_f32x16;
 *  nk_dot_through_f32_init_skylake_(&state_first);
 *  nk_dot_through_f32_init_skylake_(&state_second);
 *  nk_dot_through_f32_init_skylake_(&state_third);
 *  nk_dot_through_f32_init_skylake_(&state_fourth);
 *  for (nk_size_t index = 0; index + 16 <= depth; index += 16) {
 *      nk_load_f16x16_to_f32x16_skylake_(query_ptr + index, &query_f32x16);
 *      nk_load_f16x16_to_f32x16_skylake_(target_first_ptr + index, &target_first_f32x16);
 *      nk_load_f16x16_to_f32x16_skylake_(target_second_ptr + index, &target_second_f32x16);
 *      nk_load_f16x16_to_f32x16_skylake_(target_third_ptr + index, &target_third_f32x16);
 *      nk_load_f16x16_to_f32x16_skylake_(target_fourth_ptr + index, &target_fourth_f32x16);
 *      nk_dot_through_f32_update_skylake_(&state_first, query_f32x16, target_first_f32x16, index, 16);
 *      nk_dot_through_f32_update_skylake_(&state_second, query_f32x16, target_second_f32x16, index, 16);
 *      nk_dot_through_f32_update_skylake_(&state_third, query_f32x16, target_third_f32x16, index, 16);
 *      nk_dot_through_f32_update_skylake_(&state_fourth, query_f32x16, target_fourth_f32x16, index, 16);
 *  }
 *  nk_b128_vec_t results_f32x4;
 *  nk_dot_through_f32_finalize_skylake_(&state_first, &state_second, &state_third, &state_fourth,
 *      depth, &results_f32x4);
 *  @endcode
 */
#ifndef NUMKONG_DOT_SKYLAKE_H
#define NUMKONG_DOT_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/cast/skylake.h"   // `nk_bf16x16_to_f32x16_skylake_`
#include "numkong/reduce/skylake.h" // `nk_reduce_add_f32x16_skylake_`
#include "numkong/dot/haswell.h"    // `nk_dot_stable_sum_f64x4_haswell_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

/** Compensated horizontal sum of 8 f64 lanes via TwoSum tree reduction. */
NUMKONG_INLINE nk_f64_t nk_dot_stable_sum_f64x8_skylake_(__m512d sum_f64x8, __m512d compensation_f64x8) {
    // Zero the compensation lanes that overflow leaves beside infinite sums. The TwoSum of
    // `nk_dot2_f64x8_skylake_` makes them -inf at the addition that overflows, then NaN.
    __mmask8 const finite_m8 = _mm512_cmp_pd_mask(_mm512_abs_pd(compensation_f64x8), _mm512_set1_pd(NUMKONG_F64_INF),
                                                  _CMP_LT_OQ);
    compensation_f64x8 = _mm512_maskz_mov_pd(finite_m8, compensation_f64x8);
    // Stage 0: TwoSum merge of sum + compensation (8-wide)
    __m512d tentative_sum_f64x8 = _mm512_add_pd(sum_f64x8, compensation_f64x8);
    __m512d virtual_addend_f64x8 = _mm512_sub_pd(tentative_sum_f64x8, sum_f64x8);
    __m512d rounding_error_f64x8 = _mm512_add_pd(
        _mm512_sub_pd(sum_f64x8, _mm512_sub_pd(tentative_sum_f64x8, virtual_addend_f64x8)),
        _mm512_sub_pd(compensation_f64x8, virtual_addend_f64x8));

    // Stage 1: TwoSum halving 8 → 4
    __m256d lower_sum_f64x4 = _mm512_castpd512_pd256(tentative_sum_f64x8);
    __m256d upper_sum_f64x4 = _mm512_extractf64x4_pd(tentative_sum_f64x8, 1);
    __m256d tentative_sum_f64x4 = _mm256_add_pd(lower_sum_f64x4, upper_sum_f64x4);
    __m256d virtual_addend_f64x4 = _mm256_sub_pd(tentative_sum_f64x4, lower_sum_f64x4);
    __m256d rounding_error_f64x4 = _mm256_add_pd(
        _mm256_sub_pd(lower_sum_f64x4, _mm256_sub_pd(tentative_sum_f64x4, virtual_addend_f64x4)),
        _mm256_sub_pd(upper_sum_f64x4, virtual_addend_f64x4));
    __m256d lower_error_f64x4 = _mm512_castpd512_pd256(rounding_error_f64x8);
    __m256d upper_error_f64x4 = _mm512_extractf64x4_pd(rounding_error_f64x8, 1);
    __m256d accumulated_error_f64x4 = _mm256_add_pd(_mm256_add_pd(lower_error_f64x4, upper_error_f64x4),
                                                    rounding_error_f64x4);

    // Stages 2-3: Delegate to Haswell for 4→2→1 reduction
    return nk_dot_stable_sum_f64x4_haswell_(tentative_sum_f64x4, accumulated_error_f64x4);
}

/** Dot2 step, sum += a × b, mirroring @c nk_dot2_f64_serial_: TwoProd through FMA, then a masked
 *  Neumaier TwoSum, which subtracts the larger operand first. */
NUMKONG_INLINE void nk_dot2_f64x8_skylake_(__m512d *sum_f64x8, __m512d *compensation_f64x8, __m512d a_f64x8,
                                           __m512d b_f64x8) {
    __m512d product_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    __m512d product_error_f64x8 = _mm512_fmsub_pd(a_f64x8, b_f64x8, product_f64x8);
    __m512d tentative_sum_f64x8 = _mm512_add_pd(*sum_f64x8, product_f64x8);
    __mmask8 sum_ge_product_m8 = _mm512_cmp_pd_mask(_mm512_abs_pd(*sum_f64x8), _mm512_abs_pd(product_f64x8),
                                                    _CMP_GE_OQ);
    __m512d virtual_addend_f64x8 = _mm512_sub_pd(tentative_sum_f64x8, product_f64x8);
    virtual_addend_f64x8 = _mm512_mask_sub_pd(virtual_addend_f64x8, sum_ge_product_m8, tentative_sum_f64x8, *sum_f64x8);
    __m512d sum_error_f64x8 = _mm512_sub_pd(*sum_f64x8, virtual_addend_f64x8);
    sum_error_f64x8 = _mm512_mask_sub_pd(sum_error_f64x8, sum_ge_product_m8, product_f64x8, virtual_addend_f64x8);
    *sum_f64x8 = tentative_sum_f64x8;
    *compensation_f64x8 = _mm512_add_pd(*compensation_f64x8, _mm512_add_pd(sum_error_f64x8, product_error_f64x8));
}

#pragma region F32 and F64 Floats

/**
 *  @brief Internal helper state for dot-products of low-precision types, where 32-bit
 *      accumulation is enough.
 *  @sa nk_dot_bf16x32_state_skylake_t
 */
typedef struct nk_dot_through_f32_state_skylake_t_ {
    __m512 sum_f32x16;
} nk_dot_through_f32_state_skylake_t_;

/**
 *  @brief Initializes 32-bit accumulators for low-precision dot-products.
 *  @sa nk_dot_bf16x32_init_skylake
 */
NUMKONG_INLINE void nk_dot_through_f32_init_skylake_(nk_dot_through_f32_state_skylake_t_ *state) {
    state->sum_f32x16 = _mm512_setzero_ps();
}

/**
 *  @brief Fuses 32-bit multiplication and accumulation for low-precision dot-products.
 *  @sa nk_dot_bf16x32_update_skylake, nk_dot_e5m2x64_update_skylake_
 */
NUMKONG_INLINE void nk_dot_through_f32_update_skylake_(nk_dot_through_f32_state_skylake_t_ *state, nk_b512_vec_t a,
                                                       nk_b512_vec_t b, nk_size_t depth_offset,
                                                       nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->sum_f32x16 = _mm512_fmadd_ps(a.zmm_ps, b.zmm_ps, state->sum_f32x16);
}

/** Loads 16 E5M2 codes as F16, whose high byte each code matches, for a pack to store. */
NUMKONG_INLINE void nk_load_e5m2x16_to_f16x16_skylake_(void const *src, nk_b256_vec_t *dst) {
    dst->ymm = _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((__m128i const *)src)), 8);
}

NUMKONG_INLINE void nk_partial_load_e5m2x16_to_f16x16_skylake_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_skylake_(src, &codes_vec, n);
    dst->ymm = _mm256_slli_epi16(_mm256_cvtepu8_epi16(codes_vec.xmm), 8);
}

/** Loads 16 E5M2 codes as F32, through the same F16 bit pattern. */
NUMKONG_INLINE void nk_load_e5m2x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst) {
    nk_b256_vec_t codes_vec;
    nk_load_e5m2x16_to_f16x16_skylake_(src, &codes_vec);
    dst->zmm_ps = _mm512_cvtph_ps(codes_vec.ymm);
}

/** E5M2 byte-batched update: consumes 64 raw E5M2 bytes per call and widens inline. Two independent
 *  FMA chains (each 2-deep) merge into the single state accumulator at exit. Keeps register
 *  pressure at one __m512 across calls while breaking the FMA dep chain. */
NUMKONG_INLINE void nk_dot_e5m2x64_update_skylake_(nk_dot_through_f32_state_skylake_t_ *state, nk_b512_vec_t a_bytes,
                                                   nk_b512_vec_t b_bytes, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m512i const zero_u8x64 = _mm512_setzero_si512();
    __m512i a_even_f16x32 = _mm512_unpacklo_epi8(zero_u8x64, a_bytes.zmm);
    __m512i a_odd_f16x32 = _mm512_unpackhi_epi8(zero_u8x64, a_bytes.zmm);
    __m512i b_even_f16x32 = _mm512_unpacklo_epi8(zero_u8x64, b_bytes.zmm);
    __m512i b_odd_f16x32 = _mm512_unpackhi_epi8(zero_u8x64, b_bytes.zmm);
    __m512 a_first_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(a_even_f16x32));
    __m512 a_second_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(a_even_f16x32, 1));
    __m512 a_third_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(a_odd_f16x32));
    __m512 a_fourth_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(a_odd_f16x32, 1));
    __m512 b_first_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(b_even_f16x32));
    __m512 b_second_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(b_even_f16x32, 1));
    __m512 b_third_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(b_odd_f16x32));
    __m512 b_fourth_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(b_odd_f16x32, 1));
    __m512 first_chain_f32x16 = _mm512_mul_ps(a_first_f32x16, b_first_f32x16);
    __m512 second_chain_f32x16 = _mm512_mul_ps(a_second_f32x16, b_second_f32x16);
    first_chain_f32x16 = _mm512_fmadd_ps(a_third_f32x16, b_third_f32x16, first_chain_f32x16);
    second_chain_f32x16 = _mm512_fmadd_ps(a_fourth_f32x16, b_fourth_f32x16, second_chain_f32x16);
    state->sum_f32x16 = _mm512_add_ps(state->sum_f32x16, _mm512_add_ps(first_chain_f32x16, second_chain_f32x16));
}

/**
 *  @brief Finalizes 4x low-precision dot-products placing them into 4x consecutive 32-bit slots.
 *  @sa nk_dot_bf16x32_finalize_skylake
 *
 *  The goal of this kernel is simple - compute 4x horizontal reductions, each involing 16x
 *  floats. The lack of vectorized horizontal instruction implies many consecutive shuffles
 *  producing a tree-like reduction. This kernel allow combinding some of those operations between
 *  different dot products.
 */
NUMKONG_INLINE void nk_dot_through_f32_finalize_skylake_(                                                   //
    nk_dot_through_f32_state_skylake_t_ const *state_a, nk_dot_through_f32_state_skylake_t_ const *state_b, //
    nk_dot_through_f32_state_skylake_t_ const *state_c, nk_dot_through_f32_state_skylake_t_ const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);

    __m512 const sum_a_f32x16 = state_a->sum_f32x16, sum_b_f32x16 = state_b->sum_f32x16,
                 sum_c_f32x16 = state_c->sum_f32x16, sum_d_f32x16 = state_d->sum_f32x16;

    // ILP-optimized 4-way horizontal reduction for f32x16 in AVX-512
    // 16 → 8 for all 4 states (extract high 256-bit half and add to low half)
    __m256 sum_a_f32x8 = _mm256_add_ps(_mm512_castps512_ps256(sum_a_f32x16), _mm512_extractf32x8_ps(sum_a_f32x16, 1));
    __m256 sum_b_f32x8 = _mm256_add_ps(_mm512_castps512_ps256(sum_b_f32x16), _mm512_extractf32x8_ps(sum_b_f32x16, 1));
    __m256 sum_c_f32x8 = _mm256_add_ps(_mm512_castps512_ps256(sum_c_f32x16), _mm512_extractf32x8_ps(sum_c_f32x16, 1));
    __m256 sum_d_f32x8 = _mm256_add_ps(_mm512_castps512_ps256(sum_d_f32x16), _mm512_extractf32x8_ps(sum_d_f32x16, 1));
    // 8 → 4 for all 4 states (extract high 128-bit half and add to low half)
    __m128 sum_a_f32x4 = _mm_add_ps(_mm256_castps256_ps128(sum_a_f32x8), _mm256_extractf128_ps(sum_a_f32x8, 1));
    __m128 sum_b_f32x4 = _mm_add_ps(_mm256_castps256_ps128(sum_b_f32x8), _mm256_extractf128_ps(sum_b_f32x8, 1));
    __m128 sum_c_f32x4 = _mm_add_ps(_mm256_castps256_ps128(sum_c_f32x8), _mm256_extractf128_ps(sum_c_f32x8, 1));
    __m128 sum_d_f32x4 = _mm_add_ps(_mm256_castps256_ps128(sum_d_f32x8), _mm256_extractf128_ps(sum_d_f32x8, 1));
    // Transpose 4x4 and reduce to get final 4 scalars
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

/** Dot product of F32 vectors, widened to and accumulated in F64. */
NUMKONG_INLINE void nk_dot_f32_through_f64_skylake_(nk_f32_t const *a_scalars, nk_f32_t const *b_scalars,
                                                    nk_size_t count_scalars, nk_f64_t *result) {
    __m256 a_f32x8, b_f32x8;
    __m512d sum_f64x8 = _mm512_setzero_pd();

nk_dot_f32_skylake_cycle:
    if (count_scalars < 8) {
        __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, count_scalars);
        a_f32x8 = _mm256_maskz_loadu_ps(mask_m8, a_scalars);
        b_f32x8 = _mm256_maskz_loadu_ps(mask_m8, b_scalars);
        count_scalars = 0;
    }
    else {
        a_f32x8 = _mm256_loadu_ps(a_scalars);
        b_f32x8 = _mm256_loadu_ps(b_scalars);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    sum_f64x8 = _mm512_fmadd_pd(_mm512_cvtps_pd(a_f32x8), _mm512_cvtps_pd(b_f32x8), sum_f64x8);
    if (count_scalars) goto nk_dot_f32_skylake_cycle;

    *result = _mm512_reduce_add_pd(sum_f64x8);
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

/** Dot product of F16 vectors, widened to and accumulated in F32. */
NUMKONG_INLINE void nk_dot_f16_through_f32_skylake_(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars,
                                                    nk_size_t count_scalars, nk_f32_t *result) {
    __m256i a_f16x16, b_f16x16;
    __m512 sum_f32x16 = _mm512_setzero_ps();

nk_dot_f16_skylake_cycle:
    if (count_scalars < 16) {
        __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, count_scalars);
        a_f16x16 = _mm256_maskz_loadu_epi16(mask_m16, a_scalars);
        b_f16x16 = _mm256_maskz_loadu_epi16(mask_m16, b_scalars);
        count_scalars = 0;
    }
    else {
        a_f16x16 = _mm256_loadu_si256((__m256i const *)a_scalars);
        b_f16x16 = _mm256_loadu_si256((__m256i const *)b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }
    __m512 a_f32x16 = _mm512_cvtph_ps(a_f16x16);
    __m512 b_f32x16 = _mm512_cvtph_ps(b_f16x16);
    sum_f32x16 = _mm512_fmadd_ps(a_f32x16, b_f32x16, sum_f32x16);
    if (count_scalars) goto nk_dot_f16_skylake_cycle;

    *result = nk_reduce_add_f32x16_skylake_(sum_f32x16);
}

#pragma endregion F16 and BF16 Floats

#pragma region I8 and U8 Integers

typedef struct nk_dot_f64x8_state_skylake_t {
    __m512d sum_f64x8;
    __m512d compensation_f64x8;
} nk_dot_f64x8_state_skylake_t;

NUMKONG_INLINE void nk_dot_f64x8_init_skylake(nk_dot_f64x8_state_skylake_t *state) {
    state->sum_f64x8 = _mm512_setzero_pd();
    state->compensation_f64x8 = _mm512_setzero_pd();
}

NUMKONG_INLINE void nk_dot_f64x8_update_skylake(nk_dot_f64x8_state_skylake_t *state, nk_b512_vec_t a, nk_b512_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m512d sum_f64x8 = state->sum_f64x8;
    __m512d compensation_f64x8 = state->compensation_f64x8;
    __m512d a_f64x8 = a.zmm_pd;
    __m512d b_f64x8 = b.zmm_pd;

    // TwoProd: h = a * b, r = fma(a, b, -h) captures the rounding error
    __m512d product_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    __m512d product_error_f64x8 = _mm512_fmsub_pd(a_f64x8, b_f64x8, product_f64x8);

    // TwoSum: (t, q) = TwoSum(sum, h) where t = sum + h rounded, q = error
    __m512d tentative_sum_f64x8 = _mm512_add_pd(sum_f64x8, product_f64x8);
    __m512d virtual_addend_f64x8 = _mm512_sub_pd(tentative_sum_f64x8, sum_f64x8);
    __m512d sum_error_f64x8 = _mm512_add_pd(
        _mm512_sub_pd(sum_f64x8, _mm512_sub_pd(tentative_sum_f64x8, virtual_addend_f64x8)),
        _mm512_sub_pd(product_f64x8, virtual_addend_f64x8));

    // Update: sum = t, compensation += q + r
    state->sum_f64x8 = tentative_sum_f64x8;
    state->compensation_f64x8 = _mm512_add_pd(compensation_f64x8, _mm512_add_pd(sum_error_f64x8, product_error_f64x8));
}

NUMKONG_INLINE void nk_dot_f64x8_finalize_skylake(                                            //
    nk_dot_f64x8_state_skylake_t const *state_a, nk_dot_f64x8_state_skylake_t const *state_b, //
    nk_dot_f64x8_state_skylake_t const *state_c, nk_dot_f64x8_state_skylake_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    // Compensated horizontal reduction preserving Dot2 error tracking per state
    result->f64s[0] = nk_dot_stable_sum_f64x8_skylake_(state_a->sum_f64x8, state_a->compensation_f64x8);
    result->f64s[1] = nk_dot_stable_sum_f64x8_skylake_(state_b->sum_f64x8, state_b->compensation_f64x8);
    result->f64s[2] = nk_dot_stable_sum_f64x8_skylake_(state_c->sum_f64x8, state_c->compensation_f64x8);
    result->f64s[3] = nk_dot_stable_sum_f64x8_skylake_(state_d->sum_f64x8, state_d->compensation_f64x8);
}

typedef struct nk_dot_f32x8_state_skylake_t {
    __m512d sum_f64x8;
} nk_dot_f32x8_state_skylake_t;

NUMKONG_INLINE void nk_dot_f32x8_init_skylake(nk_dot_f32x8_state_skylake_t *state) {
    state->sum_f64x8 = _mm512_setzero_pd();
}

NUMKONG_INLINE void nk_dot_f32x8_update_skylake(nk_dot_f32x8_state_skylake_t *state, nk_b256_vec_t a, nk_b256_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Upcast 8 f32s to f64 for high-precision accumulation
    __m512d a_f64x8 = _mm512_cvtps_pd(a.ymm_ps);
    __m512d b_f64x8 = _mm512_cvtps_pd(b.ymm_ps);
    // Simple FMA accumulation in f64
    state->sum_f64x8 = _mm512_fmadd_pd(a_f64x8, b_f64x8, state->sum_f64x8);
}

NUMKONG_INLINE void nk_dot_f32x8_finalize_skylake(                                            //
    nk_dot_f32x8_state_skylake_t const *state_a, nk_dot_f32x8_state_skylake_t const *state_b, //
    nk_dot_f32x8_state_skylake_t const *state_c, nk_dot_f32x8_state_skylake_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    // ILP-optimized 4-way horizontal reduction for f64.
    // 8 → 4 for all 4 states (extract high 256-bit half and add to low half)
    __m256d sum_a_f64x4 = _mm256_add_pd(_mm512_castpd512_pd256(state_a->sum_f64x8),
                                        _mm512_extractf64x4_pd(state_a->sum_f64x8, 1));
    __m256d sum_b_f64x4 = _mm256_add_pd(_mm512_castpd512_pd256(state_b->sum_f64x8),
                                        _mm512_extractf64x4_pd(state_b->sum_f64x8, 1));
    __m256d sum_c_f64x4 = _mm256_add_pd(_mm512_castpd512_pd256(state_c->sum_f64x8),
                                        _mm512_extractf64x4_pd(state_c->sum_f64x8, 1));
    __m256d sum_d_f64x4 = _mm256_add_pd(_mm512_castpd512_pd256(state_d->sum_f64x8),
                                        _mm512_extractf64x4_pd(state_d->sum_f64x8, 1));
    // 4 → 2 for all 4 states (extract high 128-bit half and add to low half)
    __m128d sum_a_f64x2 = _mm_add_pd(_mm256_castpd256_pd128(sum_a_f64x4), _mm256_extractf128_pd(sum_a_f64x4, 1));
    __m128d sum_b_f64x2 = _mm_add_pd(_mm256_castpd256_pd128(sum_b_f64x4), _mm256_extractf128_pd(sum_b_f64x4, 1));
    __m128d sum_c_f64x2 = _mm_add_pd(_mm256_castpd256_pd128(sum_c_f64x4), _mm256_extractf128_pd(sum_c_f64x4, 1));
    __m128d sum_d_f64x2 = _mm_add_pd(_mm256_castpd256_pd128(sum_d_f64x4), _mm256_extractf128_pd(sum_d_f64x4, 1));
    // Horizontal add pairs: [a0+a1, b0+b1] and [c0+c1, d0+d1]
    __m128d sum_ab_f64x2 = _mm_hadd_pd(sum_a_f64x2, sum_b_f64x2);
    __m128d sum_cd_f64x2 = _mm_hadd_pd(sum_c_f64x2, sum_d_f64x2);
    result->ymm_pd = _mm256_set_m128d(sum_cd_f64x2, sum_ab_f64x2);
}

typedef nk_dot_through_f32_state_skylake_t_ nk_dot_bf16x32_state_skylake_t;

NUMKONG_INLINE void nk_dot_bf16x32_init_skylake(nk_dot_bf16x32_state_skylake_t *state) {
    nk_dot_through_f32_init_skylake_(state);
}

NUMKONG_INLINE void nk_dot_bf16x32_update_skylake(nk_dot_bf16x32_state_skylake_t *state, nk_b512_vec_t a,
                                                  nk_b512_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m512i mask_high_u32x16 = _mm512_set1_epi32((int)0xFFFF0000);
    __m512 a_even_f32x16 = _mm512_castsi512_ps(_mm512_slli_epi32(a.zmm, 16));
    __m512 b_even_f32x16 = _mm512_castsi512_ps(_mm512_slli_epi32(b.zmm, 16));
    state->sum_f32x16 = _mm512_fmadd_ps(a_even_f32x16, b_even_f32x16, state->sum_f32x16);
    __m512 a_odd_f32x16 = _mm512_castsi512_ps(_mm512_and_si512(a.zmm, mask_high_u32x16));
    __m512 b_odd_f32x16 = _mm512_castsi512_ps(_mm512_and_si512(b.zmm, mask_high_u32x16));
    state->sum_f32x16 = _mm512_fmadd_ps(a_odd_f32x16, b_odd_f32x16, state->sum_f32x16);
}

NUMKONG_INLINE void nk_dot_bf16x32_finalize_skylake(                                              //
    nk_dot_bf16x32_state_skylake_t const *state_a, nk_dot_bf16x32_state_skylake_t const *state_b, //
    nk_dot_bf16x32_state_skylake_t const *state_c, nk_dot_bf16x32_state_skylake_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_through_f32_finalize_skylake_(state_a, state_b, state_c, state_d, total_dimensions, result);
}

typedef struct nk_dot_e2m3x64_state_skylake_t {
    __m512i sum_i32x16;
} nk_dot_e2m3x64_state_skylake_t;

NUMKONG_INLINE void nk_dot_e2m3x64_init_skylake(nk_dot_e2m3x64_state_skylake_t *state) {
    state->sum_i32x16 = _mm512_setzero_si512();
}

NUMKONG_INLINE void nk_dot_e2m3x64_update_skylake(nk_dot_e2m3x64_state_skylake_t *state, nk_b512_vec_t a,
                                                  nk_b512_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m512i const lut_low_u8x64 = _mm512_set_epi8(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, 30, 28, 26,
                                                  24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, 30, 28, 26, 24, 22, 20,
                                                  18, 16, 14, 12, 10, 8, 6, 4, 2, 0, 30, 28, 26, 24, 22, 20, 18, 16, 14,
                                                  12, 10, 8, 6, 4, 2, 0);
    __m512i const lut_high_u8x64 = _mm512_set_epi8(120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32,
                                                   120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32,
                                                   120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32,
                                                   120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32);
    __m512i const nibble_mask_u8x64 = _mm512_set1_epi8(0x0F);
    __m512i const magnitude_mask_u8x64 = _mm512_set1_epi8(0x1F);
    __m512i const half_select_u8x64 = _mm512_set1_epi8(0x10);
    __m512i const sign_mask_u8x64 = _mm512_set1_epi8(0x20);
    __m512i const ones_i16x32 = _mm512_set1_epi16(1);

    __m512i a_u8x64 = a.zmm;
    __m512i b_u8x64 = b.zmm;

    __m512i a_magnitude_u8x64 = _mm512_and_si512(a_u8x64, magnitude_mask_u8x64);
    __m512i b_magnitude_u8x64 = _mm512_and_si512(b_u8x64, magnitude_mask_u8x64);
    __m512i a_shuffle_idx_u8x64 = _mm512_and_si512(a_magnitude_u8x64, nibble_mask_u8x64);
    __m512i b_shuffle_idx_u8x64 = _mm512_and_si512(b_magnitude_u8x64, nibble_mask_u8x64);

    __mmask64 a_high_m64 = _mm512_test_epi8_mask(a_magnitude_u8x64, half_select_u8x64);
    __mmask64 b_high_m64 = _mm512_test_epi8_mask(b_magnitude_u8x64, half_select_u8x64);

    __m512i a_unsigned_u8x64 = _mm512_mask_blend_epi8(a_high_m64,
                                                      _mm512_shuffle_epi8(lut_low_u8x64, a_shuffle_idx_u8x64),
                                                      _mm512_shuffle_epi8(lut_high_u8x64, a_shuffle_idx_u8x64));
    __m512i b_unsigned_u8x64 = _mm512_mask_blend_epi8(b_high_m64,
                                                      _mm512_shuffle_epi8(lut_low_u8x64, b_shuffle_idx_u8x64),
                                                      _mm512_shuffle_epi8(lut_high_u8x64, b_shuffle_idx_u8x64));

    __m512i sign_combined_u8x64 = _mm512_and_si512(_mm512_xor_si512(a_u8x64, b_u8x64), sign_mask_u8x64);
    __mmask64 negate_mask_m64 = _mm512_test_epi8_mask(sign_combined_u8x64, sign_combined_u8x64);
    __m512i b_signed_i8x64 = _mm512_mask_sub_epi8(b_unsigned_u8x64, negate_mask_m64, _mm512_setzero_si512(),
                                                  b_unsigned_u8x64);

    __m512i products_i16x32 = _mm512_maddubs_epi16(a_unsigned_u8x64, b_signed_i8x64);
    state->sum_i32x16 = _mm512_add_epi32(state->sum_i32x16, _mm512_madd_epi16(products_i16x32, ones_i16x32));
}

NUMKONG_INLINE void nk_dot_e2m3x64_finalize_skylake(                                              //
    nk_dot_e2m3x64_state_skylake_t const *state_a, nk_dot_e2m3x64_state_skylake_t const *state_b, //
    nk_dot_e2m3x64_state_skylake_t const *state_c, nk_dot_e2m3x64_state_skylake_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *results) {
    nk_unused_(total_dimensions);

    // 16 → 8 for all 4 states (extract high 256-bit half and add to low half)
    __m256i sum_a_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_a->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_a->sum_i32x16, 1));
    __m256i sum_b_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_b->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_b->sum_i32x16, 1));
    __m256i sum_c_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_c->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_c->sum_i32x16, 1));
    __m256i sum_d_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_d->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_d->sum_i32x16, 1));

    // 8 → 4: extract high 128-bit half and add to low half
    __m128i sum_a_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_a_i32x8), _mm256_extracti128_si256(sum_a_i32x8, 1));
    __m128i sum_b_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_b_i32x8), _mm256_extracti128_si256(sum_b_i32x8, 1));
    __m128i sum_c_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_c_i32x8), _mm256_extracti128_si256(sum_c_i32x8, 1));
    __m128i sum_d_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_d_i32x8), _mm256_extracti128_si256(sum_d_i32x8, 1));

    // 4×4 transpose and reduce (same as Sierra/Haswell integer finalize)
    __m128i transpose_ab_low_i32x4 = _mm_unpacklo_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_low_i32x4 = _mm_unpacklo_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i transpose_ab_high_i32x4 = _mm_unpackhi_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_high_i32x4 = _mm_unpackhi_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i lane0_i32x4 = _mm_unpacklo_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i lane1_i32x4 = _mm_unpackhi_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i lane2_i32x4 = _mm_unpacklo_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i lane3_i32x4 = _mm_unpackhi_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i sum_i32x4 = _mm_add_epi32(_mm_add_epi32(lane0_i32x4, lane1_i32x4), _mm_add_epi32(lane2_i32x4, lane3_i32x4));

    __m128 sum_f32x4 = _mm_mul_ps(_mm_cvtepi32_ps(sum_i32x4), _mm_set1_ps(1.0f / 256.0f));
    results->xmm = _mm_castps_si128(sum_f32x4);
}

/** Integer LUT batch state for e2m1 dot-products on Skylake (AVX-512BW), 128 nibbles per update. */
typedef struct nk_dot_e2m1x128_state_skylake_t {
    __m512i sum_i32x16;
} nk_dot_e2m1x128_state_skylake_t;

NUMKONG_INLINE void nk_dot_e2m1x128_init_skylake(nk_dot_e2m1x128_state_skylake_t *state) {
    state->sum_i32x16 = _mm512_setzero_si512();
}

/** Looks up twice every E2M1 value by its full nibble, sign bit included. VPMADDUBSW wants u8 × i8,
 *  so @p b is negated where @p a is negative; products ≤ 144 keep pairs in i16. */
NUMKONG_INLINE void nk_dot_e2m1x128_update_skylake(nk_dot_e2m1x128_state_skylake_t *state, nk_b512_vec_t a,
                                                   nk_b512_vec_t b, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    __m512i const lut_i8x64 = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    __m512i const nibble_mask_u8x64 = _mm512_set1_epi8(0x0F);
    __m512i a_low_i8x64 = _mm512_shuffle_epi8(lut_i8x64, _mm512_and_si512(a.zmm, nibble_mask_u8x64));
    __m512i a_high_i8x64 = _mm512_shuffle_epi8(lut_i8x64,
                                               _mm512_and_si512(_mm512_srli_epi16(a.zmm, 4), nibble_mask_u8x64));
    __m512i b_low_i8x64 = _mm512_shuffle_epi8(lut_i8x64, _mm512_and_si512(b.zmm, nibble_mask_u8x64));
    __m512i b_high_i8x64 = _mm512_shuffle_epi8(lut_i8x64,
                                               _mm512_and_si512(_mm512_srli_epi16(b.zmm, 4), nibble_mask_u8x64));
    __mmask64 a_low_negative_m64 = _mm512_movepi8_mask(a_low_i8x64);
    __mmask64 a_high_negative_m64 = _mm512_movepi8_mask(a_high_i8x64);
    __m512i b_low_signed_i8x64 = _mm512_mask_sub_epi8(b_low_i8x64, a_low_negative_m64, _mm512_setzero_si512(),
                                                      b_low_i8x64);
    __m512i b_high_signed_i8x64 = _mm512_mask_sub_epi8(b_high_i8x64, a_high_negative_m64, _mm512_setzero_si512(),
                                                       b_high_i8x64);
    __m512i low_i16x32 = _mm512_maddubs_epi16(_mm512_abs_epi8(a_low_i8x64), b_low_signed_i8x64);
    __m512i high_i16x32 = _mm512_maddubs_epi16(_mm512_abs_epi8(a_high_i8x64), b_high_signed_i8x64);
    __m512i products_i32x16 = _mm512_madd_epi16(_mm512_add_epi16(low_i16x32, high_i16x32), _mm512_set1_epi16(1));
    state->sum_i32x16 = _mm512_add_epi32(state->sum_i32x16, products_i32x16);
}

NUMKONG_INLINE void nk_dot_e2m1x128_finalize_skylake(                                               //
    nk_dot_e2m1x128_state_skylake_t const *state_a, nk_dot_e2m1x128_state_skylake_t const *state_b, //
    nk_dot_e2m1x128_state_skylake_t const *state_c, nk_dot_e2m1x128_state_skylake_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *results) {
    nk_unused_(total_dimensions);
    __m256i sum_a_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_a->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_a->sum_i32x16, 1));
    __m256i sum_b_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_b->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_b->sum_i32x16, 1));
    __m256i sum_c_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_c->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_c->sum_i32x16, 1));
    __m256i sum_d_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_d->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_d->sum_i32x16, 1));
    __m128i sum_a_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_a_i32x8), _mm256_extracti128_si256(sum_a_i32x8, 1));
    __m128i sum_b_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_b_i32x8), _mm256_extracti128_si256(sum_b_i32x8, 1));
    __m128i sum_c_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_c_i32x8), _mm256_extracti128_si256(sum_c_i32x8, 1));
    __m128i sum_d_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_d_i32x8), _mm256_extracti128_si256(sum_d_i32x8, 1));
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

/** E3M2 values times sixteen as signed halfwords through 2 registers of table: bit 5 of a code, its
 *  sign, selects the register. */
NUMKONG_INLINE __m512i nk_e3m2x32_to_i16x32_skylake_(__m256i codes_u8x32) {
    static nk_i16_t const lut_data[64] = {
        0,   1,   2,   3,   4,   5,   6,   7,    8,    10,   12,   14,   16,   20,   24,   28,  //
        32,  40,  48,  56,  64,  80,  96,  112,  128,  160,  192,  224,  256,  320,  384,  448, //
        0,   -1,  -2,  -3,  -4,  -5,  -6,  -7,   -8,   -10,  -12,  -14,  -16,  -20,  -24,  -28, //
        -32, -40, -48, -56, -64, -80, -96, -112, -128, -160, -192, -224, -256, -320, -384, -448};
    __m512i index_i16x32 = _mm512_and_si512(_mm512_cvtepu8_epi16(codes_u8x32), _mm512_set1_epi16(0x3F));
    return _mm512_permutex2var_epi16(_mm512_loadu_si512(lut_data), index_i16x32, _mm512_loadu_si512(lut_data + 32));
}

/** Loads 32 E3M2 codes as the signed halfwords @c nk_dot_e3m2x32_update_skylake multiplies. */
NUMKONG_INLINE void nk_load_e3m2x32_to_i16x32_skylake_(void const *src, nk_b512_vec_t *dst) {
    dst->zmm = nk_e3m2x32_to_i16x32_skylake_(_mm256_loadu_si256((__m256i const *)src));
}

NUMKONG_INLINE void nk_partial_load_e3m2x32_to_i16x32_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    dst->zmm = nk_e3m2x32_to_i16x32_skylake_(
        _mm256_maskz_loadu_epi8((__mmask32)_bzhi_u32(0xFFFFFFFFu, (unsigned)n), src));
}

typedef struct nk_dot_e3m2x32_state_skylake_t {
    __m512i sum_i32x16;
} nk_dot_e3m2x32_state_skylake_t;

NUMKONG_INLINE void nk_dot_e3m2x32_init_skylake(nk_dot_e3m2x32_state_skylake_t *state) {
    state->sum_i32x16 = _mm512_setzero_si512();
}

NUMKONG_INLINE void nk_dot_e3m2x32_update_skylake(nk_dot_e3m2x32_state_skylake_t *state, nk_b512_vec_t a,
                                                  nk_b512_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->sum_i32x16 = _mm512_add_epi32(state->sum_i32x16, _mm512_madd_epi16(a.zmm, b.zmm));
}

NUMKONG_INLINE void nk_dot_e3m2x32_finalize_skylake(                                              //
    nk_dot_e3m2x32_state_skylake_t const *state_a, nk_dot_e3m2x32_state_skylake_t const *state_b, //
    nk_dot_e3m2x32_state_skylake_t const *state_c, nk_dot_e3m2x32_state_skylake_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *results) {
    nk_unused_(total_dimensions);

    // 16 → 8
    __m256i sum_a_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_a->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_a->sum_i32x16, 1));
    __m256i sum_b_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_b->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_b->sum_i32x16, 1));
    __m256i sum_c_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_c->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_c->sum_i32x16, 1));
    __m256i sum_d_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(state_d->sum_i32x16),
                                           _mm512_extracti32x8_epi32(state_d->sum_i32x16, 1));

    // 8 → 4
    __m128i sum_a_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_a_i32x8), _mm256_extracti128_si256(sum_a_i32x8, 1));
    __m128i sum_b_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_b_i32x8), _mm256_extracti128_si256(sum_b_i32x8, 1));
    __m128i sum_c_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_c_i32x8), _mm256_extracti128_si256(sum_c_i32x8, 1));
    __m128i sum_d_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_d_i32x8), _mm256_extracti128_si256(sum_d_i32x8, 1));

    // 4×4 transpose and reduce
    __m128i transpose_ab_low_i32x4 = _mm_unpacklo_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_low_i32x4 = _mm_unpacklo_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i transpose_ab_high_i32x4 = _mm_unpackhi_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_high_i32x4 = _mm_unpackhi_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i lane0_i32x4 = _mm_unpacklo_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i lane1_i32x4 = _mm_unpackhi_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i lane2_i32x4 = _mm_unpacklo_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i lane3_i32x4 = _mm_unpackhi_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i sum_i32x4 = _mm_add_epi32(_mm_add_epi32(lane0_i32x4, lane1_i32x4), _mm_add_epi32(lane2_i32x4, lane3_i32x4));

    __m128 sum_f32x4 = _mm_mul_ps(_mm_cvtepi32_ps(sum_i32x4), _mm_set1_ps(1.0f / 256.0f));
    results->xmm = _mm_castps_si128(sum_f32x4);
}

#pragma endregion I8 and U8 Integers

/*  MX operands of one depth step of a pack or panel: integer or F16 values and their rebased
 *  UE8M0 block scales decoded to F32, relative to the line's base. Updates sum each block exactly
 *  or in F32 and flush it once with the scale product, which the encoding window keeps normal. */
#pragma region Block Scaled Floats

/** 64 E2M3 values times eight as signed bytes, two MX blocks, each block's scale in its 8 lanes. */
typedef struct nk_dot_scaled_e2m3x64_operand_skylake_t {
    __m512i values_i8x64;
    __m512 scales_f32x16;
} nk_dot_scaled_e2m3x64_operand_skylake_t;

/** One MX block of 32 E3M2 values times sixteen as signed halfwords, its scale in every lane. */
typedef struct nk_dot_scaled_e3m2x32_operand_skylake_t {
    __m512i values_i16x32;
    __m512 scales_f32x16;
} nk_dot_scaled_e3m2x32_operand_skylake_t;

/** One MX block of 32 FP8 values widened from F16 to F32, and its scale in every lane. */
typedef struct nk_dot_scaled_f32x32_operand_skylake_t {
    __m512 low_f32x16, high_f32x16;
    __m512 scales_f32x16;
} nk_dot_scaled_f32x32_operand_skylake_t;

/** 64 E2M3 codes as their values times eight in signed bytes, for packs and panels to store. */
NUMKONG_INLINE void nk_load_e2m3x64_to_i8x64_skylake_(void const *source, nk_b512_vec_t *destination) {
    __m512i const codes_u8x64 = _mm512_loadu_si512(source);
    __m512i const low_lut_i8x64 = _mm512_set4_epi32(0x0F0E0D0C, 0x0B0A0908, 0x07060504, 0x03020100);
    __m512i const high_lut_i8x64 = _mm512_set4_epi32(0x3C383430, 0x2C282420, 0x1E1C1A18, 0x16141210);
    __m512i const index_u8x64 = _mm512_and_si512(codes_u8x64, _mm512_set1_epi8(0x0F));
    __m512i const magnitude_i8x64 = _mm512_mask_blend_epi8(_mm512_test_epi8_mask(codes_u8x64, _mm512_set1_epi8(0x10)),
                                                           _mm512_shuffle_epi8(low_lut_i8x64, index_u8x64),
                                                           _mm512_shuffle_epi8(high_lut_i8x64, index_u8x64));
    destination->zmm = _mm512_mask_sub_epi8(magnitude_i8x64, _mm512_test_epi8_mask(codes_u8x64, _mm512_set1_epi8(0x20)),
                                            _mm512_setzero_si512(), magnitude_i8x64);
}

/** The first @p n of 64 E2M3 codes, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m3x64_to_i8x64_skylake_(void const *source, nk_b512_vec_t *destination,
                                                              nk_size_t n) {
    nk_b512_vec_t codes_vec;
    codes_vec.zmm = _mm512_maskz_loadu_epi8(_bzhi_u64(0xFFFFFFFFFFFFFFFFull, (unsigned)n), source);
    nk_load_e2m3x64_to_i8x64_skylake_(&codes_vec, destination);
}

NUMKONG_INLINE void nk_load_scaled_mxfp6e2m3x64_skylake_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                         nk_dot_scaled_e2m3x64_operand_skylake_t *destination) {
    destination->values_i8x64 = _mm512_loadu_si512((nk_i8_t const *)values + offset);
    destination->scales_f32x16 = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(nk_f32_staged_scale_(scales, offset / 32)),
                                                      _mm512_set1_ps(nk_f32_staged_scale_(scales, offset / 32 + 1)));
}

NUMKONG_INLINE void nk_load_scaled_mxfp6e3m2x32_skylake_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                         nk_dot_scaled_e3m2x32_operand_skylake_t *destination) {
    destination->values_i16x32 = _mm512_loadu_si512((nk_i16_t const *)values + offset);
    destination->scales_f32x16 = _mm512_set1_ps(nk_f32_staged_scale_(scales, offset / 32));
}

/** One MX block of an FP8 pack or panel held as F16, E4M3 and E5M2 alike. */
NUMKONG_INLINE void nk_load_scaled_f16x32_skylake_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                   nk_dot_scaled_f32x32_operand_skylake_t *destination) {
    nk_u16_t const *source = (nk_u16_t const *)values + offset;
    destination->low_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)source));
    destination->high_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)(source + 16)));
    destination->scales_f32x16 = _mm512_set1_ps(nk_f32_staged_scale_(scales, offset / 32));
}

/** Starts a sum at @p seed, the raw partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_scaled_f32_init_skylake_(nk_dot_through_f32_state_skylake_t_ *state, nk_f32_t seed) {
    state->sum_f32x16 = _mm512_zextps128_ps512(_mm_set_ss(seed));
}

/** Two E2M3 blocks: VPMADDUBSW pairs reach 7,200 and VPMADDWD gives lane j four products of block
 *  j / 8, flushed with the scale products, the 64 the two lifts put in taken back after them. */
NUMKONG_INLINE void nk_dot_scaled_e2m3x64_update_skylake_(nk_dot_through_f32_state_skylake_t_ *state,
                                                          nk_dot_scaled_e2m3x64_operand_skylake_t a,
                                                          nk_dot_scaled_e2m3x64_operand_skylake_t b) {
    __m512i const signed_i8x64 = _mm512_mask_sub_epi8(b.values_i8x64, _mm512_movepi8_mask(a.values_i8x64),
                                                      _mm512_setzero_si512(), b.values_i8x64);
    __m512i const pairs_i16x32 = _mm512_maddubs_epi16(_mm512_abs_epi8(a.values_i8x64), signed_i8x64);
    __m512i const blocks_i32x16 = _mm512_madd_epi16(pairs_i16x32, _mm512_set1_epi16(1));
    __m512 const scales_f32x16 = _mm512_mul_ps(_mm512_mul_ps(a.scales_f32x16, b.scales_f32x16),
                                               _mm512_set1_ps(0x1p-6f));
    state->sum_f32x16 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blocks_i32x16), scales_f32x16, state->sum_f32x16);
}

/** One E3M2 block: VPMADDWD pairs reach 401,408, exact in F32, and the 256 the two lifts put in
 *  comes back out after the scale product. */
NUMKONG_INLINE void nk_dot_scaled_e3m2x32_update_skylake_(nk_dot_through_f32_state_skylake_t_ *state,
                                                          nk_dot_scaled_e3m2x32_operand_skylake_t a,
                                                          nk_dot_scaled_e3m2x32_operand_skylake_t b) {
    __m512i const pairs_i32x16 = _mm512_madd_epi16(a.values_i16x32, b.values_i16x32);
    __m512 const scales_f32x16 = _mm512_mul_ps(_mm512_mul_ps(a.scales_f32x16, b.scales_f32x16),
                                               _mm512_set1_ps(0x1p-8f));
    state->sum_f32x16 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pairs_i32x16), scales_f32x16, state->sum_f32x16);
}

/** One FP8 block summed in F32 and flushed once with its scale product. */
NUMKONG_INLINE void nk_dot_scaled_f32x32_update_skylake_(nk_dot_through_f32_state_skylake_t_ *state,
                                                         nk_dot_scaled_f32x32_operand_skylake_t a,
                                                         nk_dot_scaled_f32x32_operand_skylake_t b) {
    __m512 const block_f32x16 = _mm512_fmadd_ps(a.high_f32x16, b.high_f32x16,
                                                _mm512_mul_ps(a.low_f32x16, b.low_f32x16));
    state->sum_f32x16 = _mm512_fmadd_ps(block_f32x16, _mm512_mul_ps(a.scales_f32x16, b.scales_f32x16),
                                        state->sum_f32x16);
}

/** Four sums with their lanes added. */
NUMKONG_INLINE void nk_dot_scaled_f32_reduce_skylake_(                                                      //
    nk_dot_through_f32_state_skylake_t_ const *state_a, nk_dot_through_f32_state_skylake_t_ const *state_b, //
    nk_dot_through_f32_state_skylake_t_ const *state_c, nk_dot_through_f32_state_skylake_t_ const *state_d, //
    nk_b128_vec_t *result) {
    nk_dot_through_f32_finalize_skylake_(state_a, state_b, state_c, state_d, 0, result);
}

/** Multiplies lane i of @p values by @p mantissa and by two to the power of @p exponent plus
 *  @p lane_exponents[i], rounding once. */
NUMKONG_INLINE void nk_f32x4_scale_skylake_(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t exponent,
                                            nk_i32_t const *lane_exponents) {
    __m128i const exponents_i32x4 = _mm_add_epi32(_mm_loadu_si128((__m128i const *)lane_exponents),
                                                  _mm_set1_epi32(exponent));
    values->xmm_ps = _mm_scalef_ps(_mm_mul_ps(values->xmm_ps, _mm_set1_ps(mantissa)), _mm_cvtepi32_ps(exponents_i32x4));
}

/** Squared norms as mantissas times four to the power of @p halves_f32x4, clamped to [−63, 63]:
 *  normal norms take mantissas in [1, 4), and zeros, NaNs and infinities stay themselves. */
NUMKONG_INLINE __m128 nk_f32x4_split_squares_skylake_(__m128 squares_f32x4, __m128 *halves_f32x4) {
    __m128 const exponents_f32x4 = _mm_floor_ps(_mm_mul_ps(_mm_getexp_ps(squares_f32x4), _mm_set1_ps(0.5f)));
    // The bounds come second, so a NaN exponent takes one
    *halves_f32x4 = _mm_min_ps(_mm_max_ps(exponents_f32x4, _mm_set1_ps(-63)), _mm_set1_ps(63));
    return _mm_scalef_ps(squares_f32x4, _mm_mul_ps(*halves_f32x4, _mm_set1_ps(-2)));
}

/*  Finishers of four relative sums for the rebased kernels: lane i's dot is values[i] ·
 *  mantissa · 2^(row_exponent + column_exponents[i]), and its squared norms are row_norm ·
 *  4^row_exponent and column_norms[i] · 4^column_exponents[i]. */

/** Dot products; the norms go unused. */
NUMKONG_INLINE void nk_dot_f32x4_from_relative_skylake_(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t row_exponent,
                                                        nk_i32_t const *column_exponents, nk_f32_t row_norm,
                                                        nk_f32_t const *column_norms) {
    nk_unused_(row_norm), nk_unused_(column_norms);
    nk_f32x4_scale_skylake_(values, mantissa, row_exponent, column_exponents);
}

/** Angular distances, where the exponents cancel: 0 for two zero vectors, else 1 for a zero dot,
 *  else max(0, 1 − cosine); NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_relative_skylake_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                            nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                            nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    __m128 const zeros_f32x4 = _mm_setzero_ps();
    __m128 const row_norms_f32x4 = _mm_set1_ps(row_norm), column_norms_f32x4 = _mm_loadu_ps(column_norms);
    __m128 row_halves_f32x4, column_halves_f32x4;
    __m128 const row_mantissas_f32x4 = nk_f32x4_split_squares_skylake_(row_norms_f32x4, &row_halves_f32x4);
    __m128 const column_mantissas_f32x4 = nk_f32x4_split_squares_skylake_(column_norms_f32x4, &column_halves_f32x4);
    __m128 const dots_f32x4 = _mm_mul_ps(values->xmm_ps, _mm_set1_ps(mantissa));
    // Over both halves the dot is the cosine times the root of the mantissas' product, at most 4
    __m128 const scaled_f32x4 = _mm_scalef_ps(
        dots_f32x4, _mm_sub_ps(zeros_f32x4, _mm_add_ps(row_halves_f32x4, column_halves_f32x4)));
    __m128 const cosines_f32x4 = _mm_div_ps(scaled_f32x4,
                                            _mm_sqrt_ps(_mm_mul_ps(row_mantissas_f32x4, column_mantissas_f32x4)));
    // The maximum passes a NaN in its second operand
    __m128 angular_f32x4 = _mm_max_ps(zeros_f32x4, _mm_sub_ps(_mm_set1_ps(1), cosines_f32x4));
    angular_f32x4 = _mm_mask_mov_ps(angular_f32x4, _mm_cmp_ps_mask(dots_f32x4, zeros_f32x4, _CMP_EQ_OQ),
                                    _mm_set1_ps(1));
    __mmask8 const empty_m8 = _mm_cmp_ps_mask(row_norms_f32x4, zeros_f32x4, _CMP_EQ_OQ) &
                              _mm_cmp_ps_mask(column_norms_f32x4, zeros_f32x4, _CMP_EQ_OQ);
    values->xmm_ps = _mm_mask_mov_ps(angular_f32x4, empty_m8, zeros_f32x4);
}

/** Euclidean distances from dots over the leading squared norm's even power of two, clamped
 *  at zero, with the root scaled back by half that power and rounded once. A NaN in any
 *  operand gives NaN. */
NUMKONG_INLINE void nk_euclidean_f32x4_from_relative_skylake_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                              nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                              nk_f32_t row_norm, nk_f32_t const *column_norms) {
    __m128 const half_f32x4 = _mm_set1_ps(0.5f);
    __m128 const row_norms_f32x4 = _mm_set1_ps(row_norm), column_norms_f32x4 = _mm_loadu_ps(column_norms);
    __m128 const row_powers_f32x4 = _mm_set1_ps(2.0f * row_exponent);
    __m128 const column_powers_f32x4 = _mm_cvtepi32_ps(
        _mm_slli_epi32(_mm_loadu_si128((__m128i const *)column_exponents), 1));
    // Twice this power is even and at most the larger squared norm's, as zero norms take -inf
    __m128 const leading_f32x4 = _mm_max_ps(_mm_add_ps(row_powers_f32x4, _mm_getexp_ps(row_norms_f32x4)),
                                            _mm_add_ps(column_powers_f32x4, _mm_getexp_ps(column_norms_f32x4)));
    __m128 const half_top_f32x4 = _mm_max_ps(_mm_floor_ps(_mm_mul_ps(leading_f32x4, half_f32x4)), _mm_set1_ps(-512));
    __m128 const top_f32x4 = _mm_add_ps(half_top_f32x4, half_top_f32x4);
    __m128 const row_terms_f32x4 = _mm_scalef_ps(row_norms_f32x4, _mm_sub_ps(row_powers_f32x4, top_f32x4));
    __m128 const column_terms_f32x4 = _mm_scalef_ps(column_norms_f32x4, _mm_sub_ps(column_powers_f32x4, top_f32x4));
    __m128 const mean_powers_f32x4 = _mm_mul_ps(_mm_add_ps(row_powers_f32x4, column_powers_f32x4), half_f32x4);
    __m128 const dot_terms_f32x4 = _mm_scalef_ps(_mm_mul_ps(values->xmm_ps, _mm_set1_ps(2 * mantissa)),
                                                 _mm_sub_ps(mean_powers_f32x4, top_f32x4));
    __m128 const squares_f32x4 = _mm_max_ps(
        _mm_setzero_ps(), _mm_sub_ps(_mm_add_ps(row_terms_f32x4, column_terms_f32x4), dot_terms_f32x4));
    values->xmm_ps = _mm_scalef_ps(_mm_sqrt_ps(squares_f32x4), half_top_f32x4);
}

/** 128 NVFP4 values as doubled signed bytes, even elements in @c low_i8x64 and odd ones in
 *  @c high_i8x64, lane j of either holding products of block j / 2, and 8 scales times 2⁻⁸. */
typedef struct nk_dot_nvfp4x128_operand_skylake_t {
    __m512i low_i8x64, high_i8x64;
    __m256 scales_f32x8;
} nk_dot_nvfp4x128_operand_skylake_t;

/** Block partials times their scale products, relative to both tensor scales, times 2⁻¹⁴. */
typedef struct nk_dot_nvfp4x128_state_skylake_t {
    __m512 sum_f32x16;
} nk_dot_nvfp4x128_state_skylake_t;

/** Lifts 64 code bytes and 8 scale bytes into the operand both loaders fill. */
NUMKONG_INLINE void nk_nvfp4x128_to_operand_skylake_(__m512i codes_u8x64, __m128i scales_u8x8,
                                                     nk_dot_nvfp4x128_operand_skylake_t *destination) {
    __m512i const lut_i8x64 = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    __m512i const nibble_mask_u8x64 = _mm512_set1_epi8(0x0F);
    destination->low_i8x64 = _mm512_shuffle_epi8(lut_i8x64, _mm512_and_si512(codes_u8x64, nibble_mask_u8x64));
    destination->high_i8x64 = _mm512_shuffle_epi8(
        lut_i8x64, _mm512_and_si512(_mm512_srli_epi16(codes_u8x64, 4), nibble_mask_u8x64));
    destination->scales_f32x8 = nk_ue4m3x8_to_f32x8_shifted_haswell_(scales_u8x8);
}

NUMKONG_INLINE void nk_load_nvfp4x128_skylake_(nk_nvfp4_cref_t source,
                                               nk_dot_nvfp4x128_operand_skylake_t *destination) {
    nk_nvfp4x128_to_operand_skylake_(_mm512_loadu_si512(source.elements),
                                     _mm_loadl_epi64((__m128i const *)source.scales), destination);
}

/** The first @p dimensions of a step, a multiple of 16; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_nvfp4x128_skylake_(nk_nvfp4_cref_t source,
                                                       nk_dot_nvfp4x128_operand_skylake_t *destination,
                                                       nk_size_t dimensions) {
    nk_b512_vec_t codes_vec;
    nk_b128_vec_t scales_vec;
    nk_partial_load_b8x64_skylake_(source.elements, &codes_vec, dimensions / 2);
    nk_partial_load_b8x16_skylake_(source.scales, &scales_vec, dimensions / 16);
    nk_nvfp4x128_to_operand_skylake_(codes_vec.zmm, scales_vec.xmm, destination);
}

NUMKONG_INLINE void nk_dot_nvfp4x128_init_skylake(nk_dot_nvfp4x128_state_skylake_t *state) {
    state->sum_f32x16 = _mm512_setzero_ps();
}

/** Every scale product serves the two adjacent lanes of its block. */
NUMKONG_INLINE __m512 nk_nvfp4x128_scales_f32x16_skylake_(__m256 a_scales_f32x8, __m256 b_scales_f32x8) {
    return _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7),
                                 _mm512_castps256_ps512(_mm256_mul_ps(a_scales_f32x8, b_scales_f32x8)));
}

/** VPMADDUBSW pairs at most 288, VPMADDWD gives lane j the eight products of block j / 2. */
NUMKONG_INLINE void nk_dot_nvfp4x128_update_skylake(nk_dot_nvfp4x128_state_skylake_t *state,
                                                    nk_dot_nvfp4x128_operand_skylake_t a,
                                                    nk_dot_nvfp4x128_operand_skylake_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    __m512i const zero_i8x64 = _mm512_setzero_si512();
    __m512i const low_signed_i8x64 = _mm512_mask_sub_epi8(b.low_i8x64, _mm512_movepi8_mask(a.low_i8x64), zero_i8x64,
                                                          b.low_i8x64);
    __m512i const high_signed_i8x64 = _mm512_mask_sub_epi8(b.high_i8x64, _mm512_movepi8_mask(a.high_i8x64), zero_i8x64,
                                                           b.high_i8x64);
    __m512i const pairs_i16x32 = _mm512_add_epi16(
        _mm512_maddubs_epi16(_mm512_abs_epi8(a.low_i8x64), low_signed_i8x64),
        _mm512_maddubs_epi16(_mm512_abs_epi8(a.high_i8x64), high_signed_i8x64));
    __m512i const blocks_i32x16 = _mm512_madd_epi16(pairs_i16x32, _mm512_set1_epi16(1));
    state->sum_f32x16 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blocks_i32x16),
                                        nk_nvfp4x128_scales_f32x16_skylake_(a.scales_f32x8, b.scales_f32x8),
                                        state->sum_f32x16);
}

NUMKONG_INLINE void nk_dot_nvfp4x128_finalize_skylake(                                                //
    nk_dot_nvfp4x128_state_skylake_t const *state_a, nk_dot_nvfp4x128_state_skylake_t const *state_b, //
    nk_dot_nvfp4x128_state_skylake_t const *state_c, nk_dot_nvfp4x128_state_skylake_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    __m128 const sums_f32x4 = _mm_setr_ps(
        _mm512_reduce_add_ps(state_a->sum_f32x16), _mm512_reduce_add_ps(state_b->sum_f32x16),
        _mm512_reduce_add_ps(state_c->sum_f32x16), _mm512_reduce_add_ps(state_d->sum_f32x16));
    // Doubled codes give 4, and scales held at 2⁻⁸ give 2⁻¹⁶: 2¹⁶ / 4
    result->xmm_ps = _mm_mul_ps(sums_f32x4, _mm_set1_ps(16384.0f));
}

/** Adds a step's squared differences to @p squares_f32x8, through the 256-bit halves of the
 *  operands, as @c nk_dot_nvfp4x128_differences_update_haswell does. */
NUMKONG_INLINE void nk_dot_nvfp4x128_differences_update_skylake(__m256 *squares_f32x8,
                                                                nk_dot_nvfp4x128_operand_skylake_t a,
                                                                nk_dot_nvfp4x128_operand_skylake_t b, nk_f32_t a_factor,
                                                                nk_f32_t b_factor) {
    nk_dot_nvfp4x128_operand_haswell_t a_halves, b_halves;
    a_halves.low_i8x32[0] = _mm512_castsi512_si256(a.low_i8x64),
    a_halves.low_i8x32[1] = _mm512_extracti64x4_epi64(a.low_i8x64, 1);
    a_halves.high_i8x32[0] = _mm512_castsi512_si256(a.high_i8x64),
    a_halves.high_i8x32[1] = _mm512_extracti64x4_epi64(a.high_i8x64, 1);
    b_halves.low_i8x32[0] = _mm512_castsi512_si256(b.low_i8x64),
    b_halves.low_i8x32[1] = _mm512_extracti64x4_epi64(b.low_i8x64, 1);
    b_halves.high_i8x32[0] = _mm512_castsi512_si256(b.high_i8x64),
    b_halves.high_i8x32[1] = _mm512_extracti64x4_epi64(b.high_i8x64, 1);
    a_halves.scales_f32x8 = a.scales_f32x8, b_halves.scales_f32x8 = b.scales_f32x8;
    nk_dot_nvfp4x128_differences_update_haswell(squares_f32x8, a_halves, b_halves, a_factor, b_factor);
}

/** The operand of 128 values of 1 under unit scales, whose dot with a row sums the row. */
NUMKONG_INLINE void nk_nvfp4x128_ones_skylake_(nk_dot_nvfp4x128_operand_skylake_t *destination) {
    destination->low_i8x64 = destination->high_i8x64 = _mm512_set1_epi8(2);
    destination->scales_f32x8 = _mm256_set1_ps(0x1p-8f);
}

#pragma endregion Block Scaled Floats

#if NUMKONG_TARGET_SKYLAKE
#if NUMKONG_FAMILY_DOT

#pragma region F32 and F64 Floats

NUMKONG_API nk_status_t nk_dot_f32_skylake(nk_f32_t const *a_scalars, nk_f32_t const *b_scalars,
                                           nk_size_t count_scalars, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_f32_through_f64_skylake_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64_skylake(nk_f64_t const *a_scalars, nk_f64_t const *b_scalars,
                                           nk_size_t count_scalars, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated dot product
    __m512d a_f64x8, b_f64x8;
    __m512d sum_f64x8 = _mm512_setzero_pd();
    __m512d compensation_f64x8 = _mm512_setzero_pd();

nk_dot_f64_skylake_cycle:
    if (count_scalars < 8) {
        __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, count_scalars);
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, a_scalars);
        b_f64x8 = _mm512_maskz_loadu_pd(mask_m8, b_scalars);
        count_scalars = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a_scalars);
        b_f64x8 = _mm512_loadu_pd(b_scalars);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    // TwoProd: h = a * b, r = fma(a, b, -h) captures the rounding error
    __m512d product_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    __m512d product_error_f64x8 = _mm512_fmsub_pd(a_f64x8, b_f64x8, product_f64x8);
    // TwoSum: (t, q) = TwoSum(sum, h) where t = sum + h rounded, q = error
    __m512d tentative_sum_f64x8 = _mm512_add_pd(sum_f64x8, product_f64x8);
    __m512d virtual_addend_f64x8 = _mm512_sub_pd(tentative_sum_f64x8, sum_f64x8);
    __m512d sum_error_f64x8 = _mm512_add_pd(
        _mm512_sub_pd(sum_f64x8, _mm512_sub_pd(tentative_sum_f64x8, virtual_addend_f64x8)),
        _mm512_sub_pd(product_f64x8, virtual_addend_f64x8));
    // Update: sum = t, compensation += q + r
    sum_f64x8 = tentative_sum_f64x8;
    compensation_f64x8 = _mm512_add_pd(compensation_f64x8, _mm512_add_pd(sum_error_f64x8, product_error_f64x8));
    if (count_scalars) goto nk_dot_f64_skylake_cycle;

    // Compensated horizontal reduction preserving Dot2 error tracking
    *result = nk_dot_stable_sum_f64x8_skylake_(sum_f64x8, compensation_f64x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f32c_skylake(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                            nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 a_f32x8, b_f32x8;
    __m512d sum_real_f64x8 = _mm512_setzero_pd();
    __m512d sum_imag_f64x8 = _mm512_setzero_pd();

    // Flipping alternating sign bits lets FMA also handle the real-part subtractions.
    __m512i const sign_flip_f64x8 = _mm512_set_epi64(0x8000000000000000, 0, 0x8000000000000000, 0, 0x8000000000000000,
                                                     0, 0x8000000000000000, 0);
nk_dot_f32c_skylake_cycle:
    if (count_pairs < 4) {
        __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, count_pairs * 2);
        a_f32x8 = _mm256_maskz_loadu_ps(mask_m8, (nk_f32_t const *)a_pairs);
        b_f32x8 = _mm256_maskz_loadu_ps(mask_m8, (nk_f32_t const *)b_pairs);
        count_pairs = 0;
    }
    else {
        a_f32x8 = _mm256_loadu_ps((nk_f32_t const *)a_pairs);
        b_f32x8 = _mm256_loadu_ps((nk_f32_t const *)b_pairs);
        a_pairs += 4, b_pairs += 4, count_pairs -= 4;
    }
    __m512d a_f64x8 = _mm512_cvtps_pd(a_f32x8);
    __m512d b_f64x8 = _mm512_cvtps_pd(b_f32x8);
    __m512d b_swapped_f64x8 = _mm512_permute_pd(b_f64x8, 0x55);
    sum_real_f64x8 = _mm512_fmadd_pd(a_f64x8, b_f64x8, sum_real_f64x8);
    sum_imag_f64x8 = _mm512_fmadd_pd(a_f64x8, b_swapped_f64x8, sum_imag_f64x8);
    if (count_pairs) goto nk_dot_f32c_skylake_cycle;

    // Flip the sign bit in every second f64 before accumulation:
    sum_real_f64x8 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(sum_real_f64x8), sign_flip_f64x8));

    // Reduce horizontal sums:
    result->real = _mm512_reduce_add_pd(sum_real_f64x8);
    result->imag = _mm512_reduce_add_pd(sum_imag_f64x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f32c_skylake(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                             nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 a_f32x8, b_f32x8;
    __m512d sum_real_f64x8 = _mm512_setzero_pd();
    __m512d sum_imag_f64x8 = _mm512_setzero_pd();

    // Flipping alternating sign bits lets FMA also handle the real-part subtractions.
    __m512i const sign_flip_f64x8 = _mm512_set_epi64(0x8000000000000000, 0, 0x8000000000000000, 0, 0x8000000000000000,
                                                     0, 0x8000000000000000, 0);
nk_vdot_f32c_skylake_cycle:
    if (count_pairs < 4) {
        __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, count_pairs * 2);
        a_f32x8 = _mm256_maskz_loadu_ps(mask_m8, (nk_f32_t const *)a_pairs);
        b_f32x8 = _mm256_maskz_loadu_ps(mask_m8, (nk_f32_t const *)b_pairs);
        count_pairs = 0;
    }
    else {
        a_f32x8 = _mm256_loadu_ps((nk_f32_t const *)a_pairs);
        b_f32x8 = _mm256_loadu_ps((nk_f32_t const *)b_pairs);
        a_pairs += 4, b_pairs += 4, count_pairs -= 4;
    }
    __m512d a_f64x8 = _mm512_cvtps_pd(a_f32x8);
    __m512d b_f64x8 = _mm512_cvtps_pd(b_f32x8);
    sum_real_f64x8 = _mm512_fmadd_pd(a_f64x8, b_f64x8, sum_real_f64x8);
    __m512d b_swapped_f64x8 = _mm512_permute_pd(b_f64x8, 0x55);
    sum_imag_f64x8 = _mm512_fmadd_pd(a_f64x8, b_swapped_f64x8, sum_imag_f64x8);
    if (count_pairs) goto nk_vdot_f32c_skylake_cycle;

    // Flip the sign bit in every second f64 before accumulation:
    sum_imag_f64x8 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(sum_imag_f64x8), sign_flip_f64x8));

    // Reduce horizontal sums:
    result->real = _mm512_reduce_add_pd(sum_real_f64x8);
    result->imag = _mm512_reduce_add_pd(sum_imag_f64x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64c_skylake(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                            nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated complex dot product
    __m512d a_f64x8, b_f64x8;
    __m512d sum_real_f64x8 = _mm512_setzero_pd();
    __m512d sum_imag_f64x8 = _mm512_setzero_pd();
    __m512d compensation_real_f64x8 = _mm512_setzero_pd();
    __m512d compensation_imag_f64x8 = _mm512_setzero_pd();

    // Flipping alternating sign bits lets FMA also handle the real-part subtractions.
    __m512i const sign_flip_f64x8 = _mm512_set_epi64(                                   //
        0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x0000000000000000, //
        0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x0000000000000000  //
    );
nk_dot_f64c_skylake_cycle:
    if (count_pairs < 4) {
        __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, count_pairs * 2);
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, a_pairs);
        b_f64x8 = _mm512_maskz_loadu_pd(mask_m8, b_pairs);
        count_pairs = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a_pairs);
        b_f64x8 = _mm512_loadu_pd(b_pairs);
        a_pairs += 4, b_pairs += 4, count_pairs -= 4;
    }
    __m512d b_swapped_f64x8 = _mm512_permute_pd(b_f64x8, 0x55); //? Same as 0b01010101.

    // TwoProd for real part: a * b
    __m512d product_real_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    __m512d product_real_error_f64x8 = _mm512_fmsub_pd(a_f64x8, b_f64x8, product_real_f64x8);
    // TwoSum for real part
    __m512d tentative_sum_real_f64x8 = _mm512_add_pd(sum_real_f64x8, product_real_f64x8);
    __m512d virtual_addend_real_f64x8 = _mm512_sub_pd(tentative_sum_real_f64x8, sum_real_f64x8);
    __m512d sum_real_error_f64x8 = _mm512_add_pd(
        _mm512_sub_pd(sum_real_f64x8, _mm512_sub_pd(tentative_sum_real_f64x8, virtual_addend_real_f64x8)),
        _mm512_sub_pd(product_real_f64x8, virtual_addend_real_f64x8));
    sum_real_f64x8 = tentative_sum_real_f64x8;
    compensation_real_f64x8 = _mm512_add_pd(compensation_real_f64x8,
                                            _mm512_add_pd(sum_real_error_f64x8, product_real_error_f64x8));

    // TwoProd for imag part: a * b_swapped
    __m512d product_imag_f64x8 = _mm512_mul_pd(a_f64x8, b_swapped_f64x8);
    __m512d product_imag_error_f64x8 = _mm512_fmsub_pd(a_f64x8, b_swapped_f64x8, product_imag_f64x8);
    // TwoSum for imag part
    __m512d tentative_sum_imag_f64x8 = _mm512_add_pd(sum_imag_f64x8, product_imag_f64x8);
    __m512d virtual_addend_imag_f64x8 = _mm512_sub_pd(tentative_sum_imag_f64x8, sum_imag_f64x8);
    __m512d sum_imag_error_f64x8 = _mm512_add_pd(
        _mm512_sub_pd(sum_imag_f64x8, _mm512_sub_pd(tentative_sum_imag_f64x8, virtual_addend_imag_f64x8)),
        _mm512_sub_pd(product_imag_f64x8, virtual_addend_imag_f64x8));
    sum_imag_f64x8 = tentative_sum_imag_f64x8;
    compensation_imag_f64x8 = _mm512_add_pd(compensation_imag_f64x8,
                                            _mm512_add_pd(sum_imag_error_f64x8, product_imag_error_f64x8));

    if (count_pairs) goto nk_dot_f64c_skylake_cycle;

    // Flip the sign bit in every second scalar before accumulation (to get a_r*b_r - a_i*b_i):
    sum_real_f64x8 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(sum_real_f64x8), sign_flip_f64x8));
    compensation_real_f64x8 = _mm512_castsi512_pd(
        _mm512_xor_si512(_mm512_castpd_si512(compensation_real_f64x8), sign_flip_f64x8));

    // Compensated horizontal reduction preserving Dot2 error tracking
    result->real = nk_dot_stable_sum_f64x8_skylake_(sum_real_f64x8, compensation_real_f64x8);
    result->imag = nk_dot_stable_sum_f64x8_skylake_(sum_imag_f64x8, compensation_imag_f64x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f64c_skylake(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                             nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated conjugate dot product
    __m512d a_f64x8, b_f64x8;
    __m512d sum_real_f64x8 = _mm512_setzero_pd();
    __m512d sum_imag_f64x8 = _mm512_setzero_pd();
    __m512d compensation_real_f64x8 = _mm512_setzero_pd();
    __m512d compensation_imag_f64x8 = _mm512_setzero_pd();

    // Flipping alternating sign bits lets FMA also handle the real-part subtractions.
    __m512i const sign_flip_f64x8 = _mm512_set_epi64(                                   //
        0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x0000000000000000, //
        0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x0000000000000000  //
    );
nk_vdot_f64c_skylake_cycle:
    if (count_pairs < 4) {
        __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, count_pairs * 2);
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, (nk_f64_t const *)a_pairs);
        b_f64x8 = _mm512_maskz_loadu_pd(mask_m8, (nk_f64_t const *)b_pairs);
        count_pairs = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd((nk_f64_t const *)a_pairs);
        b_f64x8 = _mm512_loadu_pd((nk_f64_t const *)b_pairs);
        a_pairs += 4, b_pairs += 4, count_pairs -= 4;
    }
    __m512d b_swapped_f64x8 = _mm512_permute_pd(b_f64x8, 0x55); //? Same as 0b01010101.

    // TwoProd for real part: a * b
    __m512d product_real_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    __m512d product_real_error_f64x8 = _mm512_fmsub_pd(a_f64x8, b_f64x8, product_real_f64x8);
    // TwoSum for real part
    __m512d tentative_sum_real_f64x8 = _mm512_add_pd(sum_real_f64x8, product_real_f64x8);
    __m512d virtual_addend_real_f64x8 = _mm512_sub_pd(tentative_sum_real_f64x8, sum_real_f64x8);
    __m512d sum_real_error_f64x8 = _mm512_add_pd(
        _mm512_sub_pd(sum_real_f64x8, _mm512_sub_pd(tentative_sum_real_f64x8, virtual_addend_real_f64x8)),
        _mm512_sub_pd(product_real_f64x8, virtual_addend_real_f64x8));
    sum_real_f64x8 = tentative_sum_real_f64x8;
    compensation_real_f64x8 = _mm512_add_pd(compensation_real_f64x8,
                                            _mm512_add_pd(sum_real_error_f64x8, product_real_error_f64x8));

    // TwoProd for imag part: a * b_swapped
    __m512d product_imag_f64x8 = _mm512_mul_pd(a_f64x8, b_swapped_f64x8);
    __m512d product_imag_error_f64x8 = _mm512_fmsub_pd(a_f64x8, b_swapped_f64x8, product_imag_f64x8);
    // TwoSum for imag part
    __m512d tentative_sum_imag_f64x8 = _mm512_add_pd(sum_imag_f64x8, product_imag_f64x8);
    __m512d virtual_addend_imag_f64x8 = _mm512_sub_pd(tentative_sum_imag_f64x8, sum_imag_f64x8);
    __m512d sum_imag_error_f64x8 = _mm512_add_pd(
        _mm512_sub_pd(sum_imag_f64x8, _mm512_sub_pd(tentative_sum_imag_f64x8, virtual_addend_imag_f64x8)),
        _mm512_sub_pd(product_imag_f64x8, virtual_addend_imag_f64x8));
    sum_imag_f64x8 = tentative_sum_imag_f64x8;
    compensation_imag_f64x8 = _mm512_add_pd(compensation_imag_f64x8,
                                            _mm512_add_pd(sum_imag_error_f64x8, product_imag_error_f64x8));

    if (count_pairs) goto nk_vdot_f64c_skylake_cycle;

    // Flip the sign bit in every second scalar before accumulation (to get a_r*b_i - a_i*b_r):
    sum_imag_f64x8 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(sum_imag_f64x8), sign_flip_f64x8));
    compensation_imag_f64x8 = _mm512_castsi512_pd(
        _mm512_xor_si512(_mm512_castpd_si512(compensation_imag_f64x8), sign_flip_f64x8));

    // Compensated horizontal reduction preserving Dot2 error tracking
    result->real = nk_dot_stable_sum_f64x8_skylake_(sum_real_f64x8, compensation_real_f64x8);
    result->imag = nk_dot_stable_sum_f64x8_skylake_(sum_imag_f64x8, compensation_imag_f64x8);
    return nk_success_k;
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

NUMKONG_API nk_status_t nk_dot_f16_skylake(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars,
                                           nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_f16_through_f32_skylake_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_bf16_skylake(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512i a_bf16_i16x32, b_bf16_i16x32;
    __m512 sum_f32x16 = _mm512_setzero_ps();
    __m512i mask_high_u32x16 = _mm512_set1_epi32((int)0xFFFF0000);

nk_dot_bf16_skylake_cycle:
    if (count_scalars < 32) {
        __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, count_scalars);
        a_bf16_i16x32 = _mm512_maskz_loadu_epi16(mask_m32, a_scalars);
        b_bf16_i16x32 = _mm512_maskz_loadu_epi16(mask_m32, b_scalars);
        count_scalars = 0;
    }
    else {
        a_bf16_i16x32 = _mm512_loadu_si512(a_scalars);
        b_bf16_i16x32 = _mm512_loadu_si512(b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }
    __m512 a_even_f32x16 = _mm512_castsi512_ps(_mm512_slli_epi32(a_bf16_i16x32, 16));
    __m512 b_even_f32x16 = _mm512_castsi512_ps(_mm512_slli_epi32(b_bf16_i16x32, 16));
    sum_f32x16 = _mm512_fmadd_ps(a_even_f32x16, b_even_f32x16, sum_f32x16);
    __m512 a_odd_f32x16 = _mm512_castsi512_ps(_mm512_and_si512(a_bf16_i16x32, mask_high_u32x16));
    __m512 b_odd_f32x16 = _mm512_castsi512_ps(_mm512_and_si512(b_bf16_i16x32, mask_high_u32x16));
    sum_f32x16 = _mm512_fmadd_ps(a_odd_f32x16, b_odd_f32x16, sum_f32x16);
    if (count_scalars) goto nk_dot_bf16_skylake_cycle;

    *result = nk_reduce_add_f32x16_skylake_(sum_f32x16);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e4m3_skylake(nk_e4m3_t const *a_scalars, nk_e4m3_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m128i a_e4m3_u8x16, b_e4m3_u8x16;
    __m512 sum_f32x16 = _mm512_setzero_ps();

nk_dot_e4m3_skylake_cycle:
    if (count_scalars < 16) {
        __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)count_scalars);
        a_e4m3_u8x16 = _mm_maskz_loadu_epi8(mask_m16, a_scalars);
        b_e4m3_u8x16 = _mm_maskz_loadu_epi8(mask_m16, b_scalars);
        count_scalars = 0;
    }
    else {
        a_e4m3_u8x16 = _mm_loadu_si128((__m128i const *)a_scalars);
        b_e4m3_u8x16 = _mm_loadu_si128((__m128i const *)b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }
    __m512 a_f32x16 = nk_e4m3x16_to_f32x16_skylake_(a_e4m3_u8x16);
    __m512 b_f32x16 = nk_e4m3x16_to_f32x16_skylake_(b_e4m3_u8x16);
    sum_f32x16 = _mm512_fmadd_ps(a_f32x16, b_f32x16, sum_f32x16);
    if (count_scalars) goto nk_dot_e4m3_skylake_cycle;

    *result = nk_reduce_add_f32x16_skylake_(sum_f32x16);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_skylake(nk_e5m2_t const *a_scalars, nk_e5m2_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // E5M2 shares F16 bias (15): vpunpck*bw against zero places the byte as F16 encoding,
    // so we inline the widen rather than calling the helper 4× — same ops, cleaner code.
    __m512 first_chain_f32x16 = _mm512_setzero_ps();
    __m512 second_chain_f32x16 = _mm512_setzero_ps();
    __m512i const zero_u8x64 = _mm512_setzero_si512();
    __m512i a_u8x64, b_u8x64;

nk_dot_e5m2_skylake_cycle:
    if (count_scalars < 64) {
        __mmask64 mask_m64 = _bzhi_u64(0xFFFFFFFFFFFFFFFFULL, (unsigned int)count_scalars);
        a_u8x64 = _mm512_maskz_loadu_epi8(mask_m64, a_scalars);
        b_u8x64 = _mm512_maskz_loadu_epi8(mask_m64, b_scalars);
        count_scalars = 0;
    }
    else {
        a_u8x64 = _mm512_loadu_si512((__m512i const *)a_scalars);
        b_u8x64 = _mm512_loadu_si512((__m512i const *)b_scalars);
        a_scalars += 64, b_scalars += 64, count_scalars -= 64;
    }
    __m512i a_even_f16x32 = _mm512_unpacklo_epi8(zero_u8x64, a_u8x64);
    __m512i a_odd_f16x32 = _mm512_unpackhi_epi8(zero_u8x64, a_u8x64);
    __m512i b_even_f16x32 = _mm512_unpacklo_epi8(zero_u8x64, b_u8x64);
    __m512i b_odd_f16x32 = _mm512_unpackhi_epi8(zero_u8x64, b_u8x64);
    __m512 a_first_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(a_even_f16x32));
    __m512 a_second_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(a_even_f16x32, 1));
    __m512 a_third_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(a_odd_f16x32));
    __m512 a_fourth_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(a_odd_f16x32, 1));
    __m512 b_first_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(b_even_f16x32));
    __m512 b_second_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(b_even_f16x32, 1));
    __m512 b_third_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(b_odd_f16x32));
    __m512 b_fourth_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(b_odd_f16x32, 1));
    first_chain_f32x16 = _mm512_fmadd_ps(a_first_f32x16, b_first_f32x16, first_chain_f32x16);
    second_chain_f32x16 = _mm512_fmadd_ps(a_second_f32x16, b_second_f32x16, second_chain_f32x16);
    first_chain_f32x16 = _mm512_fmadd_ps(a_third_f32x16, b_third_f32x16, first_chain_f32x16);
    second_chain_f32x16 = _mm512_fmadd_ps(a_fourth_f32x16, b_fourth_f32x16, second_chain_f32x16);
    if (count_scalars) goto nk_dot_e5m2_skylake_cycle;

    *result = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(first_chain_f32x16, second_chain_f32x16));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e2m3_skylake(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Integer dot product for e2m3 using dual-VPSHUFB (LUT) + VPMADDUBSW (unsigned × signed).
    // 64 elements per iteration using AVX-512BW. Result = i32_dot / 256.0f (exact).
    //
    // LUTs replicated 4× for 512-bit VPSHUFB (operates per 128-bit lane):
    __m512i const lut_low_u8x64 = _mm512_set_epi8(                 //
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, //
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, //
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, //
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    __m512i const lut_high_u8x64 = _mm512_set_epi8(                        //
        120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32, //
        120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32, //
        120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32, //
        120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32);
    __m512i const nibble_mask_u8x64 = _mm512_set1_epi8(0x0F);
    __m512i const magnitude_mask_u8x64 = _mm512_set1_epi8(0x1F);
    __m512i const half_select_u8x64 = _mm512_set1_epi8(0x10);
    __m512i const sign_mask_u8x64 = _mm512_set1_epi8(0x20);
    __m512i const ones_i16x32 = _mm512_set1_epi16(1);
    __m512i sum_i32x16 = _mm512_setzero_si512();
    __m512i a_e2m3_u8x64, b_e2m3_u8x64;

nk_dot_e2m3_skylake_cycle:
    if (count_scalars < 64) {
        __mmask64 mask_m64 = (__mmask64)_bzhi_u64(0xFFFFFFFFFFFFFFFF, count_scalars);
        a_e2m3_u8x64 = _mm512_maskz_loadu_epi8(mask_m64, a_scalars);
        b_e2m3_u8x64 = _mm512_maskz_loadu_epi8(mask_m64, b_scalars);
        count_scalars = 0;
    }
    else {
        a_e2m3_u8x64 = _mm512_loadu_si512((__m512i const *)a_scalars);
        b_e2m3_u8x64 = _mm512_loadu_si512((__m512i const *)b_scalars);
        a_scalars += 64, b_scalars += 64, count_scalars -= 64;
    }

    // The low four magnitude bits index VPSHUFB; bit four selects the table half.
    __m512i a_magnitude_u8x64 = _mm512_and_si512(a_e2m3_u8x64, magnitude_mask_u8x64);
    __m512i b_magnitude_u8x64 = _mm512_and_si512(b_e2m3_u8x64, magnitude_mask_u8x64);
    __m512i a_shuffle_index_u8x64 = _mm512_and_si512(a_magnitude_u8x64, nibble_mask_u8x64);
    __m512i b_shuffle_index_u8x64 = _mm512_and_si512(b_magnitude_u8x64, nibble_mask_u8x64);

    // Bit-4 select via kmask (cleaner than Haswell's vector compare)
    __mmask64 a_high_select_m64 = _mm512_test_epi8_mask(a_magnitude_u8x64, half_select_u8x64);
    __mmask64 b_high_select_m64 = _mm512_test_epi8_mask(b_magnitude_u8x64, half_select_u8x64);

    // Dual VPSHUFB + mask-blend for 32-entry LUT
    __m512i a_unsigned_u8x64 = _mm512_mask_blend_epi8(a_high_select_m64,
                                                      _mm512_shuffle_epi8(lut_low_u8x64, a_shuffle_index_u8x64),
                                                      _mm512_shuffle_epi8(lut_high_u8x64, a_shuffle_index_u8x64));
    __m512i b_unsigned_u8x64 = _mm512_mask_blend_epi8(b_high_select_m64,
                                                      _mm512_shuffle_epi8(lut_low_u8x64, b_shuffle_index_u8x64),
                                                      _mm512_shuffle_epi8(lut_high_u8x64, b_shuffle_index_u8x64));

    // Combined sign: (a ^ b) & 0x20, negate b where signs differ using kmask
    __m512i sign_combined_u8x64 = _mm512_and_si512(_mm512_xor_si512(a_e2m3_u8x64, b_e2m3_u8x64), sign_mask_u8x64);
    __mmask64 negate_mask_m64 = _mm512_test_epi8_mask(sign_combined_u8x64, sign_combined_u8x64);
    __m512i b_signed_i8x64 = _mm512_mask_sub_epi8(b_unsigned_u8x64, negate_mask_m64, _mm512_setzero_si512(),
                                                  b_unsigned_u8x64);

    // VPMADDUBSW: a_unsigned[u8] × b_signed[i8] → i16 pairs
    __m512i products_i16x32 = _mm512_maddubs_epi16(a_unsigned_u8x64, b_signed_i8x64);
    // VPMADDWD with ones: i16 pairs → i32
    sum_i32x16 = _mm512_add_epi32(sum_i32x16, _mm512_madd_epi16(products_i16x32, ones_i16x32));

    if (count_scalars) goto nk_dot_e2m3_skylake_cycle;
    *result = (nk_f32_t)_mm512_reduce_add_epi32(sum_i32x16) / 256.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e3m2_skylake(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Integer dot product for e3m2 using dual-VPSHUFB (low-byte LUT) + VPMADDWD (i16 × i16 → i32).
    // 64 elements per iteration using AVX-512BW. Magnitudes reach 448, requiring i16.
    // Result = i32_dot / 256.0f (exact, no rounding error).
    //
    __m512i const lut_low_byte_first_u8x64 = _mm512_set_epi8(  //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0, //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0, //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0, //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __m512i const lut_low_byte_second_u8x64 = _mm512_set_epi8(                                                    //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32, //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32, //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32, //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32);
    __m512i const nibble_mask_u8x64 = _mm512_set1_epi8(0x0F);
    __m512i const magnitude_mask_u8x64 = _mm512_set1_epi8(0x1F);
    __m512i const half_select_u8x64 = _mm512_set1_epi8(0x10);
    __m512i const sign_mask_u8x64 = _mm512_set1_epi8(0x20);
    __m512i const ones_u8x64 = _mm512_set1_epi8(1);
    __m512i sum_i32x16 = _mm512_setzero_si512();
    __m512i a_e3m2_u8x64, b_e3m2_u8x64;

nk_dot_e3m2_skylake_cycle:
    if (count_scalars < 64) {
        __mmask64 mask_m64 = (__mmask64)_bzhi_u64(0xFFFFFFFFFFFFFFFF, count_scalars);
        a_e3m2_u8x64 = _mm512_maskz_loadu_epi8(mask_m64, a_scalars);
        b_e3m2_u8x64 = _mm512_maskz_loadu_epi8(mask_m64, b_scalars);
        count_scalars = 0;
    }
    else {
        a_e3m2_u8x64 = _mm512_loadu_si512((__m512i const *)a_scalars);
        b_e3m2_u8x64 = _mm512_loadu_si512((__m512i const *)b_scalars);
        a_scalars += 64, b_scalars += 64, count_scalars -= 64;
    }

    // Extract 5-bit magnitude, split into low 4 bits and bit 4
    __m512i a_magnitude_u8x64 = _mm512_and_si512(a_e3m2_u8x64, magnitude_mask_u8x64);
    __m512i b_magnitude_u8x64 = _mm512_and_si512(b_e3m2_u8x64, magnitude_mask_u8x64);
    __m512i a_shuffle_index_u8x64 = _mm512_and_si512(a_magnitude_u8x64, nibble_mask_u8x64);
    __m512i b_shuffle_index_u8x64 = _mm512_and_si512(b_magnitude_u8x64, nibble_mask_u8x64);

    // Bit-4 select via kmask
    __mmask64 a_high_select_m64 = _mm512_test_epi8_mask(a_magnitude_u8x64, half_select_u8x64);
    __mmask64 b_high_select_m64 = _mm512_test_epi8_mask(b_magnitude_u8x64, half_select_u8x64);

    // Dual VPSHUFB + mask-blend for low bytes
    __m512i a_low_byte_u8x64 = _mm512_mask_blend_epi8(
        a_high_select_m64, _mm512_shuffle_epi8(lut_low_byte_first_u8x64, a_shuffle_index_u8x64),
        _mm512_shuffle_epi8(lut_low_byte_second_u8x64, a_shuffle_index_u8x64));
    __m512i b_low_byte_u8x64 = _mm512_mask_blend_epi8(
        b_high_select_m64, _mm512_shuffle_epi8(lut_low_byte_first_u8x64, b_shuffle_index_u8x64),
        _mm512_shuffle_epi8(lut_low_byte_second_u8x64, b_shuffle_index_u8x64));

    // High byte: 1 iff magnitude >= 28 (unsigned compare via _mm512_cmpge_epu8_mask)
    __mmask64 a_high_mask_m64 = _mm512_cmpge_epu8_mask(a_magnitude_u8x64, _mm512_set1_epi8(28));
    __mmask64 b_high_mask_m64 = _mm512_cmpge_epu8_mask(b_magnitude_u8x64, _mm512_set1_epi8(28));
    __m512i a_high_byte_u8x64 = _mm512_maskz_mov_epi8(a_high_mask_m64, ones_u8x64);
    __m512i b_high_byte_u8x64 = _mm512_maskz_mov_epi8(b_high_mask_m64, ones_u8x64);

    // Interleave low and high bytes into i16
    __m512i a_low_i16x32 = _mm512_unpacklo_epi8(a_low_byte_u8x64, a_high_byte_u8x64);
    __m512i a_high_i16x32 = _mm512_unpackhi_epi8(a_low_byte_u8x64, a_high_byte_u8x64);
    __m512i b_low_i16x32 = _mm512_unpacklo_epi8(b_low_byte_u8x64, b_high_byte_u8x64);
    __m512i b_high_i16x32 = _mm512_unpackhi_epi8(b_low_byte_u8x64, b_high_byte_u8x64);

    // Widen the combined sign bits to match the unpacked 16-bit lanes.
    __m512i sign_combined_u8x64 = _mm512_and_si512(_mm512_xor_si512(a_e3m2_u8x64, b_e3m2_u8x64), sign_mask_u8x64);
    __mmask64 negate_u8_mask_m64 = _mm512_test_epi8_mask(sign_combined_u8x64, sign_combined_u8x64);
    // Extract the sign bits in unpacklo lane order.
    __mmask32 negate_low_i16_m32 = (__mmask32)_pext_u64(negate_u8_mask_m64, 0x00FF00FF00FF00FFULL);
    __mmask32 negate_high_i16_m32 = (__mmask32)_pext_u64(negate_u8_mask_m64, 0xFF00FF00FF00FF00ULL);
    // Negate b at i16 level using mask_sub
    __m512i b_signed_low_i16x32 = _mm512_mask_sub_epi16(b_low_i16x32, negate_low_i16_m32, _mm512_setzero_si512(),
                                                        b_low_i16x32);
    __m512i b_signed_high_i16x32 = _mm512_mask_sub_epi16(b_high_i16x32, negate_high_i16_m32, _mm512_setzero_si512(),
                                                         b_high_i16x32);

    // VPMADDWD: a_i16 × b_signed_i16 → i32 accumulator
    sum_i32x16 = _mm512_add_epi32(sum_i32x16, _mm512_madd_epi16(a_low_i16x32, b_signed_low_i16x32));
    sum_i32x16 = _mm512_add_epi32(sum_i32x16, _mm512_madd_epi16(a_high_i16x32, b_signed_high_i16x32));

    if (count_scalars) goto nk_dot_e3m2_skylake_cycle;
    *result = (nk_f32_t)_mm512_reduce_add_epi32(sum_i32x16) / 256.0f;
    return nk_success_k;
}

#pragma endregion F16 and BF16 Floats

#pragma region I8 and U8 Integers

NUMKONG_API nk_status_t nk_dot_i8_skylake(nk_i8_t const *a_scalars, nk_i8_t const *b_scalars, nk_size_t count_scalars,
                                          nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512i sum_i32x16 = _mm512_setzero_si512();
    nk_size_t idx_scalars = 0;
    for (; idx_scalars + 32 <= count_scalars; idx_scalars += 32) {
        // Load 32 bytes at a time and widen to i16
        __m256i a_i8x32 = _mm256_loadu_si256((__m256i const *)(a_scalars + idx_scalars));
        __m256i b_i8x32 = _mm256_loadu_si256((__m256i const *)(b_scalars + idx_scalars));
        __m512i a_i16x32 = _mm512_cvtepi8_epi16(a_i8x32);
        __m512i b_i16x32 = _mm512_cvtepi8_epi16(b_i8x32);
        // VPMADDWD: 5cy (0.5/cy) @ p05 - multiply adjacent i16 pairs, add to i32
        sum_i32x16 = _mm512_add_epi32(sum_i32x16, _mm512_madd_epi16(a_i16x32, b_i16x32));
    }
    if (idx_scalars < count_scalars) {
        __mmask32 tail_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)(count_scalars - idx_scalars));
        __m512i a_i16x32 = _mm512_cvtepi8_epi16(_mm256_maskz_loadu_epi8(tail_m32, a_scalars + idx_scalars));
        __m512i b_i16x32 = _mm512_cvtepi8_epi16(_mm256_maskz_loadu_epi8(tail_m32, b_scalars + idx_scalars));
        sum_i32x16 = _mm512_add_epi32(sum_i32x16, _mm512_madd_epi16(a_i16x32, b_i16x32));
    }
    *result = _mm512_reduce_add_epi32(sum_i32x16);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u8_skylake(nk_u8_t const *a_scalars, nk_u8_t const *b_scalars, nk_size_t count_scalars,
                                          nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512i sum_i32x16 = _mm512_setzero_si512();
    nk_size_t idx_scalars = 0;
    for (; idx_scalars + 32 <= count_scalars; idx_scalars += 32) {
        // Load 32 bytes and zero-extend to i16 (u8 → u16 via zero-extension)
        __m256i a_u8x32 = _mm256_loadu_si256((__m256i const *)(a_scalars + idx_scalars));
        __m256i b_u8x32 = _mm256_loadu_si256((__m256i const *)(b_scalars + idx_scalars));
        __m512i a_u16x32 = _mm512_cvtepu8_epi16(a_u8x32);
        __m512i b_u16x32 = _mm512_cvtepu8_epi16(b_u8x32);
        // VPMADDWD: 5cy (0.5/cy) @ p05 - multiply adjacent i16 pairs, add to i32
        sum_i32x16 = _mm512_add_epi32(sum_i32x16, _mm512_madd_epi16(a_u16x32, b_u16x32));
    }
    if (idx_scalars < count_scalars) {
        __mmask32 tail_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)(count_scalars - idx_scalars));
        __m512i a_u16x32 = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(tail_m32, a_scalars + idx_scalars));
        __m512i b_u16x32 = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(tail_m32, b_scalars + idx_scalars));
        sum_i32x16 = _mm512_add_epi32(sum_i32x16, _mm512_madd_epi16(a_u16x32, b_u16x32));
    }
    *result = (nk_u32_t)_mm512_reduce_add_epi32(sum_i32x16);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e2m1_skylake(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_e2m1x128_state_skylake_t state;
    nk_dot_e2m1x128_init_skylake(&state);
    nk_b512_vec_t a_vec, b_vec;
    for (; n >= 128; n -= 128, a += 64, b += 64) {
        a_vec.zmm = _mm512_loadu_si512((__m512i const *)a);
        b_vec.zmm = _mm512_loadu_si512((__m512i const *)b);
        nk_dot_e2m1x128_update_skylake(&state, a_vec, b_vec, 0, 128);
    }
    if (n) {
        nk_partial_load_b4x128_skylake_(a, &a_vec, n);
        nk_partial_load_b4x128_skylake_(b, &b_vec, n);
        nk_dot_e2m1x128_update_skylake(&state, a_vec, b_vec, 0, n);
    }
    *result = (nk_f32_t)_mm512_reduce_add_epi32(state.sum_i32x16) * 0.25f;
    return nk_success_k;
}

#pragma endregion I8 and U8 Integers
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_nvfp4_skylake(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_dot_nvfp4x128_state_skylake_t state;
    nk_dot_nvfp4x128_operand_skylake_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_nvfp4x128_init_skylake(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_skylake_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_skylake_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_skylake_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_skylake_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_nvfp4x128_update_skylake(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_skylake(&state, &state, &state, &state, n, &sums_vec);
    *result = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_nvfp4_skylake(            //
    nk_nvfp4_cref_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(count, nk_nvfp4_k);
    // Sums dot the run with ones and squares dot it with itself; other strides step one block
    nk_dot_nvfp4x128_state_skylake_t sum_state, sumsq_state;
    nk_dot_nvfp4x128_operand_skylake_t ones_operand, operand;
    nk_b128_vec_t sums_vec;
    nk_nvfp4x128_ones_skylake_(&ones_operand);
    nk_dot_nvfp4x128_init_skylake(&sum_state), nk_dot_nvfp4x128_init_skylake(&sumsq_state);
    nk_size_t const step_dimensions = stride == 8 ? 128 : 16;
    for (nk_size_t dimensions = 0; dimensions < count; dimensions += step_dimensions) {
        nk_size_t const active_dimensions = count - dimensions < step_dimensions ? count - dimensions : step_dimensions;
        nk_nvfp4_cref_t source;
        source.elements = data->elements + dimensions / 16 * stride;
        source.scales = data->scales + dimensions / 16 * (stride / 8), source.tensor_scale = data->tensor_scale;
        if (active_dimensions == 128) nk_load_nvfp4x128_skylake_(source, &operand);
        else nk_partial_load_nvfp4x128_skylake_(source, &operand, active_dimensions);
        nk_dot_nvfp4x128_update_skylake(&sum_state, operand, ones_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_skylake(&sumsq_state, operand, operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_skylake(&sum_state, &sumsq_state, &sum_state, &sumsq_state, count, &sums_vec);
    *sum_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], data->tensor_scale, NUMKONG_NULL);
    *sumsq_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], data->tensor_scale, data->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE

#endif // NUMKONG_TARGET_SKYLAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SKYLAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_DOT_SKYLAKE_H
