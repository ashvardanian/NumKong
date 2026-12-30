/**
 *  @file include/numkong/dot/genoa.h
 *  @author Ash Vardanian
 *  @date June 4, 2024
 *  @brief SIMD-accelerated dot products for Genoa.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_genoa_instructions Key AVX-512 BF16 Instructions
 *
 *  @verbatim
 *  Intrinsic         Instruction                  Genoa      Alder Lake
 *  _mm512_dpbf16_ps  VDPBF16PS (ZMM, ZMM, ZMM)    6cy @ p01  8cy @ p0+p0+p5+p5
 *  _mm512_fmadd_ps   VFMADD132PS (ZMM, ZMM, ZMM)  4cy @ p01  4cy @ p0
 *  _mm512_add_ps     VADDPS (ZMM, ZMM, ZMM)       4cy @ p01  3cy @ p05
 *  @endverbatim
 *
 *  AMD Genoa introduces native AVX-512 BF16 support with VDPBF16PS, which computes two BF16 dot
 *  products per 32-bit lane, 32 BF16 multiplies accumulated into 16 FP32 values per instruction.
 *  This doubles FP32 FMA throughput for BF16 workloads, ideal for machine learning inference.
 *
 *  @section dot_genoa_stateful Stateful Streaming Logic
 *
 *  To build memory-optimal tiled algorithms, this file defines following structures and
 *  force-inlined @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_state_bf16x32 with native BF16 dot-products using VDPBF16PS,
 *  - nk_dot_state_through_bf16 for FP8 inputs (e4m3, e5m2) converted to BF16.
 *
 *  @code{.c}
 *  nk_dot_state_bf16x32_genoa_t state_first, state_second, state_third, state_fourth;
 *  nk_b512_vec_t query_bf16x32, target_first_bf16x32, target_second_bf16x32, target_third_bf16x32, target_fourth;
 *  nk_dot_init_bf16x32_genoa(&state_first);
 *  nk_dot_init_bf16x32_genoa(&state_second);
 *  nk_dot_init_bf16x32_genoa(&state_third);
 *  nk_dot_init_bf16x32_genoa(&state_fourth);
 *  for (nk_size_t index = 0; index + 32 <= depth; index += 32) {
 *      query_bf16x32.zmm = _mm512_loadu_si512(query_ptr + index);
 *      target_first_bf16x32.zmm = _mm512_loadu_si512(target_first_ptr + index);
 *      target_second_bf16x32.zmm = _mm512_loadu_si512(target_second_ptr + index);
 *      target_third_bf16x32.zmm = _mm512_loadu_si512(target_third_ptr + index);
 *      target_fourth.zmm = _mm512_loadu_si512(target_fourth_ptr + index);
 *      nk_dot_update_bf16x32_genoa(&state_first, query_bf16x32, target_first_bf16x32, index, 32);
 *      nk_dot_update_bf16x32_genoa(&state_second, query_bf16x32, target_second_bf16x32, index, 32);
 *      nk_dot_update_bf16x32_genoa(&state_third, query_bf16x32, target_third_bf16x32, index, 32);
 *      nk_dot_update_bf16x32_genoa(&state_fourth, query_bf16x32, target_fourth, index, 32);
 *  }
 *  nk_b128_vec_t results_f32x4;
 *  nk_dot_finalize_bf16x32_genoa(&state_first, &state_second, &state_third, &state_fourth, depth, &results_f32x4);
 *  @endcode
 *
 *  FP8 types (e4m3, e5m2) are upcast to BF16 using Ice Lake conversion functions, then accumulated
 *  using the native BF16 dot-product circuitry:
 *
 *  @code{.c}
 *  nk_dot_state_through_bf16_genoa_t_ state_first, state_second, state_third, state_fourth;
 *  nk_b512_vec_t query_bf16x32, target_first_bf16x32, target_second_bf16x32, target_third_bf16x32, target_fourth;
 *  nk_dot_init_through_bf16_genoa_(&state_first);
 *  nk_dot_init_through_bf16_genoa_(&state_second);
 *  nk_dot_init_through_bf16_genoa_(&state_third);
 *  nk_dot_init_through_bf16_genoa_(&state_fourth);
 *  for (nk_size_t index = 0; index + 32 <= depth; index += 32) {
 *      nk_load_e4m3x32_to_bf16x32_icelake_(query_ptr + index, &query_bf16x32);
 *      nk_load_e4m3x32_to_bf16x32_icelake_(target_first_ptr + index, &target_first_bf16x32);
 *      nk_load_e4m3x32_to_bf16x32_icelake_(target_second_ptr + index, &target_second_bf16x32);
 *      nk_load_e4m3x32_to_bf16x32_icelake_(target_third_ptr + index, &target_third_bf16x32);
 *      nk_load_e4m3x32_to_bf16x32_icelake_(target_fourth_ptr + index, &target_fourth);
 *      nk_dot_update_through_bf16_genoa_(&state_first, query_bf16x32, target_first_bf16x32, index, 32);
 *      nk_dot_update_through_bf16_genoa_(&state_second, query_bf16x32, target_second_bf16x32, index, 32);
 *      nk_dot_update_through_bf16_genoa_(&state_third, query_bf16x32, target_third_bf16x32, index, 32);
 *      nk_dot_update_through_bf16_genoa_(&state_fourth, query_bf16x32, target_fourth, index, 32);
 *  }
 *  nk_b128_vec_t results_f32x4;
 *  nk_dot_finalize_through_bf16_genoa_(&state_first, &state_second, &state_third, &state_fourth,
 *      depth, &results_f32x4);
 *  @endcode
 */
#ifndef NUMKONG_DOT_GENOA_H
#define NUMKONG_DOT_GENOA_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_GENOA_

#include "numkong/types.h"          // `nk_size_t`
#include "numkong/cast/icelake.h"   // `nk_e4m3x32_to_bf16x32_icelake_`
#include "numkong/reduce/skylake.h" // `nk_reduce_add_f32x16_skylake_`
#include "numkong/dot/skylake.h"    // `nk_dot_finalize_through_f32_skylake_`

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

/** Dot product of BF16 vectors, accumulated in F32 with @c VDPBF16PS. */
NUMKONG_INLINE void nk_dot_bf16_through_f32_genoa_(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                                   nk_size_t count_scalars, nk_f32_t *result) {
    __m512i a_bf16x32, b_bf16x32;
    __m512 sum_f32x16 = _mm512_setzero_ps();

nk_dot_bf16_genoa_cycle:
    if (count_scalars < 32) {
        __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, count_scalars);
        a_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, a_scalars);
        b_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, b_scalars);
        count_scalars = 0;
    }
    else {
        a_bf16x32 = _mm512_loadu_epi16(a_scalars);
        b_bf16x32 = _mm512_loadu_epi16(b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }
    sum_f32x16 = _mm512_dpbf16_ps(sum_f32x16, nk_m512bh_from_m512i_(a_bf16x32), nk_m512bh_from_m512i_(b_bf16x32));
    if (count_scalars) goto nk_dot_bf16_genoa_cycle;

    *result = nk_reduce_add_f32x16_skylake_(sum_f32x16);
}

typedef nk_dot_state_through_f32_skylake_t_ nk_dot_state_through_bf16_genoa_t_;

NUMKONG_INLINE void nk_dot_init_through_bf16_genoa_(nk_dot_state_through_bf16_genoa_t_ *state) {
    state->sum_f32x16 = _mm512_setzero();
}

NUMKONG_INLINE void nk_dot_update_through_bf16_genoa_(nk_dot_state_through_bf16_genoa_t_ *state, nk_b512_vec_t a,
                                                      nk_b512_vec_t b, nk_size_t depth_offset,
                                                      nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->sum_f32x16 = _mm512_dpbf16_ps(state->sum_f32x16, nk_m512bh_from_m512i_(a.zmm), nk_m512bh_from_m512i_(b.zmm));
}

NUMKONG_INLINE void nk_dot_finalize_through_bf16_genoa_(                                                  //
    nk_dot_state_through_bf16_genoa_t_ const *state_a, nk_dot_state_through_bf16_genoa_t_ const *state_b, //
    nk_dot_state_through_bf16_genoa_t_ const *state_c, nk_dot_state_through_bf16_genoa_t_ const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_f32_skylake_(state_a, state_b, state_c, state_d, total_dimensions, result);
}

typedef nk_dot_state_through_bf16_genoa_t_ nk_dot_state_bf16x32_genoa_t;

NUMKONG_INLINE void nk_dot_init_bf16x32_genoa(nk_dot_state_bf16x32_genoa_t *state) {
    nk_dot_init_through_bf16_genoa_(state);
}

NUMKONG_INLINE void nk_dot_update_bf16x32_genoa(nk_dot_state_bf16x32_genoa_t *state, nk_b512_vec_t a, nk_b512_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_dot_update_through_bf16_genoa_(state, a, b, depth_offset, active_dimensions);
}

NUMKONG_INLINE void nk_dot_finalize_bf16x32_genoa(nk_dot_state_bf16x32_genoa_t const *state_a,
                                                  nk_dot_state_bf16x32_genoa_t const *state_b,
                                                  nk_dot_state_bf16x32_genoa_t const *state_c,
                                                  nk_dot_state_bf16x32_genoa_t const *state_d,
                                                  nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_bf16_genoa_(state_a, state_b, state_c, state_d, total_dimensions, result);
}

#if NUMKONG_TARGET_GENOA
#if NUMKONG_FAMILY_DOT

NUMKONG_API nk_status_t nk_dot_bf16_genoa(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                          nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_bf16_through_f32_genoa_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_bf16c_genoa(nk_bf16c_t const *a_pairs, nk_bf16c_t const *b_pairs, nk_size_t count_pairs,
                                           nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512i a_bf16x32, b_bf16x32;
    __m512 sum_real_f32x16 = _mm512_setzero_ps();
    __m512 sum_imag_f32x16 = _mm512_setzero_ps();

    // We take into account, that FMS is the same as FMA with a negative multiplier.
    // To multiply a floating-point value by -1, we can use the `XOR` instruction to flip the sign bit.
    // This way we can avoid the shuffling and the need for separate real and imaginary parts.
    // For the imaginary part of the product, we would need to swap the real and imaginary parts of
    // one of the vectors.
    __m512i const sign_flip_bf16x32 = _mm512_set1_epi32(0x80000000);
    __m512i const swap_adjacent_bf16x32 = _mm512_set_epi8(              //
        61, 60, 63, 62, 57, 56, 59, 58, 53, 52, 55, 54, 49, 48, 51, 50, // 4th 128-bit lane
        45, 44, 47, 46, 41, 40, 43, 42, 37, 36, 39, 38, 33, 32, 35, 34, // 3rd 128-bit lane
        29, 28, 31, 30, 25, 24, 27, 26, 21, 20, 23, 22, 17, 16, 19, 18, // 2nd 128-bit lane
        13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2            // 1st 128-bit lane
    );

nk_dot_bf16c_genoa_cycle:
    if (count_pairs < 16) {
        __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, count_pairs * 2);
        a_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, (nk_i16_t const *)a_pairs);
        b_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, (nk_i16_t const *)b_pairs);
        count_pairs = 0;
    }
    else {
        a_bf16x32 = _mm512_loadu_epi16((nk_i16_t const *)a_pairs);
        b_bf16x32 = _mm512_loadu_epi16((nk_i16_t const *)b_pairs);
        a_pairs += 16, b_pairs += 16, count_pairs -= 16;
    }
    sum_real_f32x16 = _mm512_dpbf16_ps(sum_real_f32x16,
                                       nk_m512bh_from_m512i_(_mm512_xor_si512(b_bf16x32, sign_flip_bf16x32)),
                                       nk_m512bh_from_m512i_(a_bf16x32));
    sum_imag_f32x16 = _mm512_dpbf16_ps(sum_imag_f32x16,
                                       nk_m512bh_from_m512i_(_mm512_shuffle_epi8(b_bf16x32, swap_adjacent_bf16x32)),
                                       nk_m512bh_from_m512i_(a_bf16x32));
    if (count_pairs) goto nk_dot_bf16c_genoa_cycle;

    // Reduce horizontal sums:
    result->real = nk_reduce_add_f32x16_skylake_(sum_real_f32x16);
    result->imag = nk_reduce_add_f32x16_skylake_(sum_imag_f32x16);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_bf16c_genoa(nk_bf16c_t const *a_pairs, nk_bf16c_t const *b_pairs, nk_size_t count_pairs,
                                            nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512i a_bf16x32, b_bf16x32;
    __m512 sum_real_f32x16 = _mm512_setzero_ps();
    __m512 sum_imag_f32x16 = _mm512_setzero_ps();

    // We take into account, that FMS is the same as FMA with a negative multiplier.
    // To multiply a floating-point value by -1, we can use the `XOR` instruction to flip the sign bit.
    // This way we can avoid the shuffling and the need for separate real and imaginary parts.
    // For the imaginary part of the product, we would need to swap the real and imaginary parts of
    // one of the vectors.
    __m512i const sign_flip_bf16x32 = _mm512_set1_epi32(0x80000000);
    __m512i const swap_adjacent_bf16x32 = _mm512_set_epi8(              //
        61, 60, 63, 62, 57, 56, 59, 58, 53, 52, 55, 54, 49, 48, 51, 50, // 4th 128-bit lane
        45, 44, 47, 46, 41, 40, 43, 42, 37, 36, 39, 38, 33, 32, 35, 34, // 3rd 128-bit lane
        29, 28, 31, 30, 25, 24, 27, 26, 21, 20, 23, 22, 17, 16, 19, 18, // 2nd 128-bit lane
        13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2            // 1st 128-bit lane
    );

nk_vdot_bf16c_genoa_cycle:
    if (count_pairs < 16) {
        __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, count_pairs * 2);
        a_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, (nk_i16_t const *)a_pairs);
        b_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, (nk_i16_t const *)b_pairs);
        count_pairs = 0;
    }
    else {
        a_bf16x32 = _mm512_loadu_epi16((nk_i16_t const *)a_pairs);
        b_bf16x32 = _mm512_loadu_epi16((nk_i16_t const *)b_pairs);
        a_pairs += 16, b_pairs += 16, count_pairs -= 16;
    }
    sum_real_f32x16 = _mm512_dpbf16_ps(sum_real_f32x16, nk_m512bh_from_m512i_(a_bf16x32),
                                       nk_m512bh_from_m512i_(b_bf16x32));
    a_bf16x32 = _mm512_xor_si512(a_bf16x32, sign_flip_bf16x32);
    b_bf16x32 = _mm512_shuffle_epi8(b_bf16x32, swap_adjacent_bf16x32);
    sum_imag_f32x16 = _mm512_dpbf16_ps(sum_imag_f32x16, nk_m512bh_from_m512i_(a_bf16x32),
                                       nk_m512bh_from_m512i_(b_bf16x32));
    if (count_pairs) goto nk_vdot_bf16c_genoa_cycle;

    // Reduce horizontal sums:
    result->real = nk_reduce_add_f32x16_skylake_(sum_real_f32x16);
    result->imag = nk_reduce_add_f32x16_skylake_(sum_imag_f32x16);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_genoa(nk_e5m2_t const *a_scalars, nk_e5m2_t const *b_scalars,
                                          nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256i a_e5m2x32, b_e5m2x32;
    __m512 sum_f32x16 = _mm512_setzero_ps();

nk_dot_e5m2_genoa_cycle:
    if (count_scalars < 32) {
        __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, count_scalars);
        a_e5m2x32 = _mm256_maskz_loadu_epi8(mask_m32, a_scalars);
        b_e5m2x32 = _mm256_maskz_loadu_epi8(mask_m32, b_scalars);
        count_scalars = 0;
    }
    else {
        a_e5m2x32 = _mm256_loadu_epi8(a_scalars);
        b_e5m2x32 = _mm256_loadu_epi8(b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }
    // Convert E5M2 to BF16 and compute dot product
    __m512i a_bf16x32 = nk_e5m2x32_to_bf16x32_icelake_(a_e5m2x32);
    __m512i b_bf16x32 = nk_e5m2x32_to_bf16x32_icelake_(b_e5m2x32);
    sum_f32x16 = _mm512_dpbf16_ps(sum_f32x16, nk_m512bh_from_m512i_(a_bf16x32), nk_m512bh_from_m512i_(b_bf16x32));
    if (count_scalars) goto nk_dot_e5m2_genoa_cycle;

    *result = nk_reduce_add_f32x16_skylake_(sum_f32x16);
    return nk_success_k;
}

#endif // NUMKONG_FAMILY_DOT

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
#endif // NUMKONG_DOT_GENOA_H
