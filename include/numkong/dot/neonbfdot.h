/**
 *  @file include/numkong/dot/neonbfdot.h
 *  @author Ash Vardanian
 *  @date June 3, 2024
 *  @brief SIMD-accelerated dot products for NEON BF16.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_neonbfdot_instructions ARM NEON BF16 Instructions (ARMv8.6-BF16)
 *
 *  @verbatim
 *  Intrinsic      Instruction               A76       M5
 *  vbfdotq_f32    BFDOT (V.4S, V.8H, V.8H)  3cy @ 2p  2cy @ 1p
 *  vcvt_f32_bf16  BFCVTN (V.4H, V.4S)       3cy @ 2p  3cy @ 4p
 *  vld1q_bf16     LD1 (V.8H)                4cy @ 2p  4cy @ 3p
 *  vaddvq_f32     FADDP+FADDP (V.4S)        4cy @ 1p  8cy @ 1p
 *  vpaddq_f32     FADDP (V.4S, V.4S, V.4S)  2cy @ 2p  3cy @ 4p
 *  vfmaq_f32      FMLA (V.4S, V.4S, V.4S)   4cy @ 2p  3cy @ 4p
 *  vfmsq_f32      FMLS (V.4S, V.4S, V.4S)   4cy @ 2p  3cy @ 4p
 *  @endverbatim
 *
 *  The ARMv8.6-BF16 extension provides the BFDOT instruction for accelerated BF16 dot products,
 *  targeting machine learning inference workloads. BF16 trades mantissa precision (7 bits vs 10 in
 *  FP16) for a larger exponent range matching FP32, eliminating overflow concerns during training.
 *
 *  BFDOT computes two BF16 dot products per lane, accumulating directly into FP32 without explicit
 *  conversion. This provides higher throughput than FP16 convert-then-FMA sequences for ML
 *  inference where the reduced precision is acceptable.
 *
 *  @section dot_neonbfdot_stateful Stateful Streaming Logic
 *
 *  To build memory-optimal tiled algorithms, this file defines following structures and
 *  force-inlined @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_bf16x8 state with native BFDOT bf16 dot-products.
 *
 *  @code{.c}
 *  nk_dot_bf16x8_state_neonbfdot_t state_first, state_second, state_third, state_fourth;
 *  bfloat16x8_t query_bf16x8, target_first_bf16x8, target_second_bf16x8, target_third_bf16x8, target_fourth_bf16x8;
 *  nk_dot_bf16x8_init_neonbfdot(&state_first);
 *  nk_dot_bf16x8_init_neonbfdot(&state_second);
 *  nk_dot_bf16x8_init_neonbfdot(&state_third);
 *  nk_dot_bf16x8_init_neonbfdot(&state_fourth);
 *  for (nk_size_t index = 0; index + 8 <= depth; index += 8) {
 *      query_bf16x8 = vld1q_bf16(query_ptr + index);
 *      target_first_bf16x8 = vld1q_bf16(target_first_ptr + index);
 *      target_second_bf16x8 = vld1q_bf16(target_second_ptr + index);
 *      target_third_bf16x8 = vld1q_bf16(target_third_ptr + index);
 *      target_fourth_bf16x8 = vld1q_bf16(target_fourth_ptr + index);
 *      nk_dot_bf16x8_update_neonbfdot(&state_first, query_bf16x8, target_first_bf16x8, index, 8);
 *      nk_dot_bf16x8_update_neonbfdot(&state_second, query_bf16x8, target_second_bf16x8, index, 8);
 *      nk_dot_bf16x8_update_neonbfdot(&state_third, query_bf16x8, target_third_bf16x8, index, 8);
 *      nk_dot_bf16x8_update_neonbfdot(&state_fourth, query_bf16x8, target_fourth_bf16x8, index, 8);
 *  }
 *  float32x4_t results_f32x4;
 *  nk_dot_bf16x8_finalize_neonbfdot(&state_first, &state_second, &state_third, &state_fourth, depth, &results_f32x4);
 *  @endcode
 */
#ifndef NUMKONG_DOT_NEONBFDOT_H
#define NUMKONG_DOT_NEONBFDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONBFDOT_

#include "numkong/types.h"      // `nk_size_t`
#include "numkong/cast/neon.h"  // `nk_e4m3x8_to_bf16x8_neon_`, `nk_partial_load_b8x8_neon_`
#include "numkong/dot/serial.h" // `nk_dot_bf16c_serial_`, `nk_vdot_bf16c_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_NEONBFDOT // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+bf16")
#endif

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_bf16_neonbfdot(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                              nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    bfloat16x8_t a_bf16x8, b_bf16x8;
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
nk_dot_bf16_neonbfdot_cycle:
    if (count_scalars < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b16x8_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b16x8_neon_(b_scalars, &b_vec, count_scalars);
        a_bf16x8 = vreinterpretq_bf16_u16(a_vec.u16x8);
        b_bf16x8 = vreinterpretq_bf16_u16(b_vec.u16x8);
        count_scalars = 0;
    }
    else {
        a_bf16x8 = vld1q_bf16((nk_bf16_for_arm_simd_t const *)a_scalars);
        b_bf16x8 = vld1q_bf16((nk_bf16_for_arm_simd_t const *)b_scalars);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    sum_f32x4 = vbfdotq_f32(sum_f32x4, a_bf16x8, b_bf16x8);
    if (count_scalars) goto nk_dot_bf16_neonbfdot_cycle;
    *result = vaddvq_f32(sum_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_bf16c_neonbfdot(nk_bf16c_t const *a_pairs, nk_bf16c_t const *b_pairs,
                                               nk_size_t count_pairs, nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t sum_real_f32x4 = vdupq_n_f32(0);
    float32x4_t sum_imag_f32x4 = vdupq_n_f32(0);
    while (count_pairs >= 4) {
        // Unpack the input arrays into real and imaginary parts.
        // MSVC sadly doesn't recognize the `vld2_bf16`, so we load the data as signed
        // integers of the same size and reinterpret with `vreinterpret_bf16_s16` afterwards.
        int16x4x2_t a_i16x4x2 = vld2_s16((short const *)a_pairs);
        int16x4x2_t b_i16x4x2 = vld2_s16((short const *)b_pairs);
        float32x4_t a_real_f32x4 = vcvt_f32_bf16(vreinterpret_bf16_s16(a_i16x4x2.val[0]));
        float32x4_t a_imag_f32x4 = vcvt_f32_bf16(vreinterpret_bf16_s16(a_i16x4x2.val[1]));
        float32x4_t b_real_f32x4 = vcvt_f32_bf16(vreinterpret_bf16_s16(b_i16x4x2.val[0]));
        float32x4_t b_imag_f32x4 = vcvt_f32_bf16(vreinterpret_bf16_s16(b_i16x4x2.val[1]));
        sum_real_f32x4 = vfmaq_f32(sum_real_f32x4, a_real_f32x4, b_real_f32x4);
        sum_real_f32x4 = vfmsq_f32(sum_real_f32x4, a_imag_f32x4, b_imag_f32x4);
        sum_imag_f32x4 = vfmaq_f32(sum_imag_f32x4, a_real_f32x4, b_imag_f32x4);
        sum_imag_f32x4 = vfmaq_f32(sum_imag_f32x4, a_imag_f32x4, b_real_f32x4);
        count_pairs -= 4, a_pairs += 4, b_pairs += 4;
    }
    // Reduce horizontal sums and aggregate with the tail:
    nk_f32c_t tail_result;
    nk_dot_bf16c_serial_(a_pairs, b_pairs, count_pairs, &tail_result);
    result->real = tail_result.real + vaddvq_f32(sum_real_f32x4);
    result->imag = tail_result.imag + vaddvq_f32(sum_imag_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_bf16c_neonbfdot(nk_bf16c_t const *a_pairs, nk_bf16c_t const *b_pairs,
                                                nk_size_t count_pairs, nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t sum_real_f32x4 = vdupq_n_f32(0);
    float32x4_t sum_imag_f32x4 = vdupq_n_f32(0);
    while (count_pairs >= 4) {
        // Unpack the input arrays into real and imaginary parts.
        // MSVC sadly doesn't recognize the `vld2_bf16`, so we load the data as signed
        // integers of the same size and reinterpret with `vreinterpret_bf16_s16` afterwards.
        int16x4x2_t a_i16x4x2 = vld2_s16((short const *)a_pairs);
        int16x4x2_t b_i16x4x2 = vld2_s16((short const *)b_pairs);
        float32x4_t a_real_f32x4 = vcvt_f32_bf16(vreinterpret_bf16_s16(a_i16x4x2.val[0]));
        float32x4_t a_imag_f32x4 = vcvt_f32_bf16(vreinterpret_bf16_s16(a_i16x4x2.val[1]));
        float32x4_t b_real_f32x4 = vcvt_f32_bf16(vreinterpret_bf16_s16(b_i16x4x2.val[0]));
        float32x4_t b_imag_f32x4 = vcvt_f32_bf16(vreinterpret_bf16_s16(b_i16x4x2.val[1]));
        sum_real_f32x4 = vfmaq_f32(sum_real_f32x4, a_real_f32x4, b_real_f32x4);
        sum_real_f32x4 = vfmaq_f32(sum_real_f32x4, a_imag_f32x4, b_imag_f32x4);
        sum_imag_f32x4 = vfmaq_f32(sum_imag_f32x4, a_real_f32x4, b_imag_f32x4);
        sum_imag_f32x4 = vfmsq_f32(sum_imag_f32x4, a_imag_f32x4, b_real_f32x4);
        count_pairs -= 4, a_pairs += 4, b_pairs += 4;
    }
    // Reduce horizontal sums and aggregate with the tail:
    nk_f32c_t tail_result;
    nk_vdot_bf16c_serial_(a_pairs, b_pairs, count_pairs, &tail_result);
    result->real = tail_result.real + vaddvq_f32(sum_real_f32x4);
    result->imag = tail_result.imag + vaddvq_f32(sum_imag_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e4m3_neonbfdot(nk_e4m3_t const *a_scalars, nk_e4m3_t const *b_scalars,
                                              nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    bfloat16x8_t a_bf16x8, b_bf16x8;
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
nk_dot_e4m3_neonbfdot_cycle:
    if (count_scalars < 8) {
        nk_b64_vec_t a_vec, b_vec;
        nk_partial_load_b8x8_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x8_neon_(b_scalars, &b_vec, count_scalars);
        a_bf16x8 = vreinterpretq_bf16_u16(nk_e4m3x8_to_bf16x8_neon_(a_vec.u8x8));
        b_bf16x8 = vreinterpretq_bf16_u16(nk_e4m3x8_to_bf16x8_neon_(b_vec.u8x8));
        count_scalars = 0;
    }
    else {
        a_bf16x8 = vreinterpretq_bf16_u16(nk_e4m3x8_to_bf16x8_neon_(vld1_u8(a_scalars)));
        b_bf16x8 = vreinterpretq_bf16_u16(nk_e4m3x8_to_bf16x8_neon_(vld1_u8(b_scalars)));
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    sum_f32x4 = vbfdotq_f32(sum_f32x4, a_bf16x8, b_bf16x8);
    if (count_scalars) goto nk_dot_e4m3_neonbfdot_cycle;
    *result = vaddvq_f32(sum_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_neonbfdot(nk_e5m2_t const *a_scalars, nk_e5m2_t const *b_scalars,
                                              nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    bfloat16x8_t a_bf16x8, b_bf16x8;
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
nk_dot_e5m2_neonbfdot_cycle:
    if (count_scalars < 8) {
        nk_b64_vec_t a_vec, b_vec;
        nk_partial_load_b8x8_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x8_neon_(b_scalars, &b_vec, count_scalars);
        a_bf16x8 = vreinterpretq_bf16_u16(nk_e5m2x8_to_bf16x8_neon_(a_vec.u8x8));
        b_bf16x8 = vreinterpretq_bf16_u16(nk_e5m2x8_to_bf16x8_neon_(b_vec.u8x8));
        count_scalars = 0;
    }
    else {
        a_bf16x8 = vreinterpretq_bf16_u16(nk_e5m2x8_to_bf16x8_neon_(vld1_u8(a_scalars)));
        b_bf16x8 = vreinterpretq_bf16_u16(nk_e5m2x8_to_bf16x8_neon_(vld1_u8(b_scalars)));
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    sum_f32x4 = vbfdotq_f32(sum_f32x4, a_bf16x8, b_bf16x8);
    if (count_scalars) goto nk_dot_e5m2_neonbfdot_cycle;
    *result = vaddvq_f32(sum_f32x4);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

/** Running state for 128-bit dot accumulation over bf16 scalars on NEON. */
typedef struct nk_dot_bf16x8_state_neonbfdot_t {
    float32x4_t sum_f32x4;
} nk_dot_bf16x8_state_neonbfdot_t;

NUMKONG_INLINE void nk_dot_bf16x8_init_neonbfdot(nk_dot_bf16x8_state_neonbfdot_t *state) {
    state->sum_f32x4 = vdupq_n_f32(0);
}

NUMKONG_INLINE void nk_dot_bf16x8_update_neonbfdot(nk_dot_bf16x8_state_neonbfdot_t *state, nk_b128_vec_t a,
                                                   nk_b128_vec_t b, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    bfloat16x8_t a_bf16x8 = vreinterpretq_bf16_u16(a.u16x8);
    bfloat16x8_t b_bf16x8 = vreinterpretq_bf16_u16(b.u16x8);
    state->sum_f32x4 = vbfdotq_f32(state->sum_f32x4, a_bf16x8, b_bf16x8);
}

NUMKONG_INLINE void nk_dot_bf16x8_finalize_neonbfdot(                                               //
    nk_dot_bf16x8_state_neonbfdot_t const *state_a, nk_dot_bf16x8_state_neonbfdot_t const *state_b, //
    nk_dot_bf16x8_state_neonbfdot_t const *state_c, nk_dot_bf16x8_state_neonbfdot_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    float32x4_t ab_f32x4 = vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4);
    float32x4_t cd_f32x4 = vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4);
    result->f32x4 = vpaddq_f32(ab_f32x4, cd_f32x4);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONBFDOT

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONBFDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOT_NEONBFDOT_H
