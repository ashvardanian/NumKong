/**
 *  @file include/numkong/dot/neonfhm.h
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief SIMD-accelerated dot products for NEON FHM.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_neonfhm_instructions ARM NEON FP16 Matrix Instructions (ARMv8.4-FHM)
 *
 *  @verbatim
 *  Intrinsic         Instruction                A76       M5
 *  vfmlalq_low_f16   FMLAL (V.4S, V.8H, V.8H)   4cy @ 2p  4cy @ 4p
 *  vfmlalq_high_f16  FMLAL2 (V.4S, V.8H, V.8H)  4cy @ 2p  4cy @ 4p
 *  vfmlslq_low_f16   FMLSL (V.4S, V.8H, V.8H)   4cy @ 2p  4cy @ 4p
 *  vfmlslq_high_f16  FMLSL2 (V.4S, V.8H, V.8H)  4cy @ 2p  4cy @ 4p
 *  vld1q_f16         LD1 (V.8H)                 4cy @ 2p  4cy @ 3p
 *  vaddvq_f32        FADDP+FADDP (V.4S)         4cy @ 1p  8cy @ 1p
 *  vpaddq_f32        FADDP (V.4S, V.4S, V.4S)   2cy @ 2p  3cy @ 4p
 *  vshll_n_u8        SHLL (V.8H, V.8B, #8)      2cy @ 2p  2cy @ 4p
 *  @endverbatim
 *
 *  The ARMv8.4-FHM extension (FEAT_FHM) provides FMLAL/FMLSL instructions that fuse FP16 to FP32
 *  widening with multiply-accumulate in a single operation. FMLAL executes as a single fused op
 *  (4cy latency, 2/cy throughput on A76, 4/cy on M4+/V1+/Oryon) rather than separate FCVTL + FMLA.
 *
 *  FMLAL preserves FP32 accumulator precision while accepting FP16 inputs, ideal for
 *  mixed-precision workloads. The _low variants process elements 0-3, _high variants process
 *  elements 4-7, enabling processing of 8 FP16 elements per iteration with full precision
 *  accumulation across all lanes.
 *
 *  @section dot_neonfhm_stateful Stateful Streaming Logic
 *
 *  To build memory-optimal tiled algorithms, this file defines following structures and
 *  force-inlined @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_f16x8 state with native FMLAL f16 dot-products.
 *
 *  @code{.c}
 *  nk_dot_f16x8_state_neonfhm_t state_first, state_second, state_third, state_fourth;
 *  float16x8_t query_f16x8, target_first_f16x8, target_second_f16x8, target_third_f16x8, target_fourth_f16x8;
 *  nk_dot_f16x8_init_neonfhm(&state_first);
 *  nk_dot_f16x8_init_neonfhm(&state_second);
 *  nk_dot_f16x8_init_neonfhm(&state_third);
 *  nk_dot_f16x8_init_neonfhm(&state_fourth);
 *  for (nk_size_t index = 0; index + 8 <= depth; index += 8) {
 *      query_f16x8 = vld1q_f16(query_ptr + index);
 *      target_first_f16x8 = vld1q_f16(target_first_ptr + index);
 *      target_second_f16x8 = vld1q_f16(target_second_ptr + index);
 *      target_third_f16x8 = vld1q_f16(target_third_ptr + index);
 *      target_fourth_f16x8 = vld1q_f16(target_fourth_ptr + index);
 *      nk_dot_f16x8_update_neonfhm(&state_first, query_f16x8, target_first_f16x8, index, 8);
 *      nk_dot_f16x8_update_neonfhm(&state_second, query_f16x8, target_second_f16x8, index, 8);
 *      nk_dot_f16x8_update_neonfhm(&state_third, query_f16x8, target_third_f16x8, index, 8);
 *      nk_dot_f16x8_update_neonfhm(&state_fourth, query_f16x8, target_fourth_f16x8, index, 8);
 *  }
 *  float32x4_t results_f32x4;
 *  nk_dot_f16x8_finalize_neonfhm(&state_first, &state_second, &state_third, &state_fourth, depth, &results_f32x4);
 *  @endcode
 *
 */
#ifndef NUMKONG_DOT_NEONFHM_H
#define NUMKONG_DOT_NEONFHM_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONFHM_

#include "numkong/types.h"      // `nk_size_t`
#include "numkong/cast/neon.h"  // `nk_e4m3x16_to_f16x8x2_shifted_neon_`, `nk_partial_load_b8x16_neon_`
#include "numkong/dot/serial.h" // `nk_dot_f16c_serial_`, `nk_vdot_f16c_serial_`
#include "numkong/dot/neon.h"   // `nk_dot_ue8m0_state_neon_t`, `nk_load_mxfp8e4m3x128_to_f16_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_NEONFHM // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16+fp16fml"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16+fp16fml")
#endif

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_f16_neonfhm(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars,
                                           nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float16x8_t a_f16x8, b_f16x8;
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
nk_dot_f16_neonfhm_cycle:
    if (count_scalars < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b16x8_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b16x8_neon_(b_scalars, &b_vec, count_scalars);
        a_f16x8 = vreinterpretq_f16_u16(a_vec.u16x8);
        b_f16x8 = vreinterpretq_f16_u16(b_vec.u16x8);
        count_scalars = 0;
    }
    else {
        a_f16x8 = vreinterpretq_f16_u16(vld1q_u16((nk_u16_t const *)(a_scalars)));
        b_f16x8 = vreinterpretq_f16_u16(vld1q_u16((nk_u16_t const *)(b_scalars)));
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    // FMLAL: widening multiply-accumulate fp16 → f32
    // low: processes elements 0-3, high: processes elements 4-7
    sum_f32x4 = vfmlalq_low_f16(sum_f32x4, a_f16x8, b_f16x8);
    sum_f32x4 = vfmlalq_high_f16(sum_f32x4, a_f16x8, b_f16x8);
    if (count_scalars) goto nk_dot_f16_neonfhm_cycle;
    *result = vaddvq_f32(sum_f32x4);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

typedef struct nk_dot_f16x8_state_neonfhm_t {
    float32x4_t sum_f32x4;
} nk_dot_f16x8_state_neonfhm_t;

NUMKONG_INLINE void nk_dot_f16x8_init_neonfhm(nk_dot_f16x8_state_neonfhm_t *state) {
    state->sum_f32x4 = vdupq_n_f32(0);
}

NUMKONG_INLINE void nk_dot_f16x8_update_neonfhm(nk_dot_f16x8_state_neonfhm_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    float16x8_t a_f16x8 = vreinterpretq_f16_u16(a.u16x8);
    float16x8_t b_f16x8 = vreinterpretq_f16_u16(b.u16x8);
    // FMLAL: widening multiply-accumulate fp16 → f32
    state->sum_f32x4 = vfmlalq_low_f16(state->sum_f32x4, a_f16x8, b_f16x8);
    state->sum_f32x4 = vfmlalq_high_f16(state->sum_f32x4, a_f16x8, b_f16x8);
}

NUMKONG_INLINE void nk_dot_f16x8_finalize_neonfhm(                                            //
    nk_dot_f16x8_state_neonfhm_t const *state_a, nk_dot_f16x8_state_neonfhm_t const *state_b, //
    nk_dot_f16x8_state_neonfhm_t const *state_c, nk_dot_f16x8_state_neonfhm_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    float32x4_t ab_f32x4 = vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4);
    float32x4_t cd_f32x4 = vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4);
    result->f32x4 = vpaddq_f32(ab_f32x4, cd_f32x4);
}

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_f16c_neonfhm(nk_f16c_t const *a_pairs, nk_f16c_t const *b_pairs, nk_size_t count_pairs,
                                            nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Accumulate into 4 float32x2_t vectors (low/high for real/imag)
    float32x2_t sum_real_low_f32x2 = vdup_n_f32(0);
    float32x2_t sum_real_high_f32x2 = vdup_n_f32(0);
    float32x2_t sum_imag_low_f32x2 = vdup_n_f32(0);
    float32x2_t sum_imag_high_f32x2 = vdup_n_f32(0);

    while (count_pairs >= 4) {
        // Load and deinterleave: vld2 loads 4 complex pairs as 2 x float16x4_t
        int16x4x2_t a_i16x4x2 = vld2_s16((short const *)a_pairs);
        int16x4x2_t b_i16x4x2 = vld2_s16((short const *)b_pairs);

        float16x4_t a_real_f16x4 = vreinterpret_f16_s16(a_i16x4x2.val[0]);
        float16x4_t a_imag_f16x4 = vreinterpret_f16_s16(a_i16x4x2.val[1]);
        float16x4_t b_real_f16x4 = vreinterpret_f16_s16(b_i16x4x2.val[0]);
        float16x4_t b_imag_f16x4 = vreinterpret_f16_s16(b_i16x4x2.val[1]);

        // Real: aᵣ × bᵣ - aᵢ × bᵢ (FMLAL then FMLSL)
        sum_real_low_f32x2 = vfmlal_low_f16(sum_real_low_f32x2, a_real_f16x4, b_real_f16x4);
        sum_real_low_f32x2 = vfmlsl_low_f16(sum_real_low_f32x2, a_imag_f16x4, b_imag_f16x4);
        sum_real_high_f32x2 = vfmlal_high_f16(sum_real_high_f32x2, a_real_f16x4, b_real_f16x4);
        sum_real_high_f32x2 = vfmlsl_high_f16(sum_real_high_f32x2, a_imag_f16x4, b_imag_f16x4);

        // Imag: aᵣ × bᵢ + aᵢ × bᵣ (FMLAL for both)
        sum_imag_low_f32x2 = vfmlal_low_f16(sum_imag_low_f32x2, a_real_f16x4, b_imag_f16x4);
        sum_imag_low_f32x2 = vfmlal_low_f16(sum_imag_low_f32x2, a_imag_f16x4, b_real_f16x4);
        sum_imag_high_f32x2 = vfmlal_high_f16(sum_imag_high_f32x2, a_real_f16x4, b_imag_f16x4);
        sum_imag_high_f32x2 = vfmlal_high_f16(sum_imag_high_f32x2, a_imag_f16x4, b_real_f16x4);

        count_pairs -= 4, a_pairs += 4, b_pairs += 4;
    }

    // Combine and reduce
    float32x4_t sum_real_f32x4 = vcombine_f32(sum_real_low_f32x2, sum_real_high_f32x2);
    float32x4_t sum_imag_f32x4 = vcombine_f32(sum_imag_low_f32x2, sum_imag_high_f32x2);

    // Handle tail with serial fallback
    nk_f32c_t tail_result;
    nk_dot_f16c_serial_(a_pairs, b_pairs, count_pairs, &tail_result);
    result->real = vaddvq_f32(sum_real_f32x4) + tail_result.real;
    result->imag = vaddvq_f32(sum_imag_f32x4) + tail_result.imag;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f16c_neonfhm(nk_f16c_t const *a_pairs, nk_f16c_t const *b_pairs, nk_size_t count_pairs,
                                             nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Accumulate into 4 float32x2_t vectors (low/high for real/imag)
    float32x2_t sum_real_low_f32x2 = vdup_n_f32(0);
    float32x2_t sum_real_high_f32x2 = vdup_n_f32(0);
    float32x2_t sum_imag_low_f32x2 = vdup_n_f32(0);
    float32x2_t sum_imag_high_f32x2 = vdup_n_f32(0);

    while (count_pairs >= 4) {
        // Load and deinterleave: vld2 loads 4 complex pairs as 2 x float16x4_t
        int16x4x2_t a_i16x4x2 = vld2_s16((short const *)a_pairs);
        int16x4x2_t b_i16x4x2 = vld2_s16((short const *)b_pairs);

        float16x4_t a_real_f16x4 = vreinterpret_f16_s16(a_i16x4x2.val[0]);
        float16x4_t a_imag_f16x4 = vreinterpret_f16_s16(a_i16x4x2.val[1]);
        float16x4_t b_real_f16x4 = vreinterpret_f16_s16(b_i16x4x2.val[0]);
        float16x4_t b_imag_f16x4 = vreinterpret_f16_s16(b_i16x4x2.val[1]);

        // Real: aᵣ × bᵣ + aᵢ × bᵢ (FMLAL for both)
        sum_real_low_f32x2 = vfmlal_low_f16(sum_real_low_f32x2, a_real_f16x4, b_real_f16x4);
        sum_real_low_f32x2 = vfmlal_low_f16(sum_real_low_f32x2, a_imag_f16x4, b_imag_f16x4);
        sum_real_high_f32x2 = vfmlal_high_f16(sum_real_high_f32x2, a_real_f16x4, b_real_f16x4);
        sum_real_high_f32x2 = vfmlal_high_f16(sum_real_high_f32x2, a_imag_f16x4, b_imag_f16x4);

        // Imag: aᵣ × bᵢ - aᵢ × bᵣ (FMLAL then FMLSL)
        sum_imag_low_f32x2 = vfmlal_low_f16(sum_imag_low_f32x2, a_real_f16x4, b_imag_f16x4);
        sum_imag_low_f32x2 = vfmlsl_low_f16(sum_imag_low_f32x2, a_imag_f16x4, b_real_f16x4);
        sum_imag_high_f32x2 = vfmlal_high_f16(sum_imag_high_f32x2, a_real_f16x4, b_imag_f16x4);
        sum_imag_high_f32x2 = vfmlsl_high_f16(sum_imag_high_f32x2, a_imag_f16x4, b_real_f16x4);

        count_pairs -= 4, a_pairs += 4, b_pairs += 4;
    }

    // Combine and reduce
    float32x4_t sum_real_f32x4 = vcombine_f32(sum_real_low_f32x2, sum_real_high_f32x2);
    float32x4_t sum_imag_f32x4 = vcombine_f32(sum_imag_low_f32x2, sum_imag_high_f32x2);

    // Handle tail with serial fallback
    nk_f32c_t tail_result;
    nk_vdot_f16c_serial_(a_pairs, b_pairs, count_pairs, &tail_result);
    result->real = vaddvq_f32(sum_real_f32x4) + tail_result.real;
    result->imag = vaddvq_f32(sum_imag_f32x4) + tail_result.imag;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e4m3_neonfhm(nk_e4m3_t const *a_scalars, nk_e4m3_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float16x8_t a_low_f16x8, a_high_f16x8, b_low_f16x8, b_high_f16x8;
    float32x4_t first_f32x4 = vdupq_n_f32(0), second_f32x4 = vdupq_n_f32(0);
    float32x4_t third_f32x4 = vdupq_n_f32(0), fourth_f32x4 = vdupq_n_f32(0);
nk_dot_e4m3_neonfhm_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_neon_(b_scalars, &b_vec, count_scalars);
        nk_e4m3x16_to_f16x8x2_shifted_neon_(a_vec.u8x16, &a_low_f16x8, &a_high_f16x8);
        nk_e4m3x16_to_f16x8x2_shifted_neon_(b_vec.u8x16, &b_low_f16x8, &b_high_f16x8);
        count_scalars = 0;
    }
    else {
        nk_e4m3x16_to_f16x8x2_shifted_neon_(vld1q_u8(a_scalars), &a_low_f16x8, &a_high_f16x8);
        nk_e4m3x16_to_f16x8x2_shifted_neon_(vld1q_u8(b_scalars), &b_low_f16x8, &b_high_f16x8);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }
    // Four independent chains, so FMLAL's latency never serializes the loop
    first_f32x4 = vfmlalq_low_f16(first_f32x4, a_low_f16x8, b_low_f16x8);
    second_f32x4 = vfmlalq_high_f16(second_f32x4, a_low_f16x8, b_low_f16x8);
    third_f32x4 = vfmlalq_low_f16(third_f32x4, a_high_f16x8, b_high_f16x8);
    fourth_f32x4 = vfmlalq_high_f16(fourth_f32x4, a_high_f16x8, b_high_f16x8);
    if (count_scalars) goto nk_dot_e4m3_neonfhm_cycle;
    // Both operands were decoded at 2⁻⁸ of their values
    *result = vaddvq_f32(vaddq_f32(vaddq_f32(first_f32x4, second_f32x4), vaddq_f32(third_f32x4, fourth_f32x4))) *
              65536.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_neonfhm(nk_e5m2_t const *a_scalars, nk_e5m2_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float16x8_t a_low_f16x8, a_high_f16x8, b_low_f16x8, b_high_f16x8;
    float32x4_t first_f32x4 = vdupq_n_f32(0), second_f32x4 = vdupq_n_f32(0);
    float32x4_t third_f32x4 = vdupq_n_f32(0), fourth_f32x4 = vdupq_n_f32(0);
nk_dot_e5m2_neonfhm_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_neon_(b_scalars, &b_vec, count_scalars);
        a_low_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(a_vec.u8x16), 8));
        a_high_f16x8 = vreinterpretq_f16_u16(vshll_high_n_u8(a_vec.u8x16, 8));
        b_low_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(b_vec.u8x16), 8));
        b_high_f16x8 = vreinterpretq_f16_u16(vshll_high_n_u8(b_vec.u8x16, 8));
        count_scalars = 0;
    }
    else {
        uint8x16_t a_u8x16 = vld1q_u8(a_scalars);
        uint8x16_t b_u8x16 = vld1q_u8(b_scalars);
        a_low_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(a_u8x16), 8));
        a_high_f16x8 = vreinterpretq_f16_u16(vshll_high_n_u8(a_u8x16, 8));
        b_low_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(b_u8x16), 8));
        b_high_f16x8 = vreinterpretq_f16_u16(vshll_high_n_u8(b_u8x16, 8));
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }
    first_f32x4 = vfmlalq_low_f16(first_f32x4, a_low_f16x8, b_low_f16x8);
    second_f32x4 = vfmlalq_high_f16(second_f32x4, a_low_f16x8, b_low_f16x8);
    third_f32x4 = vfmlalq_low_f16(third_f32x4, a_high_f16x8, b_high_f16x8);
    fourth_f32x4 = vfmlalq_high_f16(fourth_f32x4, a_high_f16x8, b_high_f16x8);
    if (count_scalars) goto nk_dot_e5m2_neonfhm_cycle;
    *result = vaddvq_f32(vaddq_f32(vaddq_f32(first_f32x4, second_f32x4), vaddq_f32(third_f32x4, fourth_f32x4)));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

typedef struct nk_dot_e4m3x16_state_neonfhm_t {
    float32x4_t sum_f32x4;
} nk_dot_e4m3x16_state_neonfhm_t;

NUMKONG_INLINE void nk_dot_e4m3x16_init_neonfhm(nk_dot_e4m3x16_state_neonfhm_t *state) {
    state->sum_f32x4 = vdupq_n_f32(0);
}

NUMKONG_INLINE void nk_dot_e4m3x16_update_neonfhm(nk_dot_e4m3x16_state_neonfhm_t *state, nk_b128_vec_t a,
                                                  nk_b128_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    float16x8_t a_low_f16x8, a_high_f16x8, b_low_f16x8, b_high_f16x8;
    nk_e4m3x16_to_f16x8x2_shifted_neon_(a.u8x16, &a_low_f16x8, &a_high_f16x8);
    nk_e4m3x16_to_f16x8x2_shifted_neon_(b.u8x16, &b_low_f16x8, &b_high_f16x8);
    // FMLAL: widening multiply-accumulate fp16 → f32
    state->sum_f32x4 = vfmlalq_low_f16(state->sum_f32x4, a_low_f16x8, b_low_f16x8);
    state->sum_f32x4 = vfmlalq_high_f16(state->sum_f32x4, a_low_f16x8, b_low_f16x8);
    state->sum_f32x4 = vfmlalq_low_f16(state->sum_f32x4, a_high_f16x8, b_high_f16x8);
    state->sum_f32x4 = vfmlalq_high_f16(state->sum_f32x4, a_high_f16x8, b_high_f16x8);
}

NUMKONG_INLINE void nk_dot_e4m3x16_finalize_neonfhm(                                              //
    nk_dot_e4m3x16_state_neonfhm_t const *state_a, nk_dot_e4m3x16_state_neonfhm_t const *state_b, //
    nk_dot_e4m3x16_state_neonfhm_t const *state_c, nk_dot_e4m3x16_state_neonfhm_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    float32x4_t ab_f32x4 = vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4);
    float32x4_t cd_f32x4 = vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4);
    // Both operands were decoded at 2⁻⁸ of their values
    result->f32x4 = vmulq_n_f32(vpaddq_f32(ab_f32x4, cd_f32x4), 65536.0f);
}

typedef struct nk_dot_e5m2x16_state_neonfhm_t {
    float32x4_t sum_f32x4;
} nk_dot_e5m2x16_state_neonfhm_t;

NUMKONG_INLINE void nk_dot_e5m2x16_init_neonfhm(nk_dot_e5m2x16_state_neonfhm_t *state) {
    state->sum_f32x4 = vdupq_n_f32(0);
}

NUMKONG_INLINE void nk_dot_e5m2x16_update_neonfhm(nk_dot_e5m2x16_state_neonfhm_t *state, nk_b128_vec_t a,
                                                  nk_b128_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Convert e5m2 → f16 via SHLL: widen u8→u16 and shift left 8 in one instruction
    float16x8_t a_low_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(a.u8x16), 8));
    float16x8_t a_high_f16x8 = vreinterpretq_f16_u16(vshll_high_n_u8(a.u8x16, 8));
    float16x8_t b_low_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(b.u8x16), 8));
    float16x8_t b_high_f16x8 = vreinterpretq_f16_u16(vshll_high_n_u8(b.u8x16, 8));
    // FMLAL: widening multiply-accumulate fp16 → f32
    state->sum_f32x4 = vfmlalq_low_f16(state->sum_f32x4, a_low_f16x8, b_low_f16x8);
    state->sum_f32x4 = vfmlalq_high_f16(state->sum_f32x4, a_low_f16x8, b_low_f16x8);
    state->sum_f32x4 = vfmlalq_low_f16(state->sum_f32x4, a_high_f16x8, b_high_f16x8);
    state->sum_f32x4 = vfmlalq_high_f16(state->sum_f32x4, a_high_f16x8, b_high_f16x8);
}

NUMKONG_INLINE void nk_dot_e5m2x16_finalize_neonfhm(                                              //
    nk_dot_e5m2x16_state_neonfhm_t const *state_a, nk_dot_e5m2x16_state_neonfhm_t const *state_b, //
    nk_dot_e5m2x16_state_neonfhm_t const *state_c, nk_dot_e5m2x16_state_neonfhm_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    float32x4_t ab_f32x4 = vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4);
    float32x4_t cd_f32x4 = vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4);
    result->f32x4 = vpaddq_f32(ab_f32x4, cd_f32x4);
}

/** Sums of FMLAL products over operands already widened to F16, 16 per depth step. */
typedef struct nk_dot_through_f16_state_neonfhm_t_ {
    float32x4_t sum_f32x4;
} nk_dot_through_f16_state_neonfhm_t_;

NUMKONG_INLINE void nk_dot_through_f16_init_neonfhm_(nk_dot_through_f16_state_neonfhm_t_ *state) {
    state->sum_f32x4 = vdupq_n_f32(0);
}

NUMKONG_INLINE void nk_dot_through_f16_update_neonfhm_(nk_dot_through_f16_state_neonfhm_t_ *state, nk_b256_vec_t a,
                                                       nk_b256_vec_t b, nk_size_t depth_offset,
                                                       nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    float16x8_t const a_low_f16x8 = vreinterpretq_f16_u16(a.u16x8s[0]),
                      a_high_f16x8 = vreinterpretq_f16_u16(a.u16x8s[1]);
    float16x8_t const b_low_f16x8 = vreinterpretq_f16_u16(b.u16x8s[0]),
                      b_high_f16x8 = vreinterpretq_f16_u16(b.u16x8s[1]);
    state->sum_f32x4 = vfmlalq_low_f16(state->sum_f32x4, a_low_f16x8, b_low_f16x8);
    state->sum_f32x4 = vfmlalq_high_f16(state->sum_f32x4, a_low_f16x8, b_low_f16x8);
    state->sum_f32x4 = vfmlalq_low_f16(state->sum_f32x4, a_high_f16x8, b_high_f16x8);
    state->sum_f32x4 = vfmlalq_high_f16(state->sum_f32x4, a_high_f16x8, b_high_f16x8);
}

/** Four sums of products of exactly widened values, as E5M2 widens. */
NUMKONG_INLINE void nk_dot_through_f16_finalize_neonfhm_(                                                   //
    nk_dot_through_f16_state_neonfhm_t_ const *state_a, nk_dot_through_f16_state_neonfhm_t_ const *state_b, //
    nk_dot_through_f16_state_neonfhm_t_ const *state_c, nk_dot_through_f16_state_neonfhm_t_ const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    float32x4_t const ab_f32x4 = vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4);
    float32x4_t const cd_f32x4 = vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4);
    result->f32x4 = vpaddq_f32(ab_f32x4, cd_f32x4);
}

/** Four sums of E4M3 products decoded at 2⁻⁸ per side, scaled back by 2¹⁶. */
NUMKONG_INLINE void nk_dot_e4m3_through_f16_finalize_neonfhm_(                                              //
    nk_dot_through_f16_state_neonfhm_t_ const *state_a, nk_dot_through_f16_state_neonfhm_t_ const *state_b, //
    nk_dot_through_f16_state_neonfhm_t_ const *state_c, nk_dot_through_f16_state_neonfhm_t_ const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    float32x4_t const ab_f32x4 = vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4);
    float32x4_t const cd_f32x4 = vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4);
    result->f32x4 = vmulq_n_f32(vpaddq_f32(ab_f32x4, cd_f32x4), 65536.0f);
}

#pragma region MX One To One

/** FMLAL multiplies F16 pairs exactly into F32 lanes, 8 per lane per block, and two FADDP levels
 *  leave block j's rounded F32 sum in lane j for one wide-sum flush. */
NUMKONG_INLINE void nk_dot_ue8m0_f16x128_update_neonfhm(nk_dot_ue8m0_state_neon_t *state,
                                                        nk_dot_ue8m0_f16x128_operand_neon_t a,
                                                        nk_dot_ue8m0_f16x128_operand_neon_t b, nk_size_t depth_offset,
                                                        nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    float32x4_t const zero_f32x4 = vdupq_n_f32(0);
    float32x4_t first_f32x4 = vfmlalq_low_f16(zero_f32x4, a.values_f16x8[0], b.values_f16x8[0]);
    float32x4_t second_f32x4 = vfmlalq_low_f16(zero_f32x4, a.values_f16x8[4], b.values_f16x8[4]);
    float32x4_t third_f32x4 = vfmlalq_low_f16(zero_f32x4, a.values_f16x8[8], b.values_f16x8[8]);
    float32x4_t fourth_f32x4 = vfmlalq_low_f16(zero_f32x4, a.values_f16x8[12], b.values_f16x8[12]);
    first_f32x4 = vfmlalq_high_f16(first_f32x4, a.values_f16x8[0], b.values_f16x8[0]);
    second_f32x4 = vfmlalq_high_f16(second_f32x4, a.values_f16x8[4], b.values_f16x8[4]);
    third_f32x4 = vfmlalq_high_f16(third_f32x4, a.values_f16x8[8], b.values_f16x8[8]);
    fourth_f32x4 = vfmlalq_high_f16(fourth_f32x4, a.values_f16x8[12], b.values_f16x8[12]);
    first_f32x4 = vfmlalq_low_f16(first_f32x4, a.values_f16x8[1], b.values_f16x8[1]);
    second_f32x4 = vfmlalq_low_f16(second_f32x4, a.values_f16x8[5], b.values_f16x8[5]);
    third_f32x4 = vfmlalq_low_f16(third_f32x4, a.values_f16x8[9], b.values_f16x8[9]);
    fourth_f32x4 = vfmlalq_low_f16(fourth_f32x4, a.values_f16x8[13], b.values_f16x8[13]);
    first_f32x4 = vfmlalq_high_f16(first_f32x4, a.values_f16x8[1], b.values_f16x8[1]);
    second_f32x4 = vfmlalq_high_f16(second_f32x4, a.values_f16x8[5], b.values_f16x8[5]);
    third_f32x4 = vfmlalq_high_f16(third_f32x4, a.values_f16x8[9], b.values_f16x8[9]);
    fourth_f32x4 = vfmlalq_high_f16(fourth_f32x4, a.values_f16x8[13], b.values_f16x8[13]);
    first_f32x4 = vfmlalq_low_f16(first_f32x4, a.values_f16x8[2], b.values_f16x8[2]);
    second_f32x4 = vfmlalq_low_f16(second_f32x4, a.values_f16x8[6], b.values_f16x8[6]);
    third_f32x4 = vfmlalq_low_f16(third_f32x4, a.values_f16x8[10], b.values_f16x8[10]);
    fourth_f32x4 = vfmlalq_low_f16(fourth_f32x4, a.values_f16x8[14], b.values_f16x8[14]);
    first_f32x4 = vfmlalq_high_f16(first_f32x4, a.values_f16x8[2], b.values_f16x8[2]);
    second_f32x4 = vfmlalq_high_f16(second_f32x4, a.values_f16x8[6], b.values_f16x8[6]);
    third_f32x4 = vfmlalq_high_f16(third_f32x4, a.values_f16x8[10], b.values_f16x8[10]);
    fourth_f32x4 = vfmlalq_high_f16(fourth_f32x4, a.values_f16x8[14], b.values_f16x8[14]);
    first_f32x4 = vfmlalq_low_f16(first_f32x4, a.values_f16x8[3], b.values_f16x8[3]);
    second_f32x4 = vfmlalq_low_f16(second_f32x4, a.values_f16x8[7], b.values_f16x8[7]);
    third_f32x4 = vfmlalq_low_f16(third_f32x4, a.values_f16x8[11], b.values_f16x8[11]);
    fourth_f32x4 = vfmlalq_low_f16(fourth_f32x4, a.values_f16x8[15], b.values_f16x8[15]);
    first_f32x4 = vfmlalq_high_f16(first_f32x4, a.values_f16x8[3], b.values_f16x8[3]);
    second_f32x4 = vfmlalq_high_f16(second_f32x4, a.values_f16x8[7], b.values_f16x8[7]);
    third_f32x4 = vfmlalq_high_f16(third_f32x4, a.values_f16x8[11], b.values_f16x8[11]);
    fourth_f32x4 = vfmlalq_high_f16(fourth_f32x4, a.values_f16x8[15], b.values_f16x8[15]);
    nk_dot_ue8m0_flush_neon_(state,
                             vpaddq_f32(vpaddq_f32(first_f32x4, second_f32x4), vpaddq_f32(third_f32x4, fourth_f32x4)),
                             a.scales_i32x4, b.scales_i32x4);
}

/** Squared differences of four FP8 blocks held as F16: both blocks of each lane align to its
 *  larger scale code before subtracting in F32, like the NEON F32 differences update. */
NUMKONG_INLINE void nk_dot_ue8m0_f16x128_differences_update_neonfhm(nk_dot_ue8m0_state_neon_t *state,
                                                                    nk_dot_ue8m0_f16x128_operand_neon_t a,
                                                                    nk_dot_ue8m0_f16x128_operand_neon_t b,
                                                                    nk_size_t depth_offset,
                                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    int32x4_t const larger_i32x4 = vmaxq_s32(a.scales_i32x4, b.scales_i32x4);
    int32x4_t const lowest_i32x4 = vdupq_n_s32(-126);
    float32x4_t const a_factors_f32x4 = vbslq_f32(
        vceqzq_s32(a.scales_i32x4), vdupq_n_f32(0),
        nk_f32x4_powers_of_two_neon_(vmaxq_s32(vsubq_s32(a.scales_i32x4, larger_i32x4), lowest_i32x4)));
    float32x4_t const b_factors_f32x4 = vbslq_f32(
        vceqzq_s32(b.scales_i32x4), vdupq_n_f32(0),
        nk_f32x4_powers_of_two_neon_(vmaxq_s32(vsubq_s32(b.scales_i32x4, larger_i32x4), lowest_i32x4)));
    float32x4_t const a_first_factor_f32x4 = vdupq_laneq_f32(a_factors_f32x4, 0);
    float32x4_t const b_first_factor_f32x4 = vdupq_laneq_f32(b_factors_f32x4, 0);
    float32x4_t const a_second_factor_f32x4 = vdupq_laneq_f32(a_factors_f32x4, 1);
    float32x4_t const b_second_factor_f32x4 = vdupq_laneq_f32(b_factors_f32x4, 1);
    float32x4_t const a_third_factor_f32x4 = vdupq_laneq_f32(a_factors_f32x4, 2);
    float32x4_t const b_third_factor_f32x4 = vdupq_laneq_f32(b_factors_f32x4, 2);
    float32x4_t const a_fourth_factor_f32x4 = vdupq_laneq_f32(a_factors_f32x4, 3);
    float32x4_t const b_fourth_factor_f32x4 = vdupq_laneq_f32(b_factors_f32x4, 3);
    float32x4_t first_f32x4 = vdupq_n_f32(0), second_f32x4 = vdupq_n_f32(0);
    float32x4_t third_f32x4 = vdupq_n_f32(0), fourth_f32x4 = vdupq_n_f32(0);
    for (nk_size_t offset = 0; offset != 4; ++offset) {
        float32x4_t const first_low_f32x4 = vfmsq_f32(
            vmulq_f32(vcvt_f32_f16(vget_low_f16(a.values_f16x8[offset])), a_first_factor_f32x4),
            vcvt_f32_f16(vget_low_f16(b.values_f16x8[offset])), b_first_factor_f32x4);
        first_f32x4 = vfmaq_f32(first_f32x4, first_low_f32x4, first_low_f32x4);
        float32x4_t const second_low_f32x4 = vfmsq_f32(
            vmulq_f32(vcvt_f32_f16(vget_low_f16(a.values_f16x8[4 + offset])), a_second_factor_f32x4),
            vcvt_f32_f16(vget_low_f16(b.values_f16x8[4 + offset])), b_second_factor_f32x4);
        second_f32x4 = vfmaq_f32(second_f32x4, second_low_f32x4, second_low_f32x4);
        float32x4_t const third_low_f32x4 = vfmsq_f32(
            vmulq_f32(vcvt_f32_f16(vget_low_f16(a.values_f16x8[8 + offset])), a_third_factor_f32x4),
            vcvt_f32_f16(vget_low_f16(b.values_f16x8[8 + offset])), b_third_factor_f32x4);
        third_f32x4 = vfmaq_f32(third_f32x4, third_low_f32x4, third_low_f32x4);
        float32x4_t const fourth_low_f32x4 = vfmsq_f32(
            vmulq_f32(vcvt_f32_f16(vget_low_f16(a.values_f16x8[12 + offset])), a_fourth_factor_f32x4),
            vcvt_f32_f16(vget_low_f16(b.values_f16x8[12 + offset])), b_fourth_factor_f32x4);
        fourth_f32x4 = vfmaq_f32(fourth_f32x4, fourth_low_f32x4, fourth_low_f32x4);
        float32x4_t const first_high_f32x4 = vfmsq_f32(
            vmulq_f32(vcvt_high_f32_f16(a.values_f16x8[offset]), a_first_factor_f32x4),
            vcvt_high_f32_f16(b.values_f16x8[offset]), b_first_factor_f32x4);
        first_f32x4 = vfmaq_f32(first_f32x4, first_high_f32x4, first_high_f32x4);
        float32x4_t const second_high_f32x4 = vfmsq_f32(
            vmulq_f32(vcvt_high_f32_f16(a.values_f16x8[4 + offset]), a_second_factor_f32x4),
            vcvt_high_f32_f16(b.values_f16x8[4 + offset]), b_second_factor_f32x4);
        second_f32x4 = vfmaq_f32(second_f32x4, second_high_f32x4, second_high_f32x4);
        float32x4_t const third_high_f32x4 = vfmsq_f32(
            vmulq_f32(vcvt_high_f32_f16(a.values_f16x8[8 + offset]), a_third_factor_f32x4),
            vcvt_high_f32_f16(b.values_f16x8[8 + offset]), b_third_factor_f32x4);
        third_f32x4 = vfmaq_f32(third_f32x4, third_high_f32x4, third_high_f32x4);
        float32x4_t const fourth_high_f32x4 = vfmsq_f32(
            vmulq_f32(vcvt_high_f32_f16(a.values_f16x8[12 + offset]), a_fourth_factor_f32x4),
            vcvt_high_f32_f16(b.values_f16x8[12 + offset]), b_fourth_factor_f32x4);
        fourth_f32x4 = vfmaq_f32(fourth_f32x4, fourth_high_f32x4, fourth_high_f32x4);
    }
    nk_dot_ue8m0_flush_neon_(state,
                             vpaddq_f32(vpaddq_f32(first_f32x4, second_f32x4), vpaddq_f32(third_f32x4, fourth_f32x4)),
                             larger_i32x4, larger_i32x4);
}

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_neonfhm(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_f16x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f16x128_update_neonfhm(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_neonfhm(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_f16x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f16x128_update_neonfhm(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, 0);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#pragma endregion MX One To One

#pragma region Block Scaled Floats

/** One MXFP8 block: FMLAL products of E4M3 or E5M2 values are exact, the block sum rounds in F32,
 *  and one F32 flush applies the scales. */
NUMKONG_INLINE void nk_dot_scaled_f16x32_update_neonfhm(nk_dot_scaled_f32_state_neon_t *state,
                                                        nk_dot_scaled_f16x32_operand_neon_t a,
                                                        nk_dot_scaled_f16x32_operand_neon_t b) {
    float32x4_t sums_f32x4 = vdupq_n_f32(0);
    sums_f32x4 = vfmlalq_low_f16(sums_f32x4, a.values_f16x8[0], b.values_f16x8[0]);
    sums_f32x4 = vfmlalq_high_f16(sums_f32x4, a.values_f16x8[0], b.values_f16x8[0]);
    sums_f32x4 = vfmlalq_low_f16(sums_f32x4, a.values_f16x8[1], b.values_f16x8[1]);
    sums_f32x4 = vfmlalq_high_f16(sums_f32x4, a.values_f16x8[1], b.values_f16x8[1]);
    sums_f32x4 = vfmlalq_low_f16(sums_f32x4, a.values_f16x8[2], b.values_f16x8[2]);
    sums_f32x4 = vfmlalq_high_f16(sums_f32x4, a.values_f16x8[2], b.values_f16x8[2]);
    sums_f32x4 = vfmlalq_low_f16(sums_f32x4, a.values_f16x8[3], b.values_f16x8[3]);
    sums_f32x4 = vfmlalq_high_f16(sums_f32x4, a.values_f16x8[3], b.values_f16x8[3]);
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, sums_f32x4, vmulq_f32(a.scales_f32x4, b.scales_f32x4));
}

#pragma endregion Block Scaled Floats

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONFHM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONFHM_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOT_NEONFHM_H
