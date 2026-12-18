/**
 *  @file include/numkong/each/neonbfdot.h
 *  @author Ash Vardanian
 *  @date October 27, 2024
 *  @brief SIMD-accelerated elementwise arithmetic for NEON BF16.
 *
 *  @sa c/numkong/each.h
 *
 *  @section elementwise_neonbfdot_instructions ARM NEON BF16 Instructions (ARMv8.6-BF16)
 *
 *  @verbatim
 *  Intrinsic      Instruction                A76       M5
 *  vld1_bf16      LD1 (V.4H)                 4cy @ 2p  4cy @ 3p
 *  vst1_bf16      ST1 (V.4H)                 2cy @ 2p  2cy @ 3p
 *  vcvt_f32_bf16  BFCVTN (V.4H, V.4S)        3cy @ 2p  3cy @ 4p
 *  vcvt_bf16_f32  BFCVT (V.4H, V.4S)         3cy @ 2p  3cy @ 4p
 *  vaddq_f32      FADD (V.4S, V.4S, V.4S)    2cy @ 2p  2cy @ 4p
 *  vmulq_f32      FMUL (V.4S, V.4S, V.4S)    3cy @ 2p  3cy @ 4p
 *  vmulq_n_f32    FMUL (V.4S, V.4S, scalar)  3cy @ 2p  3cy @ 4p
 *  vfmaq_f32      FMLA (V.4S, V.4S, V.4S)    4cy @ 2p  3cy @ 4p
 *  vfmaq_n_f32    FMLA (V.4S, V.4S, scalar)  4cy @ 2p  3cy @ 4p
 *  vdupq_n_f32    DUP (V.4S, scalar)         2cy @ 2p  2cy @ 4p
 *  @endverbatim
 *
 *  The ARMv8.6-BF16 extension provides element-wise operations on BF16 data by converting to F32
 *  for arithmetic, then back to BF16 for storage. This preserves the dynamic range benefits of BF16
 *  (matching F32 exponent) while using F32 precision for intermediate calculations.
 *
 *  Operations process 4 BF16 elements at a time, widening to F32 for computation. While this gives
 *  lower throughput than native F16 operations, it prevents overflow issues common with FP16's
 *  limited exponent range in ML training workloads.
 */
#ifndef NUMKONG_EACH_NEONBFDOT_H
#define NUMKONG_EACH_NEONBFDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONBFDOT_

#include "numkong/types.h"     // `nk_bf16_t`
#include "numkong/cast/neon.h" // `nk_partial_load_b16x4_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+bf16")
#endif

/** Adds @p n BF16 values of @p a and @p b elementwise, in F32. */
NUMKONG_INLINE void nk_add_bf16_neonbfdot_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result) {
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        bfloat16x4_t a_bf16x4 = vld1_bf16((bfloat16_t const *)a + i);
        bfloat16x4_t b_bf16x4 = vld1_bf16((bfloat16_t const *)b + i);
        float32x4_t a_f32x4 = vcvt_f32_bf16(a_bf16x4);
        float32x4_t b_f32x4 = vcvt_f32_bf16(b_bf16x4);
        float32x4_t result_f32x4 = vaddq_f32(a_f32x4, b_f32x4);
        bfloat16x4_t result_bf16x4 = vcvt_bf16_f32(result_f32x4);
        vst1_bf16((bfloat16_t *)result + i, result_bf16x4);
    }
    if (i < n) {
        nk_b64_vec_t a_tail, b_tail;
        nk_partial_load_b16x4_neon_(a + i, &a_tail, n - i);
        nk_partial_load_b16x4_neon_(b + i, &b_tail, n - i);
        bfloat16x4_t a_bf16x4 = vreinterpret_bf16_u16(a_tail.u16x4);
        bfloat16x4_t b_bf16x4 = vreinterpret_bf16_u16(b_tail.u16x4);
        float32x4_t a_f32x4 = vcvt_f32_bf16(a_bf16x4);
        float32x4_t b_f32x4 = vcvt_f32_bf16(b_bf16x4);
        float32x4_t result_f32x4 = vaddq_f32(a_f32x4, b_f32x4);
        bfloat16x4_t result_bf16x4 = vcvt_bf16_f32(result_f32x4);
        nk_b64_vec_t result_vec;
        result_vec.u16x4 = vreinterpret_u16_bf16(result_bf16x4);
        nk_partial_store_b16x4_neon_(&result_vec, result + i, n - i);
    }
}

/** Computes <tt>alpha * a + beta</tt> over @p n BF16 values, in F32. */
NUMKONG_INLINE void nk_scale_bf16_neonbfdot_(nk_bf16_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                             nk_bf16_t *result) {
    float32x4_t alpha_f32x4 = vdupq_n_f32(alpha_val);
    float32x4_t beta_f32x4 = vdupq_n_f32(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        bfloat16x4_t a_bf16x4 = vld1_bf16((bfloat16_t const *)a + i);
        float32x4_t a_f32x4 = vcvt_f32_bf16(a_bf16x4);
        float32x4_t result_f32x4 = vfmaq_f32(beta_f32x4, a_f32x4, alpha_f32x4);
        bfloat16x4_t result_bf16x4 = vcvt_bf16_f32(result_f32x4);
        vst1_bf16((bfloat16_t *)result + i, result_bf16x4);
    }
    if (i < n) {
        nk_b64_vec_t a_tail;
        nk_partial_load_b16x4_neon_(a + i, &a_tail, n - i);
        bfloat16x4_t a_bf16x4 = vreinterpret_bf16_u16(a_tail.u16x4);
        float32x4_t a_f32x4 = vcvt_f32_bf16(a_bf16x4);
        float32x4_t result_f32x4 = vfmaq_f32(beta_f32x4, a_f32x4, alpha_f32x4);
        bfloat16x4_t result_bf16x4 = vcvt_bf16_f32(result_f32x4);
        nk_b64_vec_t result_vec;
        result_vec.u16x4 = vreinterpret_u16_bf16(result_bf16x4);
        nk_partial_store_b16x4_neon_(&result_vec, result + i, n - i);
    }
}

#if NUMKONG_TARGET_NEONBFDOT
#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_sum_bf16_neonbfdot(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                   nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_add_bf16_neonbfdot_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_bf16_neonbfdot(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                     nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_scale_bf16_neonbfdot_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_bf16_neonbfdot(    //
    nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_bf16_neonbfdot_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        if (beta_val == 0) { nk_scale_bf16_neonbfdot_(a, n, alpha_val, 0, result); }
        else { nk_scale_bf16_neonbfdot_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }

    // The general case.
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        bfloat16x4_t a_bf16x4 = vld1_bf16((bfloat16_t const *)a + i);
        bfloat16x4_t b_bf16x4 = vld1_bf16((bfloat16_t const *)b + i);
        float32x4_t a_f32x4 = vcvt_f32_bf16(a_bf16x4);
        float32x4_t b_f32x4 = vcvt_f32_bf16(b_bf16x4);
        float32x4_t a_scaled_f32x4 = vmulq_n_f32(a_f32x4, alpha_val);
        float32x4_t result_f32x4 = vfmaq_n_f32(a_scaled_f32x4, b_f32x4, beta_val);
        bfloat16x4_t result_bf16x4 = vcvt_bf16_f32(result_f32x4);
        vst1_bf16((bfloat16_t *)result + i, result_bf16x4);
    }
    if (i < n) {
        nk_b64_vec_t a_tail, b_tail;
        nk_partial_load_b16x4_neon_(a + i, &a_tail, n - i);
        nk_partial_load_b16x4_neon_(b + i, &b_tail, n - i);
        bfloat16x4_t a_bf16x4 = vreinterpret_bf16_u16(a_tail.u16x4);
        bfloat16x4_t b_bf16x4 = vreinterpret_bf16_u16(b_tail.u16x4);
        float32x4_t a_f32x4 = vcvt_f32_bf16(a_bf16x4);
        float32x4_t b_f32x4 = vcvt_f32_bf16(b_bf16x4);
        float32x4_t a_scaled_f32x4 = vmulq_n_f32(a_f32x4, alpha_val);
        float32x4_t result_f32x4 = vfmaq_n_f32(a_scaled_f32x4, b_f32x4, beta_val);
        bfloat16x4_t result_bf16x4 = vcvt_bf16_f32(result_f32x4);
        nk_b64_vec_t result_vec;
        result_vec.u16x4 = vreinterpret_u16_bf16(result_bf16x4);
        nk_partial_store_b16x4_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_bf16_neonbfdot(             //
    nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        bfloat16x4_t a_bf16x4 = vld1_bf16((bfloat16_t const *)a + i);
        bfloat16x4_t b_bf16x4 = vld1_bf16((bfloat16_t const *)b + i);
        bfloat16x4_t c_bf16x4 = vld1_bf16((bfloat16_t const *)c + i);
        float32x4_t a_f32x4 = vcvt_f32_bf16(a_bf16x4);
        float32x4_t b_f32x4 = vcvt_f32_bf16(b_bf16x4);
        float32x4_t c_f32x4 = vcvt_f32_bf16(c_bf16x4);
        float32x4_t ab_f32x4 = vmulq_f32(a_f32x4, b_f32x4);
        float32x4_t ab_scaled_f32x4 = vmulq_n_f32(ab_f32x4, alpha_val);
        float32x4_t result_f32x4 = vfmaq_n_f32(ab_scaled_f32x4, c_f32x4, beta_val);
        bfloat16x4_t result_bf16x4 = vcvt_bf16_f32(result_f32x4);
        vst1_bf16((bfloat16_t *)result + i, result_bf16x4);
    }
    if (i < n) {
        nk_b64_vec_t a_tail, b_tail, c_tail;
        nk_partial_load_b16x4_neon_(a + i, &a_tail, n - i);
        nk_partial_load_b16x4_neon_(b + i, &b_tail, n - i);
        nk_partial_load_b16x4_neon_(c + i, &c_tail, n - i);
        bfloat16x4_t a_bf16x4 = vreinterpret_bf16_u16(a_tail.u16x4);
        bfloat16x4_t b_bf16x4 = vreinterpret_bf16_u16(b_tail.u16x4);
        bfloat16x4_t c_bf16x4 = vreinterpret_bf16_u16(c_tail.u16x4);
        float32x4_t a_f32x4 = vcvt_f32_bf16(a_bf16x4);
        float32x4_t b_f32x4 = vcvt_f32_bf16(b_bf16x4);
        float32x4_t c_f32x4 = vcvt_f32_bf16(c_bf16x4);
        float32x4_t ab_f32x4 = vmulq_f32(a_f32x4, b_f32x4);
        float32x4_t ab_scaled_f32x4 = vmulq_n_f32(ab_f32x4, alpha_val);
        float32x4_t result_f32x4 = vfmaq_n_f32(ab_scaled_f32x4, c_f32x4, beta_val);
        bfloat16x4_t result_bf16x4 = vcvt_bf16_f32(result_f32x4);
        nk_b64_vec_t result_vec;
        result_vec.u16x4 = vreinterpret_u16_bf16(result_bf16x4);
        nk_partial_store_b16x4_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

#endif // NUMKONG_TARGET_NEONBFDOT

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONBFDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_EACH_NEONBFDOT_H
