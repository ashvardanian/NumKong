/**
 *  @file include/numkong/scalar/neonhalf.h
 *  @author Ash Vardanian
 *  @date March 1, 2026
 *  @brief SIMD-accelerated scalar math helpers for NEON FP16, FEAT_FP16.
 *
 *  @sa c/numkong/scalar.h
 *
 *  ARMv8.2-A FEAT_FP16 provides native scalar f16 sqrt, rsqrt estimate, and fma.
 *  @c vrsqrte_f16 gives ~4-bit estimate; 2 Newton-Raphson steps refine to ~16 bits, exceeding f16's
 *  10-bit mantissa precision.
 */
#ifndef NUMKONG_SCALAR_NEONHALF_H
#define NUMKONG_SCALAR_NEONHALF_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONHALF_

#include "numkong/types.h" // `nk_f16_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_NEONHALF // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16")
#endif

NUMKONG_API nk_f16_t nk_f16_sqrt_neonhalf(nk_f16_t x) {
    float16x4_t x_f16x4 = vld1_dup_f16((nk_f16_for_arm_simd_t const *)&x);
    x_f16x4 = vsqrt_f16(x_f16x4);
    nk_f16_t result;
    vst1_lane_f16((nk_f16_for_arm_simd_t *)&result, x_f16x4, 0);
    return result;
}
NUMKONG_API nk_f16_t nk_f16_rsqrt_neonhalf(nk_f16_t x) {
    float16x4_t x_f16x4 = vld1_dup_f16((nk_f16_for_arm_simd_t const *)&x);
    float16x4_t estimate_f16x4 = vrsqrte_f16(x_f16x4);
    estimate_f16x4 = vmul_f16(estimate_f16x4, vrsqrts_f16(vmul_f16(x_f16x4, estimate_f16x4), estimate_f16x4));
    estimate_f16x4 = vmul_f16(estimate_f16x4, vrsqrts_f16(vmul_f16(x_f16x4, estimate_f16x4), estimate_f16x4));
    nk_f16_t result;
    vst1_lane_f16((nk_f16_for_arm_simd_t *)&result, estimate_f16x4, 0);
    return result;
}
NUMKONG_API nk_f16_t nk_f16_fma_neonhalf(nk_f16_t a, nk_f16_t b, nk_f16_t c) {
    float16x4_t a_f16x4 = vld1_dup_f16((nk_f16_for_arm_simd_t const *)&a);
    float16x4_t b_f16x4 = vld1_dup_f16((nk_f16_for_arm_simd_t const *)&b);
    float16x4_t c_f16x4 = vld1_dup_f16((nk_f16_for_arm_simd_t const *)&c);
    c_f16x4 = vfma_f16(c_f16x4, a_f16x4, b_f16x4);
    nk_f16_t result;
    vst1_lane_f16((nk_f16_for_arm_simd_t *)&result, c_f16x4, 0);
    return result;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONHALF

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONHALF_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SCALAR_NEONHALF_H
