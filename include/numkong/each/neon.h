/**
 *  @file include/numkong/each/neon.h
 *  @author Ash Vardanian
 *  @date October 18, 2024
 *  @brief SIMD-accelerated elementwise arithmetic for NEON.
 *
 *  @sa c/numkong/each.h
 *
 *  @section elementwise_neon_instructions ARM NEON Instructions
 *
 *  @verbatim
 *  Intrinsic       Instruction               A76       M5
 *  vld1q_f32       LD1 (V.4S)                4cy @ 2p  4cy @ 3p
 *  vst1q_f32       ST1 (V.4S)                2cy @ 2p  2cy @ 3p
 *  vaddq_f32       FADD (V.4S, V.4S, V.4S)   2cy @ 2p  2cy @ 4p
 *  vmulq_f32       FMUL (V.4S, V.4S, V.4S)   3cy @ 2p  3cy @ 4p
 *  vfmaq_f32       FMLA (V.4S, V.4S, V.4S)   4cy @ 2p  3cy @ 4p
 *  vaddq_f64       FADD (V.2D, V.2D, V.2D)   2cy @ 2p  2cy @ 4p
 *  vmulq_f64       FMUL (V.2D, V.2D, V.2D)   3cy @ 2p  3cy @ 4p
 *  vfmaq_f64       FMLA (V.2D, V.2D, V.2D)   4cy @ 2p  3cy @ 4p
 *  vqaddq_s16      SQADD (V.8H, V.8H, V.8H)  2cy @ 2p  3cy @ 2p
 *  vcvtq_f32_s32   SCVTF (V.4S, V.4S)        3cy @ 2p  3cy @ 4p
 *  vcvtnq_s32_f32  FCVTNS (V.4S, V.4S)       3cy @ 2p  3cy @ 4p
 *  vqmovn_s32      SQXTN (V.4H, V.4S)        3cy @ 2p  3cy @ 4p
 *  @endverbatim
 *
 *  Elementwise operations are throughput-bound rather than latency-bound. FP arithmetic throughput
 *  doubles on 4-pipe cores — Apple M4+, Graviton3+, Oryon — from 2/cy to 4/cy.
 *
 *  Memory bandwidth (LD1/ST1) typically becomes the bottleneck for large arrays, as load/store
 *  throughput remains at 2/cy across all cores.
 */
#ifndef NUMKONG_EACH_NEON_H
#define NUMKONG_EACH_NEON_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEON_

#include "numkong/types.h"
#include "numkong/cast/neon.h"
#include "numkong/dot/neon.h"      // `nk_dot_bf16_through_f32_neon_`
#include "numkong/reduce/neon.h"   // `nk_reduce_moments_contiguous_f32_neon_`
#include "numkong/cast/serial.h"   // `nk_partial_load_b8x8_serial_`, `nk_partial_store_b8x8_serial_`
#include "numkong/scalar/serial.h" // `nk_saturating_add_i16_serial_` and its siblings
#include "numkong/scalar/neon.h"   // `nk_rsqrt_f32_neon_`
#include "numkong/each/serial.h"   // `nk_each_prescale_f32_serial_`, `nk_each_inverse_rms_f64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif

/** Adds @p n F32 values of @p a and @p b elementwise. */
NUMKONG_INLINE void nk_add_f32_neon_(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result) {
    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t a_f32x4 = vld1q_f32(a + i);
        float32x4_t b_f32x4 = vld1q_f32(b + i);
        float32x4_t sum_f32x4 = vaddq_f32(a_f32x4, b_f32x4);
        vst1q_f32(result + i, sum_f32x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = a[i] + b[i];
}

/** Computes <tt>alpha * a + beta</tt> over @p n F32 values. */
NUMKONG_INLINE void nk_scale_f32_neon_(nk_f32_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                       nk_f32_t *result) {
    float32x4_t beta_f32x4 = vdupq_n_f32(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t a_f32x4 = vld1q_f32(a + i);
        float32x4_t result_f32x4 = vfmaq_n_f32(beta_f32x4, a_f32x4, alpha_val);
        vst1q_f32(result + i, result_f32x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val;
}

/** Adds @p n F64 values of @p a and @p b elementwise. */
NUMKONG_INLINE void nk_add_f64_neon_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result) {
    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t a_f64x2 = vld1q_f64(a + i);
        float64x2_t b_f64x2 = vld1q_f64(b + i);
        float64x2_t sum_f64x2 = vaddq_f64(a_f64x2, b_f64x2);
        vst1q_f64(result + i, sum_f64x2);
    }

    // The tail:
    for (; i < n; ++i) result[i] = a[i] + b[i];
}

/** Computes <tt>alpha * a + beta</tt> over @p n F64 values. */
NUMKONG_INLINE void nk_scale_f64_neon_(nk_f64_t const *a, nk_size_t n, nk_f64_t alpha_val, nk_f64_t beta_val,
                                       nk_f64_t *result) {
    float64x2_t alpha_f64x2 = vdupq_n_f64(alpha_val);
    float64x2_t beta_f64x2 = vdupq_n_f64(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t a_f64x2 = vld1q_f64(a + i);
        float64x2_t result_f64x2 = vfmaq_f64(beta_f64x2, a_f64x2, alpha_f64x2);
        vst1q_f64(result + i, result_f64x2);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val;
}

/**
 *  @brief Vectorized <tt>2^x</tt> (NEON), with a seventh-degree polynomial on [-0.5, 0.5].
 *
 *  Infinite and NaN inputs keep IEEE results through one select at the end: −∞ gives 0, while +∞
 *  and NaN pass through unchanged.
 */
NUMKONG_INLINE float32x4_t nk_exp2_f32x4_neon_(float32x4_t input_f32x4) {
    float32x4_t const x_f32x4 = vmaxq_f32(vminq_f32(input_f32x4, vdupq_n_f32(127.0f)), vdupq_n_f32(-125.0f));
    float32x4_t const whole_f32x4 = vrndnq_f32(x_f32x4);
    float32x4_t const reduced_f32x4 = vsubq_f32(x_f32x4, whole_f32x4);
    float32x4_t poly_f32x4 = vdupq_n_f32(1.52527338e-5f);
    poly_f32x4 = vfmaq_f32(vdupq_n_f32(1.54035304e-4f), poly_f32x4, reduced_f32x4);
    poly_f32x4 = vfmaq_f32(vdupq_n_f32(1.33335581e-3f), poly_f32x4, reduced_f32x4);
    poly_f32x4 = vfmaq_f32(vdupq_n_f32(9.61812910e-3f), poly_f32x4, reduced_f32x4);
    poly_f32x4 = vfmaq_f32(vdupq_n_f32(5.55041087e-2f), poly_f32x4, reduced_f32x4);
    poly_f32x4 = vfmaq_f32(vdupq_n_f32(2.40226507e-1f), poly_f32x4, reduced_f32x4);
    poly_f32x4 = vfmaq_f32(vdupq_n_f32(6.93147181e-1f), poly_f32x4, reduced_f32x4);
    poly_f32x4 = vfmaq_f32(vdupq_n_f32(1.0f), poly_f32x4, reduced_f32x4);
    int32x4_t const whole_i32x4 = vcvtq_s32_f32(whole_f32x4); // integral and clamped, so exact
    float32x4_t const power_f32x4 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(whole_i32x4, vdupq_n_s32(127)), 23));
    uint32x4_t const finite_u32x4 = vcaltq_f32(input_f32x4, vdupq_n_f32(NUMKONG_F32_INF));
    float32x4_t const edge_f32x4 = vreinterpretq_f32_u32(
        vbicq_u32(vreinterpretq_u32_f32(input_f32x4), vceqq_f32(input_f32x4, vdupq_n_f32(-NUMKONG_F32_INF))));
    return vbslq_f32(finite_u32x4, vmulq_f32(poly_f32x4, power_f32x4), edge_f32x4);
}

/** I-BERT-style integer 2ᵗ without floats: takes a Q15 exponent in [−10 × 2¹⁵, 0] and returns
 *  round(2ᵗ × 255) as a U8 weight in each I32 lane, through a degree-3 Q14 polynomial and a
 *  lane-variable shift. */
NUMKONG_INLINE int32x4_t nk_exp2_u8_i32x4_neon_(int32x4_t t_q15_i32x4) {
    int32x4_t const whole_i32x4 = vshrq_n_s32(t_q15_i32x4, 15); // floor, in [-10, 0]
    int32x4_t const fraction_i32x4 = vandq_s32(t_q15_i32x4, vdupq_n_s32(0x7FFF));
    int32x4_t poly_i32x4 = vdupq_n_s32(1296); // Chebyshev-fit 2^r coefficients in Q14, degree 3
    poly_i32x4 = vaddq_s32(vshrq_n_s32(vmulq_s32(fraction_i32x4, poly_i32x4), 15), vdupq_n_s32(3678));
    poly_i32x4 = vaddq_s32(vshrq_n_s32(vmulq_s32(fraction_i32x4, poly_i32x4), 15), vdupq_n_s32(11410));
    poly_i32x4 = vaddq_s32(vshrq_n_s32(vmulq_s32(fraction_i32x4, poly_i32x4), 15), vdupq_n_s32(16382));
    int32x4_t const scaled_i32x4 = vsubq_s32(vshlq_n_s32(poly_i32x4, 8), poly_i32x4); // (poly<<8)−poly = poly · 255
    int32x4_t const shift_i32x4 = vsubq_s32(vdupq_n_s32(14), whole_i32x4);            // in [14, 24]
    int32x4_t const bias_i32x4 = vshlq_s32(vdupq_n_s32(1), vsubq_s32(vdupq_n_s32(13), whole_i32x4)); // 1 << (13−whole)
    return vshlq_s32(vaddq_s32(scaled_i32x4, bias_i32x4), vnegq_s32(shift_i32x4)); // round-half-up, then ≫ shift
}

/** Vectorized SiLU on NEON, x / (1 + 2⁻ᵗ) for t = x × log₂e, as @c nk_f32_silu_serial_:
 *  x × 2ᵗ⁺⁶⁴ × 2⁻⁶⁴ below t = −125, where 2⁻ᵗ leaves the exponential's range, and −0 below −160. */
NUMKONG_INLINE float32x4_t nk_silu_f32x4_neon_(float32x4_t x_f32x4) {
    float32x4_t const exponent_f32x4 = vmulq_n_f32(x_f32x4, NUMKONG_F32_LOG2E_);
    float32x4_t const silu_f32x4 = vdivq_f32(x_f32x4,
                                             vaddq_f32(vdupq_n_f32(1), nk_exp2_f32x4_neon_(vnegq_f32(exponent_f32x4))));
    uint32x4_t const small_u32x4 = vcltq_f32(exponent_f32x4, vdupq_n_f32(-125.0f));
    if (!vmaxvq_u32(small_u32x4)) return silu_f32x4;
    float32x4_t const tiny_f32x4 = vmulq_n_f32(
        vmulq_f32(x_f32x4, nk_exp2_f32x4_neon_(vaddq_f32(exponent_f32x4, vdupq_n_f32(64.0f)))), 0x1p-64f);
    return vbslq_f32(small_u32x4,
                     vbslq_f32(vcltq_f32(exponent_f32x4, vdupq_n_f32(-160.0f)), vdupq_n_f32(-0.0f), tiny_f32x4),
                     silu_f32x4);
}

/** Rounds two F32 quadruples to nearest even and saturates them into 8 U8 values. */
NUMKONG_INLINE uint8x8_t nk_f32x4_pair_to_u8x8_neon_(float32x4_t low_f32x4, float32x4_t high_f32x4) {
    return vqmovn_u16(vcombine_u16(vqmovn_u32(vcvtnq_u32_f32(low_f32x4)), vqmovn_u32(vcvtnq_u32_f32(high_f32x4))));
}

/** Rounds two F32 quadruples to nearest even and saturates them into 8 I8 values. */
NUMKONG_INLINE int8x8_t nk_f32x4_pair_to_i8x8_neon_(float32x4_t low_f32x4, float32x4_t high_f32x4) {
    return vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(low_f32x4)), vqmovn_s32(vcvtnq_s32_f32(high_f32x4))));
}

/** Computes `alpha * a + beta` over 8 U8 values in F32. */
NUMKONG_INLINE uint8x8_t nk_scale_u8x8_neon_(uint8x8_t a_u8x8, float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    uint16x8_t a_u16x8 = vmovl_u8(a_u8x8);
    float32x4_t a_low_f32x4 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(a_u16x8)));
    float32x4_t a_high_f32x4 = vcvtq_f32_u32(vmovl_high_u16(a_u16x8));
    return nk_f32x4_pair_to_u8x8_neon_(vfmaq_f32(beta_f32x4, a_low_f32x4, alpha_f32x4),
                                       vfmaq_f32(beta_f32x4, a_high_f32x4, alpha_f32x4));
}

/** Computes `alpha * a + beta * b` over 8 U8 values in F32. */
NUMKONG_INLINE uint8x8_t nk_blend_u8x8_neon_(uint8x8_t a_u8x8, uint8x8_t b_u8x8, float32x4_t alpha_f32x4,
                                             float32x4_t beta_f32x4) {
    uint16x8_t a_u16x8 = vmovl_u8(a_u8x8), b_u16x8 = vmovl_u8(b_u8x8);
    float32x4_t a_scaled_low_f32x4 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a_u16x8))), alpha_f32x4);
    float32x4_t a_scaled_high_f32x4 = vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(a_u16x8)), alpha_f32x4);
    return nk_f32x4_pair_to_u8x8_neon_(
        vfmaq_f32(a_scaled_low_f32x4, vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_u16x8))), beta_f32x4),
        vfmaq_f32(a_scaled_high_f32x4, vcvtq_f32_u32(vmovl_high_u16(b_u16x8)), beta_f32x4));
}

/** Computes `a * b * alpha + c * beta` over 8 U8 values in F32, unfused, as the serial kernel does.
 *  The products fit 16 bits, so they reach F32 exactly. */
NUMKONG_INLINE uint8x8_t nk_fma_u8x8_neon_(uint8x8_t a_u8x8, uint8x8_t b_u8x8, uint8x8_t c_u8x8,
                                           float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    uint16x8_t ab_u16x8 = vmull_u8(a_u8x8, b_u8x8), c_u16x8 = vmovl_u8(c_u8x8);
    float32x4_t ab_scaled_low_f32x4 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(ab_u16x8))), alpha_f32x4);
    float32x4_t ab_scaled_high_f32x4 = vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(ab_u16x8)), alpha_f32x4);
    return nk_f32x4_pair_to_u8x8_neon_(
        vfmaq_f32(ab_scaled_low_f32x4, vcvtq_f32_u32(vmovl_u16(vget_low_u16(c_u16x8))), beta_f32x4),
        vfmaq_f32(ab_scaled_high_f32x4, vcvtq_f32_u32(vmovl_high_u16(c_u16x8)), beta_f32x4));
}

/** Computes `alpha * a + beta` over 8 I8 values in F32. */
NUMKONG_INLINE int8x8_t nk_scale_i8x8_neon_(int8x8_t a_i8x8, float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    int16x8_t a_i16x8 = vmovl_s8(a_i8x8);
    float32x4_t a_low_f32x4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8)));
    float32x4_t a_high_f32x4 = vcvtq_f32_s32(vmovl_high_s16(a_i16x8));
    return nk_f32x4_pair_to_i8x8_neon_(vfmaq_f32(beta_f32x4, a_low_f32x4, alpha_f32x4),
                                       vfmaq_f32(beta_f32x4, a_high_f32x4, alpha_f32x4));
}

/** Computes `alpha * a + beta * b` over 8 I8 values in F32. */
NUMKONG_INLINE int8x8_t nk_blend_i8x8_neon_(int8x8_t a_i8x8, int8x8_t b_i8x8, float32x4_t alpha_f32x4,
                                            float32x4_t beta_f32x4) {
    int16x8_t a_i16x8 = vmovl_s8(a_i8x8), b_i16x8 = vmovl_s8(b_i8x8);
    float32x4_t a_scaled_low_f32x4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), alpha_f32x4);
    float32x4_t a_scaled_high_f32x4 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), alpha_f32x4);
    return nk_f32x4_pair_to_i8x8_neon_(
        vfmaq_f32(a_scaled_low_f32x4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), beta_f32x4),
        vfmaq_f32(a_scaled_high_f32x4, vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), beta_f32x4));
}

/** Computes `a * b * alpha + c * beta` over 8 I8 values in F32, unfused, as the serial kernel does.
 *  The products fit 16 bits, so they reach F32 exactly. */
NUMKONG_INLINE int8x8_t nk_fma_i8x8_neon_(int8x8_t a_i8x8, int8x8_t b_i8x8, int8x8_t c_i8x8, float32x4_t alpha_f32x4,
                                          float32x4_t beta_f32x4) {
    int16x8_t ab_i16x8 = vmull_s8(a_i8x8, b_i8x8), c_i16x8 = vmovl_s8(c_i8x8);
    float32x4_t ab_scaled_low_f32x4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(ab_i16x8))), alpha_f32x4);
    float32x4_t ab_scaled_high_f32x4 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(ab_i16x8)), alpha_f32x4);
    return nk_f32x4_pair_to_i8x8_neon_(
        vfmaq_f32(ab_scaled_low_f32x4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(c_i16x8))), beta_f32x4),
        vfmaq_f32(ab_scaled_high_f32x4, vcvtq_f32_s32(vmovl_high_s16(c_i16x8)), beta_f32x4));
}

/** Computes `alpha * a + beta` over 8 F16 values in F32, narrowing once. */
NUMKONG_INLINE float16x8_t nk_scale_f16x8_neon_(float16x8_t a_f16x8, float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float32x4_t result_low_f32x4 = vfmaq_f32(beta_f32x4, vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4);
    float32x4_t result_high_f32x4 = vfmaq_f32(beta_f32x4, vcvt_high_f32_f16(a_f16x8), alpha_f32x4);
    return vcvt_high_f16_f32(vcvt_f16_f32(result_low_f32x4), result_high_f32x4);
}

/** Computes `alpha * a + beta * b` over 8 F16 values in F32. */
NUMKONG_INLINE float16x8_t nk_blend_f16x8_neon_(float16x8_t a_f16x8, float16x8_t b_f16x8, float32x4_t alpha_f32x4,
                                                float32x4_t beta_f32x4) {
    float32x4_t a_scaled_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4);
    float32x4_t a_scaled_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), alpha_f32x4);
    float32x4_t result_low_f32x4 = vfmaq_f32(a_scaled_low_f32x4, vcvt_f32_f16(vget_low_f16(b_f16x8)), beta_f32x4);
    float32x4_t result_high_f32x4 = vfmaq_f32(a_scaled_high_f32x4, vcvt_high_f32_f16(b_f16x8), beta_f32x4);
    return vcvt_high_f16_f32(vcvt_f16_f32(result_low_f32x4), result_high_f32x4);
}

/** Computes `a * b * alpha + c * beta` over 8 F16 values in F32. */
NUMKONG_INLINE float16x8_t nk_fma_f16x8_neon_(float16x8_t a_f16x8, float16x8_t b_f16x8, float16x8_t c_f16x8,
                                              float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float32x4_t ab_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t ab_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    float32x4_t result_low_f32x4 = vfmaq_f32(vmulq_f32(ab_low_f32x4, alpha_f32x4), vcvt_f32_f16(vget_low_f16(c_f16x8)),
                                             beta_f32x4);
    float32x4_t result_high_f32x4 = vfmaq_f32(vmulq_f32(ab_high_f32x4, alpha_f32x4), vcvt_high_f32_f16(c_f16x8),
                                              beta_f32x4);
    return vcvt_high_f16_f32(vcvt_f16_f32(result_low_f32x4), result_high_f32x4);
}

/** Narrows two F32 quadruples into 8 E4M3 values. */
NUMKONG_INLINE uint8x8_t nk_f32x4_pair_to_e4m3x8_neon_(float32x4_t low_f32x4, float32x4_t high_f32x4) {
    nk_b32_vec_t low_vec = nk_f32x4_to_e4m3x4_neon_(low_f32x4);
    nk_b32_vec_t high_vec = nk_f32x4_to_e4m3x4_neon_(high_f32x4);
    return vcreate_u8((nk_u64_t)low_vec.u32 | ((nk_u64_t)high_vec.u32 << 32));
}

/** Adds 8 E4M3 values in F32. */
NUMKONG_INLINE uint8x8_t nk_sum_e4m3x8_neon_(uint8x8_t a_e4m3x8, uint8x8_t b_e4m3x8) {
    float16x8_t a_f16x8 = nk_e4m3x8_to_f16x8_neon_(a_e4m3x8), b_f16x8 = nk_e4m3x8_to_f16x8_neon_(b_e4m3x8);
    float32x4_t result_low_f32x4 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t result_high_f32x4 = vaddq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    return nk_f32x4_pair_to_e4m3x8_neon_(result_low_f32x4, result_high_f32x4);
}

/** Computes `alpha * a + beta` over 8 E4M3 values in F32. */
NUMKONG_INLINE uint8x8_t nk_scale_e4m3x8_neon_(uint8x8_t a_e4m3x8, float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e4m3x8_to_f16x8_neon_(a_e4m3x8);
    return nk_f32x4_pair_to_e4m3x8_neon_(vfmaq_f32(beta_f32x4, vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4),
                                         vfmaq_f32(beta_f32x4, vcvt_high_f32_f16(a_f16x8), alpha_f32x4));
}

/** Computes `alpha * a + beta * b` over 8 E4M3 values in F32. */
NUMKONG_INLINE uint8x8_t nk_blend_e4m3x8_neon_(uint8x8_t a_e4m3x8, uint8x8_t b_e4m3x8, float32x4_t alpha_f32x4,
                                               float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e4m3x8_to_f16x8_neon_(a_e4m3x8), b_f16x8 = nk_e4m3x8_to_f16x8_neon_(b_e4m3x8);
    float32x4_t a_scaled_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4);
    float32x4_t a_scaled_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), alpha_f32x4);
    return nk_f32x4_pair_to_e4m3x8_neon_(vfmaq_f32(a_scaled_low_f32x4, vcvt_f32_f16(vget_low_f16(b_f16x8)), beta_f32x4),
                                         vfmaq_f32(a_scaled_high_f32x4, vcvt_high_f32_f16(b_f16x8), beta_f32x4));
}

/** Computes `a * b * alpha + c * beta` over 8 E4M3 values in F32. */
NUMKONG_INLINE uint8x8_t nk_fma_e4m3x8_neon_(uint8x8_t a_e4m3x8, uint8x8_t b_e4m3x8, uint8x8_t c_e4m3x8,
                                             float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e4m3x8_to_f16x8_neon_(a_e4m3x8), b_f16x8 = nk_e4m3x8_to_f16x8_neon_(b_e4m3x8);
    float16x8_t c_f16x8 = nk_e4m3x8_to_f16x8_neon_(c_e4m3x8);
    float32x4_t ab_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t ab_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    return nk_f32x4_pair_to_e4m3x8_neon_(
        vfmaq_f32(vmulq_f32(ab_low_f32x4, alpha_f32x4), vcvt_f32_f16(vget_low_f16(c_f16x8)), beta_f32x4),
        vfmaq_f32(vmulq_f32(ab_high_f32x4, alpha_f32x4), vcvt_high_f32_f16(c_f16x8), beta_f32x4));
}

/** Narrows two F32 quadruples into 8 E5M2 values. */
NUMKONG_INLINE uint8x8_t nk_f32x4_pair_to_e5m2x8_neon_(float32x4_t low_f32x4, float32x4_t high_f32x4) {
    nk_b32_vec_t low_vec = nk_f32x4_to_e5m2x4_neon_(low_f32x4);
    nk_b32_vec_t high_vec = nk_f32x4_to_e5m2x4_neon_(high_f32x4);
    return vcreate_u8((nk_u64_t)low_vec.u32 | ((nk_u64_t)high_vec.u32 << 32));
}

/** Adds 8 E5M2 values in F32. */
NUMKONG_INLINE uint8x8_t nk_sum_e5m2x8_neon_(uint8x8_t a_e5m2x8, uint8x8_t b_e5m2x8) {
    float16x8_t a_f16x8 = nk_e5m2x8_to_f16x8_neon_(a_e5m2x8), b_f16x8 = nk_e5m2x8_to_f16x8_neon_(b_e5m2x8);
    float32x4_t result_low_f32x4 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t result_high_f32x4 = vaddq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    return nk_f32x4_pair_to_e5m2x8_neon_(result_low_f32x4, result_high_f32x4);
}

/** Computes `alpha * a + beta` over 8 E5M2 values in F32. */
NUMKONG_INLINE uint8x8_t nk_scale_e5m2x8_neon_(uint8x8_t a_e5m2x8, float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e5m2x8_to_f16x8_neon_(a_e5m2x8);
    return nk_f32x4_pair_to_e5m2x8_neon_(vfmaq_f32(beta_f32x4, vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4),
                                         vfmaq_f32(beta_f32x4, vcvt_high_f32_f16(a_f16x8), alpha_f32x4));
}

/** Computes `alpha * a + beta * b` over 8 E5M2 values in F32. */
NUMKONG_INLINE uint8x8_t nk_blend_e5m2x8_neon_(uint8x8_t a_e5m2x8, uint8x8_t b_e5m2x8, float32x4_t alpha_f32x4,
                                               float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e5m2x8_to_f16x8_neon_(a_e5m2x8), b_f16x8 = nk_e5m2x8_to_f16x8_neon_(b_e5m2x8);
    float32x4_t a_scaled_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4);
    float32x4_t a_scaled_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), alpha_f32x4);
    return nk_f32x4_pair_to_e5m2x8_neon_(vfmaq_f32(a_scaled_low_f32x4, vcvt_f32_f16(vget_low_f16(b_f16x8)), beta_f32x4),
                                         vfmaq_f32(a_scaled_high_f32x4, vcvt_high_f32_f16(b_f16x8), beta_f32x4));
}

/** Computes `a * b * alpha + c * beta` over 8 E5M2 values in F32. */
NUMKONG_INLINE uint8x8_t nk_fma_e5m2x8_neon_(uint8x8_t a_e5m2x8, uint8x8_t b_e5m2x8, uint8x8_t c_e5m2x8,
                                             float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e5m2x8_to_f16x8_neon_(a_e5m2x8), b_f16x8 = nk_e5m2x8_to_f16x8_neon_(b_e5m2x8);
    float16x8_t c_f16x8 = nk_e5m2x8_to_f16x8_neon_(c_e5m2x8);
    float32x4_t ab_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t ab_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    return nk_f32x4_pair_to_e5m2x8_neon_(
        vfmaq_f32(vmulq_f32(ab_low_f32x4, alpha_f32x4), vcvt_f32_f16(vget_low_f16(c_f16x8)), beta_f32x4),
        vfmaq_f32(vmulq_f32(ab_high_f32x4, alpha_f32x4), vcvt_high_f32_f16(c_f16x8), beta_f32x4));
}

/** Narrows two F32 quadruples into 8 E2M3 values. */
NUMKONG_INLINE uint8x8_t nk_f32x4_pair_to_e2m3x8_neon_(float32x4_t low_f32x4, float32x4_t high_f32x4) {
    nk_b32_vec_t low_vec = nk_f32x4_to_e2m3x4_neon_(low_f32x4);
    nk_b32_vec_t high_vec = nk_f32x4_to_e2m3x4_neon_(high_f32x4);
    return vcreate_u8((nk_u64_t)low_vec.u32 | ((nk_u64_t)high_vec.u32 << 32));
}

/** Adds 8 E2M3 values in F32. */
NUMKONG_INLINE uint8x8_t nk_sum_e2m3x8_neon_(uint8x8_t a_e2m3x8, uint8x8_t b_e2m3x8) {
    float16x8_t a_f16x8 = nk_e2m3x8_to_f16x8_neon_(a_e2m3x8), b_f16x8 = nk_e2m3x8_to_f16x8_neon_(b_e2m3x8);
    float32x4_t result_low_f32x4 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t result_high_f32x4 = vaddq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    return nk_f32x4_pair_to_e2m3x8_neon_(result_low_f32x4, result_high_f32x4);
}

/** Computes `alpha * a + beta` over 8 E2M3 values in F32. */
NUMKONG_INLINE uint8x8_t nk_scale_e2m3x8_neon_(uint8x8_t a_e2m3x8, float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e2m3x8_to_f16x8_neon_(a_e2m3x8);
    return nk_f32x4_pair_to_e2m3x8_neon_(vfmaq_f32(beta_f32x4, vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4),
                                         vfmaq_f32(beta_f32x4, vcvt_high_f32_f16(a_f16x8), alpha_f32x4));
}

/** Computes `alpha * a + beta * b` over 8 E2M3 values in F32. */
NUMKONG_INLINE uint8x8_t nk_blend_e2m3x8_neon_(uint8x8_t a_e2m3x8, uint8x8_t b_e2m3x8, float32x4_t alpha_f32x4,
                                               float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e2m3x8_to_f16x8_neon_(a_e2m3x8), b_f16x8 = nk_e2m3x8_to_f16x8_neon_(b_e2m3x8);
    float32x4_t a_scaled_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4);
    float32x4_t a_scaled_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), alpha_f32x4);
    return nk_f32x4_pair_to_e2m3x8_neon_(vfmaq_f32(a_scaled_low_f32x4, vcvt_f32_f16(vget_low_f16(b_f16x8)), beta_f32x4),
                                         vfmaq_f32(a_scaled_high_f32x4, vcvt_high_f32_f16(b_f16x8), beta_f32x4));
}

/** Computes `a * b * alpha + c * beta` over 8 E2M3 values in F32. */
NUMKONG_INLINE uint8x8_t nk_fma_e2m3x8_neon_(uint8x8_t a_e2m3x8, uint8x8_t b_e2m3x8, uint8x8_t c_e2m3x8,
                                             float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e2m3x8_to_f16x8_neon_(a_e2m3x8), b_f16x8 = nk_e2m3x8_to_f16x8_neon_(b_e2m3x8);
    float16x8_t c_f16x8 = nk_e2m3x8_to_f16x8_neon_(c_e2m3x8);
    float32x4_t ab_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t ab_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    return nk_f32x4_pair_to_e2m3x8_neon_(
        vfmaq_f32(vmulq_f32(ab_low_f32x4, alpha_f32x4), vcvt_f32_f16(vget_low_f16(c_f16x8)), beta_f32x4),
        vfmaq_f32(vmulq_f32(ab_high_f32x4, alpha_f32x4), vcvt_high_f32_f16(c_f16x8), beta_f32x4));
}

/** Narrows two F32 quadruples into 8 E3M2 values. */
NUMKONG_INLINE uint8x8_t nk_f32x4_pair_to_e3m2x8_neon_(float32x4_t low_f32x4, float32x4_t high_f32x4) {
    nk_b32_vec_t low_vec = nk_f32x4_to_e3m2x4_neon_(low_f32x4);
    nk_b32_vec_t high_vec = nk_f32x4_to_e3m2x4_neon_(high_f32x4);
    return vcreate_u8((nk_u64_t)low_vec.u32 | ((nk_u64_t)high_vec.u32 << 32));
}

/** Adds 8 E3M2 values in F32. */
NUMKONG_INLINE uint8x8_t nk_sum_e3m2x8_neon_(uint8x8_t a_e3m2x8, uint8x8_t b_e3m2x8) {
    float16x8_t a_f16x8 = nk_e3m2x8_to_f16x8_neon_(a_e3m2x8), b_f16x8 = nk_e3m2x8_to_f16x8_neon_(b_e3m2x8);
    float32x4_t result_low_f32x4 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t result_high_f32x4 = vaddq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    return nk_f32x4_pair_to_e3m2x8_neon_(result_low_f32x4, result_high_f32x4);
}

/** Computes `alpha * a + beta` over 8 E3M2 values in F32. */
NUMKONG_INLINE uint8x8_t nk_scale_e3m2x8_neon_(uint8x8_t a_e3m2x8, float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e3m2x8_to_f16x8_neon_(a_e3m2x8);
    return nk_f32x4_pair_to_e3m2x8_neon_(vfmaq_f32(beta_f32x4, vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4),
                                         vfmaq_f32(beta_f32x4, vcvt_high_f32_f16(a_f16x8), alpha_f32x4));
}

/** Computes `alpha * a + beta * b` over 8 E3M2 values in F32. */
NUMKONG_INLINE uint8x8_t nk_blend_e3m2x8_neon_(uint8x8_t a_e3m2x8, uint8x8_t b_e3m2x8, float32x4_t alpha_f32x4,
                                               float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e3m2x8_to_f16x8_neon_(a_e3m2x8), b_f16x8 = nk_e3m2x8_to_f16x8_neon_(b_e3m2x8);
    float32x4_t a_scaled_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), alpha_f32x4);
    float32x4_t a_scaled_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), alpha_f32x4);
    return nk_f32x4_pair_to_e3m2x8_neon_(vfmaq_f32(a_scaled_low_f32x4, vcvt_f32_f16(vget_low_f16(b_f16x8)), beta_f32x4),
                                         vfmaq_f32(a_scaled_high_f32x4, vcvt_high_f32_f16(b_f16x8), beta_f32x4));
}

/** Computes `a * b * alpha + c * beta` over 8 E3M2 values in F32. */
NUMKONG_INLINE uint8x8_t nk_fma_e3m2x8_neon_(uint8x8_t a_e3m2x8, uint8x8_t b_e3m2x8, uint8x8_t c_e3m2x8,
                                             float32x4_t alpha_f32x4, float32x4_t beta_f32x4) {
    float16x8_t a_f16x8 = nk_e3m2x8_to_f16x8_neon_(a_e3m2x8), b_f16x8 = nk_e3m2x8_to_f16x8_neon_(b_e3m2x8);
    float16x8_t c_f16x8 = nk_e3m2x8_to_f16x8_neon_(c_e3m2x8);
    float32x4_t ab_low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a_f16x8)), vcvt_f32_f16(vget_low_f16(b_f16x8)));
    float32x4_t ab_high_f32x4 = vmulq_f32(vcvt_high_f32_f16(a_f16x8), vcvt_high_f32_f16(b_f16x8));
    return nk_f32x4_pair_to_e3m2x8_neon_(
        vfmaq_f32(vmulq_f32(ab_low_f32x4, alpha_f32x4), vcvt_f32_f16(vget_low_f16(c_f16x8)), beta_f32x4),
        vfmaq_f32(vmulq_f32(ab_high_f32x4, alpha_f32x4), vcvt_high_f32_f16(c_f16x8), beta_f32x4));
}

/** Computes `alpha * a + beta` over 4 I16 values in F32, clamped before the narrowing. */
NUMKONG_INLINE int16x4_t nk_scale_i16x4_neon_(int16x4_t a_i16x4, float32x4_t alpha_f32x4, float32x4_t beta_f32x4,
                                              float32x4_t min_f32x4, float32x4_t max_f32x4) {
    float32x4_t a_f32x4 = vcvtq_f32_s32(vmovl_s16(a_i16x4));
    float32x4_t result_f32x4 = vfmaq_f32(beta_f32x4, a_f32x4, alpha_f32x4);
    result_f32x4 = vmaxq_f32(vminq_f32(result_f32x4, max_f32x4), min_f32x4);
    return vqmovn_s32(vcvtnq_s32_f32(result_f32x4));
}

/** Computes `a * b * alpha + c * beta` over 4 I16 values in F32, clamped before the narrowing. */
NUMKONG_INLINE int16x4_t nk_fma_i16x4_neon_(int16x4_t a_i16x4, int16x4_t b_i16x4, int16x4_t c_i16x4, nk_f32_t alpha_f32,
                                            nk_f32_t beta_f32, float32x4_t min_f32x4, float32x4_t max_f32x4) {
    float32x4_t a_f32x4 = vcvtq_f32_s32(vmovl_s16(a_i16x4));
    float32x4_t b_f32x4 = vcvtq_f32_s32(vmovl_s16(b_i16x4));
    float32x4_t c_f32x4 = vcvtq_f32_s32(vmovl_s16(c_i16x4));
    float32x4_t ab_scaled_f32x4 = vmulq_n_f32(vmulq_f32(a_f32x4, b_f32x4), alpha_f32);
    float32x4_t result_f32x4 = vfmaq_n_f32(ab_scaled_f32x4, c_f32x4, beta_f32);
    result_f32x4 = vmaxq_f32(vminq_f32(result_f32x4, max_f32x4), min_f32x4);
    return vqmovn_s32(vcvtnq_s32_f32(result_f32x4));
}

/** Computes `alpha * a + beta` over 4 U16 values in F32, clamped before the narrowing. */
NUMKONG_INLINE uint16x4_t nk_scale_u16x4_neon_(uint16x4_t a_u16x4, float32x4_t alpha_f32x4, float32x4_t beta_f32x4,
                                               float32x4_t min_f32x4, float32x4_t max_f32x4) {
    float32x4_t a_f32x4 = vcvtq_f32_u32(vmovl_u16(a_u16x4));
    float32x4_t result_f32x4 = vfmaq_f32(beta_f32x4, a_f32x4, alpha_f32x4);
    result_f32x4 = vmaxq_f32(vminq_f32(result_f32x4, max_f32x4), min_f32x4);
    return vqmovn_u32(vcvtnq_u32_f32(result_f32x4));
}

/** Computes `a * b * alpha + c * beta` over 4 U16 values in F32, clamped before the narrowing. */
NUMKONG_INLINE uint16x4_t nk_fma_u16x4_neon_(uint16x4_t a_u16x4, uint16x4_t b_u16x4, uint16x4_t c_u16x4,
                                             nk_f32_t alpha_f32, nk_f32_t beta_f32, float32x4_t min_f32x4,
                                             float32x4_t max_f32x4) {
    float32x4_t a_f32x4 = vcvtq_f32_u32(vmovl_u16(a_u16x4));
    float32x4_t b_f32x4 = vcvtq_f32_u32(vmovl_u16(b_u16x4));
    float32x4_t c_f32x4 = vcvtq_f32_u32(vmovl_u16(c_u16x4));
    float32x4_t ab_scaled_f32x4 = vmulq_n_f32(vmulq_f32(a_f32x4, b_f32x4), alpha_f32);
    float32x4_t result_f32x4 = vfmaq_n_f32(ab_scaled_f32x4, c_f32x4, beta_f32);
    result_f32x4 = vmaxq_f32(vminq_f32(result_f32x4, max_f32x4), min_f32x4);
    return vqmovn_u32(vcvtnq_u32_f32(result_f32x4));
}

/** Loads @p count of at most 4 F32 values, zeroing the rest. */
NUMKONG_INLINE float32x4_t nk_each_load_f32x4_neon_(nk_f32_t const *source, nk_size_t count) {
    if (count >= 4) return vld1q_f32(source);
    nk_b128_vec_t partial_vec;
    nk_partial_load_b32x4_serial_(source, &partial_vec, count);
    return partial_vec.f32x4;
}

/** Loads @p count of at most 4 F16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE float32x4_t nk_each_load_f16x4_to_f32x4_neon_(nk_f16_t const *source, nk_size_t count) {
    if (count >= 4) return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((nk_u16_t const *)source)));
    nk_b64_vec_t partial_vec;
    nk_partial_load_b16x4_serial_(source, &partial_vec, count);
    return vcvt_f32_f16(vreinterpret_f16_u16(partial_vec.u16x4));
}

/** Loads @p count of at most 4 BF16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE float32x4_t nk_each_load_bf16x4_to_f32x4_neon_(nk_bf16_t const *source, nk_size_t count) {
    if (count >= 4) return nk_bf16x4_to_f32x4_neon_(vld1_u16((nk_u16_t const *)source));
    nk_b64_vec_t partial_vec;
    nk_partial_load_b16x4_serial_(source, &partial_vec, count);
    return nk_bf16x4_to_f32x4_neon_(partial_vec.u16x4);
}

/** Stores the first @p count of at most 4 F32 values. */
NUMKONG_INLINE void nk_each_store_f32x4_neon_(nk_f32_t *target, float32x4_t values_f32x4, nk_size_t count) {
    if (count >= 4) {
        vst1q_f32(target, values_f32x4);
        return;
    }
    nk_b128_vec_t partial_vec;
    partial_vec.f32x4 = values_f32x4;
    nk_partial_store_b32x4_serial_(&partial_vec, target, count);
}

/** Keeps the first @p count of at most 4 lanes of @p values_f32x4 and fills the rest with −∞. */
NUMKONG_INLINE float32x4_t nk_each_logits_tail_f32x4_neon_(float32x4_t values_f32x4, nk_size_t count) {
    static nk_u32_t const lane_indices[4] = {0, 1, 2, 3};
    uint32x4_t const kept_u32x4 = vcltq_u32(vld1q_u32(lane_indices), vdupq_n_u32((nk_u32_t)count));
    return vbslq_f32(kept_u32x4, values_f32x4, vdupq_n_f32(-NUMKONG_F32_INF));
}

/** 2ˣ in two F64 lanes for x in [−1022, 1000], like @c nk_each_exp2_f64_serial_. */
NUMKONG_INLINE float64x2_t nk_each_exp2_f64x2_neon_(float64x2_t x_f64x2) {
    float64x2_t const whole_f64x2 = vrndnq_f64(x_f64x2);
    float64x2_t const reduced_f64x2 = vsubq_f64(x_f64x2, whole_f64x2);
    float64x2_t poly_f64x2 = vdupq_n_f64(1.52527338e-5);
    poly_f64x2 = vfmaq_f64(vdupq_n_f64(1.54035304e-4), poly_f64x2, reduced_f64x2);
    poly_f64x2 = vfmaq_f64(vdupq_n_f64(1.33335581e-3), poly_f64x2, reduced_f64x2);
    poly_f64x2 = vfmaq_f64(vdupq_n_f64(9.61812910e-3), poly_f64x2, reduced_f64x2);
    poly_f64x2 = vfmaq_f64(vdupq_n_f64(5.55041087e-2), poly_f64x2, reduced_f64x2);
    poly_f64x2 = vfmaq_f64(vdupq_n_f64(2.40226507e-1), poly_f64x2, reduced_f64x2);
    poly_f64x2 = vfmaq_f64(vdupq_n_f64(6.93147181e-1), poly_f64x2, reduced_f64x2);
    poly_f64x2 = vfmaq_f64(vdupq_n_f64(1.0), poly_f64x2, reduced_f64x2);
    int64x2_t const power_i64x2 = vshlq_n_s64(vaddq_s64(vcvtq_s64_f64(whole_f64x2), vdupq_n_s64(1023)), 52);
    return vmulq_f64(poly_f64x2, vreinterpretq_f64_s64(power_i64x2));
}

/** The SwiGLU gradients of two elements in F64, like @c nk_each_swiglu_gradients_f32_serial_. */
NUMKONG_INLINE void nk_each_swiglu_gradients_f64x2_neon_(float64x2_t gate_f64x2, float64x2_t up_f64x2,
                                                         float64x2_t y_gradient_f64x2, nk_f32_t gate_scale,
                                                         nk_f32_t output_scale, float64x2_t *gate_gradient_f64x2,
                                                         float64x2_t *up_gradient_f64x2) {
    float64x2_t const one_f64x2 = vdupq_n_f64(1.0);
    float64x2_t const scaled_gate_f64x2 = vmulq_n_f64(gate_f64x2, gate_scale);
    // A NaN power clamps to the low end, and the NaN gate still reaches both gradients
    float64x2_t const power_f64x2 = vminq_f64(
        vmaxnmq_f64(vmulq_n_f64(scaled_gate_f64x2, -NUMKONG_F64_LOG2E_), vdupq_n_f64(-1022)), vdupq_n_f64(1000));
    float64x2_t const exponential_f64x2 = nk_each_exp2_f64x2_neon_(power_f64x2);
    float64x2_t const sigmoid_f64x2 = vdivq_f64(one_f64x2, vaddq_f64(one_f64x2, exponential_f64x2));
    float64x2_t const scaled_gradient_f64x2 = vmulq_n_f64(y_gradient_f64x2, output_scale);
    // Infinite gates take silu′'s limits, 1 above and −0 below, and silu(−∞) is −0
    uint64x2_t const rising_u64x2 = vceqq_f64(scaled_gate_f64x2, vdupq_n_f64(NUMKONG_F64_INF));
    uint64x2_t const falling_u64x2 = vceqq_f64(scaled_gate_f64x2, vdupq_n_f64(-NUMKONG_F64_INF));
    float64x2_t const slope_f64x2 = vbslq_f64(
        rising_u64x2, one_f64x2,
        vbslq_f64(falling_u64x2, vdupq_n_f64(-0.0),
                  vmulq_f64(vfmaq_f64(one_f64x2, scaled_gate_f64x2, vmulq_f64(exponential_f64x2, sigmoid_f64x2)),
                            sigmoid_f64x2)));
    float64x2_t const silu_f64x2 = vbslq_f64(falling_u64x2, vdupq_n_f64(-0.0),
                                             vmulq_f64(scaled_gate_f64x2, sigmoid_f64x2));
    *up_gradient_f64x2 = vmulq_f64(scaled_gradient_f64x2, silu_f64x2);
    *gate_gradient_f64x2 = vmulq_f64(vmulq_f64(scaled_gradient_f64x2, vmulq_n_f64(up_f64x2, gate_scale)), slope_f64x2);
}

/** The SwiGLU gradients of four elements, like @c nk_each_swiglu_gradients_f32_serial_. In F32 when
 *  every |z| ≤ 16, |t| ≤ 2⁶⁰ and |up × gate scale| ≤ 2⁶⁰, each also ≥ 2⁻³² unless its input is
 *  zero, where no product leaves F32's range and σ multiplies last, else in F64, which non-finite
 *  inputs also take. */
NUMKONG_INLINE void nk_each_swiglu_gradients_f32x4_neon_(float32x4_t gate_f32x4, float32x4_t up_f32x4,
                                                         float32x4_t y_gradient_f32x4, nk_f32_t gate_scale,
                                                         nk_f32_t output_scale, float32x4_t *gate_gradient_f32x4,
                                                         float32x4_t *up_gradient_f32x4) {
    float32x4_t const one_f32x4 = vdupq_n_f32(1.0f);
    float32x4_t const scaled_gate_f32x4 = vmulq_n_f32(gate_f32x4, gate_scale);
    float32x4_t const scaled_gradient_f32x4 = vmulq_n_f32(y_gradient_f32x4, output_scale);
    float32x4_t const scaled_up_f32x4 = vmulq_n_f32(up_f32x4, gate_scale);
    float32x4_t const range_f32x4 = vdupq_n_f32(0x1p60f), floor_f32x4 = vdupq_n_f32(0x1p-32f);
    // Each factor stays at or above 2⁻³² unless its input is zero, so no product underflows early
    uint32x4_t const lifted_u32x4 = vandq_u32(
        vorrq_u32(vcageq_f32(scaled_gate_f32x4, floor_f32x4), vceqzq_f32(gate_f32x4)),
        vandq_u32(vorrq_u32(vcageq_f32(scaled_gradient_f32x4, floor_f32x4), vceqzq_f32(y_gradient_f32x4)),
                  vorrq_u32(vcageq_f32(scaled_up_f32x4, floor_f32x4), vceqzq_f32(up_f32x4))));
    uint32x4_t const narrow_u32x4 = vandq_u32(
        lifted_u32x4,
        vandq_u32(vcaleq_f32(scaled_gate_f32x4, vdupq_n_f32(16.0f)),
                  vandq_u32(vcaleq_f32(scaled_gradient_f32x4, range_f32x4), vcaleq_f32(scaled_up_f32x4, range_f32x4))));
    if (vminvq_u32(narrow_u32x4)) {
        float32x4_t const exponential_f32x4 = nk_exp2_f32x4_neon_(vmulq_n_f32(scaled_gate_f32x4, -NUMKONG_F32_LOG2E_));
        float32x4_t const sigmoid_f32x4 = vdivq_f32(one_f32x4, vaddq_f32(one_f32x4, exponential_f32x4));
        float32x4_t const slope_f32x4 = vfmaq_f32(one_f32x4, scaled_gate_f32x4,
                                                  vmulq_f32(exponential_f32x4, sigmoid_f32x4));
        *up_gradient_f32x4 = vmulq_f32(vmulq_f32(scaled_gradient_f32x4, scaled_gate_f32x4), sigmoid_f32x4);
        *gate_gradient_f32x4 = vmulq_f32(vmulq_f32(vmulq_f32(scaled_gradient_f32x4, scaled_up_f32x4), slope_f32x4),
                                         sigmoid_f32x4);
        return;
    }
    float64x2_t gate_gradient_f64x2[2], up_gradient_f64x2[2];
    nk_each_swiglu_gradients_f64x2_neon_(vcvt_f64_f32(vget_low_f32(gate_f32x4)), vcvt_f64_f32(vget_low_f32(up_f32x4)),
                                         vcvt_f64_f32(vget_low_f32(y_gradient_f32x4)), gate_scale, output_scale,
                                         &gate_gradient_f64x2[0], &up_gradient_f64x2[0]);
    nk_each_swiglu_gradients_f64x2_neon_(vcvt_high_f64_f32(gate_f32x4), vcvt_high_f64_f32(up_f32x4),
                                         vcvt_high_f64_f32(y_gradient_f32x4), gate_scale, output_scale,
                                         &gate_gradient_f64x2[1], &up_gradient_f64x2[1]);
    *gate_gradient_f32x4 = vcvt_high_f32_f64(vcvt_f32_f64(gate_gradient_f64x2[0]), gate_gradient_f64x2[1]);
    *up_gradient_f32x4 = vcvt_high_f32_f64(vcvt_f32_f64(up_gradient_f64x2[0]), up_gradient_f64x2[1]);
}

/** Sums the squares of @p columns F32 values and their products with γ ⊙ dy in F64 lanes, from
 *  γ ⊙ dy formed in F32, and finds the finite largest |dy| and the largest and the smallest
 *  |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_f32_neon_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                                nk_f32_t const *y_gradient, nk_size_t columns,
                                                                nk_f64_t *sum_squares, nk_f64_t *sum_products,
                                                                nk_f32_t *largest_gradient, nk_f32_t *largest_gained,
                                                                nk_f32_t *smallest_gained) {
    float64x2_t squares_low_f64x2 = vdupq_n_f64(0), squares_high_f64x2 = vdupq_n_f64(0);
    float64x2_t products_low_f64x2 = vdupq_n_f64(0), products_high_f64x2 = vdupq_n_f64(0);
    float32x4_t largest_gradient_f32x4 = vdupq_n_f32(0), largest_gained_f32x4 = vdupq_n_f32(0);
    float32x4_t smallest_gained_f32x4 = vdupq_n_f32(NUMKONG_F32_INF);
    for (nk_size_t column = 0; column < columns; column += 4) {
        nk_size_t const tail = columns - column;
        float32x4_t const x_f32x4 = nk_each_load_f32x4_neon_(x + column, tail);
        float32x4_t const y_gradient_f32x4 = nk_each_load_f32x4_neon_(y_gradient + column, tail);
        float32x4_t const gained_f32x4 =
            gamma ? vmulq_f32(y_gradient_f32x4, nk_each_load_f32x4_neon_(gamma + column, tail)) : y_gradient_f32x4;
        float64x2_t const x_low_f64x2 = vcvt_f64_f32(vget_low_f32(x_f32x4)), x_high_f64x2 = vcvt_high_f64_f32(x_f32x4);
        squares_low_f64x2 = vfmaq_f64(squares_low_f64x2, x_low_f64x2, x_low_f64x2);
        squares_high_f64x2 = vfmaq_f64(squares_high_f64x2, x_high_f64x2, x_high_f64x2);
        products_low_f64x2 = vfmaq_f64(products_low_f64x2, vcvt_f64_f32(vget_low_f32(gained_f32x4)), x_low_f64x2);
        products_high_f64x2 = vfmaq_f64(products_high_f64x2, vcvt_high_f64_f32(gained_f32x4), x_high_f64x2);
        largest_gradient_f32x4 = vmaxq_f32(
            largest_gradient_f32x4, vbslq_f32(vcltq_f32(vabsq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF)),
                                              vabsq_f32(y_gradient_f32x4), vdupq_n_f32(0)));
        largest_gained_f32x4 = vmaxq_f32(largest_gained_f32x4, vabsq_f32(gained_f32x4));
        smallest_gained_f32x4 = vminq_f32(
            smallest_gained_f32x4,
            vbslq_f32(vceqzq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF), vabsq_f32(gained_f32x4)));
    }
    *sum_squares = vaddvq_f64(vaddq_f64(squares_low_f64x2, squares_high_f64x2));
    *sum_products = vaddvq_f64(vaddq_f64(products_low_f64x2, products_high_f64x2));
    *largest_gradient = vmaxvq_f32(largest_gradient_f32x4);
    *largest_gained = vmaxvq_f32(largest_gained_f32x4);
    *smallest_gained = vminvq_f32(smallest_gained_f32x4);
}

/** Sums the squares of @p columns F32 values and their products with γ ⊙ dy in F64 lanes, with
 *  γ ⊙ dy formed in F64 too, for the vectors whose F32 products left F32's range. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_moments_neon_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                                 nk_f32_t const *y_gradient, nk_size_t columns,
                                                                 nk_f64_t *sum_squares, nk_f64_t *sum_products) {
    float64x2_t squares_low_f64x2 = vdupq_n_f64(0), squares_high_f64x2 = vdupq_n_f64(0);
    float64x2_t products_low_f64x2 = vdupq_n_f64(0), products_high_f64x2 = vdupq_n_f64(0);
    for (nk_size_t column = 0; column < columns; column += 4) {
        nk_size_t const tail = columns - column;
        float32x4_t const x_f32x4 = nk_each_load_f32x4_neon_(x + column, tail);
        float32x4_t const y_gradient_f32x4 = nk_each_load_f32x4_neon_(y_gradient + column, tail);
        float64x2_t gained_low_f64x2 = vcvt_f64_f32(vget_low_f32(y_gradient_f32x4)),
                    gained_high_f64x2 = vcvt_high_f64_f32(y_gradient_f32x4);
        if (gamma) {
            float32x4_t const gain_f32x4 = nk_each_load_f32x4_neon_(gamma + column, tail);
            gained_low_f64x2 = vmulq_f64(gained_low_f64x2, vcvt_f64_f32(vget_low_f32(gain_f32x4)));
            gained_high_f64x2 = vmulq_f64(gained_high_f64x2, vcvt_high_f64_f32(gain_f32x4));
        }
        float64x2_t const x_low_f64x2 = vcvt_f64_f32(vget_low_f32(x_f32x4)), x_high_f64x2 = vcvt_high_f64_f32(x_f32x4);
        squares_low_f64x2 = vfmaq_f64(squares_low_f64x2, x_low_f64x2, x_low_f64x2);
        squares_high_f64x2 = vfmaq_f64(squares_high_f64x2, x_high_f64x2, x_high_f64x2);
        products_low_f64x2 = vfmaq_f64(products_low_f64x2, gained_low_f64x2, x_low_f64x2);
        products_high_f64x2 = vfmaq_f64(products_high_f64x2, gained_high_f64x2, x_high_f64x2);
    }
    *sum_squares = vaddvq_f64(vaddq_f64(squares_low_f64x2, squares_high_f64x2));
    *sum_products = vaddvq_f64(vaddq_f64(products_low_f64x2, products_high_f64x2));
}

/** Sums the squares of @p columns F16 values and their products with γ ⊙ dy in F32, over 64-column
 *  chunks like the forward's sum of squares, and finds the finite largest |dy| and the largest and
 *  smallest |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_f16_neon_(nk_f16_t const *x, nk_f32_t const *gamma,
                                                                nk_f32_t const *y_gradient, nk_size_t columns,
                                                                nk_f32_t *sum_squares, nk_f32_t *sum_products,
                                                                nk_f32_t *largest_gradient, nk_f32_t *largest_gained,
                                                                nk_f32_t *smallest_gained) {
    float32x4_t squares_f32x4 = vdupq_n_f32(0), products_f32x4 = vdupq_n_f32(0);
    float32x4_t largest_gradient_f32x4 = vdupq_n_f32(0), largest_gained_f32x4 = vdupq_n_f32(0);
    float32x4_t smallest_gained_f32x4 = vdupq_n_f32(NUMKONG_F32_INF);
    nk_size_t column = 0;
    for (; column + 64 <= columns; column += 64) {
        float32x4_t chunk_squares_f32x4[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
        float32x4_t chunk_products_f32x4[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
        for (nk_size_t offset = column; offset != column + 64; offset += 8) {
            uint16x8_t const x_u16x8 = vld1q_u16((nk_u16_t const *)(x + offset));
            float32x4_t const x_f32x4[2] = {vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(x_u16x8))),
                                            vcvt_high_f32_f16(vreinterpretq_f16_u16(x_u16x8))};
            for (nk_size_t half = 0; half != 2; ++half) {
                float32x4_t const y_gradient_f32x4 = vld1q_f32(y_gradient + offset + half * 4);
                float32x4_t const gained_f32x4 = gamma
                                                     ? vmulq_f32(y_gradient_f32x4, vld1q_f32(gamma + offset + half * 4))
                                                     : y_gradient_f32x4;
                chunk_squares_f32x4[half] = vfmaq_f32(chunk_squares_f32x4[half], x_f32x4[half], x_f32x4[half]);
                chunk_products_f32x4[half] = vfmaq_f32(chunk_products_f32x4[half], gained_f32x4, x_f32x4[half]);
                largest_gradient_f32x4 = vmaxq_f32(
                    largest_gradient_f32x4,
                    vbslq_f32(vcltq_f32(vabsq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF)),
                              vabsq_f32(y_gradient_f32x4), vdupq_n_f32(0)));
                largest_gained_f32x4 = vmaxq_f32(largest_gained_f32x4, vabsq_f32(gained_f32x4));
                smallest_gained_f32x4 = vminq_f32(
                    smallest_gained_f32x4,
                    vbslq_f32(vceqzq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF), vabsq_f32(gained_f32x4)));
            }
        }
        squares_f32x4 = vaddq_f32(squares_f32x4, vaddq_f32(chunk_squares_f32x4[0], chunk_squares_f32x4[1]));
        products_f32x4 = vaddq_f32(products_f32x4, vaddq_f32(chunk_products_f32x4[0], chunk_products_f32x4[1]));
    }
    float32x4_t tail_squares_f32x4 = vdupq_n_f32(0), tail_products_f32x4 = vdupq_n_f32(0);
    for (; column < columns; column += 4) {
        nk_size_t const tail = columns - column;
        float32x4_t const x_f32x4 = nk_each_load_f16x4_to_f32x4_neon_(x + column, tail);
        float32x4_t const y_gradient_f32x4 = nk_each_load_f32x4_neon_(y_gradient + column, tail);
        float32x4_t const gained_f32x4 =
            gamma ? vmulq_f32(y_gradient_f32x4, nk_each_load_f32x4_neon_(gamma + column, tail)) : y_gradient_f32x4;
        tail_squares_f32x4 = vfmaq_f32(tail_squares_f32x4, x_f32x4, x_f32x4);
        tail_products_f32x4 = vfmaq_f32(tail_products_f32x4, gained_f32x4, x_f32x4);
        largest_gradient_f32x4 = vmaxq_f32(
            largest_gradient_f32x4, vbslq_f32(vcltq_f32(vabsq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF)),
                                              vabsq_f32(y_gradient_f32x4), vdupq_n_f32(0)));
        largest_gained_f32x4 = vmaxq_f32(largest_gained_f32x4, vabsq_f32(gained_f32x4));
        smallest_gained_f32x4 = vminq_f32(
            smallest_gained_f32x4,
            vbslq_f32(vceqzq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF), vabsq_f32(gained_f32x4)));
    }
    *sum_squares = vaddvq_f32(vaddq_f32(squares_f32x4, tail_squares_f32x4));
    *sum_products = vaddvq_f32(vaddq_f32(products_f32x4, tail_products_f32x4));
    *largest_gradient = vmaxvq_f32(largest_gradient_f32x4);
    *largest_gained = vmaxvq_f32(largest_gained_f32x4);
    *smallest_gained = vminvq_f32(smallest_gained_f32x4);
}

/** Sums the squares of @p columns BF16 values and their products with γ ⊙ dy in F32, over 64-column
 *  chunks like the forward's sum of squares, and finds the finite largest |dy| and the largest and
 *  smallest |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_bf16_neon_(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                                 nk_f32_t const *y_gradient, nk_size_t columns,
                                                                 nk_f32_t *sum_squares, nk_f32_t *sum_products,
                                                                 nk_f32_t *largest_gradient, nk_f32_t *largest_gained,
                                                                 nk_f32_t *smallest_gained) {
    float32x4_t squares_f32x4 = vdupq_n_f32(0), products_f32x4 = vdupq_n_f32(0);
    float32x4_t largest_gradient_f32x4 = vdupq_n_f32(0), largest_gained_f32x4 = vdupq_n_f32(0);
    float32x4_t smallest_gained_f32x4 = vdupq_n_f32(NUMKONG_F32_INF);
    nk_size_t column = 0;
    for (; column + 64 <= columns; column += 64) {
        float32x4_t chunk_squares_f32x4[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
        float32x4_t chunk_products_f32x4[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
        for (nk_size_t offset = column; offset != column + 64; offset += 8) {
            uint16x8_t const x_u16x8 = vld1q_u16((nk_u16_t const *)(x + offset));
            float32x4_t const x_f32x4[2] = {nk_bf16x4_to_f32x4_neon_(vget_low_u16(x_u16x8)),
                                            nk_bf16x4_to_f32x4_neon_(vget_high_u16(x_u16x8))};
            for (nk_size_t half = 0; half != 2; ++half) {
                float32x4_t const y_gradient_f32x4 = vld1q_f32(y_gradient + offset + half * 4);
                float32x4_t const gained_f32x4 = gamma
                                                     ? vmulq_f32(y_gradient_f32x4, vld1q_f32(gamma + offset + half * 4))
                                                     : y_gradient_f32x4;
                chunk_squares_f32x4[half] = vfmaq_f32(chunk_squares_f32x4[half], x_f32x4[half], x_f32x4[half]);
                chunk_products_f32x4[half] = vfmaq_f32(chunk_products_f32x4[half], gained_f32x4, x_f32x4[half]);
                largest_gradient_f32x4 = vmaxq_f32(
                    largest_gradient_f32x4,
                    vbslq_f32(vcltq_f32(vabsq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF)),
                              vabsq_f32(y_gradient_f32x4), vdupq_n_f32(0)));
                largest_gained_f32x4 = vmaxq_f32(largest_gained_f32x4, vabsq_f32(gained_f32x4));
                smallest_gained_f32x4 = vminq_f32(
                    smallest_gained_f32x4,
                    vbslq_f32(vceqzq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF), vabsq_f32(gained_f32x4)));
            }
        }
        squares_f32x4 = vaddq_f32(squares_f32x4, vaddq_f32(chunk_squares_f32x4[0], chunk_squares_f32x4[1]));
        products_f32x4 = vaddq_f32(products_f32x4, vaddq_f32(chunk_products_f32x4[0], chunk_products_f32x4[1]));
    }
    float32x4_t tail_squares_f32x4 = vdupq_n_f32(0), tail_products_f32x4 = vdupq_n_f32(0);
    for (; column < columns; column += 4) {
        nk_size_t const tail = columns - column;
        float32x4_t const x_f32x4 = nk_each_load_bf16x4_to_f32x4_neon_(x + column, tail);
        float32x4_t const y_gradient_f32x4 = nk_each_load_f32x4_neon_(y_gradient + column, tail);
        float32x4_t const gained_f32x4 =
            gamma ? vmulq_f32(y_gradient_f32x4, nk_each_load_f32x4_neon_(gamma + column, tail)) : y_gradient_f32x4;
        tail_squares_f32x4 = vfmaq_f32(tail_squares_f32x4, x_f32x4, x_f32x4);
        tail_products_f32x4 = vfmaq_f32(tail_products_f32x4, gained_f32x4, x_f32x4);
        largest_gradient_f32x4 = vmaxq_f32(
            largest_gradient_f32x4, vbslq_f32(vcltq_f32(vabsq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF)),
                                              vabsq_f32(y_gradient_f32x4), vdupq_n_f32(0)));
        largest_gained_f32x4 = vmaxq_f32(largest_gained_f32x4, vabsq_f32(gained_f32x4));
        smallest_gained_f32x4 = vminq_f32(
            smallest_gained_f32x4,
            vbslq_f32(vceqzq_f32(y_gradient_f32x4), vdupq_n_f32(NUMKONG_F32_INF), vabsq_f32(gained_f32x4)));
    }
    *sum_squares = vaddvq_f32(vaddq_f32(squares_f32x4, tail_squares_f32x4));
    *sum_products = vaddvq_f32(vaddq_f32(products_f32x4, tail_products_f32x4));
    *largest_gradient = vmaxvq_f32(largest_gradient_f32x4);
    *largest_gained = vmaxvq_f32(largest_gained_f32x4);
    *smallest_gained = vminvq_f32(smallest_gained_f32x4);
}

/** Multiplies @p count F32 values at @p values by @p factor, as the gain's base changes. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_scale_neon_(nk_f32_t *values, nk_size_t count, nk_f32_t factor) {
    float32x4_t const factor_f32x4 = vdupq_n_f32(factor);
    for (nk_size_t index = 0; index < count; index += 4)
        nk_each_store_f32x4_neon_(values + index,
                                  vmulq_f32(nk_each_load_f32x4_neon_(values + index, count - index), factor_f32x4),
                                  count - index);
}

/** RMSNorm gradients of @p columns F32 values in F64 lanes, for a vector the F32 pass would carry
 *  out of F32's range: dx = (γ × dy − x × s × c) × s, adding dy × x × s × @p gamma_scale to
 *  @p gamma_gradient, which holds the gain's gradient divided by a power of two. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_neon_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                         nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                         nk_f32_t *gamma_gradient, nk_size_t columns,
                                                         nk_f64_t inverse_rms, nk_f64_t correction,
                                                         nk_f64_t gamma_scale) {
    float64x2_t const inverse_rms_f64x2 = vdupq_n_f64(inverse_rms), correction_f64x2 = vdupq_n_f64(correction);
    float64x2_t const gamma_scale_f64x2 = vdupq_n_f64(gamma_scale);
    for (nk_size_t column = 0; column < columns; column += 4) {
        nk_size_t const tail = columns - column;
        float32x4_t const x_f32x4 = nk_each_load_f32x4_neon_(x + column, tail);
        float32x4_t const y_gradient_f32x4 = nk_each_load_f32x4_neon_(y_gradient + column, tail);
        float32x4_t const gain_f32x4 = gamma ? nk_each_load_f32x4_neon_(gamma + column, tail) : vdupq_n_f32(1.0f);
        float64x2_t const y_gradient_f64x2[2] = {vcvt_f64_f32(vget_low_f32(y_gradient_f32x4)),
                                                 vcvt_high_f64_f32(y_gradient_f32x4)};
        float64x2_t const normalized_f64x2[2] = {vmulq_f64(vcvt_f64_f32(vget_low_f32(x_f32x4)), inverse_rms_f64x2),
                                                 vmulq_f64(vcvt_high_f64_f32(x_f32x4), inverse_rms_f64x2)};
        float64x2_t const gained_f64x2[2] = {vmulq_f64(vcvt_f64_f32(vget_low_f32(gain_f32x4)), y_gradient_f64x2[0]),
                                             vmulq_f64(vcvt_high_f64_f32(gain_f32x4), y_gradient_f64x2[1])};
        float64x2_t const x_gradient_f64x2[2] = {
            vmulq_f64(vfmsq_f64(gained_f64x2[0], normalized_f64x2[0], correction_f64x2), inverse_rms_f64x2),
            vmulq_f64(vfmsq_f64(gained_f64x2[1], normalized_f64x2[1], correction_f64x2), inverse_rms_f64x2)};
        nk_each_store_f32x4_neon_(x_gradient + column,
                                  vcvt_high_f32_f64(vcvt_f32_f64(x_gradient_f64x2[0]), x_gradient_f64x2[1]), tail);
        if (!gamma_gradient) continue;
        float32x4_t const summed_f32x4 = nk_each_load_f32x4_neon_(gamma_gradient + column, tail);
        float64x2_t const summed_f64x2[2] = {
            vfmaq_f64(vcvt_f64_f32(vget_low_f32(summed_f32x4)), vmulq_f64(y_gradient_f64x2[0], gamma_scale_f64x2),
                      normalized_f64x2[0]),
            vfmaq_f64(vcvt_high_f64_f32(summed_f32x4), vmulq_f64(y_gradient_f64x2[1], gamma_scale_f64x2),
                      normalized_f64x2[1])};
        nk_each_store_f32x4_neon_(gamma_gradient + column,
                                  vcvt_high_f32_f64(vcvt_f32_f64(summed_f64x2[0]), summed_f64x2[1]), tail);
    }
}

/** RMSNorm gradients of one F32 vector in F64, from moments with γ ⊙ dy formed in F64. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_f32_neon_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                             nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                             nk_f32_t *gamma_gradient, nk_size_t columns,
                                                             nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f64_t sum_squares, sum_products;
    nk_each_rmsnorm_gradients_wide_moments_neon_(x, gamma, y_gradient, columns, &sum_squares, &sum_products);
    nk_f64_t const inverse_rms = nk_rsqrt_f64_neon_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_each_rmsnorm_gradients_wide_neon_(x, gamma, y_gradient, x_gradient, gamma_gradient, columns, inverse_rms,
                                         inverse_rms * sum_products / (nk_f64_t)columns, gamma_scale);
}

/** RMSNorm gradients of one F16 vector in F64, widening it 64 values at a time. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_f16_neon_(nk_f16_t const *x, nk_f32_t const *gamma,
                                                             nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                             nk_f32_t *gamma_gradient, nk_size_t columns,
                                                             nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f32_t widened[64];
    nk_f64_t sum_squares = 0, sum_products = 0;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 4)
            nk_each_store_f32x4_neon_(widened + column,
                                      nk_each_load_f16x4_to_f32x4_neon_(x + first + column, count - column), 4);
        nk_f64_t chunk_squares, chunk_products;
        nk_each_rmsnorm_gradients_wide_moments_neon_(widened, gamma ? gamma + first : gamma, y_gradient + first, count,
                                                     &chunk_squares, &chunk_products);
        sum_squares += chunk_squares, sum_products += chunk_products;
    }
    nk_f64_t const inverse_rms = nk_rsqrt_f64_neon_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 4)
            nk_each_store_f32x4_neon_(widened + column,
                                      nk_each_load_f16x4_to_f32x4_neon_(x + first + column, count - column), 4);
        nk_each_rmsnorm_gradients_wide_neon_(
            widened, gamma ? gamma + first : gamma, y_gradient + first, x_gradient + first,
            gamma_gradient ? gamma_gradient + first : gamma_gradient, count, inverse_rms, correction, gamma_scale);
    }
}

/** RMSNorm gradients of one BF16 vector in F64, widening it 64 values at a time. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_bf16_neon_(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t columns,
                                                              nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f32_t widened[64];
    nk_f64_t sum_squares = 0, sum_products = 0;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 4)
            nk_each_store_f32x4_neon_(widened + column,
                                      nk_each_load_bf16x4_to_f32x4_neon_(x + first + column, count - column), 4);
        nk_f64_t chunk_squares, chunk_products;
        nk_each_rmsnorm_gradients_wide_moments_neon_(widened, gamma ? gamma + first : gamma, y_gradient + first, count,
                                                     &chunk_squares, &chunk_products);
        sum_squares += chunk_squares, sum_products += chunk_products;
    }
    nk_f64_t const inverse_rms = nk_rsqrt_f64_neon_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 4)
            nk_each_store_f32x4_neon_(widened + column,
                                      nk_each_load_bf16x4_to_f32x4_neon_(x + first + column, count - column), 4);
        nk_each_rmsnorm_gradients_wide_neon_(
            widened, gamma ? gamma + first : gamma, y_gradient + first, x_gradient + first,
            gamma_gradient ? gamma_gradient + first : gamma_gradient, count, inverse_rms, correction, gamma_scale);
    }
}

/** RMSNorm gradients of up to 4 F32 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_f32_neon_(nk_f32_t const *const *x_vectors,
                                                              nk_f32_t const *const *y_gradient_vectors,
                                                              nk_f32_t *const *x_gradient_vectors, nk_size_t count,
                                                              nk_f32_t const *gamma, nk_f32_t *gamma_gradient,
                                                              nk_size_t columns, nk_f32_t epsilon,
                                                              nk_i32_t *gamma_base) {
    nk_f32_t inverse_rms[4], correction[4], largest_gradient[4];
    nk_f64_t wide_inverse_rms[4], wide_correction[4];
    int reusable[4];
    int flagged[4], narrow = *gamma_base == 0;
    for (nk_size_t vector = 0; vector != count; ++vector) {
        nk_f64_t sum_squares, sum_products;
        nk_f32_t largest_gained, smallest_gained;
        nk_each_rmsnorm_gradients_moments_f32_neon_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
                                                    &sum_squares, &sum_products, &largest_gradient[vector],
                                                    &largest_gained, &smallest_gained);
        wide_inverse_rms[vector] = nk_rsqrt_f64_neon_(sum_squares / (nk_f64_t)columns + epsilon);
        wide_correction[vector] = wide_inverse_rms[vector] * sum_products / (nk_f64_t)columns;
        inverse_rms[vector] = (nk_f32_t)wide_inverse_rms[vector];
        correction[vector] = (nk_f32_t)wide_correction[vector];
        // F64 sums of F32 products that stayed inside F32's range serve the F64 path as they are
        reusable[vector] = largest_gained <= 0x1p126f && smallest_gained >= 0x1p-126f;
        flagged[vector] = !nk_each_rmsnorm_gradients_narrow_serial_(inverse_rms[vector], correction[vector],
                                                                    largest_gained, smallest_gained, columns);
        narrow &= !flagged[vector] && !(gamma_gradient && nk_each_rmsnorm_gradients_rebase_serial_(
                                                              largest_gradient[vector], columns, *gamma_base));
    }
    for (nk_size_t vector = 0; !narrow && vector != count; ++vector) {
        nk_i32_t const raise = gamma_gradient ? nk_each_rmsnorm_gradients_rebase_serial_(largest_gradient[vector],
                                                                                         columns, *gamma_base)
                                              : 0;
        if (raise) nk_each_rmsnorm_gradients_scale_neon_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_f32_neon_(x_vectors + vector, y_gradient_vectors + vector,
                                                      x_gradient_vectors + vector, 1, gamma, gamma_gradient, columns,
                                                      epsilon, gamma_base);
        else if (reusable[vector])
            nk_each_rmsnorm_gradients_wide_neon_(
                x_vectors[vector], gamma, y_gradient_vectors[vector], x_gradient_vectors[vector], gamma_gradient,
                columns, wide_inverse_rms[vector], wide_correction[vector], nk_each_power_f32_serial_(-*gamma_base));
        else
            nk_each_rmsnorm_gradients_wide_f32_neon_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                     x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                     nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 4) {
        nk_size_t const tail = columns - column;
        float32x4_t const gain_f32x4 = gamma ? nk_each_load_f32x4_neon_(gamma + column, tail) : vdupq_n_f32(1.0f);
        float32x4_t gamma_gradient_f32x4 = gamma_gradient ? nk_each_load_f32x4_neon_(gamma_gradient + column, tail)
                                                          : vdupq_n_f32(0);
        for (nk_size_t vector = 0; vector != count; ++vector) {
            float32x4_t const y_gradient_f32x4 = nk_each_load_f32x4_neon_(y_gradient_vectors[vector] + column, tail);
            float32x4_t const inverse_rms_f32x4 = vdupq_n_f32(inverse_rms[vector]);
            float32x4_t const normalized_f32x4 = vmulq_f32(nk_each_load_f32x4_neon_(x_vectors[vector] + column, tail),
                                                           inverse_rms_f32x4);
            float32x4_t const x_gradient_f32x4 = vmulq_f32(
                vfmsq_f32(vmulq_f32(y_gradient_f32x4, gain_f32x4), normalized_f32x4, vdupq_n_f32(correction[vector])),
                inverse_rms_f32x4);
            nk_each_store_f32x4_neon_(x_gradient_vectors[vector] + column, x_gradient_f32x4, tail);
            gamma_gradient_f32x4 = vfmaq_f32(gamma_gradient_f32x4, y_gradient_f32x4, normalized_f32x4);
        }
        if (gamma_gradient) nk_each_store_f32x4_neon_(gamma_gradient + column, gamma_gradient_f32x4, tail);
    }
}

/** RMSNorm gradients of up to 4 F16 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_f16_neon_(nk_f16_t const *const *x_vectors,
                                                              nk_f32_t const *const *y_gradient_vectors,
                                                              nk_f32_t *const *x_gradient_vectors, nk_size_t count,
                                                              nk_f32_t const *gamma, nk_f32_t *gamma_gradient,
                                                              nk_size_t columns, nk_f32_t epsilon,
                                                              nk_i32_t *gamma_base) {
    nk_f32_t inverse_rms[4], correction[4], largest_gradient[4];
    int flagged[4], narrow = *gamma_base == 0;
    for (nk_size_t vector = 0; vector != count; ++vector) {
        nk_f32_t sum_squares, sum_products, largest_gained, smallest_gained;
        nk_each_rmsnorm_gradients_moments_f16_neon_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
                                                    &sum_squares, &sum_products, &largest_gradient[vector],
                                                    &largest_gained, &smallest_gained);
        inverse_rms[vector] = nk_rsqrt_f32_neon_(sum_squares / (nk_f32_t)columns + epsilon);
        correction[vector] = inverse_rms[vector] * sum_products / (nk_f32_t)columns;
        // A sum of squares this small has dropped the squares that rounded away below F32's range
        flagged[vector] = !nk_each_rmsnorm_gradients_narrow_serial_(inverse_rms[vector], correction[vector],
                                                                    largest_gained, smallest_gained, columns) ||
                          sum_squares < 0x1p-100f;
        narrow &= !flagged[vector] && !(gamma_gradient && nk_each_rmsnorm_gradients_rebase_serial_(
                                                              largest_gradient[vector], columns, *gamma_base));
    }
    for (nk_size_t vector = 0; !narrow && vector != count; ++vector) {
        nk_i32_t const raise = gamma_gradient ? nk_each_rmsnorm_gradients_rebase_serial_(largest_gradient[vector],
                                                                                         columns, *gamma_base)
                                              : 0;
        if (raise) nk_each_rmsnorm_gradients_scale_neon_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_f16_neon_(x_vectors + vector, y_gradient_vectors + vector,
                                                      x_gradient_vectors + vector, 1, gamma, gamma_gradient, columns,
                                                      epsilon, gamma_base);
        else
            nk_each_rmsnorm_gradients_wide_f16_neon_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                     x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                     nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 4) {
        nk_size_t const tail = columns - column;
        float32x4_t const gain_f32x4 = gamma ? nk_each_load_f32x4_neon_(gamma + column, tail) : vdupq_n_f32(1.0f);
        float32x4_t gamma_gradient_f32x4 = gamma_gradient ? nk_each_load_f32x4_neon_(gamma_gradient + column, tail)
                                                          : vdupq_n_f32(0);
        for (nk_size_t vector = 0; vector != count; ++vector) {
            float32x4_t const y_gradient_f32x4 = nk_each_load_f32x4_neon_(y_gradient_vectors[vector] + column, tail);
            float32x4_t const inverse_rms_f32x4 = vdupq_n_f32(inverse_rms[vector]);
            float32x4_t const normalized_f32x4 = vmulq_f32(
                nk_each_load_f16x4_to_f32x4_neon_(x_vectors[vector] + column, tail), inverse_rms_f32x4);
            float32x4_t const x_gradient_f32x4 = vmulq_f32(
                vfmsq_f32(vmulq_f32(y_gradient_f32x4, gain_f32x4), normalized_f32x4, vdupq_n_f32(correction[vector])),
                inverse_rms_f32x4);
            nk_each_store_f32x4_neon_(x_gradient_vectors[vector] + column, x_gradient_f32x4, tail);
            gamma_gradient_f32x4 = vfmaq_f32(gamma_gradient_f32x4, y_gradient_f32x4, normalized_f32x4);
        }
        if (gamma_gradient) nk_each_store_f32x4_neon_(gamma_gradient + column, gamma_gradient_f32x4, tail);
    }
}

/** RMSNorm gradients of up to 4 BF16 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_bf16_neon_(nk_bf16_t const *const *x_vectors,
                                                               nk_f32_t const *const *y_gradient_vectors,
                                                               nk_f32_t *const *x_gradient_vectors, nk_size_t count,
                                                               nk_f32_t const *gamma, nk_f32_t *gamma_gradient,
                                                               nk_size_t columns, nk_f32_t epsilon,
                                                               nk_i32_t *gamma_base) {
    nk_f32_t inverse_rms[4], correction[4], largest_gradient[4];
    int flagged[4], narrow = *gamma_base == 0;
    for (nk_size_t vector = 0; vector != count; ++vector) {
        nk_f32_t sum_squares, sum_products, largest_gained, smallest_gained;
        nk_each_rmsnorm_gradients_moments_bf16_neon_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
                                                     &sum_squares, &sum_products, &largest_gradient[vector],
                                                     &largest_gained, &smallest_gained);
        inverse_rms[vector] = nk_rsqrt_f32_neon_(sum_squares / (nk_f32_t)columns + epsilon);
        correction[vector] = inverse_rms[vector] * sum_products / (nk_f32_t)columns;
        // A sum of squares this small has dropped the squares that rounded away below F32's range
        flagged[vector] = !nk_each_rmsnorm_gradients_narrow_serial_(inverse_rms[vector], correction[vector],
                                                                    largest_gained, smallest_gained, columns) ||
                          sum_squares < 0x1p-100f;
        narrow &= !flagged[vector] && !(gamma_gradient && nk_each_rmsnorm_gradients_rebase_serial_(
                                                              largest_gradient[vector], columns, *gamma_base));
    }
    for (nk_size_t vector = 0; !narrow && vector != count; ++vector) {
        nk_i32_t const raise = gamma_gradient ? nk_each_rmsnorm_gradients_rebase_serial_(largest_gradient[vector],
                                                                                         columns, *gamma_base)
                                              : 0;
        if (raise) nk_each_rmsnorm_gradients_scale_neon_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_bf16_neon_(x_vectors + vector, y_gradient_vectors + vector,
                                                       x_gradient_vectors + vector, 1, gamma, gamma_gradient, columns,
                                                       epsilon, gamma_base);
        else
            nk_each_rmsnorm_gradients_wide_bf16_neon_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                      x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                      nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 4) {
        nk_size_t const tail = columns - column;
        float32x4_t const gain_f32x4 = gamma ? nk_each_load_f32x4_neon_(gamma + column, tail) : vdupq_n_f32(1.0f);
        float32x4_t gamma_gradient_f32x4 = gamma_gradient ? nk_each_load_f32x4_neon_(gamma_gradient + column, tail)
                                                          : vdupq_n_f32(0);
        for (nk_size_t vector = 0; vector != count; ++vector) {
            float32x4_t const y_gradient_f32x4 = nk_each_load_f32x4_neon_(y_gradient_vectors[vector] + column, tail);
            float32x4_t const inverse_rms_f32x4 = vdupq_n_f32(inverse_rms[vector]);
            float32x4_t const normalized_f32x4 = vmulq_f32(
                nk_each_load_bf16x4_to_f32x4_neon_(x_vectors[vector] + column, tail), inverse_rms_f32x4);
            float32x4_t const x_gradient_f32x4 = vmulq_f32(
                vfmsq_f32(vmulq_f32(y_gradient_f32x4, gain_f32x4), normalized_f32x4, vdupq_n_f32(correction[vector])),
                inverse_rms_f32x4);
            nk_each_store_f32x4_neon_(x_gradient_vectors[vector] + column, x_gradient_f32x4, tail);
            gamma_gradient_f32x4 = vfmaq_f32(gamma_gradient_f32x4, y_gradient_f32x4, normalized_f32x4);
        }
        if (gamma_gradient) nk_each_store_f32x4_neon_(gamma_gradient + column, gamma_gradient_f32x4, tail);
    }
}

/** Folds @p count of at most 256 F32 logits into 16 lanes of running maxima and of the sums of
 *  exponentials relative to them, rescaling each sum once. */
NUMKONG_INLINE void nk_each_crossentropy_chunk_f32_neon_(nk_f32_t const *logits, nk_size_t count,
                                                         float32x4_t *maxima_f32x4, float32x4_t *sums_f32x4) {
    float32x4_t const log2e_f32x4 = vdupq_n_f32(NUMKONG_F32_LOG2E_);
    float32x4_t chunk_maxima_f32x4[4] = {maxima_f32x4[0], maxima_f32x4[1], maxima_f32x4[2], maxima_f32x4[3]};
    nk_size_t column = 0;
    for (; column + 16 <= count; column += 16)
        for (nk_size_t lanes = 0; lanes != 4; ++lanes)
            chunk_maxima_f32x4[lanes] = vmaxq_f32(chunk_maxima_f32x4[lanes], vld1q_f32(logits + column + lanes * 4));
    for (; column < count; column += 4)
        chunk_maxima_f32x4[0] = vmaxq_f32(
            chunk_maxima_f32x4[0],
            nk_each_logits_tail_f32x4_neon_(nk_each_load_f32x4_neon_(logits + column, count - column), count - column));
    float32x4_t shifts_f32x4[4];
    for (nk_size_t lanes = 0; lanes != 4; ++lanes) {
        uint32x4_t const empty_u32x4 = vceqq_f32(chunk_maxima_f32x4[lanes], vdupq_n_f32(-NUMKONG_F32_INF));
        shifts_f32x4[lanes] = vbslq_f32(empty_u32x4, vdupq_n_f32(0), chunk_maxima_f32x4[lanes]);
        sums_f32x4[lanes] = vmulq_f32(
            sums_f32x4[lanes],
            nk_exp2_f32x4_neon_(vmulq_f32(vsubq_f32(maxima_f32x4[lanes], shifts_f32x4[lanes]), log2e_f32x4)));
        maxima_f32x4[lanes] = chunk_maxima_f32x4[lanes];
    }
    for (column = 0; column + 16 <= count; column += 16)
        for (nk_size_t lanes = 0; lanes != 4; ++lanes)
            sums_f32x4[lanes] = vaddq_f32(
                sums_f32x4[lanes],
                nk_exp2_f32x4_neon_(
                    vmulq_f32(vsubq_f32(vld1q_f32(logits + column + lanes * 4), shifts_f32x4[lanes]), log2e_f32x4)));
    for (; column < count; column += 4)
        sums_f32x4[0] = vaddq_f32(
            sums_f32x4[0], nk_exp2_f32x4_neon_(vmulq_f32(
                               vsubq_f32(nk_each_logits_tail_f32x4_neon_(
                                             nk_each_load_f32x4_neon_(logits + column, count - column), count - column),
                                         shifts_f32x4[0]),
                               log2e_f32x4)));
}

/** Folds @p count of at most 256 BF16 logits into 16 lanes of running maxima and of the sums of
 *  exponentials relative to them, rescaling each sum once. */
NUMKONG_INLINE void nk_each_crossentropy_chunk_bf16_neon_(nk_bf16_t const *logits, nk_size_t count,
                                                          float32x4_t *maxima_f32x4, float32x4_t *sums_f32x4) {
    float32x4_t const log2e_f32x4 = vdupq_n_f32(NUMKONG_F32_LOG2E_);
    float32x4_t chunk_maxima_f32x4[4] = {maxima_f32x4[0], maxima_f32x4[1], maxima_f32x4[2], maxima_f32x4[3]};
    nk_size_t column = 0;
    for (; column + 16 <= count; column += 16)
        for (nk_size_t lanes = 0; lanes != 4; ++lanes)
            chunk_maxima_f32x4[lanes] = vmaxq_f32(
                chunk_maxima_f32x4[lanes],
                nk_bf16x4_to_f32x4_neon_(vld1_u16((nk_u16_t const *)(logits + column + lanes * 4))));
    for (; column < count; column += 4)
        chunk_maxima_f32x4[0] = vmaxq_f32(
            chunk_maxima_f32x4[0],
            nk_each_logits_tail_f32x4_neon_(nk_each_load_bf16x4_to_f32x4_neon_(logits + column, count - column),
                                            count - column));
    float32x4_t shifts_f32x4[4];
    for (nk_size_t lanes = 0; lanes != 4; ++lanes) {
        uint32x4_t const empty_u32x4 = vceqq_f32(chunk_maxima_f32x4[lanes], vdupq_n_f32(-NUMKONG_F32_INF));
        shifts_f32x4[lanes] = vbslq_f32(empty_u32x4, vdupq_n_f32(0), chunk_maxima_f32x4[lanes]);
        sums_f32x4[lanes] = vmulq_f32(
            sums_f32x4[lanes],
            nk_exp2_f32x4_neon_(vmulq_f32(vsubq_f32(maxima_f32x4[lanes], shifts_f32x4[lanes]), log2e_f32x4)));
        maxima_f32x4[lanes] = chunk_maxima_f32x4[lanes];
    }
    for (column = 0; column + 16 <= count; column += 16)
        for (nk_size_t lanes = 0; lanes != 4; ++lanes)
            sums_f32x4[lanes] = vaddq_f32(
                sums_f32x4[lanes],
                nk_exp2_f32x4_neon_(vmulq_f32(
                    vsubq_f32(nk_bf16x4_to_f32x4_neon_(vld1_u16((nk_u16_t const *)(logits + column + lanes * 4))),
                              shifts_f32x4[lanes]),
                    log2e_f32x4)));
    for (; column < count; column += 4)
        sums_f32x4[0] = vaddq_f32(
            sums_f32x4[0],
            nk_exp2_f32x4_neon_(vmulq_f32(
                vsubq_f32(nk_each_logits_tail_f32x4_neon_(
                              nk_each_load_bf16x4_to_f32x4_neon_(logits + column, count - column), count - column),
                          shifts_f32x4[0]),
                log2e_f32x4)));
}

#if NUMKONG_TARGET_NEON
NUMKONG_API nk_status_t nk_each_sum_f32_neon(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_f32_neon_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32_neon(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_scale_f32_neon_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32_neon(        //
    nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);

    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_f32_neon_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        if (beta_val == 0) { nk_scale_f32_neon_(a, n, alpha_val, 0, result); }
        else { nk_scale_f32_neon_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }

    // The general case.
    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t a_f32x4 = vld1q_f32(a + i);
        float32x4_t b_f32x4 = vld1q_f32(b + i);
        float32x4_t a_scaled_f32x4 = vmulq_n_f32(a_f32x4, alpha_val);
        float32x4_t result_f32x4 = vfmaq_n_f32(a_scaled_f32x4, b_f32x4, beta_val);
        vst1q_f32(result + i, result_f32x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val * b[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32_neon(                //
    nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t a_f32x4 = vld1q_f32(a + i);
        float32x4_t b_f32x4 = vld1q_f32(b + i);
        float32x4_t c_f32x4 = vld1q_f32(c + i);
        float32x4_t ab_f32x4 = vmulq_f32(a_f32x4, b_f32x4);
        float32x4_t ab_scaled_f32x4 = vmulq_n_f32(ab_f32x4, alpha_val);
        float32x4_t result_f32x4 = vfmaq_n_f32(ab_scaled_f32x4, c_f32x4, beta_val);
        vst1q_f32(result + i, result_f32x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] * b[i] + beta_val * c[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i16_neon(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        int16x8_t a_i16x8 = vld1q_s16(a + i);
        int16x8_t b_i16x8 = vld1q_s16(b + i);
        int16x8_t sum_i16x8 = vqaddq_s16(a_i16x8, b_i16x8);
        vst1q_s16(result + i, sum_i16x8);
    }

    // The tail:
    for (; i < n; ++i) result[i] = nk_saturating_add_i16_serial_(a[i], b[i]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i16_neon(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32_t alpha_f32 = *alpha;
    float32_t beta_f32 = *beta;
    float32x4_t alpha_f32x4 = vdupq_n_f32(alpha_f32);
    float32x4_t beta_f32x4 = vdupq_n_f32(beta_f32);
    float32x4_t min_f32x4 = vdupq_n_f32(-32768.0f);
    float32x4_t max_f32x4 = vdupq_n_f32(32767.0f);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1_s16(result + i, nk_scale_i16x4_neon_(vld1_s16(a + i), alpha_f32x4, beta_f32x4, min_f32x4, max_f32x4));

    // The tail:
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b16x4_serial_(a + i, &a_vec, n - i);
        result_vec.i16x4 = nk_scale_i16x4_neon_(a_vec.i16x4, alpha_f32x4, beta_f32x4, min_f32x4, max_f32x4);
        nk_partial_store_b16x4_serial_(result + i, &result_vec, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i16_neon(                //
    nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32_t alpha_f32 = *alpha;
    float32_t beta_f32 = *beta;
    float32x4_t min_f32x4 = vdupq_n_f32(-32768.0f);
    float32x4_t max_f32x4 = vdupq_n_f32(32767.0f);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1_s16(result + i, nk_fma_i16x4_neon_(vld1_s16(a + i), vld1_s16(b + i), vld1_s16(c + i), alpha_f32, beta_f32,
                                                min_f32x4, max_f32x4));

    // The tail:
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b16x4_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b16x4_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b16x4_serial_(c + i, &c_vec, n - i);
        result_vec.i16x4 = nk_fma_i16x4_neon_(a_vec.i16x4, b_vec.i16x4, c_vec.i16x4, alpha_f32, beta_f32, min_f32x4,
                                              max_f32x4);
        nk_partial_store_b16x4_serial_(result + i, &result_vec, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u16_neon(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t a_u16x8 = vld1q_u16(a + i);
        uint16x8_t b_u16x8 = vld1q_u16(b + i);
        uint16x8_t sum_u16x8 = vqaddq_u16(a_u16x8, b_u16x8);
        vst1q_u16(result + i, sum_u16x8);
    }

    // The tail:
    for (; i < n; ++i) result[i] = nk_saturating_add_u16_serial_(a[i], b[i]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u16_neon(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32_t alpha_f32 = *alpha;
    float32_t beta_f32 = *beta;
    float32x4_t alpha_f32x4 = vdupq_n_f32(alpha_f32);
    float32x4_t beta_f32x4 = vdupq_n_f32(beta_f32);
    float32x4_t min_f32x4 = vdupq_n_f32(0.0f);
    float32x4_t max_f32x4 = vdupq_n_f32(65535.0f);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1_u16(result + i, nk_scale_u16x4_neon_(vld1_u16(a + i), alpha_f32x4, beta_f32x4, min_f32x4, max_f32x4));

    // The tail:
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b16x4_serial_(a + i, &a_vec, n - i);
        result_vec.u16x4 = nk_scale_u16x4_neon_(a_vec.u16x4, alpha_f32x4, beta_f32x4, min_f32x4, max_f32x4);
        nk_partial_store_b16x4_serial_(result + i, &result_vec, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u16_neon(                //
    nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32_t alpha_f32 = *alpha;
    float32_t beta_f32 = *beta;
    float32x4_t min_f32x4 = vdupq_n_f32(0.0f);
    float32x4_t max_f32x4 = vdupq_n_f32(65535.0f);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1_u16(result + i, nk_fma_u16x4_neon_(vld1_u16(a + i), vld1_u16(b + i), vld1_u16(c + i), alpha_f32, beta_f32,
                                                min_f32x4, max_f32x4));

    // The tail:
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b16x4_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b16x4_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b16x4_serial_(c + i, &c_vec, n - i);
        result_vec.u16x4 = nk_fma_u16x4_neon_(a_vec.u16x4, b_vec.u16x4, c_vec.u16x4, alpha_f32, beta_f32, min_f32x4,
                                              max_f32x4);
        nk_partial_store_b16x4_serial_(result + i, &result_vec, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i32_neon(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        int32x4_t a_i32x4 = vld1q_s32(a + i);
        int32x4_t b_i32x4 = vld1q_s32(b + i);
        int32x4_t sum_i32x4 = vqaddq_s32(a_i32x4, b_i32x4);
        vst1q_s32(result + i, sum_i32x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = nk_saturating_add_i32_serial_(a[i], b[i]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i32_neon(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    float64x2_t alpha_f64x2 = vdupq_n_f64(alpha_val);
    float64x2_t beta_f64x2 = vdupq_n_f64(beta_val);
    float64x2_t min_f64x2 = vdupq_n_f64(-2147483648.0);
    float64x2_t max_f64x2 = vdupq_n_f64(2147483647.0);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        int32x2_t a_i32x2 = vld1_s32(a + i);
        float64x2_t a_f64x2 = vcvtq_f64_s64(vmovl_s32(a_i32x2));
        float64x2_t result_f64x2 = vfmaq_f64(beta_f64x2, a_f64x2, alpha_f64x2);
        result_f64x2 = vmaxq_f64(vminq_f64(result_f64x2, max_f64x2), min_f64x2);
        int32x2_t result_i32x2 = vqmovn_s64(vcvtnq_s64_f64(result_f64x2));
        vst1_s32(result + i, result_i32x2);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t sum = alpha_val * a[i] + beta_val;
        nk_f64_to_i32_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i32_neon(                //
    nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, //
    nk_size_t n, nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    float64x2_t min_f64x2 = vdupq_n_f64(-2147483648.0);
    float64x2_t max_f64x2 = vdupq_n_f64(2147483647.0);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        int32x2_t a_i32x2 = vld1_s32(a + i);
        int32x2_t b_i32x2 = vld1_s32(b + i);
        int32x2_t c_i32x2 = vld1_s32(c + i);
        float64x2_t a_f64x2 = vcvtq_f64_s64(vmovl_s32(a_i32x2));
        float64x2_t b_f64x2 = vcvtq_f64_s64(vmovl_s32(b_i32x2));
        float64x2_t c_f64x2 = vcvtq_f64_s64(vmovl_s32(c_i32x2));
        float64x2_t ab_f64x2 = vmulq_f64(a_f64x2, b_f64x2);
        float64x2_t ab_scaled_f64x2 = vmulq_n_f64(ab_f64x2, alpha_val);
        float64x2_t result_f64x2 = vfmaq_n_f64(ab_scaled_f64x2, c_f64x2, beta_val);
        result_f64x2 = vmaxq_f64(vminq_f64(result_f64x2, max_f64x2), min_f64x2);
        int32x2_t result_i32x2 = vqmovn_s64(vcvtnq_s64_f64(result_f64x2));
        vst1_s32(result + i, result_i32x2);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t sum = alpha_val * a[i] * b[i] + beta_val * c[i];
        nk_f64_to_i32_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u32_neon(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32x4_t a_u32x4 = vld1q_u32(a + i);
        uint32x4_t b_u32x4 = vld1q_u32(b + i);
        uint32x4_t sum_u32x4 = vqaddq_u32(a_u32x4, b_u32x4);
        vst1q_u32(result + i, sum_u32x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = nk_saturating_add_u32_serial_(a[i], b[i]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u32_neon(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    float64x2_t alpha_f64x2 = vdupq_n_f64(alpha_val);
    float64x2_t beta_f64x2 = vdupq_n_f64(beta_val);
    float64x2_t min_f64x2 = vdupq_n_f64(0.0);
    float64x2_t max_f64x2 = vdupq_n_f64(4294967295.0);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint32x2_t a_u32x2 = vld1_u32(a + i);
        float64x2_t a_f64x2 = vcvtq_f64_u64(vmovl_u32(a_u32x2));
        float64x2_t result_f64x2 = vfmaq_f64(beta_f64x2, a_f64x2, alpha_f64x2);
        result_f64x2 = vmaxq_f64(vminq_f64(result_f64x2, max_f64x2), min_f64x2);
        uint32x2_t result_u32x2 = vqmovn_u64(vcvtnq_u64_f64(result_f64x2));
        vst1_u32(result + i, result_u32x2);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t sum = alpha_val * a[i] + beta_val;
        nk_f64_to_u32_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u32_neon(                //
    nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, //
    nk_size_t n, nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    float64x2_t min_f64x2 = vdupq_n_f64(0.0);
    float64x2_t max_f64x2 = vdupq_n_f64(4294967295.0);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint32x2_t a_u32x2 = vld1_u32(a + i);
        uint32x2_t b_u32x2 = vld1_u32(b + i);
        uint32x2_t c_u32x2 = vld1_u32(c + i);
        float64x2_t a_f64x2 = vcvtq_f64_u64(vmovl_u32(a_u32x2));
        float64x2_t b_f64x2 = vcvtq_f64_u64(vmovl_u32(b_u32x2));
        float64x2_t c_f64x2 = vcvtq_f64_u64(vmovl_u32(c_u32x2));
        float64x2_t ab_f64x2 = vmulq_f64(a_f64x2, b_f64x2);
        float64x2_t ab_scaled_f64x2 = vmulq_n_f64(ab_f64x2, alpha_val);
        float64x2_t result_f64x2 = vfmaq_n_f64(ab_scaled_f64x2, c_f64x2, beta_val);
        result_f64x2 = vmaxq_f64(vminq_f64(result_f64x2, max_f64x2), min_f64x2);
        uint32x2_t result_u32x2 = vqmovn_u64(vcvtnq_u64_f64(result_f64x2));
        vst1_u32(result + i, result_u32x2);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t sum = alpha_val * a[i] * b[i] + beta_val * c[i];
        nk_f64_to_u32_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i64_neon(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        int64x2_t a_i64x2 = vld1q_s64(a + i);
        int64x2_t b_i64x2 = vld1q_s64(b + i);
        int64x2_t sum_i64x2 = vqaddq_s64(a_i64x2, b_i64x2);
        vst1q_s64(result + i, sum_i64x2);
    }

    // The tail:
    for (; i < n; ++i) result[i] = nk_saturating_add_i64_serial_(a[i], b[i]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i64_neon(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    float64x2_t alpha_f64x2 = vdupq_n_f64(alpha_val);
    float64x2_t beta_f64x2 = vdupq_n_f64(beta_val);
    float64x2_t min_f64x2 = vdupq_n_f64((nk_f64_t)NUMKONG_I64_MIN);
    float64x2_t max_f64x2 = vdupq_n_f64((nk_f64_t)NUMKONG_I64_MAX);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        int64x2_t a_i64x2 = vld1q_s64(a + i);
        float64x2_t a_f64x2 = vcvtq_f64_s64(a_i64x2);
        float64x2_t result_f64x2 = vfmaq_f64(beta_f64x2, a_f64x2, alpha_f64x2);
        result_f64x2 = vmaxq_f64(vminq_f64(result_f64x2, max_f64x2), min_f64x2);
        int64x2_t result_i64x2 = vcvtnq_s64_f64(result_f64x2);
        vst1q_s64(result + i, result_i64x2);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t sum = alpha_val * a[i] + beta_val;
        nk_f64_to_i64_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i64_neon(                //
    nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, //
    nk_size_t n, nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    float64x2_t min_f64x2 = vdupq_n_f64((nk_f64_t)NUMKONG_I64_MIN);
    float64x2_t max_f64x2 = vdupq_n_f64((nk_f64_t)NUMKONG_I64_MAX);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        int64x2_t a_i64x2 = vld1q_s64(a + i);
        int64x2_t b_i64x2 = vld1q_s64(b + i);
        int64x2_t c_i64x2 = vld1q_s64(c + i);
        float64x2_t a_f64x2 = vcvtq_f64_s64(a_i64x2);
        float64x2_t b_f64x2 = vcvtq_f64_s64(b_i64x2);
        float64x2_t c_f64x2 = vcvtq_f64_s64(c_i64x2);
        float64x2_t ab_f64x2 = vmulq_f64(a_f64x2, b_f64x2);
        float64x2_t ab_scaled_f64x2 = vmulq_n_f64(ab_f64x2, alpha_val);
        float64x2_t result_f64x2 = vfmaq_n_f64(ab_scaled_f64x2, c_f64x2, beta_val);
        result_f64x2 = vmaxq_f64(vminq_f64(result_f64x2, max_f64x2), min_f64x2);
        int64x2_t result_i64x2 = vcvtnq_s64_f64(result_f64x2);
        vst1q_s64(result + i, result_i64x2);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t sum = alpha_val * a[i] * b[i] + beta_val * c[i];
        nk_f64_to_i64_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u64_neon(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint64x2_t a_u64x2 = vld1q_u64(a + i);
        uint64x2_t b_u64x2 = vld1q_u64(b + i);
        uint64x2_t sum_u64x2 = vqaddq_u64(a_u64x2, b_u64x2);
        vst1q_u64(result + i, sum_u64x2);
    }

    // The tail:
    for (; i < n; ++i) result[i] = nk_saturating_add_u64_serial_(a[i], b[i]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u64_neon(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    float64x2_t alpha_f64x2 = vdupq_n_f64(alpha_val);
    float64x2_t beta_f64x2 = vdupq_n_f64(beta_val);
    float64x2_t min_f64x2 = vdupq_n_f64(0.0);
    float64x2_t max_f64x2 = vdupq_n_f64((nk_f64_t)NUMKONG_U64_MAX);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint64x2_t a_u64x2 = vld1q_u64(a + i);
        float64x2_t a_f64x2 = vcvtq_f64_u64(a_u64x2);
        float64x2_t result_f64x2 = vfmaq_f64(beta_f64x2, a_f64x2, alpha_f64x2);
        result_f64x2 = vmaxq_f64(vminq_f64(result_f64x2, max_f64x2), min_f64x2);
        uint64x2_t result_u64x2 = vcvtnq_u64_f64(result_f64x2);
        vst1q_u64(result + i, result_u64x2);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t sum = alpha_val * a[i] + beta_val;
        nk_f64_to_u64_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u64_neon(                //
    nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, //
    nk_size_t n, nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    float64x2_t min_f64x2 = vdupq_n_f64(0.0);
    float64x2_t max_f64x2 = vdupq_n_f64((nk_f64_t)NUMKONG_U64_MAX);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        uint64x2_t a_u64x2 = vld1q_u64(a + i);
        uint64x2_t b_u64x2 = vld1q_u64(b + i);
        uint64x2_t c_u64x2 = vld1q_u64(c + i);
        float64x2_t a_f64x2 = vcvtq_f64_u64(a_u64x2);
        float64x2_t b_f64x2 = vcvtq_f64_u64(b_u64x2);
        float64x2_t c_f64x2 = vcvtq_f64_u64(c_u64x2);
        float64x2_t ab_f64x2 = vmulq_f64(a_f64x2, b_f64x2);
        float64x2_t ab_scaled_f64x2 = vmulq_n_f64(ab_f64x2, alpha_val);
        float64x2_t result_f64x2 = vfmaq_n_f64(ab_scaled_f64x2, c_f64x2, beta_val);
        result_f64x2 = vmaxq_f64(vminq_f64(result_f64x2, max_f64x2), min_f64x2);
        uint64x2_t result_u64x2 = vcvtnq_u64_f64(result_f64x2);
        vst1q_u64(result + i, result_u64x2);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t sum = alpha_val * a[i] * b[i] + beta_val * c[i];
        nk_f64_to_u64_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_f64_neon(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_f64_neon_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64_neon(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_scale_f64_neon_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64_neon(        //
    nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);

    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_f64_neon_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        if (beta_val == 0) { nk_scale_f64_neon_(a, n, alpha_val, 0, result); }
        else { nk_scale_f64_neon_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }

    // The general case.
    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t a_f64x2 = vld1q_f64(a + i);
        float64x2_t b_f64x2 = vld1q_f64(b + i);
        float64x2_t a_scaled_f64x2 = vmulq_n_f64(a_f64x2, alpha_val);
        float64x2_t b_scaled_f64x2 = vmulq_n_f64(b_f64x2, beta_val);
        float64x2_t result_f64x2 = vaddq_f64(a_scaled_f64x2, b_scaled_f64x2);
        vst1q_f64(result + i, result_f64x2);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val * b[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64_neon(                //
    nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, //
    nk_size_t n, nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;

    // The main loop:
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t a_f64x2 = vld1q_f64(a + i);
        float64x2_t b_f64x2 = vld1q_f64(b + i);
        float64x2_t c_f64x2 = vld1q_f64(c + i);
        float64x2_t ab_f64x2 = vmulq_f64(a_f64x2, b_f64x2);
        float64x2_t ab_scaled_f64x2 = vmulq_n_f64(ab_f64x2, alpha_val);
        float64x2_t result_f64x2 = vfmaq_n_f64(ab_scaled_f64x2, c_f64x2, beta_val);
        vst1q_f64(result + i, result_f64x2);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] * b[i] + beta_val * c[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_sum_e4m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i)));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_sum_e4m3x8_neon_(a_vec.u8x8, b_vec.u8x8);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_sum_e5m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i)));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_sum_e5m2x8_neon_(a_vec.u8x8, b_vec.u8x8);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e4m3_neon(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_e4m3x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_e4m3x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e5m2_neon(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_e5m2x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_e5m2x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_e4m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_e4m3x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_e5m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_e5m2x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i,
                nk_fma_e4m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_serial_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_e4m3x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i,
                nk_fma_e5m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_serial_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_e5m2x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f16_neon(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(vld1q_u16((nk_u16_t const *)a + i));
        vst1q_u16((nk_u16_t *)result + i,
                  vreinterpretq_u16_f16(nk_scale_f16x8_neon_(a_f16x8, alpha_f32x4, beta_f32x4)));
    }
    if (i < n) {
        nk_b128_vec_t a_vec, result_vec;
        nk_partial_load_b16x8_serial_(a + i, &a_vec, n - i);
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(a_vec.u16x8);
        result_vec.u16x8 = vreinterpretq_u16_f16(nk_scale_f16x8_neon_(a_f16x8, alpha_f32x4, beta_f32x4));
        nk_partial_store_b16x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(vld1q_u16((nk_u16_t const *)a + i));
        float16x8_t b_f16x8 = vreinterpretq_f16_u16(vld1q_u16((nk_u16_t const *)b + i));
        vst1q_u16((nk_u16_t *)result + i,
                  vreinterpretq_u16_f16(nk_blend_f16x8_neon_(a_f16x8, b_f16x8, alpha_f32x4, beta_f32x4)));
    }
    if (i < n) {
        nk_b128_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b16x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b16x8_serial_(b + i, &b_vec, n - i);
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(a_vec.u16x8);
        float16x8_t b_f16x8 = vreinterpretq_f16_u16(b_vec.u16x8);
        result_vec.u16x8 = vreinterpretq_u16_f16(nk_blend_f16x8_neon_(a_f16x8, b_f16x8, alpha_f32x4, beta_f32x4));
        nk_partial_store_b16x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                             nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(vld1q_u16((nk_u16_t const *)a + i));
        float16x8_t b_f16x8 = vreinterpretq_f16_u16(vld1q_u16((nk_u16_t const *)b + i));
        float16x8_t c_f16x8 = vreinterpretq_f16_u16(vld1q_u16((nk_u16_t const *)c + i));
        vst1q_u16((nk_u16_t *)result + i,
                  vreinterpretq_u16_f16(nk_fma_f16x8_neon_(a_f16x8, b_f16x8, c_f16x8, alpha_f32x4, beta_f32x4)));
    }
    if (i < n) {
        nk_b128_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b16x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b16x8_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b16x8_serial_(c + i, &c_vec, n - i);
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(a_vec.u16x8);
        float16x8_t b_f16x8 = vreinterpretq_f16_u16(b_vec.u16x8);
        float16x8_t c_f16x8 = vreinterpretq_f16_u16(c_vec.u16x8);
        result_vec.u16x8 = vreinterpretq_u16_f16(
            nk_fma_f16x8_neon_(a_f16x8, b_f16x8, c_f16x8, alpha_f32x4, beta_f32x4));
        nk_partial_store_b16x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32c_neon(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_real_f32x4 = vdupq_n_f32(alpha->real);
    float32x4_t alpha_imag_f32x4 = vdupq_n_f32(alpha->imag);
    float32x4_t beta_real_f32x4 = vdupq_n_f32(beta->real);
    float32x4_t beta_imag_f32x4 = vdupq_n_f32(beta->imag);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4x2_t a_f32x4x2 = vld2q_f32((nk_f32_t const *)(a + i));
        float32x4_t y_real_f32x4 = vfmaq_f32(beta_real_f32x4, alpha_real_f32x4, a_f32x4x2.val[0]);
        y_real_f32x4 = vfmsq_f32(y_real_f32x4, alpha_imag_f32x4, a_f32x4x2.val[1]);
        float32x4_t y_imag_f32x4 = vfmaq_f32(beta_imag_f32x4, alpha_real_f32x4, a_f32x4x2.val[1]);
        y_imag_f32x4 = vfmaq_f32(y_imag_f32x4, alpha_imag_f32x4, a_f32x4x2.val[0]);
        float32x4x2_t out_f32x4x2 = {y_real_f32x4, y_imag_f32x4};
        vst2q_f32((nk_f32_t *)(result + i), out_f32x4x2);
    }
    for (; i < n; i++) {
        nk_f32_t a_real = a[i].real, a_imag = a[i].imag;
        result[i].real = alpha->real * a_real - alpha->imag * a_imag + beta->real;
        result[i].imag = alpha->real * a_imag + alpha->imag * a_real + beta->imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64c_neon(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float64x2_t alpha_real_f64x2 = vdupq_n_f64(alpha->real);
    float64x2_t alpha_imag_f64x2 = vdupq_n_f64(alpha->imag);
    float64x2_t beta_real_f64x2 = vdupq_n_f64(beta->real);
    float64x2_t beta_imag_f64x2 = vdupq_n_f64(beta->imag);
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2x2_t a_f64x2x2 = vld2q_f64((nk_f64_t const *)(a + i));
        float64x2_t y_real_f64x2 = vfmaq_f64(beta_real_f64x2, alpha_real_f64x2, a_f64x2x2.val[0]);
        y_real_f64x2 = vfmsq_f64(y_real_f64x2, alpha_imag_f64x2, a_f64x2x2.val[1]);
        float64x2_t y_imag_f64x2 = vfmaq_f64(beta_imag_f64x2, alpha_real_f64x2, a_f64x2x2.val[1]);
        y_imag_f64x2 = vfmaq_f64(y_imag_f64x2, alpha_imag_f64x2, a_f64x2x2.val[0]);
        float64x2x2_t out_f64x2x2 = {y_real_f64x2, y_imag_f64x2};
        vst2q_f64((nk_f64_t *)(result + i), out_f64x2x2);
    }
    for (; i < n; i++) {
        nk_f64_t a_real = a[i].real, a_imag = a[i].imag;
        result[i].real = alpha->real * a_real - alpha->imag * a_imag + beta->real;
        result[i].imag = alpha->real * a_imag + alpha->imag * a_real + beta->imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32c_neon(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_real_f32x4 = vdupq_n_f32(alpha->real);
    float32x4_t alpha_imag_f32x4 = vdupq_n_f32(alpha->imag);
    float32x4_t beta_real_f32x4 = vdupq_n_f32(beta->real);
    float32x4_t beta_imag_f32x4 = vdupq_n_f32(beta->imag);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4x2_t a_f32x4x2 = vld2q_f32((nk_f32_t const *)(a + i));
        float32x4x2_t b_f32x4x2 = vld2q_f32((nk_f32_t const *)(b + i));
        float32x4_t ya_real_f32x4 = vmulq_f32(alpha_real_f32x4, a_f32x4x2.val[0]);
        ya_real_f32x4 = vfmsq_f32(ya_real_f32x4, alpha_imag_f32x4, a_f32x4x2.val[1]);
        float32x4_t ya_imag_f32x4 = vmulq_f32(alpha_real_f32x4, a_f32x4x2.val[1]);
        ya_imag_f32x4 = vfmaq_f32(ya_imag_f32x4, alpha_imag_f32x4, a_f32x4x2.val[0]);
        float32x4_t y_real_f32x4 = vfmaq_f32(ya_real_f32x4, beta_real_f32x4, b_f32x4x2.val[0]);
        y_real_f32x4 = vfmsq_f32(y_real_f32x4, beta_imag_f32x4, b_f32x4x2.val[1]);
        float32x4_t y_imag_f32x4 = vfmaq_f32(ya_imag_f32x4, beta_real_f32x4, b_f32x4x2.val[1]);
        y_imag_f32x4 = vfmaq_f32(y_imag_f32x4, beta_imag_f32x4, b_f32x4x2.val[0]);
        float32x4x2_t out_f32x4x2 = {y_real_f32x4, y_imag_f32x4};
        vst2q_f32((nk_f32_t *)(result + i), out_f32x4x2);
    }
    for (; i < n; i++) {
        nk_f32_t a_real = a[i].real, a_imag = a[i].imag;
        nk_f32_t b_real = b[i].real, b_imag = b[i].imag;
        nk_f32_t ar = alpha->real * a_real - alpha->imag * a_imag;
        nk_f32_t ai = alpha->real * a_imag + alpha->imag * a_real;
        nk_f32_t br = beta->real * b_real - beta->imag * b_imag;
        nk_f32_t bi = beta->real * b_imag + beta->imag * b_real;
        result[i].real = ar + br;
        result[i].imag = ai + bi;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64c_neon(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float64x2_t alpha_real_f64x2 = vdupq_n_f64(alpha->real);
    float64x2_t alpha_imag_f64x2 = vdupq_n_f64(alpha->imag);
    float64x2_t beta_real_f64x2 = vdupq_n_f64(beta->real);
    float64x2_t beta_imag_f64x2 = vdupq_n_f64(beta->imag);
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2x2_t a_f64x2x2 = vld2q_f64((nk_f64_t const *)(a + i));
        float64x2x2_t b_f64x2x2 = vld2q_f64((nk_f64_t const *)(b + i));
        float64x2_t ya_real_f64x2 = vmulq_f64(alpha_real_f64x2, a_f64x2x2.val[0]);
        ya_real_f64x2 = vfmsq_f64(ya_real_f64x2, alpha_imag_f64x2, a_f64x2x2.val[1]);
        float64x2_t ya_imag_f64x2 = vmulq_f64(alpha_real_f64x2, a_f64x2x2.val[1]);
        ya_imag_f64x2 = vfmaq_f64(ya_imag_f64x2, alpha_imag_f64x2, a_f64x2x2.val[0]);
        float64x2_t y_real_f64x2 = vfmaq_f64(ya_real_f64x2, beta_real_f64x2, b_f64x2x2.val[0]);
        y_real_f64x2 = vfmsq_f64(y_real_f64x2, beta_imag_f64x2, b_f64x2x2.val[1]);
        float64x2_t y_imag_f64x2 = vfmaq_f64(ya_imag_f64x2, beta_real_f64x2, b_f64x2x2.val[1]);
        y_imag_f64x2 = vfmaq_f64(y_imag_f64x2, beta_imag_f64x2, b_f64x2x2.val[0]);
        float64x2x2_t out_f64x2x2 = {y_real_f64x2, y_imag_f64x2};
        vst2q_f64((nk_f64_t *)(result + i), out_f64x2x2);
    }
    for (; i < n; i++) {
        nk_f64_t a_real = a[i].real, a_imag = a[i].imag;
        nk_f64_t b_real = b[i].real, b_imag = b[i].imag;
        nk_f64_t ar = alpha->real * a_real - alpha->imag * a_imag;
        nk_f64_t ai = alpha->real * a_imag + alpha->imag * a_real;
        nk_f64_t br = beta->real * b_real - beta->imag * b_imag;
        nk_f64_t bi = beta->real * b_imag + beta->imag * b_real;
        result[i].real = ar + br;
        result[i].imag = ai + bi;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32c_neon(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                              nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_real_f32x4 = vdupq_n_f32(alpha->real);
    float32x4_t alpha_imag_f32x4 = vdupq_n_f32(alpha->imag);
    float32x4_t beta_real_f32x4 = vdupq_n_f32(beta->real);
    float32x4_t beta_imag_f32x4 = vdupq_n_f32(beta->imag);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4x2_t a_f32x4x2 = vld2q_f32((nk_f32_t const *)(a + i));
        float32x4x2_t b_f32x4x2 = vld2q_f32((nk_f32_t const *)(b + i));
        float32x4x2_t c_f32x4x2 = vld2q_f32((nk_f32_t const *)(c + i));
        float32x4_t ab_real_f32x4 = vmulq_f32(a_f32x4x2.val[0], b_f32x4x2.val[0]);
        ab_real_f32x4 = vfmsq_f32(ab_real_f32x4, a_f32x4x2.val[1], b_f32x4x2.val[1]);
        float32x4_t ab_imag_f32x4 = vmulq_f32(a_f32x4x2.val[0], b_f32x4x2.val[1]);
        ab_imag_f32x4 = vfmaq_f32(ab_imag_f32x4, a_f32x4x2.val[1], b_f32x4x2.val[0]);
        float32x4_t y_real_f32x4 = vmulq_f32(alpha_real_f32x4, ab_real_f32x4);
        y_real_f32x4 = vfmsq_f32(y_real_f32x4, alpha_imag_f32x4, ab_imag_f32x4);
        float32x4_t y_imag_f32x4 = vmulq_f32(alpha_real_f32x4, ab_imag_f32x4);
        y_imag_f32x4 = vfmaq_f32(y_imag_f32x4, alpha_imag_f32x4, ab_real_f32x4);
        y_real_f32x4 = vfmaq_f32(y_real_f32x4, beta_real_f32x4, c_f32x4x2.val[0]);
        y_real_f32x4 = vfmsq_f32(y_real_f32x4, beta_imag_f32x4, c_f32x4x2.val[1]);
        y_imag_f32x4 = vfmaq_f32(y_imag_f32x4, beta_real_f32x4, c_f32x4x2.val[1]);
        y_imag_f32x4 = vfmaq_f32(y_imag_f32x4, beta_imag_f32x4, c_f32x4x2.val[0]);
        float32x4x2_t out_f32x4x2 = {y_real_f32x4, y_imag_f32x4};
        vst2q_f32((nk_f32_t *)(result + i), out_f32x4x2);
    }
    for (; i < n; i++) {
        nk_f32_t a_real = a[i].real, a_imag = a[i].imag;
        nk_f32_t b_real = b[i].real, b_imag = b[i].imag;
        nk_f32_t c_real = c[i].real, c_imag = c[i].imag;
        nk_f32_t ab_real = a_real * b_real - a_imag * b_imag;
        nk_f32_t ab_imag = a_real * b_imag + a_imag * b_real;
        nk_f32_t aab_real = alpha->real * ab_real - alpha->imag * ab_imag;
        nk_f32_t aab_imag = alpha->real * ab_imag + alpha->imag * ab_real;
        nk_f32_t bc_real = beta->real * c_real - beta->imag * c_imag;
        nk_f32_t bc_imag = beta->real * c_imag + beta->imag * c_real;
        result[i].real = aab_real + bc_real;
        result[i].imag = aab_imag + bc_imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64c_neon(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                              nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float64x2_t alpha_real_f64x2 = vdupq_n_f64(alpha->real);
    float64x2_t alpha_imag_f64x2 = vdupq_n_f64(alpha->imag);
    float64x2_t beta_real_f64x2 = vdupq_n_f64(beta->real);
    float64x2_t beta_imag_f64x2 = vdupq_n_f64(beta->imag);
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2x2_t a_f64x2x2 = vld2q_f64((nk_f64_t const *)(a + i));
        float64x2x2_t b_f64x2x2 = vld2q_f64((nk_f64_t const *)(b + i));
        float64x2x2_t c_f64x2x2 = vld2q_f64((nk_f64_t const *)(c + i));
        float64x2_t ab_real_f64x2 = vmulq_f64(a_f64x2x2.val[0], b_f64x2x2.val[0]);
        ab_real_f64x2 = vfmsq_f64(ab_real_f64x2, a_f64x2x2.val[1], b_f64x2x2.val[1]);
        float64x2_t ab_imag_f64x2 = vmulq_f64(a_f64x2x2.val[0], b_f64x2x2.val[1]);
        ab_imag_f64x2 = vfmaq_f64(ab_imag_f64x2, a_f64x2x2.val[1], b_f64x2x2.val[0]);
        float64x2_t y_real_f64x2 = vmulq_f64(alpha_real_f64x2, ab_real_f64x2);
        y_real_f64x2 = vfmsq_f64(y_real_f64x2, alpha_imag_f64x2, ab_imag_f64x2);
        float64x2_t y_imag_f64x2 = vmulq_f64(alpha_real_f64x2, ab_imag_f64x2);
        y_imag_f64x2 = vfmaq_f64(y_imag_f64x2, alpha_imag_f64x2, ab_real_f64x2);
        y_real_f64x2 = vfmaq_f64(y_real_f64x2, beta_real_f64x2, c_f64x2x2.val[0]);
        y_real_f64x2 = vfmsq_f64(y_real_f64x2, beta_imag_f64x2, c_f64x2x2.val[1]);
        y_imag_f64x2 = vfmaq_f64(y_imag_f64x2, beta_real_f64x2, c_f64x2x2.val[1]);
        y_imag_f64x2 = vfmaq_f64(y_imag_f64x2, beta_imag_f64x2, c_f64x2x2.val[0]);
        float64x2x2_t out_f64x2x2 = {y_real_f64x2, y_imag_f64x2};
        vst2q_f64((nk_f64_t *)(result + i), out_f64x2x2);
    }
    for (; i < n; i++) {
        nk_f64_t a_real = a[i].real, a_imag = a[i].imag;
        nk_f64_t b_real = b[i].real, b_imag = b[i].imag;
        nk_f64_t c_real = c[i].real, c_imag = c[i].imag;
        nk_f64_t ab_real = a_real * b_real - a_imag * b_imag;
        nk_f64_t ab_imag = a_real * b_imag + a_imag * b_real;
        nk_f64_t aab_real = alpha->real * ab_real - alpha->imag * ab_imag;
        nk_f64_t aab_imag = alpha->real * ab_imag + alpha->imag * ab_real;
        nk_f64_t bc_real = beta->real * c_real - beta->imag * c_imag;
        nk_f64_t bc_imag = beta->real * c_imag + beta->imag * c_real;
        result[i].real = aab_real + bc_real;
        result[i].imag = aab_imag + bc_imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u8_neon(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16_t a_vec = vld1q_u8(a + i);
        uint8x16_t b_vec = vld1q_u8(b + i);
        uint8x16_t sum_vec = vqaddq_u8(a_vec, b_vec);
        vst1q_u8(result + i, sum_vec);
    }

    // The tail:
    if (i < n) {
        nk_b128_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x16_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x16_serial_(b + i, &b_vec, n - i);
        result_vec.u8x16 = vqaddq_u8(a_vec.u8x16, b_vec.u8x16);
        nk_partial_store_b8x16_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        int8x16_t a_vec = vld1q_s8(a + i);
        int8x16_t b_vec = vld1q_s8(b + i);
        int8x16_t sum_vec = vqaddq_s8(a_vec, b_vec);
        vst1q_s8(result + i, sum_vec);
    }

    // The tail:
    if (i < n) {
        nk_b128_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x16_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x16_serial_(b + i, &b_vec, n - i);
        result_vec.i8x16 = vqaddq_s8(a_vec.i8x16, b_vec.i8x16);
        nk_partial_store_b8x16_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u8_neon(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_u8x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_u8x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_u8_neon(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_u8x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_u8x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i8_neon(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_s8(result + i, nk_scale_i8x8_neon_(vld1_s8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        result_vec.i8x8 = nk_scale_i8x8_neon_(a_vec.i8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_s8(result + i, nk_blend_i8x8_neon_(vld1_s8(a + i), vld1_s8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.i8x8 = nk_blend_i8x8_neon_(a_vec.i8x8, b_vec.i8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_e4m3_neon(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_e4m3_t const *g = (nk_e4m3_t const *)((nk_u8_t const *)gate + r * gate_stride);
        nk_e4m3_t const *u = up ? (nk_e4m3_t const *)((nk_u8_t const *)up + r * up_stride) : NUMKONG_NULL;
        nk_e4m3_t *dst = (nk_e4m3_t *)((nk_u8_t *)y + r * y_stride);
        for (nk_size_t c = 0; c < columns; c += 4) {
            nk_size_t count = columns - c;
            nk_b32_vec_t gate_vec, up_vec, result_vec;
            if (count >= 4) gate_vec.u32 = vget_lane_u32(vld1_dup_u32((nk_u32_t const *)(g + c)), 0);
            else gate_vec = nk_partial_load_b8x4_serial_(g + c, count);
            float32x4_t result_f32x4 = nk_silu_f32x4_neon_(vmulq_n_f32(nk_e4m3x4_to_f32x4_neon_(gate_vec), gate_scale));
            if (u) {
                if (count >= 4) up_vec.u32 = vget_lane_u32(vld1_dup_u32((nk_u32_t const *)(u + c)), 0);
                else up_vec = nk_partial_load_b8x4_serial_(u + c, count);
                result_f32x4 = vmulq_f32(result_f32x4, nk_e4m3x4_to_f32x4_neon_(up_vec));
            }
            result_vec = nk_f32x4_to_e4m3x4_neon_(vmulq_n_f32(result_f32x4, output_scale));
            if (count >= 4) vst1_lane_u32((nk_u32_t *)(dst + c), vdup_n_u32(result_vec.u32), 0);
            else nk_partial_store_b8x4_serial_(&result_vec, dst + c, count);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_f16_neon(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f16_t const *g = (nk_f16_t const *)((nk_u8_t const *)gate + r * gate_stride);
        nk_f16_t const *u = up ? (nk_f16_t const *)((nk_u8_t const *)up + r * up_stride) : NUMKONG_NULL;
        nk_f16_t *dst = (nk_f16_t *)((nk_u8_t *)y + r * y_stride);
        for (nk_size_t c = 0; c < columns; c += 4) {
            nk_size_t count = columns - c;
            nk_b64_vec_t gate_vec, up_vec, result_vec;
            if (count >= 4) gate_vec.u16x4 = vld1_u16((nk_u16_t const *)(g + c));
            else nk_partial_load_b16x4_serial_(g + c, &gate_vec, count);
            float32x4_t result_f32x4 = nk_silu_f32x4_neon_(
                vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(gate_vec.u16x4)), gate_scale));
            if (u) {
                if (count >= 4) up_vec.u16x4 = vld1_u16((nk_u16_t const *)(u + c));
                else nk_partial_load_b16x4_serial_(u + c, &up_vec, count);
                result_f32x4 = vmulq_f32(result_f32x4, vcvt_f32_f16(vreinterpret_f16_u16(up_vec.u16x4)));
            }
            result_vec.u16x4 = vreinterpret_u16_f16(vcvt_f16_f32(vmulq_n_f32(result_f32x4, output_scale)));
            if (count >= 4) vst1_u16((nk_u16_t *)(dst + c), result_vec.u16x4);
            else nk_partial_store_b16x4_serial_(dst + c, &result_vec, count);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_bf16_neon(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_bf16_t const *g = (nk_bf16_t const *)((nk_u8_t const *)gate + r * gate_stride);
        nk_bf16_t const *u = up ? (nk_bf16_t const *)((nk_u8_t const *)up + r * up_stride) : NUMKONG_NULL;
        nk_bf16_t *dst = (nk_bf16_t *)((nk_u8_t *)y + r * y_stride);
        for (nk_size_t c = 0; c < columns; c += 4) {
            nk_size_t count = columns - c;
            nk_b64_vec_t gate_vec, up_vec, result_vec;
            if (count >= 4) gate_vec.u16x4 = vld1_u16((nk_u16_t const *)(g + c));
            else nk_partial_load_b16x4_serial_(g + c, &gate_vec, count);
            float32x4_t result_f32x4 = nk_silu_f32x4_neon_(
                vmulq_n_f32(nk_bf16x4_to_f32x4_neon_(gate_vec.u16x4), gate_scale));
            if (u) {
                if (count >= 4) up_vec.u16x4 = vld1_u16((nk_u16_t const *)(u + c));
                else nk_partial_load_b16x4_serial_(u + c, &up_vec, count);
                result_f32x4 = vmulq_f32(result_f32x4, nk_bf16x4_to_f32x4_neon_(up_vec.u16x4));
            }
            result_vec.u16x4 = nk_f32x4_to_bf16x4_neon_(vmulq_n_f32(result_f32x4, output_scale));
            if (count >= 4) vst1_u16((nk_u16_t *)(dst + c), result_vec.u16x4);
            else nk_partial_store_b16x4_serial_(dst + c, &result_vec, count);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_f32_neon(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *g = (nk_f32_t const *)((nk_u8_t const *)gate + r * gate_stride);
        nk_f32_t const *u = up ? (nk_f32_t const *)((nk_u8_t const *)up + r * up_stride) : NUMKONG_NULL;
        nk_f32_t *dst = (nk_f32_t *)((nk_u8_t *)y + r * y_stride);
        for (nk_size_t c = 0; c < columns; c += 4) {
            nk_size_t count = columns - c;
            nk_b128_vec_t gate_vec, up_vec, result_vec;
            if (count >= 4) gate_vec.f32x4 = vld1q_f32(g + c);
            else nk_partial_load_b32x4_serial_(g + c, &gate_vec, count);
            float32x4_t result_f32x4 = nk_silu_f32x4_neon_(vmulq_n_f32(gate_vec.f32x4, gate_scale));
            if (u) {
                if (count >= 4) up_vec.f32x4 = vld1q_f32(u + c);
                else nk_partial_load_b32x4_serial_(u + c, &up_vec, count);
                result_f32x4 = vmulq_f32(result_f32x4, up_vec.f32x4);
            }
            result_vec.f32x4 = vmulq_n_f32(result_f32x4, output_scale);
            if (count >= 4) vst1q_f32(dst + c, result_vec.f32x4);
            else nk_partial_store_b32x4_serial_(&result_vec, dst + c, count);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_neon(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_e4m3_t const *input = (nk_e4m3_t const *)((nk_u8_t const *)x + r * x_stride) + group * columns;
            nk_e4m3_t *output = (nk_e4m3_t *)((nk_u8_t *)y + r * y_stride) + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width.
            for (nk_size_t c = 0; c < columns; c += 64) {
                nk_size_t count = columns - c < 64 ? columns - c : 64;
                nk_f32_t partial_sum, partial_sumsq;
                nk_reduce_moments_contiguous_e4m3_neon_(input + c, count, &partial_sum, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const inv_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b32_vec_t input_vec, result_vec;
                if (count >= 4) input_vec.u32 = vget_lane_u32(vld1_dup_u32((nk_u32_t const *)(input + c)), 0);
                else input_vec = nk_partial_load_b8x4_serial_(input + c, count);
                float32x4_t result_f32x4 = vmulq_n_f32(nk_e4m3x4_to_f32x4_neon_(input_vec), inv_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_serial_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec = nk_f32x4_to_e4m3x4_neon_(result_f32x4);
                if (count >= 4) vst1_lane_u32((nk_u32_t *)(output + c), vdup_n_u32(result_vec.u32), 0);
                else nk_partial_store_b8x4_serial_(&result_vec, output + c, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f16_neon(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f16_t const *input = (nk_f16_t const *)((nk_u8_t const *)x + r * x_stride) + group * columns;
            nk_f16_t *output = (nk_f16_t *)((nk_u8_t *)y + r * y_stride) + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width.
            for (nk_size_t c = 0; c < columns; c += 64) {
                nk_size_t count = columns - c < 64 ? columns - c : 64;
                nk_f32_t partial_sum, partial_sumsq;
                nk_reduce_moments_contiguous_f16_neon_(input + c, count, &partial_sum, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const inv_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b64_vec_t input_vec, result_vec;
                if (count >= 4) input_vec.u16x4 = vld1_u16((nk_u16_t const *)(input + c));
                else nk_partial_load_b16x4_serial_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(input_vec.u16x4)), inv_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_serial_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec.u16x4 = vreinterpret_u16_f16(vcvt_f16_f32(result_f32x4));
                if (count >= 4) vst1_u16((nk_u16_t *)(output + c), result_vec.u16x4);
                else nk_partial_store_b16x4_serial_(output + c, &result_vec, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_neon(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_bf16_t const *input = (nk_bf16_t const *)((nk_u8_t const *)x + r * x_stride) + group * columns;
            nk_bf16_t *output = (nk_bf16_t *)((nk_u8_t *)y + r * y_stride) + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width.
            for (nk_size_t c = 0; c < columns; c += 64) {
                nk_size_t count = columns - c < 64 ? columns - c : 64;
                nk_f32_t partial_sumsq;
                nk_dot_bf16_through_f32_neon_(input + c, input + c, count, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const inv_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b64_vec_t input_vec, result_vec;
                if (count >= 4) input_vec.u16x4 = vld1_u16((nk_u16_t const *)(input + c));
                else nk_partial_load_b16x4_serial_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(nk_bf16x4_to_f32x4_neon_(input_vec.u16x4), inv_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_serial_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec.u16x4 = nk_f32x4_to_bf16x4_neon_(result_f32x4);
                if (count >= 4) vst1_u16((nk_u16_t *)(output + c), result_vec.u16x4);
                else nk_partial_store_b16x4_serial_(output + c, &result_vec, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f32_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *src = (nk_f32_t const *)((nk_u8_t const *)x + r * x_stride);
        nk_f32_t *dst = (nk_f32_t *)((nk_u8_t *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *input = src + group * columns;
            nk_f32_t *output = dst + group * columns;
            nk_f64_t sum, sumsq;
            nk_reduce_moments_contiguous_f32_neon_(input, columns, &sum, &sumsq);
            nk_f32_t prescale, factor;
            nk_each_prescale_f32_serial_(nk_rsqrt_f64_serial_(sumsq / (nk_f64_t)columns + epsilon), &prescale, &factor);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b128_vec_t input_vec, result_vec;
                if (count >= 4) input_vec.f32x4 = vld1q_f32(input + c);
                else nk_partial_load_b32x4_serial_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(vmulq_n_f32(input_vec.f32x4, prescale), factor);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_serial_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec.f32x4 = result_f32x4;
                if (count >= 4) vst1q_f32(output + c, result_vec.f32x4);
                else nk_partial_store_b32x4_serial_(&result_vec, output + c, count);
            }
        }
    }
    return nk_success_k;
}

/** Sums the squares of @p count F32 values in F32 FMA lanes. */
NUMKONG_INLINE nk_f32_t nk_each_sumsq_f32_neon_(nk_f32_t const *data, nk_size_t count) {
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
    nk_size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        float32x4_t const data_f32x4 = vld1q_f32(data + i);
        sum_f32x4 = vfmaq_f32(sum_f32x4, data_f32x4, data_f32x4);
    }
    nk_f32_t sum = vaddvq_f32(sum_f32x4);
    for (; i < count; ++i) sum += data[i] * data[i];
    return sum;
}

/** Sums the squares of @p count F64 values in F64 FMA lanes. */
NUMKONG_INLINE nk_f64_t nk_each_sumsq_f64_neon_(nk_f64_t const *data, nk_size_t count) {
    float64x2_t sum_f64x2 = vdupq_n_f64(0);
    nk_size_t i = 0;
    for (; i + 2 <= count; i += 2) {
        float64x2_t const data_f64x2 = vld1q_f64(data + i);
        sum_f64x2 = vfmaq_f64(sum_f64x2, data_f64x2, data_f64x2);
    }
    nk_f64_t sum = vaddvq_f64(sum_f64x2);
    for (; i < count; ++i) sum += data[i] * data[i];
    return sum;
}

NUMKONG_API nk_status_t nk_each_rmscast_bf16_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *input = (nk_f32_t const *)((nk_u8_t const *)x + r * x_stride) + group * columns;
            nk_bf16_t *output = (nk_bf16_t *)((nk_u8_t *)y + r * y_stride) + group * columns;
            nk_f32_t const sumsq = nk_each_sumsq_f32_neon_(input, columns);
            nk_f32_t const inverse_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b128_vec_t input_vec;
                nk_b64_vec_t result_vec;
                if (count >= 4) input_vec.f32x4 = vld1q_f32(input + c);
                else nk_partial_load_b32x4_serial_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(input_vec.f32x4, inverse_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_serial_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec.u16x4 = nk_f32x4_to_bf16x4_neon_(result_f32x4);
                if (count >= 4) vst1_u16((nk_u16_t *)(output + c), result_vec.u16x4);
                else nk_partial_store_b16x4_serial_(output + c, &result_vec, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f16_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *input = (nk_f32_t const *)((nk_u8_t const *)x + r * x_stride) + group * columns;
            nk_f16_t *output = (nk_f16_t *)((nk_u8_t *)y + r * y_stride) + group * columns;
            nk_f32_t const sumsq = nk_each_sumsq_f32_neon_(input, columns);
            nk_f32_t const inverse_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b128_vec_t input_vec;
                nk_b64_vec_t result_vec;
                if (count >= 4) input_vec.f32x4 = vld1q_f32(input + c);
                else nk_partial_load_b32x4_serial_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(input_vec.f32x4, inverse_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_serial_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec.u16x4 = vreinterpret_u16_f16(vcvt_f16_f32(result_f32x4));
                if (count >= 4) vst1_u16((nk_u16_t *)(output + c), result_vec.u16x4);
                else nk_partial_store_b16x4_serial_(output + c, &result_vec, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_e4m3_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *input = (nk_f32_t const *)((nk_u8_t const *)x + r * x_stride) + group * columns;
            nk_e4m3_t *output = (nk_e4m3_t *)((nk_u8_t *)y + r * y_stride) + group * columns;
            nk_f32_t const sumsq = nk_each_sumsq_f32_neon_(input, columns);
            nk_f32_t const inverse_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b128_vec_t input_vec;
                nk_b32_vec_t result_vec;
                if (count >= 4) input_vec.f32x4 = vld1q_f32(input + c);
                else nk_partial_load_b32x4_serial_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(input_vec.f32x4, inverse_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_serial_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec = nk_f32x4_to_e4m3x4_neon_(result_f32x4);
                if (count >= 4) vst1_lane_u32((nk_u32_t *)(output + c), vdup_n_u32(result_vec.u32), 0);
                else nk_partial_store_b8x4_serial_(&result_vec, output + c, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f32_neon(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f64_t const *input = (nk_f64_t const *)((nk_u8_t const *)x + r * x_stride) + group * columns;
            nk_f32_t *output = (nk_f32_t *)((nk_u8_t *)y + r * y_stride) + group * columns;
            nk_f64_t const sumsq = nk_each_sumsq_f64_neon_(input, columns);
            nk_f64_t const inverse_rms = nk_each_inverse_rms_f64_serial_(input, columns, sumsq, epsilon);
            nk_size_t c = 0;
            for (; c + 4 <= columns; c += 4) {
                float64x2_t low_f64x2 = vmulq_n_f64(vld1q_f64(input + c), inverse_rms);
                float64x2_t high_f64x2 = vmulq_n_f64(vld1q_f64(input + c + 2), inverse_rms);
                if (gamma) {
                    float32x4_t const gamma_f32x4 = vld1q_f32(gamma + c);
                    low_f64x2 = vmulq_f64(low_f64x2, vcvt_f64_f32(vget_low_f32(gamma_f32x4)));
                    high_f64x2 = vmulq_f64(high_f64x2, vcvt_high_f64_f32(gamma_f32x4));
                }
                vst1q_f32(output + c, vcvt_high_f32_f64(vcvt_f32_f64(low_f64x2), high_f64x2));
            }
            for (; c != columns; ++c) output[c] = (nk_f32_t)(input[c] * inverse_rms * (gamma ? gamma[c] : 1.0f));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u8_neon(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                            nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_fma_u8x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_serial_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_u8x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                            nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_s8(result + i, nk_fma_i8x8_neon_(vld1_s8(a + i), vld1_s8(b + i), vld1_s8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_serial_(c + i, &c_vec, n - i);
        result_vec.i8x8 = nk_fma_i8x8_neon_(a_vec.i8x8, b_vec.i8x8, c_vec.i8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_sum_e2m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i)));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_sum_e2m3x8_neon_(a_vec.u8x8, b_vec.u8x8);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e2m3_neon(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e2m3_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_e2m3x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_e2m3x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_e2m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_e2m3x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i,
                nk_fma_e2m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_serial_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_e2m3x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_sum_e3m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i)));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_sum_e3m2x8_neon_(a_vec.u8x8, b_vec.u8x8);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e3m2_neon(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e3m2_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_e3m2x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_e3m2x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_e3m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_e3m2x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                              nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i,
                nk_fma_e3m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_serial_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_serial_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_serial_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_e3m2x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_serial_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_neon(nk_f32_t const *gate, nk_f32_t const *up,
                                                          nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                          nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t gate_stride, nk_size_t up_stride,
                                                          nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                          nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                          nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gate_row = (nk_f32_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 4) {
            nk_size_t const tail = columns - column;
            float32x4_t gate_gradient_f32x4, up_gradient_f32x4;
            nk_each_swiglu_gradients_f32x4_neon_(
                nk_each_load_f32x4_neon_(gate_row + column, tail),
                up_row ? nk_each_load_f32x4_neon_(up_row + column, tail) : vdupq_n_f32(1.0f),
                nk_each_load_f32x4_neon_(y_gradient_row + column, tail), gate_scale, output_scale, &gate_gradient_f32x4,
                &up_gradient_f32x4);
            nk_each_store_f32x4_neon_(gate_gradient_row + column, gate_gradient_f32x4, tail);
            if (up_gradient_row) nk_each_store_f32x4_neon_(up_gradient_row + column, up_gradient_f32x4, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_neon(nk_f16_t const *gate, nk_f16_t const *up,
                                                          nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                          nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t gate_stride, nk_size_t up_stride,
                                                          nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                          nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                          nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f16_t const *gate_row = (nk_f16_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 4) {
            nk_size_t const tail = columns - column;
            float32x4_t gate_gradient_f32x4, up_gradient_f32x4;
            nk_each_swiglu_gradients_f32x4_neon_(
                nk_each_load_f16x4_to_f32x4_neon_(gate_row + column, tail),
                up_row ? nk_each_load_f16x4_to_f32x4_neon_(up_row + column, tail) : vdupq_n_f32(1.0f),
                nk_each_load_f32x4_neon_(y_gradient_row + column, tail), gate_scale, output_scale, &gate_gradient_f32x4,
                &up_gradient_f32x4);
            nk_each_store_f32x4_neon_(gate_gradient_row + column, gate_gradient_f32x4, tail);
            if (up_gradient_row) nk_each_store_f32x4_neon_(up_gradient_row + column, up_gradient_f32x4, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_neon(nk_bf16_t const *gate, nk_bf16_t const *up,
                                                           nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                           nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t gate_stride, nk_size_t up_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                           nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                           nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 4) {
            nk_size_t const tail = columns - column;
            float32x4_t gate_gradient_f32x4, up_gradient_f32x4;
            nk_each_swiglu_gradients_f32x4_neon_(
                nk_each_load_bf16x4_to_f32x4_neon_(gate_row + column, tail),
                up_row ? nk_each_load_bf16x4_to_f32x4_neon_(up_row + column, tail) : vdupq_n_f32(1.0f),
                nk_each_load_f32x4_neon_(y_gradient_row + column, tail), gate_scale, output_scale, &gate_gradient_f32x4,
                &up_gradient_f32x4);
            nk_each_store_f32x4_neon_(gate_gradient_row + column, gate_gradient_f32x4, tail);
            if (up_gradient_row) nk_each_store_f32x4_neon_(up_gradient_row + column, up_gradient_f32x4, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_neon(nk_f32_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 4)
        nk_each_store_f32x4_neon_(gamma_gradient + column, vdupq_n_f32(0), columns - column);
    nk_size_t const vectors = rows * groups;
    nk_i32_t gamma_base = 0;
    for (nk_size_t first = 0; first < vectors; first += 4) {
        nk_size_t const count = vectors - first < 4 ? vectors - first : 4;
        nk_f32_t const *x_vectors[4];
        nk_f32_t const *y_gradient_vectors[4];
        nk_f32_t *x_gradient_vectors[4];
        for (nk_size_t vector = 0; vector != count; ++vector) {
            nk_size_t const row = (first + vector) / groups, offset = (first + vector) % groups * columns;
            x_vectors[vector] = (nk_f32_t const *)((nk_byte_t const *)x + row * x_stride) + offset;
            y_gradient_vectors[vector] = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride) +
                                         offset;
            x_gradient_vectors[vector] = (nk_f32_t *)((nk_byte_t *)x_gradient + row * x_gradient_stride) + offset;
        }
        nk_each_rmsnorm_gradients_block_f32_neon_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                  gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_neon_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_neon(nk_f16_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 4)
        nk_each_store_f32x4_neon_(gamma_gradient + column, vdupq_n_f32(0), columns - column);
    nk_size_t const vectors = rows * groups;
    nk_i32_t gamma_base = 0;
    for (nk_size_t first = 0; first < vectors; first += 4) {
        nk_size_t const count = vectors - first < 4 ? vectors - first : 4;
        nk_f16_t const *x_vectors[4];
        nk_f32_t const *y_gradient_vectors[4];
        nk_f32_t *x_gradient_vectors[4];
        for (nk_size_t vector = 0; vector != count; ++vector) {
            nk_size_t const row = (first + vector) / groups, offset = (first + vector) % groups * columns;
            x_vectors[vector] = (nk_f16_t const *)((nk_byte_t const *)x + row * x_stride) + offset;
            y_gradient_vectors[vector] = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride) +
                                         offset;
            x_gradient_vectors[vector] = (nk_f32_t *)((nk_byte_t *)x_gradient + row * x_gradient_stride) + offset;
        }
        nk_each_rmsnorm_gradients_block_f16_neon_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                  gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_neon_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_neon(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                            nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                            nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                            nk_size_t columns, nk_size_t x_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                            nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 4)
        nk_each_store_f32x4_neon_(gamma_gradient + column, vdupq_n_f32(0), columns - column);
    nk_size_t const vectors = rows * groups;
    nk_i32_t gamma_base = 0;
    for (nk_size_t first = 0; first < vectors; first += 4) {
        nk_size_t const count = vectors - first < 4 ? vectors - first : 4;
        nk_bf16_t const *x_vectors[4];
        nk_f32_t const *y_gradient_vectors[4];
        nk_f32_t *x_gradient_vectors[4];
        for (nk_size_t vector = 0; vector != count; ++vector) {
            nk_size_t const row = (first + vector) / groups, offset = (first + vector) % groups * columns;
            x_vectors[vector] = (nk_bf16_t const *)((nk_byte_t const *)x + row * x_stride) + offset;
            y_gradient_vectors[vector] = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride) +
                                         offset;
            x_gradient_vectors[vector] = (nk_f32_t *)((nk_byte_t *)x_gradient + row * x_gradient_stride) + offset;
        }
        nk_each_rmsnorm_gradients_block_bf16_neon_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                   gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_neon_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_f32_neon(nk_f32_t const *logits, nk_u32_t const *targets, nk_f32_t *losses,
                                                      nk_f32_t *log_sum_exp, nk_f32_t *logits_gradient, nk_size_t rows,
                                                      nk_size_t classes, nk_size_t logits_stride,
                                                      nk_size_t logits_gradient_stride, nk_f32_t gradient_scale,
                                                      nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t const log2e_f32x4 = vdupq_n_f32(NUMKONG_F32_LOG2E_);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *logits_row = (nk_f32_t const *)((nk_byte_t const *)logits + row * logits_stride);
        float32x4_t maxima_f32x4[4], sums_f32x4[4];
        for (nk_size_t lanes = 0; lanes != 4; ++lanes)
            maxima_f32x4[lanes] = vdupq_n_f32(-NUMKONG_F32_INF), sums_f32x4[lanes] = vdupq_n_f32(0);
        for (nk_size_t start = 0; start < classes; start += 256)
            nk_each_crossentropy_chunk_f32_neon_(logits_row + start, classes - start < 256 ? classes - start : 256,
                                                 maxima_f32x4, sums_f32x4);
        nk_f32_t const maximum = vmaxvq_f32(
            vmaxq_f32(vmaxq_f32(maxima_f32x4[0], maxima_f32x4[1]), vmaxq_f32(maxima_f32x4[2], maxima_f32x4[3])));
        float32x4_t const largest_f32x4 = vdupq_n_f32(maximum == -NUMKONG_F32_INF ? 0 : maximum);
        float32x4_t sum_f32x4 = vdupq_n_f32(0);
        for (nk_size_t lanes = 0; lanes != 4; ++lanes)
            sum_f32x4 = vfmaq_f32(
                sum_f32x4, sums_f32x4[lanes],
                nk_exp2_f32x4_neon_(vmulq_f32(vsubq_f32(maxima_f32x4[lanes], largest_f32x4), log2e_f32x4)));
        nk_u32_t const target = targets[row];
        nk_f32_t target_logit = 0, loss, row_log_sum_exp, shift, scale;
        if (target < classes) target_logit = logits_row[target];
        nk_f32_t const sum = vaddvq_f32(sum_f32x4);
        nk_each_crossentropy_finish_serial_(maximum, sum, target_logit, target, classes, gradient_scale, &loss,
                                            &row_log_sum_exp, &shift, &scale);
        if (losses) losses[row] = loss;
        if (log_sum_exp) log_sum_exp[row] = row_log_sum_exp;
        if (!logits_gradient) continue;
        nk_f32_t *gradient_row = (nk_f32_t *)((nk_byte_t *)logits_gradient + row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column < classes; column += 4)
                nk_each_store_f32x4_neon_(gradient_row + column, vdupq_n_f32(0), classes - column);
            continue;
        }
        float32x4_t const shift_f32x4 = vdupq_n_f32(shift);
        nk_u32_t const lane_indices[4] = {0, 1, 2, 3};
        uint32x4_t const lanes_u32x4 = vld1q_u32(lane_indices);
        float32x4_t others_f32x4 = vdupq_n_f32(0);
        nk_size_t column = 0;
        for (; column + 4 <= classes; column += 4) {
            float32x4_t const exponential_f32x4 = nk_exp2_f32x4_neon_(
                vmulq_f32(vsubq_f32(nk_each_load_f32x4_neon_(logits_row + column, 4), shift_f32x4), log2e_f32x4));
            nk_each_store_f32x4_neon_(gradient_row + column, vmulq_n_f32(exponential_f32x4, scale), 4);
            float32x4_t added_f32x4 = exponential_f32x4;
            if (target - column < 4)
                added_f32x4 = vbslq_f32(vceqq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)(target - column))),
                                        vdupq_n_f32(0), exponential_f32x4);
            others_f32x4 = vaddq_f32(others_f32x4, added_f32x4);
        }
        if (column < classes) {
            nk_size_t const tail = classes - column;
            float32x4_t const exponential_f32x4 = nk_exp2_f32x4_neon_(
                vmulq_f32(vsubq_f32(nk_each_load_f32x4_neon_(logits_row + column, tail), shift_f32x4), log2e_f32x4));
            nk_each_store_f32x4_neon_(gradient_row + column, vmulq_n_f32(exponential_f32x4, scale), tail);
            nk_u32_t const target_lane = target - column < 4 ? (nk_u32_t)(target - column) : 4;
            uint32x4_t const others_u32x4 = vbicq_u32(vcltq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)tail)),
                                                      vceqq_u32(lanes_u32x4, vdupq_n_u32(target_lane)));
            others_f32x4 = vaddq_f32(others_f32x4, vbslq_f32(others_u32x4, exponential_f32x4, vdupq_n_f32(0)));
        }
        // The target's gradient sums the others' weights, so it never rounds through 1
        nk_f32_t const others = vaddvq_f32(others_f32x4);
        gradient_row[target] = maximum == -NUMKONG_F32_INF ? -gradient_scale
                               : scale != scale            ? scale
                                                           : -(nk_min_of_two(others, sum) / sum) * gradient_scale;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_bf16_neon(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                       nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                       nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                       nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                       nk_f32_t gradient_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    float32x4_t const log2e_f32x4 = vdupq_n_f32(NUMKONG_F32_LOG2E_);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *logits_row = (nk_bf16_t const *)((nk_byte_t const *)logits + row * logits_stride);
        float32x4_t maxima_f32x4[4], sums_f32x4[4];
        for (nk_size_t lanes = 0; lanes != 4; ++lanes)
            maxima_f32x4[lanes] = vdupq_n_f32(-NUMKONG_F32_INF), sums_f32x4[lanes] = vdupq_n_f32(0);
        for (nk_size_t start = 0; start < classes; start += 256)
            nk_each_crossentropy_chunk_bf16_neon_(logits_row + start, classes - start < 256 ? classes - start : 256,
                                                  maxima_f32x4, sums_f32x4);
        nk_f32_t const maximum = vmaxvq_f32(
            vmaxq_f32(vmaxq_f32(maxima_f32x4[0], maxima_f32x4[1]), vmaxq_f32(maxima_f32x4[2], maxima_f32x4[3])));
        float32x4_t const largest_f32x4 = vdupq_n_f32(maximum == -NUMKONG_F32_INF ? 0 : maximum);
        float32x4_t sum_f32x4 = vdupq_n_f32(0);
        for (nk_size_t lanes = 0; lanes != 4; ++lanes)
            sum_f32x4 = vfmaq_f32(
                sum_f32x4, sums_f32x4[lanes],
                nk_exp2_f32x4_neon_(vmulq_f32(vsubq_f32(maxima_f32x4[lanes], largest_f32x4), log2e_f32x4)));
        nk_u32_t const target = targets[row];
        nk_f32_t target_logit = 0, loss, row_log_sum_exp, shift, scale;
        if (target < classes) nk_bf16_to_f32_serial_(logits_row + target, &target_logit);
        nk_f32_t const sum = vaddvq_f32(sum_f32x4);
        nk_each_crossentropy_finish_serial_(maximum, sum, target_logit, target, classes, gradient_scale, &loss,
                                            &row_log_sum_exp, &shift, &scale);
        if (losses) losses[row] = loss;
        if (log_sum_exp) log_sum_exp[row] = row_log_sum_exp;
        if (!logits_gradient) continue;
        nk_f32_t *gradient_row = (nk_f32_t *)((nk_byte_t *)logits_gradient + row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column < classes; column += 4)
                nk_each_store_f32x4_neon_(gradient_row + column, vdupq_n_f32(0), classes - column);
            continue;
        }
        float32x4_t const shift_f32x4 = vdupq_n_f32(shift);
        nk_u32_t const lane_indices[4] = {0, 1, 2, 3};
        uint32x4_t const lanes_u32x4 = vld1q_u32(lane_indices);
        float32x4_t others_f32x4 = vdupq_n_f32(0);
        nk_size_t column = 0;
        for (; column + 4 <= classes; column += 4) {
            float32x4_t const exponential_f32x4 = nk_exp2_f32x4_neon_(vmulq_f32(
                vsubq_f32(nk_each_load_bf16x4_to_f32x4_neon_(logits_row + column, 4), shift_f32x4), log2e_f32x4));
            nk_each_store_f32x4_neon_(gradient_row + column, vmulq_n_f32(exponential_f32x4, scale), 4);
            float32x4_t added_f32x4 = exponential_f32x4;
            if (target - column < 4)
                added_f32x4 = vbslq_f32(vceqq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)(target - column))),
                                        vdupq_n_f32(0), exponential_f32x4);
            others_f32x4 = vaddq_f32(others_f32x4, added_f32x4);
        }
        if (column < classes) {
            nk_size_t const tail = classes - column;
            float32x4_t const exponential_f32x4 = nk_exp2_f32x4_neon_(vmulq_f32(
                vsubq_f32(nk_each_load_bf16x4_to_f32x4_neon_(logits_row + column, tail), shift_f32x4), log2e_f32x4));
            nk_each_store_f32x4_neon_(gradient_row + column, vmulq_n_f32(exponential_f32x4, scale), tail);
            nk_u32_t const target_lane = target - column < 4 ? (nk_u32_t)(target - column) : 4;
            uint32x4_t const others_u32x4 = vbicq_u32(vcltq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)tail)),
                                                      vceqq_u32(lanes_u32x4, vdupq_n_u32(target_lane)));
            others_f32x4 = vaddq_f32(others_f32x4, vbslq_f32(others_u32x4, exponential_f32x4, vdupq_n_f32(0)));
        }
        // The target's gradient sums the others' weights, so it never rounds through 1
        nk_f32_t const others = vaddvq_f32(others_f32x4);
        gradient_row[target] = maximum == -NUMKONG_F32_INF ? -gradient_scale
                               : scale != scale            ? scale
                                                           : -(nk_min_of_two(others, sum) / sum) * gradient_scale;
    }
    return nk_success_k;
}

#endif // NUMKONG_TARGET_NEON

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEON_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_EACH_NEON_H
