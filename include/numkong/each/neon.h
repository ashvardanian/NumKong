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

#include "numkong/types.h"         // `nk_e4m3_t`
#include "numkong/cast/neon.h"     // `nk_partial_load_b8x8_neon_`
#include "numkong/dot/neon.h"      // `nk_dot_bf16_through_f32_neon_`
#include "numkong/reduce/neon.h"   // `nk_reduce_moments_contiguous_f32_neon_`
#include "numkong/cast/neon.h"     // `nk_partial_load_b8x8_neon_`
#include "numkong/scalar/serial.h" // `nk_saturating_add_i16_serial_` and its siblings
#include "numkong/scalar/neon.h"   // `nk_rsqrt_f32_neon_`
#include "numkong/each/serial.h"   // `nk_each_prescale_f32_serial_`, `nk_each_rms_scale_f64_serial_`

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

/** Splits 2ˣ into a degree-7 polynomial mantissa in [2^−½, 2^½] and @p whole_i32x4 = round(x), for
 *  x clamped to ±100000, as @c nk_f32_exp2_split_serial_: −∞ gives a zero mantissa, and +∞ and NaN
 *  return themselves, all with a zero exponent. */
NUMKONG_INLINE float32x4_t nk_exp2_split_f32x4_neon_(float32x4_t input_f32x4, int32x4_t *whole_i32x4) {
    float32x4_t const x_f32x4 = vmaxq_f32(vminq_f32(input_f32x4, vdupq_n_f32(100000.0f)), vdupq_n_f32(-100000.0f));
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
    uint32x4_t const finite_u32x4 = vcaltq_f32(input_f32x4, vdupq_n_f32(NUMKONG_F32_INF));
    float32x4_t const edge_f32x4 = vreinterpretq_f32_u32(
        vbicq_u32(vreinterpretq_u32_f32(input_f32x4), vceqq_f32(input_f32x4, vdupq_n_f32(-NUMKONG_F32_INF))));
    *whole_i32x4 = vcvtq_s32_f32(vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(whole_f32x4), finite_u32x4)));
    return vbslq_f32(finite_u32x4, poly_f32x4, edge_f32x4);
}

/** @p mantissa_f32x4 times two to the power of @p exponent_i32x4 for any exponent, for normal or
 *  zero mantissas: folds the mantissa's own exponent in, gives ±∞ past F32 and ±0 below its
 *  subnormals, and otherwise multiplies by two normal powers of two, rounding once. Zeros,
 *  infinities and NaNs pass. */
NUMKONG_INLINE float32x4_t nk_scale_f32x4_neon_(float32x4_t mantissa_f32x4, int32x4_t exponent_i32x4) {
    int32x4_t const bits_i32x4 = vreinterpretq_s32_f32(mantissa_f32x4);
    int32x4_t const own_i32x4 = vsubq_s32(vandq_s32(vshrq_n_s32(bits_i32x4, 23), vdupq_n_s32(0xFF)), vdupq_n_s32(127));
    float32x4_t const unit_f32x4 = vreinterpretq_f32_s32(vsubq_s32(bits_i32x4, vshlq_n_s32(own_i32x4, 23)));
    int32x4_t const total_i32x4 = vmaxq_s32(vminq_s32(vaddq_s32(exponent_i32x4, own_i32x4), vdupq_n_s32(129)),
                                            vdupq_n_s32(-152));
    int32x4_t const half_i32x4 = vshrq_n_s32(total_i32x4, 1);
    float32x4_t const low_f32x4 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(half_i32x4, vdupq_n_s32(127)), 23));
    float32x4_t const high_f32x4 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(vsubq_s32(total_i32x4, half_i32x4), vdupq_n_s32(127)), 23));
    float32x4_t const value_f32x4 = vmulq_f32(vmulq_f32(unit_f32x4, low_f32x4), high_f32x4);
    uint32x4_t const ordinary_u32x4 = vandq_u32(vcageq_f32(mantissa_f32x4, vdupq_n_f32(0x1p-126f)),
                                                vcaltq_f32(mantissa_f32x4, vdupq_n_f32(NUMKONG_F32_INF)));
    return vbslq_f32(ordinary_u32x4, value_f32x4, mantissa_f32x4);
}

/** Vectorized 2ˣ (NEON), as @c nk_f32_exp2_serial_: NaN stays NaN, 128 and up give +∞, −150 and
 *  down give 0, through the clamp alone, as 2¹²⁸ overflows and 2⁻¹⁵⁰ ties to zero. The first power
 *  of two joins the polynomial's exponent field, and the second rounds once. */
NUMKONG_INLINE float32x4_t nk_exp2_f32x4_neon_(float32x4_t input_f32x4) {
    float32x4_t const x_f32x4 = vmaxq_f32(vminq_f32(input_f32x4, vdupq_n_f32(128.0f)), vdupq_n_f32(-150.0f));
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
    int32x4_t const whole_i32x4 = vcvtq_s32_f32(whole_f32x4);
    int32x4_t const half_i32x4 = vshrq_n_s32(whole_i32x4, 1);
    float32x4_t const low_f32x4 = vreinterpretq_f32_s32(
        vaddq_s32(vreinterpretq_s32_f32(poly_f32x4), vshlq_n_s32(half_i32x4, 23)));
    float32x4_t const high_f32x4 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(vsubq_s32(whole_i32x4, half_i32x4), vdupq_n_s32(127)), 23));
    return vmulq_f32(low_f32x4, high_f32x4);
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

/** Splits @p value_f32x4 into a mantissa in [1, 2) and a power of two, subnormals included, as
 *  @c nk_split_f32_serial_: zeros, infinities and NaNs return themselves with a zero exponent. */
NUMKONG_INLINE float32x4_t nk_split_f32x4_neon_(float32x4_t value_f32x4, int32x4_t *exponent_i32x4) {
    uint32x4_t const subnormal_u32x4 = vcaltq_f32(value_f32x4, vdupq_n_f32(0x1p-126f));
    float32x4_t const normalized_f32x4 = vbslq_f32(subnormal_u32x4, vmulq_n_f32(value_f32x4, 0x1p24f), value_f32x4);
    int32x4_t const bits_i32x4 = vreinterpretq_s32_f32(normalized_f32x4);
    int32x4_t const biased_i32x4 = vandq_s32(vshrq_n_s32(bits_i32x4, 23), vdupq_n_s32(0xFF));
    int32x4_t const shift_i32x4 = vandq_s32(vreinterpretq_s32_u32(subnormal_u32x4), vdupq_n_s32(127 + 24));
    uint32x4_t const ordinary_u32x4 = vandq_u32(vcagtq_f32(value_f32x4, vdupq_n_f32(0)),
                                                vcaltq_f32(value_f32x4, vdupq_n_f32(NUMKONG_F32_INF)));
    int32x4_t const exponent_raw_i32x4 = vsubq_s32(biased_i32x4,
                                                   vbslq_s32(subnormal_u32x4, shift_i32x4, vdupq_n_s32(127)));
    *exponent_i32x4 = vandq_s32(exponent_raw_i32x4, vreinterpretq_s32_u32(ordinary_u32x4));
    float32x4_t const mantissa_f32x4 = vreinterpretq_f32_s32(
        vorrq_s32(vandq_s32(bits_i32x4, vdupq_n_s32((int)0x807FFFFF)), vdupq_n_s32(0x3F800000)));
    return vbslq_f32(ordinary_u32x4, mantissa_f32x4, value_f32x4);
}

/** Splits the exponential of @p falling_f32x4, a non-positive argument whose low part is
 *  @p falling_low_f32x4, as @c nk_exp2_split_f32x4_neon_ does 2ˣ, carrying the low parts of the
 *  argument and of log₂e. */
NUMKONG_INLINE float32x4_t nk_exp_split_f32x4_neon_(float32x4_t falling_f32x4, float32x4_t falling_low_f32x4,
                                                    int32x4_t *whole_i32x4) {
    float32x4_t const log2e_f32x4 = vdupq_n_f32(NUMKONG_F32_LOG2E_);
    float32x4_t const power_f32x4 = vmulq_f32(falling_f32x4, log2e_f32x4);
    float32x4_t power_low_f32x4 = vfmaq_f32(vnegq_f32(power_f32x4), falling_f32x4, log2e_f32x4);
    power_low_f32x4 = vfmaq_n_f32(power_low_f32x4, falling_f32x4, 1.925963033500011e-8f); // log₂e's low part
    power_low_f32x4 = vfmaq_f32(power_low_f32x4, falling_low_f32x4, log2e_f32x4);
    // Below 2⁻¹⁰²⁴ eˣ has left F32, and a correction to a clamped split could flip its sign
    power_low_f32x4 = vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(power_low_f32x4), vcgtq_f32(power_f32x4, vdupq_n_f32(-1024.0f))));
    float32x4_t const mantissa_f32x4 = nk_exp2_split_f32x4_neon_(power_f32x4, whole_i32x4);
    return vfmaq_f32(mantissa_f32x4, mantissa_f32x4, vmulq_n_f32(power_low_f32x4, NUMKONG_F32_LN2_));
}

/** A negative zero times @p up_f32x4 and @p output_scale from their bits, as
 *  @c nk_f32_zero_product_serial_ does, so fast-math builds keep the NaNs and signs. */
NUMKONG_INLINE float32x4_t nk_zero_product_f32x4_neon_(float32x4_t up_f32x4, nk_f32_t output_scale) {
    nk_fui32_t fallen;
    fallen.f = nk_f32_zero_product_serial_(-1.0f, output_scale);
    uint32x4_t const up_u32x4 = vreinterpretq_u32_f32(up_f32x4);
    uint32x4_t const special_u32x4 = vceqq_u32(vandq_u32(up_u32x4, vdupq_n_u32(0x7F800000u)), vdupq_n_u32(0x7F800000u));
    uint32x4_t const signed_u32x4 = veorq_u32(vandq_u32(up_u32x4, vdupq_n_u32(0x80000000u)), vdupq_n_u32(fallen.u));
    return vreinterpretq_f32_u32(vbslq_u32(special_u32x4, vdupq_n_u32(0x7FC00000u), signed_u32x4));
}

/** 2 to the power of @p reduced_f32x4 + @p reduced_low_f32x4, for |reduced| ≤ ½, as a head and a
 *  tail in @p low_f32x4, as @c nk_f32_exp2_compensated_serial_ does for one value. */
NUMKONG_INLINE float32x4_t nk_exp2_compensated_f32x4_neon_(float32x4_t reduced_f32x4, float32x4_t reduced_low_f32x4,
                                                           float32x4_t *low_f32x4) {
    // (ln 2)ᵏ / k! as heads and tails; past k = 6 the tails fall under 2⁻⁴⁴
    nk_f32_t const heads[12] = {0x1p0f,          0x1.62e43p-1f,   0x1.ebfbep-3f,   0x1.c6b08ep-5f,
                                0x1.3b2ab6p-7f,  0x1.5d87fep-10f, 0x1.430912p-13f, 0x1.ffcbfcp-17f,
                                0x1.62c022p-20f, 0x1.b5253ep-24f, 0x1.e4cf52p-28f, 0x1.e8cac8p-32f};
    nk_f32_t const tails[7] = {
        0, -0x1.05c61p-29f, -0x1.f4e9c6p-33f, -0x1.1f6be8p-30f, 0x1.f749cep-32f, 0x1.e299ccp-36f, 0x1.f0d8fp-38f};
    float32x4_t sum_f32x4 = vdupq_n_f32(heads[11]), sum_low_f32x4 = vdupq_n_f32(0);
    for (int degree = 10; degree >= 0; --degree) {
        float32x4_t const head_f32x4 = vdupq_n_f32(heads[degree]);
        float32x4_t const product_f32x4 = vmulq_f32(sum_f32x4, reduced_f32x4);
        float32x4_t const product_low_f32x4 = vaddq_f32(
            vfmaq_f32(vnegq_f32(product_f32x4), sum_f32x4, reduced_f32x4),
            vaddq_f32(vmulq_f32(sum_f32x4, reduced_low_f32x4), vmulq_f32(sum_low_f32x4, reduced_f32x4)));
        float32x4_t const next_f32x4 = vaddq_f32(head_f32x4, product_f32x4);
        float32x4_t const recovered_f32x4 = vsubq_f32(next_f32x4, head_f32x4);
        sum_low_f32x4 = vaddq_f32(vaddq_f32(vsubq_f32(head_f32x4, vsubq_f32(next_f32x4, recovered_f32x4)),
                                            vsubq_f32(product_f32x4, recovered_f32x4)),
                                  vaddq_f32(vdupq_n_f32(degree < 7 ? tails[degree] : 0), product_low_f32x4));
        sum_f32x4 = next_f32x4;
    }
    float32x4_t const head_f32x4 = vaddq_f32(sum_f32x4, sum_low_f32x4);
    *low_f32x4 = vsubq_f32(sum_low_f32x4, vsubq_f32(head_f32x4, sum_f32x4));
    return head_f32x4;
}

/** @p value_f32x4 behind a register barrier, as @c nk_f32_opaque_serial_ hides a scalar. */
#if defined(__GNUC__) || defined(__clang__)
NUMKONG_INLINE float32x4_t nk_f32x4_opaque_neon_(float32x4_t value_f32x4) {
    __asm__("" : "+w"(value_f32x4));
    return value_f32x4;
}
#elif defined(_MSC_VER) && defined(_M_FP_CONTRACT)
NUMKONG_OUTLINED float32x4_t nk_f32x4_opaque_neon_(float32x4_t value_f32x4) { return value_f32x4; }
#else
NUMKONG_INLINE float32x4_t nk_f32x4_opaque_neon_(float32x4_t value_f32x4) { return value_f32x4; }
#endif

/** SwiGLU's lanes at F32's edges, as the tail of @c nk_f32_swiglu_scaled_serial_ : eᶻ, the products
 *  and the quotient run error-free, then classify against FLT_MAX and against half the smallest
 *  subnormal before one rounding. */
NUMKONG_INLINE float32x4_t nk_swiglu_boundary_f32x4_neon_(float32x4_t gate_mantissa_f32x4, nk_f32_t scale_mantissa,
                                                          float32x4_t up_mantissa_f32x4, nk_f32_t output_mantissa,
                                                          float32x4_t falling_f32x4, float32x4_t falling_low_f32x4,
                                                          float32x4_t decay_f32x4, int32x4_t decay_exponent_i32x4,
                                                          uint32x4_t negative_u32x4, int32x4_t exponent_i32x4) {
    float32x4_t const log2e_f32x4 = vdupq_n_f32(NUMKONG_F32_LOG2E_);
    float32x4_t const power_f32x4 = vmulq_f32(falling_f32x4, log2e_f32x4);
    float32x4_t power_low_f32x4 = vfmaq_f32(vnegq_f32(power_f32x4), falling_f32x4, log2e_f32x4);
    power_low_f32x4 = vfmaq_n_f32(power_low_f32x4, falling_f32x4, 1.925963033500011e-8f); // log₂e's low part
    power_low_f32x4 = vfmaq_f32(power_low_f32x4, falling_low_f32x4, log2e_f32x4);
    // Below 2⁻¹⁰²⁴ eᶻ is too small to move a result at either edge
    uint32x4_t const precise_u32x4 = vcgtq_f32(power_f32x4, vdupq_n_f32(-1024.0f));
    float32x4_t const reduced_f32x4 = vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(vsubq_f32(power_f32x4, vcvtq_f32_s32(decay_exponent_i32x4))), precise_u32x4));
    float32x4_t const reduced_low_f32x4 = vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(power_low_f32x4), precise_u32x4));
    float32x4_t decay_low_f32x4;
    float32x4_t decay_head_f32x4 = nk_exp2_compensated_f32x4_neon_(reduced_f32x4, reduced_low_f32x4, &decay_low_f32x4);
    decay_head_f32x4 = vbslq_f32(precise_u32x4, decay_head_f32x4, decay_f32x4);
    decay_low_f32x4 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(decay_low_f32x4), precise_u32x4));
    float32x4_t const tail_head_f32x4 = nk_scale_f32x4_neon_(decay_head_f32x4, decay_exponent_i32x4);
    float32x4_t const tail_low_f32x4 = nk_scale_f32x4_neon_(decay_low_f32x4, decay_exponent_i32x4);
    float32x4_t const denominator_f32x4 = nk_f32x4_opaque_neon_(vaddq_f32(vdupq_n_f32(1), tail_head_f32x4));
    float32x4_t const denominator_low_f32x4 = vaddq_f32(
        vaddq_f32(nk_f32x4_opaque_neon_(vsubq_f32(vdupq_n_f32(1), denominator_f32x4)), tail_head_f32x4),
        tail_low_f32x4);
    float32x4_t product_f32x4 = vmulq_n_f32(gate_mantissa_f32x4, scale_mantissa);
    float32x4_t product_low_f32x4 = vfmaq_n_f32(vnegq_f32(product_f32x4), gate_mantissa_f32x4, scale_mantissa);
    float32x4_t next_f32x4 = vmulq_f32(product_f32x4, up_mantissa_f32x4);
    product_low_f32x4 = vfmaq_f32(vfmaq_f32(vnegq_f32(next_f32x4), product_f32x4, up_mantissa_f32x4), product_low_f32x4,
                                  up_mantissa_f32x4);
    product_f32x4 = next_f32x4;
    next_f32x4 = vmulq_n_f32(product_f32x4, output_mantissa);
    product_low_f32x4 = vfmaq_n_f32(vfmaq_n_f32(vnegq_f32(next_f32x4), product_f32x4, output_mantissa),
                                    product_low_f32x4, output_mantissa);
    product_f32x4 = next_f32x4;
    next_f32x4 = vmulq_f32(product_f32x4, decay_head_f32x4);
    float32x4_t const decayed_low_f32x4 = vaddq_f32(
        vfmaq_f32(vnegq_f32(next_f32x4), product_f32x4, decay_head_f32x4),
        vaddq_f32(vmulq_f32(product_low_f32x4, decay_head_f32x4), vmulq_f32(product_f32x4, decay_low_f32x4)));
    product_f32x4 = vbslq_f32(negative_u32x4, next_f32x4, product_f32x4);
    product_low_f32x4 = vbslq_f32(negative_u32x4, decayed_low_f32x4, product_low_f32x4);
    float32x4_t const head_f32x4 = vdivq_f32(product_f32x4, denominator_f32x4);
    float32x4_t const residual_f32x4 = vsubq_f32(
        vaddq_f32(vfmaq_f32(product_f32x4, vnegq_f32(head_f32x4), denominator_f32x4), product_low_f32x4),
        vmulq_f32(head_f32x4, denominator_low_f32x4));
    int32x4_t head_exponent_i32x4;
    float32x4_t mantissa_f32x4 = nk_split_f32x4_neon_(head_f32x4, &head_exponent_i32x4);
    float32x4_t low_f32x4 = nk_scale_f32x4_neon_(vdivq_f32(residual_f32x4, denominator_f32x4),
                                                 vnegq_s32(head_exponent_i32x4));
    int32x4_t total_i32x4 = vaddq_s32(exponent_i32x4, head_exponent_i32x4);
    uint32x4_t const doubled_u32x4 = vceqq_s32(total_i32x4, vdupq_n_s32(128));
    mantissa_f32x4 = vbslq_f32(doubled_u32x4, vaddq_f32(mantissa_f32x4, mantissa_f32x4), mantissa_f32x4);
    low_f32x4 = vbslq_f32(doubled_u32x4, vaddq_f32(low_f32x4, low_f32x4), low_f32x4);
    total_i32x4 = vbslq_s32(doubled_u32x4, vdupq_n_s32(127), total_i32x4);
    uint32x4_t const sign_u32x4 = vandq_u32(vreinterpretq_u32_f32(mantissa_f32x4), vdupq_n_u32(0x80000000u));
    float32x4_t const magnitude_f32x4 = vabsq_f32(mantissa_f32x4);
    float32x4_t const magnitude_low_f32x4 = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(low_f32x4), sign_u32x4));
    // Past half of 2⁻¹⁴⁹ at 2⁻¹⁵¹ and 2⁻¹⁵⁰, which ties down to 0
    float32x4_t const edge_f32x4 = vbslq_f32(vceqq_s32(total_i32x4, vdupq_n_s32(-151)), vdupq_n_f32(2.0f),
                                             vdupq_n_f32(1.0f));
    float32x4_t const excess_f32x4 = vaddq_f32(vsubq_f32(magnitude_f32x4, edge_f32x4), magnitude_low_f32x4);
    uint32x4_t const above_u32x4 = vcgtq_f32(excess_f32x4, vdupq_n_f32(0));
    uint32x4_t const lower_u32x4 = vorrq_u32(vceqq_s32(total_i32x4, vdupq_n_s32(-151)),
                                             vceqq_s32(total_i32x4, vdupq_n_s32(-150)));
    // At 2¹²⁷ the numerator meets the overflow midpoint times the denominator in its own scale, as
    // @c nk_f32_swiglu_scaled_serial_ does
    uint32x4_t const top_u32x4 = vceqq_s32(total_i32x4, vdupq_n_s32(127));
    int32x4_t const top_exponent_i32x4 = vbslq_s32(top_u32x4, exponent_i32x4, vdupq_n_s32(127));
    float32x4_t const midpoint_f32x4 = vreinterpretq_f32_s32(
        vshlq_n_s32(vsubq_s32(vdupq_n_s32(255), top_exponent_i32x4), 23));
    float32x4_t const midpoint_low_f32x4 = vreinterpretq_f32_s32(
        vshlq_n_s32(vsubq_s32(vdupq_n_s32(230), top_exponent_i32x4), 23));
    uint32x4_t const product_sign_u32x4 = vandq_u32(vreinterpretq_u32_f32(product_f32x4), vdupq_n_u32(0x80000000u));
    float32x4_t const midpoint_excess_f32x4 = vaddq_f32(
        vfmaq_f32(vfmsq_f32(vabsq_f32(product_f32x4), midpoint_f32x4, denominator_f32x4), midpoint_low_f32x4,
                  denominator_f32x4),
        vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(product_low_f32x4), product_sign_u32x4)));
    float32x4_t const midpoint_bound_f32x4 = vsubq_f32(vmulq_f32(midpoint_f32x4, denominator_low_f32x4),
                                                       vmulq_f32(midpoint_low_f32x4, denominator_low_f32x4));
    uint32x4_t const overflow_u32x4 = vorrq_u32(
        vcgtq_s32(total_i32x4, vdupq_n_s32(127)),
        vandq_u32(top_u32x4,
                  vorrq_u32(vcgtq_f32(midpoint_excess_f32x4, midpoint_bound_f32x4),
                            vandq_u32(vceqq_f32(midpoint_excess_f32x4, midpoint_bound_f32x4),
                                      vorrq_u32(vmvnq_u32(vceqzq_f32(midpoint_bound_f32x4)), negative_u32x4)))));
    // Under the midpoint, a quotient that still rounds to 2¹²⁸ is FLT_MAX
    float32x4_t const rounded_f32x4 = vreinterpretq_f32_u32(
        vorrq_u32(sign_u32x4, vreinterpretq_u32_f32(vminq_f32(
                                  vabsq_f32(nk_scale_f32x4_neon_(vaddq_f32(mantissa_f32x4, low_f32x4), total_i32x4)),
                                  vdupq_n_f32(0x1.fffffep127f)))));
    float32x4_t const tiny_f32x4 = vreinterpretq_f32_u32(vorrq_u32(sign_u32x4, vandq_u32(above_u32x4, vdupq_n_u32(1))));
    float32x4_t const infinite_f32x4 = vreinterpretq_f32_u32(vorrq_u32(sign_u32x4, vdupq_n_u32(0x7F800000u)));
    return vbslq_f32(overflow_u32x4, infinite_f32x4, vbslq_f32(lower_u32x4, tiny_f32x4, rounded_f32x4));
}

/** SwiGLU over four elements outside the plain formula's limits, as
 *  @c nk_f32_swiglu_scaled_serial_: every factor keeps its exponent until one reconstruction,
 *  and lanes at F32's edges take @c nk_swiglu_boundary_f32x4_neon_. Outlined, so the plain path
 *  keeps its registers. */
NUMKONG_OUTLINED float32x4_t nk_swiglu_carried_f32x4_neon_(float32x4_t gate_f32x4, nk_f32_t gate_scale,
                                                           float32x4_t up_f32x4, nk_f32_t output_scale) {
    float32x4_t const scaled_f32x4 = vmulq_n_f32(gate_f32x4, gate_scale);
    nk_i32_t scale_exponent, output_exponent;
    nk_f32_t const scale_mantissa = nk_split_f32_serial_(gate_scale, &scale_exponent);
    nk_f32_t const output_mantissa = nk_split_f32_serial_(output_scale, &output_exponent);
    // Non-finite lanes compute on zeros and lanes past 2⁶⁴ on −2¹⁰⁰, whose eᶻ is zero either way,
    // so no ∞ − ∞ or ∞ × 0 raises FE_INVALID, not even once z × log₂e overflows
    uint32x4_t const finite_u32x4 = vcaltq_f32(scaled_f32x4, vdupq_n_f32(NUMKONG_F32_INF));
    float32x4_t const live_gate_f32x4 = vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(gate_f32x4), finite_u32x4));
    float32x4_t const live_scaled_f32x4 = vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(scaled_f32x4), finite_u32x4));
    float32x4_t const live_gate_scale_f32x4 = vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(vdupq_n_f32(gate_scale)), finite_u32x4));
    float32x4_t const scaled_low_f32x4 = vfmaq_f32(vnegq_f32(live_scaled_f32x4), live_gate_f32x4,
                                                   live_gate_scale_f32x4);
    uint32x4_t const negative_u32x4 = vcltq_f32(scaled_f32x4, vdupq_n_f32(0));
    float32x4_t const falling_low_f32x4 = vbslq_f32(negative_u32x4, scaled_low_f32x4, vnegq_f32(scaled_low_f32x4));
    float32x4_t const falling_f32x4 = vbslq_f32(vcaltq_f32(scaled_f32x4, vdupq_n_f32(0x1p64f)),
                                                vnegq_f32(vabsq_f32(scaled_f32x4)), vdupq_n_f32(-0x1p100f));
    int32x4_t decay_exponent_i32x4;
    float32x4_t const decay_f32x4 = nk_exp_split_f32x4_neon_(falling_f32x4, falling_low_f32x4, &decay_exponent_i32x4);
    float32x4_t const denominator_f32x4 = vaddq_f32(vdupq_n_f32(1),
                                                    nk_scale_f32x4_neon_(decay_f32x4, decay_exponent_i32x4));
    int32x4_t gate_exponent_i32x4, up_exponent_i32x4;
    uint32x4_t const falling_u32x4 = vceqq_f32(scaled_f32x4, vdupq_n_f32(-NUMKONG_F32_INF));
    float32x4_t const gate_mantissa_f32x4 = vreinterpretq_f32_u32(
        vbicq_u32(vreinterpretq_u32_f32(nk_split_f32x4_neon_(gate_f32x4, &gate_exponent_i32x4)), falling_u32x4));
    float32x4_t const up_mantissa_f32x4 = nk_split_f32x4_neon_(up_f32x4, &up_exponent_i32x4);
    float32x4_t numerator_f32x4 = vmulq_f32(vmulq_n_f32(gate_mantissa_f32x4, scale_mantissa * output_mantissa),
                                            up_mantissa_f32x4);
    numerator_f32x4 = vbslq_f32(negative_u32x4, vmulq_f32(numerator_f32x4, decay_f32x4), numerator_f32x4);
    int32x4_t const exponent_i32x4 = vaddq_s32(
        vaddq_s32(gate_exponent_i32x4, up_exponent_i32x4),
        vaddq_s32(vdupq_n_s32(scale_exponent + output_exponent),
                  vandq_s32(decay_exponent_i32x4, vreinterpretq_s32_u32(negative_u32x4))));
    float32x4_t const quotient_f32x4 = vdivq_f32(numerator_f32x4, denominator_f32x4);
    float32x4_t result_f32x4 = nk_scale_f32x4_neon_(quotient_f32x4, exponent_i32x4);
    result_f32x4 = vbslq_f32(falling_u32x4, nk_zero_product_f32x4_neon_(up_f32x4, output_scale), result_f32x4);
    int32x4_t const own_i32x4 = vsubq_s32(
        vandq_s32(vshrq_n_s32(vreinterpretq_s32_f32(quotient_f32x4), 23), vdupq_n_s32(0xFF)), vdupq_n_s32(127));
    int32x4_t const total_i32x4 = vaddq_s32(exponent_i32x4, own_i32x4);
    // A rounded quotient can straddle FLT_MAX or the first subnormal's rounding midpoint
    uint32x4_t const edge_u32x4 = vorrq_u32(
        vcleq_u32(vreinterpretq_u32_s32(vsubq_s32(total_i32x4, vdupq_n_s32(127))), vdupq_n_u32(1)),
        vcleq_u32(vreinterpretq_u32_s32(vsubq_s32(total_i32x4, vdupq_n_s32(-151))), vdupq_n_u32(1)));
    uint32x4_t const boundary_u32x4 = vandq_u32(edge_u32x4,
                                                vandq_u32(vcaltq_f32(quotient_f32x4, vdupq_n_f32(NUMKONG_F32_INF)),
                                                          vcagtq_f32(quotient_f32x4, vdupq_n_f32(0))));
    if (!vmaxvq_u32(boundary_u32x4)) return result_f32x4;
    // Other lanes enter as zeros, so no ∞ − ∞ in the error terms raises FE_INVALID
    float32x4_t const boundary_f32x4 = nk_swiglu_boundary_f32x4_neon_(
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(gate_mantissa_f32x4), boundary_u32x4)), scale_mantissa,
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(up_mantissa_f32x4), boundary_u32x4)), output_mantissa,
        vbslq_f32(boundary_u32x4, falling_f32x4, vdupq_n_f32(-0x1p100f)),
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(falling_low_f32x4), boundary_u32x4)), decay_f32x4,
        decay_exponent_i32x4, negative_u32x4, exponent_i32x4);
    return vbslq_f32(boundary_u32x4, boundary_f32x4, result_f32x4);
}

/** Whether every lane of @p gate_f32x4, its product with the gate scale @p scaled_f32x4, and
 *  @p up_f32x4 sits inside the direct formula's limits: z normal and up to @p widest, so z and
 *  eᶻ's argument round well inside the bound, and z × up normal and far from F32's edges, or
 *  exactly zero from a zero gate or up. Lanes past @p widest multiply @p up_f32x4 as ones, so z ×
 *  up is never ∞ × 0. */
NUMKONG_INLINE uint32x4_t nk_swiglu_plain_lanes_f32x4_neon_(float32x4_t gate_f32x4, float32x4_t scaled_f32x4,
                                                            float32x4_t up_f32x4, nk_f32_t widest,
                                                            float32x4_t *product_out_f32x4) {
    uint32x4_t const range_u32x4 = vcaleq_f32(scaled_f32x4, vdupq_n_f32(widest));
    float32x4_t const product_f32x4 = vmulq_f32(vbslq_f32(range_u32x4, scaled_f32x4, vdupq_n_f32(1)), up_f32x4);
    *product_out_f32x4 = product_f32x4;
    uint32x4_t const zero_u32x4 = vorrq_u32(vceqzq_f32(gate_f32x4), vceqzq_f32(up_f32x4));
    uint32x4_t const normal_u32x4 = vandq_u32(vcageq_f32(scaled_f32x4, vdupq_n_f32(0x1p-126f)),
                                              vcageq_f32(product_f32x4, vdupq_n_f32(0x1p-90f)));
    uint32x4_t const product_u32x4 = vorrq_u32(vandq_u32(normal_u32x4, vcaleq_f32(product_f32x4, vdupq_n_f32(0x1p90f))),
                                               zero_u32x4);
    return vandq_u32(range_u32x4, product_u32x4);
}

/** SwiGLU by the direct formula over lanes that @c nk_swiglu_plain_lanes_f32x4_neon_ admits, from
 *  the z × up @p product_f32x4 it formed. */
NUMKONG_INLINE float32x4_t nk_swiglu_plain_values_f32x4_neon_(float32x4_t scaled_f32x4, float32x4_t product_f32x4,
                                                              nk_f32_t output_scale) {
    float32x4_t const decay_f32x4 = nk_exp2_f32x4_neon_(vmulq_n_f32(scaled_f32x4, -NUMKONG_F32_LOG2E_));
    return vmulq_n_f32(vdivq_f32(product_f32x4, vaddq_f32(vdupq_n_f32(1), decay_f32x4)), output_scale);
}

/** The widest |z| the direct formula admits, or zero when @p output_scale leaves its limits:
 *  16 / log₂e when z is exact under a power-of-two @p gate_scale , and 5.75 / log₂e otherwise. */
NUMKONG_INLINE nk_f32_t nk_swiglu_plain_widest_neon_(nk_f32_t gate_scale, nk_f32_t output_scale) {
    nk_fui32_t gate_scale_bits;
    gate_scale_bits.f = gate_scale;
    nk_f32_t const output_magnitude = output_scale < 0 ? -output_scale : output_scale;
    if (!(output_magnitude >= 0x1p-26f && output_magnitude <= 0x1p26f)) return 0;
    return (gate_scale_bits.u & 0x007FFFFFu) == 0 ? 16.0f / NUMKONG_F32_LOG2E_ : 5.75f / NUMKONG_F32_LOG2E_;
}

/** SwiGLU over four elements by the direct formula into @p result_f32x4 , when every lane sits
 *  inside its limits; returns zero, writing nothing, for vectors that need the carried path in
 *  @c nk_swiglu_carried_f32x4_neon_ . */
NUMKONG_INLINE int nk_swiglu_plain_f32x4_neon_(float32x4_t gate_f32x4, nk_f32_t gate_scale, float32x4_t up_f32x4,
                                               nk_f32_t output_scale, float32x4_t *result_f32x4) {
    nk_f32_t const widest = nk_swiglu_plain_widest_neon_(gate_scale, output_scale);
    if (widest == 0) return 0;
    float32x4_t const scaled_f32x4 = vmulq_n_f32(gate_f32x4, gate_scale);
    float32x4_t product_f32x4;
    if (!vminvq_u32(nk_swiglu_plain_lanes_f32x4_neon_(gate_f32x4, scaled_f32x4, up_f32x4, widest, &product_f32x4)))
        return 0;
    *result_f32x4 = nk_swiglu_plain_values_f32x4_neon_(scaled_f32x4, product_f32x4, output_scale);
    return 1;
}

/** SwiGLU over four elements, the SiLU of @p gate_f32x4 × @p gate_scale, times @p up_f32x4 ×
 *  @p output_scale, as @c nk_f32_swiglu_scaled_serial_: @c nk_swiglu_plain_f32x4_neon_ where it
 *  holds, and @c nk_swiglu_carried_f32x4_neon_ otherwise. */
NUMKONG_INLINE float32x4_t nk_swiglu_scaled_f32x4_neon_(float32x4_t gate_f32x4, nk_f32_t gate_scale,
                                                        float32x4_t up_f32x4, nk_f32_t output_scale) {
    float32x4_t result_f32x4;
    if (nk_swiglu_plain_f32x4_neon_(gate_f32x4, gate_scale, up_f32x4, output_scale, &result_f32x4)) return result_f32x4;
    return nk_swiglu_carried_f32x4_neon_(gate_f32x4, gate_scale, up_f32x4, output_scale);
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
    nk_partial_load_b32x4_neon_(source, &partial_vec, count);
    return partial_vec.f32x4;
}

/** Loads @p count of at most 4 F16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE float32x4_t nk_each_load_f16x4_to_f32x4_neon_(nk_f16_t const *source, nk_size_t count) {
    if (count >= 4) return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((nk_u16_t const *)source)));
    nk_b64_vec_t partial_vec;
    nk_partial_load_b16x4_neon_(source, &partial_vec, count);
    return vcvt_f32_f16(vreinterpret_f16_u16(partial_vec.u16x4));
}

/** Loads @p count of at most 4 BF16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE float32x4_t nk_each_load_bf16x4_to_f32x4_neon_(nk_bf16_t const *source, nk_size_t count) {
    if (count >= 4) return nk_bf16x4_to_f32x4_neon_(vld1_u16((nk_u16_t const *)source));
    nk_b64_vec_t partial_vec;
    nk_partial_load_b16x4_neon_(source, &partial_vec, count);
    return nk_bf16x4_to_f32x4_neon_(partial_vec.u16x4);
}

/** Loads @p count of at most 4 E4M3 values widened to F32, zeroing the rest. */
NUMKONG_INLINE float32x4_t nk_each_load_e4m3x4_to_f32x4_neon_(nk_e4m3_t const *source, nk_size_t count) {
    nk_b32_vec_t partial_vec;
    if (count >= 4) partial_vec.u32 = vget_lane_u32(vld1_dup_u32((nk_u32_t const *)source), 0);
    else nk_partial_load_b8x4_neon_(source, &partial_vec, count);
    return nk_e4m3x4_to_f32x4_neon_(partial_vec);
}

/** Stores the first @p count of at most 4 F32 values. */
NUMKONG_INLINE void nk_each_store_f32x4_neon_(nk_f32_t *target, float32x4_t values_f32x4, nk_size_t count) {
    if (count >= 4) {
        vst1q_f32(target, values_f32x4);
        return;
    }
    nk_b128_vec_t partial_vec;
    partial_vec.f32x4 = values_f32x4;
    nk_partial_store_b32x4_neon_(&partial_vec, target, count);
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

/** One vector of cross-entropy gradients from the weights two to the power @p power_f32x4,
 *  adding the weights of the lanes in @p others_u32x4 to the target's complement: normal ones
 *  to @p others_f32x4, and smaller ones 2¹⁴⁹ higher to @p lifted_f32x4. Vectors whose powers
 *  all reach @p lowest take one more rounding in their product with @p scale, staying within
 *  2⁻¹⁴⁹ of it; the rest carry each exponent to the scale's before a single rounding. */
NUMKONG_INLINE float32x4_t nk_each_crossentropy_gradient_f32x4_neon_(
    float32x4_t power_f32x4, uint32x4_t others_u32x4, nk_f32_t scale, nk_f32_t lowest, float32x4_t scale_mantissa_f32x4,
    int32x4_t scale_exponent_i32x4, float32x4_t *others_f32x4, float32x4_t *lifted_f32x4) {
    if (vminvq_f32(power_f32x4) >= lowest) {
        float32x4_t const weight_f32x4 = nk_exp2_f32x4_neon_(power_f32x4);
        *others_f32x4 = vaddq_f32(*others_f32x4,
                                  vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(weight_f32x4), others_u32x4)));
        return vmulq_n_f32(weight_f32x4, scale);
    }
    int32x4_t whole_i32x4;
    float32x4_t const mantissa_f32x4 = nk_exp2_split_f32x4_neon_(power_f32x4, &whole_i32x4);
    uint32x4_t const small_u32x4 = vcltq_s32(whole_i32x4, vdupq_n_s32(-126));
    float32x4_t const weight_f32x4 = nk_scale_f32x4_neon_(
        mantissa_f32x4, vaddq_s32(whole_i32x4, vandq_s32(vreinterpretq_s32_u32(small_u32x4), vdupq_n_s32(149))));
    uint32x4_t const weight_u32x4 = vandq_u32(vreinterpretq_u32_f32(weight_f32x4), others_u32x4);
    *others_f32x4 = vaddq_f32(*others_f32x4, vreinterpretq_f32_u32(vbicq_u32(weight_u32x4, small_u32x4)));
    *lifted_f32x4 = vaddq_f32(*lifted_f32x4, vreinterpretq_f32_u32(vandq_u32(weight_u32x4, small_u32x4)));
    float32x4_t const gradient_f32x4 = vmulq_f32(mantissa_f32x4, scale_mantissa_f32x4);
    int32x4_t const exponent_i32x4 = vaddq_s32(whole_i32x4, scale_exponent_i32x4);
    // Exactly half the smallest subnormal keeps it, as @c nk_each_crossentropy_scale_serial_ does
    uint32x4_t const bits_u32x4 = vreinterpretq_u32_f32(gradient_f32x4);
    int32x4_t const biased_i32x4 = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(bits_u32x4, 23), vdupq_n_u32(0xFF)));
    uint32x4_t const midpoint_u32x4 = vandq_u32(
        vandq_u32(vceqzq_u32(vandq_u32(bits_u32x4, vdupq_n_u32(0x007FFFFFu))), vmvnq_u32(vceqzq_s32(biased_i32x4))),
        vceqq_s32(vaddq_s32(exponent_i32x4, biased_i32x4), vdupq_n_s32(-150 + 127)));
    uint32x4_t const smallest_u32x4 = vorrq_u32(vandq_u32(bits_u32x4, vdupq_n_u32(0x80000000u)), vdupq_n_u32(1));
    return vbslq_f32(midpoint_u32x4, vreinterpretq_f32_u32(smallest_u32x4),
                     nk_scale_f32x4_neon_(gradient_f32x4, exponent_i32x4));
}

/** One vector of cross-entropy gradients at an infinite @p gradient_scale from @p logits_f32x4:
 *  every finite logit's is infinite even when its weight rounds to zero, so presence comes from
 *  the logits, and the lanes in @p others_u32x4 that hold one mark @p present_u32x4. */
NUMKONG_INLINE float32x4_t nk_each_crossentropy_saturate_f32x4_neon_(float32x4_t logits_f32x4, uint32x4_t others_u32x4,
                                                                     nk_f32_t gradient_scale,
                                                                     uint32x4_t *present_u32x4) {
    uint32x4_t const finite_u32x4 = vcgtq_f32(logits_f32x4, vdupq_n_f32(-NUMKONG_F32_INF));
    *present_u32x4 = vorrq_u32(*present_u32x4, vandq_u32(finite_u32x4, others_u32x4));
    return vbslq_f32(finite_u32x4, vdupq_n_f32(gradient_scale), vdupq_n_f32(0.0f * gradient_scale));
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
#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_sum_f32_neon(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_add_f32_neon_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32_neon(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_scale_f32_neon_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32_neon(        //
    nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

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
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b16x4_neon_(a + i, &a_vec, n - i);
        result_vec.i16x4 = nk_scale_i16x4_neon_(a_vec.i16x4, alpha_f32x4, beta_f32x4, min_f32x4, max_f32x4);
        nk_partial_store_b16x4_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i16_neon(                //
    nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b16x4_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b16x4_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b16x4_neon_(c + i, &c_vec, n - i);
        result_vec.i16x4 = nk_fma_i16x4_neon_(a_vec.i16x4, b_vec.i16x4, c_vec.i16x4, alpha_f32, beta_f32, min_f32x4,
                                              max_f32x4);
        nk_partial_store_b16x4_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u16_neon(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b16x4_neon_(a + i, &a_vec, n - i);
        result_vec.u16x4 = nk_scale_u16x4_neon_(a_vec.u16x4, alpha_f32x4, beta_f32x4, min_f32x4, max_f32x4);
        nk_partial_store_b16x4_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u16_neon(                //
    nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b16x4_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b16x4_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b16x4_neon_(c + i, &c_vec, n - i);
        result_vec.u16x4 = nk_fma_u16x4_neon_(a_vec.u16x4, b_vec.u16x4, c_vec.u16x4, alpha_f32, beta_f32, min_f32x4,
                                              max_f32x4);
        nk_partial_store_b16x4_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i32_neon(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_add_f64_neon_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64_neon(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_scale_f64_neon_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64_neon(        //
    nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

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
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_sum_e4m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i)));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_sum_e4m3x8_neon_(a_vec.u8x8, b_vec.u8x8);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_sum_e5m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i)));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_sum_e5m2x8_neon_(a_vec.u8x8, b_vec.u8x8);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e4m3_neon(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_e4m3x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_e4m3x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e5m2_neon(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_e5m2x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_e5m2x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_e4m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_e4m3x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_e5m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_e5m2x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i,
                nk_fma_e4m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_neon_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_e4m3x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i,
                nk_fma_e5m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_neon_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_e5m2x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f16_neon(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b16x8_neon_(a + i, &a_vec, n - i);
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(a_vec.u16x8);
        result_vec.u16x8 = vreinterpretq_u16_f16(nk_scale_f16x8_neon_(a_f16x8, alpha_f32x4, beta_f32x4));
        nk_partial_store_b16x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b16x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b16x8_neon_(b + i, &b_vec, n - i);
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(a_vec.u16x8);
        float16x8_t b_f16x8 = vreinterpretq_f16_u16(b_vec.u16x8);
        result_vec.u16x8 = vreinterpretq_u16_f16(nk_blend_f16x8_neon_(a_f16x8, b_f16x8, alpha_f32x4, beta_f32x4));
        nk_partial_store_b16x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b16x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b16x8_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b16x8_neon_(c + i, &c_vec, n - i);
        float16x8_t a_f16x8 = vreinterpretq_f16_u16(a_vec.u16x8);
        float16x8_t b_f16x8 = vreinterpretq_f16_u16(b_vec.u16x8);
        float16x8_t c_f16x8 = vreinterpretq_f16_u16(c_vec.u16x8);
        result_vec.u16x8 = vreinterpretq_u16_f16(
            nk_fma_f16x8_neon_(a_f16x8, b_f16x8, c_f16x8, alpha_f32x4, beta_f32x4));
        nk_partial_store_b16x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32c_neon(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b8x16_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x16_neon_(b + i, &b_vec, n - i);
        result_vec.u8x16 = vqaddq_u8(a_vec.u8x16, b_vec.u8x16);
        nk_partial_store_b8x16_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
        nk_partial_load_b8x16_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x16_neon_(b + i, &b_vec, n - i);
        result_vec.i8x16 = vqaddq_s8(a_vec.i8x16, b_vec.i8x16);
        nk_partial_store_b8x16_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u8_neon(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_u8x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_u8x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_u8_neon(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_u8x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_u8x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i8_neon(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_s8(result + i, nk_scale_i8x8_neon_(vld1_s8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        result_vec.i8x8 = nk_scale_i8x8_neon_(a_vec.i8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_s8(result + i, nk_blend_i8x8_neon_(vld1_s8(a + i), vld1_s8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.i8x8 = nk_blend_i8x8_neon_(a_vec.i8x8, b_vec.i8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

/** Stores @p count of at most 4 F32 values narrowed to E4M3. */
NUMKONG_INLINE void nk_each_store_f32x4_to_e4m3x4_neon_(nk_e4m3_t *target, float32x4_t values_f32x4, nk_size_t count) {
    nk_b32_vec_t const result_vec = nk_f32x4_to_e4m3x4_neon_(values_f32x4);
    if (count >= 4) vst1_lane_u32((nk_u32_t *)target, vdup_n_u32(result_vec.u32), 0);
    else nk_partial_store_b8x4_neon_(&result_vec, target, count);
}

/** The rows of @c nk_each_swiglu_e4m3_neon from @p row and @p column on by the direct formula,
 *  call-free, so its constants stay in registers. Stops at the first vector that needs the carried
 *  path, returning zero with its position. */
NUMKONG_OUTLINED int nk_each_swiglu_e4m3_plain_neon_(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                     nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                     nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                     nk_f32_t output_scale, nk_f32_t widest, nk_size_t *row,
                                                     nk_size_t *column) {
    for (nk_size_t row_index = *row; row_index != rows; ++row_index) {
        nk_e4m3_t const *gate_row = (nk_e4m3_t const *)nk_advance_bytes_const_(gate, row_index * gate_stride);
        nk_e4m3_t const *up_row = up ? (nk_e4m3_t const *)nk_advance_bytes_const_(up, row_index * up_stride)
                                     : NUMKONG_NULL;
        nk_e4m3_t *y_row = (nk_e4m3_t *)nk_advance_bytes_(y, row_index * y_stride);
        for (nk_size_t index = row_index == *row ? *column : 0; index < columns; index += 4) {
            nk_size_t const count = columns - index;
            float32x4_t const gate_f32x4 = nk_each_load_e4m3x4_to_f32x4_neon_(gate_row + index, count);
            float32x4_t const up_f32x4 = up_row ? nk_each_load_e4m3x4_to_f32x4_neon_(up_row + index, count)
                                                : vdupq_n_f32(1);
            float32x4_t const scaled_f32x4 = vmulq_n_f32(gate_f32x4, gate_scale);
            float32x4_t product_f32x4;
            if (!vminvq_u32(
                    nk_swiglu_plain_lanes_f32x4_neon_(gate_f32x4, scaled_f32x4, up_f32x4, widest, &product_f32x4)))
                return *row = row_index, *column = index, 0;
            nk_each_store_f32x4_to_e4m3x4_neon_(
                y_row + index, nk_swiglu_plain_values_f32x4_neon_(scaled_f32x4, product_f32x4, output_scale), count);
        }
    }
    return 1;
}

#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_neon(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const widest = nk_swiglu_plain_widest_neon_(gate_scale, output_scale);
    nk_size_t row = 0, column = 0;
    // Plain vectors run until one needs the carried path, which takes only that vector
    while (columns && row != rows) {
        if (widest != 0 && nk_each_swiglu_e4m3_plain_neon_(gate, up, y, rows, columns, gate_stride, up_stride, y_stride,
                                                           gate_scale, output_scale, widest, &row, &column))
            break;
        nk_e4m3_t const *gate_row = (nk_e4m3_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_e4m3_t const *up_row = up ? (nk_e4m3_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_size_t const count = columns - column;
        float32x4_t const up_f32x4 = up_row ? nk_each_load_e4m3x4_to_f32x4_neon_(up_row + column, count)
                                            : vdupq_n_f32(1);
        nk_each_store_f32x4_to_e4m3x4_neon_(
            (nk_e4m3_t *)nk_advance_bytes_(y, row * y_stride) + column,
            nk_swiglu_carried_f32x4_neon_(nk_each_load_e4m3x4_to_f32x4_neon_(gate_row + column, count), gate_scale,
                                          up_f32x4, output_scale),
            count);
        column += 4;
        if (column >= columns) column = 0, ++row;
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

/** Stores @p count of at most 4 F32 values narrowed to F16. */
NUMKONG_INLINE void nk_each_store_f32x4_to_f16x4_neon_(nk_f16_t *target, float32x4_t values_f32x4, nk_size_t count) {
    nk_b64_vec_t result_vec;
    result_vec.u16x4 = vreinterpret_u16_f16(vcvt_f16_f32(values_f32x4));
    if (count >= 4) vst1_u16((nk_u16_t *)target, result_vec.u16x4);
    else nk_partial_store_b16x4_neon_(&result_vec, target, count);
}

/** The rows of @c nk_each_swiglu_f16_neon from @p row and @p column on by the direct formula,
 *  call-free, so its constants stay in registers. Stops at the first vector that needs the carried
 *  path, returning zero with its position. */
NUMKONG_OUTLINED int nk_each_swiglu_f16_plain_neon_(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_f32_t widest, nk_size_t *row,
                                                    nk_size_t *column) {
    for (nk_size_t row_index = *row; row_index != rows; ++row_index) {
        nk_f16_t const *gate_row = (nk_f16_t const *)nk_advance_bytes_const_(gate, row_index * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)nk_advance_bytes_const_(up, row_index * up_stride)
                                    : NUMKONG_NULL;
        nk_f16_t *y_row = (nk_f16_t *)nk_advance_bytes_(y, row_index * y_stride);
        for (nk_size_t index = row_index == *row ? *column : 0; index < columns; index += 4) {
            nk_size_t const count = columns - index;
            float32x4_t const gate_f32x4 = nk_each_load_f16x4_to_f32x4_neon_(gate_row + index, count);
            float32x4_t const up_f32x4 = up_row ? nk_each_load_f16x4_to_f32x4_neon_(up_row + index, count)
                                                : vdupq_n_f32(1);
            float32x4_t const scaled_f32x4 = vmulq_n_f32(gate_f32x4, gate_scale);
            float32x4_t product_f32x4;
            if (!vminvq_u32(
                    nk_swiglu_plain_lanes_f32x4_neon_(gate_f32x4, scaled_f32x4, up_f32x4, widest, &product_f32x4)))
                return *row = row_index, *column = index, 0;
            nk_each_store_f32x4_to_f16x4_neon_(
                y_row + index, nk_swiglu_plain_values_f32x4_neon_(scaled_f32x4, product_f32x4, output_scale), count);
        }
    }
    return 1;
}

#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_swiglu_f16_neon(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const widest = nk_swiglu_plain_widest_neon_(gate_scale, output_scale);
    nk_size_t row = 0, column = 0;
    // Plain vectors run until one needs the carried path, which takes only that vector
    while (columns && row != rows) {
        if (widest != 0 && nk_each_swiglu_f16_plain_neon_(gate, up, y, rows, columns, gate_stride, up_stride, y_stride,
                                                          gate_scale, output_scale, widest, &row, &column))
            break;
        nk_f16_t const *gate_row = (nk_f16_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_size_t const count = columns - column;
        float32x4_t const up_f32x4 = up_row ? nk_each_load_f16x4_to_f32x4_neon_(up_row + column, count)
                                            : vdupq_n_f32(1);
        nk_each_store_f32x4_to_f16x4_neon_(
            (nk_f16_t *)nk_advance_bytes_(y, row * y_stride) + column,
            nk_swiglu_carried_f32x4_neon_(nk_each_load_f16x4_to_f32x4_neon_(gate_row + column, count), gate_scale,
                                          up_f32x4, output_scale),
            count);
        column += 4;
        if (column >= columns) column = 0, ++row;
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

/** Stores @p count of at most 4 F32 values narrowed to BF16. */
NUMKONG_INLINE void nk_each_store_f32x4_to_bf16x4_neon_(nk_bf16_t *target, float32x4_t values_f32x4, nk_size_t count) {
    nk_b64_vec_t result_vec;
    result_vec.u16x4 = nk_f32x4_to_bf16x4_neon_(values_f32x4);
    if (count >= 4) vst1_u16((nk_u16_t *)target, result_vec.u16x4);
    else nk_partial_store_b16x4_neon_(&result_vec, target, count);
}

/** The rows of @c nk_each_swiglu_bf16_neon from @p row and @p column on by the direct formula,
 *  call-free, so its constants stay in registers. Stops at the first vector that needs the carried
 *  path, returning zero with its position. */
NUMKONG_OUTLINED int nk_each_swiglu_bf16_plain_neon_(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                     nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                     nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                     nk_f32_t output_scale, nk_f32_t widest, nk_size_t *row,
                                                     nk_size_t *column) {
    for (nk_size_t row_index = *row; row_index != rows; ++row_index) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)nk_advance_bytes_const_(gate, row_index * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)nk_advance_bytes_const_(up, row_index * up_stride)
                                     : NUMKONG_NULL;
        nk_bf16_t *y_row = (nk_bf16_t *)nk_advance_bytes_(y, row_index * y_stride);
        for (nk_size_t index = row_index == *row ? *column : 0; index < columns; index += 4) {
            nk_size_t const count = columns - index;
            float32x4_t const gate_f32x4 = nk_each_load_bf16x4_to_f32x4_neon_(gate_row + index, count);
            float32x4_t const up_f32x4 = up_row ? nk_each_load_bf16x4_to_f32x4_neon_(up_row + index, count)
                                                : vdupq_n_f32(1);
            float32x4_t const scaled_f32x4 = vmulq_n_f32(gate_f32x4, gate_scale);
            float32x4_t product_f32x4;
            if (!vminvq_u32(
                    nk_swiglu_plain_lanes_f32x4_neon_(gate_f32x4, scaled_f32x4, up_f32x4, widest, &product_f32x4)))
                return *row = row_index, *column = index, 0;
            nk_each_store_f32x4_to_bf16x4_neon_(
                y_row + index, nk_swiglu_plain_values_f32x4_neon_(scaled_f32x4, product_f32x4, output_scale), count);
        }
    }
    return 1;
}

#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_swiglu_bf16_neon(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const widest = nk_swiglu_plain_widest_neon_(gate_scale, output_scale);
    nk_size_t row = 0, column = 0;
    // Plain vectors run until one needs the carried path, which takes only that vector
    while (columns && row != rows) {
        if (widest != 0 && nk_each_swiglu_bf16_plain_neon_(gate, up, y, rows, columns, gate_stride, up_stride, y_stride,
                                                           gate_scale, output_scale, widest, &row, &column))
            break;
        nk_bf16_t const *gate_row = (nk_bf16_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_size_t const count = columns - column;
        float32x4_t const up_f32x4 = up_row ? nk_each_load_bf16x4_to_f32x4_neon_(up_row + column, count)
                                            : vdupq_n_f32(1);
        nk_each_store_f32x4_to_bf16x4_neon_(
            (nk_bf16_t *)nk_advance_bytes_(y, row * y_stride) + column,
            nk_swiglu_carried_f32x4_neon_(nk_each_load_bf16x4_to_f32x4_neon_(gate_row + column, count), gate_scale,
                                          up_f32x4, output_scale),
            count);
        column += 4;
        if (column >= columns) column = 0, ++row;
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

/** SwiGLU over up to 16 columns of row @p row from @p column on through the per-vector choice
 *  in @c nk_swiglu_scaled_f32x4_neon_ , outlined so the plain loops beside it make no call. */
NUMKONG_OUTLINED void nk_each_swiglu_f32_block_neon_(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y,
                                                     nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                     nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                     nk_size_t row, nk_size_t column) {
    nk_f32_t const *gate_row = (nk_f32_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
    nk_f32_t const *up_row = up ? (nk_f32_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
    nk_f32_t *y_row = (nk_f32_t *)nk_advance_bytes_(y, row * y_stride);
    nk_size_t const end = columns - column < 16 ? columns : column + 16;
    for (nk_size_t index = column; index < end; index += 4) {
        nk_size_t const count = end - index;
        float32x4_t const up_f32x4 = up_row ? nk_each_load_f32x4_neon_(up_row + index, count) : vdupq_n_f32(1);
        nk_each_store_f32x4_neon_(y_row + index,
                                  nk_swiglu_scaled_f32x4_neon_(nk_each_load_f32x4_neon_(gate_row + index, count),
                                                               gate_scale, up_f32x4, output_scale),
                                  count);
    }
}

/** The plain rows of @c nk_each_swiglu_f32_neon from @p row and @p column on, 16 columns per check:
 *  the four vectors' limits fold into one branch, so the compares stay off the FMAs' path. Stops at
 *  the first block that needs the carried path, returning zero with its position. */
NUMKONG_OUTLINED int nk_each_swiglu_f32_plain_neon_(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_f32_t widest, nk_size_t *row,
                                                    nk_size_t *column) {
    for (nk_size_t row_index = *row; row_index != rows; ++row_index) {
        nk_f32_t const *gate_row = (nk_f32_t const *)nk_advance_bytes_const_(gate, row_index * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)nk_advance_bytes_const_(up, row_index * up_stride)
                                    : NUMKONG_NULL;
        nk_f32_t *y_row = (nk_f32_t *)nk_advance_bytes_(y, row_index * y_stride);
        nk_size_t index = row_index == *row ? *column : 0;
        for (; index + 16 <= columns; index += 16) {
            float32x4_t scaled_f32x4[4], up_f32x4[4], product_f32x4[4];
            uint32x4_t plain_u32x4 = vdupq_n_u32(0xFFFFFFFFu);
            for (int part = 0; part != 4; ++part) {
                float32x4_t const gate_f32x4 = vld1q_f32(gate_row + index + 4 * part);
                scaled_f32x4[part] = vmulq_n_f32(gate_f32x4, gate_scale);
                up_f32x4[part] = up_row ? vld1q_f32(up_row + index + 4 * part) : vdupq_n_f32(1);
                plain_u32x4 = vandq_u32(
                    plain_u32x4, nk_swiglu_plain_lanes_f32x4_neon_(gate_f32x4, scaled_f32x4[part], up_f32x4[part],
                                                                   widest, &product_f32x4[part]));
            }
            if (!vminvq_u32(plain_u32x4)) return *row = row_index, *column = index, 0;
            for (int part = 0; part != 4; ++part)
                vst1q_f32(y_row + index + 4 * part,
                          nk_swiglu_plain_values_f32x4_neon_(scaled_f32x4[part], product_f32x4[part], output_scale));
        }
        for (; index < columns; index += 4) {
            nk_size_t const count = columns - index;
            float32x4_t const gate_f32x4 = nk_each_load_f32x4_neon_(gate_row + index, count);
            float32x4_t const up_f32x4 = up_row ? nk_each_load_f32x4_neon_(up_row + index, count) : vdupq_n_f32(1);
            float32x4_t const scaled_f32x4 = vmulq_n_f32(gate_f32x4, gate_scale);
            float32x4_t product_f32x4;
            if (!vminvq_u32(
                    nk_swiglu_plain_lanes_f32x4_neon_(gate_f32x4, scaled_f32x4, up_f32x4, widest, &product_f32x4)))
                return *row = row_index, *column = index, 0;
            nk_each_store_f32x4_neon_(
                y_row + index, nk_swiglu_plain_values_f32x4_neon_(scaled_f32x4, product_f32x4, output_scale), count);
        }
    }
    return 1;
}

#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_swiglu_f32_neon(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const widest = nk_swiglu_plain_widest_neon_(gate_scale, output_scale);
    nk_size_t row = 0, column = 0;
    // Plain blocks run until one needs the carried path, which takes only that block
    while (columns && row != rows) {
        if (widest != 0 && nk_each_swiglu_f32_plain_neon_(gate, up, y, rows, columns, gate_stride, up_stride, y_stride,
                                                          gate_scale, output_scale, widest, &row, &column))
            break;
        nk_each_swiglu_f32_block_neon_(gate, up, y, columns, gate_stride, up_stride, y_stride, gate_scale, output_scale,
                                       row, column);
        column += 16;
        if (column >= columns) column = 0, ++row;
    }
    return nk_success_k;
}

/** Scales one row of @p columns E4M3 values by @p inv_rms and the optional @p gamma. */
NUMKONG_INLINE void nk_each_rmsnorm_e4m3_row_neon_(nk_e4m3_t const *input, nk_f32_t const *gamma, nk_e4m3_t *output,
                                                   nk_size_t columns, nk_f32_t inv_rms) {
    for (nk_size_t c = 0; c < columns; c += 4) {
        nk_size_t count = columns - c;
        nk_b32_vec_t input_vec, result_vec;
        if (count >= 4) input_vec.u32 = vget_lane_u32(vld1_dup_u32((nk_u32_t const *)(input + c)), 0);
        else nk_partial_load_b8x4_neon_(input + c, &input_vec, count);
        float32x4_t result_f32x4 = vmulq_n_f32(nk_e4m3x4_to_f32x4_neon_(input_vec), inv_rms);
        if (gamma) {
            nk_b128_vec_t gamma_vec;
            if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
            else nk_partial_load_b32x4_neon_(gamma + c, &gamma_vec, count);
            result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
        }
        result_vec = nk_f32x4_to_e4m3x4_neon_(result_f32x4);
        if (count >= 4) vst1_lane_u32((nk_u32_t *)(output + c), vdup_n_u32(result_vec.u32), 0);
        else nk_partial_store_b8x4_neon_(&result_vec, output + c, count);
    }
}

NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_neon(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_e4m3_t const *input = (nk_e4m3_t const *)nk_advance_bytes_const_(x, r * x_stride) + group * columns;
            nk_e4m3_t *output = (nk_e4m3_t *)nk_advance_bytes_(y, r * y_stride) + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width.
            for (nk_size_t c = 0; c < columns; c += 64) {
                nk_size_t count = columns - c < 64 ? columns - c : 64;
                nk_f32_t partial_sum, partial_sumsq;
                nk_reduce_moments_contiguous_e4m3_neon_(input + c, count, &partial_sum, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const inv_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon);
            nk_each_rmsnorm_e4m3_row_neon_(input, gamma, output, columns, inv_rms);
        }
    }
    return nk_success_k;
}

/** Scales one row of @p columns F16 values by @p inv_rms and the optional @p gamma. */
NUMKONG_INLINE void nk_each_rmsnorm_f16_row_neon_(nk_f16_t const *input, nk_f32_t const *gamma, nk_f16_t *output,
                                                  nk_size_t columns, nk_f32_t inv_rms) {
    for (nk_size_t c = 0; c < columns; c += 4) {
        nk_size_t count = columns - c;
        nk_b64_vec_t input_vec, result_vec;
        if (count >= 4) input_vec.u16x4 = vld1_u16((nk_u16_t const *)(input + c));
        else nk_partial_load_b16x4_neon_(input + c, &input_vec, count);
        float32x4_t result_f32x4 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(input_vec.u16x4)), inv_rms);
        if (gamma) {
            nk_b128_vec_t gamma_vec;
            if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
            else nk_partial_load_b32x4_neon_(gamma + c, &gamma_vec, count);
            result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
        }
        result_vec.u16x4 = vreinterpret_u16_f16(vcvt_f16_f32(result_f32x4));
        if (count >= 4) vst1_u16((nk_u16_t *)(output + c), result_vec.u16x4);
        else nk_partial_store_b16x4_neon_(&result_vec, output + c, count);
    }
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f16_neon(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f16_t const *input = (nk_f16_t const *)nk_advance_bytes_const_(x, r * x_stride) + group * columns;
            nk_f16_t *output = (nk_f16_t *)nk_advance_bytes_(y, r * y_stride) + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width.
            for (nk_size_t c = 0; c < columns; c += 64) {
                nk_size_t count = columns - c < 64 ? columns - c : 64;
                nk_f32_t partial_sum, partial_sumsq;
                nk_reduce_moments_contiguous_f16_neon_(input + c, count, &partial_sum, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const inv_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon);
            nk_each_rmsnorm_f16_row_neon_(input, gamma, output, columns, inv_rms);
        }
    }
    return nk_success_k;
}

/** Sums the squares of @p columns BF16 values, each multiplied by @p scale first. */
NUMKONG_INLINE nk_f32_t nk_each_sumsq_bf16_neon_(nk_bf16_t const *input, nk_size_t columns, nk_f32_t scale) {
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
    for (nk_size_t c = 0; c < columns; c += 4) {
        nk_b64_vec_t input_vec;
        if (columns - c >= 4) input_vec.u16x4 = vld1_u16((nk_u16_t const *)(input + c));
        else nk_partial_load_b16x4_neon_(input + c, &input_vec, columns - c);
        float32x4_t const value_f32x4 = vmulq_n_f32(nk_bf16x4_to_f32x4_neon_(input_vec.u16x4), scale);
        sum_f32x4 = vfmaq_f32(sum_f32x4, value_f32x4, value_f32x4);
    }
    return vaddvq_f32(sum_f32x4);
}

/** Scales one row of @p columns BF16 values by @p inv_rms and the optional @p gamma. */
NUMKONG_INLINE void nk_each_rmsnorm_bf16_row_neon_(nk_bf16_t const *input, nk_f32_t const *gamma, nk_bf16_t *output,
                                                   nk_size_t columns, nk_f32_t scale, nk_f32_t inv_rms) {
    for (nk_size_t c = 0; c < columns; c += 4) {
        nk_size_t count = columns - c;
        nk_b64_vec_t input_vec, result_vec;
        if (count >= 4) input_vec.u16x4 = vld1_u16((nk_u16_t const *)(input + c));
        else nk_partial_load_b16x4_neon_(input + c, &input_vec, count);
        float32x4_t result_f32x4 = vmulq_n_f32(vmulq_n_f32(nk_bf16x4_to_f32x4_neon_(input_vec.u16x4), scale), inv_rms);
        if (gamma) {
            nk_b128_vec_t gamma_vec;
            if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
            else nk_partial_load_b32x4_neon_(gamma + c, &gamma_vec, count);
            result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
        }
        result_vec.u16x4 = nk_f32x4_to_bf16x4_neon_(result_f32x4);
        if (count >= 4) vst1_u16((nk_u16_t *)(output + c), result_vec.u16x4);
        else nk_partial_store_b16x4_neon_(&result_vec, output + c, count);
    }
}

NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_neon(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_bf16_t const *input = (nk_bf16_t const *)nk_advance_bytes_const_(x, r * x_stride) + group * columns;
            nk_bf16_t *output = (nk_bf16_t *)nk_advance_bytes_(y, r * y_stride) + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width.
            for (nk_size_t c = 0; c < columns; c += 64) {
                nk_size_t count = columns - c < 64 ? columns - c : 64;
                nk_f32_t partial_sumsq;
                nk_dot_bf16_through_f32_neon_(input + c, input + c, count, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_bf16_neon_(input, columns, scale);
            nk_f32_t const inv_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon * scale * scale);
            nk_each_rmsnorm_bf16_row_neon_(input, gamma, output, columns, scale, inv_rms);
        }
    }
    return nk_success_k;
}

/** Scales one row of @p columns F32 values by @p prescale, then @p factor, and the optional
 *  @p gamma. */
NUMKONG_INLINE void nk_each_rmsnorm_f32_row_neon_(nk_f32_t const *input, nk_f32_t const *gamma, nk_f32_t *output,
                                                  nk_size_t columns, nk_f32_t prescale, nk_f32_t factor) {
    for (nk_size_t c = 0; c < columns; c += 4) {
        nk_size_t count = columns - c;
        nk_b128_vec_t input_vec, result_vec;
        if (count >= 4) input_vec.f32x4 = vld1q_f32(input + c);
        else nk_partial_load_b32x4_neon_(input + c, &input_vec, count);
        float32x4_t result_f32x4 = vmulq_n_f32(vmulq_n_f32(input_vec.f32x4, prescale), factor);
        if (gamma) {
            nk_b128_vec_t gamma_vec;
            if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
            else nk_partial_load_b32x4_neon_(gamma + c, &gamma_vec, count);
            result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
        }
        result_vec.f32x4 = result_f32x4;
        if (count >= 4) vst1q_f32(output + c, result_vec.f32x4);
        else nk_partial_store_b32x4_neon_(&result_vec, output + c, count);
    }
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f32_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *src = (nk_f32_t const *)nk_advance_bytes_const_(x, r * x_stride);
        nk_f32_t *dst = (nk_f32_t *)nk_advance_bytes_(y, r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *input = src + group * columns;
            nk_f32_t *output = dst + group * columns;
            nk_f64_t sum, sumsq;
            nk_reduce_moments_contiguous_f32_neon_(input, columns, &sum, &sumsq);
            nk_f32_t prescale, factor;
            nk_each_prescale_f32_serial_(nk_rsqrt_f64_serial_(sumsq / (nk_f64_t)columns + epsilon), &prescale, &factor);
            nk_each_rmsnorm_f32_row_neon_(input, gamma, output, columns, prescale, factor);
        }
    }
    return nk_success_k;
}

/** Sums the squares of @p count F32 values, each multiplied by @p scale first, in F32 FMA lanes. */
NUMKONG_INLINE nk_f32_t nk_each_sumsq_f32_neon_(nk_f32_t const *data, nk_size_t count, nk_f32_t scale) {
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
    nk_size_t i = 0;

    for (; i + 4 <= count; i += 4) {
        float32x4_t const data_f32x4 = vmulq_n_f32(vld1q_f32(data + i), scale);
        sum_f32x4 = vfmaq_f32(sum_f32x4, data_f32x4, data_f32x4);
    }
    nk_f32_t sum = vaddvq_f32(sum_f32x4);

    for (; i < count; ++i) sum += (data[i] * scale) * (data[i] * scale);
    return sum;
}

/** Sums the squares of @p count F64 values, each multiplied by @p scale first, in F64 FMA lanes. */
NUMKONG_INLINE nk_f64_t nk_each_sumsq_f64_neon_(nk_f64_t const *data, nk_size_t count, nk_f64_t scale) {
    float64x2_t sum_f64x2 = vdupq_n_f64(0);
    nk_size_t i = 0;
    for (; i + 2 <= count; i += 2) {
        float64x2_t const data_f64x2 = vmulq_n_f64(vld1q_f64(data + i), scale);
        sum_f64x2 = vfmaq_f64(sum_f64x2, data_f64x2, data_f64x2);
    }
    nk_f64_t sum = vaddvq_f64(sum_f64x2);
    for (; i < count; ++i) sum += (data[i] * scale) * (data[i] * scale);
    return sum;
}

NUMKONG_API nk_status_t nk_each_rmscast_bf16_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *input = (nk_f32_t const *)nk_advance_bytes_const_(x, r * x_stride) + group * columns;
            nk_bf16_t *output = (nk_bf16_t *)nk_advance_bytes_(y, r * y_stride) + group * columns;
            nk_f32_t sumsq = nk_each_sumsq_f32_neon_(input, columns, 1);
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_f32_neon_(input, columns, scale);
            nk_f32_t const inverse_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon * scale * scale);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b128_vec_t input_vec;
                nk_b64_vec_t result_vec;
                if (count >= 4) input_vec.f32x4 = vld1q_f32(input + c);
                else nk_partial_load_b32x4_neon_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(vmulq_n_f32(input_vec.f32x4, scale), inverse_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_neon_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec.u16x4 = nk_f32x4_to_bf16x4_neon_(result_f32x4);
                if (count >= 4) vst1_u16((nk_u16_t *)(output + c), result_vec.u16x4);
                else nk_partial_store_b16x4_neon_(&result_vec, output + c, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f16_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *input = (nk_f32_t const *)nk_advance_bytes_const_(x, r * x_stride) + group * columns;
            nk_f16_t *output = (nk_f16_t *)nk_advance_bytes_(y, r * y_stride) + group * columns;
            nk_f32_t sumsq = nk_each_sumsq_f32_neon_(input, columns, 1);
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_f32_neon_(input, columns, scale);
            nk_f32_t const inverse_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon * scale * scale);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b128_vec_t input_vec;
                nk_b64_vec_t result_vec;
                if (count >= 4) input_vec.f32x4 = vld1q_f32(input + c);
                else nk_partial_load_b32x4_neon_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(vmulq_n_f32(input_vec.f32x4, scale), inverse_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_neon_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec.u16x4 = vreinterpret_u16_f16(vcvt_f16_f32(result_f32x4));
                if (count >= 4) vst1_u16((nk_u16_t *)(output + c), result_vec.u16x4);
                else nk_partial_store_b16x4_neon_(&result_vec, output + c, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_e4m3_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *input = (nk_f32_t const *)nk_advance_bytes_const_(x, r * x_stride) + group * columns;
            nk_e4m3_t *output = (nk_e4m3_t *)nk_advance_bytes_(y, r * y_stride) + group * columns;
            nk_f32_t sumsq = nk_each_sumsq_f32_neon_(input, columns, 1);
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_f32_neon_(input, columns, scale);
            nk_f32_t const inverse_rms = nk_rsqrt_f32_neon_(sumsq / (nk_f32_t)columns + epsilon * scale * scale);
            for (nk_size_t c = 0; c < columns; c += 4) {
                nk_size_t count = columns - c;
                nk_b128_vec_t input_vec;
                nk_b32_vec_t result_vec;
                if (count >= 4) input_vec.f32x4 = vld1q_f32(input + c);
                else nk_partial_load_b32x4_neon_(input + c, &input_vec, count);
                float32x4_t result_f32x4 = vmulq_n_f32(vmulq_n_f32(input_vec.f32x4, scale), inverse_rms);
                if (gamma) {
                    nk_b128_vec_t gamma_vec;
                    if (count >= 4) gamma_vec.f32x4 = vld1q_f32(gamma + c);
                    else nk_partial_load_b32x4_neon_(gamma + c, &gamma_vec, count);
                    result_f32x4 = vmulq_f32(result_f32x4, gamma_vec.f32x4);
                }
                result_vec = nk_f32x4_to_e4m3x4_neon_(result_f32x4);
                if (count >= 4) vst1_lane_u32((nk_u32_t *)(output + c), vdup_n_u32(result_vec.u32), 0);
                else nk_partial_store_b8x4_neon_(&result_vec, output + c, count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f32_neon(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f64_t const *input = (nk_f64_t const *)nk_advance_bytes_const_(x, r * x_stride) + group * columns;
            nk_f32_t *output = (nk_f32_t *)nk_advance_bytes_(y, r * y_stride) + group * columns;
            nk_f64_t sumsq = nk_each_sumsq_f64_neon_(input, columns, 1);
            nk_f64_t const scale = nk_each_rms_scale_f64_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_f64_neon_(input, columns, scale);
            nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sumsq / (nk_f64_t)columns + epsilon * scale * scale);
            nk_size_t c = 0;
            for (; c + 4 <= columns; c += 4) {
                float64x2_t low_f64x2 = vmulq_n_f64(vmulq_n_f64(vld1q_f64(input + c), scale), inverse_rms);
                float64x2_t high_f64x2 = vmulq_n_f64(vmulq_n_f64(vld1q_f64(input + c + 2), scale), inverse_rms);
                if (gamma) {
                    float32x4_t const gamma_f32x4 = vld1q_f32(gamma + c);
                    low_f64x2 = vmulq_f64(low_f64x2, vcvt_f64_f32(vget_low_f32(gamma_f32x4)));
                    high_f64x2 = vmulq_f64(high_f64x2, vcvt_high_f64_f32(gamma_f32x4));
                }
                vst1q_f32(output + c, vcvt_high_f32_f64(vcvt_f32_f64(low_f64x2), high_f64x2));
            }
            for (; c != columns; ++c)
                output[c] = (nk_f32_t)(input[c] * scale * inverse_rms * (gamma ? gamma[c] : 1.0f));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u8_neon(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_fma_u8x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_neon_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_u8x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_s8(result + i, nk_fma_i8x8_neon_(vld1_s8(a + i), vld1_s8(b + i), vld1_s8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_neon_(c + i, &c_vec, n - i);
        result_vec.i8x8 = nk_fma_i8x8_neon_(a_vec.i8x8, b_vec.i8x8, c_vec.i8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_sum_e2m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i)));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_sum_e2m3x8_neon_(a_vec.u8x8, b_vec.u8x8);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e2m3_neon(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e2m3_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_e2m3x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_e2m3x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_e2m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_e2m3x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i,
                nk_fma_e2m3x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_neon_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_e2m3x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_sum_e3m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i)));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_sum_e3m2x8_neon_(a_vec.u8x8, b_vec.u8x8);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e3m2_neon(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e3m2_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) vst1_u8(result + i, nk_scale_e3m2x8_neon_(vld1_u8(a + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        result_vec.u8x8 = nk_scale_e3m2x8_neon_(a_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i, nk_blend_e3m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        result_vec.u8x8 = nk_blend_e3m2x8_neon_(a_vec.u8x8, b_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t alpha_f32x4 = vdupq_n_f32(*alpha);
    float32x4_t beta_f32x4 = vdupq_n_f32(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1_u8(result + i,
                nk_fma_e3m2x8_neon_(vld1_u8(a + i), vld1_u8(b + i), vld1_u8(c + i), alpha_f32x4, beta_f32x4));
    if (i < n) {
        nk_b64_vec_t a_vec, b_vec, c_vec, result_vec;
        nk_partial_load_b8x8_neon_(a + i, &a_vec, n - i);
        nk_partial_load_b8x8_neon_(b + i, &b_vec, n - i);
        nk_partial_load_b8x8_neon_(c + i, &c_vec, n - i);
        result_vec.u8x8 = nk_fma_e3m2x8_neon_(a_vec.u8x8, b_vec.u8x8, c_vec.u8x8, alpha_f32x4, beta_f32x4);
        nk_partial_store_b8x8_neon_(&result_vec, result + i, n - i);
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
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gate_row = (nk_f32_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)nk_advance_bytes_(gate_gradient, row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)nk_advance_bytes_(up_gradient, row * up_gradient_stride)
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
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f16_t const *gate_row = (nk_f16_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)nk_advance_bytes_(gate_gradient, row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)nk_advance_bytes_(up_gradient, row * up_gradient_stride)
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
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)nk_advance_bytes_(gate_gradient, row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)nk_advance_bytes_(up_gradient, row * up_gradient_stride)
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
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
            x_vectors[vector] = (nk_f32_t const *)nk_advance_bytes_const_(x, row * x_stride) + offset;
            y_gradient_vectors[vector] =
                (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride) + offset;
            x_gradient_vectors[vector] = (nk_f32_t *)nk_advance_bytes_(x_gradient, row * x_gradient_stride) + offset;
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
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
            x_vectors[vector] = (nk_f16_t const *)nk_advance_bytes_const_(x, row * x_stride) + offset;
            y_gradient_vectors[vector] =
                (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride) + offset;
            x_gradient_vectors[vector] = (nk_f32_t *)nk_advance_bytes_(x_gradient, row * x_gradient_stride) + offset;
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
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
            x_vectors[vector] = (nk_bf16_t const *)nk_advance_bytes_const_(x, row * x_stride) + offset;
            y_gradient_vectors[vector] =
                (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride) + offset;
            x_gradient_vectors[vector] = (nk_f32_t *)nk_advance_bytes_(x_gradient, row * x_gradient_stride) + offset;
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
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t const log2e_f32x4 = vdupq_n_f32(NUMKONG_F32_LOG2E_);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *logits_row = (nk_f32_t const *)nk_advance_bytes_const_(logits, row * logits_stride);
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
        nk_f32_t *gradient_row = (nk_f32_t *)nk_advance_bytes_(logits_gradient, row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column < classes; column += 4)
                nk_each_store_f32x4_neon_(gradient_row + column, vdupq_n_f32(0), classes - column);
            continue;
        }
        nk_u32_t const lane_indices[4] = {0, 1, 2, 3};
        uint32x4_t const lanes_u32x4 = vld1q_u32(lane_indices);
        if (nk_f32_is_finite_serial_(maximum) &&
            (gradient_scale == NUMKONG_F32_INF || gradient_scale == -NUMKONG_F32_INF)) {
            uint32x4_t present_u32x4 = vdupq_n_u32(0);
            for (nk_size_t column = 0; column < classes; column += 4) {
                nk_size_t const count = classes - column;
                uint32x4_t const others_u32x4 = vbicq_u32(
                    vcltq_u32(lanes_u32x4, vdupq_n_u32(count < 4 ? (nk_u32_t)count : 4)),
                    vceqq_u32(lanes_u32x4, vdupq_n_u32(target - column < 4 ? (nk_u32_t)(target - column) : 4)));
                nk_each_store_f32x4_neon_(
                    gradient_row + column,
                    nk_each_crossentropy_saturate_f32x4_neon_(nk_each_load_f32x4_neon_(logits_row + column, count),
                                                              others_u32x4, gradient_scale, &present_u32x4),
                    count);
            }
            gradient_row[target] = vmaxvq_u32(present_u32x4) ? -gradient_scale : 0.0f * gradient_scale;
            continue;
        }
        float32x4_t const shift_f32x4 = vdupq_n_f32(shift);
        nk_i32_t scale_exponent;
        nk_f32_t scale_mantissa = nk_split_f32_serial_(scale, &scale_exponent);
        // A subnormal scale lost digits dividing, so the gradient scale's split divides instead
        int const subnormal = nk_f32_is_finite_serial_(maximum) && gradient_scale != 0 && scale > -0x1p-126f &&
                              scale < 0x1p-126f;
        if (subnormal) scale_mantissa = nk_split_f32_serial_(gradient_scale, &scale_exponent) / sum;
        nk_f32_t const lowest = subnormal ? NUMKONG_F32_INF : -126.0f;
        float32x4_t const scale_mantissa_f32x4 = vdupq_n_f32(scale_mantissa);
        int32x4_t const scale_exponent_i32x4 = vdupq_n_s32(scale_exponent);
        float32x4_t others_f32x4 = vdupq_n_f32(0), lifted_f32x4 = vdupq_n_f32(0);
        nk_size_t column = 0;
        for (; column + 4 <= classes; column += 4) {
            float32x4_t const power_f32x4 = vmulq_f32(
                vsubq_f32(nk_each_load_f32x4_neon_(logits_row + column, 4), shift_f32x4), log2e_f32x4);
            uint32x4_t const others_u32x4 =
                target - column < 4 ? vmvnq_u32(vceqq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)(target - column))))
                                    : vdupq_n_u32(0xFFFFFFFFu);
            nk_each_store_f32x4_neon_(gradient_row + column,
                                      nk_each_crossentropy_gradient_f32x4_neon_(
                                          power_f32x4, others_u32x4, scale, lowest, scale_mantissa_f32x4,
                                          scale_exponent_i32x4, &others_f32x4, &lifted_f32x4),
                                      4);
        }
        if (column < classes) {
            nk_size_t const tail = classes - column;
            // Lanes past the row take zero powers, so no scale meets the ∞ their zeros give
            float32x4_t const power_f32x4 = vreinterpretq_f32_u32(vandq_u32(
                vreinterpretq_u32_f32(vmulq_f32(
                    vsubq_f32(nk_each_load_f32x4_neon_(logits_row + column, tail), shift_f32x4), log2e_f32x4)),
                vcltq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)tail))));
            nk_u32_t const target_lane = target - column < 4 ? (nk_u32_t)(target - column) : 4;
            uint32x4_t const others_u32x4 = vbicq_u32(vcltq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)tail)),
                                                      vceqq_u32(lanes_u32x4, vdupq_n_u32(target_lane)));
            nk_each_store_f32x4_neon_(gradient_row + column,
                                      nk_each_crossentropy_gradient_f32x4_neon_(
                                          power_f32x4, others_u32x4, scale, lowest, scale_mantissa_f32x4,
                                          scale_exponent_i32x4, &others_f32x4, &lifted_f32x4),
                                      tail);
        }
        nk_f32_t const others = vaddvq_f32(others_f32x4);
        // The target's gradient sums the others' weights, so it never rounds through 1, and sums
        // them 2¹⁴⁹ higher once they fall too far under F32's normals to carry it
        gradient_row[target] =
            maximum == -NUMKONG_F32_INF    ? -gradient_scale
            : nk_f32_is_nan_serial_(scale) ? scale
            : others >= 0x1p-100f
                ? subnormal
                      ? -nk_each_crossentropy_scale_serial_(nk_min_of_two(others, sum) * scale_mantissa, scale_exponent)
                      : -(nk_min_of_two(others, sum) / sum) * gradient_scale
                : -nk_each_crossentropy_scale_serial_(
                      (nk_scale_f32_serial_(others, 149) + vaddvq_f32(lifted_f32x4)) * scale_mantissa,
                      scale_exponent - 149);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_bf16_neon(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                       nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                       nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                       nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                       nk_f32_t gradient_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t const log2e_f32x4 = vdupq_n_f32(NUMKONG_F32_LOG2E_);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *logits_row = (nk_bf16_t const *)nk_advance_bytes_const_(logits, row * logits_stride);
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
        nk_f32_t *gradient_row = (nk_f32_t *)nk_advance_bytes_(logits_gradient, row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column < classes; column += 4)
                nk_each_store_f32x4_neon_(gradient_row + column, vdupq_n_f32(0), classes - column);
            continue;
        }
        nk_u32_t const lane_indices[4] = {0, 1, 2, 3};
        uint32x4_t const lanes_u32x4 = vld1q_u32(lane_indices);
        if (nk_f32_is_finite_serial_(maximum) &&
            (gradient_scale == NUMKONG_F32_INF || gradient_scale == -NUMKONG_F32_INF)) {
            uint32x4_t present_u32x4 = vdupq_n_u32(0);
            for (nk_size_t column = 0; column < classes; column += 4) {
                nk_size_t const count = classes - column;
                uint32x4_t const others_u32x4 = vbicq_u32(
                    vcltq_u32(lanes_u32x4, vdupq_n_u32(count < 4 ? (nk_u32_t)count : 4)),
                    vceqq_u32(lanes_u32x4, vdupq_n_u32(target - column < 4 ? (nk_u32_t)(target - column) : 4)));
                nk_each_store_f32x4_neon_(gradient_row + column,
                                          nk_each_crossentropy_saturate_f32x4_neon_(
                                              nk_each_load_bf16x4_to_f32x4_neon_(logits_row + column, count),
                                              others_u32x4, gradient_scale, &present_u32x4),
                                          count);
            }
            gradient_row[target] = vmaxvq_u32(present_u32x4) ? -gradient_scale : 0.0f * gradient_scale;
            continue;
        }
        float32x4_t const shift_f32x4 = vdupq_n_f32(shift);
        nk_i32_t scale_exponent;
        nk_f32_t scale_mantissa = nk_split_f32_serial_(scale, &scale_exponent);
        // A subnormal scale lost digits dividing, so the gradient scale's split divides instead
        int const subnormal = nk_f32_is_finite_serial_(maximum) && gradient_scale != 0 && scale > -0x1p-126f &&
                              scale < 0x1p-126f;
        if (subnormal) scale_mantissa = nk_split_f32_serial_(gradient_scale, &scale_exponent) / sum;
        nk_f32_t const lowest = subnormal ? NUMKONG_F32_INF : -126.0f;
        float32x4_t const scale_mantissa_f32x4 = vdupq_n_f32(scale_mantissa);
        int32x4_t const scale_exponent_i32x4 = vdupq_n_s32(scale_exponent);
        float32x4_t others_f32x4 = vdupq_n_f32(0), lifted_f32x4 = vdupq_n_f32(0);
        nk_size_t column = 0;
        for (; column + 4 <= classes; column += 4) {
            float32x4_t const power_f32x4 = vmulq_f32(
                vsubq_f32(nk_each_load_bf16x4_to_f32x4_neon_(logits_row + column, 4), shift_f32x4), log2e_f32x4);
            uint32x4_t const others_u32x4 =
                target - column < 4 ? vmvnq_u32(vceqq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)(target - column))))
                                    : vdupq_n_u32(0xFFFFFFFFu);
            nk_each_store_f32x4_neon_(gradient_row + column,
                                      nk_each_crossentropy_gradient_f32x4_neon_(
                                          power_f32x4, others_u32x4, scale, lowest, scale_mantissa_f32x4,
                                          scale_exponent_i32x4, &others_f32x4, &lifted_f32x4),
                                      4);
        }
        if (column < classes) {
            nk_size_t const tail = classes - column;
            // Lanes past the row take zero powers, so no scale meets the ∞ their zeros give
            float32x4_t const power_f32x4 = vreinterpretq_f32_u32(
                vandq_u32(vreinterpretq_u32_f32(vmulq_f32(
                              vsubq_f32(nk_each_load_bf16x4_to_f32x4_neon_(logits_row + column, tail), shift_f32x4),
                              log2e_f32x4)),
                          vcltq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)tail))));
            nk_u32_t const target_lane = target - column < 4 ? (nk_u32_t)(target - column) : 4;
            uint32x4_t const others_u32x4 = vbicq_u32(vcltq_u32(lanes_u32x4, vdupq_n_u32((nk_u32_t)tail)),
                                                      vceqq_u32(lanes_u32x4, vdupq_n_u32(target_lane)));
            nk_each_store_f32x4_neon_(gradient_row + column,
                                      nk_each_crossentropy_gradient_f32x4_neon_(
                                          power_f32x4, others_u32x4, scale, lowest, scale_mantissa_f32x4,
                                          scale_exponent_i32x4, &others_f32x4, &lifted_f32x4),
                                      tail);
        }
        nk_f32_t const others = vaddvq_f32(others_f32x4);
        // The target's gradient sums the others' weights, so it never rounds through 1, and sums
        // them 2¹⁴⁹ higher once they fall too far under F32's normals to carry it
        gradient_row[target] =
            maximum == -NUMKONG_F32_INF    ? -gradient_scale
            : nk_f32_is_nan_serial_(scale) ? scale
            : others >= 0x1p-100f
                ? subnormal
                      ? -nk_each_crossentropy_scale_serial_(nk_min_of_two(others, sum) * scale_mantissa, scale_exponent)
                      : -(nk_min_of_two(others, sum) / sum) * gradient_scale
                : -nk_each_crossentropy_scale_serial_(
                      (nk_scale_f32_serial_(others, 149) + vaddvq_f32(lifted_f32x4)) * scale_mantissa,
                      scale_exponent - 149);
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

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
