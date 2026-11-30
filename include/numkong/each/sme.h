/**
 *  @file include/numkong/each/sme.h
 *  @author Ash Vardanian
 *  @date September 15, 2026
 *  @brief SIMD-accelerated elementwise helpers for Arm SME.
 *
 *  @sa c/numkong/each.h
 *
 *  Streaming-mode SVE register helpers shared by the SME kernels: the base-2 exponent in F32, its
 *  F16 polynomial fragment, and the integer U8 weight exponent.
 */
#ifndef NUMKONG_EACH_SME_H
#define NUMKONG_EACH_SME_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_SME_

#include <arm_sme.h>

#include "numkong/types.h"

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sme"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+sme")
#endif

/**
 *  @brief Vectorized <tt>2^x</tt> (SME), as @c nk_f32_exp2_serial_ on [−125, 127], ±∞ and NaN.
 *
 *  Other finite inputs clamp into that range. Infinite and NaN inputs keep IEEE results through one
 *  select at the end: −∞ gives 0, while +∞ and NaN pass through unchanged.
 */
NUMKONG_INLINE svfloat32_t nk_exp2_f32x_sme_(svfloat32_t input_f32x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svfloat32_t const x_f32x = svmax_f32_x(
        predicate_all_b32x, svmin_f32_x(predicate_all_b32x, input_f32x, svdup_f32(127.0f)), svdup_f32(-125.0f));
    svfloat32_t const n_f32x = svrintn_f32_x(predicate_all_b32x, x_f32x);
    svfloat32_t const r_f32x = svsub_f32_x(predicate_all_b32x, x_f32x, n_f32x);
    svfloat32_t p_f32x = svdup_f32(1.52527338e-5f);
    p_f32x = svmad_f32_x(predicate_all_b32x, p_f32x, r_f32x, svdup_f32(1.54035304e-4f));
    p_f32x = svmad_f32_x(predicate_all_b32x, p_f32x, r_f32x, svdup_f32(1.33335581e-3f));
    p_f32x = svmad_f32_x(predicate_all_b32x, p_f32x, r_f32x, svdup_f32(9.61812910e-3f));
    p_f32x = svmad_f32_x(predicate_all_b32x, p_f32x, r_f32x, svdup_f32(5.55041087e-2f));
    p_f32x = svmad_f32_x(predicate_all_b32x, p_f32x, r_f32x, svdup_f32(2.40226507e-1f));
    p_f32x = svmad_f32_x(predicate_all_b32x, p_f32x, r_f32x, svdup_f32(6.93147181e-1f));
    p_f32x = svmad_f32_x(predicate_all_b32x, p_f32x, r_f32x, svdup_f32(1.0f));
    svint32_t n_i32x = svcvt_s32_f32_x(predicate_all_b32x, n_f32x);
    n_i32x = svlsl_n_s32_x(predicate_all_b32x, svadd_n_s32_x(predicate_all_b32x, n_i32x, 127), 23);
    svbool_t const finite_b32x = svaclt_f32(predicate_all_b32x, input_f32x, svdup_f32(NUMKONG_F32_INF));
    svfloat32_t const edge_f32x = svsel_f32(svcmpeq_f32(predicate_all_b32x, input_f32x, svdup_f32(-NUMKONG_F32_INF)),
                                            svdup_f32(0.0f), input_f32x);
    return svsel_f32(finite_b32x, svmul_f32_x(predicate_all_b32x, p_f32x, svreinterpret_f32_s32(n_i32x)), edge_f32x);
}

/** Degree-3 evaluation of <tt>2^r</tt> over the reduced fraction <tt>r ∈ [-0.5, 0.5]</tt>, 32 lanes at a time:
 *  the family coefficients truncated to degree 3, which falls below the F16 resolution of
 *  the weights it feeds. */
NUMKONG_INLINE svfloat16_t nk_exp2_polynomial_f16x_sme_(svfloat16_t reduced_f16x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b16x = svptrue_b16();
    svfloat16_t poly_f16x = svdup_f16((__fp16)5.55041087e-2f);
    poly_f16x = svmad_f16_x(predicate_all_b16x, poly_f16x, reduced_f16x, svdup_f16((__fp16)2.40226507e-1f));
    poly_f16x = svmad_f16_x(predicate_all_b16x, poly_f16x, reduced_f16x, svdup_f16((__fp16)6.93147181e-1f));
    poly_f16x = svmad_f16_x(predicate_all_b16x, poly_f16x, reduced_f16x, svdup_f16((__fp16)1.0f));
    return poly_f16x;
}

/** I-BERT-style integer 2ᵗ without floats: takes a Q15 exponent in [−10 × 2¹⁵, 0] and returns
 *  round(2ᵗ × 255) as a U8 weight in each I32 lane, through a degree-3 Q14 polynomial and a
 *  lane-variable shift. */
NUMKONG_INLINE svint32_t nk_exp2_u8_i32x_sme_(svint32_t t_q15_i32x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svint32_t const whole_i32x = svasr_n_s32_x(predicate_all_b32x, t_q15_i32x, 15); // floor, in [-10, 0]
    svint32_t const fraction_i32x = svand_n_s32_x(predicate_all_b32x, t_q15_i32x, 0x7FFF);
    svint32_t poly_i32x = svdup_s32(1296); // Chebyshev-fit 2^r coefficients in Q14, degree 3
    poly_i32x = svadd_n_s32_x(
        predicate_all_b32x,
        svasr_n_s32_x(predicate_all_b32x, svmul_s32_x(predicate_all_b32x, fraction_i32x, poly_i32x), 15), 3678);
    poly_i32x = svadd_n_s32_x(
        predicate_all_b32x,
        svasr_n_s32_x(predicate_all_b32x, svmul_s32_x(predicate_all_b32x, fraction_i32x, poly_i32x), 15), 11410);
    poly_i32x = svadd_n_s32_x(
        predicate_all_b32x,
        svasr_n_s32_x(predicate_all_b32x, svmul_s32_x(predicate_all_b32x, fraction_i32x, poly_i32x), 15), 16382);
    svint32_t const scaled_i32x = svmul_n_s32_x(predicate_all_b32x, poly_i32x, 255); // Q14 of 2^r · 255
    svuint32_t const shift_u32x = svreinterpret_u32_s32(svsubr_n_s32_x(predicate_all_b32x, whole_i32x, 14));
    svint32_t const bias_i32x = svlsl_s32_x(predicate_all_b32x, svdup_s32(1),
                                            svreinterpret_u32_s32(svsubr_n_s32_x(predicate_all_b32x, whole_i32x, 13)));
    return svasr_s32_x(predicate_all_b32x, svadd_s32_x(predicate_all_b32x, scaled_i32x, bias_i32x), shift_u32x);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_SME_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_EACH_SME_H
