/**
 *  @file include/numkong/each/rvv.h
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief SIMD-accelerated elementwise arithmetic for RISC-V.
 *
 *  @sa c/numkong/each.h
 */
#ifndef NUMKONG_EACH_RVV_H
#define NUMKONG_EACH_RVV_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVV_

#include "numkong/types.h"    // `nk_u8_t`
#include "numkong/cast/rvv.h" // `nk_bf16m1_to_f32m2_rvv_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

/** Elementwise @p a plus @p b over @p n F64 values. */
NUMKONG_INLINE void nk_each_add_f64_rvv_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result) {
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vfloat64m4_t a_f64m4 = __riscv_vle64_v_f64m4(a, vector_length);
        vfloat64m4_t b_f64m4 = __riscv_vle64_v_f64m4(b, vector_length);
        __riscv_vse64_v_f64m4(result, __riscv_vfadd_vv_f64m4(a_f64m4, b_f64m4, vector_length), vector_length);
    }
}

/** Elementwise @p a plus @p b over @p n F32 values. */
NUMKONG_INLINE void nk_each_add_f32_rvv_(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result) {
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(n);
        vfloat32m4_t a_f32m4 = __riscv_vle32_v_f32m4(a, vector_length);
        vfloat32m4_t b_f32m4 = __riscv_vle32_v_f32m4(b, vector_length);
        __riscv_vse32_v_f32m4(result, __riscv_vfadd_vv_f32m4(a_f32m4, b_f32m4, vector_length), vector_length);
    }
}

/** Elementwise @p a plus @p b over @p n F16 values, added in F32. */
NUMKONG_INLINE void nk_each_add_f16_rvv_(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result) {
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)b, vector_length);
        vfloat32m2_t a_f32m2 = nk_f16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        vfloat32m2_t b_f32m2 = nk_f16m1_to_f32m2_rvv_(b_u16m1, vector_length);
        vfloat32m2_t result_f32m2 = __riscv_vfadd_vv_f32m2(a_f32m2, b_f32m2, vector_length);
        vuint16m1_t result_u16m1 = nk_f32m2_to_f16m1_rvv_(result_f32m2, vector_length);
        __riscv_vse16_v_u16m1((nk_u16_t *)result, result_u16m1, vector_length);
    }
}

/** Elementwise @p a plus @p b over @p n BF16 values, added in F32. */
NUMKONG_INLINE void nk_each_add_bf16_rvv_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result) {
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)b, vector_length);
        vfloat32m2_t a_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        vfloat32m2_t b_f32m2 = nk_bf16m1_to_f32m2_rvv_(b_u16m1, vector_length);
        vfloat32m2_t result_f32m2 = __riscv_vfadd_vv_f32m2(a_f32m2, b_f32m2, vector_length);
        vuint16m1_t result_u16m1 = nk_f32m2_to_bf16m1_rvv_(result_f32m2, vector_length);
        __riscv_vse16_v_u16m1((nk_u16_t *)result, result_u16m1, vector_length);
    }
}

/** Elementwise saturating @p a plus @p b over @p n I8 values. */
NUMKONG_INLINE void nk_each_add_i8_rvv_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result) {
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m4(n);
        vint8m4_t a_i8m4 = __riscv_vle8_v_i8m4(a, vector_length);
        vint8m4_t b_i8m4 = __riscv_vle8_v_i8m4(b, vector_length);
        __riscv_vse8_v_i8m4(result, __riscv_vsadd_vv_i8m4(a_i8m4, b_i8m4, vector_length), vector_length);
    }
}

/** Elementwise saturating @p a plus @p b over @p n U8 values. */
NUMKONG_INLINE void nk_each_add_u8_rvv_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result) {
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m4(n);
        vuint8m4_t a_u8m4 = __riscv_vle8_v_u8m4(a, vector_length);
        vuint8m4_t b_u8m4 = __riscv_vle8_v_u8m4(b, vector_length);
        __riscv_vse8_v_u8m4(result, __riscv_vsaddu_vv_u8m4(a_u8m4, b_u8m4, vector_length), vector_length);
    }
}

/** Elementwise @p alpha times @p a plus @p beta over @p n F64 values. */
NUMKONG_INLINE void nk_each_affine_f64_rvv_(nk_f64_t const *a, nk_size_t n, nk_f64_t alpha_val, nk_f64_t beta_val,
                                            nk_f64_t *result) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m4();
    vfloat64m4_t beta_f64m4 = __riscv_vfmv_v_f_f64m4(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vfloat64m4_t a_f64m4 = __riscv_vle64_v_f64m4(a, vector_length);
        a_f64m4 = __riscv_vfmadd_vf_f64m4(a_f64m4, alpha_val, beta_f64m4, vector_length);
        __riscv_vse64_v_f64m4(result, a_f64m4, vector_length);
    }
}

/** Elementwise @p alpha times @p a plus @p beta over @p n F32 values. */
NUMKONG_INLINE void nk_each_affine_f32_rvv_(nk_f32_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                            nk_f32_t *result) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t beta_f32m4 = __riscv_vfmv_v_f_f32m4(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(n);
        vfloat32m4_t a_f32m4 = __riscv_vle32_v_f32m4(a, vector_length);
        a_f32m4 = __riscv_vfmadd_vf_f32m4(a_f32m4, alpha_val, beta_f32m4, vector_length);
        __riscv_vse32_v_f32m4(result, a_f32m4, vector_length);
    }
}

/** Elementwise @p alpha times @p a plus @p beta over @p n F16 values, computed in F32. */
NUMKONG_INLINE void nk_each_affine_f16_rvv_(nk_f16_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                            nk_f16_t *result) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t beta_f32m2 = __riscv_vfmv_v_f_f32m2(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a, vector_length);
        vfloat32m2_t a_f32m2 = nk_f16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        a_f32m2 = __riscv_vfmadd_vf_f32m2(a_f32m2, alpha_val, beta_f32m2, vector_length);
        vuint16m1_t result_u16m1 = nk_f32m2_to_f16m1_rvv_(a_f32m2, vector_length);
        __riscv_vse16_v_u16m1((nk_u16_t *)result, result_u16m1, vector_length);
    }
}

/** Elementwise @p alpha times @p a plus @p beta over @p n BF16 values, computed in F32. */
NUMKONG_INLINE void nk_each_affine_bf16_rvv_(nk_bf16_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                             nk_bf16_t *result) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t beta_f32m2 = __riscv_vfmv_v_f_f32m2(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a, vector_length);
        vfloat32m2_t a_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        a_f32m2 = __riscv_vfmadd_vf_f32m2(a_f32m2, alpha_val, beta_f32m2, vector_length);
        vuint16m1_t result_u16m1 = nk_f32m2_to_bf16m1_rvv_(a_f32m2, vector_length);
        __riscv_vse16_v_u16m1((nk_u16_t *)result, result_u16m1, vector_length);
    }
}

/** Maps @p n I8 values of @p a to @p alpha_val × a + @p beta_val in F32, rounded and saturated. */
NUMKONG_INLINE void nk_each_affine_i8_rvv_(nk_i8_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                           nk_i8_t *result) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t beta_f32m4 = __riscv_vfmv_v_f_f32m4(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vint8m1_t a_i8m1 = __riscv_vle8_v_i8m1(a, vector_length);
        vint16m2_t a_i16m2 = __riscv_vwadd_vx_i16m2(a_i8m1, 0, vector_length);
        vint32m4_t a_i32m4 = __riscv_vwadd_vx_i32m4(a_i16m2, 0, vector_length);
        vfloat32m4_t a_f32m4 = __riscv_vfcvt_f_x_v_f32m4(a_i32m4, vector_length);
        a_f32m4 = __riscv_vfmadd_vf_f32m4(a_f32m4, alpha_val, beta_f32m4, vector_length);
        // RVV converts NaN to the largest integer, where serial gives zero
        a_f32m4 = __riscv_vfmerge_vfm_f32m4(a_f32m4, 0.0f, __riscv_vmfne_vv_f32m4_b8(a_f32m4, a_f32m4, vector_length),
                                            vector_length);
        vint32m4_t result_i32m4 = __riscv_vfcvt_x_f_v_i32m4(a_f32m4, vector_length);
        result_i32m4 = __riscv_vmax_vx_i32m4(result_i32m4, -128, vector_length);
        result_i32m4 = __riscv_vmin_vx_i32m4(result_i32m4, 127, vector_length);
        vint16m2_t result_i16m2 = __riscv_vncvt_x_x_w_i16m2(result_i32m4, vector_length);
        vint8m1_t result_i8m1 = __riscv_vncvt_x_x_w_i8m1(result_i16m2, vector_length);
        __riscv_vse8_v_i8m1(result, result_i8m1, vector_length);
    }
}

/** Maps @p n U8 values of @p a to @p alpha_val × a + @p beta_val in F32, rounded and saturated. */
NUMKONG_INLINE void nk_each_affine_u8_rvv_(nk_u8_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                           nk_u8_t *result) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t beta_f32m4 = __riscv_vfmv_v_f_f32m4(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1(a, vector_length);
        vuint16m2_t a_u16m2 = __riscv_vwaddu_vx_u16m2(a_u8m1, 0, vector_length);
        vuint32m4_t a_u32m4 = __riscv_vwaddu_vx_u32m4(a_u16m2, 0, vector_length);
        vfloat32m4_t a_f32m4 = __riscv_vfcvt_f_xu_v_f32m4(a_u32m4, vector_length);
        a_f32m4 = __riscv_vfmadd_vf_f32m4(a_f32m4, alpha_val, beta_f32m4, vector_length);
        // vfmax returns the non-NaN operand, so NaNs clamp to zero along with negatives
        a_f32m4 = __riscv_vfmax_vf_f32m4(a_f32m4, 0.0f, vector_length);
        vuint32m4_t result_u32m4 = __riscv_vfcvt_xu_f_v_u32m4(a_f32m4, vector_length);
        result_u32m4 = __riscv_vminu_vx_u32m4(result_u32m4, 255, vector_length);
        vuint16m2_t result_u16m2 = __riscv_vncvt_x_x_w_u16m2(result_u32m4, vector_length);
        vuint8m1_t result_u8m1 = __riscv_vncvt_x_x_w_u8m1(result_u16m2, vector_length);
        __riscv_vse8_v_u8m1(result, result_u8m1, vector_length);
    }
}

/** Splits 2ˣ into a degree-7 polynomial mantissa in [2^−½, 2^½] and @p whole_i32m4 = round(x), for
 *  x clamped to ±100000, as @c nk_f32_exp2_split_serial_, over every lane of the register: −∞ gives
 *  a zero mantissa, and +∞ and NaN return themselves, all with a zero exponent. */
NUMKONG_INLINE vfloat32m4_t nk_exp2_split_f32m4_rvv_(vfloat32m4_t input_f32m4, vint32m4_t *whole_i32m4,
                                                     nk_size_t vector_length) {
    vfloat32m4_t x_f32m4 = __riscv_vfmin_vf_f32m4(input_f32m4, 100000.0f, vector_length);
    x_f32m4 = __riscv_vfmax_vf_f32m4(x_f32m4, -100000.0f, vector_length);
    vint32m4_t const whole_raw_i32m4 = __riscv_vfcvt_x_f_v_i32m4_rm(x_f32m4, __RISCV_FRM_RNE, vector_length);
    vfloat32m4_t reduced_f32m4 = __riscv_vfsub_vv_f32m4(
        x_f32m4, __riscv_vfcvt_f_x_v_f32m4(whole_raw_i32m4, vector_length), vector_length);
    vfloat32m4_t poly_f32m4 = __riscv_vfmv_v_f_f32m4(1.52527338e-5f, vector_length);
    poly_f32m4 = __riscv_vfmadd_vv_f32m4(poly_f32m4, reduced_f32m4,
                                         __riscv_vfmv_v_f_f32m4(1.54035304e-4f, vector_length), vector_length);
    poly_f32m4 = __riscv_vfmadd_vv_f32m4(poly_f32m4, reduced_f32m4,
                                         __riscv_vfmv_v_f_f32m4(1.33335581e-3f, vector_length), vector_length);
    poly_f32m4 = __riscv_vfmadd_vv_f32m4(poly_f32m4, reduced_f32m4,
                                         __riscv_vfmv_v_f_f32m4(9.61812910e-3f, vector_length), vector_length);
    poly_f32m4 = __riscv_vfmadd_vv_f32m4(poly_f32m4, reduced_f32m4,
                                         __riscv_vfmv_v_f_f32m4(5.55041087e-2f, vector_length), vector_length);
    poly_f32m4 = __riscv_vfmadd_vv_f32m4(poly_f32m4, reduced_f32m4,
                                         __riscv_vfmv_v_f_f32m4(2.40226507e-1f, vector_length), vector_length);
    poly_f32m4 = __riscv_vfmadd_vv_f32m4(poly_f32m4, reduced_f32m4,
                                         __riscv_vfmv_v_f_f32m4(6.93147181e-1f, vector_length), vector_length);
    poly_f32m4 = __riscv_vfmadd_vv_f32m4(poly_f32m4, reduced_f32m4, __riscv_vfmv_v_f_f32m4(1.0f, vector_length),
                                         vector_length);
    vbool8_t const finite_b8 = __riscv_vmflt_vf_f32m4_b8(__riscv_vfabs_v_f32m4(input_f32m4, vector_length),
                                                         NUMKONG_F32_INF, vector_length);
    vfloat32m4_t const edge_f32m4 = __riscv_vfmerge_vfm_f32m4(
        input_f32m4, 0.0f, __riscv_vmfeq_vf_f32m4_b8(input_f32m4, -NUMKONG_F32_INF, vector_length), vector_length);
    *whole_i32m4 = __riscv_vmerge_vvm_i32m4(__riscv_vmv_v_x_i32m4(0, vector_length), whole_raw_i32m4, finite_b8,
                                            vector_length);
    return __riscv_vmerge_vvm_f32m4(edge_f32m4, poly_f32m4, finite_b8, vector_length);
}

/** Vectorized 2ˣ at e32m4 (RVV), as @c nk_f32_exp2_serial_: NaN stays NaN, 128 and up give +∞, −150
 *  and down give 0, and the rest reconstruct directly from @c nk_exp2_split_f32m4_rvv_ : its first
 *  power joins the polynomial's exponent field, and the second rounds once. */
NUMKONG_INLINE vfloat32m4_t nk_exp2_f32m4_rvv_(vfloat32m4_t input_f32m4, nk_size_t vector_length) {
    vint32m4_t whole_i32m4;
    vfloat32m4_t const poly_f32m4 = nk_exp2_split_f32m4_rvv_(input_f32m4, &whole_i32m4, vector_length);
    vint32m4_t const clamped_i32m4 = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(whole_i32m4, 129, vector_length), -152,
                                                           vector_length);
    vint32m4_t const half_i32m4 = __riscv_vsra_vx_i32m4(clamped_i32m4, 1, vector_length);
    vfloat32m4_t const low_f32m4 = __riscv_vreinterpret_v_i32m4_f32m4(
        __riscv_vadd_vv_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(poly_f32m4),
                              __riscv_vsll_vx_i32m4(half_i32m4, 23, vector_length), vector_length));
    vfloat32m4_t const high_f32m4 = __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsll_vx_i32m4(
        __riscv_vadd_vx_i32m4(__riscv_vsub_vv_i32m4(clamped_i32m4, half_i32m4, vector_length), 127, vector_length), 23,
        vector_length));
    vfloat32m4_t const value_f32m4 = __riscv_vfmul_vv_f32m4(low_f32m4, high_f32m4, vector_length);
    vfloat32m4_t const capped_f32m4 = __riscv_vfmerge_vfm_f32m4(
        value_f32m4, NUMKONG_F32_INF, __riscv_vmfge_vf_f32m4_b8(input_f32m4, 128.0f, vector_length), vector_length);
    return __riscv_vfmerge_vfm_f32m4(capped_f32m4, 0.0f, __riscv_vmfle_vf_f32m4_b8(input_f32m4, -150.0f, vector_length),
                                     vector_length);
}

#if NUMKONG_TARGET_RVV
#if NUMKONG_FAMILY_EACH

NUMKONG_API nk_status_t nk_each_add_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_f64_rvv_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_f32_rvv_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_f16_rvv_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_bf16_rvv_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_i8_rvv(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_i8_rvv_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_u8_rvv(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_u8_rvv_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_i16_rvv(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m4(n);
        vint16m4_t a_i16m4 = __riscv_vle16_v_i16m4(a, vector_length);
        vint16m4_t b_i16m4 = __riscv_vle16_v_i16m4(b, vector_length);
        __riscv_vse16_v_i16m4(result, __riscv_vsadd_vv_i16m4(a_i16m4, b_i16m4, vector_length), vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_u16_rvv(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m4(n);
        vuint16m4_t a_u16m4 = __riscv_vle16_v_u16m4(a, vector_length);
        vuint16m4_t b_u16m4 = __riscv_vle16_v_u16m4(b, vector_length);
        __riscv_vse16_v_u16m4(result, __riscv_vsaddu_vv_u16m4(a_u16m4, b_u16m4, vector_length), vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_i32_rvv(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(n);
        vint32m4_t a_i32m4 = __riscv_vle32_v_i32m4(a, vector_length);
        vint32m4_t b_i32m4 = __riscv_vle32_v_i32m4(b, vector_length);
        __riscv_vse32_v_i32m4(result, __riscv_vsadd_vv_i32m4(a_i32m4, b_i32m4, vector_length), vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_u32_rvv(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(n);
        vuint32m4_t a_u32m4 = __riscv_vle32_v_u32m4(a, vector_length);
        vuint32m4_t b_u32m4 = __riscv_vle32_v_u32m4(b, vector_length);
        __riscv_vse32_v_u32m4(result, __riscv_vsaddu_vv_u32m4(a_u32m4, b_u32m4, vector_length), vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_i64_rvv(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vint64m4_t a_i64m4 = __riscv_vle64_v_i64m4(a, vector_length);
        vint64m4_t b_i64m4 = __riscv_vle64_v_i64m4(b, vector_length);
        __riscv_vse64_v_i64m4(result, __riscv_vsadd_vv_i64m4(a_i64m4, b_i64m4, vector_length), vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_u64_rvv(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vuint64m4_t a_u64m4 = __riscv_vle64_v_u64m4(a, vector_length);
        vuint64m4_t b_u64m4 = __riscv_vle64_v_u64m4(b, vector_length);
        __riscv_vse64_v_u64m4(result, __riscv_vsaddu_vv_u64m4(a_u64m4, b_u64m4, vector_length), vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_e4m3_rvv(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b, vector_length);
        vfloat32m4_t a_f32m4 = nk_e4m3m1_to_f32m4_rvv_(a_u8m1, vector_length);
        vfloat32m4_t b_f32m4 = nk_e4m3m1_to_f32m4_rvv_(b_u8m1, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfadd_vv_f32m4(a_f32m4, b_f32m4, vector_length);
        vuint8m1_t result_u8m1 = nk_f32m4_to_e4m3m1_rvv_(result_f32m4, vector_length);
        __riscv_vse8_v_u8m1((nk_u8_t *)result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_e5m2_rvv(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b, vector_length);
        vfloat32m4_t a_f32m4 = nk_e5m2m1_to_f32m4_rvv_(a_u8m1, vector_length);
        vfloat32m4_t b_f32m4 = nk_e5m2m1_to_f32m4_rvv_(b_u8m1, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfadd_vv_f32m4(a_f32m4, b_f32m4, vector_length);
        vuint8m1_t result_u8m1 = nk_f32m4_to_e5m2m1_rvv_(result_f32m4, vector_length);
        __riscv_vse8_v_u8m1((nk_u8_t *)result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64_rvv(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_f64_rvv_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32_rvv(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_f32_rvv_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f16_rvv(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_f16_rvv_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_bf16_rvv(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_bf16_rvv_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i8_rvv(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                             nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_i8_rvv_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u8_rvv(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                             nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_u8_rvv_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i16_rvv(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t beta_f32m2 = __riscv_vfmv_v_f_f32m2(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vint16m1_t a_i16m1 = __riscv_vle16_v_i16m1(a, vector_length);
        vint32m2_t a_i32m2 = __riscv_vwadd_vx_i32m2(a_i16m1, 0, vector_length);
        vfloat32m2_t a_f32m2 = __riscv_vfcvt_f_x_v_f32m2(a_i32m2, vector_length);
        a_f32m2 = __riscv_vfmadd_vf_f32m2(a_f32m2, alpha_val, beta_f32m2, vector_length);
        // RVV converts NaN to the largest integer, where serial gives zero
        a_f32m2 = __riscv_vfmerge_vfm_f32m2(a_f32m2, 0.0f, __riscv_vmfne_vv_f32m2_b16(a_f32m2, a_f32m2, vector_length),
                                            vector_length);
        vint32m2_t result_i32m2 = __riscv_vfcvt_x_f_v_i32m2(a_f32m2, vector_length);
        result_i32m2 = __riscv_vmax_vx_i32m2(result_i32m2, -32768, vector_length);
        result_i32m2 = __riscv_vmin_vx_i32m2(result_i32m2, 32767, vector_length);
        vint16m1_t result_i16m1 = __riscv_vncvt_x_x_w_i16m1(result_i32m2, vector_length);
        __riscv_vse16_v_i16m1(result, result_i16m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u16_rvv(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t beta_f32m2 = __riscv_vfmv_v_f_f32m2(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1(a, vector_length);
        vuint32m2_t a_u32m2 = __riscv_vwaddu_vx_u32m2(a_u16m1, 0, vector_length);
        vfloat32m2_t a_f32m2 = __riscv_vfcvt_f_xu_v_f32m2(a_u32m2, vector_length);
        a_f32m2 = __riscv_vfmadd_vf_f32m2(a_f32m2, alpha_val, beta_f32m2, vector_length);
        // vfmax returns the non-NaN operand, so NaNs clamp to zero along with negatives
        a_f32m2 = __riscv_vfmax_vf_f32m2(a_f32m2, 0.0f, vector_length);
        vuint32m2_t result_u32m2 = __riscv_vfcvt_xu_f_v_u32m2(a_f32m2, vector_length);
        result_u32m2 = __riscv_vminu_vx_u32m2(result_u32m2, 65535, vector_length);
        vuint16m1_t result_u16m1 = __riscv_vncvt_x_x_w_u16m1(result_u32m2, vector_length);
        __riscv_vse16_v_u16m1(result, result_u16m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i32_rvv(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m2();
    vfloat64m2_t beta_f64m2 = __riscv_vfmv_v_f_f64m2(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(n);
        vint32m1_t a_i32m1 = __riscv_vle32_v_i32m1(a, vector_length);
        vfloat64m2_t a_f64m2 = __riscv_vfwcvt_f_x_v_f64m2(a_i32m1, vector_length);
        a_f64m2 = __riscv_vfmadd_vf_f64m2(a_f64m2, alpha_val, beta_f64m2, vector_length);
        // Zero NaNs first, as vfmax returns the non-NaN operand and would clamp them to INT32_MIN
        a_f64m2 = __riscv_vfmerge_vfm_f64m2(a_f64m2, 0.0, __riscv_vmfne_vv_f64m2_b32(a_f64m2, a_f64m2, vector_length),
                                            vector_length);
        a_f64m2 = __riscv_vfmax_vf_f64m2(a_f64m2, -2147483648.0, vector_length);
        a_f64m2 = __riscv_vfmin_vf_f64m2(a_f64m2, 2147483647.0, vector_length);
        vint32m1_t result_i32m1 = __riscv_vfncvt_x_f_w_i32m1(a_f64m2, vector_length);
        __riscv_vse32_v_i32m1(result, result_i32m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u32_rvv(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m2();
    vfloat64m2_t beta_f64m2 = __riscv_vfmv_v_f_f64m2(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(n);
        vuint32m1_t a_u32m1 = __riscv_vle32_v_u32m1(a, vector_length);
        vfloat64m2_t a_f64m2 = __riscv_vfwcvt_f_xu_v_f64m2(a_u32m1, vector_length);
        a_f64m2 = __riscv_vfmadd_vf_f64m2(a_f64m2, alpha_val, beta_f64m2, vector_length);
        a_f64m2 = __riscv_vfmax_vf_f64m2(a_f64m2, 0.0, vector_length);
        a_f64m2 = __riscv_vfmin_vf_f64m2(a_f64m2, 4294967295.0, vector_length);
        vuint32m1_t result_u32m1 = __riscv_vfncvt_xu_f_w_u32m1(a_f64m2, vector_length);
        __riscv_vse32_v_u32m1(result, result_u32m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i64_rvv(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m4();
    vfloat64m4_t beta_f64m4 = __riscv_vfmv_v_f_f64m4(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vint64m4_t a_i64m4 = __riscv_vle64_v_i64m4(a, vector_length);
        vfloat64m4_t a_f64m4 = __riscv_vfcvt_f_x_v_f64m4(a_i64m4, vector_length);
        a_f64m4 = __riscv_vfmadd_vf_f64m4(a_f64m4, alpha_val, beta_f64m4, vector_length);
        // RVV converts NaN to the largest integer, where serial gives zero
        a_f64m4 = __riscv_vfmerge_vfm_f64m4(a_f64m4, 0.0, __riscv_vmfne_vv_f64m4_b16(a_f64m4, a_f64m4, vector_length),
                                            vector_length);
        vint64m4_t result_i64m4 = __riscv_vfcvt_x_f_v_i64m4(a_f64m4, vector_length);
        __riscv_vse64_v_i64m4(result, result_i64m4, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u64_rvv(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m4();
    vfloat64m4_t beta_f64m4 = __riscv_vfmv_v_f_f64m4(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vuint64m4_t a_u64m4 = __riscv_vle64_v_u64m4(a, vector_length);
        vfloat64m4_t a_f64m4 = __riscv_vfcvt_f_xu_v_f64m4(a_u64m4, vector_length);
        a_f64m4 = __riscv_vfmadd_vf_f64m4(a_f64m4, alpha_val, beta_f64m4, vector_length);
        a_f64m4 = __riscv_vfmax_vf_f64m4(a_f64m4, 0.0, vector_length);
        vuint64m4_t result_u64m4 = __riscv_vfcvt_xu_f_v_u64m4(a_f64m4, vector_length);
        __riscv_vse64_v_u64m4(result, result_u64m4, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e4m3_rvv(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t beta_f32m4 = __riscv_vfmv_v_f_f32m4(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a, vector_length);
        vfloat32m4_t a_f32m4 = nk_e4m3m1_to_f32m4_rvv_(a_u8m1, vector_length);
        a_f32m4 = __riscv_vfmadd_vf_f32m4(a_f32m4, alpha_val, beta_f32m4, vector_length);
        vuint8m1_t result_u8m1 = nk_f32m4_to_e4m3m1_rvv_(a_f32m4, vector_length);
        __riscv_vse8_v_u8m1((nk_u8_t *)result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e5m2_rvv(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t beta_f32m4 = __riscv_vfmv_v_f_f32m4(beta_val, max_vector_length);
    for (nk_size_t vector_length; n > 0; n -= vector_length, a += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a, vector_length);
        vfloat32m4_t a_f32m4 = nk_e5m2m1_to_f32m4_rvv_(a_u8m1, vector_length);
        a_f32m4 = __riscv_vfmadd_vf_f32m4(a_f32m4, alpha_val, beta_f32m4, vector_length);
        vuint8m1_t result_u8m1 = nk_f32m4_to_e5m2m1_rvv_(a_f32m4, vector_length);
        __riscv_vse8_v_u8m1((nk_u8_t *)result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_f64_rvv_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_f64_rvv_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_f64_rvv_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vfloat64m4_t a_f64m4 = __riscv_vle64_v_f64m4(a, vector_length);
        vfloat64m4_t b_f64m4 = __riscv_vle64_v_f64m4(b, vector_length);
        vfloat64m4_t result_f64m4 = __riscv_vfmul_vf_f64m4(a_f64m4, alpha_val, vector_length);
        result_f64m4 = __riscv_vfmacc_vf_f64m4(result_f64m4, beta_val, b_f64m4, vector_length);
        __riscv_vse64_v_f64m4(result, result_f64m4, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_f32_rvv_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_f32_rvv_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_f32_rvv_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(n);
        vfloat32m4_t a_f32m4 = __riscv_vle32_v_f32m4(a, vector_length);
        vfloat32m4_t b_f32m4 = __riscv_vle32_v_f32m4(b, vector_length);
        vfloat32m4_t a_scaled_f32m4 = __riscv_vfmul_vf_f32m4(a_f32m4, alpha_val, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmacc_vf_f32m4(a_scaled_f32m4, beta_val, b_f32m4, vector_length);
        __riscv_vse32_v_f32m4(result, result_f32m4, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_f16_rvv_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_f16_rvv_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_f16_rvv_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)b, vector_length);
        vfloat32m2_t a_f32m2 = nk_f16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        vfloat32m2_t b_f32m2 = nk_f16m1_to_f32m2_rvv_(b_u16m1, vector_length);
        vfloat32m2_t result_f32m2 = __riscv_vfmul_vf_f32m2(a_f32m2, alpha_val, vector_length);
        result_f32m2 = __riscv_vfmacc_vf_f32m2(result_f32m2, beta_val, b_f32m2, vector_length);
        vuint16m1_t result_u16m1 = nk_f32m2_to_f16m1_rvv_(result_f32m2, vector_length);
        __riscv_vse16_v_u16m1((nk_u16_t *)result, result_u16m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_bf16_rvv_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_bf16_rvv_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_bf16_rvv_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)b, vector_length);
        vfloat32m2_t a_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        vfloat32m2_t b_f32m2 = nk_bf16m1_to_f32m2_rvv_(b_u16m1, vector_length);
        vfloat32m2_t result_f32m2 = __riscv_vfmul_vf_f32m2(a_f32m2, alpha_val, vector_length);
        result_f32m2 = __riscv_vfmacc_vf_f32m2(result_f32m2, beta_val, b_f32m2, vector_length);
        vuint16m1_t result_u16m1 = nk_f32m2_to_bf16m1_rvv_(result_f32m2, vector_length);
        __riscv_vse16_v_u16m1((nk_u16_t *)result, result_u16m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_i8_rvv(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                             nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_i8_rvv_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_i8_rvv_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_i8_rvv_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vint8m1_t a_i8m1 = __riscv_vle8_v_i8m1(a, vector_length);
        vint8m1_t b_i8m1 = __riscv_vle8_v_i8m1(b, vector_length);
        vint16m2_t a_i16m2 = __riscv_vwadd_vx_i16m2(a_i8m1, 0, vector_length);
        vint32m4_t a_i32m4 = __riscv_vwadd_vx_i32m4(a_i16m2, 0, vector_length);
        vfloat32m4_t a_f32m4 = __riscv_vfcvt_f_x_v_f32m4(a_i32m4, vector_length);
        vint16m2_t b_i16m2 = __riscv_vwadd_vx_i16m2(b_i8m1, 0, vector_length);
        vint32m4_t b_i32m4 = __riscv_vwadd_vx_i32m4(b_i16m2, 0, vector_length);
        vfloat32m4_t b_f32m4 = __riscv_vfcvt_f_x_v_f32m4(b_i32m4, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmul_vf_f32m4(a_f32m4, alpha_val, vector_length);
        result_f32m4 = __riscv_vfmacc_vf_f32m4(result_f32m4, beta_val, b_f32m4, vector_length);
        // RVV converts NaN to the largest integer, where serial gives zero
        result_f32m4 = __riscv_vfmerge_vfm_f32m4(
            result_f32m4, 0.0f, __riscv_vmfne_vv_f32m4_b8(result_f32m4, result_f32m4, vector_length), vector_length);
        vint32m4_t result_i32m4 = __riscv_vfcvt_x_f_v_i32m4(result_f32m4, vector_length);
        result_i32m4 = __riscv_vmax_vx_i32m4(result_i32m4, -128, vector_length);
        result_i32m4 = __riscv_vmin_vx_i32m4(result_i32m4, 127, vector_length);
        vint16m2_t result_i16m2 = __riscv_vncvt_x_x_w_i16m2(result_i32m4, vector_length);
        vint8m1_t result_i8m1 = __riscv_vncvt_x_x_w_i8m1(result_i16m2, vector_length);
        __riscv_vse8_v_i8m1(result, result_i8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_u8_rvv(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                             nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_u8_rvv_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_u8_rvv_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_u8_rvv_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1(a, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1(b, vector_length);
        vuint16m2_t a_u16m2 = __riscv_vwaddu_vx_u16m2(a_u8m1, 0, vector_length);
        vuint32m4_t a_u32m4 = __riscv_vwaddu_vx_u32m4(a_u16m2, 0, vector_length);
        vfloat32m4_t a_f32m4 = __riscv_vfcvt_f_xu_v_f32m4(a_u32m4, vector_length);
        vuint16m2_t b_u16m2 = __riscv_vwaddu_vx_u16m2(b_u8m1, 0, vector_length);
        vuint32m4_t b_u32m4 = __riscv_vwaddu_vx_u32m4(b_u16m2, 0, vector_length);
        vfloat32m4_t b_f32m4 = __riscv_vfcvt_f_xu_v_f32m4(b_u32m4, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmul_vf_f32m4(a_f32m4, alpha_val, vector_length);
        result_f32m4 = __riscv_vfmacc_vf_f32m4(result_f32m4, beta_val, b_f32m4, vector_length);
        // vfmax returns the non-NaN operand, so NaNs clamp to zero along with negatives
        result_f32m4 = __riscv_vfmax_vf_f32m4(result_f32m4, 0.0f, vector_length);
        vuint32m4_t result_u32m4 = __riscv_vfcvt_xu_f_v_u32m4(result_f32m4, vector_length);
        result_u32m4 = __riscv_vminu_vx_u32m4(result_u32m4, 255, vector_length);
        vuint16m2_t result_u16m2 = __riscv_vncvt_x_x_w_u16m2(result_u32m4, vector_length);
        vuint8m1_t result_u8m1 = __riscv_vncvt_x_x_w_u8m1(result_u16m2, vector_length);
        __riscv_vse8_v_u8m1(result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e4m3_rvv(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b, vector_length);
        vfloat32m4_t a_f32m4 = nk_e4m3m1_to_f32m4_rvv_(a_u8m1, vector_length);
        vfloat32m4_t b_f32m4 = nk_e4m3m1_to_f32m4_rvv_(b_u8m1, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmul_vf_f32m4(a_f32m4, alpha_val, vector_length);
        result_f32m4 = __riscv_vfmacc_vf_f32m4(result_f32m4, beta_val, b_f32m4, vector_length);
        vuint8m1_t result_u8m1 = nk_f32m4_to_e4m3m1_rvv_(result_f32m4, vector_length);
        __riscv_vse8_v_u8m1((nk_u8_t *)result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e5m2_rvv(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b, vector_length);
        vfloat32m4_t a_f32m4 = nk_e5m2m1_to_f32m4_rvv_(a_u8m1, vector_length);
        vfloat32m4_t b_f32m4 = nk_e5m2m1_to_f32m4_rvv_(b_u8m1, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmul_vf_f32m4(a_f32m4, alpha_val, vector_length);
        result_f32m4 = __riscv_vfmacc_vf_f32m4(result_f32m4, beta_val, b_f32m4, vector_length);
        vuint8m1_t result_u8m1 = nk_f32m4_to_e5m2m1_rvv_(result_f32m4, vector_length);
        __riscv_vse8_v_u8m1((nk_u8_t *)result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vfloat64m4_t a_f64m4 = __riscv_vle64_v_f64m4(a, vector_length);
        vfloat64m4_t b_f64m4 = __riscv_vle64_v_f64m4(b, vector_length);
        vfloat64m4_t c_f64m4 = __riscv_vle64_v_f64m4(c, vector_length);
        vfloat64m4_t product_f64m4 = __riscv_vfmul_vv_f64m4(a_f64m4, b_f64m4, vector_length);
        vfloat64m4_t scaled_product_f64m4 = __riscv_vfmul_vf_f64m4(product_f64m4, alpha_val, vector_length);
        vfloat64m4_t result_f64m4 = __riscv_vfmacc_vf_f64m4(scaled_product_f64m4, beta_val, c_f64m4, vector_length);
        __riscv_vse64_v_f64m4(result, result_f64m4, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(n);
        vfloat32m4_t a_f32m4 = __riscv_vle32_v_f32m4(a, vector_length);
        vfloat32m4_t b_f32m4 = __riscv_vle32_v_f32m4(b, vector_length);
        vfloat32m4_t c_f32m4 = __riscv_vle32_v_f32m4(c, vector_length);
        vfloat32m4_t product_f32m4 = __riscv_vfmul_vv_f32m4(a_f32m4, b_f32m4, vector_length);
        vfloat32m4_t scaled_product_f32m4 = __riscv_vfmul_vf_f32m4(product_f32m4, alpha_val, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmacc_vf_f32m4(scaled_product_f32m4, beta_val, c_f32m4, vector_length);
        __riscv_vse32_v_f32m4(result, result_f32m4, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)b, vector_length);
        vuint16m1_t c_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)c, vector_length);
        vfloat32m2_t a_f32m2 = nk_f16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        vfloat32m2_t b_f32m2 = nk_f16m1_to_f32m2_rvv_(b_u16m1, vector_length);
        vfloat32m2_t c_f32m2 = nk_f16m1_to_f32m2_rvv_(c_u16m1, vector_length);
        vfloat32m2_t product_f32m2 = __riscv_vfmul_vv_f32m2(a_f32m2, b_f32m2, vector_length);
        vfloat32m2_t scaled_product_f32m2 = __riscv_vfmul_vf_f32m2(product_f32m2, alpha_val, vector_length);
        vfloat32m2_t result_f32m2 = __riscv_vfmacc_vf_f32m2(scaled_product_f32m2, beta_val, c_f32m2, vector_length);
        vuint16m1_t result_u16m1 = nk_f32m2_to_f16m1_rvv_(result_f32m2, vector_length);
        __riscv_vse16_v_u16m1((nk_u16_t *)result, result_u16m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)b, vector_length);
        vuint16m1_t c_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)c, vector_length);
        vfloat32m2_t a_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        vfloat32m2_t b_f32m2 = nk_bf16m1_to_f32m2_rvv_(b_u16m1, vector_length);
        vfloat32m2_t c_f32m2 = nk_bf16m1_to_f32m2_rvv_(c_u16m1, vector_length);
        vfloat32m2_t product_f32m2 = __riscv_vfmul_vv_f32m2(a_f32m2, b_f32m2, vector_length);
        vfloat32m2_t scaled_product_f32m2 = __riscv_vfmul_vf_f32m2(product_f32m2, alpha_val, vector_length);
        vfloat32m2_t result_f32m2 = __riscv_vfmacc_vf_f32m2(scaled_product_f32m2, beta_val, c_f32m2, vector_length);
        vuint16m1_t result_u16m1 = nk_f32m2_to_bf16m1_rvv_(result_f32m2, vector_length);
        __riscv_vse16_v_u16m1((nk_u16_t *)result, result_u16m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i8_rvv(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                           nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vint8m1_t a_i8m1 = __riscv_vle8_v_i8m1(a, vector_length);
        vint8m1_t b_i8m1 = __riscv_vle8_v_i8m1(b, vector_length);
        vint8m1_t c_i8m1 = __riscv_vle8_v_i8m1(c, vector_length);
        vint16m2_t a_i16m2 = __riscv_vwadd_vx_i16m2(a_i8m1, 0, vector_length);
        vint32m4_t a_i32m4 = __riscv_vwadd_vx_i32m4(a_i16m2, 0, vector_length);
        vfloat32m4_t a_f32m4 = __riscv_vfcvt_f_x_v_f32m4(a_i32m4, vector_length);
        vint16m2_t b_i16m2 = __riscv_vwadd_vx_i16m2(b_i8m1, 0, vector_length);
        vint32m4_t b_i32m4 = __riscv_vwadd_vx_i32m4(b_i16m2, 0, vector_length);
        vfloat32m4_t b_f32m4 = __riscv_vfcvt_f_x_v_f32m4(b_i32m4, vector_length);
        vint16m2_t c_i16m2 = __riscv_vwadd_vx_i16m2(c_i8m1, 0, vector_length);
        vint32m4_t c_i32m4 = __riscv_vwadd_vx_i32m4(c_i16m2, 0, vector_length);
        vfloat32m4_t c_f32m4 = __riscv_vfcvt_f_x_v_f32m4(c_i32m4, vector_length);
        vfloat32m4_t product_f32m4 = __riscv_vfmul_vv_f32m4(a_f32m4, b_f32m4, vector_length);
        vfloat32m4_t scaled_product_f32m4 = __riscv_vfmul_vf_f32m4(product_f32m4, alpha_val, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmacc_vf_f32m4(scaled_product_f32m4, beta_val, c_f32m4, vector_length);
        // RVV converts NaN to the largest integer, where serial gives zero
        result_f32m4 = __riscv_vfmerge_vfm_f32m4(
            result_f32m4, 0.0f, __riscv_vmfne_vv_f32m4_b8(result_f32m4, result_f32m4, vector_length), vector_length);
        vint32m4_t result_i32m4 = __riscv_vfcvt_x_f_v_i32m4(result_f32m4, vector_length);
        result_i32m4 = __riscv_vmax_vx_i32m4(result_i32m4, -128, vector_length);
        result_i32m4 = __riscv_vmin_vx_i32m4(result_i32m4, 127, vector_length);
        vint16m2_t result_i16m2 = __riscv_vncvt_x_x_w_i16m2(result_i32m4, vector_length);
        vint8m1_t result_i8m1 = __riscv_vncvt_x_x_w_i8m1(result_i16m2, vector_length);
        __riscv_vse8_v_i8m1(result, result_i8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u8_rvv(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                           nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1(a, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1(b, vector_length);
        vuint8m1_t c_u8m1 = __riscv_vle8_v_u8m1(c, vector_length);
        vuint16m2_t a_u16m2 = __riscv_vwaddu_vx_u16m2(a_u8m1, 0, vector_length);
        vuint32m4_t a_u32m4 = __riscv_vwaddu_vx_u32m4(a_u16m2, 0, vector_length);
        vfloat32m4_t a_f32m4 = __riscv_vfcvt_f_xu_v_f32m4(a_u32m4, vector_length);
        vuint16m2_t b_u16m2 = __riscv_vwaddu_vx_u16m2(b_u8m1, 0, vector_length);
        vuint32m4_t b_u32m4 = __riscv_vwaddu_vx_u32m4(b_u16m2, 0, vector_length);
        vfloat32m4_t b_f32m4 = __riscv_vfcvt_f_xu_v_f32m4(b_u32m4, vector_length);
        vuint16m2_t c_u16m2 = __riscv_vwaddu_vx_u16m2(c_u8m1, 0, vector_length);
        vuint32m4_t c_u32m4 = __riscv_vwaddu_vx_u32m4(c_u16m2, 0, vector_length);
        vfloat32m4_t c_f32m4 = __riscv_vfcvt_f_xu_v_f32m4(c_u32m4, vector_length);
        vfloat32m4_t product_f32m4 = __riscv_vfmul_vv_f32m4(a_f32m4, b_f32m4, vector_length);
        vfloat32m4_t scaled_product_f32m4 = __riscv_vfmul_vf_f32m4(product_f32m4, alpha_val, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmacc_vf_f32m4(scaled_product_f32m4, beta_val, c_f32m4, vector_length);
        // vfmax returns the non-NaN operand, so NaNs clamp to zero along with negatives
        result_f32m4 = __riscv_vfmax_vf_f32m4(result_f32m4, 0.0f, vector_length);
        vuint32m4_t result_u32m4 = __riscv_vfcvt_xu_f_v_u32m4(result_f32m4, vector_length);
        result_u32m4 = __riscv_vminu_vx_u32m4(result_u32m4, 255, vector_length);
        vuint16m2_t result_u16m2 = __riscv_vncvt_x_x_w_u16m2(result_u32m4, vector_length);
        vuint8m1_t result_u8m1 = __riscv_vncvt_x_x_w_u8m1(result_u16m2, vector_length);
        __riscv_vse8_v_u8m1(result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i16_rvv(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vint16m1_t a_i16m1 = __riscv_vle16_v_i16m1(a, vector_length);
        vint16m1_t b_i16m1 = __riscv_vle16_v_i16m1(b, vector_length);
        vint16m1_t c_i16m1 = __riscv_vle16_v_i16m1(c, vector_length);
        vint32m2_t a_i32m2 = __riscv_vwadd_vx_i32m2(a_i16m1, 0, vector_length);
        vfloat32m2_t a_f32m2 = __riscv_vfcvt_f_x_v_f32m2(a_i32m2, vector_length);
        vint32m2_t b_i32m2 = __riscv_vwadd_vx_i32m2(b_i16m1, 0, vector_length);
        vfloat32m2_t b_f32m2 = __riscv_vfcvt_f_x_v_f32m2(b_i32m2, vector_length);
        vint32m2_t c_i32m2 = __riscv_vwadd_vx_i32m2(c_i16m1, 0, vector_length);
        vfloat32m2_t c_f32m2 = __riscv_vfcvt_f_x_v_f32m2(c_i32m2, vector_length);
        vfloat32m2_t product_f32m2 = __riscv_vfmul_vv_f32m2(a_f32m2, b_f32m2, vector_length);
        vfloat32m2_t scaled_product_f32m2 = __riscv_vfmul_vf_f32m2(product_f32m2, alpha_val, vector_length);
        vfloat32m2_t result_f32m2 = __riscv_vfmacc_vf_f32m2(scaled_product_f32m2, beta_val, c_f32m2, vector_length);
        // RVV converts NaN to the largest integer, where serial gives zero
        result_f32m2 = __riscv_vfmerge_vfm_f32m2(
            result_f32m2, 0.0f, __riscv_vmfne_vv_f32m2_b16(result_f32m2, result_f32m2, vector_length), vector_length);
        vint32m2_t result_i32m2 = __riscv_vfcvt_x_f_v_i32m2(result_f32m2, vector_length);
        result_i32m2 = __riscv_vmax_vx_i32m2(result_i32m2, -32768, vector_length);
        result_i32m2 = __riscv_vmin_vx_i32m2(result_i32m2, 32767, vector_length);
        vint16m1_t result_i16m1 = __riscv_vncvt_x_x_w_i16m1(result_i32m2, vector_length);
        __riscv_vse16_v_i16m1(result, result_i16m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u16_rvv(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(n);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1(a, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1(b, vector_length);
        vuint16m1_t c_u16m1 = __riscv_vle16_v_u16m1(c, vector_length);
        vuint32m2_t a_u32m2 = __riscv_vwaddu_vx_u32m2(a_u16m1, 0, vector_length);
        vfloat32m2_t a_f32m2 = __riscv_vfcvt_f_xu_v_f32m2(a_u32m2, vector_length);
        vuint32m2_t b_u32m2 = __riscv_vwaddu_vx_u32m2(b_u16m1, 0, vector_length);
        vfloat32m2_t b_f32m2 = __riscv_vfcvt_f_xu_v_f32m2(b_u32m2, vector_length);
        vuint32m2_t c_u32m2 = __riscv_vwaddu_vx_u32m2(c_u16m1, 0, vector_length);
        vfloat32m2_t c_f32m2 = __riscv_vfcvt_f_xu_v_f32m2(c_u32m2, vector_length);
        vfloat32m2_t product_f32m2 = __riscv_vfmul_vv_f32m2(a_f32m2, b_f32m2, vector_length);
        vfloat32m2_t scaled_product_f32m2 = __riscv_vfmul_vf_f32m2(product_f32m2, alpha_val, vector_length);
        vfloat32m2_t result_f32m2 = __riscv_vfmacc_vf_f32m2(scaled_product_f32m2, beta_val, c_f32m2, vector_length);
        // vfmax returns the non-NaN operand, so NaNs clamp to zero along with negatives
        result_f32m2 = __riscv_vfmax_vf_f32m2(result_f32m2, 0.0f, vector_length);
        vuint32m2_t result_u32m2 = __riscv_vfcvt_xu_f_v_u32m2(result_f32m2, vector_length);
        result_u32m2 = __riscv_vminu_vx_u32m2(result_u32m2, 65535, vector_length);
        vuint16m1_t result_u16m1 = __riscv_vncvt_x_x_w_u16m1(result_u32m2, vector_length);
        __riscv_vse16_v_u16m1(result, result_u16m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i32_rvv(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(n);
        vint32m1_t a_i32m1 = __riscv_vle32_v_i32m1(a, vector_length);
        vint32m1_t b_i32m1 = __riscv_vle32_v_i32m1(b, vector_length);
        vint32m1_t c_i32m1 = __riscv_vle32_v_i32m1(c, vector_length);
        vfloat64m2_t a_f64m2 = __riscv_vfwcvt_f_x_v_f64m2(a_i32m1, vector_length);
        vfloat64m2_t b_f64m2 = __riscv_vfwcvt_f_x_v_f64m2(b_i32m1, vector_length);
        vfloat64m2_t c_f64m2 = __riscv_vfwcvt_f_x_v_f64m2(c_i32m1, vector_length);
        vfloat64m2_t product_f64m2 = __riscv_vfmul_vv_f64m2(a_f64m2, b_f64m2, vector_length);
        vfloat64m2_t scaled_product_f64m2 = __riscv_vfmul_vf_f64m2(product_f64m2, alpha_val, vector_length);
        vfloat64m2_t result_f64m2 = __riscv_vfmacc_vf_f64m2(scaled_product_f64m2, beta_val, c_f64m2, vector_length);
        // Zero NaNs first, as vfmax returns the non-NaN operand and would clamp them to INT32_MIN
        result_f64m2 = __riscv_vfmerge_vfm_f64m2(
            result_f64m2, 0.0, __riscv_vmfne_vv_f64m2_b32(result_f64m2, result_f64m2, vector_length), vector_length);
        result_f64m2 = __riscv_vfmax_vf_f64m2(result_f64m2, -2147483648.0, vector_length);
        result_f64m2 = __riscv_vfmin_vf_f64m2(result_f64m2, 2147483647.0, vector_length);
        vint32m1_t result_i32m1 = __riscv_vfncvt_x_f_w_i32m1(result_f64m2, vector_length);
        __riscv_vse32_v_i32m1(result, result_i32m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u32_rvv(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(n);
        vuint32m1_t a_u32m1 = __riscv_vle32_v_u32m1(a, vector_length);
        vuint32m1_t b_u32m1 = __riscv_vle32_v_u32m1(b, vector_length);
        vuint32m1_t c_u32m1 = __riscv_vle32_v_u32m1(c, vector_length);
        vfloat64m2_t a_f64m2 = __riscv_vfwcvt_f_xu_v_f64m2(a_u32m1, vector_length);
        vfloat64m2_t b_f64m2 = __riscv_vfwcvt_f_xu_v_f64m2(b_u32m1, vector_length);
        vfloat64m2_t c_f64m2 = __riscv_vfwcvt_f_xu_v_f64m2(c_u32m1, vector_length);
        vfloat64m2_t product_f64m2 = __riscv_vfmul_vv_f64m2(a_f64m2, b_f64m2, vector_length);
        vfloat64m2_t scaled_product_f64m2 = __riscv_vfmul_vf_f64m2(product_f64m2, alpha_val, vector_length);
        vfloat64m2_t result_f64m2 = __riscv_vfmacc_vf_f64m2(scaled_product_f64m2, beta_val, c_f64m2, vector_length);
        result_f64m2 = __riscv_vfmax_vf_f64m2(result_f64m2, 0.0, vector_length);
        result_f64m2 = __riscv_vfmin_vf_f64m2(result_f64m2, 4294967295.0, vector_length);
        vuint32m1_t result_u32m1 = __riscv_vfncvt_xu_f_w_u32m1(result_f64m2, vector_length);
        __riscv_vse32_v_u32m1(result, result_u32m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i64_rvv(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vint64m4_t a_i64m4 = __riscv_vle64_v_i64m4(a, vector_length);
        vint64m4_t b_i64m4 = __riscv_vle64_v_i64m4(b, vector_length);
        vint64m4_t c_i64m4 = __riscv_vle64_v_i64m4(c, vector_length);
        vfloat64m4_t a_f64m4 = __riscv_vfcvt_f_x_v_f64m4(a_i64m4, vector_length);
        vfloat64m4_t b_f64m4 = __riscv_vfcvt_f_x_v_f64m4(b_i64m4, vector_length);
        vfloat64m4_t c_f64m4 = __riscv_vfcvt_f_x_v_f64m4(c_i64m4, vector_length);
        vfloat64m4_t product_f64m4 = __riscv_vfmul_vv_f64m4(a_f64m4, b_f64m4, vector_length);
        vfloat64m4_t scaled_product_f64m4 = __riscv_vfmul_vf_f64m4(product_f64m4, alpha_val, vector_length);
        vfloat64m4_t result_f64m4 = __riscv_vfmacc_vf_f64m4(scaled_product_f64m4, beta_val, c_f64m4, vector_length);
        // RVV converts NaN to the largest integer, where serial gives zero
        result_f64m4 = __riscv_vfmerge_vfm_f64m4(
            result_f64m4, 0.0, __riscv_vmfne_vv_f64m4_b16(result_f64m4, result_f64m4, vector_length), vector_length);
        vint64m4_t result_i64m4 = __riscv_vfcvt_x_f_v_i64m4(result_f64m4, vector_length);
        __riscv_vse64_v_i64m4(result, result_i64m4, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u64_rvv(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(n);
        vuint64m4_t a_u64m4 = __riscv_vle64_v_u64m4(a, vector_length);
        vuint64m4_t b_u64m4 = __riscv_vle64_v_u64m4(b, vector_length);
        vuint64m4_t c_u64m4 = __riscv_vle64_v_u64m4(c, vector_length);
        vfloat64m4_t a_f64m4 = __riscv_vfcvt_f_xu_v_f64m4(a_u64m4, vector_length);
        vfloat64m4_t b_f64m4 = __riscv_vfcvt_f_xu_v_f64m4(b_u64m4, vector_length);
        vfloat64m4_t c_f64m4 = __riscv_vfcvt_f_xu_v_f64m4(c_u64m4, vector_length);
        vfloat64m4_t product_f64m4 = __riscv_vfmul_vv_f64m4(a_f64m4, b_f64m4, vector_length);
        vfloat64m4_t scaled_product_f64m4 = __riscv_vfmul_vf_f64m4(product_f64m4, alpha_val, vector_length);
        vfloat64m4_t result_f64m4 = __riscv_vfmacc_vf_f64m4(scaled_product_f64m4, beta_val, c_f64m4, vector_length);
        result_f64m4 = __riscv_vfmax_vf_f64m4(result_f64m4, 0.0, vector_length);
        vuint64m4_t result_u64m4 = __riscv_vfcvt_xu_f_v_u64m4(result_f64m4, vector_length);
        __riscv_vse64_v_u64m4(result, result_u64m4, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e4m3_rvv(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b, vector_length);
        vuint8m1_t c_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)c, vector_length);
        vfloat32m4_t a_f32m4 = nk_e4m3m1_to_f32m4_rvv_(a_u8m1, vector_length);
        vfloat32m4_t b_f32m4 = nk_e4m3m1_to_f32m4_rvv_(b_u8m1, vector_length);
        vfloat32m4_t c_f32m4 = nk_e4m3m1_to_f32m4_rvv_(c_u8m1, vector_length);
        vfloat32m4_t product_f32m4 = __riscv_vfmul_vv_f32m4(a_f32m4, b_f32m4, vector_length);
        vfloat32m4_t scaled_product_f32m4 = __riscv_vfmul_vf_f32m4(product_f32m4, alpha_val, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmacc_vf_f32m4(scaled_product_f32m4, beta_val, c_f32m4, vector_length);
        vuint8m1_t result_u8m1 = nk_f32m4_to_e4m3m1_rvv_(result_f32m4, vector_length);
        __riscv_vse8_v_u8m1((nk_u8_t *)result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e5m2_rvv(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha, beta_val = *beta;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a += vector_length, b += vector_length, c += vector_length, result += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b, vector_length);
        vuint8m1_t c_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)c, vector_length);
        vfloat32m4_t a_f32m4 = nk_e5m2m1_to_f32m4_rvv_(a_u8m1, vector_length);
        vfloat32m4_t b_f32m4 = nk_e5m2m1_to_f32m4_rvv_(b_u8m1, vector_length);
        vfloat32m4_t c_f32m4 = nk_e5m2m1_to_f32m4_rvv_(c_u8m1, vector_length);
        vfloat32m4_t product_f32m4 = __riscv_vfmul_vv_f32m4(a_f32m4, b_f32m4, vector_length);
        vfloat32m4_t scaled_product_f32m4 = __riscv_vfmul_vf_f32m4(product_f32m4, alpha_val, vector_length);
        vfloat32m4_t result_f32m4 = __riscv_vfmacc_vf_f32m4(scaled_product_f32m4, beta_val, c_f32m4, vector_length);
        vuint8m1_t result_u8m1 = nk_f32m4_to_e5m2m1_rvv_(result_f32m4, vector_length);
        __riscv_vse8_v_u8m1((nk_u8_t *)result, result_u8m1, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32c_rvv(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                               nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f32_t beta_real = beta->real, beta_imag = beta->imag;
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a_f32 += vector_length * 2, result_f32 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e32m2(n);
        vfloat32m2x2_t a_f32m2x2 = __riscv_vlseg2e32_v_f32m2x2(a_f32, vector_length);
        vfloat32m2_t a_real_f32m2 = __riscv_vget_v_f32m2x2_f32m2(a_f32m2x2, 0);
        vfloat32m2_t a_imag_f32m2 = __riscv_vget_v_f32m2x2_f32m2(a_f32m2x2, 1);
        vfloat32m2_t y_real_f32m2 = __riscv_vfmv_v_f_f32m2(beta_real, vector_length);
        y_real_f32m2 = __riscv_vfmacc_vf_f32m2(y_real_f32m2, alpha_real, a_real_f32m2, vector_length);
        y_real_f32m2 = __riscv_vfnmsac_vf_f32m2(y_real_f32m2, alpha_imag, a_imag_f32m2, vector_length);
        vfloat32m2_t y_imag_f32m2 = __riscv_vfmv_v_f_f32m2(beta_imag, vector_length);
        y_imag_f32m2 = __riscv_vfmacc_vf_f32m2(y_imag_f32m2, alpha_real, a_imag_f32m2, vector_length);
        y_imag_f32m2 = __riscv_vfmacc_vf_f32m2(y_imag_f32m2, alpha_imag, a_real_f32m2, vector_length);
        vfloat32m2x2_t out_f32m2x2 = __riscv_vcreate_v_f32m2x2(y_real_f32m2, y_imag_f32m2);
        __riscv_vsseg2e32_v_f32m2x2(result_f32, out_f32m2x2, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64c_rvv(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                               nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f64_t beta_real = beta->real, beta_imag = beta->imag;
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a_f64 += vector_length * 2, result_f64 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e64m2(n);
        vfloat64m2x2_t a_f64m2x2 = __riscv_vlseg2e64_v_f64m2x2(a_f64, vector_length);
        vfloat64m2_t a_real_f64m2 = __riscv_vget_v_f64m2x2_f64m2(a_f64m2x2, 0);
        vfloat64m2_t a_imag_f64m2 = __riscv_vget_v_f64m2x2_f64m2(a_f64m2x2, 1);
        vfloat64m2_t y_real_f64m2 = __riscv_vfmv_v_f_f64m2(beta_real, vector_length);
        y_real_f64m2 = __riscv_vfmacc_vf_f64m2(y_real_f64m2, alpha_real, a_real_f64m2, vector_length);
        y_real_f64m2 = __riscv_vfnmsac_vf_f64m2(y_real_f64m2, alpha_imag, a_imag_f64m2, vector_length);
        vfloat64m2_t y_imag_f64m2 = __riscv_vfmv_v_f_f64m2(beta_imag, vector_length);
        y_imag_f64m2 = __riscv_vfmacc_vf_f64m2(y_imag_f64m2, alpha_real, a_imag_f64m2, vector_length);
        y_imag_f64m2 = __riscv_vfmacc_vf_f64m2(y_imag_f64m2, alpha_imag, a_real_f64m2, vector_length);
        vfloat64m2x2_t out_f64m2x2 = __riscv_vcreate_v_f64m2x2(y_real_f64m2, y_imag_f64m2);
        __riscv_vsseg2e64_v_f64m2x2(result_f64, out_f64m2x2, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32c_rvv(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                               nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f32_t beta_real = beta->real, beta_imag = beta->imag;
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t const *b_f32 = (nk_f32_t const *)b;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a_f32 += vector_length * 2, b_f32 += vector_length * 2, result_f32 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e32m2(n);
        vfloat32m2x2_t a_f32m2x2 = __riscv_vlseg2e32_v_f32m2x2(a_f32, vector_length);
        vfloat32m2x2_t b_f32m2x2 = __riscv_vlseg2e32_v_f32m2x2(b_f32, vector_length);
        vfloat32m2_t a_real_f32m2 = __riscv_vget_v_f32m2x2_f32m2(a_f32m2x2, 0);
        vfloat32m2_t a_imag_f32m2 = __riscv_vget_v_f32m2x2_f32m2(a_f32m2x2, 1);
        vfloat32m2_t b_real_f32m2 = __riscv_vget_v_f32m2x2_f32m2(b_f32m2x2, 0);
        vfloat32m2_t b_imag_f32m2 = __riscv_vget_v_f32m2x2_f32m2(b_f32m2x2, 1);
        vfloat32m2_t ya_real_f32m2 = __riscv_vfmul_vf_f32m2(a_real_f32m2, alpha_real, vector_length);
        ya_real_f32m2 = __riscv_vfnmsac_vf_f32m2(ya_real_f32m2, alpha_imag, a_imag_f32m2, vector_length);
        vfloat32m2_t ya_imag_f32m2 = __riscv_vfmul_vf_f32m2(a_imag_f32m2, alpha_real, vector_length);
        ya_imag_f32m2 = __riscv_vfmacc_vf_f32m2(ya_imag_f32m2, alpha_imag, a_real_f32m2, vector_length);
        vfloat32m2_t y_real_f32m2 = __riscv_vfmacc_vf_f32m2(ya_real_f32m2, beta_real, b_real_f32m2, vector_length);
        y_real_f32m2 = __riscv_vfnmsac_vf_f32m2(y_real_f32m2, beta_imag, b_imag_f32m2, vector_length);
        vfloat32m2_t y_imag_f32m2 = __riscv_vfmacc_vf_f32m2(ya_imag_f32m2, beta_real, b_imag_f32m2, vector_length);
        y_imag_f32m2 = __riscv_vfmacc_vf_f32m2(y_imag_f32m2, beta_imag, b_real_f32m2, vector_length);
        vfloat32m2x2_t out_f32m2x2 = __riscv_vcreate_v_f32m2x2(y_real_f32m2, y_imag_f32m2);
        __riscv_vsseg2e32_v_f32m2x2(result_f32, out_f32m2x2, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64c_rvv(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                               nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f64_t beta_real = beta->real, beta_imag = beta->imag;
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t const *b_f64 = (nk_f64_t const *)b;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    for (nk_size_t vector_length; n > 0;
         n -= vector_length, a_f64 += vector_length * 2, b_f64 += vector_length * 2, result_f64 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e64m2(n);
        vfloat64m2x2_t a_f64m2x2 = __riscv_vlseg2e64_v_f64m2x2(a_f64, vector_length);
        vfloat64m2x2_t b_f64m2x2 = __riscv_vlseg2e64_v_f64m2x2(b_f64, vector_length);
        vfloat64m2_t a_real_f64m2 = __riscv_vget_v_f64m2x2_f64m2(a_f64m2x2, 0);
        vfloat64m2_t a_imag_f64m2 = __riscv_vget_v_f64m2x2_f64m2(a_f64m2x2, 1);
        vfloat64m2_t b_real_f64m2 = __riscv_vget_v_f64m2x2_f64m2(b_f64m2x2, 0);
        vfloat64m2_t b_imag_f64m2 = __riscv_vget_v_f64m2x2_f64m2(b_f64m2x2, 1);
        vfloat64m2_t ya_real_f64m2 = __riscv_vfmul_vf_f64m2(a_real_f64m2, alpha_real, vector_length);
        ya_real_f64m2 = __riscv_vfnmsac_vf_f64m2(ya_real_f64m2, alpha_imag, a_imag_f64m2, vector_length);
        vfloat64m2_t ya_imag_f64m2 = __riscv_vfmul_vf_f64m2(a_imag_f64m2, alpha_real, vector_length);
        ya_imag_f64m2 = __riscv_vfmacc_vf_f64m2(ya_imag_f64m2, alpha_imag, a_real_f64m2, vector_length);
        vfloat64m2_t y_real_f64m2 = __riscv_vfmacc_vf_f64m2(ya_real_f64m2, beta_real, b_real_f64m2, vector_length);
        y_real_f64m2 = __riscv_vfnmsac_vf_f64m2(y_real_f64m2, beta_imag, b_imag_f64m2, vector_length);
        vfloat64m2_t y_imag_f64m2 = __riscv_vfmacc_vf_f64m2(ya_imag_f64m2, beta_real, b_imag_f64m2, vector_length);
        y_imag_f64m2 = __riscv_vfmacc_vf_f64m2(y_imag_f64m2, beta_imag, b_real_f64m2, vector_length);
        vfloat64m2x2_t out_f64m2x2 = __riscv_vcreate_v_f64m2x2(y_real_f64m2, y_imag_f64m2);
        __riscv_vsseg2e64_v_f64m2x2(result_f64, out_f64m2x2, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32c_rvv(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                             nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f32_t beta_real = beta->real, beta_imag = beta->imag;
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t const *b_f32 = (nk_f32_t const *)b;
    nk_f32_t const *c_f32 = (nk_f32_t const *)c;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    for (nk_size_t vector_length; n > 0; n -= vector_length, a_f32 += vector_length * 2, b_f32 += vector_length * 2,
                                         c_f32 += vector_length * 2, result_f32 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e32m2(n);
        vfloat32m2x2_t a_f32m2x2 = __riscv_vlseg2e32_v_f32m2x2(a_f32, vector_length);
        vfloat32m2x2_t b_f32m2x2 = __riscv_vlseg2e32_v_f32m2x2(b_f32, vector_length);
        vfloat32m2x2_t c_f32m2x2 = __riscv_vlseg2e32_v_f32m2x2(c_f32, vector_length);
        vfloat32m2_t a_real_f32m2 = __riscv_vget_v_f32m2x2_f32m2(a_f32m2x2, 0);
        vfloat32m2_t a_imag_f32m2 = __riscv_vget_v_f32m2x2_f32m2(a_f32m2x2, 1);
        vfloat32m2_t b_real_f32m2 = __riscv_vget_v_f32m2x2_f32m2(b_f32m2x2, 0);
        vfloat32m2_t b_imag_f32m2 = __riscv_vget_v_f32m2x2_f32m2(b_f32m2x2, 1);
        vfloat32m2_t c_real_f32m2 = __riscv_vget_v_f32m2x2_f32m2(c_f32m2x2, 0);
        vfloat32m2_t c_imag_f32m2 = __riscv_vget_v_f32m2x2_f32m2(c_f32m2x2, 1);
        vfloat32m2_t ab_real_f32m2 = __riscv_vfmul_vv_f32m2(a_real_f32m2, b_real_f32m2, vector_length);
        ab_real_f32m2 = __riscv_vfnmsac_vv_f32m2(ab_real_f32m2, a_imag_f32m2, b_imag_f32m2, vector_length);
        vfloat32m2_t ab_imag_f32m2 = __riscv_vfmul_vv_f32m2(a_real_f32m2, b_imag_f32m2, vector_length);
        ab_imag_f32m2 = __riscv_vfmacc_vv_f32m2(ab_imag_f32m2, a_imag_f32m2, b_real_f32m2, vector_length);
        vfloat32m2_t y_real_f32m2 = __riscv_vfmul_vf_f32m2(ab_real_f32m2, alpha_real, vector_length);
        y_real_f32m2 = __riscv_vfnmsac_vf_f32m2(y_real_f32m2, alpha_imag, ab_imag_f32m2, vector_length);
        vfloat32m2_t y_imag_f32m2 = __riscv_vfmul_vf_f32m2(ab_imag_f32m2, alpha_real, vector_length);
        y_imag_f32m2 = __riscv_vfmacc_vf_f32m2(y_imag_f32m2, alpha_imag, ab_real_f32m2, vector_length);
        y_real_f32m2 = __riscv_vfmacc_vf_f32m2(y_real_f32m2, beta_real, c_real_f32m2, vector_length);
        y_real_f32m2 = __riscv_vfnmsac_vf_f32m2(y_real_f32m2, beta_imag, c_imag_f32m2, vector_length);
        y_imag_f32m2 = __riscv_vfmacc_vf_f32m2(y_imag_f32m2, beta_real, c_imag_f32m2, vector_length);
        y_imag_f32m2 = __riscv_vfmacc_vf_f32m2(y_imag_f32m2, beta_imag, c_real_f32m2, vector_length);
        vfloat32m2x2_t out_f32m2x2 = __riscv_vcreate_v_f32m2x2(y_real_f32m2, y_imag_f32m2);
        __riscv_vsseg2e32_v_f32m2x2(result_f32, out_f32m2x2, vector_length);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64c_rvv(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                             nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f64_t beta_real = beta->real, beta_imag = beta->imag;
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t const *b_f64 = (nk_f64_t const *)b;
    nk_f64_t const *c_f64 = (nk_f64_t const *)c;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    for (nk_size_t vector_length; n > 0; n -= vector_length, a_f64 += vector_length * 2, b_f64 += vector_length * 2,
                                         c_f64 += vector_length * 2, result_f64 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e64m2(n);
        vfloat64m2x2_t a_f64m2x2 = __riscv_vlseg2e64_v_f64m2x2(a_f64, vector_length);
        vfloat64m2x2_t b_f64m2x2 = __riscv_vlseg2e64_v_f64m2x2(b_f64, vector_length);
        vfloat64m2x2_t c_f64m2x2 = __riscv_vlseg2e64_v_f64m2x2(c_f64, vector_length);
        vfloat64m2_t a_real_f64m2 = __riscv_vget_v_f64m2x2_f64m2(a_f64m2x2, 0);
        vfloat64m2_t a_imag_f64m2 = __riscv_vget_v_f64m2x2_f64m2(a_f64m2x2, 1);
        vfloat64m2_t b_real_f64m2 = __riscv_vget_v_f64m2x2_f64m2(b_f64m2x2, 0);
        vfloat64m2_t b_imag_f64m2 = __riscv_vget_v_f64m2x2_f64m2(b_f64m2x2, 1);
        vfloat64m2_t c_real_f64m2 = __riscv_vget_v_f64m2x2_f64m2(c_f64m2x2, 0);
        vfloat64m2_t c_imag_f64m2 = __riscv_vget_v_f64m2x2_f64m2(c_f64m2x2, 1);
        vfloat64m2_t ab_real_f64m2 = __riscv_vfmul_vv_f64m2(a_real_f64m2, b_real_f64m2, vector_length);
        ab_real_f64m2 = __riscv_vfnmsac_vv_f64m2(ab_real_f64m2, a_imag_f64m2, b_imag_f64m2, vector_length);
        vfloat64m2_t ab_imag_f64m2 = __riscv_vfmul_vv_f64m2(a_real_f64m2, b_imag_f64m2, vector_length);
        ab_imag_f64m2 = __riscv_vfmacc_vv_f64m2(ab_imag_f64m2, a_imag_f64m2, b_real_f64m2, vector_length);
        vfloat64m2_t y_real_f64m2 = __riscv_vfmul_vf_f64m2(ab_real_f64m2, alpha_real, vector_length);
        y_real_f64m2 = __riscv_vfnmsac_vf_f64m2(y_real_f64m2, alpha_imag, ab_imag_f64m2, vector_length);
        vfloat64m2_t y_imag_f64m2 = __riscv_vfmul_vf_f64m2(ab_imag_f64m2, alpha_real, vector_length);
        y_imag_f64m2 = __riscv_vfmacc_vf_f64m2(y_imag_f64m2, alpha_imag, ab_real_f64m2, vector_length);
        y_real_f64m2 = __riscv_vfmacc_vf_f64m2(y_real_f64m2, beta_real, c_real_f64m2, vector_length);
        y_real_f64m2 = __riscv_vfnmsac_vf_f64m2(y_real_f64m2, beta_imag, c_imag_f64m2, vector_length);
        y_imag_f64m2 = __riscv_vfmacc_vf_f64m2(y_imag_f64m2, beta_real, c_imag_f64m2, vector_length);
        y_imag_f64m2 = __riscv_vfmacc_vf_f64m2(y_imag_f64m2, beta_imag, c_real_f64m2, vector_length);
        vfloat64m2x2_t out_f64m2x2 = __riscv_vcreate_v_f64m2x2(y_real_f64m2, y_imag_f64m2);
        __riscv_vsseg2e64_v_f64m2x2(result_f64, out_f64m2x2, vector_length);
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

#endif // NUMKONG_TARGET_RVV

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVV_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_EACH_RVV_H
