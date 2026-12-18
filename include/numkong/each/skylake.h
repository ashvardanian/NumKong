/**
 *  @file include/numkong/each/skylake.h
 *  @author Ash Vardanian
 *  @date October 19, 2024
 *  @brief SIMD-accelerated elementwise arithmetic for Skylake.
 *
 *  @sa c/numkong/each.h
 *
 *  @section skylake_elementwise_instructions Relevant Instructions
 *
 *  @verbatim
 *  Intrinsic              Instruction                  SKL        ICL        Genoa
 *  _mm512_add_ps          VADDPS (ZMM, ZMM, ZMM)       4cy @ p05  4cy @ p0   3cy @ p01
 *  _mm512_fmadd_ps        VFMADD132PS (ZMM, ZMM, ZMM)  4cy @ p05  4cy @ p0   4cy @ p01
 *  _mm512_mul_ps          VMULPS (ZMM, ZMM, ZMM)       4cy @ p05  4cy @ p0   3cy @ p01
 *  _mm512_cvtph_ps        VCVTPH2PS (ZMM, YMM)         5cy @ p05  7cy @ p0   5cy @ p01
 *  _mm512_maskz_loadu_ps  VMOVUPS (ZMM {K}, M512)      7cy @ p23  7cy @ p23  7cy @ p23
 *  _mm512_mask_storeu_ps  VMOVUPS (M512 {K}, ZMM)      4cy @ p4   4cy @ p4   4cy @ p4
 *  @endverbatim
 *
 *  Skylake-X server chips have dual 512-bit FMA units enabling 0.5cy throughput for arithmetic
 *  operations. AVX-512 masked loads and stores eliminate branch misprediction penalties for partial
 *  vector processing. Note that client Skylake chips may throttle frequency when executing 512-bit
 *  instructions continuously.
 */
#ifndef NUMKONG_EACH_SKYLAKE_H
#define NUMKONG_EACH_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/types.h"           // `nk_e4m3_t`
#include "numkong/cast/skylake.h"    // `nk_e4m3x16_to_f32x16_skylake_`
#include "numkong/each/haswell.h"    // `nk_add_f16_haswell_`
#include "numkong/reduce/skylake.h"  // `nk_reduce_moments_chunked_f32_skylake_`
#include "numkong/spatial/skylake.h" // `nk_rsqrt_f32x16_skylake_`
#include "numkong/scalar/serial.h"   // `nk_f32_exp2_serial_`
#include "numkong/each/serial.h"     // `nk_each_prescale_f32_serial_`, `nk_each_rms_scale_f64_serial_`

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

/** Adds @p n F64 values of @p a and @p b elementwise. */
NUMKONG_INLINE void nk_add_f64_skylake_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result) {
    __m512d a_vec, b_vec, sum_vec;
    __mmask8 mask_m8 = 0xFF;
nk_each_sum_f64_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_vec = _mm512_maskz_loadu_pd(mask_m8, a);
        b_vec = _mm512_maskz_loadu_pd(mask_m8, b);
        n = 0;
    }
    else {
        a_vec = _mm512_loadu_pd(a);
        b_vec = _mm512_loadu_pd(b);
        a += 8, b += 8, n -= 8;
    }
    sum_vec = _mm512_add_pd(a_vec, b_vec);
    _mm512_mask_storeu_pd(result, mask_m8, sum_vec);
    result += 8;
    if (n) goto nk_each_sum_f64_skylake_cycle;
}

/** Computes <tt>alpha * a + beta</tt> over @p n F64 values. */
NUMKONG_INLINE void nk_affine_f64_skylake_(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha, nk_f64_t const *beta,
                                           nk_f64_t *result) {
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m512d a_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF;
nk_each_scale_f64_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, a);
        n = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a);
        a += 8, n -= 8;
    }
    result_f64x8 = _mm512_fmadd_pd(a_f64x8, alpha_f64x8, beta_f64x8);
    _mm512_mask_storeu_pd(result, mask_m8, result_f64x8);
    result += 8;
    if (n) goto nk_each_scale_f64_skylake_cycle;
}

/** Adds @p n F32 values of @p a and @p b elementwise. */
NUMKONG_INLINE void nk_add_f32_skylake_(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result) {
    __m512 a_vec, b_vec, sum_vec;
    __mmask16 mask_m16 = 0xFFFF;

nk_each_sum_f32_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_vec = _mm512_maskz_loadu_ps(mask_m16, a);
        b_vec = _mm512_maskz_loadu_ps(mask_m16, b);
        n = 0;
    }
    else {
        a_vec = _mm512_loadu_ps(a);
        b_vec = _mm512_loadu_ps(b);
        a += 16, b += 16, n -= 16;
    }
    sum_vec = _mm512_add_ps(a_vec, b_vec);
    _mm512_mask_storeu_ps(result, mask_m16, sum_vec);
    result += 16;
    if (n) goto nk_each_sum_f32_skylake_cycle;
}

/** Computes <tt>alpha * a + beta</tt> over @p n F32 values. */
NUMKONG_INLINE void nk_affine_f32_skylake_(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                           nk_f32_t *result) {
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m512 a_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;

nk_each_scale_f32_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_f32x16 = _mm512_maskz_loadu_ps(mask_m16, a);
        n = 0;
    }
    else {
        a_f32x16 = _mm512_loadu_ps(a);
        a += 16, n -= 16;
    }
    result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
    _mm512_mask_storeu_ps(result, mask_m16, result_f32x16);
    result += 16;
    if (n) goto nk_each_scale_f32_skylake_cycle;
}

/** Adds @p n BF16 values of @p a and @p b elementwise, in F32. */
NUMKONG_INLINE void nk_add_bf16_skylake_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result) {
    __m256i a_bf16_vec, b_bf16_vec, sum_bf16_vec;
    __m512 a_vec, b_vec, sum_vec;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_sum_bf16_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_bf16_vec = _mm256_maskz_loadu_epi16(mask_m16, a);
        b_bf16_vec = _mm256_maskz_loadu_epi16(mask_m16, b);
        n = 0;
    }
    else {
        a_bf16_vec = _mm256_loadu_epi16(a);
        b_bf16_vec = _mm256_loadu_epi16(b);
        a += 16, b += 16, n -= 16;
    }
    a_vec = nk_bf16x16_to_f32x16_skylake_(a_bf16_vec);
    b_vec = nk_bf16x16_to_f32x16_skylake_(b_bf16_vec);
    sum_vec = _mm512_add_ps(a_vec, b_vec);
    sum_bf16_vec = nk_f32x16_to_bf16x16_skylake_(sum_vec);
    _mm256_mask_storeu_epi16(result, mask_m16, sum_bf16_vec);
    result += 16;
    if (n) goto nk_each_sum_bf16_skylake_cycle;
}

/** Computes <tt>alpha * a + beta</tt> over @p n BF16 values, in F32. */
NUMKONG_INLINE void nk_affine_bf16_skylake_(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                            nk_f32_t const *beta, nk_bf16_t *result) {
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m256i a_bf16x16, result_bf16x16;
    __m512 a_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_scale_bf16_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_bf16x16 = _mm256_maskz_loadu_epi16(mask_m16, a);
        n = 0;
    }
    else {
        a_bf16x16 = _mm256_loadu_epi16(a);
        a += 16, n -= 16;
    }
    a_f32x16 = nk_bf16x16_to_f32x16_skylake_(a_bf16x16);
    result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
    result_bf16x16 = nk_f32x16_to_bf16x16_skylake_(result_f32x16);
    _mm256_mask_storeu_epi16(result, mask_m16, result_bf16x16);
    result += 16;
    if (n) goto nk_each_scale_bf16_skylake_cycle;
}

/** Computes <tt>alpha * a + beta</tt> over @p n F16 values, in F32. */
NUMKONG_INLINE void nk_affine_f16_skylake_(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                           nk_f16_t *result) {
    __m512 alpha_f32x16 = _mm512_set1_ps(*alpha);
    __m512 beta_f32x16 = _mm512_set1_ps(*beta);
    __m512 a_f32x16;
nk_each_scale_f16_skylake_cycle:
    if (n < 16) {
        __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, n);
        a_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, a));
        __m512 result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
        _mm256_mask_storeu_epi16(result, mask_m16, _mm512_cvtps_ph(result_f32x16, _MM_FROUND_TO_NEAREST_INT));
        n = 0;
    }
    else {
        a_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)a));
        __m512 result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
        _mm256_storeu_si256((__m256i *)result, _mm512_cvtps_ph(result_f32x16, _MM_FROUND_TO_NEAREST_INT));
        a += 16, result += 16, n -= 16;
    }
    if (n) goto nk_each_scale_f16_skylake_cycle;
}

/** Splits 2ˣ into a degree-7 polynomial mantissa in [2^−½, 2^½] and @p whole_f32x16 =
 *  round(x), for x clamped to ±100000, as @c nk_f32_exp2_split_serial_, with the exponent in
 *  F32 for @c _mm512_scalef_ps : −∞ gives a zero mantissa, and +∞ and NaN return themselves,
 *  all with a zero exponent. */
NUMKONG_INLINE __m512 nk_exp2_split_f32x16_skylake_(__m512 input_f32x16, __m512 *whole_f32x16) {
    __m512 const x_f32x16 = _mm512_max_ps(_mm512_min_ps(input_f32x16, _mm512_set1_ps(100000.0f)),
                                          _mm512_set1_ps(-100000.0f));
    __m512 const n_f32x16 = _mm512_roundscale_ps(x_f32x16, _MM_FROUND_TO_NEAREST_INT);
    __m512 const r_f32x16 = _mm512_sub_ps(x_f32x16, n_f32x16);
    __m512 p_f32x16 = _mm512_set1_ps(1.52527338e-5f);
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(1.54035304e-4f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(1.33335581e-3f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(9.61812910e-3f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(5.55041087e-2f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(2.40226507e-1f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(6.93147181e-1f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(1.0f));
    __mmask16 const finite_m16 = _mm512_cmp_ps_mask(_mm512_abs_ps(input_f32x16), _mm512_set1_ps(NUMKONG_F32_INF),
                                                    _CMP_LT_OQ);
    __m512 const edge_f32x16 = _mm512_maskz_mov_ps(
        _mm512_cmp_ps_mask(input_f32x16, _mm512_set1_ps(-NUMKONG_F32_INF), _CMP_NEQ_UQ), input_f32x16);
    *whole_f32x16 = _mm512_maskz_mov_ps(finite_m16, n_f32x16);
    return _mm512_mask_mov_ps(edge_f32x16, finite_m16, p_f32x16);
}

/** @p mantissa_f32x16 times two to the power of @p exponent_f32x16 through one @c vscalefps,
 *  which rounds once, gives ±∞ past F32 and ±0 below its subnormals, and passes zeros,
 *  infinities and NaNs. */
NUMKONG_INLINE __m512 nk_scale_f32x16_skylake_(__m512 mantissa_f32x16, __m512 exponent_f32x16) {
    return _mm512_scalef_ps(mantissa_f32x16, exponent_f32x16);
}

/** Vectorized 2ˣ (Skylake AVX-512), as @c nk_f32_exp2_serial_: NaN stays NaN, 128 and up give
 *  +∞, −150 and down give 0, and the rest reconstruct from @c nk_exp2_split_f32x16_skylake_
 *  and the scale. */
NUMKONG_INLINE __m512 nk_exp2_f32x16_skylake_(__m512 input_f32x16) {
    __m512 whole_f32x16;
    __m512 const poly_f32x16 = nk_exp2_split_f32x16_skylake_(input_f32x16, &whole_f32x16);
    __m512 const value_f32x16 = nk_scale_f32x16_skylake_(poly_f32x16, whole_f32x16);
    __m512 const capped_f32x16 = _mm512_mask_mov_ps(
        value_f32x16, _mm512_cmp_ps_mask(input_f32x16, _mm512_set1_ps(128.0f), _CMP_GE_OQ),
        _mm512_set1_ps(NUMKONG_F32_INF));
    return _mm512_mask_mov_ps(capped_f32x16, _mm512_cmp_ps_mask(input_f32x16, _mm512_set1_ps(-150.0f), _CMP_LE_OQ),
                              _mm512_setzero_ps());
}

/** I-BERT-style integer 2ᵗ without floats: takes a Q15 exponent in [−10 × 2¹⁵, 0] and returns
 *  round(2ᵗ × 255) as a U8 weight in each I32 lane, through a degree-3 Q14 polynomial and a
 *  lane-variable shift. */
NUMKONG_INLINE __m512i nk_exp2_u8_i32x16_skylake_(__m512i t_q15_i32x16) {
    __m512i const whole_i32x16 = _mm512_srai_epi32(t_q15_i32x16, 15); // floor, in [-10, 0]
    __m512i const fraction_i32x16 = _mm512_and_si512(t_q15_i32x16, _mm512_set1_epi32(0x7FFF));
    __m512i poly_i32x16 = _mm512_set1_epi32(1296); // Chebyshev-fit 2^r coefficients in Q14, degree 3
    poly_i32x16 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_mullo_epi32(fraction_i32x16, poly_i32x16), 15),
                                   _mm512_set1_epi32(3678));
    poly_i32x16 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_mullo_epi32(fraction_i32x16, poly_i32x16), 15),
                                   _mm512_set1_epi32(11410));
    poly_i32x16 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_mullo_epi32(fraction_i32x16, poly_i32x16), 15),
                                   _mm512_set1_epi32(16382));
    __m512i const scaled_i32x16 = _mm512_sub_epi32(_mm512_slli_epi32(poly_i32x16, 8), poly_i32x16); // 255 = (x<<8)-x
    __m512i const shift_i32x16 = _mm512_sub_epi32(_mm512_set1_epi32(14), whole_i32x16);
    __m512i const bias_i32x16 = _mm512_sllv_epi32(_mm512_set1_epi32(1),
                                                  _mm512_sub_epi32(_mm512_set1_epi32(13), whole_i32x16));
    return _mm512_srav_epi32(_mm512_add_epi32(scaled_i32x16, bias_i32x16), shift_i32x16);
}

/** Splits @p value_f32x16 into a mantissa in [1, 2) and a power of two in F32, subnormals
 *  included, as @c nk_split_f32_serial_: zeros, infinities and NaNs return themselves with
 *  a zero exponent. */
NUMKONG_INLINE __m512 nk_split_f32x16_skylake_(__m512 value_f32x16, __m512 *exponent_f32x16) {
    __m512 const magnitude_f32x16 = _mm512_abs_ps(value_f32x16);
    __mmask16 const ordinary_m16 = _mm512_cmp_ps_mask(magnitude_f32x16, _mm512_setzero_ps(), _CMP_GT_OQ) &
                                   _mm512_cmp_ps_mask(magnitude_f32x16, _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ);
    *exponent_f32x16 = _mm512_maskz_getexp_ps(ordinary_m16, value_f32x16);
    return _mm512_mask_getmant_ps(value_f32x16, ordinary_m16, value_f32x16, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);
}

/** A negative zero times @p up_f32x16 and @p output_scale from their bits, as
 *  @c nk_f32_zero_product_serial_ does, so fast-math builds keep the NaNs and signs. */
NUMKONG_INLINE __m512 nk_zero_product_f32x16_skylake_(__m512 up_f32x16, nk_f32_t output_scale) {
    nk_fui32_t fallen;
    fallen.f = nk_f32_zero_product_serial_(-1.0f, output_scale);
    __m512i const up_i32x16 = _mm512_castps_si512(up_f32x16);
    __mmask16 const special_m16 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(up_i32x16, _mm512_set1_epi32(0x7F800000)),
                                                          _mm512_set1_epi32(0x7F800000));
    __m512i const signed_i32x16 = _mm512_xor_si512(_mm512_and_si512(up_i32x16, _mm512_set1_epi32((int)0x80000000u)),
                                                   _mm512_set1_epi32((int)fallen.u));
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(signed_i32x16, special_m16, _mm512_set1_epi32(0x7FC00000)));
}

/** 2 to the power of @p reduced_f32x16 + @p reduced_low_f32x16, for |reduced| ≤ ½, as a head and a
 *  tail in @p low_f32x16, as @c nk_f32_exp2_compensated_serial_ does for one value. */
NUMKONG_INLINE __m512 nk_exp2_compensated_f32x16_skylake_(__m512 reduced_f32x16, __m512 reduced_low_f32x16,
                                                          __m512 *low_f32x16) {
    // (ln 2)ᵏ / k! as heads and tails; past k = 6 the tails fall under 2⁻⁴⁴
    nk_f32_t const heads[12] = {0x1p0f,          0x1.62e43p-1f,   0x1.ebfbep-3f,   0x1.c6b08ep-5f,
                                0x1.3b2ab6p-7f,  0x1.5d87fep-10f, 0x1.430912p-13f, 0x1.ffcbfcp-17f,
                                0x1.62c022p-20f, 0x1.b5253ep-24f, 0x1.e4cf52p-28f, 0x1.e8cac8p-32f};
    nk_f32_t const tails[7] = {
        0, -0x1.05c61p-29f, -0x1.f4e9c6p-33f, -0x1.1f6be8p-30f, 0x1.f749cep-32f, 0x1.e299ccp-36f, 0x1.f0d8fp-38f};
    __m512 sum_f32x16 = _mm512_set1_ps(heads[11]), sum_low_f32x16 = _mm512_setzero_ps();
    for (int degree = 10; degree >= 0; --degree) {
        __m512 const head_f32x16 = _mm512_set1_ps(heads[degree]);
        __m512 const product_f32x16 = _mm512_mul_ps(sum_f32x16, reduced_f32x16);
        __m512 const product_low_f32x16 = _mm512_add_ps(_mm512_fmsub_ps(sum_f32x16, reduced_f32x16, product_f32x16),
                                                        _mm512_add_ps(_mm512_mul_ps(sum_f32x16, reduced_low_f32x16),
                                                                      _mm512_mul_ps(sum_low_f32x16, reduced_f32x16)));
        __m512 const next_f32x16 = _mm512_add_ps(head_f32x16, product_f32x16);
        __m512 const recovered_f32x16 = _mm512_sub_ps(next_f32x16, head_f32x16);
        sum_low_f32x16 = _mm512_add_ps(
            _mm512_add_ps(_mm512_sub_ps(head_f32x16, _mm512_sub_ps(next_f32x16, recovered_f32x16)),
                          _mm512_sub_ps(product_f32x16, recovered_f32x16)),
            _mm512_add_ps(_mm512_set1_ps(degree < 7 ? tails[degree] : 0), product_low_f32x16));
        sum_f32x16 = next_f32x16;
    }
    __m512 const head_f32x16 = _mm512_add_ps(sum_f32x16, sum_low_f32x16);
    *low_f32x16 = _mm512_sub_ps(sum_low_f32x16, _mm512_sub_ps(head_f32x16, sum_f32x16));
    return head_f32x16;
}

/** @p value_f32x16 behind a register barrier, as @c nk_f32_opaque_serial_ hides a scalar. */
#if defined(__GNUC__) || defined(__clang__)
NUMKONG_INLINE __m512 nk_f32x16_opaque_skylake_(__m512 value_f32x16) {
    __asm__("" : "+v"(value_f32x16));
    return value_f32x16;
}
#elif defined(_MSC_VER) && defined(_M_FP_CONTRACT)
NUMKONG_OUTLINED __m512 nk_f32x16_opaque_skylake_(__m512 value_f32x16) { return value_f32x16; }
#else
NUMKONG_INLINE __m512 nk_f32x16_opaque_skylake_(__m512 value_f32x16) { return value_f32x16; }
#endif

/** SwiGLU's lanes at F32's edges, as the tail of @c nk_f32_swiglu_scaled_serial_ : eᶻ, the products
 *  and the quotient run error-free, then classify against FLT_MAX and against half the smallest
 *  subnormal before one @c vscalefps. */
NUMKONG_INLINE __m512 nk_swiglu_boundary_f32x16_skylake_(__m512 gate_mantissa_f32x16, nk_f32_t scale_mantissa,
                                                         __m512 up_mantissa_f32x16, nk_f32_t output_mantissa,
                                                         __m512 power_f32x16, __m512 power_low_f32x16,
                                                         __m512 decay_f32x16, __m512 decay_exponent_f32x16,
                                                         __mmask16 negative_m16, __m512 exponent_f32x16) {
    // Below 2⁻¹⁰²⁴ eᶻ is too small to move a result at either edge
    __mmask16 const precise_m16 = _mm512_cmp_ps_mask(power_f32x16, _mm512_set1_ps(-1024.0f), _CMP_GT_OQ);
    __m512 const reduced_f32x16 = _mm512_maskz_sub_ps(precise_m16, power_f32x16, decay_exponent_f32x16);
    __m512 const reduced_low_f32x16 = _mm512_maskz_mov_ps(precise_m16, power_low_f32x16);
    __m512 decay_low_f32x16;
    __m512 decay_head_f32x16 = nk_exp2_compensated_f32x16_skylake_(reduced_f32x16, reduced_low_f32x16,
                                                                   &decay_low_f32x16);
    decay_head_f32x16 = _mm512_mask_mov_ps(decay_f32x16, precise_m16, decay_head_f32x16);
    decay_low_f32x16 = _mm512_maskz_mov_ps(precise_m16, decay_low_f32x16);
    __m512 const tail_head_f32x16 = _mm512_scalef_ps(decay_head_f32x16, decay_exponent_f32x16);
    __m512 const tail_low_f32x16 = _mm512_scalef_ps(decay_low_f32x16, decay_exponent_f32x16);
    __m512 const one_f32x16 = _mm512_set1_ps(1.0f);
    __m512 const denominator_f32x16 = nk_f32x16_opaque_skylake_(_mm512_add_ps(one_f32x16, tail_head_f32x16));
    __m512 const denominator_low_f32x16 = _mm512_add_ps(
        _mm512_add_ps(nk_f32x16_opaque_skylake_(_mm512_sub_ps(one_f32x16, denominator_f32x16)), tail_head_f32x16),
        tail_low_f32x16);
    __m512 const scale_mantissa_f32x16 = _mm512_set1_ps(scale_mantissa);
    __m512 const output_mantissa_f32x16 = _mm512_set1_ps(output_mantissa);
    __m512 product_f32x16 = _mm512_mul_ps(gate_mantissa_f32x16, scale_mantissa_f32x16);
    __m512 product_low_f32x16 = _mm512_fmsub_ps(gate_mantissa_f32x16, scale_mantissa_f32x16, product_f32x16);
    __m512 next_f32x16 = _mm512_mul_ps(product_f32x16, up_mantissa_f32x16);
    product_low_f32x16 = _mm512_fmadd_ps(product_low_f32x16, up_mantissa_f32x16,
                                         _mm512_fmsub_ps(product_f32x16, up_mantissa_f32x16, next_f32x16));
    product_f32x16 = next_f32x16;
    next_f32x16 = _mm512_mul_ps(product_f32x16, output_mantissa_f32x16);
    product_low_f32x16 = _mm512_fmadd_ps(product_low_f32x16, output_mantissa_f32x16,
                                         _mm512_fmsub_ps(product_f32x16, output_mantissa_f32x16, next_f32x16));
    product_f32x16 = next_f32x16;
    next_f32x16 = _mm512_mul_ps(product_f32x16, decay_head_f32x16);
    __m512 const decayed_low_f32x16 = _mm512_add_ps(_mm512_fmsub_ps(product_f32x16, decay_head_f32x16, next_f32x16),
                                                    _mm512_add_ps(_mm512_mul_ps(product_low_f32x16, decay_head_f32x16),
                                                                  _mm512_mul_ps(product_f32x16, decay_low_f32x16)));
    product_f32x16 = _mm512_mask_mov_ps(product_f32x16, negative_m16, next_f32x16);
    product_low_f32x16 = _mm512_mask_mov_ps(product_low_f32x16, negative_m16, decayed_low_f32x16);
    __m512 const head_f32x16 = _mm512_div_ps(product_f32x16, denominator_f32x16);
    __m512 const residual_f32x16 = _mm512_sub_ps(
        _mm512_add_ps(_mm512_fnmadd_ps(head_f32x16, denominator_f32x16, product_f32x16), product_low_f32x16),
        _mm512_mul_ps(head_f32x16, denominator_low_f32x16));
    __m512 head_exponent_f32x16;
    __m512 mantissa_f32x16 = nk_split_f32x16_skylake_(head_f32x16, &head_exponent_f32x16);
    __m512 low_f32x16 = _mm512_scalef_ps(_mm512_div_ps(residual_f32x16, denominator_f32x16),
                                         _mm512_sub_ps(_mm512_setzero_ps(), head_exponent_f32x16));
    __m512 total_f32x16 = _mm512_add_ps(exponent_f32x16, head_exponent_f32x16);
    __mmask16 const doubled_m16 = _mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(128.0f), _CMP_EQ_OQ);
    mantissa_f32x16 = _mm512_mask_add_ps(mantissa_f32x16, doubled_m16, mantissa_f32x16, mantissa_f32x16);
    low_f32x16 = _mm512_mask_add_ps(low_f32x16, doubled_m16, low_f32x16, low_f32x16);
    total_f32x16 = _mm512_mask_mov_ps(total_f32x16, doubled_m16, _mm512_set1_ps(127.0f));
    __m512i const sign_i32x16 = _mm512_and_si512(_mm512_castps_si512(mantissa_f32x16),
                                                 _mm512_set1_epi32((int)0x80000000u));
    __m512 const magnitude_f32x16 = _mm512_abs_ps(mantissa_f32x16);
    __m512 const magnitude_low_f32x16 = _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_castps_si512(low_f32x16), sign_i32x16));
    // Past half of 2⁻¹⁴⁹ at 2⁻¹⁵¹ and 2⁻¹⁵⁰, which ties down to 0
    __mmask16 const bottom_m16 = _mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(-151.0f), _CMP_EQ_OQ);
    __m512 const edge_f32x16 = _mm512_mask_mov_ps(_mm512_set1_ps(1.0f), bottom_m16, _mm512_set1_ps(2.0f));
    __m512 const excess_f32x16 = _mm512_add_ps(_mm512_sub_ps(magnitude_f32x16, edge_f32x16), magnitude_low_f32x16);
    __mmask16 const above_m16 = _mm512_cmp_ps_mask(excess_f32x16, _mm512_setzero_ps(), _CMP_GT_OQ);
    __mmask16 const lower_m16 = bottom_m16 | _mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(-150.0f), _CMP_EQ_OQ);
    // At 2¹²⁷ the numerator meets the overflow midpoint times the denominator in its own scale, as
    // @c nk_f32_swiglu_scaled_serial_ does
    __mmask16 const top_m16 = _mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(127.0f), _CMP_EQ_OQ);
    __m512 const midpoint_f32x16 = _mm512_maskz_scalef_ps(top_m16, _mm512_set1_ps(1.0f),
                                                          _mm512_sub_ps(_mm512_set1_ps(128.0f), exponent_f32x16));
    __m512 const midpoint_low_f32x16 = _mm512_maskz_scalef_ps(top_m16, _mm512_set1_ps(1.0f),
                                                              _mm512_sub_ps(_mm512_set1_ps(103.0f), exponent_f32x16));
    __m512i const product_sign_i32x16 = _mm512_and_si512(_mm512_castps_si512(product_f32x16),
                                                         _mm512_set1_epi32((int)0x80000000u));
    __m512 const midpoint_excess_f32x16 = _mm512_add_ps(
        _mm512_fmadd_ps(midpoint_low_f32x16, denominator_f32x16,
                        _mm512_fnmadd_ps(midpoint_f32x16, denominator_f32x16, _mm512_abs_ps(product_f32x16))),
        _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(product_low_f32x16), product_sign_i32x16)));
    __m512 const midpoint_bound_f32x16 = _mm512_sub_ps(_mm512_mul_ps(midpoint_f32x16, denominator_low_f32x16),
                                                       _mm512_mul_ps(midpoint_low_f32x16, denominator_low_f32x16));
    __mmask16 const overflow_m16 =
        _mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(127.0f), _CMP_GT_OQ) |
        _mm512_mask_cmp_ps_mask(top_m16, midpoint_excess_f32x16, midpoint_bound_f32x16, _CMP_GT_OQ) |
        (_mm512_mask_cmp_ps_mask(top_m16, midpoint_excess_f32x16, midpoint_bound_f32x16, _CMP_EQ_OQ) &
         (_mm512_cmp_ps_mask(midpoint_bound_f32x16, _mm512_setzero_ps(), _CMP_NEQ_OQ) | negative_m16));
    // Under the midpoint, a quotient that still rounds to 2¹²⁸ is FLT_MAX
    __m512 const rounded_f32x16 = _mm512_castsi512_ps(_mm512_or_si512(
        sign_i32x16, _mm512_castps_si512(_mm512_min_ps(
                         _mm512_abs_ps(_mm512_scalef_ps(_mm512_add_ps(mantissa_f32x16, low_f32x16), total_f32x16)),
                         _mm512_set1_ps(0x1.fffffep127f)))));
    __m512 const tiny_f32x16 = _mm512_castsi512_ps(
        _mm512_or_si512(sign_i32x16, _mm512_maskz_mov_epi32(above_m16, _mm512_set1_epi32(1))));
    __m512 const infinite_f32x16 = _mm512_castsi512_ps(_mm512_or_si512(sign_i32x16, _mm512_set1_epi32(0x7F800000)));
    return _mm512_mask_mov_ps(_mm512_mask_mov_ps(rounded_f32x16, lower_m16, tiny_f32x16), overflow_m16,
                              infinite_f32x16);
}

/** SwiGLU over 16 elements outside the plain formula's limits, as the NEON
 *  @c nk_swiglu_carried_f32x4_neon_ does; outlined, so the plain path keeps its registers. */
NUMKONG_OUTLINED __m512 nk_swiglu_carried_f32x16_skylake_(__m512 gate_f32x16, nk_f32_t gate_scale, __m512 up_f32x16,
                                                          nk_f32_t output_scale) {
    __m512 const gate_scale_f32x16 = _mm512_set1_ps(gate_scale);
    __m512 const scaled_f32x16 = _mm512_mul_ps(gate_f32x16, gate_scale_f32x16);
    nk_i32_t scale_exponent, output_exponent;
    nk_f32_t const scale_mantissa = nk_split_f32_serial_(gate_scale, &scale_exponent);
    nk_f32_t const output_mantissa = nk_split_f32_serial_(output_scale, &output_exponent);
    __m512 const log2e_f32x16 = _mm512_set1_ps(NUMKONG_F32_LOG2E_);
    // Non-finite lanes compute on zeros and lanes past 2⁶⁴ on −2¹⁰⁰, whose eᶻ is zero either way,
    // so no ∞ − ∞ or ∞ × 0 raises FE_INVALID, not even once z × log₂e overflows
    __mmask16 const finite_m16 = _mm512_cmp_ps_mask(_mm512_abs_ps(scaled_f32x16), _mm512_set1_ps(NUMKONG_F32_INF),
                                                    _CMP_LT_OQ);
    __mmask16 const falling_m16 = _mm512_cmp_ps_mask(scaled_f32x16, _mm512_set1_ps(-NUMKONG_F32_INF), _CMP_EQ_OQ);
    __m512 const scaled_low_f32x16 = _mm512_maskz_fmsub_ps(finite_m16, gate_f32x16, gate_scale_f32x16, scaled_f32x16);
    __mmask16 const negative_m16 = _mm512_cmp_ps_mask(scaled_f32x16, _mm512_setzero_ps(), _CMP_LT_OQ);
    __mmask16 const moderate_m16 = _mm512_cmp_ps_mask(_mm512_abs_ps(scaled_f32x16), _mm512_set1_ps(0x1p64f),
                                                      _CMP_LT_OQ);
    __m512 const falling_f32x16 = _mm512_mask_sub_ps(_mm512_set1_ps(-0x1p100f), moderate_m16, _mm512_setzero_ps(),
                                                     _mm512_abs_ps(scaled_f32x16));
    __m512 const falling_low_f32x16 = _mm512_mask_mov_ps(_mm512_sub_ps(_mm512_setzero_ps(), scaled_low_f32x16),
                                                         negative_m16, scaled_low_f32x16);
    __m512 const power_f32x16 = _mm512_mul_ps(falling_f32x16, log2e_f32x16);
    __m512 power_low_f32x16 = _mm512_fmsub_ps(falling_f32x16, log2e_f32x16, power_f32x16);
    power_low_f32x16 = _mm512_fmadd_ps(falling_f32x16, _mm512_set1_ps(1.925963033500011e-8f), // log₂e's low part
                                       power_low_f32x16);
    power_low_f32x16 = _mm512_fmadd_ps(falling_low_f32x16, log2e_f32x16, power_low_f32x16);
    // Below 2⁻¹⁰²⁴ eˣ has left F32, and a correction to a clamped split could flip its sign
    power_low_f32x16 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(power_f32x16, _mm512_set1_ps(-1024.0f), _CMP_GT_OQ),
                                           power_low_f32x16);
    __m512 decay_exponent_f32x16;
    __m512 decay_f32x16 = nk_exp2_split_f32x16_skylake_(power_f32x16, &decay_exponent_f32x16);
    decay_f32x16 = _mm512_fmadd_ps(decay_f32x16, _mm512_mul_ps(power_low_f32x16, _mm512_set1_ps(NUMKONG_F32_LN2_)),
                                   decay_f32x16);
    __m512 const denominator_f32x16 = _mm512_add_ps(_mm512_set1_ps(1.0f),
                                                    _mm512_scalef_ps(decay_f32x16, decay_exponent_f32x16));
    __m512 gate_exponent_f32x16, up_exponent_f32x16;
    __m512 const gate_mantissa_f32x16 = _mm512_mask_mov_ps(nk_split_f32x16_skylake_(gate_f32x16, &gate_exponent_f32x16),
                                                           falling_m16, _mm512_setzero_ps());
    __m512 const up_mantissa_f32x16 = nk_split_f32x16_skylake_(up_f32x16, &up_exponent_f32x16);
    __m512 numerator_f32x16 = _mm512_mul_ps(
        _mm512_mul_ps(gate_mantissa_f32x16, _mm512_set1_ps(scale_mantissa * output_mantissa)), up_mantissa_f32x16);
    numerator_f32x16 = _mm512_mask_mul_ps(numerator_f32x16, negative_m16, numerator_f32x16, decay_f32x16);
    __m512 exponent_f32x16 = _mm512_add_ps(_mm512_add_ps(gate_exponent_f32x16, up_exponent_f32x16),
                                           _mm512_set1_ps((nk_f32_t)(scale_exponent + output_exponent)));
    exponent_f32x16 = _mm512_mask_add_ps(exponent_f32x16, negative_m16, exponent_f32x16, decay_exponent_f32x16);
    __m512 const quotient_f32x16 = _mm512_div_ps(numerator_f32x16, denominator_f32x16);
    __m512 result_f32x16 = _mm512_scalef_ps(quotient_f32x16, exponent_f32x16);
    result_f32x16 = _mm512_mask_mov_ps(result_f32x16, falling_m16,
                                       nk_zero_product_f32x16_skylake_(up_f32x16, output_scale));
    __m512 const total_f32x16 = _mm512_add_ps(exponent_f32x16, _mm512_getexp_ps(quotient_f32x16));
    // A rounded quotient can straddle FLT_MAX or the first subnormal's rounding midpoint
    __mmask16 const edge_m16 = (_mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(127.0f), _CMP_GE_OQ) &
                                _mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(128.0f), _CMP_LE_OQ)) |
                               (_mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(-151.0f), _CMP_GE_OQ) &
                                _mm512_cmp_ps_mask(total_f32x16, _mm512_set1_ps(-150.0f), _CMP_LE_OQ));
    __m512 const quotient_magnitude_f32x16 = _mm512_abs_ps(quotient_f32x16);
    __mmask16 const boundary_m16 = edge_m16 &
                                   _mm512_cmp_ps_mask(quotient_magnitude_f32x16, _mm512_set1_ps(NUMKONG_F32_INF),
                                                      _CMP_LT_OQ) &
                                   _mm512_cmp_ps_mask(quotient_magnitude_f32x16, _mm512_setzero_ps(), _CMP_GT_OQ);
    if (!boundary_m16) return result_f32x16;
    // Other lanes enter as zeros, so no ∞ − ∞ in the error terms raises FE_INVALID
    __m512 const boundary_result_f32x16 = nk_swiglu_boundary_f32x16_skylake_(
        _mm512_maskz_mov_ps(boundary_m16, gate_mantissa_f32x16), scale_mantissa,
        _mm512_maskz_mov_ps(boundary_m16, up_mantissa_f32x16), output_mantissa,
        _mm512_mask_mov_ps(_mm512_set1_ps(-0x1p100f), boundary_m16, power_f32x16),
        _mm512_maskz_mov_ps(boundary_m16, power_low_f32x16), decay_f32x16, decay_exponent_f32x16, negative_m16,
        exponent_f32x16);
    return _mm512_mask_mov_ps(result_f32x16, boundary_m16, boundary_result_f32x16);
}

/** SwiGLU over 16 elements by the direct formula into @p result_f32x16, as
 *  @c nk_swiglu_plain_f32x4_neon_ ; returns zero, writing nothing, for vectors that
 *  need @c nk_swiglu_carried_f32x16_skylake_. */
NUMKONG_INLINE int nk_swiglu_plain_f32x16_skylake_(__m512 gate_f32x16, nk_f32_t gate_scale, __m512 up_f32x16,
                                                   nk_f32_t output_scale, __m512 *result_f32x16) {
    nk_fui32_t gate_scale_bits;
    gate_scale_bits.f = gate_scale;
    nk_f32_t const widest = (gate_scale_bits.u & 0x007FFFFFu) == 0 ? 16.0f : 5.75f;
    nk_f32_t const output_magnitude = output_scale < 0 ? -output_scale : output_scale;
    if (!(output_magnitude >= 0x1p-26f && output_magnitude <= 0x1p26f)) return 0;
    __m512 const scaled_f32x16 = _mm512_mul_ps(gate_f32x16, _mm512_set1_ps(gate_scale));
    __m512 const exponent_f32x16 = _mm512_mul_ps(scaled_f32x16, _mm512_set1_ps(-NUMKONG_F32_LOG2E_));
    // Gates past the widest leave before z × up, which could be ∞ × 0
    if (_mm512_cmp_ps_mask(_mm512_abs_ps(exponent_f32x16), _mm512_set1_ps(widest), _CMP_LE_OQ) != (__mmask16)0xFFFF)
        return 0;
    __m512 const product_f32x16 = _mm512_mul_ps(scaled_f32x16, up_f32x16);
    __m512 const product_magnitude_f32x16 = _mm512_abs_ps(product_f32x16);
    // z normal, and z × up normal and far from F32's edges, or exactly zero from a zero gate or up
    __mmask16 const zero_m16 = _mm512_cmp_ps_mask(gate_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ) |
                               _mm512_cmp_ps_mask(up_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ);
    __mmask16 const product_ok_m16 =
        (_mm512_cmp_ps_mask(_mm512_abs_ps(scaled_f32x16), _mm512_set1_ps(0x1p-126f), _CMP_GE_OQ) &
         _mm512_cmp_ps_mask(product_magnitude_f32x16, _mm512_set1_ps(0x1p-90f), _CMP_GE_OQ) &
         _mm512_cmp_ps_mask(product_magnitude_f32x16, _mm512_set1_ps(0x1p90f), _CMP_LE_OQ)) |
        zero_m16;
    if (product_ok_m16 != (__mmask16)0xFFFF) return 0;
    __m512 const gated_f32x16 = _mm512_div_ps(
        product_f32x16, _mm512_add_ps(_mm512_set1_ps(1.0f), nk_exp2_f32x16_skylake_(exponent_f32x16)));
    *result_f32x16 = _mm512_mul_ps(gated_f32x16, _mm512_set1_ps(output_scale));
    return 1;
}

/** SwiGLU over 16 elements, the SiLU of @p gate_f32x16 × @p gate_scale, times @p up_f32x16 ×
 *  @p output_scale, as @c nk_swiglu_scaled_f32x4_neon_. */
NUMKONG_INLINE __m512 nk_swiglu_scaled_f32x16_skylake_(__m512 gate_f32x16, nk_f32_t gate_scale, __m512 up_f32x16,
                                                       nk_f32_t output_scale) {
    __m512 result_f32x16;
    if (nk_swiglu_plain_f32x16_skylake_(gate_f32x16, gate_scale, up_f32x16, output_scale, &result_f32x16))
        return result_f32x16;
    return nk_swiglu_carried_f32x16_skylake_(gate_f32x16, gate_scale, up_f32x16, output_scale);
}

/** Sums the squares of @p columns BF16 values, each multiplied by @p scale first. */
NUMKONG_INLINE nk_f32_t nk_each_sumsq_bf16_skylake_(nk_bf16_t const *input, nk_size_t columns, nk_f32_t scale) {
    __m512 sum_f32x16 = _mm512_setzero_ps();
    for (nk_size_t c = 0; c < columns; c += 16) {
        nk_b512_vec_t input_vec;
        if (columns - c >= 16) nk_load_bf16x16_to_f32x16_skylake_(input + c, &input_vec);
        else nk_partial_load_bf16x16_to_f32x16_skylake_(input + c, &input_vec, columns - c);
        __m512 const value_f32x16 = _mm512_mul_ps(input_vec.zmm_ps, _mm512_set1_ps(scale));
        sum_f32x16 = _mm512_fmadd_ps(value_f32x16, value_f32x16, sum_f32x16);
    }
    return nk_reduce_add_f32x16_skylake_(sum_f32x16);
}

/** Writes the gained values of one BF16 group, the second RMSNorm pass shared with Genoa. */
NUMKONG_INLINE void nk_each_rmsnorm_output_bf16_skylake_(nk_bf16_t const *input, nk_bf16_t *output, nk_size_t columns,
                                                         nk_f32_t scale, __m512 gain_f32x16, nk_f32_t const *gamma) {
    nk_size_t c = 0;
    for (; c + 16 <= columns; c += 16) {
        nk_b512_vec_t input_vec;
        nk_load_bf16x16_to_f32x16_skylake_(input + c, &input_vec);
        __m512 normalized_f32x16 = _mm512_mul_ps(_mm512_mul_ps(input_vec.zmm_ps, _mm512_set1_ps(scale)), gain_f32x16);
        if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_loadu_ps(gamma + c));
        _mm256_storeu_si256((__m256i *)(output + c), nk_f32x16_to_bf16x16_skylake_(normalized_f32x16));
    }
    if (c == columns) return;
    nk_size_t const remaining = columns - c;
    __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
    nk_b512_vec_t input_vec;
    nk_partial_load_bf16x16_to_f32x16_skylake_(input + c, &input_vec, remaining);
    __m512 normalized_f32x16 = _mm512_mul_ps(_mm512_mul_ps(input_vec.zmm_ps, _mm512_set1_ps(scale)), gain_f32x16);
    if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_maskz_loadu_ps(mask_m16, gamma + c));
    _mm256_mask_storeu_epi16((void *)(output + c), mask_m16, nk_f32x16_to_bf16x16_skylake_(normalized_f32x16));
}

/** Writes the gained values of one E4M3 group, the second RMSNorm pass shared with Genoa. */
NUMKONG_INLINE void nk_each_rmsnorm_output_e4m3_skylake_(nk_e4m3_t const *input, nk_e4m3_t *output, nk_size_t columns,
                                                         __m512 gain_f32x16, nk_f32_t const *gamma) {
    nk_size_t c = 0;
    for (; c + 16 <= columns; c += 16) {
        nk_b512_vec_t input_vec;
        nk_load_e4m3x16_to_f32x16_skylake_(input + c, &input_vec);
        __m512 normalized_f32x16 = _mm512_mul_ps(input_vec.zmm_ps, gain_f32x16);
        if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_loadu_ps(gamma + c));
        _mm_storeu_si128((__m128i *)(output + c), nk_f32x16_to_e4m3x16_skylake_(normalized_f32x16));
    }
    if (c == columns) return;
    nk_size_t const remaining = columns - c;
    __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
    nk_b512_vec_t input_vec;
    nk_partial_load_e4m3x16_to_f32x16_skylake_(input + c, &input_vec, remaining);
    __m512 normalized_f32x16 = _mm512_mul_ps(input_vec.zmm_ps, gain_f32x16);
    if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_maskz_loadu_ps(mask_m16, gamma + c));
    _mm_mask_storeu_epi8((void *)(output + c), mask_m16, nk_f32x16_to_e4m3x16_skylake_(normalized_f32x16));
}

/** The mask of the first @p count of at most 16 lanes. */
NUMKONG_INLINE __mmask16 nk_each_lanes_b32x16_skylake_(nk_size_t count) {
    return (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(count < 16 ? count : 16));
}

/** Loads @p count of at most 16 F32 values, zeroing the rest. */
NUMKONG_INLINE __m512 nk_each_load_f32x16_skylake_(nk_f32_t const *source, nk_size_t count) {
    return _mm512_maskz_loadu_ps(nk_each_lanes_b32x16_skylake_(count), source);
}

/** Loads @p count of at most 16 F16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE __m512 nk_each_load_f16x16_to_f32x16_skylake_(nk_f16_t const *source, nk_size_t count) {
    return _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(nk_each_lanes_b32x16_skylake_(count), source));
}

/** Loads @p count of at most 16 BF16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE __m512 nk_each_load_bf16x16_to_f32x16_skylake_(nk_bf16_t const *source, nk_size_t count) {
    return nk_bf16x16_to_f32x16_skylake_(_mm256_maskz_loadu_epi16(nk_each_lanes_b32x16_skylake_(count), source));
}

/** Stores the first @p count of at most 16 F32 values. */
NUMKONG_INLINE void nk_each_store_f32x16_skylake_(nk_f32_t *target, __m512 values_f32x16, nk_size_t count) {
    _mm512_mask_storeu_ps(target, nk_each_lanes_b32x16_skylake_(count), values_f32x16);
}

/** Keeps the first @p count of at most 16 lanes of @p values_f32x16 and fills the rest with −∞. */
NUMKONG_INLINE __m512 nk_each_logits_tail_f32x16_skylake_(__m512 values_f32x16, nk_size_t count) {
    return _mm512_mask_mov_ps(_mm512_set1_ps(-NUMKONG_F32_INF), nk_each_lanes_b32x16_skylake_(count), values_f32x16);
}

/** 2ˣ in 8 F64 lanes for x in [−1022, 1000], like @c nk_each_exp2_f64_serial_. */
NUMKONG_INLINE __m512d nk_each_exp2_f64x8_skylake_(__m512d x_f64x8) {
    __m512d const whole_f64x8 = _mm512_roundscale_pd(x_f64x8, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d const reduced_f64x8 = _mm512_sub_pd(x_f64x8, whole_f64x8);
    __m512d poly_f64x8 = _mm512_set1_pd(1.52527338e-5);
    poly_f64x8 = _mm512_fmadd_pd(poly_f64x8, reduced_f64x8, _mm512_set1_pd(1.54035304e-4));
    poly_f64x8 = _mm512_fmadd_pd(poly_f64x8, reduced_f64x8, _mm512_set1_pd(1.33335581e-3));
    poly_f64x8 = _mm512_fmadd_pd(poly_f64x8, reduced_f64x8, _mm512_set1_pd(9.61812910e-3));
    poly_f64x8 = _mm512_fmadd_pd(poly_f64x8, reduced_f64x8, _mm512_set1_pd(5.55041087e-2));
    poly_f64x8 = _mm512_fmadd_pd(poly_f64x8, reduced_f64x8, _mm512_set1_pd(2.40226507e-1));
    poly_f64x8 = _mm512_fmadd_pd(poly_f64x8, reduced_f64x8, _mm512_set1_pd(6.93147181e-1));
    poly_f64x8 = _mm512_fmadd_pd(poly_f64x8, reduced_f64x8, _mm512_set1_pd(1.0));
    // Adding 1.5 × 2⁵² leaves the whole power in the low bits of the mantissa
    __m512d const shifter_f64x8 = _mm512_set1_pd(0x1.8p52);
    __m512i const whole_i64x8 = _mm512_sub_epi64(_mm512_castpd_si512(_mm512_add_pd(whole_f64x8, shifter_f64x8)),
                                                 _mm512_castpd_si512(shifter_f64x8));
    __m512i const power_i64x8 = _mm512_slli_epi64(_mm512_add_epi64(whole_i64x8, _mm512_set1_epi64(1023)), 52);
    return _mm512_mul_pd(poly_f64x8, _mm512_castsi512_pd(power_i64x8));
}

/** The SwiGLU gradients of 8 elements in F64, like @c nk_each_swiglu_gradients_f32_serial_. */
NUMKONG_INLINE void nk_each_swiglu_gradients_f64x8_skylake_(__m512d gate_f64x8, __m512d up_f64x8,
                                                            __m512d y_gradient_f64x8, nk_f64_t gate_scale,
                                                            nk_f64_t output_scale, __m512d *gate_gradient_f64x8,
                                                            __m512d *up_gradient_f64x8) {
    __m512d const one_f64x8 = _mm512_set1_pd(1.0);
    __m512d const scaled_gate_f64x8 = _mm512_mul_pd(gate_f64x8, _mm512_set1_pd(gate_scale));
    // A NaN power clamps to the low end, and the NaN gate still reaches both gradients
    __m512d const power_f64x8 = _mm512_min_pd(
        _mm512_max_pd(_mm512_mul_pd(scaled_gate_f64x8, _mm512_set1_pd(-NUMKONG_F64_LOG2E_)), _mm512_set1_pd(-1022)),
        _mm512_set1_pd(1000));
    __m512d const exponential_f64x8 = nk_each_exp2_f64x8_skylake_(power_f64x8);
    __m512d const sigmoid_f64x8 = _mm512_div_pd(one_f64x8, _mm512_add_pd(one_f64x8, exponential_f64x8));
    __m512d const scaled_gradient_f64x8 = _mm512_mul_pd(y_gradient_f64x8, _mm512_set1_pd(output_scale));
    // Infinite gates take silu′'s limits, 1 above and −0 below, and silu(−∞) is −0
    __mmask8 const rising_m8 = _mm512_cmp_pd_mask(scaled_gate_f64x8, _mm512_set1_pd(NUMKONG_F64_INF), _CMP_EQ_OQ);
    __mmask8 const falling_m8 = _mm512_cmp_pd_mask(scaled_gate_f64x8, _mm512_set1_pd(-NUMKONG_F64_INF), _CMP_EQ_OQ);
    __m512d const slope_f64x8 = _mm512_mask_mov_pd(
        _mm512_mask_mov_pd(_mm512_mul_pd(_mm512_fmadd_pd(scaled_gate_f64x8,
                                                         _mm512_mul_pd(exponential_f64x8, sigmoid_f64x8), one_f64x8),
                                         sigmoid_f64x8),
                           falling_m8, _mm512_set1_pd(-0.0)),
        rising_m8, one_f64x8);
    __m512d const silu_f64x8 = _mm512_mask_mov_pd(_mm512_mul_pd(scaled_gate_f64x8, sigmoid_f64x8), falling_m8,
                                                  _mm512_set1_pd(-0.0));
    *up_gradient_f64x8 = _mm512_mul_pd(scaled_gradient_f64x8, silu_f64x8);
    *gate_gradient_f64x8 = _mm512_mul_pd(
        _mm512_mul_pd(scaled_gradient_f64x8, _mm512_mul_pd(up_f64x8, _mm512_set1_pd(gate_scale))), slope_f64x8);
}

/** The SwiGLU gradients of 16 elements, like @c nk_each_swiglu_gradients_f32_serial_. In F32 when
 *  every |z| ≤ 16, |t| ≤ 2⁶⁰ and |up × gate scale| ≤ 2⁶⁰, each also ≥ 2⁻³² unless its input is
 *  zero, where no product leaves F32's range and σ multiplies last, else in F64, which non-finite
 *  inputs also take. */
NUMKONG_INLINE void nk_each_swiglu_gradients_f32x16_skylake_(__m512 gate_f32x16, __m512 up_f32x16,
                                                             __m512 y_gradient_f32x16, __m512 gate_scale_f32x16,
                                                             __m512 output_scale_f32x16, __m512 *gate_gradient_f32x16,
                                                             __m512 *up_gradient_f32x16) {
    __m512 const one_f32x16 = _mm512_set1_ps(1.0f);
    __m512 const scaled_gate_f32x16 = _mm512_mul_ps(gate_f32x16, gate_scale_f32x16);
    __m512 const scaled_gradient_f32x16 = _mm512_mul_ps(y_gradient_f32x16, output_scale_f32x16);
    __m512 const scaled_up_f32x16 = _mm512_mul_ps(up_f32x16, gate_scale_f32x16);
    __mmask16 const narrow_m16 =
        (_mm512_cmp_ps_mask(_mm512_abs_ps(scaled_gate_f32x16), _mm512_set1_ps(16.0f), _CMP_LE_OQ) &
         (_mm512_cmp_ps_mask(_mm512_abs_ps(scaled_gradient_f32x16), _mm512_set1_ps(0x1p60f), _CMP_LE_OQ) &
          _mm512_cmp_ps_mask(_mm512_abs_ps(scaled_up_f32x16), _mm512_set1_ps(0x1p60f), _CMP_LE_OQ)));
    // Each factor stays at or above 2⁻³² unless its input is zero, so no product underflows early
    __mmask16 const lifted_m16 =
        (_mm512_cmp_ps_mask(_mm512_abs_ps(scaled_gate_f32x16), _mm512_set1_ps(0x1p-32f), _CMP_GE_OQ) |
         _mm512_cmp_ps_mask(gate_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ)) &
        (_mm512_cmp_ps_mask(_mm512_abs_ps(scaled_gradient_f32x16), _mm512_set1_ps(0x1p-32f), _CMP_GE_OQ) |
         _mm512_cmp_ps_mask(y_gradient_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ)) &
        (_mm512_cmp_ps_mask(_mm512_abs_ps(scaled_up_f32x16), _mm512_set1_ps(0x1p-32f), _CMP_GE_OQ) |
         _mm512_cmp_ps_mask(up_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ));
    if ((narrow_m16 & lifted_m16) == 0xFFFF) {
        __m512 const exponential_f32x16 = nk_exp2_f32x16_skylake_(
            _mm512_mul_ps(scaled_gate_f32x16, _mm512_set1_ps(-NUMKONG_F32_LOG2E_)));
        __m512 const sigmoid_f32x16 = _mm512_div_ps(one_f32x16, _mm512_add_ps(one_f32x16, exponential_f32x16));
        __m512 const slope_f32x16 = _mm512_fmadd_ps(scaled_gate_f32x16,
                                                    _mm512_mul_ps(exponential_f32x16, sigmoid_f32x16), one_f32x16);
        *up_gradient_f32x16 = _mm512_mul_ps(_mm512_mul_ps(scaled_gradient_f32x16, scaled_gate_f32x16), sigmoid_f32x16);
        *gate_gradient_f32x16 = _mm512_mul_ps(
            _mm512_mul_ps(_mm512_mul_ps(scaled_gradient_f32x16, scaled_up_f32x16), slope_f32x16), sigmoid_f32x16);
        return;
    }
    nk_f64_t const gate_scale = _mm512_cvtss_f32(gate_scale_f32x16),
                   output_scale = _mm512_cvtss_f32(output_scale_f32x16);
    __m512d gate_gradient_f64x8[2], up_gradient_f64x8[2];
    nk_each_swiglu_gradients_f64x8_skylake_(_mm512_cvtps_pd(_mm512_castps512_ps256(gate_f32x16)),
                                            _mm512_cvtps_pd(_mm512_castps512_ps256(up_f32x16)),
                                            _mm512_cvtps_pd(_mm512_castps512_ps256(y_gradient_f32x16)), gate_scale,
                                            output_scale, &gate_gradient_f64x8[0], &up_gradient_f64x8[0]);
    nk_each_swiglu_gradients_f64x8_skylake_(_mm512_cvtps_pd(_mm512_extractf32x8_ps(gate_f32x16, 1)),
                                            _mm512_cvtps_pd(_mm512_extractf32x8_ps(up_f32x16, 1)),
                                            _mm512_cvtps_pd(_mm512_extractf32x8_ps(y_gradient_f32x16, 1)), gate_scale,
                                            output_scale, &gate_gradient_f64x8[1], &up_gradient_f64x8[1]);
    *gate_gradient_f32x16 = _mm512_castpd_ps(
        _mm512_insertf64x4(_mm512_castps_pd(_mm512_castps256_ps512(_mm512_cvtpd_ps(gate_gradient_f64x8[0]))),
                           _mm256_castps_pd(_mm512_cvtpd_ps(gate_gradient_f64x8[1])), 1));
    *up_gradient_f32x16 = _mm512_castpd_ps(
        _mm512_insertf64x4(_mm512_castps_pd(_mm512_castps256_ps512(_mm512_cvtpd_ps(up_gradient_f64x8[0]))),
                           _mm256_castps_pd(_mm512_cvtpd_ps(up_gradient_f64x8[1])), 1));
}

/** Sums the squares of @p columns F32 values and their products with γ ⊙ dy in F64 lanes, from
 *  γ ⊙ dy formed in F32, and finds the finite largest |dy| and the largest and the smallest
 *  |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_f32_skylake_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                                   nk_f32_t const *y_gradient, nk_size_t columns,
                                                                   nk_f64_t *sum_squares, nk_f64_t *sum_products,
                                                                   nk_f32_t *largest_gradient, nk_f32_t *largest_gained,
                                                                   nk_f32_t *smallest_gained) {
    __m512d squares_low_f64x8 = _mm512_setzero_pd(), squares_high_f64x8 = _mm512_setzero_pd();
    __m512d products_low_f64x8 = _mm512_setzero_pd(), products_high_f64x8 = _mm512_setzero_pd();
    __m512 largest_gradient_f32x16 = _mm512_setzero_ps(), largest_gained_f32x16 = _mm512_setzero_ps();
    __m512 smallest_gained_f32x16 = _mm512_set1_ps(NUMKONG_F32_INF);
    for (nk_size_t column = 0; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const x_f32x16 = nk_each_load_f32x16_skylake_(x + column, tail);
        __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient + column, tail);
        __m512 const gained_f32x16 = gamma ? _mm512_mul_ps(y_gradient_f32x16,
                                                           nk_each_load_f32x16_skylake_(gamma + column, tail))
                                           : y_gradient_f32x16;
        __m512d const x_low_f64x8 = _mm512_cvtps_pd(_mm512_castps512_ps256(x_f32x16)),
                      x_high_f64x8 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(x_f32x16, 1));
        squares_low_f64x8 = _mm512_fmadd_pd(x_low_f64x8, x_low_f64x8, squares_low_f64x8);
        squares_high_f64x8 = _mm512_fmadd_pd(x_high_f64x8, x_high_f64x8, squares_high_f64x8);
        products_low_f64x8 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(gained_f32x16)), x_low_f64x8,
                                             products_low_f64x8);
        products_high_f64x8 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(gained_f32x16, 1)), x_high_f64x8,
                                              products_high_f64x8);
        largest_gradient_f32x16 = _mm512_max_ps(
            largest_gradient_f32x16,
            _mm512_maskz_mov_ps(
                _mm512_cmp_ps_mask(_mm512_abs_ps(y_gradient_f32x16), _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ),
                _mm512_abs_ps(y_gradient_f32x16)));
        largest_gained_f32x16 = _mm512_max_ps(largest_gained_f32x16, _mm512_abs_ps(gained_f32x16));
        smallest_gained_f32x16 = _mm512_min_ps(
            smallest_gained_f32x16,
            _mm512_mask_mov_ps(_mm512_abs_ps(gained_f32x16),
                               _mm512_cmp_ps_mask(y_gradient_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ),
                               _mm512_set1_ps(NUMKONG_F32_INF)));
    }
    *sum_squares = nk_reduce_add_f64x8_skylake_(_mm512_add_pd(squares_low_f64x8, squares_high_f64x8));
    *sum_products = nk_reduce_add_f64x8_skylake_(_mm512_add_pd(products_low_f64x8, products_high_f64x8));
    *largest_gradient = nk_reduce_max_f32x16_skylake_(largest_gradient_f32x16);
    *largest_gained = nk_reduce_max_f32x16_skylake_(largest_gained_f32x16);
    *smallest_gained = nk_reduce_min_f32x16_skylake_(smallest_gained_f32x16);
}

/** Sums the squares of @p columns F32 values and their products with γ ⊙ dy in F64 lanes, with
 *  γ ⊙ dy formed in F64 too, for the vectors whose F32 products left F32's range. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_moments_skylake_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                                    nk_f32_t const *y_gradient, nk_size_t columns,
                                                                    nk_f64_t *sum_squares, nk_f64_t *sum_products) {
    __m512d squares_low_f64x8 = _mm512_setzero_pd(), squares_high_f64x8 = _mm512_setzero_pd();
    __m512d products_low_f64x8 = _mm512_setzero_pd(), products_high_f64x8 = _mm512_setzero_pd();
    for (nk_size_t column = 0; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const x_f32x16 = nk_each_load_f32x16_skylake_(x + column, tail);
        __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient + column, tail);
        __m512d gained_low_f64x8 = _mm512_cvtps_pd(_mm512_castps512_ps256(y_gradient_f32x16)),
                gained_high_f64x8 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(y_gradient_f32x16, 1));
        if (gamma) {
            __m512 const gain_f32x16 = nk_each_load_f32x16_skylake_(gamma + column, tail);
            gained_low_f64x8 = _mm512_mul_pd(gained_low_f64x8, _mm512_cvtps_pd(_mm512_castps512_ps256(gain_f32x16)));
            gained_high_f64x8 = _mm512_mul_pd(gained_high_f64x8,
                                              _mm512_cvtps_pd(_mm512_extractf32x8_ps(gain_f32x16, 1)));
        }
        __m512d const x_low_f64x8 = _mm512_cvtps_pd(_mm512_castps512_ps256(x_f32x16)),
                      x_high_f64x8 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(x_f32x16, 1));
        squares_low_f64x8 = _mm512_fmadd_pd(x_low_f64x8, x_low_f64x8, squares_low_f64x8);
        squares_high_f64x8 = _mm512_fmadd_pd(x_high_f64x8, x_high_f64x8, squares_high_f64x8);
        products_low_f64x8 = _mm512_fmadd_pd(gained_low_f64x8, x_low_f64x8, products_low_f64x8);
        products_high_f64x8 = _mm512_fmadd_pd(gained_high_f64x8, x_high_f64x8, products_high_f64x8);
    }
    *sum_squares = nk_reduce_add_f64x8_skylake_(_mm512_add_pd(squares_low_f64x8, squares_high_f64x8));
    *sum_products = nk_reduce_add_f64x8_skylake_(_mm512_add_pd(products_low_f64x8, products_high_f64x8));
}

/** Sums the squares of @p columns F16 values and their products with γ ⊙ dy in F32, over 64-column
 *  chunks like the forward's sum of squares, and finds the finite largest |dy| and the largest and
 *  smallest |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_f16_skylake_(nk_f16_t const *x, nk_f32_t const *gamma,
                                                                   nk_f32_t const *y_gradient, nk_size_t columns,
                                                                   nk_f32_t *sum_squares, nk_f32_t *sum_products,
                                                                   nk_f32_t *largest_gradient, nk_f32_t *largest_gained,
                                                                   nk_f32_t *smallest_gained) {
    __m512 squares_f32x16 = _mm512_setzero_ps(), products_f32x16 = _mm512_setzero_ps();
    __m512 largest_gradient_f32x16 = _mm512_setzero_ps(), largest_gained_f32x16 = _mm512_setzero_ps();
    __m512 smallest_gained_f32x16 = _mm512_set1_ps(NUMKONG_F32_INF);
    nk_size_t column = 0;
    for (; column + 64 <= columns; column += 64) {
        __m512 chunk_squares_f32x16[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        __m512 chunk_products_f32x16[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        for (nk_size_t offset = column; offset != column + 64; offset += 32)
            for (nk_size_t half = 0; half != 2; ++half) {
                nk_size_t const first = offset + half * 16;
                __m512 const x_f32x16 = nk_each_load_f16x16_to_f32x16_skylake_(x + first, 16);
                __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient + first, 16);
                __m512 const gained_f32x16 = gamma ? _mm512_mul_ps(y_gradient_f32x16,
                                                                   nk_each_load_f32x16_skylake_(gamma + first, 16))
                                                   : y_gradient_f32x16;
                chunk_squares_f32x16[half] = _mm512_fmadd_ps(x_f32x16, x_f32x16, chunk_squares_f32x16[half]);
                chunk_products_f32x16[half] = _mm512_fmadd_ps(gained_f32x16, x_f32x16, chunk_products_f32x16[half]);
                largest_gradient_f32x16 = _mm512_max_ps(
                    largest_gradient_f32x16,
                    _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(_mm512_abs_ps(y_gradient_f32x16),
                                                           _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ),
                                        _mm512_abs_ps(y_gradient_f32x16)));
                largest_gained_f32x16 = _mm512_max_ps(largest_gained_f32x16, _mm512_abs_ps(gained_f32x16));
                smallest_gained_f32x16 = _mm512_min_ps(
                    smallest_gained_f32x16,
                    _mm512_mask_mov_ps(_mm512_abs_ps(gained_f32x16),
                                       _mm512_cmp_ps_mask(y_gradient_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ),
                                       _mm512_set1_ps(NUMKONG_F32_INF)));
            }
        squares_f32x16 = _mm512_add_ps(squares_f32x16, _mm512_add_ps(chunk_squares_f32x16[0], chunk_squares_f32x16[1]));
        products_f32x16 = _mm512_add_ps(products_f32x16,
                                        _mm512_add_ps(chunk_products_f32x16[0], chunk_products_f32x16[1]));
    }
    __m512 tail_squares_f32x16 = _mm512_setzero_ps(), tail_products_f32x16 = _mm512_setzero_ps();
    for (; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const x_f32x16 = nk_each_load_f16x16_to_f32x16_skylake_(x + column, tail);
        __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient + column, tail);
        __m512 const gained_f32x16 = gamma ? _mm512_mul_ps(y_gradient_f32x16,
                                                           nk_each_load_f32x16_skylake_(gamma + column, tail))
                                           : y_gradient_f32x16;
        tail_squares_f32x16 = _mm512_fmadd_ps(x_f32x16, x_f32x16, tail_squares_f32x16);
        tail_products_f32x16 = _mm512_fmadd_ps(gained_f32x16, x_f32x16, tail_products_f32x16);
        largest_gradient_f32x16 = _mm512_max_ps(
            largest_gradient_f32x16,
            _mm512_maskz_mov_ps(
                _mm512_cmp_ps_mask(_mm512_abs_ps(y_gradient_f32x16), _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ),
                _mm512_abs_ps(y_gradient_f32x16)));
        largest_gained_f32x16 = _mm512_max_ps(largest_gained_f32x16, _mm512_abs_ps(gained_f32x16));
        smallest_gained_f32x16 = _mm512_min_ps(
            smallest_gained_f32x16,
            _mm512_mask_mov_ps(_mm512_abs_ps(gained_f32x16),
                               _mm512_cmp_ps_mask(y_gradient_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ),
                               _mm512_set1_ps(NUMKONG_F32_INF)));
    }
    *sum_squares = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(squares_f32x16, tail_squares_f32x16));
    *sum_products = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(products_f32x16, tail_products_f32x16));
    *largest_gradient = nk_reduce_max_f32x16_skylake_(largest_gradient_f32x16);
    *largest_gained = nk_reduce_max_f32x16_skylake_(largest_gained_f32x16);
    *smallest_gained = nk_reduce_min_f32x16_skylake_(smallest_gained_f32x16);
}

/** Sums the squares of @p columns BF16 values and their products with γ ⊙ dy in F32, over 64-column
 *  chunks like the forward's sum of squares, and finds the finite largest |dy| and the largest and
 *  smallest |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_bf16_skylake_(
    nk_bf16_t const *x, nk_f32_t const *gamma, nk_f32_t const *y_gradient, nk_size_t columns, nk_f32_t *sum_squares,
    nk_f32_t *sum_products, nk_f32_t *largest_gradient, nk_f32_t *largest_gained, nk_f32_t *smallest_gained) {
    __m512 squares_f32x16 = _mm512_setzero_ps(), products_f32x16 = _mm512_setzero_ps();
    __m512 largest_gradient_f32x16 = _mm512_setzero_ps(), largest_gained_f32x16 = _mm512_setzero_ps();
    __m512 smallest_gained_f32x16 = _mm512_set1_ps(NUMKONG_F32_INF);
    nk_size_t column = 0;
    for (; column + 64 <= columns; column += 64) {
        __m512 chunk_squares_f32x16[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        __m512 chunk_products_f32x16[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        for (nk_size_t offset = column; offset != column + 64; offset += 32)
            for (nk_size_t half = 0; half != 2; ++half) {
                nk_size_t const first = offset + half * 16;
                __m512 const x_f32x16 = nk_each_load_bf16x16_to_f32x16_skylake_(x + first, 16);
                __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient + first, 16);
                __m512 const gained_f32x16 = gamma ? _mm512_mul_ps(y_gradient_f32x16,
                                                                   nk_each_load_f32x16_skylake_(gamma + first, 16))
                                                   : y_gradient_f32x16;
                chunk_squares_f32x16[half] = _mm512_fmadd_ps(x_f32x16, x_f32x16, chunk_squares_f32x16[half]);
                chunk_products_f32x16[half] = _mm512_fmadd_ps(gained_f32x16, x_f32x16, chunk_products_f32x16[half]);
                largest_gradient_f32x16 = _mm512_max_ps(
                    largest_gradient_f32x16,
                    _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(_mm512_abs_ps(y_gradient_f32x16),
                                                           _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ),
                                        _mm512_abs_ps(y_gradient_f32x16)));
                largest_gained_f32x16 = _mm512_max_ps(largest_gained_f32x16, _mm512_abs_ps(gained_f32x16));
                smallest_gained_f32x16 = _mm512_min_ps(
                    smallest_gained_f32x16,
                    _mm512_mask_mov_ps(_mm512_abs_ps(gained_f32x16),
                                       _mm512_cmp_ps_mask(y_gradient_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ),
                                       _mm512_set1_ps(NUMKONG_F32_INF)));
            }
        squares_f32x16 = _mm512_add_ps(squares_f32x16, _mm512_add_ps(chunk_squares_f32x16[0], chunk_squares_f32x16[1]));
        products_f32x16 = _mm512_add_ps(products_f32x16,
                                        _mm512_add_ps(chunk_products_f32x16[0], chunk_products_f32x16[1]));
    }
    __m512 tail_squares_f32x16 = _mm512_setzero_ps(), tail_products_f32x16 = _mm512_setzero_ps();
    for (; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const x_f32x16 = nk_each_load_bf16x16_to_f32x16_skylake_(x + column, tail);
        __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient + column, tail);
        __m512 const gained_f32x16 = gamma ? _mm512_mul_ps(y_gradient_f32x16,
                                                           nk_each_load_f32x16_skylake_(gamma + column, tail))
                                           : y_gradient_f32x16;
        tail_squares_f32x16 = _mm512_fmadd_ps(x_f32x16, x_f32x16, tail_squares_f32x16);
        tail_products_f32x16 = _mm512_fmadd_ps(gained_f32x16, x_f32x16, tail_products_f32x16);
        largest_gradient_f32x16 = _mm512_max_ps(
            largest_gradient_f32x16,
            _mm512_maskz_mov_ps(
                _mm512_cmp_ps_mask(_mm512_abs_ps(y_gradient_f32x16), _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ),
                _mm512_abs_ps(y_gradient_f32x16)));
        largest_gained_f32x16 = _mm512_max_ps(largest_gained_f32x16, _mm512_abs_ps(gained_f32x16));
        smallest_gained_f32x16 = _mm512_min_ps(
            smallest_gained_f32x16,
            _mm512_mask_mov_ps(_mm512_abs_ps(gained_f32x16),
                               _mm512_cmp_ps_mask(y_gradient_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ),
                               _mm512_set1_ps(NUMKONG_F32_INF)));
    }
    *sum_squares = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(squares_f32x16, tail_squares_f32x16));
    *sum_products = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(products_f32x16, tail_products_f32x16));
    *largest_gradient = nk_reduce_max_f32x16_skylake_(largest_gradient_f32x16);
    *largest_gained = nk_reduce_max_f32x16_skylake_(largest_gained_f32x16);
    *smallest_gained = nk_reduce_min_f32x16_skylake_(smallest_gained_f32x16);
}

/** Multiplies @p count F32 values at @p values by @p factor, as the gain's base changes. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_scale_skylake_(nk_f32_t *values, nk_size_t count, nk_f32_t factor) {
    __m512 const factor_f32x16 = _mm512_set1_ps(factor);
    for (nk_size_t index = 0; index < count; index += 16)
        nk_each_store_f32x16_skylake_(
            values + index, _mm512_mul_ps(nk_each_load_f32x16_skylake_(values + index, count - index), factor_f32x16),
            count - index);
}

/** RMSNorm gradients of @p columns F32 values in F64 lanes, for a vector the F32 pass would carry
 *  out of F32's range: dx = (γ × dy − x × s × c) × s, adding dy × x × s × @p gamma_scale to
 *  @p gamma_gradient, which holds the gain's gradient divided by a power of two. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_skylake_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                            nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                            nk_f32_t *gamma_gradient, nk_size_t columns,
                                                            nk_f64_t inverse_rms, nk_f64_t correction,
                                                            nk_f64_t gamma_scale) {
    __m512d const inverse_rms_f64x8 = _mm512_set1_pd(inverse_rms), correction_f64x8 = _mm512_set1_pd(correction);
    __m512d const gamma_scale_f64x8 = _mm512_set1_pd(gamma_scale);
    for (nk_size_t column = 0; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const x_f32x16 = nk_each_load_f32x16_skylake_(x + column, tail);
        __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient + column, tail);
        __m512 const gain_f32x16 = gamma ? nk_each_load_f32x16_skylake_(gamma + column, tail) : _mm512_set1_ps(1.0f);
        __m512d const y_gradient_f64x8[2] = {_mm512_cvtps_pd(_mm512_castps512_ps256(y_gradient_f32x16)),
                                             _mm512_cvtps_pd(_mm512_extractf32x8_ps(y_gradient_f32x16, 1))};
        __m512d const normalized_f64x8[2] = {
            _mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(x_f32x16)), inverse_rms_f64x8),
            _mm512_mul_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(x_f32x16, 1)), inverse_rms_f64x8)};
        __m512d const gained_f64x8[2] = {
            _mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(gain_f32x16)), y_gradient_f64x8[0]),
            _mm512_mul_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(gain_f32x16, 1)), y_gradient_f64x8[1])};
        __m512d const x_gradient_f64x8[2] = {
            _mm512_mul_pd(_mm512_fnmadd_pd(normalized_f64x8[0], correction_f64x8, gained_f64x8[0]), inverse_rms_f64x8),
            _mm512_mul_pd(_mm512_fnmadd_pd(normalized_f64x8[1], correction_f64x8, gained_f64x8[1]), inverse_rms_f64x8)};
        nk_each_store_f32x16_skylake_(
            x_gradient + column,
            _mm512_castpd_ps(
                _mm512_insertf64x4(_mm512_castps_pd(_mm512_castps256_ps512(_mm512_cvtpd_ps(x_gradient_f64x8[0]))),
                                   _mm256_castps_pd(_mm512_cvtpd_ps(x_gradient_f64x8[1])), 1)),
            tail);
        if (!gamma_gradient) continue;
        __m512 const summed_f32x16 = nk_each_load_f32x16_skylake_(gamma_gradient + column, tail);
        __m512d const summed_f64x8[2] = {
            _mm512_fmadd_pd(_mm512_mul_pd(y_gradient_f64x8[0], gamma_scale_f64x8), normalized_f64x8[0],
                            _mm512_cvtps_pd(_mm512_castps512_ps256(summed_f32x16))),
            _mm512_fmadd_pd(_mm512_mul_pd(y_gradient_f64x8[1], gamma_scale_f64x8), normalized_f64x8[1],
                            _mm512_cvtps_pd(_mm512_extractf32x8_ps(summed_f32x16, 1)))};
        nk_each_store_f32x16_skylake_(gamma_gradient + column,
                                      _mm512_castpd_ps(_mm512_insertf64x4(
                                          _mm512_castps_pd(_mm512_castps256_ps512(_mm512_cvtpd_ps(summed_f64x8[0]))),
                                          _mm256_castps_pd(_mm512_cvtpd_ps(summed_f64x8[1])), 1)),
                                      tail);
    }
}

/** RMSNorm gradients of one F32 vector in F64, from moments with γ ⊙ dy formed in F64. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_f32_skylake_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                                nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                                nk_f32_t *gamma_gradient, nk_size_t columns,
                                                                nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f64_t sum_squares, sum_products;
    nk_each_rmsnorm_gradients_wide_moments_skylake_(x, gamma, y_gradient, columns, &sum_squares, &sum_products);
    nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_each_rmsnorm_gradients_wide_skylake_(x, gamma, y_gradient, x_gradient, gamma_gradient, columns, inverse_rms,
                                            inverse_rms * sum_products / (nk_f64_t)columns, gamma_scale);
}

/** RMSNorm gradients of one F16 vector in F64, widening it 64 values at a time. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_f16_skylake_(nk_f16_t const *x, nk_f32_t const *gamma,
                                                                nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                                nk_f32_t *gamma_gradient, nk_size_t columns,
                                                                nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f32_t widened[64];
    nk_f64_t sum_squares = 0, sum_products = 0;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 16)
            nk_each_store_f32x16_skylake_(
                widened + column, nk_each_load_f16x16_to_f32x16_skylake_(x + first + column, count - column), 16);
        nk_f64_t chunk_squares, chunk_products;
        nk_each_rmsnorm_gradients_wide_moments_skylake_(widened, gamma ? gamma + first : gamma, y_gradient + first,
                                                        count, &chunk_squares, &chunk_products);
        sum_squares += chunk_squares, sum_products += chunk_products;
    }
    nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 16)
            nk_each_store_f32x16_skylake_(
                widened + column, nk_each_load_f16x16_to_f32x16_skylake_(x + first + column, count - column), 16);
        nk_each_rmsnorm_gradients_wide_skylake_(
            widened, gamma ? gamma + first : gamma, y_gradient + first, x_gradient + first,
            gamma_gradient ? gamma_gradient + first : gamma_gradient, count, inverse_rms, correction, gamma_scale);
    }
}

/** RMSNorm gradients of one BF16 vector in F64, widening it 64 values at a time. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_bf16_skylake_(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                                 nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                                 nk_f32_t *gamma_gradient, nk_size_t columns,
                                                                 nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f32_t widened[64];
    nk_f64_t sum_squares = 0, sum_products = 0;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 16)
            nk_each_store_f32x16_skylake_(
                widened + column, nk_each_load_bf16x16_to_f32x16_skylake_(x + first + column, count - column), 16);
        nk_f64_t chunk_squares, chunk_products;
        nk_each_rmsnorm_gradients_wide_moments_skylake_(widened, gamma ? gamma + first : gamma, y_gradient + first,
                                                        count, &chunk_squares, &chunk_products);
        sum_squares += chunk_squares, sum_products += chunk_products;
    }
    nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 16)
            nk_each_store_f32x16_skylake_(
                widened + column, nk_each_load_bf16x16_to_f32x16_skylake_(x + first + column, count - column), 16);
        nk_each_rmsnorm_gradients_wide_skylake_(
            widened, gamma ? gamma + first : gamma, y_gradient + first, x_gradient + first,
            gamma_gradient ? gamma_gradient + first : gamma_gradient, count, inverse_rms, correction, gamma_scale);
    }
}

/** RMSNorm gradients of up to 4 F32 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_f32_skylake_(nk_f32_t const *const *x_vectors,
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
        nk_each_rmsnorm_gradients_moments_f32_skylake_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
                                                       &sum_squares, &sum_products, &largest_gradient[vector],
                                                       &largest_gained, &smallest_gained);
        wide_inverse_rms[vector] = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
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
        if (raise) nk_each_rmsnorm_gradients_scale_skylake_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_f32_skylake_(x_vectors + vector, y_gradient_vectors + vector,
                                                         x_gradient_vectors + vector, 1, gamma, gamma_gradient, columns,
                                                         epsilon, gamma_base);
        else if (reusable[vector])
            nk_each_rmsnorm_gradients_wide_skylake_(
                x_vectors[vector], gamma, y_gradient_vectors[vector], x_gradient_vectors[vector], gamma_gradient,
                columns, wide_inverse_rms[vector], wide_correction[vector], nk_each_power_f32_serial_(-*gamma_base));
        else
            nk_each_rmsnorm_gradients_wide_f32_skylake_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                        x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                        nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const gain_f32x16 = gamma ? nk_each_load_f32x16_skylake_(gamma + column, tail) : _mm512_set1_ps(1.0f);
        __m512 gamma_gradient_f32x16 = gamma_gradient ? nk_each_load_f32x16_skylake_(gamma_gradient + column, tail)
                                                      : _mm512_setzero_ps();
        for (nk_size_t vector = 0; vector != count; ++vector) {
            __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient_vectors[vector] + column, tail);
            __m512 const inverse_rms_f32x16 = _mm512_set1_ps(inverse_rms[vector]);
            __m512 const normalized_f32x16 = _mm512_mul_ps(
                nk_each_load_f32x16_skylake_(x_vectors[vector] + column, tail), inverse_rms_f32x16);
            __m512 const x_gradient_f32x16 = _mm512_mul_ps(
                _mm512_fnmadd_ps(normalized_f32x16, _mm512_set1_ps(correction[vector]),
                                 _mm512_mul_ps(y_gradient_f32x16, gain_f32x16)),
                inverse_rms_f32x16);
            nk_each_store_f32x16_skylake_(x_gradient_vectors[vector] + column, x_gradient_f32x16, tail);
            gamma_gradient_f32x16 = _mm512_fmadd_ps(y_gradient_f32x16, normalized_f32x16, gamma_gradient_f32x16);
        }
        if (gamma_gradient) nk_each_store_f32x16_skylake_(gamma_gradient + column, gamma_gradient_f32x16, tail);
    }
}

/** RMSNorm gradients of up to 4 F16 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_f16_skylake_(nk_f16_t const *const *x_vectors,
                                                                 nk_f32_t const *const *y_gradient_vectors,
                                                                 nk_f32_t *const *x_gradient_vectors, nk_size_t count,
                                                                 nk_f32_t const *gamma, nk_f32_t *gamma_gradient,
                                                                 nk_size_t columns, nk_f32_t epsilon,
                                                                 nk_i32_t *gamma_base) {
    nk_f32_t inverse_rms[4], correction[4], largest_gradient[4];
    int flagged[4], narrow = *gamma_base == 0;
    for (nk_size_t vector = 0; vector != count; ++vector) {
        nk_f32_t sum_squares, sum_products, largest_gained, smallest_gained;
        nk_each_rmsnorm_gradients_moments_f16_skylake_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
                                                       &sum_squares, &sum_products, &largest_gradient[vector],
                                                       &largest_gained, &smallest_gained);
        inverse_rms[vector] = nk_rsqrt_f32_haswell_(sum_squares / (nk_f32_t)columns + epsilon);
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
        if (raise) nk_each_rmsnorm_gradients_scale_skylake_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_f16_skylake_(x_vectors + vector, y_gradient_vectors + vector,
                                                         x_gradient_vectors + vector, 1, gamma, gamma_gradient, columns,
                                                         epsilon, gamma_base);
        else
            nk_each_rmsnorm_gradients_wide_f16_skylake_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                        x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                        nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const gain_f32x16 = gamma ? nk_each_load_f32x16_skylake_(gamma + column, tail) : _mm512_set1_ps(1.0f);
        __m512 gamma_gradient_f32x16 = gamma_gradient ? nk_each_load_f32x16_skylake_(gamma_gradient + column, tail)
                                                      : _mm512_setzero_ps();
        for (nk_size_t vector = 0; vector != count; ++vector) {
            __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient_vectors[vector] + column, tail);
            __m512 const inverse_rms_f32x16 = _mm512_set1_ps(inverse_rms[vector]);
            __m512 const normalized_f32x16 = _mm512_mul_ps(
                nk_each_load_f16x16_to_f32x16_skylake_(x_vectors[vector] + column, tail), inverse_rms_f32x16);
            __m512 const x_gradient_f32x16 = _mm512_mul_ps(
                _mm512_fnmadd_ps(normalized_f32x16, _mm512_set1_ps(correction[vector]),
                                 _mm512_mul_ps(y_gradient_f32x16, gain_f32x16)),
                inverse_rms_f32x16);
            nk_each_store_f32x16_skylake_(x_gradient_vectors[vector] + column, x_gradient_f32x16, tail);
            gamma_gradient_f32x16 = _mm512_fmadd_ps(y_gradient_f32x16, normalized_f32x16, gamma_gradient_f32x16);
        }
        if (gamma_gradient) nk_each_store_f32x16_skylake_(gamma_gradient + column, gamma_gradient_f32x16, tail);
    }
}

/** RMSNorm gradients of up to 4 BF16 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_bf16_skylake_(nk_bf16_t const *const *x_vectors,
                                                                  nk_f32_t const *const *y_gradient_vectors,
                                                                  nk_f32_t *const *x_gradient_vectors, nk_size_t count,
                                                                  nk_f32_t const *gamma, nk_f32_t *gamma_gradient,
                                                                  nk_size_t columns, nk_f32_t epsilon,
                                                                  nk_i32_t *gamma_base) {
    nk_f32_t inverse_rms[4], correction[4], largest_gradient[4];
    int flagged[4], narrow = *gamma_base == 0;
    for (nk_size_t vector = 0; vector != count; ++vector) {
        nk_f32_t sum_squares, sum_products, largest_gained, smallest_gained;
        nk_each_rmsnorm_gradients_moments_bf16_skylake_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
                                                        &sum_squares, &sum_products, &largest_gradient[vector],
                                                        &largest_gained, &smallest_gained);
        inverse_rms[vector] = nk_rsqrt_f32_haswell_(sum_squares / (nk_f32_t)columns + epsilon);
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
        if (raise) nk_each_rmsnorm_gradients_scale_skylake_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_bf16_skylake_(x_vectors + vector, y_gradient_vectors + vector,
                                                          x_gradient_vectors + vector, 1, gamma, gamma_gradient,
                                                          columns, epsilon, gamma_base);
        else
            nk_each_rmsnorm_gradients_wide_bf16_skylake_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                         x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                         nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const gain_f32x16 = gamma ? nk_each_load_f32x16_skylake_(gamma + column, tail) : _mm512_set1_ps(1.0f);
        __m512 gamma_gradient_f32x16 = gamma_gradient ? nk_each_load_f32x16_skylake_(gamma_gradient + column, tail)
                                                      : _mm512_setzero_ps();
        for (nk_size_t vector = 0; vector != count; ++vector) {
            __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient_vectors[vector] + column, tail);
            __m512 const inverse_rms_f32x16 = _mm512_set1_ps(inverse_rms[vector]);
            __m512 const normalized_f32x16 = _mm512_mul_ps(
                nk_each_load_bf16x16_to_f32x16_skylake_(x_vectors[vector] + column, tail), inverse_rms_f32x16);
            __m512 const x_gradient_f32x16 = _mm512_mul_ps(
                _mm512_fnmadd_ps(normalized_f32x16, _mm512_set1_ps(correction[vector]),
                                 _mm512_mul_ps(y_gradient_f32x16, gain_f32x16)),
                inverse_rms_f32x16);
            nk_each_store_f32x16_skylake_(x_gradient_vectors[vector] + column, x_gradient_f32x16, tail);
            gamma_gradient_f32x16 = _mm512_fmadd_ps(y_gradient_f32x16, normalized_f32x16, gamma_gradient_f32x16);
        }
        if (gamma_gradient) nk_each_store_f32x16_skylake_(gamma_gradient + column, gamma_gradient_f32x16, tail);
    }
}

/** One vector of cross-entropy gradients from the weights two to the power @p power_f32x16, as
 *  @c nk_each_crossentropy_gradient_f32x4_neon_, with the lanes in @p others_m16 feeding the
 *  target's complement. */
NUMKONG_INLINE __m512 nk_each_crossentropy_gradient_f32x16_skylake_(__m512 power_f32x16, __mmask16 others_m16,
                                                                    nk_f32_t scale, nk_f32_t lowest,
                                                                    __m512 scale_mantissa_f32x16,
                                                                    __m512 scale_exponent_f32x16,
                                                                    __m512 *weights_f32x16, __m512 *lifted_f32x16) {
    if (_mm512_cmp_ps_mask(power_f32x16, _mm512_set1_ps(lowest), _CMP_GE_OQ) == (__mmask16)0xFFFF) {
        __m512 const weight_f32x16 = nk_exp2_f32x16_skylake_(power_f32x16);
        *weights_f32x16 = _mm512_mask_add_ps(*weights_f32x16, others_m16, *weights_f32x16, weight_f32x16);
        return _mm512_mul_ps(weight_f32x16, _mm512_set1_ps(scale));
    }
    __m512 whole_f32x16;
    __m512 const mantissa_f32x16 = nk_exp2_split_f32x16_skylake_(power_f32x16, &whole_f32x16);
    __mmask16 const small_m16 = _mm512_cmp_ps_mask(whole_f32x16, _mm512_set1_ps(-126.0f), _CMP_LT_OQ);
    __m512 const weight_f32x16 = _mm512_scalef_ps(
        mantissa_f32x16, _mm512_mask_add_ps(whole_f32x16, small_m16, whole_f32x16, _mm512_set1_ps(149.0f)));
    *weights_f32x16 = _mm512_mask_add_ps(*weights_f32x16, others_m16 & ~small_m16, *weights_f32x16, weight_f32x16);
    *lifted_f32x16 = _mm512_mask_add_ps(*lifted_f32x16, others_m16 & small_m16, *lifted_f32x16, weight_f32x16);
    __m512 const gradient_f32x16 = _mm512_mul_ps(mantissa_f32x16, scale_mantissa_f32x16);
    __m512 const exponent_f32x16 = _mm512_add_ps(whole_f32x16, scale_exponent_f32x16);
    // Exactly half the smallest subnormal keeps it, as @c nk_each_crossentropy_scale_serial_ does
    __m512i const bits_i32x16 = _mm512_castps_si512(gradient_f32x16);
    __mmask16 const midpoint_m16 = _mm512_testn_epi32_mask(bits_i32x16, _mm512_set1_epi32(0x007FFFFF)) &
                                   _mm512_test_epi32_mask(bits_i32x16, _mm512_set1_epi32(0x7F800000)) &
                                   _mm512_cmp_ps_mask(_mm512_add_ps(exponent_f32x16, _mm512_getexp_ps(gradient_f32x16)),
                                                      _mm512_set1_ps(-150.0f), _CMP_EQ_OQ);
    __m512 const smallest_f32x16 = _mm512_castsi512_ps(
        _mm512_or_si512(_mm512_and_si512(bits_i32x16, _mm512_set1_epi32((int)0x80000000u)), _mm512_set1_epi32(1)));
    return _mm512_mask_mov_ps(_mm512_scalef_ps(gradient_f32x16, exponent_f32x16), midpoint_m16, smallest_f32x16);
}

/** One vector of cross-entropy gradients at an infinite @p gradient_scale, as
 *  @c nk_each_crossentropy_saturate_f32x4_neon_. */
NUMKONG_INLINE __m512 nk_each_crossentropy_saturate_f32x16_skylake_(__m512 logits_f32x16, __mmask16 others_m16,
                                                                    nk_f32_t gradient_scale, __mmask16 *present_m16) {
    __mmask16 const finite_m16 = _mm512_cmp_ps_mask(logits_f32x16, _mm512_set1_ps(-NUMKONG_F32_INF), _CMP_GT_OQ);
    *present_m16 |= finite_m16 & others_m16;
    return _mm512_mask_mov_ps(_mm512_set1_ps(0.0f * gradient_scale), finite_m16, _mm512_set1_ps(gradient_scale));
}

/** Folds @p count of at most 256 F32 logits into 16 lanes of a running maximum and of the sum of
 *  exponentials relative to it, rescaling the sum once, and marks the lanes that met a NaN. */
NUMKONG_INLINE void nk_each_crossentropy_chunk_f32_skylake_(nk_f32_t const *logits, nk_size_t count,
                                                            __m512 *maximum_f32x16, __m512 *sum_f32x16,
                                                            __mmask16 *unordered_m16) {
    __m512 const log2e_f32x16 = _mm512_set1_ps(NUMKONG_F32_LOG2E_);
    __m512 chunk_maximum_f32x16 = *maximum_f32x16;
    nk_size_t column = 0;
    for (; column + 16 <= count; column += 16) {
        __m512 const logits_f32x16 = _mm512_loadu_ps(logits + column);
        *unordered_m16 = _kor_mask16(*unordered_m16, _mm512_cmp_ps_mask(logits_f32x16, logits_f32x16, _CMP_UNORD_Q));
        chunk_maximum_f32x16 = _mm512_max_ps(chunk_maximum_f32x16, logits_f32x16);
    }
    if (column < count) {
        __m512 const logits_f32x16 = nk_each_logits_tail_f32x16_skylake_(
            nk_each_load_f32x16_skylake_(logits + column, count - column), count - column);
        *unordered_m16 = _kor_mask16(*unordered_m16, _mm512_cmp_ps_mask(logits_f32x16, logits_f32x16, _CMP_UNORD_Q));
        chunk_maximum_f32x16 = _mm512_max_ps(chunk_maximum_f32x16, logits_f32x16);
    }
    __m512 const shift_f32x16 = _mm512_mask_mov_ps(
        chunk_maximum_f32x16, _mm512_cmp_ps_mask(chunk_maximum_f32x16, _mm512_set1_ps(-NUMKONG_F32_INF), _CMP_EQ_OQ),
        _mm512_setzero_ps());
    *sum_f32x16 = _mm512_mul_ps(*sum_f32x16, nk_exp2_f32x16_skylake_(_mm512_mul_ps(
                                                 _mm512_sub_ps(*maximum_f32x16, shift_f32x16), log2e_f32x16)));
    *maximum_f32x16 = chunk_maximum_f32x16;
    for (column = 0; column + 16 <= count; column += 16)
        *sum_f32x16 = _mm512_add_ps(*sum_f32x16,
                                    nk_exp2_f32x16_skylake_(_mm512_mul_ps(
                                        _mm512_sub_ps(_mm512_loadu_ps(logits + column), shift_f32x16), log2e_f32x16)));
    if (column < count) {
        __m512 const logits_f32x16 = nk_each_logits_tail_f32x16_skylake_(
            nk_each_load_f32x16_skylake_(logits + column, count - column), count - column);
        *sum_f32x16 = _mm512_add_ps(*sum_f32x16, nk_exp2_f32x16_skylake_(_mm512_mul_ps(
                                                     _mm512_sub_ps(logits_f32x16, shift_f32x16), log2e_f32x16)));
    }
}

/** Folds @p count of at most 256 BF16 logits into 16 lanes of a running maximum and of the sum of
 *  exponentials relative to it, rescaling the sum once, and marks the lanes that met a NaN. */
NUMKONG_INLINE void nk_each_crossentropy_chunk_bf16_skylake_(nk_bf16_t const *logits, nk_size_t count,
                                                             __m512 *maximum_f32x16, __m512 *sum_f32x16,
                                                             __mmask16 *unordered_m16) {
    __m512 const log2e_f32x16 = _mm512_set1_ps(NUMKONG_F32_LOG2E_);
    __m512 chunk_maximum_f32x16 = *maximum_f32x16;
    nk_size_t column = 0;
    for (; column + 16 <= count; column += 16) {
        __m512 const logits_f32x16 = nk_bf16x16_to_f32x16_skylake_(
            _mm256_loadu_si256((__m256i const *)(logits + column)));
        *unordered_m16 = _kor_mask16(*unordered_m16, _mm512_cmp_ps_mask(logits_f32x16, logits_f32x16, _CMP_UNORD_Q));
        chunk_maximum_f32x16 = _mm512_max_ps(chunk_maximum_f32x16, logits_f32x16);
    }
    if (column < count) {
        __m512 const logits_f32x16 = nk_each_logits_tail_f32x16_skylake_(
            nk_each_load_bf16x16_to_f32x16_skylake_(logits + column, count - column), count - column);
        *unordered_m16 = _kor_mask16(*unordered_m16, _mm512_cmp_ps_mask(logits_f32x16, logits_f32x16, _CMP_UNORD_Q));
        chunk_maximum_f32x16 = _mm512_max_ps(chunk_maximum_f32x16, logits_f32x16);
    }
    __m512 const shift_f32x16 = _mm512_mask_mov_ps(
        chunk_maximum_f32x16, _mm512_cmp_ps_mask(chunk_maximum_f32x16, _mm512_set1_ps(-NUMKONG_F32_INF), _CMP_EQ_OQ),
        _mm512_setzero_ps());
    *sum_f32x16 = _mm512_mul_ps(*sum_f32x16, nk_exp2_f32x16_skylake_(_mm512_mul_ps(
                                                 _mm512_sub_ps(*maximum_f32x16, shift_f32x16), log2e_f32x16)));
    *maximum_f32x16 = chunk_maximum_f32x16;
    for (column = 0; column + 16 <= count; column += 16) {
        __m512 const weights_f32x16 = nk_exp2_f32x16_skylake_(_mm512_mul_ps(
            _mm512_sub_ps(nk_bf16x16_to_f32x16_skylake_(_mm256_loadu_si256((__m256i const *)(logits + column))),
                          shift_f32x16),
            log2e_f32x16));
        *sum_f32x16 = _mm512_add_ps(*sum_f32x16, weights_f32x16);
    }
    if (column < count) {
        __m512 const logits_f32x16 = nk_each_logits_tail_f32x16_skylake_(
            nk_each_load_bf16x16_to_f32x16_skylake_(logits + column, count - column), count - column);
        *sum_f32x16 = _mm512_add_ps(*sum_f32x16, nk_exp2_f32x16_skylake_(_mm512_mul_ps(
                                                     _mm512_sub_ps(logits_f32x16, shift_f32x16), log2e_f32x16)));
    }
}

#if NUMKONG_TARGET_SKYLAKE

#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_sum_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_add_f64_skylake_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64_skylake(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_affine_f64_skylake_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64_skylake(     //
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
        nk_add_f64_skylake_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f64_t zero = 0;
        if (beta_val == 0) { nk_affine_f64_skylake_(a, n, alpha, &zero, result); }
        else { nk_affine_f64_skylake_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m512d a_f64x8, b_f64x8, a_scaled_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF;
nk_each_blend_f64_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, a);
        b_f64x8 = _mm512_maskz_loadu_pd(mask_m8, b);
        n = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a);
        b_f64x8 = _mm512_loadu_pd(b);
        a += 8, b += 8, n -= 8;
    }
    a_scaled_f64x8 = _mm512_mul_pd(a_f64x8, alpha_f64x8);
    result_f64x8 = _mm512_fmadd_pd(b_f64x8, beta_f64x8, a_scaled_f64x8);
    _mm512_mask_storeu_pd(result, mask_m8, result_f64x8);
    result += 8;
    if (n) goto nk_each_blend_f64_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_add_f32_skylake_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32_skylake(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_affine_f32_skylake_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32_skylake(     //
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
        nk_add_f32_skylake_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f32_t zero = 0;
        if (beta_val == 0) { nk_affine_f32_skylake_(a, n, alpha, &zero, result); }
        else { nk_affine_f32_skylake_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m512 a_f32x16, b_f32x16, a_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_blend_f32_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_f32x16 = _mm512_maskz_loadu_ps(mask_m16, a);
        b_f32x16 = _mm512_maskz_loadu_ps(mask_m16, b);
        n = 0;
    }
    else {
        a_f32x16 = _mm512_loadu_ps(a);
        b_f32x16 = _mm512_loadu_ps(b);
        a += 16, b += 16, n -= 16;
    }
    a_scaled_f32x16 = _mm512_mul_ps(a_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(b_f32x16, beta_f32x16, a_scaled_f32x16);
    _mm512_mask_storeu_ps(result, mask_m16, result_f32x16);
    result += 16;
    if (n) goto nk_each_blend_f32_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_bf16_skylake(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_add_bf16_skylake_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_bf16_skylake(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_affine_bf16_skylake_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_bf16_skylake(      //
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
        nk_add_bf16_skylake_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f32_t zero = 0;
        if (beta_val == 0) { nk_affine_bf16_skylake_(a, n, alpha, &zero, result); }
        else { nk_affine_bf16_skylake_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m256i a_bf16x16, b_bf16x16, result_bf16x16;
    __m512 a_f32x16, b_f32x16, a_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_blend_bf16_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_bf16x16 = _mm256_maskz_loadu_epi16(mask_m16, a);
        b_bf16x16 = _mm256_maskz_loadu_epi16(mask_m16, b);
        n = 0;
    }
    else {
        a_bf16x16 = _mm256_loadu_epi16(a);
        b_bf16x16 = _mm256_loadu_epi16(b);
        a += 16, b += 16, n -= 16;
    }
    a_f32x16 = nk_bf16x16_to_f32x16_skylake_(a_bf16x16);
    b_f32x16 = nk_bf16x16_to_f32x16_skylake_(b_bf16x16);
    a_scaled_f32x16 = _mm512_mul_ps(a_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(b_f32x16, beta_f32x16, a_scaled_f32x16);
    result_bf16x16 = nk_f32x16_to_bf16x16_skylake_(result_f32x16);
    _mm256_mask_storeu_epi16(result, mask_m16, result_bf16x16);
    result += 16;
    if (n) goto nk_each_blend_bf16_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64_skylake(                          //
    nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m512d a_f64x8, b_f64x8, c_f64x8, ab_f64x8, ab_scaled_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF;
nk_each_fma_f64_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, a);
        b_f64x8 = _mm512_maskz_loadu_pd(mask_m8, b);
        c_f64x8 = _mm512_maskz_loadu_pd(mask_m8, c);
        n = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a);
        b_f64x8 = _mm512_loadu_pd(b);
        c_f64x8 = _mm512_loadu_pd(c);
        a += 8, b += 8, c += 8, n -= 8;
    }
    ab_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    ab_scaled_f64x8 = _mm512_mul_pd(ab_f64x8, alpha_f64x8);
    result_f64x8 = _mm512_fmadd_pd(c_f64x8, beta_f64x8, ab_scaled_f64x8);
    _mm512_mask_storeu_pd(result, mask_m8, result_f64x8);
    result += 8;
    if (n) goto nk_each_fma_f64_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32_skylake(                          //
    nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m512 a_f32x16, b_f32x16, c_f32x16, ab_f32x16, ab_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_fma_f32_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_f32x16 = _mm512_maskz_loadu_ps(mask_m16, a);
        b_f32x16 = _mm512_maskz_loadu_ps(mask_m16, b);
        c_f32x16 = _mm512_maskz_loadu_ps(mask_m16, c);
        n = 0;
    }
    else {
        a_f32x16 = _mm512_loadu_ps(a);
        b_f32x16 = _mm512_loadu_ps(b);
        c_f32x16 = _mm512_loadu_ps(c);
        a += 16, b += 16, c += 16, n -= 16;
    }
    ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
    ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
    _mm512_mask_storeu_ps(result, mask_m16, result_f32x16);
    result += 16;
    if (n) goto nk_each_fma_f32_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_bf16_skylake(                            //
    nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m256i a_bf16x16, b_bf16x16, c_bf16x16, result_bf16x16;
    __m512 a_f32x16, b_f32x16, c_f32x16, ab_f32x16, ab_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_fma_bf16_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_bf16x16 = _mm256_maskz_loadu_epi16(mask_m16, a);
        b_bf16x16 = _mm256_maskz_loadu_epi16(mask_m16, b);
        c_bf16x16 = _mm256_maskz_loadu_epi16(mask_m16, c);
        n = 0;
    }
    else {
        a_bf16x16 = _mm256_loadu_epi16(a);
        b_bf16x16 = _mm256_loadu_epi16(b);
        c_bf16x16 = _mm256_loadu_epi16(c);
        a += 16, b += 16, c += 16, n -= 16;
    }
    a_f32x16 = nk_bf16x16_to_f32x16_skylake_(a_bf16x16);
    b_f32x16 = nk_bf16x16_to_f32x16_skylake_(b_bf16x16);
    c_f32x16 = nk_bf16x16_to_f32x16_skylake_(c_bf16x16);
    ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
    ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
    result_bf16x16 = nk_f32x16_to_bf16x16_skylake_(result_f32x16);
    _mm256_mask_storeu_epi16(result, mask_m16, result_bf16x16);
    result += 16;
    if (n) goto nk_each_fma_bf16_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i8_skylake(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m128i a_i8x16, result_i8x16;
    __m512 a_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF, ordered_m16;
    __m512i result_i32x16;
    __m512 min_f32x16 = _mm512_set1_ps(-128.0f);
    __m512 max_f32x16 = _mm512_set1_ps(127.0f);

nk_each_scale_i8_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_i8x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        n = 0;
    }
    else {
        a_i8x16 = _mm_loadu_si128((__m128i *)a);
        a += 16, n -= 16;
    }
    a_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(a_i8x16));
    result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
    ordered_m16 = _mm512_cmp_ps_mask(result_f32x16, result_f32x16, _CMP_ORD_Q);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_i32x16 = _mm512_maskz_cvtps_epi32(ordered_m16, result_f32x16);
    result_i8x16 = _mm512_cvtepi32_epi8(result_i32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_i8x16);
    result += 16;
    if (n) goto nk_each_scale_i8_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_i8_skylake(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m128i a_i8x16, b_i8x16, result_i8x16;
    __m512 a_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF, ordered_m16;
    __m512i result_i32x16;
    __m512 min_f32x16 = _mm512_set1_ps(-128.0f);
    __m512 max_f32x16 = _mm512_set1_ps(127.0f);

nk_each_blend_i8_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_i8x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_i8x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        n = 0;
    }
    else {
        a_i8x16 = _mm_loadu_si128((__m128i *)a);
        b_i8x16 = _mm_loadu_si128((__m128i *)b);
        a += 16, b += 16, n -= 16;
    }
    a_scaled_f32x16 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(a_i8x16)), alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b_i8x16)), beta_f32x16, a_scaled_f32x16);
    ordered_m16 = _mm512_cmp_ps_mask(result_f32x16, result_f32x16, _CMP_ORD_Q);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_i32x16 = _mm512_maskz_cvtps_epi32(ordered_m16, result_f32x16);
    result_i8x16 = _mm512_cvtepi32_epi8(result_i32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_i8x16);
    result += 16;
    if (n) goto nk_each_blend_i8_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i8_skylake(                        //
    nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m128i a_i8x16, b_i8x16, c_i8x16, result_i8x16;
    __m512 a_f32x16, b_f32x16, c_f32x16, ab_f32x16, ab_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF, ordered_m16;
    __m512i result_i32x16;
    __m512 min_f32x16 = _mm512_set1_ps(-128.0f);
    __m512 max_f32x16 = _mm512_set1_ps(127.0f);

nk_each_fma_i8_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_i8x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_i8x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        c_i8x16 = _mm_maskz_loadu_epi8(mask_m16, c);
        n = 0;
    }
    else {
        a_i8x16 = _mm_loadu_si128((__m128i *)a);
        b_i8x16 = _mm_loadu_si128((__m128i *)b);
        c_i8x16 = _mm_loadu_si128((__m128i *)c);
        a += 16, b += 16, c += 16, n -= 16;
    }
    a_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(a_i8x16));
    b_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b_i8x16));
    c_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c_i8x16));
    ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
    ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
    ordered_m16 = _mm512_cmp_ps_mask(result_f32x16, result_f32x16, _CMP_ORD_Q);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_i32x16 = _mm512_maskz_cvtps_epi32(ordered_m16, result_f32x16);
    result_i8x16 = _mm512_cvtepi32_epi8(result_i32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_i8x16);
    result += 16;
    if (n) goto nk_each_fma_i8_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u8_skylake(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m128i a_u8x16, result_u8x16;
    __m512 a_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
    __m512i result_u32x16;
    __m512 min_f32x16 = _mm512_setzero_ps();
    __m512 max_f32x16 = _mm512_set1_ps(255.0f);

nk_each_scale_u8_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_u8x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        n = 0;
    }
    else {
        a_u8x16 = _mm_loadu_si128((__m128i *)a);
        a += 16, n -= 16;
    }
    a_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(a_u8x16));
    result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_u32x16 = _mm512_cvtps_epu32(result_f32x16);
    result_u8x16 = _mm512_cvtepi32_epi8(result_u32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_u8x16);
    result += 16;
    if (n) goto nk_each_scale_u8_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_u8_skylake(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m128i a_u8x16, b_u8x16, result_u8x16;
    __m512 a_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
    __m512i result_u32x16;
    __m512 min_f32x16 = _mm512_setzero_ps();
    __m512 max_f32x16 = _mm512_set1_ps(255.0f);

nk_each_blend_u8_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_u8x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_u8x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        n = 0;
    }
    else {
        a_u8x16 = _mm_loadu_si128((__m128i *)a);
        b_u8x16 = _mm_loadu_si128((__m128i *)b);
        a += 16, b += 16, n -= 16;
    }
    a_scaled_f32x16 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(a_u8x16)), alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b_u8x16)), beta_f32x16, a_scaled_f32x16);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_u32x16 = _mm512_cvtps_epu32(result_f32x16);
    result_u8x16 = _mm512_cvtepi32_epi8(result_u32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_u8x16);
    result += 16;
    if (n) goto nk_each_blend_u8_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u8_skylake(                        //
    nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m128i a_u8x16, b_u8x16, c_u8x16, result_u8x16;
    __m512 a_f32x16, b_f32x16, c_f32x16, ab_f32x16, ab_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
    __m512i result_u32x16;
    __m512 min_f32x16 = _mm512_setzero_ps();
    __m512 max_f32x16 = _mm512_set1_ps(255.0f);

nk_each_fma_u8_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_u8x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_u8x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        c_u8x16 = _mm_maskz_loadu_epi8(mask_m16, c);
        n = 0;
    }
    else {
        a_u8x16 = _mm_loadu_si128((__m128i *)a);
        b_u8x16 = _mm_loadu_si128((__m128i *)b);
        c_u8x16 = _mm_loadu_si128((__m128i *)c);
        a += 16, b += 16, c += 16, n -= 16;
    }
    a_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(a_u8x16));
    b_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b_u8x16));
    c_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(c_u8x16));
    ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
    ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_u32x16 = _mm512_cvtps_epu32(result_f32x16);
    result_u8x16 = _mm512_cvtepi32_epi8(result_u32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_u8x16);
    result += 16;
    if (n) goto nk_each_fma_u8_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i16_skylake(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_f32 = *alpha;
    nk_f32_t beta_f32 = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_f32);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_f32);
    __m256i a_i16x16, result_i16x16;
    __m512 a_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF, ordered_m16;
    __m512i result_i32x16;
    __m512 min_f32x16 = _mm512_set1_ps(-32768.0f);
    __m512 max_f32x16 = _mm512_set1_ps(32767.0f);

nk_each_scale_i16_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_i16x16 = _mm256_maskz_loadu_epi16(mask_m16, a);
        n = 0;
    }
    else {
        a_i16x16 = _mm256_loadu_si256((__m256i *)a);
        a += 16, n -= 16;
    }
    a_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a_i16x16));
    result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
    ordered_m16 = _mm512_cmp_ps_mask(result_f32x16, result_f32x16, _CMP_ORD_Q);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_i32x16 = _mm512_maskz_cvtps_epi32(ordered_m16, result_f32x16);
    result_i16x16 = _mm512_cvtepi32_epi16(result_i32x16);
    _mm256_mask_storeu_epi16(result, mask_m16, result_i16x16);
    result += 16;
    if (n) goto nk_each_scale_i16_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i16_skylake(                          //
    nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_f32 = *alpha;
    nk_f32_t beta_f32 = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_f32);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_f32);
    __m256i a_i16x16, b_i16x16, c_i16x16, result_i16x16;
    __m512 a_f32x16, b_f32x16, c_f32x16, ab_f32x16, ab_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF, ordered_m16;
    __m512i result_i32x16;
    __m512 min_f32x16 = _mm512_set1_ps(-32768.0f);
    __m512 max_f32x16 = _mm512_set1_ps(32767.0f);

nk_each_fma_i16_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_i16x16 = _mm256_maskz_loadu_epi16(mask_m16, a);
        b_i16x16 = _mm256_maskz_loadu_epi16(mask_m16, b);
        c_i16x16 = _mm256_maskz_loadu_epi16(mask_m16, c);
        n = 0;
    }
    else {
        a_i16x16 = _mm256_loadu_si256((__m256i *)a);
        b_i16x16 = _mm256_loadu_si256((__m256i *)b);
        c_i16x16 = _mm256_loadu_si256((__m256i *)c);
        a += 16, b += 16, c += 16, n -= 16;
    }
    a_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a_i16x16));
    b_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(b_i16x16));
    c_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(c_i16x16));
    ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
    ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
    ordered_m16 = _mm512_cmp_ps_mask(result_f32x16, result_f32x16, _CMP_ORD_Q);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_i32x16 = _mm512_maskz_cvtps_epi32(ordered_m16, result_f32x16);
    result_i16x16 = _mm512_cvtepi32_epi16(result_i32x16);
    _mm256_mask_storeu_epi16(result, mask_m16, result_i16x16);
    result += 16;
    if (n) goto nk_each_fma_i16_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u16_skylake(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_f32 = *alpha;
    nk_f32_t beta_f32 = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_f32);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_f32);
    __m256i a_u16x16, result_u16x16;
    __m512 a_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
    __m512i result_u32x16;
    __m512 min_f32x16 = _mm512_setzero_ps();
    __m512 max_f32x16 = _mm512_set1_ps(65535.0f);

nk_each_scale_u16_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_u16x16 = _mm256_maskz_loadu_epi16(mask_m16, a);
        n = 0;
    }
    else {
        a_u16x16 = _mm256_loadu_si256((__m256i *)a);
        a += 16, n -= 16;
    }
    a_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(a_u16x16));
    result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_u32x16 = _mm512_cvtps_epu32(result_f32x16);
    result_u16x16 = _mm512_cvtepi32_epi16(result_u32x16);
    _mm256_mask_storeu_epi16(result, mask_m16, result_u16x16);
    result += 16;
    if (n) goto nk_each_scale_u16_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u16_skylake(                          //
    nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_f32 = *alpha;
    nk_f32_t beta_f32 = *beta;
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_f32);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_f32);
    __m256i a_u16x16, b_u16x16, c_u16x16, result_u16x16;
    __m512 a_f32x16, b_f32x16, c_f32x16, ab_f32x16, ab_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
    __m512i result_u32x16;
    __m512 min_f32x16 = _mm512_setzero_ps();
    __m512 max_f32x16 = _mm512_set1_ps(65535.0f);

nk_each_fma_u16_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFFFFFF, n);
        a_u16x16 = _mm256_maskz_loadu_epi16(mask_m16, a);
        b_u16x16 = _mm256_maskz_loadu_epi16(mask_m16, b);
        c_u16x16 = _mm256_maskz_loadu_epi16(mask_m16, c);
        n = 0;
    }
    else {
        a_u16x16 = _mm256_loadu_si256((__m256i *)a);
        b_u16x16 = _mm256_loadu_si256((__m256i *)b);
        c_u16x16 = _mm256_loadu_si256((__m256i *)c);
        a += 16, b += 16, c += 16, n -= 16;
    }
    a_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(a_u16x16));
    b_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(b_u16x16));
    c_f32x16 = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(c_u16x16));
    ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
    ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
    result_f32x16 = _mm512_max_ps(result_f32x16, min_f32x16);
    result_f32x16 = _mm512_min_ps(result_f32x16, max_f32x16);
    result_u32x16 = _mm512_cvtps_epu32(result_f32x16);
    result_u16x16 = _mm512_cvtepi32_epi16(result_u32x16);
    _mm256_mask_storeu_epi16(result, mask_m16, result_u16x16);
    result += 16;
    if (n) goto nk_each_fma_u16_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i32_skylake(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m256i a_i32x8, result_i32x8;
    __m512d a_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF, ordered_m8;
    __m512d min_f64x8 = _mm512_set1_pd(-2147483648.0);
    __m512d max_f64x8 = _mm512_set1_pd(2147483647.0);

nk_each_scale_i32_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_i32x8 = _mm256_maskz_loadu_epi32(mask_m8, a);
        n = 0;
    }
    else {
        a_i32x8 = _mm256_loadu_si256((__m256i *)a);
        a += 8, n -= 8;
    }
    a_f64x8 = _mm512_cvtepi32_pd(a_i32x8);
    result_f64x8 = _mm512_fmadd_pd(a_f64x8, alpha_f64x8, beta_f64x8);
    ordered_m8 = _mm512_cmp_pd_mask(result_f64x8, result_f64x8, _CMP_ORD_Q);
    result_f64x8 = _mm512_max_pd(result_f64x8, min_f64x8);
    result_f64x8 = _mm512_min_pd(result_f64x8, max_f64x8);
    result_i32x8 = _mm512_maskz_cvtpd_epi32(ordered_m8, result_f64x8);
    _mm256_mask_storeu_epi32(result, mask_m8, result_i32x8);
    result += 8;
    if (n) goto nk_each_scale_i32_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i32_skylake(                          //
    nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m256i a_i32x8, b_i32x8, c_i32x8, result_i32x8;
    __m512d a_f64x8, b_f64x8, c_f64x8, ab_f64x8, ab_scaled_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF, ordered_m8;
    __m512d min_f64x8 = _mm512_set1_pd(-2147483648.0);
    __m512d max_f64x8 = _mm512_set1_pd(2147483647.0);

nk_each_fma_i32_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_i32x8 = _mm256_maskz_loadu_epi32(mask_m8, a);
        b_i32x8 = _mm256_maskz_loadu_epi32(mask_m8, b);
        c_i32x8 = _mm256_maskz_loadu_epi32(mask_m8, c);
        n = 0;
    }
    else {
        a_i32x8 = _mm256_loadu_si256((__m256i *)a);
        b_i32x8 = _mm256_loadu_si256((__m256i *)b);
        c_i32x8 = _mm256_loadu_si256((__m256i *)c);
        a += 8, b += 8, c += 8, n -= 8;
    }
    a_f64x8 = _mm512_cvtepi32_pd(a_i32x8);
    b_f64x8 = _mm512_cvtepi32_pd(b_i32x8);
    c_f64x8 = _mm512_cvtepi32_pd(c_i32x8);
    ab_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    ab_scaled_f64x8 = _mm512_mul_pd(ab_f64x8, alpha_f64x8);
    result_f64x8 = _mm512_fmadd_pd(c_f64x8, beta_f64x8, ab_scaled_f64x8);
    ordered_m8 = _mm512_cmp_pd_mask(result_f64x8, result_f64x8, _CMP_ORD_Q);
    result_f64x8 = _mm512_max_pd(result_f64x8, min_f64x8);
    result_f64x8 = _mm512_min_pd(result_f64x8, max_f64x8);
    result_i32x8 = _mm512_maskz_cvtpd_epi32(ordered_m8, result_f64x8);
    _mm256_mask_storeu_epi32(result, mask_m8, result_i32x8);
    result += 8;
    if (n) goto nk_each_fma_i32_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u32_skylake(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m256i a_u32x8, result_u32x8;
    __m512d a_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF;
    __m512d min_f64x8 = _mm512_set1_pd(0.0);
    __m512d max_f64x8 = _mm512_set1_pd(4294967295.0);

nk_each_scale_u32_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_u32x8 = _mm256_maskz_loadu_epi32(mask_m8, a);
        n = 0;
    }
    else {
        a_u32x8 = _mm256_loadu_si256((__m256i *)a);
        a += 8, n -= 8;
    }
    a_f64x8 = _mm512_cvtepu32_pd(a_u32x8);
    result_f64x8 = _mm512_fmadd_pd(a_f64x8, alpha_f64x8, beta_f64x8);
    result_f64x8 = _mm512_max_pd(result_f64x8, min_f64x8);
    result_f64x8 = _mm512_min_pd(result_f64x8, max_f64x8);
    result_u32x8 = _mm512_cvtpd_epu32(result_f64x8);
    _mm256_mask_storeu_epi32(result, mask_m8, result_u32x8);
    result += 8;
    if (n) goto nk_each_scale_u32_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u32_skylake(                          //
    nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m256i a_u32x8, b_u32x8, c_u32x8, result_u32x8;
    __m512d a_f64x8, b_f64x8, c_f64x8, ab_f64x8, ab_scaled_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF;
    __m512d min_f64x8 = _mm512_set1_pd(0.0);
    __m512d max_f64x8 = _mm512_set1_pd(4294967295.0);

nk_each_fma_u32_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_u32x8 = _mm256_maskz_loadu_epi32(mask_m8, a);
        b_u32x8 = _mm256_maskz_loadu_epi32(mask_m8, b);
        c_u32x8 = _mm256_maskz_loadu_epi32(mask_m8, c);
        n = 0;
    }
    else {
        a_u32x8 = _mm256_loadu_si256((__m256i *)a);
        b_u32x8 = _mm256_loadu_si256((__m256i *)b);
        c_u32x8 = _mm256_loadu_si256((__m256i *)c);
        a += 8, b += 8, c += 8, n -= 8;
    }
    a_f64x8 = _mm512_cvtepu32_pd(a_u32x8);
    b_f64x8 = _mm512_cvtepu32_pd(b_u32x8);
    c_f64x8 = _mm512_cvtepu32_pd(c_u32x8);
    ab_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    ab_scaled_f64x8 = _mm512_mul_pd(ab_f64x8, alpha_f64x8);
    result_f64x8 = _mm512_fmadd_pd(c_f64x8, beta_f64x8, ab_scaled_f64x8);
    result_f64x8 = _mm512_max_pd(result_f64x8, min_f64x8);
    result_f64x8 = _mm512_min_pd(result_f64x8, max_f64x8);
    result_u32x8 = _mm512_cvtpd_epu32(result_f64x8);
    _mm256_mask_storeu_epi32(result, mask_m8, result_u32x8);
    result += 8;
    if (n) goto nk_each_fma_u32_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i64_skylake(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m512i a_i64x8;
    __m512d a_f64x8, result_f64x8;
    __m512i result_i64x8;
    __mmask8 mask_m8 = 0xFF, ordered_m8, overflow_m8;

nk_each_scale_i64_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_i64x8 = _mm512_maskz_loadu_epi64(mask_m8, a);
        n = 0;
    }
    else {
        a_i64x8 = _mm512_loadu_si512((__m512i *)a);
        a += 8, n -= 8;
    }
    a_f64x8 = _mm512_cvtepi64_pd(a_i64x8);
    result_f64x8 = _mm512_fmadd_pd(a_f64x8, alpha_f64x8, beta_f64x8);
    // Out-of-range lanes convert to INT64_MIN, which is only right for the negative ones
    ordered_m8 = _mm512_cmp_pd_mask(result_f64x8, result_f64x8, _CMP_ORD_Q);
    overflow_m8 = _mm512_cmp_pd_mask(result_f64x8, _mm512_set1_pd(9223372036854775808.0), _CMP_GE_OQ);
    result_i64x8 = _mm512_maskz_cvtpd_epi64(ordered_m8, result_f64x8);
    result_i64x8 = _mm512_mask_mov_epi64(result_i64x8, overflow_m8, _mm512_set1_epi64(NUMKONG_I64_MAX));
    _mm512_mask_storeu_epi64(result, mask_m8, result_i64x8);
    result += 8;
    if (n) goto nk_each_scale_i64_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i64_skylake(                          //
    nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m512i a_i64x8, b_i64x8, c_i64x8, result_i64x8;
    __m512d a_f64x8, b_f64x8, c_f64x8, ab_f64x8, ab_scaled_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF, ordered_m8, overflow_m8;
nk_each_fma_i64_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_i64x8 = _mm512_maskz_loadu_epi64(mask_m8, a);
        b_i64x8 = _mm512_maskz_loadu_epi64(mask_m8, b);
        c_i64x8 = _mm512_maskz_loadu_epi64(mask_m8, c);
        n = 0;
    }
    else {
        a_i64x8 = _mm512_loadu_si512((__m512i *)a);
        b_i64x8 = _mm512_loadu_si512((__m512i *)b);
        c_i64x8 = _mm512_loadu_si512((__m512i *)c);
        a += 8, b += 8, c += 8, n -= 8;
    }
    a_f64x8 = _mm512_cvtepi64_pd(a_i64x8);
    b_f64x8 = _mm512_cvtepi64_pd(b_i64x8);
    c_f64x8 = _mm512_cvtepi64_pd(c_i64x8);
    ab_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    ab_scaled_f64x8 = _mm512_mul_pd(ab_f64x8, alpha_f64x8);
    result_f64x8 = _mm512_fmadd_pd(c_f64x8, beta_f64x8, ab_scaled_f64x8);
    // Out-of-range lanes convert to INT64_MIN, which is only right for the negative ones
    ordered_m8 = _mm512_cmp_pd_mask(result_f64x8, result_f64x8, _CMP_ORD_Q);
    overflow_m8 = _mm512_cmp_pd_mask(result_f64x8, _mm512_set1_pd(9223372036854775808.0), _CMP_GE_OQ);
    result_i64x8 = _mm512_maskz_cvtpd_epi64(ordered_m8, result_f64x8);
    result_i64x8 = _mm512_mask_mov_epi64(result_i64x8, overflow_m8, _mm512_set1_epi64(NUMKONG_I64_MAX));
    _mm512_mask_storeu_epi64(result, mask_m8, result_i64x8);
    result += 8;
    if (n) goto nk_each_fma_i64_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u64_skylake(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m512i a_u64x8;
    __m512d a_f64x8, result_f64x8;
    __m512i result_u64x8;
    __mmask8 mask_m8 = 0xFF;

nk_each_scale_u64_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_u64x8 = _mm512_maskz_loadu_epi64(mask_m8, a);
        n = 0;
    }
    else {
        a_u64x8 = _mm512_loadu_si512((__m512i *)a);
        a += 8, n -= 8;
    }
    a_f64x8 = _mm512_cvtepu64_pd(a_u64x8);
    result_f64x8 = _mm512_fmadd_pd(a_f64x8, alpha_f64x8, beta_f64x8);
    // NaNs and negatives clamp to zero, while 2⁶⁴ and beyond already convert to UINT64_MAX
    result_u64x8 = _mm512_cvtpd_epu64(_mm512_max_pd(result_f64x8, _mm512_setzero_pd()));
    _mm512_mask_storeu_epi64(result, mask_m8, result_u64x8);
    result += 8;
    if (n) goto nk_each_scale_u64_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u64_skylake(                          //
    nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m512d alpha_f64x8 = _mm512_set1_pd(alpha_val);
    __m512d beta_f64x8 = _mm512_set1_pd(beta_val);
    __m512i a_u64x8, b_u64x8, c_u64x8, result_u64x8;
    __m512d a_f64x8, b_f64x8, c_f64x8, ab_f64x8, ab_scaled_f64x8, result_f64x8;
    __mmask8 mask_m8 = 0xFF;
nk_each_fma_u64_skylake_cycle:
    if (n < 8) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, n);
        a_u64x8 = _mm512_maskz_loadu_epi64(mask_m8, a);
        b_u64x8 = _mm512_maskz_loadu_epi64(mask_m8, b);
        c_u64x8 = _mm512_maskz_loadu_epi64(mask_m8, c);
        n = 0;
    }
    else {
        a_u64x8 = _mm512_loadu_si512((__m512i *)a);
        b_u64x8 = _mm512_loadu_si512((__m512i *)b);
        c_u64x8 = _mm512_loadu_si512((__m512i *)c);
        a += 8, b += 8, c += 8, n -= 8;
    }
    a_f64x8 = _mm512_cvtepu64_pd(a_u64x8);
    b_f64x8 = _mm512_cvtepu64_pd(b_u64x8);
    c_f64x8 = _mm512_cvtepu64_pd(c_u64x8);
    ab_f64x8 = _mm512_mul_pd(a_f64x8, b_f64x8);
    ab_scaled_f64x8 = _mm512_mul_pd(ab_f64x8, alpha_f64x8);
    result_f64x8 = _mm512_fmadd_pd(c_f64x8, beta_f64x8, ab_scaled_f64x8);
    // NaNs and negatives clamp to zero, while 2⁶⁴ and beyond already convert to UINT64_MAX
    result_u64x8 = _mm512_cvtpd_epu64(_mm512_max_pd(result_f64x8, _mm512_setzero_pd()));
    _mm512_mask_storeu_epi64(result, mask_m8, result_u64x8);
    result += 8;
    if (n) goto nk_each_fma_u64_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e4m3_skylake(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m128i a_e4m3x16, b_e4m3x16, result_e4m3x16;
    __m512 a_f32x16, b_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_sum_e4m3_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
        a_e4m3x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_e4m3x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        n = 0;
    }
    else {
        a_e4m3x16 = _mm_loadu_si128((__m128i const *)a);
        b_e4m3x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }
    a_f32x16 = nk_e4m3x16_to_f32x16_skylake_(a_e4m3x16);
    b_f32x16 = nk_e4m3x16_to_f32x16_skylake_(b_e4m3x16);
    result_f32x16 = _mm512_add_ps(a_f32x16, b_f32x16);
    result_e4m3x16 = nk_f32x16_to_e4m3x16_skylake_(result_f32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_e4m3x16);
    result += 16;
    if (n) goto nk_each_sum_e4m3_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e5m2_skylake(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m128i a_e5m2x16, b_e5m2x16, result_e5m2x16;
    __m512 a_f32x16, b_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_sum_e5m2_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
        a_e5m2x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_e5m2x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        n = 0;
    }
    else {
        a_e5m2x16 = _mm_loadu_si128((__m128i const *)a);
        b_e5m2x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }
    a_f32x16 = nk_e5m2x16_to_f32x16_skylake_(a_e5m2x16);
    b_f32x16 = nk_e5m2x16_to_f32x16_skylake_(b_e5m2x16);
    result_f32x16 = _mm512_add_ps(a_f32x16, b_f32x16);
    result_e5m2x16 = nk_f32x16_to_e5m2x16_skylake_(result_f32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_e5m2x16);
    result += 16;
    if (n) goto nk_each_sum_e5m2_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e4m3_skylake(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 alpha_f32x16 = _mm512_set1_ps(*alpha);
    __m512 beta_f32x16 = _mm512_set1_ps(*beta);
    __m128i a_e4m3x16, result_e4m3x16;
    __m512 a_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_scale_e4m3_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
        a_e4m3x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        n = 0;
    }
    else {
        a_e4m3x16 = _mm_loadu_si128((__m128i const *)a);
        a += 16, n -= 16;
    }
    a_f32x16 = nk_e4m3x16_to_f32x16_skylake_(a_e4m3x16);
    // FP8 rounding note: FMA is acceptable here because scale computes (α × a + β),
    // a single multiply-add operation where single-rounding preserves accuracy.
    result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
    result_e4m3x16 = nk_f32x16_to_e4m3x16_skylake_(result_f32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_e4m3x16);
    result += 16;
    if (n) goto nk_each_scale_e4m3_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e5m2_skylake(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 alpha_f32x16 = _mm512_set1_ps(*alpha);
    __m512 beta_f32x16 = _mm512_set1_ps(*beta);
    __m128i a_e5m2x16, result_e5m2x16;
    __m512 a_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_scale_e5m2_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
        a_e5m2x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        n = 0;
    }
    else {
        a_e5m2x16 = _mm_loadu_si128((__m128i const *)a);
        a += 16, n -= 16;
    }
    a_f32x16 = nk_e5m2x16_to_f32x16_skylake_(a_e5m2x16);
    // FP8 rounding note: FMA is acceptable here because scale computes (α × a + β),
    // a single multiply-add operation where single-rounding preserves accuracy.
    result_f32x16 = _mm512_fmadd_ps(a_f32x16, alpha_f32x16, beta_f32x16);
    result_e5m2x16 = nk_f32x16_to_e5m2x16_skylake_(result_f32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_e5m2x16);
    result += 16;
    if (n) goto nk_each_scale_e5m2_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e4m3_skylake(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 alpha_f32x16 = _mm512_set1_ps(*alpha);
    __m512 beta_f32x16 = _mm512_set1_ps(*beta);
    __m128i a_e4m3x16, b_e4m3x16, result_e4m3x16;
    __m512 a_f32x16, b_f32x16, a_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_blend_e4m3_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
        a_e4m3x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_e4m3x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        n = 0;
    }
    else {
        a_e4m3x16 = _mm_loadu_si128((__m128i const *)a);
        b_e4m3x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }
    a_f32x16 = nk_e4m3x16_to_f32x16_skylake_(a_e4m3x16);
    b_f32x16 = nk_e4m3x16_to_f32x16_skylake_(b_e4m3x16);
    a_scaled_f32x16 = _mm512_mul_ps(a_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(b_f32x16, beta_f32x16, a_scaled_f32x16);
    result_e4m3x16 = nk_f32x16_to_e4m3x16_skylake_(result_f32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_e4m3x16);
    result += 16;
    if (n) goto nk_each_blend_e4m3_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e5m2_skylake(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 alpha_f32x16 = _mm512_set1_ps(*alpha);
    __m512 beta_f32x16 = _mm512_set1_ps(*beta);
    __m128i a_e5m2x16, b_e5m2x16, result_e5m2x16;
    __m512 a_f32x16, b_f32x16, a_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_blend_e5m2_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
        a_e5m2x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_e5m2x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        n = 0;
    }
    else {
        a_e5m2x16 = _mm_loadu_si128((__m128i const *)a);
        b_e5m2x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }
    a_f32x16 = nk_e5m2x16_to_f32x16_skylake_(a_e5m2x16);
    b_f32x16 = nk_e5m2x16_to_f32x16_skylake_(b_e5m2x16);
    a_scaled_f32x16 = _mm512_mul_ps(a_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(b_f32x16, beta_f32x16, a_scaled_f32x16);
    result_e5m2x16 = nk_f32x16_to_e5m2x16_skylake_(result_f32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_e5m2x16);
    result += 16;
    if (n) goto nk_each_blend_e5m2_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e4m3_skylake(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e4m3_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 alpha_f32x16 = _mm512_set1_ps(*alpha);
    __m512 beta_f32x16 = _mm512_set1_ps(*beta);
    __m128i a_e4m3x16, b_e4m3x16, c_e4m3x16, result_e4m3x16;
    __m512 a_f32x16, b_f32x16, c_f32x16, ab_f32x16, ab_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_fma_e4m3_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
        a_e4m3x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_e4m3x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        c_e4m3x16 = _mm_maskz_loadu_epi8(mask_m16, c);
        n = 0;
    }
    else {
        a_e4m3x16 = _mm_loadu_si128((__m128i const *)a);
        b_e4m3x16 = _mm_loadu_si128((__m128i const *)b);
        c_e4m3x16 = _mm_loadu_si128((__m128i const *)c);
        a += 16, b += 16, c += 16, n -= 16;
    }
    a_f32x16 = nk_e4m3x16_to_f32x16_skylake_(a_e4m3x16);
    b_f32x16 = nk_e4m3x16_to_f32x16_skylake_(b_e4m3x16);
    c_f32x16 = nk_e4m3x16_to_f32x16_skylake_(c_e4m3x16);
    // FP8 rounding note: Hybrid approach - use separate MUL for (a × b) and (α × a × b) to
    // preserve intermediate rounding, then FMA for final addition since it matches scalar
    // semantics of (α × a × b + β × c) when the multiply term is already computed.
    ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
    ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
    result_e4m3x16 = nk_f32x16_to_e4m3x16_skylake_(result_f32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_e4m3x16);
    result += 16;
    if (n) goto nk_each_fma_e4m3_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e5m2_skylake(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e5m2_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 alpha_f32x16 = _mm512_set1_ps(*alpha);
    __m512 beta_f32x16 = _mm512_set1_ps(*beta);
    __m128i a_e5m2x16, b_e5m2x16, c_e5m2x16, result_e5m2x16;
    __m512 a_f32x16, b_f32x16, c_f32x16, ab_f32x16, ab_scaled_f32x16, result_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_fma_e5m2_skylake_cycle:
    if (n < 16) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
        a_e5m2x16 = _mm_maskz_loadu_epi8(mask_m16, a);
        b_e5m2x16 = _mm_maskz_loadu_epi8(mask_m16, b);
        c_e5m2x16 = _mm_maskz_loadu_epi8(mask_m16, c);
        n = 0;
    }
    else {
        a_e5m2x16 = _mm_loadu_si128((__m128i const *)a);
        b_e5m2x16 = _mm_loadu_si128((__m128i const *)b);
        c_e5m2x16 = _mm_loadu_si128((__m128i const *)c);
        a += 16, b += 16, c += 16, n -= 16;
    }
    a_f32x16 = nk_e5m2x16_to_f32x16_skylake_(a_e5m2x16);
    b_f32x16 = nk_e5m2x16_to_f32x16_skylake_(b_e5m2x16);
    c_f32x16 = nk_e5m2x16_to_f32x16_skylake_(c_e5m2x16);
    // FP8 rounding note: Hybrid approach - use separate MUL for (a × b) and (α × a × b) to
    // preserve intermediate rounding, then FMA for final addition since it matches scalar
    // semantics of (α × a × b + β × c) when the multiply term is already computed.
    ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
    ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
    result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
    result_e5m2x16 = nk_f32x16_to_e5m2x16_skylake_(result_f32x16);
    _mm_mask_storeu_epi8(result, mask_m16, result_e5m2x16);
    result += 16;
    if (n) goto nk_each_fma_e5m2_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32c_skylake(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                   nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    __m512 alpha_real_f32x16 = _mm512_set1_ps(alpha->real);
    __m512 alpha_imag_f32x16 = _mm512_set1_ps(alpha->imag);
    __m512 beta_f32x16 = _mm512_set_ps(beta->imag, beta->real, beta->imag, beta->real, beta->imag, beta->real,
                                       beta->imag, beta->real, beta->imag, beta->real, beta->imag, beta->real,
                                       beta->imag, beta->real, beta->imag, beta->real);
    __m512 a_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_scale_f32c_skylake_cycle:
    if (n < 8) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(2 * n));
        a_f32x16 = _mm512_maskz_loadu_ps(mask_m16, a_f32);
        n = 0;
    }
    else {
        a_f32x16 = _mm512_loadu_ps(a_f32);
        a_f32 += 16, n -= 8;
    }
    __m512 a_swapped_f32x16 = _mm512_permute_ps(a_f32x16, 0xB1);
    __m512 temp_f32x16 = _mm512_mul_ps(alpha_imag_f32x16, a_swapped_f32x16);
    __m512 y_f32x16 = _mm512_fmaddsub_ps(alpha_real_f32x16, a_f32x16, temp_f32x16);
    y_f32x16 = _mm512_add_ps(y_f32x16, beta_f32x16);
    _mm512_mask_storeu_ps(result_f32, mask_m16, y_f32x16);
    result_f32 += 16;
    if (n) goto nk_each_scale_f32c_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64c_skylake(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                   nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    __m512d alpha_real_f64x8 = _mm512_set1_pd(alpha->real);
    __m512d alpha_imag_f64x8 = _mm512_set1_pd(alpha->imag);
    __m512d beta_f64x8 = _mm512_set_pd(beta->imag, beta->real, beta->imag, beta->real, beta->imag, beta->real,
                                       beta->imag, beta->real);
    __m512d a_f64x8;
    __mmask8 mask_m8 = 0xFF;
nk_each_scale_f64c_skylake_cycle:
    if (n < 4) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)(2 * n));
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, a_f64);
        n = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a_f64);
        a_f64 += 8, n -= 4;
    }
    __m512d a_swapped_f64x8 = _mm512_permute_pd(a_f64x8, 0x55);
    __m512d temp_f64x8 = _mm512_mul_pd(alpha_imag_f64x8, a_swapped_f64x8);
    __m512d y_f64x8 = _mm512_fmaddsub_pd(alpha_real_f64x8, a_f64x8, temp_f64x8);
    y_f64x8 = _mm512_add_pd(y_f64x8, beta_f64x8);
    _mm512_mask_storeu_pd(result_f64, mask_m8, y_f64x8);
    result_f64 += 8;
    if (n) goto nk_each_scale_f64c_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32c_skylake(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                   nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t const *b_f32 = (nk_f32_t const *)b;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    __m512 alpha_real_f32x16 = _mm512_set1_ps(alpha->real);
    __m512 alpha_imag_f32x16 = _mm512_set1_ps(alpha->imag);
    __m512 beta_real_f32x16 = _mm512_set1_ps(beta->real);
    __m512 beta_imag_f32x16 = _mm512_set1_ps(beta->imag);
    __m512 a_f32x16, b_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_blend_f32c_skylake_cycle:
    if (n < 8) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(2 * n));
        a_f32x16 = _mm512_maskz_loadu_ps(mask_m16, a_f32);
        b_f32x16 = _mm512_maskz_loadu_ps(mask_m16, b_f32);
        n = 0;
    }
    else {
        a_f32x16 = _mm512_loadu_ps(a_f32);
        b_f32x16 = _mm512_loadu_ps(b_f32);
        a_f32 += 16, b_f32 += 16, n -= 8;
    }
    __m512 a_swapped_f32x16 = _mm512_permute_ps(a_f32x16, 0xB1);
    __m512 ta_f32x16 = _mm512_mul_ps(alpha_imag_f32x16, a_swapped_f32x16);
    __m512 ya_f32x16 = _mm512_fmaddsub_ps(alpha_real_f32x16, a_f32x16, ta_f32x16);
    __m512 b_swapped_f32x16 = _mm512_permute_ps(b_f32x16, 0xB1);
    __m512 tb_f32x16 = _mm512_mul_ps(beta_imag_f32x16, b_swapped_f32x16);
    __m512 yb_f32x16 = _mm512_fmaddsub_ps(beta_real_f32x16, b_f32x16, tb_f32x16);
    _mm512_mask_storeu_ps(result_f32, mask_m16, _mm512_add_ps(ya_f32x16, yb_f32x16));
    result_f32 += 16;
    if (n) goto nk_each_blend_f32c_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64c_skylake(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                   nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t const *b_f64 = (nk_f64_t const *)b;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    __m512d alpha_real_f64x8 = _mm512_set1_pd(alpha->real);
    __m512d alpha_imag_f64x8 = _mm512_set1_pd(alpha->imag);
    __m512d beta_real_f64x8 = _mm512_set1_pd(beta->real);
    __m512d beta_imag_f64x8 = _mm512_set1_pd(beta->imag);
    __m512d a_f64x8, b_f64x8;
    __mmask8 mask_m8 = 0xFF;
nk_each_blend_f64c_skylake_cycle:
    if (n < 4) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)(2 * n));
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, a_f64);
        b_f64x8 = _mm512_maskz_loadu_pd(mask_m8, b_f64);
        n = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a_f64);
        b_f64x8 = _mm512_loadu_pd(b_f64);
        a_f64 += 8, b_f64 += 8, n -= 4;
    }
    __m512d a_swapped_f64x8 = _mm512_permute_pd(a_f64x8, 0x55);
    __m512d ta_f64x8 = _mm512_mul_pd(alpha_imag_f64x8, a_swapped_f64x8);
    __m512d ya_f64x8 = _mm512_fmaddsub_pd(alpha_real_f64x8, a_f64x8, ta_f64x8);
    __m512d b_swapped_f64x8 = _mm512_permute_pd(b_f64x8, 0x55);
    __m512d tb_f64x8 = _mm512_mul_pd(beta_imag_f64x8, b_swapped_f64x8);
    __m512d yb_f64x8 = _mm512_fmaddsub_pd(beta_real_f64x8, b_f64x8, tb_f64x8);
    _mm512_mask_storeu_pd(result_f64, mask_m8, _mm512_add_pd(ya_f64x8, yb_f64x8));
    result_f64 += 8;
    if (n) goto nk_each_blend_f64c_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32c_skylake(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c,
                                                 nk_size_t n, nk_f32c_t const *alpha, nk_f32c_t const *beta,
                                                 nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t const *b_f32 = (nk_f32_t const *)b;
    nk_f32_t const *c_f32 = (nk_f32_t const *)c;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    __m512 alpha_real_f32x16 = _mm512_set1_ps(alpha->real);
    __m512 alpha_imag_f32x16 = _mm512_set1_ps(alpha->imag);
    __m512 beta_real_f32x16 = _mm512_set1_ps(beta->real);
    __m512 beta_imag_f32x16 = _mm512_set1_ps(beta->imag);
    __m512 a_f32x16, b_f32x16, c_f32x16;
    __mmask16 mask_m16 = 0xFFFF;
nk_each_fma_f32c_skylake_cycle:
    if (n < 8) {
        mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(2 * n));
        a_f32x16 = _mm512_maskz_loadu_ps(mask_m16, a_f32);
        b_f32x16 = _mm512_maskz_loadu_ps(mask_m16, b_f32);
        c_f32x16 = _mm512_maskz_loadu_ps(mask_m16, c_f32);
        n = 0;
    }
    else {
        a_f32x16 = _mm512_loadu_ps(a_f32);
        b_f32x16 = _mm512_loadu_ps(b_f32);
        c_f32x16 = _mm512_loadu_ps(c_f32);
        a_f32 += 16, b_f32 += 16, c_f32 += 16, n -= 8;
    }
    __m512 b_swapped_f32x16 = _mm512_permute_ps(b_f32x16, 0xB1);
    __m512 a_real_f32x16 = _mm512_moveldup_ps(a_f32x16);
    __m512 a_imag_f32x16 = _mm512_movehdup_ps(a_f32x16);
    __m512 tab_f32x16 = _mm512_mul_ps(a_imag_f32x16, b_swapped_f32x16);
    __m512 ab_f32x16 = _mm512_fmaddsub_ps(a_real_f32x16, b_f32x16, tab_f32x16);
    __m512 ab_swapped_f32x16 = _mm512_permute_ps(ab_f32x16, 0xB1);
    __m512 taa_f32x16 = _mm512_mul_ps(alpha_imag_f32x16, ab_swapped_f32x16);
    __m512 ya_f32x16 = _mm512_fmaddsub_ps(alpha_real_f32x16, ab_f32x16, taa_f32x16);
    __m512 c_swapped_f32x16 = _mm512_permute_ps(c_f32x16, 0xB1);
    __m512 tbc_f32x16 = _mm512_mul_ps(beta_imag_f32x16, c_swapped_f32x16);
    __m512 yb_f32x16 = _mm512_fmaddsub_ps(beta_real_f32x16, c_f32x16, tbc_f32x16);
    _mm512_mask_storeu_ps(result_f32, mask_m16, _mm512_add_ps(ya_f32x16, yb_f32x16));
    result_f32 += 16;
    if (n) goto nk_each_fma_f32c_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64c_skylake(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c,
                                                 nk_size_t n, nk_f64c_t const *alpha, nk_f64c_t const *beta,
                                                 nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t const *b_f64 = (nk_f64_t const *)b;
    nk_f64_t const *c_f64 = (nk_f64_t const *)c;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    __m512d alpha_real_f64x8 = _mm512_set1_pd(alpha->real);
    __m512d alpha_imag_f64x8 = _mm512_set1_pd(alpha->imag);
    __m512d beta_real_f64x8 = _mm512_set1_pd(beta->real);
    __m512d beta_imag_f64x8 = _mm512_set1_pd(beta->imag);
    __m512d a_f64x8, b_f64x8, c_f64x8;
    __mmask8 mask_m8 = 0xFF;
nk_each_fma_f64c_skylake_cycle:
    if (n < 4) {
        mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)(2 * n));
        a_f64x8 = _mm512_maskz_loadu_pd(mask_m8, a_f64);
        b_f64x8 = _mm512_maskz_loadu_pd(mask_m8, b_f64);
        c_f64x8 = _mm512_maskz_loadu_pd(mask_m8, c_f64);
        n = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a_f64);
        b_f64x8 = _mm512_loadu_pd(b_f64);
        c_f64x8 = _mm512_loadu_pd(c_f64);
        a_f64 += 8, b_f64 += 8, c_f64 += 8, n -= 4;
    }
    __m512d b_swapped_f64x8 = _mm512_permute_pd(b_f64x8, 0x55);
    __m512d a_real_f64x8 = _mm512_unpacklo_pd(a_f64x8, a_f64x8);
    __m512d a_imag_f64x8 = _mm512_unpackhi_pd(a_f64x8, a_f64x8);
    __m512d tab_f64x8 = _mm512_mul_pd(a_imag_f64x8, b_swapped_f64x8);
    __m512d ab_f64x8 = _mm512_fmaddsub_pd(a_real_f64x8, b_f64x8, tab_f64x8);
    __m512d ab_swapped_f64x8 = _mm512_permute_pd(ab_f64x8, 0x55);
    __m512d taa_f64x8 = _mm512_mul_pd(alpha_imag_f64x8, ab_swapped_f64x8);
    __m512d ya_f64x8 = _mm512_fmaddsub_pd(alpha_real_f64x8, ab_f64x8, taa_f64x8);
    __m512d c_swapped_f64x8 = _mm512_permute_pd(c_f64x8, 0x55);
    __m512d tbc_f64x8 = _mm512_mul_pd(beta_imag_f64x8, c_swapped_f64x8);
    __m512d yb_f64x8 = _mm512_fmaddsub_pd(beta_real_f64x8, c_f64x8, tbc_f64x8);
    _mm512_mask_storeu_pd(result_f64, mask_m8, _mm512_add_pd(ya_f64x8, yb_f64x8));
    result_f64 += 8;
    if (n) goto nk_each_fma_f64c_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f16_skylake(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_affine_f16_skylake_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f16_skylake(     //
    nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_f16_haswell_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f32_t zero = 0;
        if (beta_val == 0) { nk_affine_f16_skylake_(a, n, alpha, &zero, result); }
        else { nk_affine_f16_skylake_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case: compute in f32 for precision (f16 products overflow at 127x127=16129)
    __m512 alpha_f32x16 = _mm512_set1_ps(alpha_val);
    __m512 beta_f32x16 = _mm512_set1_ps(beta_val);
    __m512 a_f32x16, b_f32x16;
nk_each_blend_f16_skylake_cycle:
    if (n < 16) {
        __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, n);
        a_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, a));
        b_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, b));
        __m512 a_scaled_f32x16 = _mm512_mul_ps(a_f32x16, alpha_f32x16);
        __m512 result_f32x16 = _mm512_fmadd_ps(b_f32x16, beta_f32x16, a_scaled_f32x16);
        _mm256_mask_storeu_epi16(result, mask_m16, _mm512_cvtps_ph(result_f32x16, _MM_FROUND_TO_NEAREST_INT));
        n = 0;
    }
    else {
        a_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)a));
        b_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)b));
        __m512 a_scaled_f32x16 = _mm512_mul_ps(a_f32x16, alpha_f32x16);
        __m512 result_f32x16 = _mm512_fmadd_ps(b_f32x16, beta_f32x16, a_scaled_f32x16);
        _mm256_storeu_si256((__m256i *)result, _mm512_cvtps_ph(result_f32x16, _MM_FROUND_TO_NEAREST_INT));
        a += 16, b += 16, result += 16, n -= 16;
    }
    if (n) goto nk_each_blend_f16_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f16_skylake(                          //
    nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    // Compute in f32 for precision (f16 products overflow at 127x127=16129)
    __m512 alpha_f32x16 = _mm512_set1_ps(*alpha);
    __m512 beta_f32x16 = _mm512_set1_ps(*beta);
    __m512 a_f32x16, b_f32x16, c_f32x16;
nk_each_fma_f16_skylake_cycle:
    if (n < 16) {
        __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, n);
        a_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, a));
        b_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, b));
        c_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, c));
        __m512 ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
        __m512 ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
        __m512 result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
        _mm256_mask_storeu_epi16(result, mask_m16, _mm512_cvtps_ph(result_f32x16, _MM_FROUND_TO_NEAREST_INT));
        n = 0;
    }
    else {
        a_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)a));
        b_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)b));
        c_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)c));
        __m512 ab_f32x16 = _mm512_mul_ps(a_f32x16, b_f32x16);
        __m512 ab_scaled_f32x16 = _mm512_mul_ps(ab_f32x16, alpha_f32x16);
        __m512 result_f32x16 = _mm512_fmadd_ps(c_f32x16, beta_f32x16, ab_scaled_f32x16);
        _mm256_storeu_si256((__m256i *)result, _mm512_cvtps_ph(result_f32x16, _MM_FROUND_TO_NEAREST_INT));
        a += 16, b += 16, c += 16, result += 16, n -= 16;
    }
    if (n) goto nk_each_fma_f16_skylake_cycle;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_f32_skylake(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gate_row = (nk_f32_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t *y_row = (nk_f32_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 16 <= columns; col += 16) {
            __m512 const up_f32x16 = up_row ? _mm512_loadu_ps(up_row + col) : _mm512_set1_ps(1.0f);
            __m512 result_f32x16 = nk_swiglu_scaled_f32x16_skylake_(_mm512_loadu_ps(gate_row + col), gate_scale,
                                                                    up_f32x16, output_scale);
            _mm512_storeu_ps(y_row + col, result_f32x16);
        }
        if (col < columns) {
            __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(columns - col));
            __m512 const up_f32x16 = up_row ? _mm512_maskz_loadu_ps(mask_m16, up_row + col) : _mm512_set1_ps(1.0f);
            __m512 result_f32x16 = nk_swiglu_scaled_f32x16_skylake_(_mm512_maskz_loadu_ps(mask_m16, gate_row + col),
                                                                    gate_scale, up_f32x16, output_scale);
            _mm512_mask_storeu_ps(y_row + col, mask_m16, result_f32x16);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_f16_skylake(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f16_t const *gate_row = (nk_f16_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f16_t *y_row = (nk_f16_t *)((unsigned char *)y + row * y_stride);
        for (nk_size_t col = 0; col < columns; col += 16) {
            nk_size_t const remaining = columns - col;
            __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(remaining < 16 ? remaining : 16));
            __m512 gate_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, gate_row + col));
            __m512 const up_f32x16 = up_row ? _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, up_row + col))
                                            : _mm512_set1_ps(1.0f);
            __m512 result_f32x16 = nk_swiglu_scaled_f32x16_skylake_(gate_f32x16, gate_scale, up_f32x16, output_scale);
            _mm256_mask_storeu_epi16((void *)(y_row + col), mask_m16,
                                     _mm512_cvtps_ph(result_f32x16, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_bf16_skylake(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_bf16_t *y_row = (nk_bf16_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 16 <= columns; col += 16) {
            nk_b512_vec_t gate_vec;
            nk_load_bf16x16_to_f32x16_skylake_(gate_row + col, &gate_vec);
            nk_b512_vec_t up_vec;
            up_vec.zmm_ps = _mm512_set1_ps(1.0f);
            if (up_row) nk_load_bf16x16_to_f32x16_skylake_(up_row + col, &up_vec);
            __m512 result_f32x16 = nk_swiglu_scaled_f32x16_skylake_(gate_vec.zmm_ps, gate_scale, up_vec.zmm_ps,
                                                                    output_scale);
            _mm256_storeu_si256((__m256i *)(y_row + col), nk_f32x16_to_bf16x16_skylake_(result_f32x16));
        }
        if (col < columns) {
            nk_size_t remaining = columns - col;
            __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
            nk_b512_vec_t gate_vec;
            nk_partial_load_bf16x16_to_f32x16_skylake_(gate_row + col, &gate_vec, remaining);
            nk_b512_vec_t up_vec;
            up_vec.zmm_ps = _mm512_set1_ps(1.0f);
            if (up_row) nk_partial_load_bf16x16_to_f32x16_skylake_(up_row + col, &up_vec, remaining);
            __m512 result_f32x16 = nk_swiglu_scaled_f32x16_skylake_(gate_vec.zmm_ps, gate_scale, up_vec.zmm_ps,
                                                                    output_scale);
            _mm256_mask_storeu_epi16((void *)(y_row + col), mask_m16, nk_f32x16_to_bf16x16_skylake_(result_f32x16));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_e4m3_skylake(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_e4m3_t const *gate_row = (nk_e4m3_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_e4m3_t const *up_row = up ? (nk_e4m3_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_e4m3_t *y_row = (nk_e4m3_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 16 <= columns; col += 16) {
            nk_b512_vec_t gate_vec;
            nk_load_e4m3x16_to_f32x16_skylake_(gate_row + col, &gate_vec);
            nk_b512_vec_t up_vec;
            up_vec.zmm_ps = _mm512_set1_ps(1.0f);
            if (up_row) nk_load_e4m3x16_to_f32x16_skylake_(up_row + col, &up_vec);
            __m512 result_f32x16 = nk_swiglu_scaled_f32x16_skylake_(gate_vec.zmm_ps, gate_scale, up_vec.zmm_ps,
                                                                    output_scale);
            _mm_storeu_si128((__m128i *)(y_row + col), nk_f32x16_to_e4m3x16_skylake_(result_f32x16));
        }
        if (col < columns) {
            nk_size_t remaining = columns - col;
            __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
            nk_b512_vec_t gate_vec;
            nk_partial_load_e4m3x16_to_f32x16_skylake_(gate_row + col, &gate_vec, remaining);
            nk_b512_vec_t up_vec;
            up_vec.zmm_ps = _mm512_set1_ps(1.0f);
            if (up_row) nk_partial_load_e4m3x16_to_f32x16_skylake_(up_row + col, &up_vec, remaining);
            __m512 result_f32x16 = nk_swiglu_scaled_f32x16_skylake_(gate_vec.zmm_ps, gate_scale, up_vec.zmm_ps,
                                                                    output_scale);
            _mm_mask_storeu_epi8((void *)(y_row + col), mask_m16, nk_f32x16_to_e4m3x16_skylake_(result_f32x16));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f32_skylake(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *x_row = (nk_f32_t const *)((unsigned char const *)x + r * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *group_input = x_row + group * columns;
            nk_f32_t *group_output = y_row + group * columns;
            nk_f64_t sum, sumsq;
            nk_reduce_moments_chunked_f32_skylake_(group_input, columns, sizeof(nk_f32_t), &sum, &sumsq);
            nk_f32_t prescale, inv_rms;
            nk_each_prescale_f32_serial_(nk_rsqrt_f64_serial_(sumsq / (nk_f64_t)columns + epsilon), &prescale,
                                         &inv_rms);
            __m512 prescale_f32x16 = _mm512_set1_ps(prescale), gain_f32x16 = _mm512_set1_ps(inv_rms);
            nk_size_t c = 0;
            for (; c + 16 <= columns; c += 16) {
                __m512 normalized_f32x16 = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(group_input + c), prescale_f32x16), gain_f32x16);
                if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_loadu_ps(gamma + c));
                _mm512_storeu_ps(group_output + c, normalized_f32x16);
            }
            if (c < columns) {
                __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(columns - c));
                __m512 normalized_f32x16 = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_maskz_loadu_ps(mask_m16, group_input + c), prescale_f32x16), gain_f32x16);
                if (gamma)
                    normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_maskz_loadu_ps(mask_m16, gamma + c));
                _mm512_mask_storeu_ps(group_output + c, mask_m16, normalized_f32x16);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f16_skylake(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f16_t const *x_row = (nk_f16_t const *)((unsigned char const *)x + r * x_stride);
        nk_f16_t *y_row = (nk_f16_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f16_t const *group_input = x_row + group * columns;
            nk_f16_t *group_output = y_row + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width
            for (nk_size_t start = 0; start < columns; start += 64) {
                nk_size_t const count = columns - start < 64 ? columns - start : 64;
                nk_f32_t partial_sum, partial_sumsq;
                nk_reduce_moments_contiguous_f16_skylake_(group_input + start, count, &partial_sum, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            __m512 gain_f32x16 = nk_rsqrt_f32x16_skylake_(_mm512_set1_ps(sumsq / (nk_f32_t)columns + epsilon));
            for (nk_size_t c = 0; c < columns; c += 16) {
                nk_size_t const remaining = columns - c;
                __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(remaining < 16 ? remaining : 16));
                __m512 input_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, group_input + c));
                __m512 normalized_f32x16 = _mm512_mul_ps(input_f32x16, gain_f32x16);
                if (gamma)
                    normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_maskz_loadu_ps(mask_m16, gamma + c));
                _mm256_mask_storeu_epi16(
                    (void *)(group_output + c), mask_m16,
                    _mm512_cvtps_ph(normalized_f32x16, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_skylake(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_bf16_t const *x_row = (nk_bf16_t const *)((unsigned char const *)x + r * x_stride);
        nk_bf16_t *y_row = (nk_bf16_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_bf16_t const *group_input = x_row + group * columns;
            nk_bf16_t *group_output = y_row + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width
            for (nk_size_t start = 0; start < columns; start += 64) {
                nk_size_t const count = columns - start < 64 ? columns - start : 64;
                nk_f32_t partial_sum, partial_sumsq;
                nk_reduce_moments_contiguous_bf16_skylake_(group_input + start, count, &partial_sum, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_bf16_skylake_(group_input, columns, scale);
            nk_each_rmsnorm_output_bf16_skylake_(
                group_input, group_output, columns, scale,
                nk_rsqrt_f32x16_skylake_(_mm512_set1_ps(sumsq / (nk_f32_t)columns + epsilon * scale * scale)), gamma);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_skylake(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_e4m3_t const *x_row = (nk_e4m3_t const *)((unsigned char const *)x + r * x_stride);
        nk_e4m3_t *y_row = (nk_e4m3_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_e4m3_t const *group_input = x_row + group * columns;
            nk_e4m3_t *group_output = y_row + group * columns;
            nk_f32_t sum, sumsq;
            nk_reduce_moments_chunked_e4m3_skylake_(group_input, columns, sizeof(nk_e4m3_t), &sum, &sumsq);
            nk_each_rmsnorm_output_e4m3_skylake_(
                group_input, group_output, columns,
                nk_rsqrt_f32x16_skylake_(_mm512_set1_ps(sumsq / (nk_f32_t)columns + epsilon)), gamma);
        }
    }
    return nk_success_k;
}

/** Sums the squares of @p count F32 values, each multiplied by @p scale first, in F32 FMA lanes. */
NUMKONG_INLINE nk_f32_t nk_each_sumsq_f32_skylake_(nk_f32_t const *data, nk_size_t count, nk_f32_t scale) {
    __m512 sum_f32x16 = _mm512_setzero_ps();

    for (nk_size_t i = 0; i < count; i += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(count - i < 16 ? count - i : 16));
        __m512 const data_f32x16 = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask_m16, data + i), _mm512_set1_ps(scale));
        sum_f32x16 = _mm512_fmadd_ps(data_f32x16, data_f32x16, sum_f32x16);
    }
    return nk_reduce_add_f32x16_skylake_(sum_f32x16);
}

/** Sums the squares of @p count F64 values, each multiplied by @p scale first, in F64 FMA lanes. */
NUMKONG_INLINE nk_f64_t nk_each_sumsq_f64_skylake_(nk_f64_t const *data, nk_size_t count, nk_f64_t scale) {
    __m512d sum_f64x8 = _mm512_setzero_pd();

    for (nk_size_t i = 0; i < count; i += 8) {
        __mmask8 const mask_m8 = (__mmask8)_bzhi_u32(0xFFu, (unsigned)(count - i < 8 ? count - i : 8));
        __m512d const data_f64x8 = _mm512_mul_pd(_mm512_maskz_loadu_pd(mask_m8, data + i), _mm512_set1_pd(scale));
        sum_f64x8 = _mm512_fmadd_pd(data_f64x8, data_f64x8, sum_f64x8);
    }
    return nk_reduce_add_f64x8_skylake_(sum_f64x8);
}

NUMKONG_API nk_status_t nk_each_rmscast_bf16_skylake(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *x_row = (nk_f32_t const *)((unsigned char const *)x + r * x_stride);
        nk_bf16_t *y_row = (nk_bf16_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *group_input = x_row + group * columns;
            nk_bf16_t *group_output = y_row + group * columns;
            nk_f32_t sumsq = nk_each_sumsq_f32_skylake_(group_input, columns, 1);
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_f32_skylake_(group_input, columns, scale);
            __m512 gain_f32x16 = nk_rsqrt_f32x16_skylake_(
                _mm512_set1_ps(sumsq / (nk_f32_t)columns + epsilon * scale * scale));
            nk_size_t c = 0;
            for (; c + 16 <= columns; c += 16) {
                __m512 normalized_f32x16 = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(group_input + c), _mm512_set1_ps(scale)), gain_f32x16);
                if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_loadu_ps(gamma + c));
                _mm256_storeu_si256((__m256i *)(group_output + c), nk_f32x16_to_bf16x16_skylake_(normalized_f32x16));
            }
            if (c < columns) {
                __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(columns - c));
                __m512 normalized_f32x16 = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_maskz_loadu_ps(mask_m16, group_input + c), _mm512_set1_ps(scale)),
                    gain_f32x16);
                if (gamma)
                    normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_maskz_loadu_ps(mask_m16, gamma + c));
                _mm256_mask_storeu_epi16((void *)(group_output + c), mask_m16,
                                         nk_f32x16_to_bf16x16_skylake_(normalized_f32x16));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_e4m3_skylake(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *x_row = (nk_f32_t const *)((unsigned char const *)x + r * x_stride);
        nk_e4m3_t *y_row = (nk_e4m3_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *group_input = x_row + group * columns;
            nk_e4m3_t *group_output = y_row + group * columns;
            nk_f32_t sumsq = nk_each_sumsq_f32_skylake_(group_input, columns, 1);
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_f32_skylake_(group_input, columns, scale);
            __m512 gain_f32x16 = nk_rsqrt_f32x16_skylake_(
                _mm512_set1_ps(sumsq / (nk_f32_t)columns + epsilon * scale * scale));
            nk_size_t c = 0;
            for (; c + 16 <= columns; c += 16) {
                __m512 normalized_f32x16 = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(group_input + c), _mm512_set1_ps(scale)), gain_f32x16);
                if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_loadu_ps(gamma + c));
                _mm_storeu_si128((__m128i *)(group_output + c), nk_f32x16_to_e4m3x16_skylake_(normalized_f32x16));
            }
            if (c < columns) {
                __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(columns - c));
                __m512 normalized_f32x16 = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_maskz_loadu_ps(mask_m16, group_input + c), _mm512_set1_ps(scale)),
                    gain_f32x16);
                if (gamma)
                    normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_maskz_loadu_ps(mask_m16, gamma + c));
                _mm_mask_storeu_epi8((void *)(group_output + c), mask_m16,
                                     nk_f32x16_to_e4m3x16_skylake_(normalized_f32x16));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f32_skylake(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f64_t const *x_row = (nk_f64_t const *)((unsigned char const *)x + r * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f64_t const *group_input = x_row + group * columns;
            nk_f32_t *group_output = y_row + group * columns;
            nk_f64_t sumsq = nk_each_sumsq_f64_skylake_(group_input, columns, 1);
            nk_f64_t const scale = nk_each_rms_scale_f64_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_f64_skylake_(group_input, columns, scale);
            __m512d inverse_rms_f64x8 = _mm512_set1_pd(
                nk_rsqrt_f64_serial_(sumsq / (nk_f64_t)columns + epsilon * scale * scale));
            nk_size_t c = 0;
            for (; c + 8 <= columns; c += 8) {
                __m512d normalized_f64x8 = _mm512_mul_pd(
                    _mm512_mul_pd(_mm512_loadu_pd(group_input + c), _mm512_set1_pd(scale)), inverse_rms_f64x8);
                if (gamma)
                    normalized_f64x8 = _mm512_mul_pd(normalized_f64x8, _mm512_cvtps_pd(_mm256_loadu_ps(gamma + c)));
                _mm256_storeu_ps(group_output + c, _mm512_cvtpd_ps(normalized_f64x8));
            }
            if (c < columns) {
                __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFFu, (unsigned)(columns - c));
                __m512d normalized_f64x8 = _mm512_mul_pd(
                    _mm512_mul_pd(_mm512_maskz_loadu_pd(mask_m8, group_input + c), _mm512_set1_pd(scale)),
                    inverse_rms_f64x8);
                if (gamma)
                    normalized_f64x8 = _mm512_mul_pd(normalized_f64x8,
                                                     _mm512_cvtps_pd(_mm256_maskz_loadu_ps(mask_m8, gamma + c)));
                _mm256_mask_storeu_ps(group_output + c, mask_m8, _mm512_cvtpd_ps(normalized_f64x8));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_skylake(
    nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 const gate_scale_f32x16 = _mm512_set1_ps(gate_scale), output_scale_f32x16 = _mm512_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gate_row = (nk_f32_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 16) {
            nk_size_t const tail = columns - column;
            __m512 gate_gradient_f32x16, up_gradient_f32x16;
            nk_each_swiglu_gradients_f32x16_skylake_(
                nk_each_load_f32x16_skylake_(gate_row + column, tail),
                up_row ? nk_each_load_f32x16_skylake_(up_row + column, tail) : _mm512_set1_ps(1.0f),
                nk_each_load_f32x16_skylake_(y_gradient_row + column, tail), gate_scale_f32x16, output_scale_f32x16,
                &gate_gradient_f32x16, &up_gradient_f32x16);
            nk_each_store_f32x16_skylake_(gate_gradient_row + column, gate_gradient_f32x16, tail);
            if (up_gradient_row) nk_each_store_f32x16_skylake_(up_gradient_row + column, up_gradient_f32x16, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_skylake(
    nk_f16_t const *gate, nk_f16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 const gate_scale_f32x16 = _mm512_set1_ps(gate_scale), output_scale_f32x16 = _mm512_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f16_t const *gate_row = (nk_f16_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 16) {
            nk_size_t const tail = columns - column;
            __m512 gate_gradient_f32x16, up_gradient_f32x16;
            nk_each_swiglu_gradients_f32x16_skylake_(
                nk_each_load_f16x16_to_f32x16_skylake_(gate_row + column, tail),
                up_row ? nk_each_load_f16x16_to_f32x16_skylake_(up_row + column, tail) : _mm512_set1_ps(1.0f),
                nk_each_load_f32x16_skylake_(y_gradient_row + column, tail), gate_scale_f32x16, output_scale_f32x16,
                &gate_gradient_f32x16, &up_gradient_f32x16);
            nk_each_store_f32x16_skylake_(gate_gradient_row + column, gate_gradient_f32x16, tail);
            if (up_gradient_row) nk_each_store_f32x16_skylake_(up_gradient_row + column, up_gradient_f32x16, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_skylake(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 const gate_scale_f32x16 = _mm512_set1_ps(gate_scale), output_scale_f32x16 = _mm512_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 16) {
            nk_size_t const tail = columns - column;
            __m512 gate_gradient_f32x16, up_gradient_f32x16;
            nk_each_swiglu_gradients_f32x16_skylake_(
                nk_each_load_bf16x16_to_f32x16_skylake_(gate_row + column, tail),
                up_row ? nk_each_load_bf16x16_to_f32x16_skylake_(up_row + column, tail) : _mm512_set1_ps(1.0f),
                nk_each_load_f32x16_skylake_(y_gradient_row + column, tail), gate_scale_f32x16, output_scale_f32x16,
                &gate_gradient_f32x16, &up_gradient_f32x16);
            nk_each_store_f32x16_skylake_(gate_gradient_row + column, gate_gradient_f32x16, tail);
            if (up_gradient_row) nk_each_store_f32x16_skylake_(up_gradient_row + column, up_gradient_f32x16, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_skylake(nk_f32_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 16)
        nk_each_store_f32x16_skylake_(gamma_gradient + column, _mm512_setzero_ps(), columns - column);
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
        nk_each_rmsnorm_gradients_block_f32_skylake_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                     gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_skylake_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_skylake(nk_f16_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 16)
        nk_each_store_f32x16_skylake_(gamma_gradient + column, _mm512_setzero_ps(), columns - column);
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
        nk_each_rmsnorm_gradients_block_f16_skylake_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                     gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_skylake_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_skylake(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                               nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                               nk_f32_t *gamma_gradient, nk_size_t rows,
                                                               nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                               nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                               nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 16)
        nk_each_store_f32x16_skylake_(gamma_gradient + column, _mm512_setzero_ps(), columns - column);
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
        nk_each_rmsnorm_gradients_block_bf16_skylake_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                      gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_skylake_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_f32_skylake(nk_f32_t const *logits, nk_u32_t const *targets,
                                                         nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                         nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                         nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                         nk_f32_t gradient_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 const log2e_f32x16 = _mm512_set1_ps(NUMKONG_F32_LOG2E_);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *logits_row = (nk_f32_t const *)((nk_byte_t const *)logits + row * logits_stride);
        __m512 maximum_f32x16 = _mm512_set1_ps(-NUMKONG_F32_INF), sum_f32x16 = _mm512_setzero_ps();
        __mmask16 unordered_m16 = 0;
        for (nk_size_t start = 0; start < classes; start += 256)
            nk_each_crossentropy_chunk_f32_skylake_(logits_row + start, classes - start < 256 ? classes - start : 256,
                                                    &maximum_f32x16, &sum_f32x16, &unordered_m16);
        // Max instructions here drop NaNs, so the lanes that met one poison the row instead
        nk_f32_t const maximum = unordered_m16 ? NUMKONG_F32_INF - NUMKONG_F32_INF
                                               : nk_reduce_max_f32x16_skylake_(maximum_f32x16);
        __m512 const largest_f32x16 = _mm512_set1_ps(maximum == -NUMKONG_F32_INF ? 0 : maximum);
        sum_f32x16 = _mm512_mul_ps(sum_f32x16, nk_exp2_f32x16_skylake_(_mm512_mul_ps(
                                                   _mm512_sub_ps(maximum_f32x16, largest_f32x16), log2e_f32x16)));
        nk_u32_t const target = targets[row];
        nk_f32_t target_logit = 0, loss, row_log_sum_exp, shift, scale;
        if (target < classes) target_logit = logits_row[target];
        nk_f32_t const sum = nk_reduce_add_f32x16_skylake_(sum_f32x16);
        nk_each_crossentropy_finish_serial_(maximum, sum, target_logit, target, classes, gradient_scale, &loss,
                                            &row_log_sum_exp, &shift, &scale);
        if (losses) losses[row] = loss;
        if (log_sum_exp) log_sum_exp[row] = row_log_sum_exp;
        if (!logits_gradient) continue;
        nk_f32_t *gradient_row = (nk_f32_t *)((nk_byte_t *)logits_gradient + row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column < classes; column += 16)
                nk_each_store_f32x16_skylake_(gradient_row + column, _mm512_setzero_ps(), classes - column);
            continue;
        }
        if (nk_f32_is_finite_serial_(maximum) &&
            (gradient_scale == NUMKONG_F32_INF || gradient_scale == -NUMKONG_F32_INF)) {
            __mmask16 present_m16 = 0;
            for (nk_size_t column = 0; column < classes; column += 16) {
                nk_size_t const count = classes - column;
                __mmask16 const others_m16 = nk_each_lanes_b32x16_skylake_(count) &
                                             (__mmask16) ~(target - column < 16 ? 1u << (target - column) : 0u);
                nk_each_store_f32x16_skylake_(gradient_row + column,
                                              nk_each_crossentropy_saturate_f32x16_skylake_(
                                                  nk_each_load_f32x16_skylake_(logits_row + column, count), others_m16,
                                                  gradient_scale, &present_m16),
                                              count);
            }
            gradient_row[target] = present_m16 ? -gradient_scale : 0.0f * gradient_scale;
            continue;
        }
        __m512 const shift_f32x16 = _mm512_set1_ps(shift);
        nk_i32_t scale_exponent;
        nk_f32_t scale_mantissa = nk_split_f32_serial_(scale, &scale_exponent);
        // A subnormal scale lost digits dividing, so the gradient scale's split divides instead
        int const subnormal = nk_f32_is_finite_serial_(maximum) && gradient_scale != 0 && scale > -0x1p-126f &&
                              scale < 0x1p-126f;
        if (subnormal) scale_mantissa = nk_split_f32_serial_(gradient_scale, &scale_exponent) / sum;
        nk_f32_t const lowest = subnormal ? NUMKONG_F32_INF : -126.0f;
        __m512 const scale_mantissa_f32x16 = _mm512_set1_ps(scale_mantissa);
        __m512 const scale_exponent_f32x16 = _mm512_set1_ps((nk_f32_t)scale_exponent);
        __m512 weights_f32x16 = _mm512_setzero_ps(), lifted_f32x16 = _mm512_setzero_ps();
        nk_size_t column = 0;
        for (; column + 16 <= classes; column += 16) {
            __m512 const power_f32x16 = _mm512_mul_ps(
                _mm512_sub_ps(nk_each_load_f32x16_skylake_(logits_row + column, 16), shift_f32x16), log2e_f32x16);
            __mmask16 const others_m16 = target - column < 16 ? (__mmask16) ~(1u << (target - column)) : 0xFFFF;
            nk_each_store_f32x16_skylake_(gradient_row + column,
                                          nk_each_crossentropy_gradient_f32x16_skylake_(
                                              power_f32x16, others_m16, scale, lowest, scale_mantissa_f32x16,
                                              scale_exponent_f32x16, &weights_f32x16, &lifted_f32x16),
                                          16);
        }
        if (column < classes) {
            nk_size_t const tail = classes - column;
            // Lanes past the row take zero powers, so no scale meets the ∞ their zeros give
            __m512 const power_f32x16 = _mm512_maskz_mul_ps(
                nk_each_lanes_b32x16_skylake_(tail),
                _mm512_sub_ps(nk_each_load_f32x16_skylake_(logits_row + column, tail), shift_f32x16), log2e_f32x16);
            __mmask16 others_m16 = nk_each_lanes_b32x16_skylake_(tail);
            if (target - column < 16) others_m16 &= (__mmask16) ~(1u << (target - column));
            nk_each_store_f32x16_skylake_(gradient_row + column,
                                          nk_each_crossentropy_gradient_f32x16_skylake_(
                                              power_f32x16, others_m16, scale, lowest, scale_mantissa_f32x16,
                                              scale_exponent_f32x16, &weights_f32x16, &lifted_f32x16),
                                          tail);
        }
        nk_f32_t const others = nk_reduce_add_f32x16_skylake_(weights_f32x16);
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
                      (nk_scale_f32_serial_(others, 149) + nk_reduce_add_f32x16_skylake_(lifted_f32x16)) *
                          scale_mantissa,
                      scale_exponent - 149);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_bf16_skylake(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                          nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                          nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                          nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                          nk_f32_t gradient_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 const log2e_f32x16 = _mm512_set1_ps(NUMKONG_F32_LOG2E_);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *logits_row = (nk_bf16_t const *)((nk_byte_t const *)logits + row * logits_stride);
        __m512 maximum_f32x16 = _mm512_set1_ps(-NUMKONG_F32_INF), sum_f32x16 = _mm512_setzero_ps();
        __mmask16 unordered_m16 = 0;
        for (nk_size_t start = 0; start < classes; start += 256)
            nk_each_crossentropy_chunk_bf16_skylake_(logits_row + start, classes - start < 256 ? classes - start : 256,
                                                     &maximum_f32x16, &sum_f32x16, &unordered_m16);
        // Max instructions here drop NaNs, so the lanes that met one poison the row instead
        nk_f32_t const maximum = unordered_m16 ? NUMKONG_F32_INF - NUMKONG_F32_INF
                                               : nk_reduce_max_f32x16_skylake_(maximum_f32x16);
        __m512 const largest_f32x16 = _mm512_set1_ps(maximum == -NUMKONG_F32_INF ? 0 : maximum);
        sum_f32x16 = _mm512_mul_ps(sum_f32x16, nk_exp2_f32x16_skylake_(_mm512_mul_ps(
                                                   _mm512_sub_ps(maximum_f32x16, largest_f32x16), log2e_f32x16)));
        nk_u32_t const target = targets[row];
        nk_f32_t target_logit = 0, loss, row_log_sum_exp, shift, scale;
        if (target < classes) nk_bf16_to_f32_serial_(logits_row + target, &target_logit);
        nk_f32_t const sum = nk_reduce_add_f32x16_skylake_(sum_f32x16);
        nk_each_crossentropy_finish_serial_(maximum, sum, target_logit, target, classes, gradient_scale, &loss,
                                            &row_log_sum_exp, &shift, &scale);
        if (losses) losses[row] = loss;
        if (log_sum_exp) log_sum_exp[row] = row_log_sum_exp;
        if (!logits_gradient) continue;
        nk_f32_t *gradient_row = (nk_f32_t *)((nk_byte_t *)logits_gradient + row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column < classes; column += 16)
                nk_each_store_f32x16_skylake_(gradient_row + column, _mm512_setzero_ps(), classes - column);
            continue;
        }
        if (nk_f32_is_finite_serial_(maximum) &&
            (gradient_scale == NUMKONG_F32_INF || gradient_scale == -NUMKONG_F32_INF)) {
            __mmask16 present_m16 = 0;
            for (nk_size_t column = 0; column < classes; column += 16) {
                nk_size_t const count = classes - column;
                __mmask16 const others_m16 = nk_each_lanes_b32x16_skylake_(count) &
                                             (__mmask16) ~(target - column < 16 ? 1u << (target - column) : 0u);
                nk_each_store_f32x16_skylake_(gradient_row + column,
                                              nk_each_crossentropy_saturate_f32x16_skylake_(
                                                  nk_each_load_bf16x16_to_f32x16_skylake_(logits_row + column, count),
                                                  others_m16, gradient_scale, &present_m16),
                                              count);
            }
            gradient_row[target] = present_m16 ? -gradient_scale : 0.0f * gradient_scale;
            continue;
        }
        __m512 const shift_f32x16 = _mm512_set1_ps(shift);
        nk_i32_t scale_exponent;
        nk_f32_t scale_mantissa = nk_split_f32_serial_(scale, &scale_exponent);
        // A subnormal scale lost digits dividing, so the gradient scale's split divides instead
        int const subnormal = nk_f32_is_finite_serial_(maximum) && gradient_scale != 0 && scale > -0x1p-126f &&
                              scale < 0x1p-126f;
        if (subnormal) scale_mantissa = nk_split_f32_serial_(gradient_scale, &scale_exponent) / sum;
        nk_f32_t const lowest = subnormal ? NUMKONG_F32_INF : -126.0f;
        __m512 const scale_mantissa_f32x16 = _mm512_set1_ps(scale_mantissa);
        __m512 const scale_exponent_f32x16 = _mm512_set1_ps((nk_f32_t)scale_exponent);
        __m512 weights_f32x16 = _mm512_setzero_ps(), lifted_f32x16 = _mm512_setzero_ps();
        nk_size_t column = 0;
        for (; column + 16 <= classes; column += 16) {
            __m512 const power_f32x16 = _mm512_mul_ps(
                _mm512_sub_ps(nk_each_load_bf16x16_to_f32x16_skylake_(logits_row + column, 16), shift_f32x16),
                log2e_f32x16);
            __mmask16 const others_m16 = target - column < 16 ? (__mmask16) ~(1u << (target - column)) : 0xFFFF;
            nk_each_store_f32x16_skylake_(gradient_row + column,
                                          nk_each_crossentropy_gradient_f32x16_skylake_(
                                              power_f32x16, others_m16, scale, lowest, scale_mantissa_f32x16,
                                              scale_exponent_f32x16, &weights_f32x16, &lifted_f32x16),
                                          16);
        }
        if (column < classes) {
            nk_size_t const tail = classes - column;
            // Lanes past the row take zero powers, so no scale meets the ∞ their zeros give
            __m512 const power_f32x16 = _mm512_maskz_mul_ps(
                nk_each_lanes_b32x16_skylake_(tail),
                _mm512_sub_ps(nk_each_load_bf16x16_to_f32x16_skylake_(logits_row + column, tail), shift_f32x16),
                log2e_f32x16);
            __mmask16 others_m16 = nk_each_lanes_b32x16_skylake_(tail);
            if (target - column < 16) others_m16 &= (__mmask16) ~(1u << (target - column));
            nk_each_store_f32x16_skylake_(gradient_row + column,
                                          nk_each_crossentropy_gradient_f32x16_skylake_(
                                              power_f32x16, others_m16, scale, lowest, scale_mantissa_f32x16,
                                              scale_exponent_f32x16, &weights_f32x16, &lifted_f32x16),
                                          tail);
        }
        nk_f32_t const others = nk_reduce_add_f32x16_skylake_(weights_f32x16);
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
                      (nk_scale_f32_serial_(others, 149) + nk_reduce_add_f32x16_skylake_(lifted_f32x16)) *
                          scale_mantissa,
                      scale_exponent - 149);
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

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
#endif // NUMKONG_EACH_SKYLAKE_H
