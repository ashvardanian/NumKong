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

#include "numkong/types.h"
#include "numkong/cast/skylake.h"    // `nk_e4m3x16_to_f32x16_skylake_`
#include "numkong/each/haswell.h"    // `nk_add_f16_haswell_`
#include "numkong/reduce/skylake.h"  // `nk_reduce_moments_chunked_f32_skylake_`
#include "numkong/spatial/skylake.h" // `nk_rsqrt_f32x16_skylake_`
#include "numkong/scalar/serial.h"   // `nk_f32_exp2_serial_`
#include "numkong/each/serial.h"     // `nk_each_prescale_f32_serial_`, `nk_each_inverse_rms_f64_serial_`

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

/**
 *  @brief Vectorized <tt>2^x</tt> (Skylake AVX-512), as @c nk_f32_exp2_serial_ on [−125, 127], ±∞ and NaN.
 *
 *  Other finite inputs clamp into that range. Infinite and NaN inputs keep IEEE results through one
 *  select at the end: −∞ gives 0, while +∞ and NaN pass through unchanged.
 */
NUMKONG_INLINE __m512 nk_exp2_f32x16_skylake_(__m512 input_f32x16) {
    __m512 const x_f32x16 = _mm512_max_ps(_mm512_min_ps(input_f32x16, _mm512_set1_ps(127.0f)), _mm512_set1_ps(-125.0f));
    __m512 n_f32x16 = _mm512_roundscale_ps(x_f32x16, _MM_FROUND_TO_NEAREST_INT);
    __m512 r_f32x16 = _mm512_sub_ps(x_f32x16, n_f32x16);
    __m512 p_f32x16 = _mm512_set1_ps(1.52527338e-5f);
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(1.54035304e-4f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(1.33335581e-3f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(9.61812910e-3f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(5.55041087e-2f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(2.40226507e-1f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(6.93147181e-1f));
    p_f32x16 = _mm512_fmadd_ps(p_f32x16, r_f32x16, _mm512_set1_ps(1.0f));
    __m512i n_i32x16 = _mm512_cvtps_epi32(n_f32x16);
    n_i32x16 = _mm512_slli_epi32(_mm512_add_epi32(n_i32x16, _mm512_set1_epi32(127)), 23);
    __mmask16 const finite_m16 = _mm512_cmp_ps_mask(_mm512_abs_ps(input_f32x16), _mm512_set1_ps(NUMKONG_F32_INF),
                                                    _CMP_LT_OQ);
    __m512 const edge_f32x16 = _mm512_maskz_mov_ps(
        _mm512_cmp_ps_mask(input_f32x16, _mm512_set1_ps(-NUMKONG_F32_INF), _CMP_NEQ_UQ), input_f32x16);
    return _mm512_mask_mov_ps(edge_f32x16, finite_m16, _mm512_mul_ps(p_f32x16, _mm512_castsi512_ps(n_i32x16)));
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

/** Vectorized SiLU on Skylake AVX-512, x / (1 + 2⁻ᵗ) for t = x × log₂e, as @c nk_f32_silu_serial_:
 *  x × 2ᵗ⁺⁶⁴ × 2⁻⁶⁴ below t = −125, where 2⁻ᵗ leaves the exponential's range, and −0 below −160. */
NUMKONG_INLINE __m512 nk_silu_f32x16_skylake_(__m512 x_f32x16) {
    __m512 const exponent_f32x16 = _mm512_mul_ps(x_f32x16, _mm512_set1_ps(NUMKONG_F32_LOG2E_));
    __m512 const power_f32x16 = nk_exp2_f32x16_skylake_(_mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_castps_si512(exponent_f32x16), _mm512_set1_epi32((int)0x80000000u))));
    __m512 const silu_f32x16 = _mm512_div_ps(x_f32x16, _mm512_add_ps(_mm512_set1_ps(1.0f), power_f32x16));
    __mmask16 const small_m16 = _mm512_cmp_ps_mask(exponent_f32x16, _mm512_set1_ps(-125.0f), _CMP_LT_OQ);
    if (!small_m16) return silu_f32x16;
    __m512 const tiny_f32x16 = _mm512_mul_ps(
        _mm512_mul_ps(x_f32x16, nk_exp2_f32x16_skylake_(_mm512_add_ps(exponent_f32x16, _mm512_set1_ps(64.0f)))),
        _mm512_set1_ps(0x1p-64f));
    __mmask16 const dead_m16 = _mm512_cmp_ps_mask(exponent_f32x16, _mm512_set1_ps(-160.0f), _CMP_LT_OQ);
    return _mm512_mask_mov_ps(silu_f32x16, small_m16, _mm512_mask_mov_ps(tiny_f32x16, dead_m16, _mm512_set1_ps(-0.0f)));
}

/** Writes the gained values of one BF16 group, the second RMSNorm pass shared with Genoa. */
NUMKONG_INLINE void nk_each_rmsnorm_output_bf16_skylake_(nk_bf16_t const *input, nk_bf16_t *output, nk_size_t columns,
                                                         __m512 gain_f32x16, nk_f32_t const *gamma) {
    nk_size_t c = 0;
    for (; c + 16 <= columns; c += 16) {
        nk_b512_vec_t input_vec;
        nk_load_bf16x16_to_f32x16_skylake_(input + c, &input_vec);
        __m512 normalized_f32x16 = _mm512_mul_ps(input_vec.zmm_ps, gain_f32x16);
        if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_loadu_ps(gamma + c));
        _mm256_storeu_si256((__m256i *)(output + c), nk_f32x16_to_bf16x16_skylake_(normalized_f32x16));
    }
    if (c == columns) return;
    nk_size_t const remaining = columns - c;
    __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
    nk_b512_vec_t input_vec;
    nk_partial_load_bf16x16_to_f32x16_skylake_(input + c, &input_vec, remaining);
    __m512 normalized_f32x16 = _mm512_mul_ps(input_vec.zmm_ps, gain_f32x16);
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

#if NUMKONG_TARGET_SKYLAKE

NUMKONG_API nk_status_t nk_each_sum_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_f64_skylake_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64_skylake(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_f64_skylake_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64_skylake(     //
    nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_f32_skylake_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32_skylake(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_f32_skylake_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32_skylake(     //
    nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_bf16_skylake_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_bf16_skylake(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_bf16_skylake_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_bf16_skylake(      //
    nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_f16_skylake_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f16_skylake(     //
    nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);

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
    nk_assert_(stream == NUMKONG_NULL);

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
    nk_assert_(stream == NUMKONG_NULL);
    __m512 gate_scale_f32x16 = _mm512_set1_ps(gate_scale);
    __m512 output_scale_f32x16 = _mm512_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gate_row = (nk_f32_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t *y_row = (nk_f32_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 16 <= columns; col += 16) {
            __m512 result_f32x16 = nk_silu_f32x16_skylake_(
                _mm512_mul_ps(_mm512_loadu_ps(gate_row + col), gate_scale_f32x16));
            if (up_row) result_f32x16 = _mm512_mul_ps(result_f32x16, _mm512_loadu_ps(up_row + col));
            result_f32x16 = _mm512_mul_ps(result_f32x16, output_scale_f32x16);
            _mm512_storeu_ps(y_row + col, result_f32x16);
        }
        if (col < columns) {
            __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(columns - col));
            __m512 result_f32x16 = nk_silu_f32x16_skylake_(
                _mm512_mul_ps(_mm512_maskz_loadu_ps(mask_m16, gate_row + col), gate_scale_f32x16));
            if (up_row) result_f32x16 = _mm512_mul_ps(result_f32x16, _mm512_maskz_loadu_ps(mask_m16, up_row + col));
            result_f32x16 = _mm512_mul_ps(result_f32x16, output_scale_f32x16);
            _mm512_mask_storeu_ps(y_row + col, mask_m16, result_f32x16);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_f16_skylake(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m512 gate_scale_f32x16 = _mm512_set1_ps(gate_scale);
    __m512 output_scale_f32x16 = _mm512_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f16_t const *gate_row = (nk_f16_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f16_t *y_row = (nk_f16_t *)((unsigned char *)y + row * y_stride);
        for (nk_size_t col = 0; col < columns; col += 16) {
            nk_size_t const remaining = columns - col;
            __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(remaining < 16 ? remaining : 16));
            __m512 gate_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, gate_row + col));
            __m512 result_f32x16 = nk_silu_f32x16_skylake_(_mm512_mul_ps(gate_f32x16, gate_scale_f32x16));
            if (up_row)
                result_f32x16 = _mm512_mul_ps(result_f32x16,
                                              _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, up_row + col)));
            result_f32x16 = _mm512_mul_ps(result_f32x16, output_scale_f32x16);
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
    nk_assert_(stream == NUMKONG_NULL);
    __m512 gate_scale_f32x16 = _mm512_set1_ps(gate_scale);
    __m512 output_scale_f32x16 = _mm512_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_bf16_t *y_row = (nk_bf16_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 16 <= columns; col += 16) {
            nk_b512_vec_t gate_vec;
            nk_load_bf16x16_to_f32x16_skylake_(gate_row + col, &gate_vec);
            __m512 result_f32x16 = nk_silu_f32x16_skylake_(_mm512_mul_ps(gate_vec.zmm_ps, gate_scale_f32x16));
            if (up_row) {
                nk_b512_vec_t up_vec;
                nk_load_bf16x16_to_f32x16_skylake_(up_row + col, &up_vec);
                result_f32x16 = _mm512_mul_ps(result_f32x16, up_vec.zmm_ps);
            }
            result_f32x16 = _mm512_mul_ps(result_f32x16, output_scale_f32x16);
            _mm256_storeu_si256((__m256i *)(y_row + col), nk_f32x16_to_bf16x16_skylake_(result_f32x16));
        }
        if (col < columns) {
            nk_size_t remaining = columns - col;
            __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
            nk_b512_vec_t gate_vec;
            nk_partial_load_bf16x16_to_f32x16_skylake_(gate_row + col, &gate_vec, remaining);
            __m512 result_f32x16 = nk_silu_f32x16_skylake_(_mm512_mul_ps(gate_vec.zmm_ps, gate_scale_f32x16));
            if (up_row) {
                nk_b512_vec_t up_vec;
                nk_partial_load_bf16x16_to_f32x16_skylake_(up_row + col, &up_vec, remaining);
                result_f32x16 = _mm512_mul_ps(result_f32x16, up_vec.zmm_ps);
            }
            result_f32x16 = _mm512_mul_ps(result_f32x16, output_scale_f32x16);
            _mm256_mask_storeu_epi16((void *)(y_row + col), mask_m16, nk_f32x16_to_bf16x16_skylake_(result_f32x16));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_e4m3_skylake(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m512 gate_scale_f32x16 = _mm512_set1_ps(gate_scale);
    __m512 output_scale_f32x16 = _mm512_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_e4m3_t const *gate_row = (nk_e4m3_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_e4m3_t const *up_row = up ? (nk_e4m3_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_e4m3_t *y_row = (nk_e4m3_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 16 <= columns; col += 16) {
            nk_b512_vec_t gate_vec;
            nk_load_e4m3x16_to_f32x16_skylake_(gate_row + col, &gate_vec);
            __m512 result_f32x16 = nk_silu_f32x16_skylake_(_mm512_mul_ps(gate_vec.zmm_ps, gate_scale_f32x16));
            if (up_row) {
                nk_b512_vec_t up_vec;
                nk_load_e4m3x16_to_f32x16_skylake_(up_row + col, &up_vec);
                result_f32x16 = _mm512_mul_ps(result_f32x16, up_vec.zmm_ps);
            }
            result_f32x16 = _mm512_mul_ps(result_f32x16, output_scale_f32x16);
            _mm_storeu_si128((__m128i *)(y_row + col), nk_f32x16_to_e4m3x16_skylake_(result_f32x16));
        }
        if (col < columns) {
            nk_size_t remaining = columns - col;
            __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
            nk_b512_vec_t gate_vec;
            nk_partial_load_e4m3x16_to_f32x16_skylake_(gate_row + col, &gate_vec, remaining);
            __m512 result_f32x16 = nk_silu_f32x16_skylake_(_mm512_mul_ps(gate_vec.zmm_ps, gate_scale_f32x16));
            if (up_row) {
                nk_b512_vec_t up_vec;
                nk_partial_load_e4m3x16_to_f32x16_skylake_(up_row + col, &up_vec, remaining);
                result_f32x16 = _mm512_mul_ps(result_f32x16, up_vec.zmm_ps);
            }
            result_f32x16 = _mm512_mul_ps(result_f32x16, output_scale_f32x16);
            _mm_mask_storeu_epi8((void *)(y_row + col), mask_m16, nk_f32x16_to_e4m3x16_skylake_(result_f32x16));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f32_skylake(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
    nk_assert_(stream == NUMKONG_NULL);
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
                nk_reduce_moments_chunked_bf16_skylake_(group_input + start, count, sizeof(nk_bf16_t), &partial_sum,
                                                        &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_each_rmsnorm_output_bf16_skylake_(
                group_input, group_output, columns,
                nk_rsqrt_f32x16_skylake_(_mm512_set1_ps(sumsq / (nk_f32_t)columns + epsilon)), gamma);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_skylake(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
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

/** Sums the squares of @p count F32 values in F32 FMA lanes. */
NUMKONG_INLINE nk_f32_t nk_each_sumsq_f32_skylake_(nk_f32_t const *data, nk_size_t count) {
    __m512 sum_f32x16 = _mm512_setzero_ps();
    for (nk_size_t i = 0; i < count; i += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(count - i < 16 ? count - i : 16));
        __m512 const data_f32x16 = _mm512_maskz_loadu_ps(mask_m16, data + i);
        sum_f32x16 = _mm512_fmadd_ps(data_f32x16, data_f32x16, sum_f32x16);
    }
    return nk_reduce_add_f32x16_skylake_(sum_f32x16);
}

/** Sums the squares of @p count F64 values in F64 FMA lanes. */
NUMKONG_INLINE nk_f64_t nk_each_sumsq_f64_skylake_(nk_f64_t const *data, nk_size_t count) {
    __m512d sum_f64x8 = _mm512_setzero_pd();
    for (nk_size_t i = 0; i < count; i += 8) {
        __mmask8 const mask_m8 = (__mmask8)_bzhi_u32(0xFFu, (unsigned)(count - i < 8 ? count - i : 8));
        __m512d const data_f64x8 = _mm512_maskz_loadu_pd(mask_m8, data + i);
        sum_f64x8 = _mm512_fmadd_pd(data_f64x8, data_f64x8, sum_f64x8);
    }
    return nk_reduce_add_f64x8_skylake_(sum_f64x8);
}

NUMKONG_API nk_status_t nk_each_rmscast_bf16_skylake(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *x_row = (nk_f32_t const *)((unsigned char const *)x + r * x_stride);
        nk_bf16_t *y_row = (nk_bf16_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *group_input = x_row + group * columns;
            nk_bf16_t *group_output = y_row + group * columns;
            nk_f32_t const sumsq = nk_each_sumsq_f32_skylake_(group_input, columns);
            __m512 gain_f32x16 = nk_rsqrt_f32x16_skylake_(_mm512_set1_ps(sumsq / (nk_f32_t)columns + epsilon));
            nk_size_t c = 0;
            for (; c + 16 <= columns; c += 16) {
                __m512 normalized_f32x16 = _mm512_mul_ps(_mm512_loadu_ps(group_input + c), gain_f32x16);
                if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_loadu_ps(gamma + c));
                _mm256_storeu_si256((__m256i *)(group_output + c), nk_f32x16_to_bf16x16_skylake_(normalized_f32x16));
            }
            if (c < columns) {
                __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(columns - c));
                __m512 normalized_f32x16 = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask_m16, group_input + c), gain_f32x16);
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
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *x_row = (nk_f32_t const *)((unsigned char const *)x + r * x_stride);
        nk_e4m3_t *y_row = (nk_e4m3_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *group_input = x_row + group * columns;
            nk_e4m3_t *group_output = y_row + group * columns;
            nk_f32_t const sumsq = nk_each_sumsq_f32_skylake_(group_input, columns);
            __m512 gain_f32x16 = nk_rsqrt_f32x16_skylake_(_mm512_set1_ps(sumsq / (nk_f32_t)columns + epsilon));
            nk_size_t c = 0;
            for (; c + 16 <= columns; c += 16) {
                __m512 normalized_f32x16 = _mm512_mul_ps(_mm512_loadu_ps(group_input + c), gain_f32x16);
                if (gamma) normalized_f32x16 = _mm512_mul_ps(normalized_f32x16, _mm512_loadu_ps(gamma + c));
                _mm_storeu_si128((__m128i *)(group_output + c), nk_f32x16_to_e4m3x16_skylake_(normalized_f32x16));
            }
            if (c < columns) {
                __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(columns - c));
                __m512 normalized_f32x16 = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask_m16, group_input + c), gain_f32x16);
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
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f64_t const *x_row = (nk_f64_t const *)((unsigned char const *)x + r * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f64_t const *group_input = x_row + group * columns;
            nk_f32_t *group_output = y_row + group * columns;
            nk_f64_t const sumsq = nk_each_sumsq_f64_skylake_(group_input, columns);
            __m512d inverse_rms_f64x8 = _mm512_set1_pd(
                nk_each_inverse_rms_f64_serial_(group_input, columns, sumsq, epsilon));
            nk_size_t c = 0;
            for (; c + 8 <= columns; c += 8) {
                __m512d normalized_f64x8 = _mm512_mul_pd(_mm512_loadu_pd(group_input + c), inverse_rms_f64x8);
                if (gamma)
                    normalized_f64x8 = _mm512_mul_pd(normalized_f64x8, _mm512_cvtps_pd(_mm256_loadu_ps(gamma + c)));
                _mm256_storeu_ps(group_output + c, _mm512_cvtpd_ps(normalized_f64x8));
            }
            if (c < columns) {
                __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFFu, (unsigned)(columns - c));
                __m512d normalized_f64x8 = _mm512_mul_pd(_mm512_maskz_loadu_pd(mask_m8, group_input + c),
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
