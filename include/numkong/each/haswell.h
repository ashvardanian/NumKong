/**
 *  @file include/numkong/each/haswell.h
 *  @author Ash Vardanian
 *  @date October 18, 2024
 *  @brief SIMD-accelerated elementwise arithmetic for Haswell.
 *
 *  @sa c/numkong/each.h
 *
 *  @section haswell_elementwise_instructions Key AVX2 Elementwise Instructions
 *
 *  @verbatim
 *  Intrinsic             Instruction             Haswell    Genoa
 *  _mm256_fmadd_ps       VFMADD (YMM, YMM, YMM)  5cy @ p01  4cy @ p01
 *  _mm256_add_ps         VADDPS (YMM, YMM, YMM)  3cy @ p01  3cy @ p23
 *  _mm256_mul_ps         VMULPS (YMM, YMM, YMM)  5cy @ p01  3cy @ p01
 *  _mm256_cvtepi32_ps    VCVTDQ2PS (YMM, YMM)    4cy @ p01  4cy @ p23
 *  _mm256_cvtepi8_epi32  VPMOVSXBD (YMM, XMM)    1cy @ p5   2cy @ p12
 *  @endverbatim
 *
 *  Elementwise operations — sum, scale, blend, fma — are compute-bound on FMA throughput. For
 *  mixed-precision operations, type conversion chains, e.g. i8 → i32 → f32, add ~7-10 cycles of
 *  overhead. The FMA unit handles both multiply-add fusion and standalone multiply/add operations.
 */
#ifndef NUMKONG_EACH_HASWELL_H
#define NUMKONG_EACH_HASWELL_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/types.h"
#include "numkong/cast/serial.h"    // `nk_f32_to_i8_serial_`
#include "numkong/cast/haswell.h"   // `nk_e4m3x8_to_f32x8_haswell_`
#include "numkong/reduce/haswell.h" // `nk_reduce_moments_chunked_f32_haswell_`
#include "numkong/scalar/haswell.h" // `nk_rsqrt_f32_haswell_`
#include "numkong/scalar/serial.h"  // `nk_f32_silu_serial_`
#include "numkong/each/serial.h"    // `nk_each_prescale_f32_serial_`, `nk_each_inverse_rms_f64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2")
#endif

/** Loads @p bytes of at most 16, zeros past them, for the one tail step of a kernel. */
NUMKONG_INLINE __m128i nk_each_partial_load_b128_haswell_(void const *source, nk_size_t bytes) {
    nk_b128_vec_t partial_vec;
    nk_partial_load_b8x16_haswell_(source, &partial_vec, bytes);
    return partial_vec.xmm;
}

/** Stores the first @p bytes of at most 16, for the one tail step of a kernel. */
NUMKONG_INLINE void nk_each_partial_store_b128_haswell_(void *destination, __m128i values_u8x16, nk_size_t bytes) {
    nk_b128_vec_t partial_vec;
    partial_vec.xmm = values_u8x16;
    nk_partial_store_b8x16_haswell_(&partial_vec, destination, bytes);
}

/** Loads @p bytes of at most 32, zeros past them, for the one tail step of a kernel. */
NUMKONG_INLINE __m256i nk_each_partial_load_b256_haswell_(void const *source, nk_size_t bytes) {
    nk_b256_vec_t partial_vec;
    nk_partial_load_b8x32_haswell_(source, &partial_vec, bytes);
    return partial_vec.ymm;
}

/** Stores the first @p bytes of at most 32, for the one tail step of a kernel. */
NUMKONG_INLINE void nk_each_partial_store_b256_haswell_(void *destination, __m256i values_u8x32, nk_size_t bytes) {
    nk_b256_vec_t partial_vec;
    partial_vec.ymm = values_u8x32;
    nk_partial_store_b8x32_haswell_(&partial_vec, destination, bytes);
}

/** Adds @p n F32 values of @p a and @p b elementwise. */
NUMKONG_INLINE void nk_add_f32_haswell_(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result) {
    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = _mm256_loadu_ps(a + i);
        __m256 b_f32x8 = _mm256_loadu_ps(b + i);
        __m256 result_f32x8 = _mm256_add_ps(a_f32x8, b_f32x8);
        _mm256_storeu_ps(result + i, result_f32x8);
    }

    // The tail:
    for (; i < n; ++i) result[i] = a[i] + b[i];
}

/** Computes <tt>alpha * a + beta</tt> over @p n F32 values. */
NUMKONG_INLINE void nk_affine_f32_haswell_(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                           nk_f32_t *result) {
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = _mm256_loadu_ps(a + i);
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        _mm256_storeu_ps(result + i, result_f32x8);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val;
}

/** Adds @p n F64 values of @p a and @p b elementwise. */
NUMKONG_INLINE void nk_add_f64_haswell_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result) {
    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d a_f64x4 = _mm256_loadu_pd(a + i);
        __m256d b_f64x4 = _mm256_loadu_pd(b + i);
        __m256d result_f64x4 = _mm256_add_pd(a_f64x4, b_f64x4);
        _mm256_storeu_pd(result + i, result_f64x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = a[i] + b[i];
}

/** Computes <tt>alpha * a + beta</tt> over @p n F64 values. */
NUMKONG_INLINE void nk_affine_f64_haswell_(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha, nk_f64_t const *beta,
                                           nk_f64_t *result) {
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m256d alpha_f64x4 = _mm256_set1_pd(alpha_val);
    __m256d beta_f64x4 = _mm256_set1_pd(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d a_f64x4 = _mm256_loadu_pd(a + i);
        __m256d result_f64x4 = _mm256_fmadd_pd(a_f64x4, alpha_f64x4, beta_f64x4);
        _mm256_storeu_pd(result + i, result_f64x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val;
}

/** Adds @p n F16 values of @p a and @p b elementwise, in F32. */
NUMKONG_INLINE void nk_add_f16_haswell_(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result) {
    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_f16x8 = _mm_loadu_si128((__m128i const *)(a + i));
        __m128i b_f16x8 = _mm_loadu_si128((__m128i const *)(b + i));
        __m256 a_f32x8 = _mm256_cvtph_ps(a_f16x8);
        __m256 b_f32x8 = _mm256_cvtph_ps(b_f16x8);
        __m256 result_f32x8 = _mm256_add_ps(a_f32x8, b_f32x8);
        __m128i result_f16x8 = _mm256_cvtps_ph(result_f32x8, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(result + i), result_f16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        ai = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(nk_u16_t const *)(a + i))));
        bi = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(nk_u16_t const *)(b + i))));
        nk_f32_t sum = ai + bi;
        *(nk_u16_t *)(result +
                      i) = (nk_u16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(sum), _MM_FROUND_TO_NEAREST_INT));
    }
}

/** Computes <tt>alpha * a + beta</tt> over @p n F16 values, in F32. */
NUMKONG_INLINE void nk_affine_f16_haswell_(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                           nk_f16_t *result) {
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_f16x8 = _mm_loadu_si128((__m128i const *)(a + i));
        __m256 a_f32x8 = _mm256_cvtph_ps(a_f16x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        __m128i result_f16x8 = _mm256_cvtps_ph(result_f32x8, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(result + i), result_f16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai;
        ai = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(nk_u16_t const *)(a + i))));
        nk_f32_t sum = alpha_val * ai + beta_val;
        *(nk_u16_t *)(result +
                      i) = (nk_u16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(sum), _MM_FROUND_TO_NEAREST_INT));
    }
}

/** Adds @p n BF16 values of @p a and @p b elementwise, in F32. */
NUMKONG_INLINE void nk_add_bf16_haswell_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result) {
    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_bf16x8 = _mm_loadu_si128((__m128i const *)(a + i));
        __m128i b_bf16x8 = _mm_loadu_si128((__m128i const *)(b + i));
        __m256 a_f32x8 = nk_bf16x8_to_f32x8_haswell_(a_bf16x8);
        __m256 b_f32x8 = nk_bf16x8_to_f32x8_haswell_(b_bf16x8);
        __m256 result_f32x8 = _mm256_add_ps(a_f32x8, b_f32x8);
        __m128i result_bf16x8 = nk_f32x8_to_bf16x8_haswell_(result_f32x8);
        _mm_storeu_si128((__m128i *)(result + i), result_bf16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        nk_bf16_to_f32_serial_(a + i, &ai);
        nk_bf16_to_f32_serial_(b + i, &bi);
        nk_f32_t sum = ai + bi;
        nk_f32_to_bf16_serial_(&sum, result + i);
    }
}

/** Computes <tt>alpha * a + beta</tt> over @p n BF16 values, in F32. */
NUMKONG_INLINE void nk_affine_bf16_haswell_(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                            nk_f32_t const *beta, nk_bf16_t *result) {
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_bf16x8 = _mm_loadu_si128((__m128i const *)(a + i));
        __m256 a_f32x8 = nk_bf16x8_to_f32x8_haswell_(a_bf16x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        __m128i result_bf16x8 = nk_f32x8_to_bf16x8_haswell_(result_f32x8);
        _mm_storeu_si128((__m128i *)(result + i), result_bf16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai;
        nk_bf16_to_f32_serial_(a + i, &ai);
        nk_f32_t sum = alpha_val * ai + beta_val;
        nk_f32_to_bf16_serial_(&sum, result + i);
    }
}

/** Adds @p n I8 values of @p a and @p b elementwise, saturating. */
NUMKONG_INLINE void nk_add_i8_haswell_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result) {
    // The main loop:
    nk_size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i a_i8x32 = _mm256_loadu_si256((__m256i *)(a + i));
        __m256i b_i8x32 = _mm256_loadu_si256((__m256i *)(b + i));
        __m256i result_i8x32 = _mm256_adds_epi8(a_i8x32, b_i8x32);
        _mm256_storeu_si256((__m256i *)(result + i), result_i8x32);
    }
    if (i < n) {
        nk_size_t const count = n - i;
        __m256i a_i8x32 = nk_each_partial_load_b256_haswell_(a + i, count);
        __m256i b_i8x32 = nk_each_partial_load_b256_haswell_(b + i, count);
        __m256i result_i8x32 = _mm256_adds_epi8(a_i8x32, b_i8x32);
        nk_each_partial_store_b256_haswell_(result + i, result_i8x32, count);
    }
}

/** Computes <tt>alpha * a + beta</tt> over @p n I8 values, in F32, saturating. */
NUMKONG_INLINE void nk_affine_i8_haswell_(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                          nk_i8_t *result) {
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = nk_i8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(a + i)));
        // The normal part.
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), nk_f32x8_to_i8x8_haswell_(result_f32x8));
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i];
        nk_f32_t sum = alpha_val * ai + beta_val;
        nk_f32_to_i8_serial_(&sum, result + i);
    }
}

/** Adds @p n U8 values of @p a and @p b elementwise, saturating. */
NUMKONG_INLINE void nk_add_u8_haswell_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result) {
    // The main loop:
    nk_size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i a_u8x32 = _mm256_loadu_si256((__m256i *)(a + i));
        __m256i b_u8x32 = _mm256_loadu_si256((__m256i *)(b + i));
        __m256i result_u8x32 = _mm256_adds_epu8(a_u8x32, b_u8x32);
        _mm256_storeu_si256((__m256i *)(result + i), result_u8x32);
    }
    if (i < n) {
        nk_size_t const count = n - i;
        __m256i a_u8x32 = nk_each_partial_load_b256_haswell_(a + i, count);
        __m256i b_u8x32 = nk_each_partial_load_b256_haswell_(b + i, count);
        __m256i result_u8x32 = _mm256_adds_epu8(a_u8x32, b_u8x32);
        nk_each_partial_store_b256_haswell_(result + i, result_u8x32, count);
    }
}

/** Computes <tt>alpha * a + beta</tt> over @p n U8 values, in F32, saturating. */
NUMKONG_INLINE void nk_affine_u8_haswell_(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                          nk_u8_t *result) {
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = nk_u8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(a + i)));
        // The normal part.
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), nk_f32x8_to_u8x8_haswell_(result_f32x8));
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i];
        nk_f32_t sum = alpha_val * ai + beta_val;
        nk_f32_to_u8_serial_(&sum, result + i);
    }
}

NUMKONG_INLINE __m256i _mm256_adds_epi32_haswell(__m256i a, __m256i b) {
    __m256i sum_i32x8 = _mm256_add_epi32(a, b);
    __m256i a_xor_b_i32x8 = _mm256_xor_si256(a, b);
    __m256i sum_xor_a_i32x8 = _mm256_xor_si256(sum_i32x8, a);
    // ~(a^b) & (sum^a): overflow iff same-sign inputs produce different-sign result
    __m256i overflow_i32x8 = _mm256_srai_epi32(_mm256_andnot_si256(a_xor_b_i32x8, sum_xor_a_i32x8), 31);
    // Positive overflow → INT32_MAX, negative overflow → INT32_MIN
    __m256i max_i32x8 = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i min_i32x8 = _mm256_set1_epi32((int)0x80000000);
    __m256i saturated_i32x8 = _mm256_blendv_epi8(max_i32x8, min_i32x8, _mm256_srai_epi32(a, 31));
    return _mm256_blendv_epi8(sum_i32x8, saturated_i32x8, overflow_i32x8);
}

NUMKONG_INLINE __m256i _mm256_adds_epu32_haswell(__m256i a, __m256i b) {
    __m256i sum_u32x8 = _mm256_add_epi32(a, b);
    __m256i max_u32x8 = _mm256_set1_epi32((int)0xFFFFFFFF);
    // Overflow iff sum < a (unsigned wrapping). max_epu32(sum, a) != sum means overflow.
    __m256i no_overflow_u32x8 = _mm256_cmpeq_epi32(_mm256_max_epu32(sum_u32x8, a), sum_u32x8);
    return _mm256_blendv_epi8(max_u32x8, sum_u32x8, no_overflow_u32x8);
}

NUMKONG_INLINE __m256d _mm256_cvtepu32_pd_haswell(__m128i a) {
    // TODO: Converting unsigned 32-bit integers to double-precision floats isn't trivial in AVX2.
    // Let's convert the lower 31 bits to a double-precision float.
    // And then conditionally add 2³¹ to the result if the MSB is set.
    //
    //  __m256d result = _mm256_cvtepi32_pd(_mm_and_si128(a, _mm_set1_epi32(0x7FFFFFFF)));
    //  int should_increment = (_mm_movemask_epi8(a) & 0x8888);
    //  should_increment = should_increment / 0x8888;
    //  __m256d incremented = _mm256_add_pd(result, _mm256_set1_pd(2147483648.0));
    //  result = _mm256_blend_pd(result, incremented, should_increment);
    nk_u32_t from[4];
    nk_f64_t to[4];
    _mm_storeu_si128((__m128i *)from, a);
    to[0] = (nk_f64_t)from[0];
    to[1] = (nk_f64_t)from[1];
    to[2] = (nk_f64_t)from[2];
    to[3] = (nk_f64_t)from[3];
    return _mm256_loadu_pd(to);
}

/** Rounds @p a, already clamped to [0, 2³²), to the nearest u32, ties to even. */
NUMKONG_INLINE __m128i _mm256_cvtpd_epu32_haswell(__m256d a) {
    // Adding 2⁵² leaves the rounded integer in the low mantissa bits of each lane
    __m256i shifted_i64x4 = _mm256_castpd_si256(_mm256_add_pd(a, _mm256_set1_pd(4503599627370496.0)));
    __m256i low_halves_i32x8 = _mm256_permutevar8x32_epi32(shifted_i64x4, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
    return _mm256_castsi256_si128(low_halves_i32x8);
}

/**
 *  @brief Vectorized <tt>2^x</tt> (Haswell AVX2), as @c nk_f32_exp2_serial_ on [−125, 127], ±∞ and NaN.
 *
 *  Other finite inputs clamp into that range. Infinite and NaN inputs keep IEEE results through one
 *  select at the end: −∞ gives 0, while +∞ and NaN pass through unchanged.
 */
NUMKONG_INLINE __m256 nk_exp2_f32x8_haswell_(__m256 input_f32x8) {
    __m256 const x_f32x8 = _mm256_max_ps(_mm256_min_ps(input_f32x8, _mm256_set1_ps(127.0f)), _mm256_set1_ps(-125.0f));
    __m256 n_f32x8 = _mm256_round_ps(x_f32x8, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r_f32x8 = _mm256_sub_ps(x_f32x8, n_f32x8);
    __m256 p_f32x8 = _mm256_set1_ps(1.52527338e-5f);
    p_f32x8 = _mm256_fmadd_ps(p_f32x8, r_f32x8, _mm256_set1_ps(1.54035304e-4f));
    p_f32x8 = _mm256_fmadd_ps(p_f32x8, r_f32x8, _mm256_set1_ps(1.33335581e-3f));
    p_f32x8 = _mm256_fmadd_ps(p_f32x8, r_f32x8, _mm256_set1_ps(9.61812910e-3f));
    p_f32x8 = _mm256_fmadd_ps(p_f32x8, r_f32x8, _mm256_set1_ps(5.55041087e-2f));
    p_f32x8 = _mm256_fmadd_ps(p_f32x8, r_f32x8, _mm256_set1_ps(2.40226507e-1f));
    p_f32x8 = _mm256_fmadd_ps(p_f32x8, r_f32x8, _mm256_set1_ps(6.93147181e-1f));
    p_f32x8 = _mm256_fmadd_ps(p_f32x8, r_f32x8, _mm256_set1_ps(1.0f));
    __m256i n_i32x8 = _mm256_cvtps_epi32(n_f32x8);
    n_i32x8 = _mm256_slli_epi32(_mm256_add_epi32(n_i32x8, _mm256_set1_epi32(127)), 23);
    __m256 const finite_f32x8 = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), input_f32x8),
                                              _mm256_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ);
    __m256 const edge_f32x8 = _mm256_andnot_ps(_mm256_cmp_ps(input_f32x8, _mm256_set1_ps(-NUMKONG_F32_INF), _CMP_EQ_OQ),
                                               input_f32x8);
    return _mm256_blendv_ps(edge_f32x8, _mm256_mul_ps(p_f32x8, _mm256_castsi256_ps(n_i32x8)), finite_f32x8);
}

/** I-BERT-style integer 2ᵗ without floats: takes a Q15 exponent in [−10 × 2¹⁵, 0] and returns
 *  round(2ᵗ × 255) as a U8 weight in each I32 lane, through a degree-3 Q14 polynomial and a
 *  lane-variable shift. */
NUMKONG_INLINE __m256i nk_exp2_u8_i32x8_haswell_(__m256i t_q15_i32x8) {
    __m256i const whole_i32x8 = _mm256_srai_epi32(t_q15_i32x8, 15); // floor, in [-10, 0]
    __m256i const fraction_i32x8 = _mm256_and_si256(t_q15_i32x8, _mm256_set1_epi32(0x7FFF));
    __m256i poly_i32x8 = _mm256_set1_epi32(1296); // Chebyshev-fit 2^r coefficients in Q14, degree 3
    poly_i32x8 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(fraction_i32x8, poly_i32x8), 15),
                                  _mm256_set1_epi32(3678));
    poly_i32x8 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(fraction_i32x8, poly_i32x8), 15),
                                  _mm256_set1_epi32(11410));
    poly_i32x8 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(fraction_i32x8, poly_i32x8), 15),
                                  _mm256_set1_epi32(16382));
    __m256i const scaled_i32x8 = _mm256_sub_epi32(_mm256_slli_epi32(poly_i32x8, 8), poly_i32x8); // 255 = (x<<8)-x
    __m256i const shift_i32x8 = _mm256_sub_epi32(_mm256_set1_epi32(14), whole_i32x8);
    __m256i const bias_i32x8 = _mm256_sllv_epi32(_mm256_set1_epi32(1),
                                                 _mm256_sub_epi32(_mm256_set1_epi32(13), whole_i32x8));
    return _mm256_srav_epi32(_mm256_add_epi32(scaled_i32x8, bias_i32x8), shift_i32x8);
}

/** Vectorized SiLU on Haswell AVX2, x / (1 + 2⁻ᵗ) for t = x × log₂e, as @c nk_f32_silu_serial_:
 *  x × 2ᵗ⁺⁶⁴ × 2⁻⁶⁴ below t = −125, where 2⁻ᵗ leaves the exponential's range, and −0 below −160. */
NUMKONG_INLINE __m256 nk_silu_f32x8_haswell_(__m256 x_f32x8) {
    __m256 const exponent_f32x8 = _mm256_mul_ps(x_f32x8, _mm256_set1_ps(NUMKONG_F32_LOG2E_));
    __m256 const power_f32x8 = nk_exp2_f32x8_haswell_(_mm256_xor_ps(exponent_f32x8, _mm256_set1_ps(-0.0f)));
    __m256 const silu_f32x8 = _mm256_div_ps(x_f32x8, _mm256_add_ps(_mm256_set1_ps(1.0f), power_f32x8));
    __m256 const small_f32x8 = _mm256_cmp_ps(exponent_f32x8, _mm256_set1_ps(-125.0f), _CMP_LT_OQ);
    if (!_mm256_movemask_ps(small_f32x8)) return silu_f32x8;
    __m256 const tiny_f32x8 = _mm256_mul_ps(
        _mm256_mul_ps(x_f32x8, nk_exp2_f32x8_haswell_(_mm256_add_ps(exponent_f32x8, _mm256_set1_ps(64.0f)))),
        _mm256_set1_ps(0x1p-64f));
    __m256 const dead_f32x8 = _mm256_cmp_ps(exponent_f32x8, _mm256_set1_ps(-160.0f), _CMP_LT_OQ);
    return _mm256_blendv_ps(silu_f32x8, _mm256_blendv_ps(tiny_f32x8, _mm256_set1_ps(-0.0f), dead_f32x8), small_f32x8);
}

#if NUMKONG_TARGET_HASWELL

NUMKONG_API nk_status_t nk_each_sum_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_f32_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32_haswell(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_f32_haswell_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32_haswell(     //
    nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_f32_haswell_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f32_t zero = 0;
        if (beta_val == 0) { nk_affine_f32_haswell_(a, n, alpha, &zero, result); }
        else { nk_affine_f32_haswell_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = _mm256_loadu_ps(a + i);
        __m256 b_f32x8 = _mm256_loadu_ps(b + i);
        __m256 a_scaled_f32x8 = _mm256_mul_ps(a_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(b_f32x8, beta_f32x8, a_scaled_f32x8);
        _mm256_storeu_ps(result + i, result_f32x8);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val * b[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_f64_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64_haswell(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_f64_haswell_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64_haswell(     //
    nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_f64_haswell_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f64_t zero = 0;
        if (beta_val == 0) { nk_affine_f64_haswell_(a, n, alpha, &zero, result); }
        else { nk_affine_f64_haswell_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m256d alpha_f64x4 = _mm256_set1_pd(alpha_val);
    __m256d beta_f64x4 = _mm256_set1_pd(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d a_f64x4 = _mm256_loadu_pd(a + i);
        __m256d b_f64x4 = _mm256_loadu_pd(b + i);
        __m256d a_scaled_f64x4 = _mm256_mul_pd(a_f64x4, alpha_f64x4);
        __m256d result_f64x4 = _mm256_fmadd_pd(b_f64x4, beta_f64x4, a_scaled_f64x4);
        _mm256_storeu_pd(result + i, result_f64x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val * b[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_f16_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f16_haswell(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_f16_haswell_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f16_haswell(     //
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
        if (beta_val == 0) { nk_affine_f16_haswell_(a, n, alpha, &zero, result); }
        else { nk_affine_f16_haswell_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_f16x8 = _mm_loadu_si128((__m128i const *)(a + i));
        __m128i b_f16x8 = _mm_loadu_si128((__m128i const *)(b + i));
        __m256 a_f32x8 = _mm256_cvtph_ps(a_f16x8);
        __m256 b_f32x8 = _mm256_cvtph_ps(b_f16x8);
        __m256 a_scaled_f32x8 = _mm256_mul_ps(a_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(b_f32x8, beta_f32x8, a_scaled_f32x8);
        __m128i result_f16x8 = _mm256_cvtps_ph(result_f32x8, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(result + i), result_f16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        ai = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(nk_u16_t const *)(a + i))));
        bi = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(nk_u16_t const *)(b + i))));
        nk_f32_t sum = alpha_val * ai + beta_val * bi;
        *(nk_u16_t *)(result +
                      i) = (nk_u16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(sum), _MM_FROUND_TO_NEAREST_INT));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_bf16_haswell(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                                 nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_bf16_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_bf16_haswell(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_bf16_haswell_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_bf16_haswell(      //
    nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_bf16_haswell_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f32_t zero = 0;
        if (beta_val == 0) { nk_affine_bf16_haswell_(a, n, alpha, &zero, result); }
        else { nk_affine_bf16_haswell_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_bf16x8 = _mm_loadu_si128((__m128i const *)(a + i));
        __m128i b_bf16x8 = _mm_loadu_si128((__m128i const *)(b + i));
        __m256 a_f32x8 = nk_bf16x8_to_f32x8_haswell_(a_bf16x8);
        __m256 b_f32x8 = nk_bf16x8_to_f32x8_haswell_(b_bf16x8);
        __m256 a_scaled_f32x8 = _mm256_mul_ps(a_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(b_f32x8, beta_f32x8, a_scaled_f32x8);
        __m128i result_bf16x8 = nk_f32x8_to_bf16x8_haswell_(result_f32x8);
        _mm_storeu_si128((__m128i *)(result + i), result_bf16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        nk_bf16_to_f32_serial_(a + i, &ai);
        nk_bf16_to_f32_serial_(b + i, &bi);
        nk_f32_t sum = alpha_val * ai + beta_val * bi;
        nk_f32_to_bf16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32_haswell(             //
    nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = _mm256_loadu_ps(a + i);
        __m256 b_f32x8 = _mm256_loadu_ps(b + i);
        __m256 c_f32x8 = _mm256_loadu_ps(c + i);
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 ab_scaled_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, ab_scaled_f32x8);
        _mm256_storeu_ps(result + i, result_f32x8);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] * b[i] + beta_val * c[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64_haswell(             //
    nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, //
    nk_size_t n, nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m256d alpha_f64x4 = _mm256_set1_pd(alpha_val);
    __m256d beta_f64x4 = _mm256_set1_pd(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d a_f64x4 = _mm256_loadu_pd(a + i);
        __m256d b_f64x4 = _mm256_loadu_pd(b + i);
        __m256d c_f64x4 = _mm256_loadu_pd(c + i);
        __m256d ab_f64x4 = _mm256_mul_pd(a_f64x4, b_f64x4);
        __m256d abc_f64x4 = _mm256_mul_pd(ab_f64x4, alpha_f64x4);
        __m256d result_f64x4 = _mm256_fmadd_pd(c_f64x4, beta_f64x4, abc_f64x4);
        _mm256_storeu_pd(result + i, result_f64x4);
    }

    // The tail:
    for (; i < n; ++i) result[i] = alpha_val * a[i] * b[i] + beta_val * c[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f16_haswell(             //
    nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_f16x8 = _mm_loadu_si128((__m128i const *)(a + i));
        __m128i b_f16x8 = _mm_loadu_si128((__m128i const *)(b + i));
        __m128i c_f16x8 = _mm_loadu_si128((__m128i const *)(c + i));
        __m256 a_f32x8 = _mm256_cvtph_ps(a_f16x8);
        __m256 b_f32x8 = _mm256_cvtph_ps(b_f16x8);
        __m256 c_f32x8 = _mm256_cvtph_ps(c_f16x8);
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 abc_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, abc_f32x8);
        __m128i result_f16x8 = _mm256_cvtps_ph(result_f32x8, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(result + i), result_f16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi, ci;
        ai = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(nk_u16_t const *)(a + i))));
        bi = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(nk_u16_t const *)(b + i))));
        ci = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(nk_u16_t const *)(c + i))));
        nk_f32_t sum = alpha_val * ai * bi + beta_val * ci;
        *(nk_u16_t *)(result +
                      i) = (nk_u16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(sum), _MM_FROUND_TO_NEAREST_INT));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_bf16_haswell(               //
    nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_bf16x8 = _mm_loadu_si128((__m128i const *)(a + i));
        __m128i b_bf16x8 = _mm_loadu_si128((__m128i const *)(b + i));
        __m128i c_bf16x8 = _mm_loadu_si128((__m128i const *)(c + i));
        __m256 a_f32x8 = nk_bf16x8_to_f32x8_haswell_(a_bf16x8);
        __m256 b_f32x8 = nk_bf16x8_to_f32x8_haswell_(b_bf16x8);
        __m256 c_f32x8 = nk_bf16x8_to_f32x8_haswell_(c_bf16x8);
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 abc_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, abc_f32x8);
        __m128i result_bf16x8 = nk_f32x8_to_bf16x8_haswell_(result_f32x8);
        _mm_storeu_si128((__m128i *)(result + i), result_bf16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi, ci;
        nk_bf16_to_f32_serial_(a + i, &ai);
        nk_bf16_to_f32_serial_(b + i, &bi);
        nk_bf16_to_f32_serial_(c + i, &ci);
        nk_f32_t sum = alpha_val * ai * bi + beta_val * ci;
        nk_f32_to_bf16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i8_haswell(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                               nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_i8_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i8_haswell(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_i8_haswell_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_i8_haswell(    //
    nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_i8_haswell_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f32_t zero = 0;
        if (beta_val == 0) { nk_affine_i8_haswell_(a, n, alpha, &zero, result); }
        else { nk_affine_i8_haswell_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = nk_i8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(a + i)));
        __m256 b_f32x8 = nk_i8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(b + i)));
        // The normal part.
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(b_f32x8, beta_f32x8, ab_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), nk_f32x8_to_i8x8_haswell_(result_f32x8));
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i], bi = b[i];
        nk_f32_t sum = alpha_val * ai + beta_val * bi;
        nk_f32_to_i8_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u8_haswell(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                               nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_add_u8_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u8_haswell(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_affine_u8_haswell_(a, n, alpha, beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_u8_haswell(    //
    nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;

    // There are several special cases we may want to implement:
    // 1. Simple addition, when both weights are equal to 1.0.
    if (alpha_val == 1 && beta_val == 1) {
        // In this case we can avoid expensive multiplications.
        nk_add_u8_haswell_(a, b, n, result);
        return nk_success_k;
    }
    // 2. Just scaling, when one of the weights is equal to zero.
    else if (alpha_val == 0 || beta_val == 0) {
        // In this case we can avoid half of the load instructions.
        nk_f32_t zero = 0;
        if (beta_val == 0) { nk_affine_u8_haswell_(a, n, alpha, &zero, result); }
        else { nk_affine_u8_haswell_(b, n, beta, &zero, result); }
        return nk_success_k;
    }

    // The general case.
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = nk_u8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(a + i)));
        __m256 b_f32x8 = nk_u8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(b + i)));
        // The normal part.
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(b_f32x8, beta_f32x8, ab_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), nk_f32x8_to_u8x8_haswell_(result_f32x8));
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i], bi = b[i];
        nk_f32_t sum = alpha_val * ai + beta_val * bi;
        nk_f32_to_u8_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i8_haswell(                        //
    nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = nk_i8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(a + i)));
        __m256 b_f32x8 = nk_i8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(b + i)));
        __m256 c_f32x8 = nk_i8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(c + i)));
        // The normal part.
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 abc_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, abc_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), nk_f32x8_to_i8x8_haswell_(result_f32x8));
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i], bi = b[i], ci = c[i];
        nk_f32_t sum = alpha_val * ai * bi + beta_val * ci;
        nk_f32_to_i8_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u8_haswell(                        //
    nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_val);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_val);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = nk_u8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(a + i)));
        __m256 b_f32x8 = nk_u8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(b + i)));
        __m256 c_f32x8 = nk_u8x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)(c + i)));
        // The normal part.
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 abc_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, abc_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), nk_f32x8_to_u8x8_haswell_(result_f32x8));
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i], bi = b[i], ci = c[i];
        nk_f32_t sum = alpha_val * ai * bi + beta_val * ci;
        nk_f32_to_u8_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i16_haswell(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i a_vec = _mm256_loadu_si256((__m256i *)(a + i));
        __m256i b_vec = _mm256_loadu_si256((__m256i *)(b + i));
        __m256i sum_vec = _mm256_adds_epi16(a_vec, b_vec);
        _mm256_storeu_si256((__m256i *)(result + i), sum_vec);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_i64_t ai = a[i], bi = b[i];
        nk_i64_t sum = ai + bi;
        nk_i64_to_i16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i16_haswell(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_f32 = *alpha;
    nk_f32_t beta_f32 = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_f32);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_f32);
    __m256 min_f32x8 = _mm256_set1_ps(-32768.0f);
    __m256 max_f32x8 = _mm256_set1_ps(32767.0f);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i *)(a + i))));
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        __m256 ordered_f32x8 = _mm256_cmp_ps(result_f32x8, result_f32x8, _CMP_ORD_Q);
        result_f32x8 = _mm256_max_ps(result_f32x8, min_f32x8);
        result_f32x8 = _mm256_min_ps(result_f32x8, max_f32x8);
        __m256i result_i32x8 = _mm256_cvtps_epi32(_mm256_and_ps(result_f32x8, ordered_f32x8));
        // Casting down to 16-bit integers is tricky!
        __m128i result_i16x8 = _mm_packs_epi32(_mm256_castsi256_si128(result_i32x8),
                                               _mm256_extracti128_si256(result_i32x8, 1));
        _mm_storeu_si128((__m128i *)(result + i), result_i16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i];
        nk_f32_t sum = alpha_f32 * ai + beta_f32;
        nk_f32_to_i16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i16_haswell(                          //
    nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_f32 = *alpha;
    nk_f32_t beta_f32 = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_f32);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_f32);
    __m256 min_f32x8 = _mm256_set1_ps(-32768.0f);
    __m256 max_f32x8 = _mm256_set1_ps(32767.0f);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i *)(a + i))));
        __m256 b_f32x8 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i *)(b + i))));
        __m256 c_f32x8 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i *)(c + i))));
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 abc_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, abc_f32x8);
        __m256 ordered_f32x8 = _mm256_cmp_ps(result_f32x8, result_f32x8, _CMP_ORD_Q);
        result_f32x8 = _mm256_max_ps(result_f32x8, min_f32x8);
        result_f32x8 = _mm256_min_ps(result_f32x8, max_f32x8);
        __m256i result_i32x8 = _mm256_cvtps_epi32(_mm256_and_ps(result_f32x8, ordered_f32x8));
        // Casting down to 16-bit integers is tricky!
        __m128i result_i16x8 = _mm_packs_epi32(_mm256_castsi256_si128(result_i32x8),
                                               _mm256_extracti128_si256(result_i32x8, 1));
        _mm_storeu_si128((__m128i *)(result + i), result_i16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i], bi = b[i], ci = c[i];
        nk_f32_t sum = alpha_f32 * ai * bi + beta_f32 * ci;
        nk_f32_to_i16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u16_haswell(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i a_vec = _mm256_loadu_si256((__m256i *)(a + i));
        __m256i b_vec = _mm256_loadu_si256((__m256i *)(b + i));
        __m256i sum_vec = _mm256_adds_epu16(a_vec, b_vec);
        _mm256_storeu_si256((__m256i *)(result + i), sum_vec);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_u64_t ai = a[i], bi = b[i];
        nk_u64_t sum = ai + bi;
        nk_u64_to_u16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u16_haswell(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_f32 = *alpha;
    nk_f32_t beta_f32 = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_f32);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_f32);
    __m256 min_f32x8 = _mm256_setzero_ps();
    __m256 max_f32x8 = _mm256_set1_ps(65535.0f);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((__m128i *)(a + i))));
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        result_f32x8 = _mm256_max_ps(result_f32x8, min_f32x8);
        result_f32x8 = _mm256_min_ps(result_f32x8, max_f32x8);
        __m256i result_i32x8 = _mm256_cvtps_epi32(result_f32x8);
        // Casting down to 16-bit integers is tricky!
        __m128i result_u16x8 = _mm_packus_epi32(_mm256_castsi256_si128(result_i32x8),
                                                _mm256_extracti128_si256(result_i32x8, 1));
        _mm_storeu_si128((__m128i *)(result + i), result_u16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i];
        nk_f32_t sum = alpha_f32 * ai + beta_f32;
        nk_f32_to_u16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u16_haswell(                          //
    nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n, //
    nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t alpha_f32 = *alpha;
    nk_f32_t beta_f32 = *beta;
    __m256 alpha_f32x8 = _mm256_set1_ps(alpha_f32);
    __m256 beta_f32x8 = _mm256_set1_ps(beta_f32);
    __m256 min_f32x8 = _mm256_setzero_ps();
    __m256 max_f32x8 = _mm256_set1_ps(65535.0f);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a_f32x8 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((__m128i *)(a + i))));
        __m256 b_f32x8 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((__m128i *)(b + i))));
        __m256 c_f32x8 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((__m128i *)(c + i))));
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 abc_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, abc_f32x8);
        result_f32x8 = _mm256_max_ps(result_f32x8, min_f32x8);
        result_f32x8 = _mm256_min_ps(result_f32x8, max_f32x8);
        __m256i result_i32x8 = _mm256_cvtps_epi32(result_f32x8);
        // Casting down to 16-bit integers is tricky!
        __m128i result_u16x8 = _mm_packus_epi32(_mm256_castsi256_si128(result_i32x8),
                                                _mm256_extracti128_si256(result_i32x8, 1));
        _mm_storeu_si128((__m128i *)(result + i), result_u16x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai = a[i], bi = b[i], ci = c[i];
        nk_f32_t sum = alpha_f32 * ai * bi + beta_f32 * ci;
        nk_f32_to_u16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i32_haswell(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i a_vec = _mm256_loadu_si256((__m256i *)(a + i));
        __m256i b_vec = _mm256_loadu_si256((__m256i *)(b + i));
        __m256i sum_vec = _mm256_adds_epi32_haswell(a_vec, b_vec);
        _mm256_storeu_si256((__m256i *)(result + i), sum_vec);
    }
    if (i < n) {
        nk_size_t const count = n - i;
        __m256i a_vec = nk_each_partial_load_b256_haswell_(a + i, count * sizeof(nk_i32_t));
        __m256i b_vec = nk_each_partial_load_b256_haswell_(b + i, count * sizeof(nk_i32_t));
        __m256i sum_vec = _mm256_adds_epi32_haswell(a_vec, b_vec);
        nk_each_partial_store_b256_haswell_(result + i, sum_vec, count * sizeof(nk_i32_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_i32_haswell(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m256d alpha_f64x4 = _mm256_set1_pd(alpha_val);
    __m256d beta_f64x4 = _mm256_set1_pd(beta_val);
    __m256d min_f64x4 = _mm256_set1_pd(-2147483648.0);
    __m256d max_f64x4 = _mm256_set1_pd(2147483647.0);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d a_f64x4 = _mm256_cvtepi32_pd(_mm_loadu_si128((__m128i *)(a + i)));
        __m256d result_f64x4 = _mm256_fmadd_pd(a_f64x4, alpha_f64x4, beta_f64x4);
        // Clip to the largest values representable by 32-bit integers, zeroing NaNs.
        __m256d ordered_f64x4 = _mm256_cmp_pd(result_f64x4, result_f64x4, _CMP_ORD_Q);
        result_f64x4 = _mm256_max_pd(result_f64x4, min_f64x4);
        result_f64x4 = _mm256_min_pd(result_f64x4, max_f64x4);
        __m128i result_i32x4 = _mm256_cvtpd_epi32(_mm256_and_pd(result_f64x4, ordered_f64x4));
        _mm_storeu_si128((__m128i *)(result + i), result_i32x4);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t ai = a[i];
        nk_f64_t sum = alpha_val * ai + beta_val;
        nk_f64_to_i32_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i32_haswell(                          //
    nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m256d alpha_f64x4 = _mm256_set1_pd(alpha_val);
    __m256d beta_f64x4 = _mm256_set1_pd(beta_val);
    __m256d min_f64x4 = _mm256_set1_pd(-2147483648.0);
    __m256d max_f64x4 = _mm256_set1_pd(2147483647.0);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d a_f64x4 = _mm256_cvtepi32_pd(_mm_loadu_si128((__m128i *)(a + i)));
        __m256d b_f64x4 = _mm256_cvtepi32_pd(_mm_loadu_si128((__m128i *)(b + i)));
        __m256d c_f64x4 = _mm256_cvtepi32_pd(_mm_loadu_si128((__m128i *)(c + i)));
        __m256d ab_f64x4 = _mm256_mul_pd(a_f64x4, b_f64x4);
        __m256d ab_scaled_f64x4 = _mm256_mul_pd(ab_f64x4, alpha_f64x4);
        __m256d result_f64x4 = _mm256_fmadd_pd(c_f64x4, beta_f64x4, ab_scaled_f64x4);
        // Clip to the largest values representable by 32-bit integers, zeroing NaNs.
        __m256d ordered_f64x4 = _mm256_cmp_pd(result_f64x4, result_f64x4, _CMP_ORD_Q);
        result_f64x4 = _mm256_max_pd(result_f64x4, min_f64x4);
        result_f64x4 = _mm256_min_pd(result_f64x4, max_f64x4);
        __m128i result_i32x4 = _mm256_cvtpd_epi32(_mm256_and_pd(result_f64x4, ordered_f64x4));
        _mm_storeu_si128((__m128i *)(result + i), result_i32x4);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t ai = a[i], bi = b[i], ci = c[i];
        nk_f64_t sum = alpha_val * ai * bi + beta_val * ci;
        nk_f64_to_i32_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u32_haswell(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                                nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // The main loop:
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i a_vec = _mm256_loadu_si256((__m256i *)(a + i));
        __m256i b_vec = _mm256_loadu_si256((__m256i *)(b + i));
        __m256i sum_vec = _mm256_adds_epu32_haswell(a_vec, b_vec);
        _mm256_storeu_si256((__m256i *)(result + i), sum_vec);
    }
    if (i < n) {
        nk_size_t const count = n - i;
        __m256i a_vec = nk_each_partial_load_b256_haswell_(a + i, count * sizeof(nk_u32_t));
        __m256i b_vec = nk_each_partial_load_b256_haswell_(b + i, count * sizeof(nk_u32_t));
        __m256i sum_vec = _mm256_adds_epu32_haswell(a_vec, b_vec);
        nk_each_partial_store_b256_haswell_(result + i, sum_vec, count * sizeof(nk_u32_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_u32_haswell(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m256d alpha_f64x4 = _mm256_set1_pd(alpha_val);
    __m256d beta_f64x4 = _mm256_set1_pd(beta_val);
    __m256d min_f64x4 = _mm256_set1_pd(0);
    __m256d max_f64x4 = _mm256_set1_pd(4294967295.0);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d a_f64x4 = _mm256_cvtepu32_pd_haswell(_mm_loadu_si128((__m128i *)(a + i)));
        __m256d result_f64x4 = _mm256_fmadd_pd(a_f64x4, alpha_f64x4, beta_f64x4);
        // Clip to the largest values representable by 32-bit integers.
        result_f64x4 = _mm256_max_pd(result_f64x4, min_f64x4);
        result_f64x4 = _mm256_min_pd(result_f64x4, max_f64x4);
        __m128i result_u32x4 = _mm256_cvtpd_epu32_haswell(result_f64x4);
        _mm_storeu_si128((__m128i *)(result + i), result_u32x4);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t ai = a[i];
        nk_f64_t sum = alpha_val * ai + beta_val;
        nk_f64_to_u32_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u32_haswell(                          //
    nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n, //
    nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t alpha_val = *alpha;
    nk_f64_t beta_val = *beta;
    __m256d alpha_f64x4 = _mm256_set1_pd(alpha_val);
    __m256d beta_f64x4 = _mm256_set1_pd(beta_val);
    __m256d min_f64x4 = _mm256_set1_pd(0);
    __m256d max_f64x4 = _mm256_set1_pd(4294967295.0);

    // The main loop:
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d a_f64x4 = _mm256_cvtepu32_pd_haswell(_mm_loadu_si128((__m128i *)(a + i)));
        __m256d b_f64x4 = _mm256_cvtepu32_pd_haswell(_mm_loadu_si128((__m128i *)(b + i)));
        __m256d c_f64x4 = _mm256_cvtepu32_pd_haswell(_mm_loadu_si128((__m128i *)(c + i)));
        __m256d ab_f64x4 = _mm256_mul_pd(a_f64x4, b_f64x4);
        __m256d ab_scaled_f64x4 = _mm256_mul_pd(ab_f64x4, alpha_f64x4);
        __m256d result_f64x4 = _mm256_fmadd_pd(c_f64x4, beta_f64x4, ab_scaled_f64x4);
        // Clip to the largest values representable by 32-bit integers.
        result_f64x4 = _mm256_max_pd(result_f64x4, min_f64x4);
        result_f64x4 = _mm256_min_pd(result_f64x4, max_f64x4);
        __m128i result_u32x4 = _mm256_cvtpd_epu32_haswell(result_f64x4);
        _mm_storeu_si128((__m128i *)(result + i), result_u32x4);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f64_t ai = a[i], bi = b[i], ci = c[i];
        nk_f64_t sum = alpha_val * ai * bi + beta_val * ci;
        nk_f64_to_u32_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                                 nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_e4m3x8 = _mm_loadl_epi64((__m128i const *)(a + i));
        __m128i b_e4m3x8 = _mm_loadl_epi64((__m128i const *)(b + i));
        __m256 a_f32x8 = nk_e4m3x8_to_f32x8_haswell_(a_e4m3x8);
        __m256 b_f32x8 = nk_e4m3x8_to_f32x8_haswell_(b_e4m3x8);
        __m256 result_f32x8 = _mm256_add_ps(a_f32x8, b_f32x8);
        __m128i result_e4m3x8 = nk_f32x8_to_e4m3x8_haswell_(result_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), result_e4m3x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        nk_e4m3_to_f32_serial_(a + i, &ai);
        nk_e4m3_to_f32_serial_(b + i, &bi);
        nk_f32_t sum = ai + bi;
        nk_f32_to_e4m3_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                                 nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_e5m2x8 = _mm_loadl_epi64((__m128i const *)(a + i));
        __m128i b_e5m2x8 = _mm_loadl_epi64((__m128i const *)(b + i));
        __m256 a_f32x8 = nk_e5m2x8_to_f32x8_haswell_(a_e5m2x8);
        __m256 b_f32x8 = nk_e5m2x8_to_f32x8_haswell_(b_e5m2x8);
        __m256 result_f32x8 = _mm256_add_ps(a_f32x8, b_f32x8);
        __m128i result_e5m2x8 = nk_f32x8_to_e5m2x8_haswell_(result_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), result_e5m2x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        nk_e5m2_to_f32_serial_(a + i, &ai);
        nk_e5m2_to_f32_serial_(b + i, &bi);
        nk_f32_t sum = ai + bi;
        nk_f32_to_e5m2_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e4m3_haswell(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 alpha_f32x8 = _mm256_set1_ps(*alpha);
    __m256 beta_f32x8 = _mm256_set1_ps(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_e4m3x8 = _mm_loadl_epi64((__m128i const *)(a + i));
        __m256 a_f32x8 = nk_e4m3x8_to_f32x8_haswell_(a_e4m3x8);
        // FP8 rounding note: FMA is acceptable here because scale computes (α × a + β),
        // a single multiply-add operation where single-rounding preserves accuracy.
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        __m128i result_e4m3x8 = nk_f32x8_to_e4m3x8_haswell_(result_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), result_e4m3x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai;
        nk_e4m3_to_f32_serial_(a + i, &ai);
        nk_f32_t scaled = *alpha * ai + *beta;
        nk_f32_to_e4m3_serial_(&scaled, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_e5m2_haswell(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 alpha_f32x8 = _mm256_set1_ps(*alpha);
    __m256 beta_f32x8 = _mm256_set1_ps(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_e5m2x8 = _mm_loadl_epi64((__m128i const *)(a + i));
        __m256 a_f32x8 = nk_e5m2x8_to_f32x8_haswell_(a_e5m2x8);
        // FP8 rounding note: FMA is acceptable here because scale computes (α × a + β),
        // a single multiply-add operation where single-rounding preserves accuracy.
        __m256 result_f32x8 = _mm256_fmadd_ps(a_f32x8, alpha_f32x8, beta_f32x8);
        __m128i result_e5m2x8 = nk_f32x8_to_e5m2x8_haswell_(result_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), result_e5m2x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai;
        nk_e5m2_to_f32_serial_(a + i, &ai);
        nk_f32_t scaled = *alpha * ai + *beta;
        nk_f32_to_e5m2_serial_(&scaled, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                   nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 alpha_f32x8 = _mm256_set1_ps(*alpha);
    __m256 beta_f32x8 = _mm256_set1_ps(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_e4m3x8 = _mm_loadl_epi64((__m128i const *)(a + i));
        __m128i b_e4m3x8 = _mm_loadl_epi64((__m128i const *)(b + i));
        __m256 a_f32x8 = nk_e4m3x8_to_f32x8_haswell_(a_e4m3x8);
        __m256 b_f32x8 = nk_e4m3x8_to_f32x8_haswell_(b_e4m3x8);
        __m256 a_scaled_f32x8 = _mm256_mul_ps(a_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(b_f32x8, beta_f32x8, a_scaled_f32x8);
        __m128i result_e4m3x8 = nk_f32x8_to_e4m3x8_haswell_(result_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), result_e4m3x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        nk_e4m3_to_f32_serial_(a + i, &ai);
        nk_e4m3_to_f32_serial_(b + i, &bi);
        nk_f32_t blended = *alpha * ai + *beta * bi;
        nk_f32_to_e4m3_serial_(&blended, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                   nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 alpha_f32x8 = _mm256_set1_ps(*alpha);
    __m256 beta_f32x8 = _mm256_set1_ps(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_e5m2x8 = _mm_loadl_epi64((__m128i const *)(a + i));
        __m128i b_e5m2x8 = _mm_loadl_epi64((__m128i const *)(b + i));
        __m256 a_f32x8 = nk_e5m2x8_to_f32x8_haswell_(a_e5m2x8);
        __m256 b_f32x8 = nk_e5m2x8_to_f32x8_haswell_(b_e5m2x8);
        __m256 a_scaled_f32x8 = _mm256_mul_ps(a_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(b_f32x8, beta_f32x8, a_scaled_f32x8);
        __m128i result_e5m2x8 = nk_f32x8_to_e5m2x8_haswell_(result_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), result_e5m2x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        nk_e5m2_to_f32_serial_(a + i, &ai);
        nk_e5m2_to_f32_serial_(b + i, &bi);
        nk_f32_t blended = *alpha * ai + *beta * bi;
        nk_f32_to_e5m2_serial_(&blended, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e4m3_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 alpha_f32x8 = _mm256_set1_ps(*alpha);
    __m256 beta_f32x8 = _mm256_set1_ps(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_e4m3x8 = _mm_loadl_epi64((__m128i const *)(a + i));
        __m128i b_e4m3x8 = _mm_loadl_epi64((__m128i const *)(b + i));
        __m128i c_e4m3x8 = _mm_loadl_epi64((__m128i const *)(c + i));
        __m256 a_f32x8 = nk_e4m3x8_to_f32x8_haswell_(a_e4m3x8);
        __m256 b_f32x8 = nk_e4m3x8_to_f32x8_haswell_(b_e4m3x8);
        __m256 c_f32x8 = nk_e4m3x8_to_f32x8_haswell_(c_e4m3x8);
        // FP8 rounding note: Hybrid approach - use separate MUL for (a × b) and (α × a × b) to
        // preserve intermediate rounding, then FMA for final addition since it matches scalar
        // semantics of (α × a × b + β × c) when the multiply term is already computed.
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 ab_scaled_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, ab_scaled_f32x8);
        __m128i result_e4m3x8 = nk_f32x8_to_e4m3x8_haswell_(result_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), result_e4m3x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi, ci;
        nk_e4m3_to_f32_serial_(a + i, &ai);
        nk_e4m3_to_f32_serial_(b + i, &bi);
        nk_e4m3_to_f32_serial_(c + i, &ci);
        nk_f32_t fma = *alpha * ai * bi + *beta * ci;
        nk_f32_to_e4m3_serial_(&fma, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e5m2_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 alpha_f32x8 = _mm256_set1_ps(*alpha);
    __m256 beta_f32x8 = _mm256_set1_ps(*beta);
    nk_size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i a_e5m2x8 = _mm_loadl_epi64((__m128i const *)(a + i));
        __m128i b_e5m2x8 = _mm_loadl_epi64((__m128i const *)(b + i));
        __m128i c_e5m2x8 = _mm_loadl_epi64((__m128i const *)(c + i));
        __m256 a_f32x8 = nk_e5m2x8_to_f32x8_haswell_(a_e5m2x8);
        __m256 b_f32x8 = nk_e5m2x8_to_f32x8_haswell_(b_e5m2x8);
        __m256 c_f32x8 = nk_e5m2x8_to_f32x8_haswell_(c_e5m2x8);
        // FP8 rounding note: Hybrid approach - use separate MUL for (a × b) and (α × a × b) to
        // preserve intermediate rounding, then FMA for final addition since it matches scalar
        // semantics of (α × a × b + β × c) when the multiply term is already computed.
        __m256 ab_f32x8 = _mm256_mul_ps(a_f32x8, b_f32x8);
        __m256 ab_scaled_f32x8 = _mm256_mul_ps(ab_f32x8, alpha_f32x8);
        __m256 result_f32x8 = _mm256_fmadd_ps(c_f32x8, beta_f32x8, ab_scaled_f32x8);
        __m128i result_e5m2x8 = nk_f32x8_to_e5m2x8_haswell_(result_f32x8);
        _mm_storel_epi64((__m128i *)(result + i), result_e5m2x8);
    }

    // The tail:
    for (; i < n; ++i) {
        nk_f32_t ai, bi, ci;
        nk_e5m2_to_f32_serial_(a + i, &ai);
        nk_e5m2_to_f32_serial_(b + i, &bi);
        nk_e5m2_to_f32_serial_(c + i, &ci);
        nk_f32_t fma = *alpha * ai * bi + *beta * ci;
        nk_f32_to_e5m2_serial_(&fma, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32c_haswell(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                   nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    __m256 alpha_real_f32x8 = _mm256_set1_ps(alpha->real);
    __m256 alpha_imag_f32x8 = _mm256_set1_ps(alpha->imag);
    __m256 beta_f32x8 = _mm256_setr_ps(beta->real, beta->imag, beta->real, beta->imag, beta->real, beta->imag,
                                       beta->real, beta->imag);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256 a_f32x8 = _mm256_loadu_ps(a_f32 + 2 * i);
        __m256 a_swapped_f32x8 = _mm256_permute_ps(a_f32x8, 0xB1);
        __m256 temp_f32x8 = _mm256_mul_ps(alpha_imag_f32x8, a_swapped_f32x8);
        __m256 y_f32x8 = _mm256_fmaddsub_ps(alpha_real_f32x8, a_f32x8, temp_f32x8);
        y_f32x8 = _mm256_add_ps(y_f32x8, beta_f32x8);
        _mm256_storeu_ps(result_f32 + 2 * i, y_f32x8);
    }
    for (; i < n; i++) {
        nk_f32_t a_real = a[i].real, a_imag = a[i].imag;
        result[i].real = alpha->real * a_real - alpha->imag * a_imag + beta->real;
        result[i].imag = alpha->real * a_imag + alpha->imag * a_real + beta->imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64c_haswell(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                   nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    __m256d alpha_real_f64x4 = _mm256_set1_pd(alpha->real);
    __m256d alpha_imag_f64x4 = _mm256_set1_pd(alpha->imag);
    __m256d beta_f64x4 = _mm256_setr_pd(beta->real, beta->imag, beta->real, beta->imag);
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        __m256d a_f64x4 = _mm256_loadu_pd(a_f64 + 2 * i);
        __m256d a_swapped_f64x4 = _mm256_permute_pd(a_f64x4, 0x5);
        __m256d temp_f64x4 = _mm256_mul_pd(alpha_imag_f64x4, a_swapped_f64x4);
        __m256d y_f64x4 = _mm256_fmaddsub_pd(alpha_real_f64x4, a_f64x4, temp_f64x4);
        y_f64x4 = _mm256_add_pd(y_f64x4, beta_f64x4);
        _mm256_storeu_pd(result_f64 + 2 * i, y_f64x4);
    }
    for (; i < n; i++) {
        nk_f64_t a_real = a[i].real, a_imag = a[i].imag;
        result[i].real = alpha->real * a_real - alpha->imag * a_imag + beta->real;
        result[i].imag = alpha->real * a_imag + alpha->imag * a_real + beta->imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32c_haswell(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                   nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                   nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t const *b_f32 = (nk_f32_t const *)b;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    __m256 alpha_real_f32x8 = _mm256_set1_ps(alpha->real);
    __m256 alpha_imag_f32x8 = _mm256_set1_ps(alpha->imag);
    __m256 beta_real_f32x8 = _mm256_set1_ps(beta->real);
    __m256 beta_imag_f32x8 = _mm256_set1_ps(beta->imag);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256 a_f32x8 = _mm256_loadu_ps(a_f32 + 2 * i);
        __m256 b_f32x8 = _mm256_loadu_ps(b_f32 + 2 * i);
        __m256 a_swapped_f32x8 = _mm256_permute_ps(a_f32x8, 0xB1);
        __m256 ta_f32x8 = _mm256_mul_ps(alpha_imag_f32x8, a_swapped_f32x8);
        __m256 ya_f32x8 = _mm256_fmaddsub_ps(alpha_real_f32x8, a_f32x8, ta_f32x8);
        __m256 b_swapped_f32x8 = _mm256_permute_ps(b_f32x8, 0xB1);
        __m256 tb_f32x8 = _mm256_mul_ps(beta_imag_f32x8, b_swapped_f32x8);
        __m256 yb_f32x8 = _mm256_fmaddsub_ps(beta_real_f32x8, b_f32x8, tb_f32x8);
        _mm256_storeu_ps(result_f32 + 2 * i, _mm256_add_ps(ya_f32x8, yb_f32x8));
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

NUMKONG_API nk_status_t nk_each_blend_f64c_haswell(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                   nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                   nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t const *b_f64 = (nk_f64_t const *)b;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    __m256d alpha_real_f64x4 = _mm256_set1_pd(alpha->real);
    __m256d alpha_imag_f64x4 = _mm256_set1_pd(alpha->imag);
    __m256d beta_real_f64x4 = _mm256_set1_pd(beta->real);
    __m256d beta_imag_f64x4 = _mm256_set1_pd(beta->imag);
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        __m256d a_f64x4 = _mm256_loadu_pd(a_f64 + 2 * i);
        __m256d b_f64x4 = _mm256_loadu_pd(b_f64 + 2 * i);
        __m256d a_swapped_f64x4 = _mm256_permute_pd(a_f64x4, 0x5);
        __m256d ta_f64x4 = _mm256_mul_pd(alpha_imag_f64x4, a_swapped_f64x4);
        __m256d ya_f64x4 = _mm256_fmaddsub_pd(alpha_real_f64x4, a_f64x4, ta_f64x4);
        __m256d b_swapped_f64x4 = _mm256_permute_pd(b_f64x4, 0x5);
        __m256d tb_f64x4 = _mm256_mul_pd(beta_imag_f64x4, b_swapped_f64x4);
        __m256d yb_f64x4 = _mm256_fmaddsub_pd(beta_real_f64x4, b_f64x4, tb_f64x4);
        _mm256_storeu_pd(result_f64 + 2 * i, _mm256_add_pd(ya_f64x4, yb_f64x4));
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

NUMKONG_API nk_status_t nk_each_fma_f32c_haswell(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c,
                                                 nk_size_t n, nk_f32c_t const *alpha, nk_f32c_t const *beta,
                                                 nk_f32c_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t const *a_f32 = (nk_f32_t const *)a;
    nk_f32_t const *b_f32 = (nk_f32_t const *)b;
    nk_f32_t const *c_f32 = (nk_f32_t const *)c;
    nk_f32_t *result_f32 = (nk_f32_t *)result;
    __m256 alpha_real_f32x8 = _mm256_set1_ps(alpha->real);
    __m256 alpha_imag_f32x8 = _mm256_set1_ps(alpha->imag);
    __m256 beta_real_f32x8 = _mm256_set1_ps(beta->real);
    __m256 beta_imag_f32x8 = _mm256_set1_ps(beta->imag);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256 a_f32x8 = _mm256_loadu_ps(a_f32 + 2 * i);
        __m256 b_f32x8 = _mm256_loadu_ps(b_f32 + 2 * i);
        __m256 c_f32x8 = _mm256_loadu_ps(c_f32 + 2 * i);
        __m256 b_swapped_f32x8 = _mm256_permute_ps(b_f32x8, 0xB1);
        __m256 a_real_f32x8 = _mm256_moveldup_ps(a_f32x8);
        __m256 a_imag_f32x8 = _mm256_movehdup_ps(a_f32x8);
        __m256 tab_f32x8 = _mm256_mul_ps(a_imag_f32x8, b_swapped_f32x8);
        __m256 ab_f32x8 = _mm256_fmaddsub_ps(a_real_f32x8, b_f32x8, tab_f32x8);
        __m256 ab_swapped_f32x8 = _mm256_permute_ps(ab_f32x8, 0xB1);
        __m256 taa_f32x8 = _mm256_mul_ps(alpha_imag_f32x8, ab_swapped_f32x8);
        __m256 ya_f32x8 = _mm256_fmaddsub_ps(alpha_real_f32x8, ab_f32x8, taa_f32x8);
        __m256 c_swapped_f32x8 = _mm256_permute_ps(c_f32x8, 0xB1);
        __m256 tbc_f32x8 = _mm256_mul_ps(beta_imag_f32x8, c_swapped_f32x8);
        __m256 yb_f32x8 = _mm256_fmaddsub_ps(beta_real_f32x8, c_f32x8, tbc_f32x8);
        _mm256_storeu_ps(result_f32 + 2 * i, _mm256_add_ps(ya_f32x8, yb_f32x8));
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

NUMKONG_API nk_status_t nk_each_fma_f64c_haswell(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c,
                                                 nk_size_t n, nk_f64c_t const *alpha, nk_f64c_t const *beta,
                                                 nk_f64c_t *result, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t const *a_f64 = (nk_f64_t const *)a;
    nk_f64_t const *b_f64 = (nk_f64_t const *)b;
    nk_f64_t const *c_f64 = (nk_f64_t const *)c;
    nk_f64_t *result_f64 = (nk_f64_t *)result;
    __m256d alpha_real_f64x4 = _mm256_set1_pd(alpha->real);
    __m256d alpha_imag_f64x4 = _mm256_set1_pd(alpha->imag);
    __m256d beta_real_f64x4 = _mm256_set1_pd(beta->real);
    __m256d beta_imag_f64x4 = _mm256_set1_pd(beta->imag);
    nk_size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        __m256d a_f64x4 = _mm256_loadu_pd(a_f64 + 2 * i);
        __m256d b_f64x4 = _mm256_loadu_pd(b_f64 + 2 * i);
        __m256d c_f64x4 = _mm256_loadu_pd(c_f64 + 2 * i);
        __m256d b_swapped_f64x4 = _mm256_permute_pd(b_f64x4, 0x5);
        __m256d a_real_f64x4 = _mm256_movedup_pd(a_f64x4);
        __m256d a_imag_f64x4 = _mm256_permute_pd(a_f64x4, 0xF);
        __m256d tab_f64x4 = _mm256_mul_pd(a_imag_f64x4, b_swapped_f64x4);
        __m256d ab_f64x4 = _mm256_fmaddsub_pd(a_real_f64x4, b_f64x4, tab_f64x4);
        __m256d ab_swapped_f64x4 = _mm256_permute_pd(ab_f64x4, 0x5);
        __m256d taa_f64x4 = _mm256_mul_pd(alpha_imag_f64x4, ab_swapped_f64x4);
        __m256d ya_f64x4 = _mm256_fmaddsub_pd(alpha_real_f64x4, ab_f64x4, taa_f64x4);
        __m256d c_swapped_f64x4 = _mm256_permute_pd(c_f64x4, 0x5);
        __m256d tbc_f64x4 = _mm256_mul_pd(beta_imag_f64x4, c_swapped_f64x4);
        __m256d yb_f64x4 = _mm256_fmaddsub_pd(beta_real_f64x4, c_f64x4, tbc_f64x4);
        _mm256_storeu_pd(result_f64 + 2 * i, _mm256_add_pd(ya_f64x4, yb_f64x4));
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

NUMKONG_API nk_status_t nk_each_swiglu_f32_haswell(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 gate_scale_f32x8 = _mm256_set1_ps(gate_scale);
    __m256 output_scale_f32x8 = _mm256_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gate_row = (nk_f32_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t *y_row = (nk_f32_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 8 <= columns; col += 8) {
            __m256 result_f32x8 = nk_silu_f32x8_haswell_(
                _mm256_mul_ps(_mm256_loadu_ps(gate_row + col), gate_scale_f32x8));
            if (up_row) result_f32x8 = _mm256_mul_ps(result_f32x8, _mm256_loadu_ps(up_row + col));
            result_f32x8 = _mm256_mul_ps(result_f32x8, output_scale_f32x8);
            _mm256_storeu_ps(y_row + col, result_f32x8);
        }
        if (col < columns) {
            nk_b256_vec_t gate_vec, up_vec, result_vec;
            nk_partial_load_b32x8_haswell_(gate_row + col, &gate_vec, columns - col);
            __m256 result_f32x8 = nk_silu_f32x8_haswell_(_mm256_mul_ps(gate_vec.ymm_ps, gate_scale_f32x8));
            if (up_row) {
                nk_partial_load_b32x8_haswell_(up_row + col, &up_vec, columns - col);
                result_f32x8 = _mm256_mul_ps(result_f32x8, up_vec.ymm_ps);
            }
            result_vec.ymm_ps = _mm256_mul_ps(result_f32x8, output_scale_f32x8);
            nk_partial_store_b32x8_haswell_(&result_vec, y_row + col, columns - col);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_f16_haswell(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 gate_scale_f32x8 = _mm256_set1_ps(gate_scale);
    __m256 output_scale_f32x8 = _mm256_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f16_t const *gate_row = (nk_f16_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f16_t *y_row = (nk_f16_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 8 <= columns; col += 8) {
            __m256 gate_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(gate_row + col)));
            __m256 result_f32x8 = nk_silu_f32x8_haswell_(_mm256_mul_ps(gate_f32x8, gate_scale_f32x8));
            if (up_row)
                result_f32x8 = _mm256_mul_ps(result_f32x8,
                                             _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(up_row + col))));
            result_f32x8 = _mm256_mul_ps(result_f32x8, output_scale_f32x8);
            _mm_storeu_si128((__m128i *)(y_row + col),
                             _mm256_cvtps_ph(result_f32x8, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        if (col < columns) {
            nk_size_t const bytes = (columns - col) * sizeof(nk_f16_t);
            __m256 gate_f32x8 = _mm256_cvtph_ps(nk_each_partial_load_b128_haswell_(gate_row + col, bytes));
            __m256 result_f32x8 = nk_silu_f32x8_haswell_(_mm256_mul_ps(gate_f32x8, gate_scale_f32x8));
            if (up_row)
                result_f32x8 = _mm256_mul_ps(result_f32x8,
                                             _mm256_cvtph_ps(nk_each_partial_load_b128_haswell_(up_row + col, bytes)));
            result_f32x8 = _mm256_mul_ps(result_f32x8, output_scale_f32x8);
            nk_each_partial_store_b128_haswell_(
                y_row + col, _mm256_cvtps_ph(result_f32x8, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), bytes);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_bf16_haswell(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 gate_scale_f32x8 = _mm256_set1_ps(gate_scale);
    __m256 output_scale_f32x8 = _mm256_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_bf16_t *y_row = (nk_bf16_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 8 <= columns; col += 8) {
            nk_b256_vec_t gate_vec;
            nk_load_bf16x8_to_f32x8_haswell_(gate_row + col, &gate_vec);
            __m256 result_f32x8 = nk_silu_f32x8_haswell_(_mm256_mul_ps(gate_vec.ymm_ps, gate_scale_f32x8));
            if (up_row) {
                nk_b256_vec_t up_vec;
                nk_load_bf16x8_to_f32x8_haswell_(up_row + col, &up_vec);
                result_f32x8 = _mm256_mul_ps(result_f32x8, up_vec.ymm_ps);
            }
            result_f32x8 = _mm256_mul_ps(result_f32x8, output_scale_f32x8);
            _mm_storeu_si128((__m128i *)(y_row + col), nk_f32x8_to_bf16x8_haswell_(result_f32x8));
        }
        if (col < columns) {
            nk_size_t const bytes = (columns - col) * sizeof(nk_bf16_t);
            __m256 gate_f32x8 = nk_bf16x8_to_f32x8_haswell_(nk_each_partial_load_b128_haswell_(gate_row + col, bytes));
            __m256 result_f32x8 = nk_silu_f32x8_haswell_(_mm256_mul_ps(gate_f32x8, gate_scale_f32x8));
            if (up_row) {
                __m256 up_f32x8 = nk_bf16x8_to_f32x8_haswell_(nk_each_partial_load_b128_haswell_(up_row + col, bytes));
                result_f32x8 = _mm256_mul_ps(result_f32x8, up_f32x8);
            }
            result_f32x8 = _mm256_mul_ps(result_f32x8, output_scale_f32x8);
            nk_each_partial_store_b128_haswell_(y_row + col, nk_f32x8_to_bf16x8_haswell_(result_f32x8), bytes);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_e4m3_haswell(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 gate_scale_f32x8 = _mm256_set1_ps(gate_scale);
    __m256 output_scale_f32x8 = _mm256_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_e4m3_t const *gate_row = (nk_e4m3_t const *)((unsigned char const *)gate + row * gate_stride);
        nk_e4m3_t const *up_row = up ? (nk_e4m3_t const *)((unsigned char const *)up + row * up_stride) : NUMKONG_NULL;
        nk_e4m3_t *y_row = (nk_e4m3_t *)((unsigned char *)y + row * y_stride);
        nk_size_t col = 0;
        for (; col + 8 <= columns; col += 8) {
            nk_b256_vec_t gate_vec;
            nk_load_e4m3x8_to_f32x8_haswell_(gate_row + col, &gate_vec);
            __m256 result_f32x8 = nk_silu_f32x8_haswell_(_mm256_mul_ps(gate_vec.ymm_ps, gate_scale_f32x8));
            if (up_row) {
                nk_b256_vec_t up_vec;
                nk_load_e4m3x8_to_f32x8_haswell_(up_row + col, &up_vec);
                result_f32x8 = _mm256_mul_ps(result_f32x8, up_vec.ymm_ps);
            }
            result_f32x8 = _mm256_mul_ps(result_f32x8, output_scale_f32x8);
            _mm_storel_epi64((__m128i *)(y_row + col), nk_f32x8_to_e4m3x8_haswell_(result_f32x8));
        }
        if (col < columns) {
            nk_size_t const count = columns - col;
            __m256 gate_f32x8 = nk_e4m3x8_to_f32x8_haswell_(nk_each_partial_load_b128_haswell_(gate_row + col, count));
            __m256 result_f32x8 = nk_silu_f32x8_haswell_(_mm256_mul_ps(gate_f32x8, gate_scale_f32x8));
            if (up_row) {
                __m256 up_f32x8 = nk_e4m3x8_to_f32x8_haswell_(nk_each_partial_load_b128_haswell_(up_row + col, count));
                result_f32x8 = _mm256_mul_ps(result_f32x8, up_f32x8);
            }
            result_f32x8 = _mm256_mul_ps(result_f32x8, output_scale_f32x8);
            nk_each_partial_store_b128_haswell_(y_row + col, nk_f32x8_to_e4m3x8_haswell_(result_f32x8), count);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f32_haswell(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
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
            nk_reduce_moments_chunked_f32_haswell_(group_input, columns, sizeof(nk_f32_t), &sum, &sumsq);
            nk_f32_t prescale, gain;
            nk_each_prescale_f32_serial_(nk_rsqrt_f64_serial_(sumsq / (nk_f64_t)columns + epsilon), &prescale, &gain);
            __m256 prescale_f32x8 = _mm256_set1_ps(prescale), gain_f32x8 = _mm256_set1_ps(gain);
            nk_size_t c = 0;
            for (; c + 8 <= columns; c += 8) {
                __m256 normalized_f32x8 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(group_input + c), prescale_f32x8),
                                                        gain_f32x8);
                if (gamma) normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, _mm256_loadu_ps(gamma + c));
                _mm256_storeu_ps(group_output + c, normalized_f32x8);
            }
            for (; c != columns; ++c) group_output[c] = group_input[c] * prescale * gain * (gamma ? gamma[c] : 1.0f);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f16_haswell(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y,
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
                nk_reduce_moments_contiguous_f16_haswell_(group_input + start, count, &partial_sum, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            __m256 gain_f32x8 = _mm256_set1_ps(nk_rsqrt_f32_haswell_(sumsq / (nk_f32_t)columns + epsilon));
            nk_size_t c = 0;
            for (; c + 8 <= columns; c += 8) {
                __m256 input_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(group_input + c)));
                __m256 normalized_f32x8 = _mm256_mul_ps(input_f32x8, gain_f32x8);
                if (gamma) normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, _mm256_loadu_ps(gamma + c));
                _mm_storeu_si128((__m128i *)(group_output + c),
                                 _mm256_cvtps_ph(normalized_f32x8, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            }
            if (c < columns) {
                nk_size_t const count = columns - c;
                __m256 input_f32x8 = _mm256_cvtph_ps(
                    nk_each_partial_load_b128_haswell_(group_input + c, count * sizeof(nk_f16_t)));
                __m256 normalized_f32x8 = _mm256_mul_ps(input_f32x8, gain_f32x8);
                if (gamma) {
                    nk_b256_vec_t gamma_vec;
                    nk_partial_load_b32x8_haswell_(gamma + c, &gamma_vec, count);
                    normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, gamma_vec.ymm_ps);
                }
                nk_each_partial_store_b128_haswell_(
                    group_output + c, _mm256_cvtps_ph(normalized_f32x8, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                    count * sizeof(nk_f16_t));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_haswell(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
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
                nk_reduce_moments_chunked_bf16_haswell_(group_input + start, count, sizeof(nk_bf16_t), &partial_sum,
                                                        &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const gain = nk_rsqrt_f32_haswell_(sumsq / (nk_f32_t)columns + epsilon);
            __m256 gain_f32x8 = _mm256_set1_ps(gain);
            nk_size_t c = 0;
            for (; c + 8 <= columns; c += 8) {
                nk_b256_vec_t input_vec;
                nk_load_bf16x8_to_f32x8_haswell_(group_input + c, &input_vec);
                __m256 normalized_f32x8 = _mm256_mul_ps(input_vec.ymm_ps, gain_f32x8);
                if (gamma) normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, _mm256_loadu_ps(gamma + c));
                _mm_storeu_si128((__m128i *)(group_output + c), nk_f32x8_to_bf16x8_haswell_(normalized_f32x8));
            }
            if (c < columns) {
                nk_size_t const count = columns - c;
                __m256 input_f32x8 = nk_bf16x8_to_f32x8_haswell_(
                    nk_each_partial_load_b128_haswell_(group_input + c, count * sizeof(nk_bf16_t)));
                __m256 normalized_f32x8 = _mm256_mul_ps(input_f32x8, gain_f32x8);
                if (gamma) {
                    nk_b256_vec_t gamma_vec;
                    nk_partial_load_b32x8_haswell_(gamma + c, &gamma_vec, count);
                    normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, gamma_vec.ymm_ps);
                }
                nk_each_partial_store_b128_haswell_(group_output + c, nk_f32x8_to_bf16x8_haswell_(normalized_f32x8),
                                                    count * sizeof(nk_bf16_t));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_haswell(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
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
            nk_reduce_moments_chunked_e4m3_haswell_(group_input, columns, sizeof(nk_e4m3_t), &sum, &sumsq);
            nk_f32_t const gain = nk_rsqrt_f32_haswell_(sumsq / (nk_f32_t)columns + epsilon);
            __m256 gain_f32x8 = _mm256_set1_ps(gain);
            nk_size_t c = 0;
            for (; c + 8 <= columns; c += 8) {
                nk_b256_vec_t input_vec;
                nk_load_e4m3x8_to_f32x8_haswell_(group_input + c, &input_vec);
                __m256 normalized_f32x8 = _mm256_mul_ps(input_vec.ymm_ps, gain_f32x8);
                if (gamma) normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, _mm256_loadu_ps(gamma + c));
                _mm_storel_epi64((__m128i *)(group_output + c), nk_f32x8_to_e4m3x8_haswell_(normalized_f32x8));
            }
            if (c < columns) {
                nk_size_t const count = columns - c;
                __m256 input_f32x8 = nk_e4m3x8_to_f32x8_haswell_(
                    nk_each_partial_load_b128_haswell_(group_input + c, count));
                __m256 normalized_f32x8 = _mm256_mul_ps(input_f32x8, gain_f32x8);
                if (gamma) {
                    nk_b256_vec_t gamma_vec;
                    nk_partial_load_b32x8_haswell_(gamma + c, &gamma_vec, count);
                    normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, gamma_vec.ymm_ps);
                }
                nk_each_partial_store_b128_haswell_(group_output + c, nk_f32x8_to_e4m3x8_haswell_(normalized_f32x8),
                                                    count);
            }
        }
    }
    return nk_success_k;
}

/** Sums the squares of @p count F32 values in F32 FMA lanes. */
NUMKONG_INLINE nk_f32_t nk_each_sumsq_f32_haswell_(nk_f32_t const *data, nk_size_t count) {
    __m256 sum_f32x8 = _mm256_setzero_ps();
    nk_size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 const data_f32x8 = _mm256_loadu_ps(data + i);
        sum_f32x8 = _mm256_fmadd_ps(data_f32x8, data_f32x8, sum_f32x8);
    }
    nk_f32_t sum = nk_reduce_add_f32x8_haswell_(sum_f32x8);
    for (; i < count; ++i) sum += data[i] * data[i];
    return sum;
}

/** Sums the squares of @p count F64 values in F64 FMA lanes. */
NUMKONG_INLINE nk_f64_t nk_each_sumsq_f64_haswell_(nk_f64_t const *data, nk_size_t count) {
    __m256d sum_f64x4 = _mm256_setzero_pd();
    nk_size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        __m256d const data_f64x4 = _mm256_loadu_pd(data + i);
        sum_f64x4 = _mm256_fmadd_pd(data_f64x4, data_f64x4, sum_f64x4);
    }
    nk_f64_t sum = nk_reduce_add_f64x4_haswell_(sum_f64x4);
    for (; i < count; ++i) sum += data[i] * data[i];
    return sum;
}

NUMKONG_API nk_status_t nk_each_rmscast_bf16_haswell(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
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
            nk_f32_t const sumsq = nk_each_sumsq_f32_haswell_(group_input, columns);
            nk_f32_t const gain = nk_rsqrt_f32_haswell_(sumsq / (nk_f32_t)columns + epsilon);
            __m256 gain_f32x8 = _mm256_set1_ps(gain);
            nk_size_t c = 0;
            for (; c + 8 <= columns; c += 8) {
                __m256 normalized_f32x8 = _mm256_mul_ps(_mm256_loadu_ps(group_input + c), gain_f32x8);
                if (gamma) normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, _mm256_loadu_ps(gamma + c));
                _mm_storeu_si128((__m128i *)(group_output + c), nk_f32x8_to_bf16x8_haswell_(normalized_f32x8));
            }
            if (c < columns) {
                nk_size_t const count = columns - c;
                __m256 input_f32x8 = _mm256_castsi256_ps(
                    nk_each_partial_load_b256_haswell_(group_input + c, count * sizeof(nk_f32_t)));
                __m256 normalized_f32x8 = _mm256_mul_ps(input_f32x8, gain_f32x8);
                if (gamma) {
                    nk_b256_vec_t gamma_vec;
                    nk_partial_load_b32x8_haswell_(gamma + c, &gamma_vec, count);
                    normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, gamma_vec.ymm_ps);
                }
                nk_each_partial_store_b128_haswell_(group_output + c, nk_f32x8_to_bf16x8_haswell_(normalized_f32x8),
                                                    count * sizeof(nk_bf16_t));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_e4m3_haswell(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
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
            nk_f32_t const sumsq = nk_each_sumsq_f32_haswell_(group_input, columns);
            nk_f32_t const gain = nk_rsqrt_f32_haswell_(sumsq / (nk_f32_t)columns + epsilon);
            __m256 gain_f32x8 = _mm256_set1_ps(gain);
            nk_size_t c = 0;
            for (; c + 8 <= columns; c += 8) {
                __m256 normalized_f32x8 = _mm256_mul_ps(_mm256_loadu_ps(group_input + c), gain_f32x8);
                if (gamma) normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, _mm256_loadu_ps(gamma + c));
                _mm_storel_epi64((__m128i *)(group_output + c), nk_f32x8_to_e4m3x8_haswell_(normalized_f32x8));
            }
            if (c < columns) {
                nk_size_t const count = columns - c;
                __m256 input_f32x8 = _mm256_castsi256_ps(
                    nk_each_partial_load_b256_haswell_(group_input + c, count * sizeof(nk_f32_t)));
                __m256 normalized_f32x8 = _mm256_mul_ps(input_f32x8, gain_f32x8);
                if (gamma) {
                    nk_b256_vec_t gamma_vec;
                    nk_partial_load_b32x8_haswell_(gamma + c, &gamma_vec, count);
                    normalized_f32x8 = _mm256_mul_ps(normalized_f32x8, gamma_vec.ymm_ps);
                }
                nk_each_partial_store_b128_haswell_(group_output + c, nk_f32x8_to_e4m3x8_haswell_(normalized_f32x8),
                                                    count);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f32_haswell(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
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
            nk_f64_t const sumsq = nk_each_sumsq_f64_haswell_(group_input, columns);
            nk_f64_t const inverse_rms = nk_each_inverse_rms_f64_serial_(group_input, columns, sumsq, epsilon);
            __m256d inverse_rms_f64x4 = _mm256_set1_pd(inverse_rms);
            nk_size_t c = 0;
            for (; c + 4 <= columns; c += 4) {
                __m256d normalized_f64x4 = _mm256_mul_pd(_mm256_loadu_pd(group_input + c), inverse_rms_f64x4);
                if (gamma) normalized_f64x4 = _mm256_mul_pd(normalized_f64x4, _mm256_cvtps_pd(_mm_loadu_ps(gamma + c)));
                _mm_storeu_ps(group_output + c, _mm256_cvtpd_ps(normalized_f64x4));
            }
            for (; c != columns; ++c)
                group_output[c] = (nk_f32_t)(group_input[c] * inverse_rms * (gamma ? gamma[c] : 1.0f));
        }
    }
    return nk_success_k;
}

#endif // NUMKONG_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_EACH_HASWELL_H
