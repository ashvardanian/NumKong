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

/** Loads @p count of at most 8 F32 values, zeroing the rest. */
NUMKONG_INLINE __m256 nk_each_load_f32x8_haswell_(nk_f32_t const *source, nk_size_t count) {
    if (count >= 8) return _mm256_loadu_ps(source);
    nk_b256_vec_t partial_vec;
    nk_partial_load_b32x8_haswell_(source, &partial_vec, count);
    return partial_vec.ymm_ps;
}

/** Loads @p count of at most 8 F16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE __m256 nk_each_load_f16x8_to_f32x8_haswell_(nk_f16_t const *source, nk_size_t count) {
    if (count >= 8) return _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)source));
    return _mm256_cvtph_ps(nk_each_partial_load_b128_haswell_(source, count * sizeof(nk_f16_t)));
}

/** Loads @p count of at most 8 BF16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE __m256 nk_each_load_bf16x8_to_f32x8_haswell_(nk_bf16_t const *source, nk_size_t count) {
    if (count >= 8) return nk_bf16x8_to_f32x8_haswell_(_mm_loadu_si128((__m128i const *)source));
    return nk_bf16x8_to_f32x8_haswell_(nk_each_partial_load_b128_haswell_(source, count * sizeof(nk_bf16_t)));
}

/** Stores the first @p count of at most 8 F32 values. */
NUMKONG_INLINE void nk_each_store_f32x8_haswell_(nk_f32_t *target, __m256 values_f32x8, nk_size_t count) {
    if (count >= 8) {
        _mm256_storeu_ps(target, values_f32x8);
        return;
    }
    nk_b256_vec_t partial_vec;
    partial_vec.ymm_ps = values_f32x8;
    nk_partial_store_b32x8_haswell_(&partial_vec, target, count);
}

/** Keeps the first @p count of at most 8 lanes of @p values_f32x8 and fills the rest with −∞. */
NUMKONG_INLINE __m256 nk_each_logits_tail_f32x8_haswell_(__m256 values_f32x8, nk_size_t count) {
    __m256i const kept_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)count),
                                                  _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    return _mm256_blendv_ps(_mm256_set1_ps(-NUMKONG_F32_INF), values_f32x8, _mm256_castsi256_ps(kept_i32x8));
}

/** 2ˣ in 4 F64 lanes for x in [−1022, 1000], like @c nk_each_exp2_f64_serial_. */
NUMKONG_INLINE __m256d nk_each_exp2_f64x4_haswell_(__m256d x_f64x4) {
    __m256d const whole_f64x4 = _mm256_round_pd(x_f64x4, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d const reduced_f64x4 = _mm256_sub_pd(x_f64x4, whole_f64x4);
    __m256d poly_f64x4 = _mm256_set1_pd(1.52527338e-5);
    poly_f64x4 = _mm256_fmadd_pd(poly_f64x4, reduced_f64x4, _mm256_set1_pd(1.54035304e-4));
    poly_f64x4 = _mm256_fmadd_pd(poly_f64x4, reduced_f64x4, _mm256_set1_pd(1.33335581e-3));
    poly_f64x4 = _mm256_fmadd_pd(poly_f64x4, reduced_f64x4, _mm256_set1_pd(9.61812910e-3));
    poly_f64x4 = _mm256_fmadd_pd(poly_f64x4, reduced_f64x4, _mm256_set1_pd(5.55041087e-2));
    poly_f64x4 = _mm256_fmadd_pd(poly_f64x4, reduced_f64x4, _mm256_set1_pd(2.40226507e-1));
    poly_f64x4 = _mm256_fmadd_pd(poly_f64x4, reduced_f64x4, _mm256_set1_pd(6.93147181e-1));
    poly_f64x4 = _mm256_fmadd_pd(poly_f64x4, reduced_f64x4, _mm256_set1_pd(1.0));
    // Adding 1.5 × 2⁵² leaves the whole power in the low bits of the mantissa
    __m256d const shifter_f64x4 = _mm256_set1_pd(0x1.8p52);
    __m256i const whole_i64x4 = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(whole_f64x4, shifter_f64x4)),
                                                 _mm256_castpd_si256(shifter_f64x4));
    __m256i const power_i64x4 = _mm256_slli_epi64(_mm256_add_epi64(whole_i64x4, _mm256_set1_epi64x(1023)), 52);
    return _mm256_mul_pd(poly_f64x4, _mm256_castsi256_pd(power_i64x4));
}

/** The SwiGLU gradients of 4 elements in F64, like @c nk_each_swiglu_gradients_f32_serial_. */
NUMKONG_INLINE void nk_each_swiglu_gradients_f64x4_haswell_(__m256d gate_f64x4, __m256d up_f64x4,
                                                            __m256d y_gradient_f64x4, nk_f64_t gate_scale,
                                                            nk_f64_t output_scale, __m256d *gate_gradient_f64x4,
                                                            __m256d *up_gradient_f64x4) {
    __m256d const one_f64x4 = _mm256_set1_pd(1.0);
    __m256d const scaled_gate_f64x4 = _mm256_mul_pd(gate_f64x4, _mm256_set1_pd(gate_scale));
    // A NaN power clamps to the low end, and the NaN gate still reaches both gradients
    __m256d const power_f64x4 = _mm256_min_pd(
        _mm256_max_pd(_mm256_mul_pd(scaled_gate_f64x4, _mm256_set1_pd(-NUMKONG_F64_LOG2E_)), _mm256_set1_pd(-1022)),
        _mm256_set1_pd(1000));
    __m256d const exponential_f64x4 = nk_each_exp2_f64x4_haswell_(power_f64x4);
    __m256d const sigmoid_f64x4 = _mm256_div_pd(one_f64x4, _mm256_add_pd(one_f64x4, exponential_f64x4));
    __m256d const scaled_gradient_f64x4 = _mm256_mul_pd(y_gradient_f64x4, _mm256_set1_pd(output_scale));
    // Infinite gates take silu′'s limits, 1 above and −0 below, and silu(−∞) is −0
    __m256d const rising_f64x4 = _mm256_cmp_pd(scaled_gate_f64x4, _mm256_set1_pd(NUMKONG_F64_INF), _CMP_EQ_OQ);
    __m256d const falling_f64x4 = _mm256_cmp_pd(scaled_gate_f64x4, _mm256_set1_pd(-NUMKONG_F64_INF), _CMP_EQ_OQ);
    __m256d const slope_f64x4 = _mm256_blendv_pd(
        _mm256_blendv_pd(_mm256_mul_pd(_mm256_fmadd_pd(scaled_gate_f64x4,
                                                       _mm256_mul_pd(exponential_f64x4, sigmoid_f64x4), one_f64x4),
                                       sigmoid_f64x4),
                         _mm256_set1_pd(-0.0), falling_f64x4),
        one_f64x4, rising_f64x4);
    __m256d const silu_f64x4 = _mm256_blendv_pd(_mm256_mul_pd(scaled_gate_f64x4, sigmoid_f64x4), _mm256_set1_pd(-0.0),
                                                falling_f64x4);
    *up_gradient_f64x4 = _mm256_mul_pd(scaled_gradient_f64x4, silu_f64x4);
    *gate_gradient_f64x4 = _mm256_mul_pd(
        _mm256_mul_pd(scaled_gradient_f64x4, _mm256_mul_pd(up_f64x4, _mm256_set1_pd(gate_scale))), slope_f64x4);
}

/** The SwiGLU gradients of 8 elements, like @c nk_each_swiglu_gradients_f32_serial_. In F32 when
 *  every |z| ≤ 16, |t| ≤ 2⁶⁰ and |up × gate scale| ≤ 2⁶⁰, each also ≥ 2⁻³² unless its input is
 *  zero, where no product leaves F32's range and σ multiplies last, else in F64, which non-finite
 *  inputs also take. */
NUMKONG_INLINE void nk_each_swiglu_gradients_f32x8_haswell_(__m256 gate_f32x8, __m256 up_f32x8, __m256 y_gradient_f32x8,
                                                            __m256 gate_scale_f32x8, __m256 output_scale_f32x8,
                                                            __m256 *gate_gradient_f32x8, __m256 *up_gradient_f32x8) {
    __m256 const one_f32x8 = _mm256_set1_ps(1.0f);
    __m256 const scaled_gate_f32x8 = _mm256_mul_ps(gate_f32x8, gate_scale_f32x8);
    __m256 const scaled_gradient_f32x8 = _mm256_mul_ps(y_gradient_f32x8, output_scale_f32x8);
    __m256 const scaled_up_f32x8 = _mm256_mul_ps(up_f32x8, gate_scale_f32x8);
    __m256 const narrow_f32x8 = _mm256_and_ps(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), scaled_gate_f32x8), _mm256_set1_ps(16.0f), _CMP_LE_OQ),
        _mm256_and_ps(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), scaled_gradient_f32x8),
                                    _mm256_set1_ps(0x1p60f), _CMP_LE_OQ),
                      _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), scaled_up_f32x8), _mm256_set1_ps(0x1p60f),
                                    _CMP_LE_OQ)));
    // Each factor stays at or above 2⁻³² unless its input is zero, so no product underflows early
    __m256 const lifted_f32x8 = _mm256_and_ps(
        _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), scaled_gate_f32x8), _mm256_set1_ps(0x1p-32f),
                                   _CMP_GE_OQ),
                     _mm256_cmp_ps(gate_f32x8, _mm256_setzero_ps(), _CMP_EQ_OQ)),
        _mm256_and_ps(_mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), scaled_gradient_f32x8),
                                                 _mm256_set1_ps(0x1p-32f), _CMP_GE_OQ),
                                   _mm256_cmp_ps(y_gradient_f32x8, _mm256_setzero_ps(), _CMP_EQ_OQ)),
                      _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), scaled_up_f32x8),
                                                 _mm256_set1_ps(0x1p-32f), _CMP_GE_OQ),
                                   _mm256_cmp_ps(up_f32x8, _mm256_setzero_ps(), _CMP_EQ_OQ))));
    if (_mm256_movemask_ps(_mm256_and_ps(narrow_f32x8, lifted_f32x8)) == 0xFF) {
        __m256 const exponential_f32x8 = nk_exp2_f32x8_haswell_(
            _mm256_mul_ps(scaled_gate_f32x8, _mm256_set1_ps(-NUMKONG_F32_LOG2E_)));
        __m256 const sigmoid_f32x8 = _mm256_div_ps(one_f32x8, _mm256_add_ps(one_f32x8, exponential_f32x8));
        __m256 const slope_f32x8 = _mm256_fmadd_ps(scaled_gate_f32x8, _mm256_mul_ps(exponential_f32x8, sigmoid_f32x8),
                                                   one_f32x8);
        *up_gradient_f32x8 = _mm256_mul_ps(_mm256_mul_ps(scaled_gradient_f32x8, scaled_gate_f32x8), sigmoid_f32x8);
        *gate_gradient_f32x8 = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_mul_ps(scaled_gradient_f32x8, scaled_up_f32x8), slope_f32x8), sigmoid_f32x8);
        return;
    }
    nk_f64_t const gate_scale = _mm256_cvtss_f32(gate_scale_f32x8), output_scale = _mm256_cvtss_f32(output_scale_f32x8);
    __m256d gate_gradient_f64x4[2], up_gradient_f64x4[2];
    nk_each_swiglu_gradients_f64x4_haswell_(_mm256_cvtps_pd(_mm256_castps256_ps128(gate_f32x8)),
                                            _mm256_cvtps_pd(_mm256_castps256_ps128(up_f32x8)),
                                            _mm256_cvtps_pd(_mm256_castps256_ps128(y_gradient_f32x8)), gate_scale,
                                            output_scale, &gate_gradient_f64x4[0], &up_gradient_f64x4[0]);
    nk_each_swiglu_gradients_f64x4_haswell_(_mm256_cvtps_pd(_mm256_extractf128_ps(gate_f32x8, 1)),
                                            _mm256_cvtps_pd(_mm256_extractf128_ps(up_f32x8, 1)),
                                            _mm256_cvtps_pd(_mm256_extractf128_ps(y_gradient_f32x8, 1)), gate_scale,
                                            output_scale, &gate_gradient_f64x4[1], &up_gradient_f64x4[1]);
    *gate_gradient_f32x8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(gate_gradient_f64x4[0])),
                                                _mm256_cvtpd_ps(gate_gradient_f64x4[1]), 1);
    *up_gradient_f32x8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(up_gradient_f64x4[0])),
                                              _mm256_cvtpd_ps(up_gradient_f64x4[1]), 1);
}

/** Sums the squares of @p columns F32 values and their products with γ ⊙ dy in F64 lanes, from
 *  γ ⊙ dy formed in F32, and finds the finite largest |dy| and the largest and the smallest
 *  |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_f32_haswell_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                                   nk_f32_t const *y_gradient, nk_size_t columns,
                                                                   nk_f64_t *sum_squares, nk_f64_t *sum_products,
                                                                   nk_f32_t *largest_gradient, nk_f32_t *largest_gained,
                                                                   nk_f32_t *smallest_gained) {
    __m256d squares_low_f64x4 = _mm256_setzero_pd(), squares_high_f64x4 = _mm256_setzero_pd();
    __m256d products_low_f64x4 = _mm256_setzero_pd(), products_high_f64x4 = _mm256_setzero_pd();
    __m256 largest_gradient_f32x8 = _mm256_setzero_ps(), largest_gained_f32x8 = _mm256_setzero_ps();
    __m256 smallest_gained_f32x8 = _mm256_set1_ps(NUMKONG_F32_INF);
    for (nk_size_t column = 0; column < columns; column += 8) {
        nk_size_t const tail = columns - column;
        __m256 const x_f32x8 = nk_each_load_f32x8_haswell_(x + column, tail);
        __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient + column, tail);
        __m256 const gained_f32x8 = gamma ? _mm256_mul_ps(y_gradient_f32x8,
                                                          nk_each_load_f32x8_haswell_(gamma + column, tail))
                                          : y_gradient_f32x8;
        __m256d const x_low_f64x4 = _mm256_cvtps_pd(_mm256_castps256_ps128(x_f32x8)),
                      x_high_f64x4 = _mm256_cvtps_pd(_mm256_extractf128_ps(x_f32x8, 1));
        squares_low_f64x4 = _mm256_fmadd_pd(x_low_f64x4, x_low_f64x4, squares_low_f64x4);
        squares_high_f64x4 = _mm256_fmadd_pd(x_high_f64x4, x_high_f64x4, squares_high_f64x4);
        products_low_f64x4 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(gained_f32x8)), x_low_f64x4,
                                             products_low_f64x4);
        products_high_f64x4 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(gained_f32x8, 1)), x_high_f64x4,
                                              products_high_f64x4);
        largest_gradient_f32x8 = _mm256_max_ps(
            largest_gradient_f32x8,
            _mm256_and_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                          _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                                        _mm256_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ)));
        largest_gained_f32x8 = _mm256_max_ps(largest_gained_f32x8,
                                             _mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8));
        smallest_gained_f32x8 = _mm256_min_ps(
            smallest_gained_f32x8,
            _mm256_blendv_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8), _mm256_set1_ps(NUMKONG_F32_INF),
                             _mm256_cmp_ps(y_gradient_f32x8, _mm256_setzero_ps(), _CMP_EQ_OQ)));
    }
    *sum_squares = nk_reduce_add_f64x4_haswell_(_mm256_add_pd(squares_low_f64x4, squares_high_f64x4));
    *sum_products = nk_reduce_add_f64x4_haswell_(_mm256_add_pd(products_low_f64x4, products_high_f64x4));
    *largest_gradient = nk_reduce_max_f32x8_haswell_(largest_gradient_f32x8);
    *largest_gained = nk_reduce_max_f32x8_haswell_(largest_gained_f32x8);
    *smallest_gained = nk_reduce_min_f32x8_haswell_(smallest_gained_f32x8);
}

/** Sums the squares of @p columns F32 values and their products with γ ⊙ dy in F64 lanes, with
 *  γ ⊙ dy formed in F64 too, for the vectors whose F32 products left F32's range. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_moments_haswell_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                                    nk_f32_t const *y_gradient, nk_size_t columns,
                                                                    nk_f64_t *sum_squares, nk_f64_t *sum_products) {
    __m256d squares_low_f64x4 = _mm256_setzero_pd(), squares_high_f64x4 = _mm256_setzero_pd();
    __m256d products_low_f64x4 = _mm256_setzero_pd(), products_high_f64x4 = _mm256_setzero_pd();
    for (nk_size_t column = 0; column < columns; column += 8) {
        nk_size_t const tail = columns - column;
        __m256 const x_f32x8 = nk_each_load_f32x8_haswell_(x + column, tail);
        __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient + column, tail);
        __m256d gained_low_f64x4 = _mm256_cvtps_pd(_mm256_castps256_ps128(y_gradient_f32x8)),
                gained_high_f64x4 = _mm256_cvtps_pd(_mm256_extractf128_ps(y_gradient_f32x8, 1));
        if (gamma) {
            __m256 const gain_f32x8 = nk_each_load_f32x8_haswell_(gamma + column, tail);
            gained_low_f64x4 = _mm256_mul_pd(gained_low_f64x4, _mm256_cvtps_pd(_mm256_castps256_ps128(gain_f32x8)));
            gained_high_f64x4 = _mm256_mul_pd(gained_high_f64x4, _mm256_cvtps_pd(_mm256_extractf128_ps(gain_f32x8, 1)));
        }
        __m256d const x_low_f64x4 = _mm256_cvtps_pd(_mm256_castps256_ps128(x_f32x8)),
                      x_high_f64x4 = _mm256_cvtps_pd(_mm256_extractf128_ps(x_f32x8, 1));
        squares_low_f64x4 = _mm256_fmadd_pd(x_low_f64x4, x_low_f64x4, squares_low_f64x4);
        squares_high_f64x4 = _mm256_fmadd_pd(x_high_f64x4, x_high_f64x4, squares_high_f64x4);
        products_low_f64x4 = _mm256_fmadd_pd(gained_low_f64x4, x_low_f64x4, products_low_f64x4);
        products_high_f64x4 = _mm256_fmadd_pd(gained_high_f64x4, x_high_f64x4, products_high_f64x4);
    }
    *sum_squares = nk_reduce_add_f64x4_haswell_(_mm256_add_pd(squares_low_f64x4, squares_high_f64x4));
    *sum_products = nk_reduce_add_f64x4_haswell_(_mm256_add_pd(products_low_f64x4, products_high_f64x4));
}

/** Sums the squares of @p columns F16 values and their products with γ ⊙ dy in F32, over 64-column
 *  chunks like the forward's sum of squares, and finds the finite largest |dy| and the largest and
 *  smallest |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_f16_haswell_(nk_f16_t const *x, nk_f32_t const *gamma,
                                                                   nk_f32_t const *y_gradient, nk_size_t columns,
                                                                   nk_f32_t *sum_squares, nk_f32_t *sum_products,
                                                                   nk_f32_t *largest_gradient, nk_f32_t *largest_gained,
                                                                   nk_f32_t *smallest_gained) {
    __m256 squares_f32x8 = _mm256_setzero_ps(), products_f32x8 = _mm256_setzero_ps();
    __m256 largest_gradient_f32x8 = _mm256_setzero_ps(), largest_gained_f32x8 = _mm256_setzero_ps();
    __m256 smallest_gained_f32x8 = _mm256_set1_ps(NUMKONG_F32_INF);
    nk_size_t column = 0;
    for (; column + 64 <= columns; column += 64) {
        __m256 chunk_squares_f32x8[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        __m256 chunk_products_f32x8[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        for (nk_size_t offset = column; offset != column + 64; offset += 16)
            for (nk_size_t half = 0; half != 2; ++half) {
                nk_size_t const first = offset + half * 8;
                __m256 const x_f32x8 = nk_each_load_f16x8_to_f32x8_haswell_(x + first, 8);
                __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient + first, 8);
                __m256 const gained_f32x8 = gamma ? _mm256_mul_ps(y_gradient_f32x8,
                                                                  nk_each_load_f32x8_haswell_(gamma + first, 8))
                                                  : y_gradient_f32x8;
                chunk_squares_f32x8[half] = _mm256_fmadd_ps(x_f32x8, x_f32x8, chunk_squares_f32x8[half]);
                chunk_products_f32x8[half] = _mm256_fmadd_ps(gained_f32x8, x_f32x8, chunk_products_f32x8[half]);
                largest_gradient_f32x8 = _mm256_max_ps(
                    largest_gradient_f32x8,
                    _mm256_and_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                                  _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                                                _mm256_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ)));
                largest_gained_f32x8 = _mm256_max_ps(largest_gained_f32x8,
                                                     _mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8));
                smallest_gained_f32x8 = _mm256_min_ps(
                    smallest_gained_f32x8,
                    _mm256_blendv_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8),
                                     _mm256_set1_ps(NUMKONG_F32_INF),
                                     _mm256_cmp_ps(y_gradient_f32x8, _mm256_setzero_ps(), _CMP_EQ_OQ)));
            }
        squares_f32x8 = _mm256_add_ps(squares_f32x8, _mm256_add_ps(chunk_squares_f32x8[0], chunk_squares_f32x8[1]));
        products_f32x8 = _mm256_add_ps(products_f32x8, _mm256_add_ps(chunk_products_f32x8[0], chunk_products_f32x8[1]));
    }
    __m256 tail_squares_f32x8 = _mm256_setzero_ps(), tail_products_f32x8 = _mm256_setzero_ps();
    for (; column < columns; column += 8) {
        nk_size_t const tail = columns - column;
        __m256 const x_f32x8 = nk_each_load_f16x8_to_f32x8_haswell_(x + column, tail);
        __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient + column, tail);
        __m256 const gained_f32x8 = gamma ? _mm256_mul_ps(y_gradient_f32x8,
                                                          nk_each_load_f32x8_haswell_(gamma + column, tail))
                                          : y_gradient_f32x8;
        tail_squares_f32x8 = _mm256_fmadd_ps(x_f32x8, x_f32x8, tail_squares_f32x8);
        tail_products_f32x8 = _mm256_fmadd_ps(gained_f32x8, x_f32x8, tail_products_f32x8);
        largest_gradient_f32x8 = _mm256_max_ps(
            largest_gradient_f32x8,
            _mm256_and_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                          _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                                        _mm256_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ)));
        largest_gained_f32x8 = _mm256_max_ps(largest_gained_f32x8,
                                             _mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8));
        smallest_gained_f32x8 = _mm256_min_ps(
            smallest_gained_f32x8,
            _mm256_blendv_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8), _mm256_set1_ps(NUMKONG_F32_INF),
                             _mm256_cmp_ps(y_gradient_f32x8, _mm256_setzero_ps(), _CMP_EQ_OQ)));
    }
    *sum_squares = nk_reduce_add_f32x8_haswell_(_mm256_add_ps(squares_f32x8, tail_squares_f32x8));
    *sum_products = nk_reduce_add_f32x8_haswell_(_mm256_add_ps(products_f32x8, tail_products_f32x8));
    *largest_gradient = nk_reduce_max_f32x8_haswell_(largest_gradient_f32x8);
    *largest_gained = nk_reduce_max_f32x8_haswell_(largest_gained_f32x8);
    *smallest_gained = nk_reduce_min_f32x8_haswell_(smallest_gained_f32x8);
}

/** Sums the squares of @p columns BF16 values and their products with γ ⊙ dy in F32, over 64-column
 *  chunks like the forward's sum of squares, and finds the finite largest |dy| and the largest and
 *  smallest |γ × dy|, the smallest only where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_bf16_haswell_(
    nk_bf16_t const *x, nk_f32_t const *gamma, nk_f32_t const *y_gradient, nk_size_t columns, nk_f32_t *sum_squares,
    nk_f32_t *sum_products, nk_f32_t *largest_gradient, nk_f32_t *largest_gained, nk_f32_t *smallest_gained) {
    __m256 squares_f32x8 = _mm256_setzero_ps(), products_f32x8 = _mm256_setzero_ps();
    __m256 largest_gradient_f32x8 = _mm256_setzero_ps(), largest_gained_f32x8 = _mm256_setzero_ps();
    __m256 smallest_gained_f32x8 = _mm256_set1_ps(NUMKONG_F32_INF);
    nk_size_t column = 0;
    for (; column + 64 <= columns; column += 64) {
        __m256 chunk_squares_f32x8[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        __m256 chunk_products_f32x8[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        for (nk_size_t offset = column; offset != column + 64; offset += 16)
            for (nk_size_t half = 0; half != 2; ++half) {
                nk_size_t const first = offset + half * 8;
                __m256 const x_f32x8 = nk_each_load_bf16x8_to_f32x8_haswell_(x + first, 8);
                __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient + first, 8);
                __m256 const gained_f32x8 = gamma ? _mm256_mul_ps(y_gradient_f32x8,
                                                                  nk_each_load_f32x8_haswell_(gamma + first, 8))
                                                  : y_gradient_f32x8;
                chunk_squares_f32x8[half] = _mm256_fmadd_ps(x_f32x8, x_f32x8, chunk_squares_f32x8[half]);
                chunk_products_f32x8[half] = _mm256_fmadd_ps(gained_f32x8, x_f32x8, chunk_products_f32x8[half]);
                largest_gradient_f32x8 = _mm256_max_ps(
                    largest_gradient_f32x8,
                    _mm256_and_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                                  _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                                                _mm256_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ)));
                largest_gained_f32x8 = _mm256_max_ps(largest_gained_f32x8,
                                                     _mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8));
                smallest_gained_f32x8 = _mm256_min_ps(
                    smallest_gained_f32x8,
                    _mm256_blendv_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8),
                                     _mm256_set1_ps(NUMKONG_F32_INF),
                                     _mm256_cmp_ps(y_gradient_f32x8, _mm256_setzero_ps(), _CMP_EQ_OQ)));
            }
        squares_f32x8 = _mm256_add_ps(squares_f32x8, _mm256_add_ps(chunk_squares_f32x8[0], chunk_squares_f32x8[1]));
        products_f32x8 = _mm256_add_ps(products_f32x8, _mm256_add_ps(chunk_products_f32x8[0], chunk_products_f32x8[1]));
    }
    __m256 tail_squares_f32x8 = _mm256_setzero_ps(), tail_products_f32x8 = _mm256_setzero_ps();
    for (; column < columns; column += 8) {
        nk_size_t const tail = columns - column;
        __m256 const x_f32x8 = nk_each_load_bf16x8_to_f32x8_haswell_(x + column, tail);
        __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient + column, tail);
        __m256 const gained_f32x8 = gamma ? _mm256_mul_ps(y_gradient_f32x8,
                                                          nk_each_load_f32x8_haswell_(gamma + column, tail))
                                          : y_gradient_f32x8;
        tail_squares_f32x8 = _mm256_fmadd_ps(x_f32x8, x_f32x8, tail_squares_f32x8);
        tail_products_f32x8 = _mm256_fmadd_ps(gained_f32x8, x_f32x8, tail_products_f32x8);
        largest_gradient_f32x8 = _mm256_max_ps(
            largest_gradient_f32x8,
            _mm256_and_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                          _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y_gradient_f32x8),
                                        _mm256_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ)));
        largest_gained_f32x8 = _mm256_max_ps(largest_gained_f32x8,
                                             _mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8));
        smallest_gained_f32x8 = _mm256_min_ps(
            smallest_gained_f32x8,
            _mm256_blendv_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), gained_f32x8), _mm256_set1_ps(NUMKONG_F32_INF),
                             _mm256_cmp_ps(y_gradient_f32x8, _mm256_setzero_ps(), _CMP_EQ_OQ)));
    }
    *sum_squares = nk_reduce_add_f32x8_haswell_(_mm256_add_ps(squares_f32x8, tail_squares_f32x8));
    *sum_products = nk_reduce_add_f32x8_haswell_(_mm256_add_ps(products_f32x8, tail_products_f32x8));
    *largest_gradient = nk_reduce_max_f32x8_haswell_(largest_gradient_f32x8);
    *largest_gained = nk_reduce_max_f32x8_haswell_(largest_gained_f32x8);
    *smallest_gained = nk_reduce_min_f32x8_haswell_(smallest_gained_f32x8);
}

/** Multiplies @p count F32 values at @p values by @p factor, as the gain's base changes. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_scale_haswell_(nk_f32_t *values, nk_size_t count, nk_f32_t factor) {
    __m256 const factor_f32x8 = _mm256_set1_ps(factor);
    for (nk_size_t index = 0; index < count; index += 8)
        nk_each_store_f32x8_haswell_(
            values + index, _mm256_mul_ps(nk_each_load_f32x8_haswell_(values + index, count - index), factor_f32x8),
            count - index);
}

/** RMSNorm gradients of @p columns F32 values in F64 lanes, for a vector the F32 pass would carry
 *  out of F32's range: dx = (γ × dy − x × s × c) × s, adding dy × x × s × @p gamma_scale to
 *  @p gamma_gradient, which holds the gain's gradient divided by a power of two. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_haswell_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                            nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                            nk_f32_t *gamma_gradient, nk_size_t columns,
                                                            nk_f64_t inverse_rms, nk_f64_t correction,
                                                            nk_f64_t gamma_scale) {
    __m256d const inverse_rms_f64x4 = _mm256_set1_pd(inverse_rms), correction_f64x4 = _mm256_set1_pd(correction);
    __m256d const gamma_scale_f64x4 = _mm256_set1_pd(gamma_scale);
    for (nk_size_t column = 0; column < columns; column += 8) {
        nk_size_t const tail = columns - column;
        __m256 const x_f32x8 = nk_each_load_f32x8_haswell_(x + column, tail);
        __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient + column, tail);
        __m256 const gain_f32x8 = gamma ? nk_each_load_f32x8_haswell_(gamma + column, tail) : _mm256_set1_ps(1.0f);
        __m256d const y_gradient_f64x4[2] = {_mm256_cvtps_pd(_mm256_castps256_ps128(y_gradient_f32x8)),
                                             _mm256_cvtps_pd(_mm256_extractf128_ps(y_gradient_f32x8, 1))};
        __m256d const normalized_f64x4[2] = {
            _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(x_f32x8)), inverse_rms_f64x4),
            _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(x_f32x8, 1)), inverse_rms_f64x4)};
        __m256d const gained_f64x4[2] = {
            _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(gain_f32x8)), y_gradient_f64x4[0]),
            _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(gain_f32x8, 1)), y_gradient_f64x4[1])};
        __m256d const x_gradient_f64x4[2] = {
            _mm256_mul_pd(_mm256_fnmadd_pd(normalized_f64x4[0], correction_f64x4, gained_f64x4[0]), inverse_rms_f64x4),
            _mm256_mul_pd(_mm256_fnmadd_pd(normalized_f64x4[1], correction_f64x4, gained_f64x4[1]), inverse_rms_f64x4)};
        nk_each_store_f32x8_haswell_(x_gradient + column,
                                     _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(x_gradient_f64x4[0])),
                                                          _mm256_cvtpd_ps(x_gradient_f64x4[1]), 1),
                                     tail);
        if (!gamma_gradient) continue;
        __m256 const summed_f32x8 = nk_each_load_f32x8_haswell_(gamma_gradient + column, tail);
        __m256d const summed_f64x4[2] = {
            _mm256_fmadd_pd(_mm256_mul_pd(y_gradient_f64x4[0], gamma_scale_f64x4), normalized_f64x4[0],
                            _mm256_cvtps_pd(_mm256_castps256_ps128(summed_f32x8))),
            _mm256_fmadd_pd(_mm256_mul_pd(y_gradient_f64x4[1], gamma_scale_f64x4), normalized_f64x4[1],
                            _mm256_cvtps_pd(_mm256_extractf128_ps(summed_f32x8, 1)))};
        nk_each_store_f32x8_haswell_(gamma_gradient + column,
                                     _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(summed_f64x4[0])),
                                                          _mm256_cvtpd_ps(summed_f64x4[1]), 1),
                                     tail);
    }
}

/** RMSNorm gradients of one F32 vector in F64, from moments with γ ⊙ dy formed in F64. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_f32_haswell_(nk_f32_t const *x, nk_f32_t const *gamma,
                                                                nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                                nk_f32_t *gamma_gradient, nk_size_t columns,
                                                                nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f64_t sum_squares, sum_products;
    nk_each_rmsnorm_gradients_wide_moments_haswell_(x, gamma, y_gradient, columns, &sum_squares, &sum_products);
    nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_each_rmsnorm_gradients_wide_haswell_(x, gamma, y_gradient, x_gradient, gamma_gradient, columns, inverse_rms,
                                            inverse_rms * sum_products / (nk_f64_t)columns, gamma_scale);
}

/** RMSNorm gradients of one F16 vector in F64, widening it 64 values at a time. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_f16_haswell_(nk_f16_t const *x, nk_f32_t const *gamma,
                                                                nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                                nk_f32_t *gamma_gradient, nk_size_t columns,
                                                                nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f32_t widened[64];
    nk_f64_t sum_squares = 0, sum_products = 0;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 8)
            nk_each_store_f32x8_haswell_(widened + column,
                                         nk_each_load_f16x8_to_f32x8_haswell_(x + first + column, count - column), 8);
        nk_f64_t chunk_squares, chunk_products;
        nk_each_rmsnorm_gradients_wide_moments_haswell_(widened, gamma ? gamma + first : gamma, y_gradient + first,
                                                        count, &chunk_squares, &chunk_products);
        sum_squares += chunk_squares, sum_products += chunk_products;
    }
    nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 8)
            nk_each_store_f32x8_haswell_(widened + column,
                                         nk_each_load_f16x8_to_f32x8_haswell_(x + first + column, count - column), 8);
        nk_each_rmsnorm_gradients_wide_haswell_(
            widened, gamma ? gamma + first : gamma, y_gradient + first, x_gradient + first,
            gamma_gradient ? gamma_gradient + first : gamma_gradient, count, inverse_rms, correction, gamma_scale);
    }
}

/** RMSNorm gradients of one BF16 vector in F64, widening it 64 values at a time. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_wide_bf16_haswell_(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                                 nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                                 nk_f32_t *gamma_gradient, nk_size_t columns,
                                                                 nk_f32_t epsilon, nk_f64_t gamma_scale) {
    nk_f32_t widened[64];
    nk_f64_t sum_squares = 0, sum_products = 0;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 8)
            nk_each_store_f32x8_haswell_(widened + column,
                                         nk_each_load_bf16x8_to_f32x8_haswell_(x + first + column, count - column), 8);
        nk_f64_t chunk_squares, chunk_products;
        nk_each_rmsnorm_gradients_wide_moments_haswell_(widened, gamma ? gamma + first : gamma, y_gradient + first,
                                                        count, &chunk_squares, &chunk_products);
        sum_squares += chunk_squares, sum_products += chunk_products;
    }
    nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
    nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
    for (nk_size_t first = 0; first < columns; first += 64) {
        nk_size_t const count = columns - first < 64 ? columns - first : 64;
        for (nk_size_t column = 0; column < count; column += 8)
            nk_each_store_f32x8_haswell_(widened + column,
                                         nk_each_load_bf16x8_to_f32x8_haswell_(x + first + column, count - column), 8);
        nk_each_rmsnorm_gradients_wide_haswell_(
            widened, gamma ? gamma + first : gamma, y_gradient + first, x_gradient + first,
            gamma_gradient ? gamma_gradient + first : gamma_gradient, count, inverse_rms, correction, gamma_scale);
    }
}

/** RMSNorm gradients of up to 4 F32 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_f32_haswell_(nk_f32_t const *const *x_vectors,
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
        nk_each_rmsnorm_gradients_moments_f32_haswell_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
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
        if (raise) nk_each_rmsnorm_gradients_scale_haswell_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_f32_haswell_(x_vectors + vector, y_gradient_vectors + vector,
                                                         x_gradient_vectors + vector, 1, gamma, gamma_gradient, columns,
                                                         epsilon, gamma_base);
        else if (reusable[vector])
            nk_each_rmsnorm_gradients_wide_haswell_(
                x_vectors[vector], gamma, y_gradient_vectors[vector], x_gradient_vectors[vector], gamma_gradient,
                columns, wide_inverse_rms[vector], wide_correction[vector], nk_each_power_f32_serial_(-*gamma_base));
        else
            nk_each_rmsnorm_gradients_wide_f32_haswell_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                        x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                        nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 8) {
        nk_size_t const tail = columns - column;
        __m256 const gain_f32x8 = gamma ? nk_each_load_f32x8_haswell_(gamma + column, tail) : _mm256_set1_ps(1.0f);
        __m256 gamma_gradient_f32x8 = gamma_gradient ? nk_each_load_f32x8_haswell_(gamma_gradient + column, tail)
                                                     : _mm256_setzero_ps();
        for (nk_size_t vector = 0; vector != count; ++vector) {
            __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient_vectors[vector] + column, tail);
            __m256 const inverse_rms_f32x8 = _mm256_set1_ps(inverse_rms[vector]);
            __m256 const normalized_f32x8 = _mm256_mul_ps(nk_each_load_f32x8_haswell_(x_vectors[vector] + column, tail),
                                                          inverse_rms_f32x8);
            __m256 const x_gradient_f32x8 = _mm256_mul_ps(
                _mm256_fnmadd_ps(normalized_f32x8, _mm256_set1_ps(correction[vector]),
                                 _mm256_mul_ps(y_gradient_f32x8, gain_f32x8)),
                inverse_rms_f32x8);
            nk_each_store_f32x8_haswell_(x_gradient_vectors[vector] + column, x_gradient_f32x8, tail);
            gamma_gradient_f32x8 = _mm256_fmadd_ps(y_gradient_f32x8, normalized_f32x8, gamma_gradient_f32x8);
        }
        if (gamma_gradient) nk_each_store_f32x8_haswell_(gamma_gradient + column, gamma_gradient_f32x8, tail);
    }
}

/** RMSNorm gradients of up to 4 F16 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_f16_haswell_(nk_f16_t const *const *x_vectors,
                                                                 nk_f32_t const *const *y_gradient_vectors,
                                                                 nk_f32_t *const *x_gradient_vectors, nk_size_t count,
                                                                 nk_f32_t const *gamma, nk_f32_t *gamma_gradient,
                                                                 nk_size_t columns, nk_f32_t epsilon,
                                                                 nk_i32_t *gamma_base) {
    nk_f32_t inverse_rms[4], correction[4], largest_gradient[4];
    int flagged[4], narrow = *gamma_base == 0;
    for (nk_size_t vector = 0; vector != count; ++vector) {
        nk_f32_t sum_squares, sum_products, largest_gained, smallest_gained;
        nk_each_rmsnorm_gradients_moments_f16_haswell_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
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
        if (raise) nk_each_rmsnorm_gradients_scale_haswell_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_f16_haswell_(x_vectors + vector, y_gradient_vectors + vector,
                                                         x_gradient_vectors + vector, 1, gamma, gamma_gradient, columns,
                                                         epsilon, gamma_base);
        else
            nk_each_rmsnorm_gradients_wide_f16_haswell_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                        x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                        nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 8) {
        nk_size_t const tail = columns - column;
        __m256 const gain_f32x8 = gamma ? nk_each_load_f32x8_haswell_(gamma + column, tail) : _mm256_set1_ps(1.0f);
        __m256 gamma_gradient_f32x8 = gamma_gradient ? nk_each_load_f32x8_haswell_(gamma_gradient + column, tail)
                                                     : _mm256_setzero_ps();
        for (nk_size_t vector = 0; vector != count; ++vector) {
            __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient_vectors[vector] + column, tail);
            __m256 const inverse_rms_f32x8 = _mm256_set1_ps(inverse_rms[vector]);
            __m256 const normalized_f32x8 = _mm256_mul_ps(
                nk_each_load_f16x8_to_f32x8_haswell_(x_vectors[vector] + column, tail), inverse_rms_f32x8);
            __m256 const x_gradient_f32x8 = _mm256_mul_ps(
                _mm256_fnmadd_ps(normalized_f32x8, _mm256_set1_ps(correction[vector]),
                                 _mm256_mul_ps(y_gradient_f32x8, gain_f32x8)),
                inverse_rms_f32x8);
            nk_each_store_f32x8_haswell_(x_gradient_vectors[vector] + column, x_gradient_f32x8, tail);
            gamma_gradient_f32x8 = _mm256_fmadd_ps(y_gradient_f32x8, normalized_f32x8, gamma_gradient_f32x8);
        }
        if (gamma_gradient) nk_each_store_f32x8_haswell_(gamma_gradient + column, gamma_gradient_f32x8, tail);
    }
}

/** RMSNorm gradients of up to 4 BF16 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_bf16_haswell_(nk_bf16_t const *const *x_vectors,
                                                                  nk_f32_t const *const *y_gradient_vectors,
                                                                  nk_f32_t *const *x_gradient_vectors, nk_size_t count,
                                                                  nk_f32_t const *gamma, nk_f32_t *gamma_gradient,
                                                                  nk_size_t columns, nk_f32_t epsilon,
                                                                  nk_i32_t *gamma_base) {
    nk_f32_t inverse_rms[4], correction[4], largest_gradient[4];
    int flagged[4], narrow = *gamma_base == 0;
    for (nk_size_t vector = 0; vector != count; ++vector) {
        nk_f32_t sum_squares, sum_products, largest_gained, smallest_gained;
        nk_each_rmsnorm_gradients_moments_bf16_haswell_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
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
        if (raise) nk_each_rmsnorm_gradients_scale_haswell_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_bf16_haswell_(x_vectors + vector, y_gradient_vectors + vector,
                                                          x_gradient_vectors + vector, 1, gamma, gamma_gradient,
                                                          columns, epsilon, gamma_base);
        else
            nk_each_rmsnorm_gradients_wide_bf16_haswell_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                         x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                         nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 8) {
        nk_size_t const tail = columns - column;
        __m256 const gain_f32x8 = gamma ? nk_each_load_f32x8_haswell_(gamma + column, tail) : _mm256_set1_ps(1.0f);
        __m256 gamma_gradient_f32x8 = gamma_gradient ? nk_each_load_f32x8_haswell_(gamma_gradient + column, tail)
                                                     : _mm256_setzero_ps();
        for (nk_size_t vector = 0; vector != count; ++vector) {
            __m256 const y_gradient_f32x8 = nk_each_load_f32x8_haswell_(y_gradient_vectors[vector] + column, tail);
            __m256 const inverse_rms_f32x8 = _mm256_set1_ps(inverse_rms[vector]);
            __m256 const normalized_f32x8 = _mm256_mul_ps(
                nk_each_load_bf16x8_to_f32x8_haswell_(x_vectors[vector] + column, tail), inverse_rms_f32x8);
            __m256 const x_gradient_f32x8 = _mm256_mul_ps(
                _mm256_fnmadd_ps(normalized_f32x8, _mm256_set1_ps(correction[vector]),
                                 _mm256_mul_ps(y_gradient_f32x8, gain_f32x8)),
                inverse_rms_f32x8);
            nk_each_store_f32x8_haswell_(x_gradient_vectors[vector] + column, x_gradient_f32x8, tail);
            gamma_gradient_f32x8 = _mm256_fmadd_ps(y_gradient_f32x8, normalized_f32x8, gamma_gradient_f32x8);
        }
        if (gamma_gradient) nk_each_store_f32x8_haswell_(gamma_gradient + column, gamma_gradient_f32x8, tail);
    }
}

/** Folds @p count of at most 256 F32 logits into 16 lanes of running maxima and of the sums of
 *  exponentials relative to them, rescaling each sum once, and marks the lanes that met a NaN. */
NUMKONG_INLINE void nk_each_crossentropy_chunk_f32_haswell_(nk_f32_t const *logits, nk_size_t count,
                                                            __m256 *maxima_f32x8, __m256 *sums_f32x8,
                                                            __m256 *unordered_f32x8) {
    __m256 const log2e_f32x8 = _mm256_set1_ps(NUMKONG_F32_LOG2E_);
    __m256 chunk_maxima_f32x8[2] = {maxima_f32x8[0], maxima_f32x8[1]};
    nk_size_t column = 0;
    for (; column + 16 <= count; column += 16)
        for (nk_size_t lanes = 0; lanes != 2; ++lanes) {
            __m256 const logits_f32x8 = _mm256_loadu_ps(logits + column + lanes * 8);
            *unordered_f32x8 = _mm256_or_ps(*unordered_f32x8, _mm256_cmp_ps(logits_f32x8, logits_f32x8, _CMP_UNORD_Q));
            chunk_maxima_f32x8[lanes] = _mm256_max_ps(chunk_maxima_f32x8[lanes], logits_f32x8);
        }
    for (; column < count; column += 8) {
        __m256 const logits_f32x8 = nk_each_logits_tail_f32x8_haswell_(
            nk_each_load_f32x8_haswell_(logits + column, count - column), count - column);
        *unordered_f32x8 = _mm256_or_ps(*unordered_f32x8, _mm256_cmp_ps(logits_f32x8, logits_f32x8, _CMP_UNORD_Q));
        chunk_maxima_f32x8[0] = _mm256_max_ps(chunk_maxima_f32x8[0], logits_f32x8);
    }
    __m256 shifts_f32x8[2];
    for (nk_size_t lanes = 0; lanes != 2; ++lanes) {
        shifts_f32x8[lanes] = _mm256_blendv_ps(
            chunk_maxima_f32x8[lanes], _mm256_setzero_ps(),
            _mm256_cmp_ps(chunk_maxima_f32x8[lanes], _mm256_set1_ps(-NUMKONG_F32_INF), _CMP_EQ_OQ));
        sums_f32x8[lanes] = _mm256_mul_ps(sums_f32x8[lanes],
                                          nk_exp2_f32x8_haswell_(_mm256_mul_ps(
                                              _mm256_sub_ps(maxima_f32x8[lanes], shifts_f32x8[lanes]), log2e_f32x8)));
        maxima_f32x8[lanes] = chunk_maxima_f32x8[lanes];
    }
    for (column = 0; column + 16 <= count; column += 16)
        for (nk_size_t lanes = 0; lanes != 2; ++lanes)
            sums_f32x8[lanes] = _mm256_add_ps(
                sums_f32x8[lanes],
                nk_exp2_f32x8_haswell_(_mm256_mul_ps(
                    _mm256_sub_ps(_mm256_loadu_ps(logits + column + lanes * 8), shifts_f32x8[lanes]), log2e_f32x8)));
    for (; column < count; column += 8)
        sums_f32x8[0] = _mm256_add_ps(
            sums_f32x8[0],
            nk_exp2_f32x8_haswell_(_mm256_mul_ps(
                _mm256_sub_ps(nk_each_logits_tail_f32x8_haswell_(
                                  nk_each_load_f32x8_haswell_(logits + column, count - column), count - column),
                              shifts_f32x8[0]),
                log2e_f32x8)));
}

/** Folds @p count of at most 256 BF16 logits into 16 lanes of running maxima and of the sums of
 *  exponentials relative to them, rescaling each sum once, and marks the lanes that met a NaN. */
NUMKONG_INLINE void nk_each_crossentropy_chunk_bf16_haswell_(nk_bf16_t const *logits, nk_size_t count,
                                                             __m256 *maxima_f32x8, __m256 *sums_f32x8,
                                                             __m256 *unordered_f32x8) {
    __m256 const log2e_f32x8 = _mm256_set1_ps(NUMKONG_F32_LOG2E_);
    __m256 chunk_maxima_f32x8[2] = {maxima_f32x8[0], maxima_f32x8[1]};
    nk_size_t column = 0;
    for (; column + 16 <= count; column += 16)
        for (nk_size_t lanes = 0; lanes != 2; ++lanes) {
            __m256 const logits_f32x8 = nk_bf16x8_to_f32x8_haswell_(
                _mm_loadu_si128((__m128i const *)(logits + column + lanes * 8)));
            *unordered_f32x8 = _mm256_or_ps(*unordered_f32x8, _mm256_cmp_ps(logits_f32x8, logits_f32x8, _CMP_UNORD_Q));
            chunk_maxima_f32x8[lanes] = _mm256_max_ps(chunk_maxima_f32x8[lanes], logits_f32x8);
        }
    for (; column < count; column += 8) {
        __m256 const logits_f32x8 = nk_each_logits_tail_f32x8_haswell_(
            nk_each_load_bf16x8_to_f32x8_haswell_(logits + column, count - column), count - column);
        *unordered_f32x8 = _mm256_or_ps(*unordered_f32x8, _mm256_cmp_ps(logits_f32x8, logits_f32x8, _CMP_UNORD_Q));
        chunk_maxima_f32x8[0] = _mm256_max_ps(chunk_maxima_f32x8[0], logits_f32x8);
    }
    __m256 shifts_f32x8[2];
    for (nk_size_t lanes = 0; lanes != 2; ++lanes) {
        shifts_f32x8[lanes] = _mm256_blendv_ps(
            chunk_maxima_f32x8[lanes], _mm256_setzero_ps(),
            _mm256_cmp_ps(chunk_maxima_f32x8[lanes], _mm256_set1_ps(-NUMKONG_F32_INF), _CMP_EQ_OQ));
        sums_f32x8[lanes] = _mm256_mul_ps(sums_f32x8[lanes],
                                          nk_exp2_f32x8_haswell_(_mm256_mul_ps(
                                              _mm256_sub_ps(maxima_f32x8[lanes], shifts_f32x8[lanes]), log2e_f32x8)));
        maxima_f32x8[lanes] = chunk_maxima_f32x8[lanes];
    }
    for (column = 0; column + 16 <= count; column += 16)
        for (nk_size_t lanes = 0; lanes != 2; ++lanes)
            sums_f32x8[lanes] = _mm256_add_ps(
                sums_f32x8[lanes],
                nk_exp2_f32x8_haswell_(_mm256_mul_ps(_mm256_sub_ps(nk_bf16x8_to_f32x8_haswell_(_mm_loadu_si128(
                                                                       (__m128i const *)(logits + column + lanes * 8))),
                                                                   shifts_f32x8[lanes]),
                                                     log2e_f32x8)));
    for (; column < count; column += 8)
        sums_f32x8[0] = _mm256_add_ps(
            sums_f32x8[0], nk_exp2_f32x8_haswell_(_mm256_mul_ps(
                               _mm256_sub_ps(nk_each_logits_tail_f32x8_haswell_(
                                                 nk_each_load_bf16x8_to_f32x8_haswell_(logits + column, count - column),
                                                 count - column),
                                             shifts_f32x8[0]),
                               log2e_f32x8)));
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

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_haswell(
    nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 const gate_scale_f32x8 = _mm256_set1_ps(gate_scale), output_scale_f32x8 = _mm256_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gate_row = (nk_f32_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 8) {
            nk_size_t const tail = columns - column;
            __m256 gate_gradient_f32x8, up_gradient_f32x8;
            nk_each_swiglu_gradients_f32x8_haswell_(
                nk_each_load_f32x8_haswell_(gate_row + column, tail),
                up_row ? nk_each_load_f32x8_haswell_(up_row + column, tail) : _mm256_set1_ps(1.0f),
                nk_each_load_f32x8_haswell_(y_gradient_row + column, tail), gate_scale_f32x8, output_scale_f32x8,
                &gate_gradient_f32x8, &up_gradient_f32x8);
            nk_each_store_f32x8_haswell_(gate_gradient_row + column, gate_gradient_f32x8, tail);
            if (up_gradient_row) nk_each_store_f32x8_haswell_(up_gradient_row + column, up_gradient_f32x8, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_haswell(
    nk_f16_t const *gate, nk_f16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 const gate_scale_f32x8 = _mm256_set1_ps(gate_scale), output_scale_f32x8 = _mm256_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f16_t const *gate_row = (nk_f16_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 8) {
            nk_size_t const tail = columns - column;
            __m256 gate_gradient_f32x8, up_gradient_f32x8;
            nk_each_swiglu_gradients_f32x8_haswell_(
                nk_each_load_f16x8_to_f32x8_haswell_(gate_row + column, tail),
                up_row ? nk_each_load_f16x8_to_f32x8_haswell_(up_row + column, tail) : _mm256_set1_ps(1.0f),
                nk_each_load_f32x8_haswell_(y_gradient_row + column, tail), gate_scale_f32x8, output_scale_f32x8,
                &gate_gradient_f32x8, &up_gradient_f32x8);
            nk_each_store_f32x8_haswell_(gate_gradient_row + column, gate_gradient_f32x8, tail);
            if (up_gradient_row) nk_each_store_f32x8_haswell_(up_gradient_row + column, up_gradient_f32x8, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_haswell(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 const gate_scale_f32x8 = _mm256_set1_ps(gate_scale), output_scale_f32x8 = _mm256_set1_ps(output_scale);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)((nk_byte_t const *)gate + row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)((nk_byte_t const *)up + row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)((nk_byte_t *)gate_gradient + row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)((nk_byte_t *)up_gradient + row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column < columns; column += 8) {
            nk_size_t const tail = columns - column;
            __m256 gate_gradient_f32x8, up_gradient_f32x8;
            nk_each_swiglu_gradients_f32x8_haswell_(
                nk_each_load_bf16x8_to_f32x8_haswell_(gate_row + column, tail),
                up_row ? nk_each_load_bf16x8_to_f32x8_haswell_(up_row + column, tail) : _mm256_set1_ps(1.0f),
                nk_each_load_f32x8_haswell_(y_gradient_row + column, tail), gate_scale_f32x8, output_scale_f32x8,
                &gate_gradient_f32x8, &up_gradient_f32x8);
            nk_each_store_f32x8_haswell_(gate_gradient_row + column, gate_gradient_f32x8, tail);
            if (up_gradient_row) nk_each_store_f32x8_haswell_(up_gradient_row + column, up_gradient_f32x8, tail);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_haswell(nk_f32_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 8)
        nk_each_store_f32x8_haswell_(gamma_gradient + column, _mm256_setzero_ps(), columns - column);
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
        nk_each_rmsnorm_gradients_block_f32_haswell_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                     gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_haswell_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_haswell(nk_f16_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 8)
        nk_each_store_f32x8_haswell_(gamma_gradient + column, _mm256_setzero_ps(), columns - column);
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
        nk_each_rmsnorm_gradients_block_f16_haswell_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                     gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_haswell_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_haswell(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                               nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                               nk_f32_t *gamma_gradient, nk_size_t rows,
                                                               nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                               nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                               nk_f32_t epsilon, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 8)
        nk_each_store_f32x8_haswell_(gamma_gradient + column, _mm256_setzero_ps(), columns - column);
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
        nk_each_rmsnorm_gradients_block_bf16_haswell_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                      gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_haswell_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_f32_haswell(nk_f32_t const *logits, nk_u32_t const *targets,
                                                         nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                         nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                         nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                         nk_f32_t gradient_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 const log2e_f32x8 = _mm256_set1_ps(NUMKONG_F32_LOG2E_);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *logits_row = (nk_f32_t const *)((nk_byte_t const *)logits + row * logits_stride);
        __m256 maxima_f32x8[2], sums_f32x8[2];
        for (nk_size_t lanes = 0; lanes != 2; ++lanes)
            maxima_f32x8[lanes] = _mm256_set1_ps(-NUMKONG_F32_INF), sums_f32x8[lanes] = _mm256_setzero_ps();
        __m256 unordered_f32x8 = _mm256_setzero_ps();
        for (nk_size_t start = 0; start < classes; start += 256)
            nk_each_crossentropy_chunk_f32_haswell_(logits_row + start, classes - start < 256 ? classes - start : 256,
                                                    maxima_f32x8, sums_f32x8, &unordered_f32x8);
        // Max instructions here drop NaNs, so the lanes that met one poison the row instead
        nk_f32_t const maximum = _mm256_movemask_ps(unordered_f32x8)
                                     ? NUMKONG_F32_INF - NUMKONG_F32_INF
                                     : nk_reduce_max_f32x8_haswell_(_mm256_max_ps(maxima_f32x8[0], maxima_f32x8[1]));
        __m256 const largest_f32x8 = _mm256_set1_ps(maximum == -NUMKONG_F32_INF ? 0 : maximum);
        __m256 sum_f32x8 = _mm256_setzero_ps();
        for (nk_size_t lanes = 0; lanes != 2; ++lanes)
            sum_f32x8 = _mm256_fmadd_ps(
                sums_f32x8[lanes],
                nk_exp2_f32x8_haswell_(_mm256_mul_ps(_mm256_sub_ps(maxima_f32x8[lanes], largest_f32x8), log2e_f32x8)),
                sum_f32x8);
        nk_u32_t const target = targets[row];
        nk_f32_t target_logit = 0, loss, row_log_sum_exp, shift, scale;
        if (target < classes) target_logit = logits_row[target];
        nk_f32_t const sum = nk_reduce_add_f32x8_haswell_(sum_f32x8);
        nk_each_crossentropy_finish_serial_(maximum, sum, target_logit, target, classes, gradient_scale, &loss,
                                            &row_log_sum_exp, &shift, &scale);
        if (losses) losses[row] = loss;
        if (log_sum_exp) log_sum_exp[row] = row_log_sum_exp;
        if (!logits_gradient) continue;
        nk_f32_t *gradient_row = (nk_f32_t *)((nk_byte_t *)logits_gradient + row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column < classes; column += 8)
                nk_each_store_f32x8_haswell_(gradient_row + column, _mm256_setzero_ps(), classes - column);
            continue;
        }
        __m256 const shift_f32x8 = _mm256_set1_ps(shift), scale_f32x8 = _mm256_set1_ps(scale);
        __m256i const lanes_i32x8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256 others_f32x8 = _mm256_setzero_ps();
        nk_size_t column = 0;
        for (; column + 8 <= classes; column += 8) {
            __m256 const exponential_f32x8 = nk_exp2_f32x8_haswell_(_mm256_mul_ps(
                _mm256_sub_ps(nk_each_load_f32x8_haswell_(logits_row + column, 8), shift_f32x8), log2e_f32x8));
            nk_each_store_f32x8_haswell_(gradient_row + column, _mm256_mul_ps(exponential_f32x8, scale_f32x8), 8);
            __m256 added_f32x8 = exponential_f32x8;
            if (target - column < 8)
                added_f32x8 = _mm256_andnot_ps(
                    _mm256_castsi256_ps(_mm256_cmpeq_epi32(lanes_i32x8, _mm256_set1_epi32((int)(target - column)))),
                    exponential_f32x8);
            others_f32x8 = _mm256_add_ps(others_f32x8, added_f32x8);
        }
        if (column < classes) {
            nk_size_t const tail = classes - column;
            __m256 const exponential_f32x8 = nk_exp2_f32x8_haswell_(_mm256_mul_ps(
                _mm256_sub_ps(nk_each_load_f32x8_haswell_(logits_row + column, tail), shift_f32x8), log2e_f32x8));
            nk_each_store_f32x8_haswell_(gradient_row + column, _mm256_mul_ps(exponential_f32x8, scale_f32x8), tail);
            int const target_lane = target - column < 8 ? (int)(target - column) : 8;
            __m256i const others_i32x8 = _mm256_andnot_si256(
                _mm256_cmpeq_epi32(lanes_i32x8, _mm256_set1_epi32(target_lane)),
                _mm256_cmpgt_epi32(_mm256_set1_epi32((int)tail), lanes_i32x8));
            others_f32x8 = _mm256_add_ps(others_f32x8,
                                         _mm256_and_ps(_mm256_castsi256_ps(others_i32x8), exponential_f32x8));
        }
        // The target's gradient sums the others' weights, so it never rounds through 1
        nk_f32_t const others = nk_reduce_add_f32x8_haswell_(others_f32x8);
        gradient_row[target] = maximum == -NUMKONG_F32_INF ? -gradient_scale
                               : scale != scale            ? scale
                                                           : -(nk_min_of_two(others, sum) / sum) * gradient_scale;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_bf16_haswell(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                          nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                          nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                          nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                          nk_f32_t gradient_scale, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    __m256 const log2e_f32x8 = _mm256_set1_ps(NUMKONG_F32_LOG2E_);
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *logits_row = (nk_bf16_t const *)((nk_byte_t const *)logits + row * logits_stride);
        __m256 maxima_f32x8[2], sums_f32x8[2];
        for (nk_size_t lanes = 0; lanes != 2; ++lanes)
            maxima_f32x8[lanes] = _mm256_set1_ps(-NUMKONG_F32_INF), sums_f32x8[lanes] = _mm256_setzero_ps();
        __m256 unordered_f32x8 = _mm256_setzero_ps();
        for (nk_size_t start = 0; start < classes; start += 256)
            nk_each_crossentropy_chunk_bf16_haswell_(logits_row + start, classes - start < 256 ? classes - start : 256,
                                                     maxima_f32x8, sums_f32x8, &unordered_f32x8);
        // Max instructions here drop NaNs, so the lanes that met one poison the row instead
        nk_f32_t const maximum = _mm256_movemask_ps(unordered_f32x8)
                                     ? NUMKONG_F32_INF - NUMKONG_F32_INF
                                     : nk_reduce_max_f32x8_haswell_(_mm256_max_ps(maxima_f32x8[0], maxima_f32x8[1]));
        __m256 const largest_f32x8 = _mm256_set1_ps(maximum == -NUMKONG_F32_INF ? 0 : maximum);
        __m256 sum_f32x8 = _mm256_setzero_ps();
        for (nk_size_t lanes = 0; lanes != 2; ++lanes)
            sum_f32x8 = _mm256_fmadd_ps(
                sums_f32x8[lanes],
                nk_exp2_f32x8_haswell_(_mm256_mul_ps(_mm256_sub_ps(maxima_f32x8[lanes], largest_f32x8), log2e_f32x8)),
                sum_f32x8);
        nk_u32_t const target = targets[row];
        nk_f32_t target_logit = 0, loss, row_log_sum_exp, shift, scale;
        if (target < classes) nk_bf16_to_f32_serial_(logits_row + target, &target_logit);
        nk_f32_t const sum = nk_reduce_add_f32x8_haswell_(sum_f32x8);
        nk_each_crossentropy_finish_serial_(maximum, sum, target_logit, target, classes, gradient_scale, &loss,
                                            &row_log_sum_exp, &shift, &scale);
        if (losses) losses[row] = loss;
        if (log_sum_exp) log_sum_exp[row] = row_log_sum_exp;
        if (!logits_gradient) continue;
        nk_f32_t *gradient_row = (nk_f32_t *)((nk_byte_t *)logits_gradient + row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column < classes; column += 8)
                nk_each_store_f32x8_haswell_(gradient_row + column, _mm256_setzero_ps(), classes - column);
            continue;
        }
        __m256 const shift_f32x8 = _mm256_set1_ps(shift), scale_f32x8 = _mm256_set1_ps(scale);
        __m256i const lanes_i32x8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256 others_f32x8 = _mm256_setzero_ps();
        nk_size_t column = 0;
        for (; column + 8 <= classes; column += 8) {
            __m256 const exponential_f32x8 = nk_exp2_f32x8_haswell_(
                _mm256_mul_ps(_mm256_sub_ps(nk_each_load_bf16x8_to_f32x8_haswell_(logits_row + column, 8), shift_f32x8),
                              log2e_f32x8));
            nk_each_store_f32x8_haswell_(gradient_row + column, _mm256_mul_ps(exponential_f32x8, scale_f32x8), 8);
            __m256 added_f32x8 = exponential_f32x8;
            if (target - column < 8)
                added_f32x8 = _mm256_andnot_ps(
                    _mm256_castsi256_ps(_mm256_cmpeq_epi32(lanes_i32x8, _mm256_set1_epi32((int)(target - column)))),
                    exponential_f32x8);
            others_f32x8 = _mm256_add_ps(others_f32x8, added_f32x8);
        }
        if (column < classes) {
            nk_size_t const tail = classes - column;
            __m256 const exponential_f32x8 = nk_exp2_f32x8_haswell_(_mm256_mul_ps(
                _mm256_sub_ps(nk_each_load_bf16x8_to_f32x8_haswell_(logits_row + column, tail), shift_f32x8),
                log2e_f32x8));
            nk_each_store_f32x8_haswell_(gradient_row + column, _mm256_mul_ps(exponential_f32x8, scale_f32x8), tail);
            int const target_lane = target - column < 8 ? (int)(target - column) : 8;
            __m256i const others_i32x8 = _mm256_andnot_si256(
                _mm256_cmpeq_epi32(lanes_i32x8, _mm256_set1_epi32(target_lane)),
                _mm256_cmpgt_epi32(_mm256_set1_epi32((int)tail), lanes_i32x8));
            others_f32x8 = _mm256_add_ps(others_f32x8,
                                         _mm256_and_ps(_mm256_castsi256_ps(others_i32x8), exponential_f32x8));
        }
        // The target's gradient sums the others' weights, so it never rounds through 1
        nk_f32_t const others = nk_reduce_add_f32x8_haswell_(others_f32x8);
        gradient_row[target] = maximum == -NUMKONG_F32_INF ? -gradient_scale
                               : scale != scale            ? scale
                                                           : -(nk_min_of_two(others, sum) / sum) * gradient_scale;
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
