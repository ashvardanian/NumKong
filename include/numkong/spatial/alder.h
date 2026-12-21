/**
 *  @file include/numkong/spatial/alder.h
 *  @author Ash Vardanian
 *  @date March 4, 2026
 *  @brief SIMD-accelerated spatial similarity measures for Alder Lake.
 *
 *  @sa c/numkong/spatial.h
 *
 *  @section spatial_alder_instructions AVX-VNNI Instructions Performance
 *
 *  @verbatim
 *  Intrinsic            Instruction               Alder Lake  Raptor Lake
 *  _mm256_dpbusd_epi32  VPDPBUSD (YMM, YMM, YMM)  4cy @ p05   4cy @ p05
 *  _mm256_sad_epu8      VPSADBW (YMM, YMM, YMM)   3cy @ p5    3cy @ p5
 *  _mm256_xor_si256     VPXOR (YMM, YMM, YMM)     1cy @ p015  1cy @ p015
 *  _mm256_add_epi64     VPADDQ (YMM, YMM, YMM)    1cy @ p015  1cy @ p015
 *  _mm_rsqrt_ps         VRSQRTPS (XMM, XMM)       5cy @ p0    5cy @ p0
 *  _mm_sqrt_ss          VSQRTSS (XMM, XMM, XMM)   12cy @ p0   12cy @ p0
 *  @endverbatim
 *
 *  All spatial kernels use the dpbusd norm-decomposition approach, ||a-b||^2 = ||a||^2 + ||b||^2 -
 *  2*dot(a,b). This avoids the p5 bottleneck from unpack operations, achieving ~2x throughput over
 *  Haswell's subs+unpack+madd approach, 16 elements per cycle versus 8 elements per cycle.
 */
#ifndef NUMKONG_SPATIAL_ALDER_H
#define NUMKONG_SPATIAL_ALDER_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_ALDER_

#include "numkong/types.h"          // `nk_u32_t`
#include "numkong/dot/alder.h"      // `_mm256_dpbusd_avx_epi32`
#include "numkong/reduce/haswell.h" // `nk_reduce_add_i32x8_haswell_`
#include "numkong/spatial/haswell.h" // `nk_angular_normalize_f32_haswell_`
#include "numkong/cast/haswell.h"    // `nk_partial_load_b8x32_haswell_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_ALDER // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,avxvnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "avxvnni")
#endif

#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_angular_i8_alder(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Angular distance using DPBUSD with algebraic transformation for signed x signed.
    //
    // For angular distance we need: dot(a,b), ||a||^2, ||b||^2
    // Using dpbusd(u8, i8) for asymmetric unsigned x signed:
    //   a' = a XOR 0x80 (signed → unsigned), then dpbusd(a', b) = (a+128)*b
    //   a*b = dpbusd(a',b) - 128*sum(b)
    //
    // For norms: dpbusd(a', a) = (a+128)*a, so a^2 = dpbusd(a',a) - 128*sum(a)
    // Similarly for b: dpbusd(b', b) = (b+128)*b
    //
    __m256i const xor_mask_u8x32 = _mm256_set1_epi8((char)0x80);
    __m256i const zeros_u8x32 = _mm256_setzero_si256();
    __m256i dot_product_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i sum_a_biased_i64x4 = _mm256_setzero_si256();
    __m256i sum_b_biased_i64x4 = _mm256_setzero_si256();

    nk_size_t count_padded = 0;
    __m256i a_i8x32, b_i8x32;

nk_angular_i8_alder_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a, &a_vec, n);
        nk_partial_load_b8x32_haswell_(b, &b_vec, n);
        a_i8x32 = a_vec.ymm;
        b_i8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_i8x32 = _mm256_loadu_si256((__m256i const *)a);
        b_i8x32 = _mm256_loadu_si256((__m256i const *)b);
        a += 32, b += 32, n -= 32;
    }
    count_padded += 32;

    // Convert to unsigned for dpbusd
    __m256i a_unsigned_u8x32 = _mm256_xor_si256(a_i8x32, xor_mask_u8x32);
    __m256i b_unsigned_u8x32 = _mm256_xor_si256(b_i8x32, xor_mask_u8x32);

    // dpbusd: (a+128)*b, (a+128)*a, (b+128)*b
    dot_product_i32x8 = _mm256_dpbusd_avx_epi32(dot_product_i32x8, a_unsigned_u8x32, b_i8x32);
    a_norm_sq_i32x8 = _mm256_dpbusd_avx_epi32(a_norm_sq_i32x8, a_unsigned_u8x32, a_i8x32);
    b_norm_sq_i32x8 = _mm256_dpbusd_avx_epi32(b_norm_sq_i32x8, b_unsigned_u8x32, b_i8x32);

    // Accumulate biased sums for correction: sum(a+128), sum(b+128) via SAD
    sum_a_biased_i64x4 = _mm256_add_epi64(sum_a_biased_i64x4, _mm256_sad_epu8(a_unsigned_u8x32, zeros_u8x32));
    sum_b_biased_i64x4 = _mm256_add_epi64(sum_b_biased_i64x4, _mm256_sad_epu8(b_unsigned_u8x32, zeros_u8x32));

    if (n) goto nk_angular_i8_alder_cycle;

    // Reduce and apply corrections inline:
    // correction_x = 128 * sum_x_biased - 16384 * elements_processed
    // value = reduce(accumulator) - correction
    nk_i64_t sum_a_biased = nk_reduce_add_i64x4_haswell_(sum_a_biased_i64x4);
    nk_i64_t sum_b_biased = nk_reduce_add_i64x4_haswell_(sum_b_biased_i64x4);
    nk_i64_t correction_a = 128LL * sum_a_biased - 16384LL * (nk_i64_t)count_padded;
    nk_i64_t correction_b = 128LL * sum_b_biased - 16384LL * (nk_i64_t)count_padded;

    nk_i32_t dot_product_i32 = (nk_i32_t)((nk_u32_t)nk_reduce_add_i32x8_haswell_(dot_product_i32x8) -
                                          (nk_u32_t)correction_b);
    nk_u32_t a_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(a_norm_sq_i32x8) - (nk_u32_t)correction_a;
    nk_u32_t b_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(b_norm_sq_i32x8) - (nk_u32_t)correction_b;

    *result = nk_angular_normalize_f32_haswell_((nk_f32_t)dot_product_i32, (nk_f32_t)a_norm_sq_u32,
                                                (nk_f32_t)b_norm_sq_u32);

    return nk_success_k;
}

/** Squared Euclidean distance between two i8 vectors. */
NUMKONG_INLINE void nk_squared_distance_i8_alder_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *result) {
    // Squared Euclidean distance for i8 using DPBUSD with norm decomposition.
    // ||a-b||^2 = ||a||^2 + ||b||^2 - 2*dot(a,b)
    //
    __m256i const xor_mask_u8x32 = _mm256_set1_epi8((char)0x80);
    __m256i const zeros_u8x32 = _mm256_setzero_si256();
    __m256i dot_product_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i sum_a_biased_i64x4 = _mm256_setzero_si256();
    __m256i sum_b_biased_i64x4 = _mm256_setzero_si256();

    nk_size_t count_padded = 0;
    __m256i a_i8x32, b_i8x32;

nk_sqeuclidean_i8_alder_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a, &a_vec, n);
        nk_partial_load_b8x32_haswell_(b, &b_vec, n);
        a_i8x32 = a_vec.ymm;
        b_i8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_i8x32 = _mm256_loadu_si256((__m256i const *)a);
        b_i8x32 = _mm256_loadu_si256((__m256i const *)b);
        a += 32, b += 32, n -= 32;
    }
    count_padded += 32;
    __m256i a_unsigned_u8x32 = _mm256_xor_si256(a_i8x32, xor_mask_u8x32);
    __m256i b_unsigned_u8x32 = _mm256_xor_si256(b_i8x32, xor_mask_u8x32);

    dot_product_i32x8 = _mm256_dpbusd_avx_epi32(dot_product_i32x8, a_unsigned_u8x32, b_i8x32);
    a_norm_sq_i32x8 = _mm256_dpbusd_avx_epi32(a_norm_sq_i32x8, a_unsigned_u8x32, a_i8x32);
    b_norm_sq_i32x8 = _mm256_dpbusd_avx_epi32(b_norm_sq_i32x8, b_unsigned_u8x32, b_i8x32);

    sum_a_biased_i64x4 = _mm256_add_epi64(sum_a_biased_i64x4, _mm256_sad_epu8(a_unsigned_u8x32, zeros_u8x32));
    sum_b_biased_i64x4 = _mm256_add_epi64(sum_b_biased_i64x4, _mm256_sad_epu8(b_unsigned_u8x32, zeros_u8x32));

    if (n) goto nk_sqeuclidean_i8_alder_cycle;

    nk_i64_t sum_a_biased = nk_reduce_add_i64x4_haswell_(sum_a_biased_i64x4);
    nk_i64_t sum_b_biased = nk_reduce_add_i64x4_haswell_(sum_b_biased_i64x4);
    nk_i64_t correction_a = 128LL * sum_a_biased - 16384LL * (nk_i64_t)count_padded;
    nk_i64_t correction_b = 128LL * sum_b_biased - 16384LL * (nk_i64_t)count_padded;

    nk_u32_t dot_product_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(dot_product_i32x8) - (nk_u32_t)correction_b;
    nk_u32_t a_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(a_norm_sq_i32x8) - (nk_u32_t)correction_a;
    nk_u32_t b_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(b_norm_sq_i32x8) - (nk_u32_t)correction_b;

    // ||a-b||^2 = ||a||^2 + ||b||^2 - 2*dot(a,b)
    *result = a_norm_sq_u32 + b_norm_sq_u32 - 2 * dot_product_u32;
}

NUMKONG_API nk_status_t nk_sqeuclidean_i8_alder(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_i8_alder_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_i8_alder(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq_u32;
    nk_squared_distance_i8_alder_(a, b, n, &distance_sq_u32);

    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss((nk_f32_t)distance_sq_u32)));
    return nk_success_k;
}

/** Squared Euclidean distance between two u8 vectors. */
NUMKONG_INLINE void nk_squared_distance_u8_alder_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result) {
    // Squared Euclidean distance for u8 using DPBUSD with norm decomposition.
    // ||a-b||^2 = ||a||^2 + ||b||^2 - 2*dot(a,b)
    //
    // For u8 x u8: dpbusd(a, b'^0x80) = a*(b-128), so dot(a,b) = dpbusd(a,b') + 128*sum(a)
    // For norms: dpbusd(a, a'^0x80) = a*(a-128), so ||a||^2 = dpbusd(a,a') + 128*sum(a)
    //
    __m256i const xor_mask_u8x32 = _mm256_set1_epi8((char)0x80);
    __m256i const zeros_u8x32 = _mm256_setzero_si256();
    __m256i dot_product_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i sum_a_u64x4 = _mm256_setzero_si256();
    __m256i sum_b_u64x4 = _mm256_setzero_si256();
    __m256i a_u8x32, b_u8x32;

nk_sqeuclidean_u8_alder_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a, &a_vec, n);
        nk_partial_load_b8x32_haswell_(b, &b_vec, n);
        a_u8x32 = a_vec.ymm;
        b_u8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_u8x32 = _mm256_loadu_si256((__m256i const *)a);
        b_u8x32 = _mm256_loadu_si256((__m256i const *)b);
        a += 32, b += 32, n -= 32;
    }

    __m256i a_signed_i8x32 = _mm256_xor_si256(a_u8x32, xor_mask_u8x32);
    __m256i b_signed_i8x32 = _mm256_xor_si256(b_u8x32, xor_mask_u8x32);

    // dpbusd(a, b-128) = a*(b-128), dpbusd(a, a-128) = a*(a-128), etc.
    dot_product_i32x8 = _mm256_dpbusd_avx_epi32(dot_product_i32x8, a_u8x32, b_signed_i8x32);
    a_norm_sq_i32x8 = _mm256_dpbusd_avx_epi32(a_norm_sq_i32x8, a_u8x32, a_signed_i8x32);
    b_norm_sq_i32x8 = _mm256_dpbusd_avx_epi32(b_norm_sq_i32x8, b_u8x32, b_signed_i8x32);

    sum_a_u64x4 = _mm256_add_epi64(sum_a_u64x4, _mm256_sad_epu8(a_u8x32, zeros_u8x32));
    sum_b_u64x4 = _mm256_add_epi64(sum_b_u64x4, _mm256_sad_epu8(b_u8x32, zeros_u8x32));

    if (n) goto nk_sqeuclidean_u8_alder_cycle;

    // Corrections: x*(y-128) + 128*sum(x) = x*y
    nk_i64_t sum_a_i64 = nk_reduce_add_i64x4_haswell_(sum_a_u64x4);
    nk_i64_t sum_b_i64 = nk_reduce_add_i64x4_haswell_(sum_b_u64x4);
    nk_u32_t dot_product_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(dot_product_i32x8) +
                               (nk_u32_t)(128LL * sum_a_i64);
    nk_u32_t a_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(a_norm_sq_i32x8) + (nk_u32_t)(128LL * sum_a_i64);
    nk_u32_t b_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(b_norm_sq_i32x8) + (nk_u32_t)(128LL * sum_b_i64);

    *result = a_norm_sq_u32 + b_norm_sq_u32 - 2 * dot_product_u32;
}

NUMKONG_API nk_status_t nk_sqeuclidean_u8_alder(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_u8_alder_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_u8_alder(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq_u32;
    nk_squared_distance_u8_alder_(a, b, n, &distance_sq_u32);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss((nk_f32_t)distance_sq_u32)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_u8_alder(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Angular distance for u8 using DPBUSD with algebraic transformation.
    // dpbusd(a, b'^0x80) = a*(b-128), so dot(a,b) = dpbusd(a,b') + 128*sum(a)
    //
    __m256i const xor_mask_u8x32 = _mm256_set1_epi8((char)0x80);
    __m256i const zeros_u8x32 = _mm256_setzero_si256();
    __m256i dot_product_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i sum_a_u64x4 = _mm256_setzero_si256();
    __m256i sum_b_u64x4 = _mm256_setzero_si256();
    __m256i a_u8x32, b_u8x32;

nk_angular_u8_alder_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a, &a_vec, n);
        nk_partial_load_b8x32_haswell_(b, &b_vec, n);
        a_u8x32 = a_vec.ymm;
        b_u8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_u8x32 = _mm256_loadu_si256((__m256i const *)a);
        b_u8x32 = _mm256_loadu_si256((__m256i const *)b);
        a += 32, b += 32, n -= 32;
    }

    __m256i a_signed_i8x32 = _mm256_xor_si256(a_u8x32, xor_mask_u8x32);
    __m256i b_signed_i8x32 = _mm256_xor_si256(b_u8x32, xor_mask_u8x32);

    dot_product_i32x8 = _mm256_dpbusd_avx_epi32(dot_product_i32x8, a_u8x32, b_signed_i8x32);
    a_norm_sq_i32x8 = _mm256_dpbusd_avx_epi32(a_norm_sq_i32x8, a_u8x32, a_signed_i8x32);
    b_norm_sq_i32x8 = _mm256_dpbusd_avx_epi32(b_norm_sq_i32x8, b_u8x32, b_signed_i8x32);

    sum_a_u64x4 = _mm256_add_epi64(sum_a_u64x4, _mm256_sad_epu8(a_u8x32, zeros_u8x32));
    sum_b_u64x4 = _mm256_add_epi64(sum_b_u64x4, _mm256_sad_epu8(b_u8x32, zeros_u8x32));

    if (n) goto nk_angular_u8_alder_cycle;

    nk_i64_t sum_a_i64 = nk_reduce_add_i64x4_haswell_(sum_a_u64x4);
    nk_i64_t sum_b_i64 = nk_reduce_add_i64x4_haswell_(sum_b_u64x4);
    nk_u32_t dot_product_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(dot_product_i32x8) +
                               (nk_u32_t)(128LL * sum_a_i64);
    nk_u32_t a_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(a_norm_sq_i32x8) + (nk_u32_t)(128LL * sum_a_i64);
    nk_u32_t b_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(b_norm_sq_i32x8) + (nk_u32_t)(128LL * sum_b_i64);

    *result = nk_angular_normalize_f32_haswell_((nk_f32_t)dot_product_u32, (nk_f32_t)a_norm_sq_u32,
                                                (nk_f32_t)b_norm_sq_u32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e2m3_alder(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars,
                                              nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Angular distance for e2m3 using dual-VPSHUFB LUT + VPDPBUSD norm decomposition.
    // Every e2m3 value × 16 is an exact integer in [-120, +120].
    // We compute dot(a,b), ||a||^2, ||b||^2 in scaled integer domain,
    // then normalize: angular = 1 - dot × rsqrt(||a||^2) × rsqrt(||b||^2) (separate roots, no product overflow).
    // Final division by 256.0f for dot and norms cancels in the ratio.
    //
    __m256i const lut_low_u8x32 = _mm256_set_epi8(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, 30, 28, 26,
                                                  24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    __m256i const lut_high_u8x32 = _mm256_set_epi8(120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32,
                                                   120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const magnitude_mask_u8x32 = _mm256_set1_epi8(0x1F);
    __m256i const half_select_u8x32 = _mm256_set1_epi8(0x10);
    __m256i const sign_mask_u8x32 = _mm256_set1_epi8(0x20);
    __m256i dot_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_i32x8 = _mm256_setzero_si256();
    __m256i a_e2m3_u8x32, b_e2m3_u8x32;

nk_angular_e2m3_alder_cycle:
    if (count_scalars < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x32_haswell_(b_scalars, &b_vec, count_scalars);
        a_e2m3_u8x32 = a_vec.ymm;
        b_e2m3_u8x32 = b_vec.ymm;
        count_scalars = 0;
    }
    else {
        a_e2m3_u8x32 = _mm256_loadu_si256((__m256i const *)a_scalars);
        b_e2m3_u8x32 = _mm256_loadu_si256((__m256i const *)b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }

    // Decode a: extract magnitude, dual-VPSHUFB LUT
    __m256i a_magnitude_u8x32 = _mm256_and_si256(a_e2m3_u8x32, magnitude_mask_u8x32);
    __m256i a_shuffle_idx_u8x32 = _mm256_and_si256(a_magnitude_u8x32, nibble_mask_u8x32);
    __m256i a_high_sel_b8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(a_magnitude_u8x32, half_select_u8x32),
                                                 half_select_u8x32);
    __m256i a_unsigned_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_u8x32, a_shuffle_idx_u8x32),
                                                  _mm256_shuffle_epi8(lut_high_u8x32, a_shuffle_idx_u8x32),
                                                  a_high_sel_b8x32);

    // Decode b: same LUT decode
    __m256i b_magnitude_u8x32 = _mm256_and_si256(b_e2m3_u8x32, magnitude_mask_u8x32);
    __m256i b_shuffle_idx_u8x32 = _mm256_and_si256(b_magnitude_u8x32, nibble_mask_u8x32);
    __m256i b_high_sel_b8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(b_magnitude_u8x32, half_select_u8x32),
                                                 half_select_u8x32);
    __m256i b_unsigned_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_u8x32, b_shuffle_idx_u8x32),
                                                  _mm256_shuffle_epi8(lut_high_u8x32, b_shuffle_idx_u8x32),
                                                  b_high_sel_b8x32);

    // Dot product with sign: combined sign from (a XOR b) & 0x20
    __m256i sign_combined_u8x32 = _mm256_and_si256(_mm256_xor_si256(a_e2m3_u8x32, b_e2m3_u8x32), sign_mask_u8x32);
    __m256i negate_mask_b8x32 = _mm256_cmpeq_epi8(sign_combined_u8x32, sign_mask_u8x32);
    __m256i b_negated_i8x32 = _mm256_sub_epi8(_mm256_setzero_si256(), b_unsigned_u8x32);
    __m256i b_dot_i8x32 = _mm256_blendv_epi8(b_unsigned_u8x32, b_negated_i8x32, negate_mask_b8x32);

    // DPBUSD: a_unsigned[u8] × b_signed[i8] → i32 for dot product
    dot_i32x8 = _mm256_dpbusd_avx_epi32(dot_i32x8, a_unsigned_u8x32, b_dot_i8x32);
    // Norms: magnitude² is always positive, DPBUSD(unsigned, unsigned-as-signed) works since max=120 < 127
    a_norm_i32x8 = _mm256_dpbusd_avx_epi32(a_norm_i32x8, a_unsigned_u8x32, a_unsigned_u8x32);
    b_norm_i32x8 = _mm256_dpbusd_avx_epi32(b_norm_i32x8, b_unsigned_u8x32, b_unsigned_u8x32);

    if (count_scalars) goto nk_angular_e2m3_alder_cycle;

    nk_i32_t dot_i32 = nk_reduce_add_i32x8_haswell_(dot_i32x8);
    nk_i32_t a_norm_i32 = nk_reduce_add_i32x8_haswell_(a_norm_i32x8);
    nk_i32_t b_norm_i32 = nk_reduce_add_i32x8_haswell_(b_norm_i32x8);
    // The 256.0f factor cancels in the angular normalization ratio
    *result = nk_angular_normalize_f32_haswell_((nk_f32_t)dot_i32, (nk_f32_t)a_norm_i32, (nk_f32_t)b_norm_i32);

    return nk_success_k;
}

/** Squared Euclidean distance between two e2m3 vectors. */
NUMKONG_INLINE void nk_squared_distance_e2m3_alder_(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars,
                                                    nk_size_t count_scalars, nk_f32_t *result) {
    // Squared Euclidean distance for e2m3 using norm decomposition:
    // ||a-b||^2 = ||a||^2 + ||b||^2 - 2*dot(a,b)
    // Each value × 16 is exact integer, so result = integer_result / 256.0f
    //
    __m256i const lut_low_u8x32 = _mm256_set_epi8(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, 30, 28, 26,
                                                  24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    __m256i const lut_high_u8x32 = _mm256_set_epi8(120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32,
                                                   120, 112, 104, 96, 88, 80, 72, 64, 60, 56, 52, 48, 44, 40, 36, 32);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const magnitude_mask_u8x32 = _mm256_set1_epi8(0x1F);
    __m256i const half_select_u8x32 = _mm256_set1_epi8(0x10);
    __m256i const sign_mask_u8x32 = _mm256_set1_epi8(0x20);
    __m256i dot_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_i32x8 = _mm256_setzero_si256();
    __m256i a_e2m3_u8x32, b_e2m3_u8x32;

nk_sqeuclidean_e2m3_alder_cycle:
    if (count_scalars < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x32_haswell_(b_scalars, &b_vec, count_scalars);
        a_e2m3_u8x32 = a_vec.ymm;
        b_e2m3_u8x32 = b_vec.ymm;
        count_scalars = 0;
    }
    else {
        a_e2m3_u8x32 = _mm256_loadu_si256((__m256i const *)a_scalars);
        b_e2m3_u8x32 = _mm256_loadu_si256((__m256i const *)b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }

    // Decode a and b magnitudes via LUT
    __m256i a_magnitude_u8x32 = _mm256_and_si256(a_e2m3_u8x32, magnitude_mask_u8x32);
    __m256i a_shuffle_idx_u8x32 = _mm256_and_si256(a_magnitude_u8x32, nibble_mask_u8x32);
    __m256i a_high_sel_b8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(a_magnitude_u8x32, half_select_u8x32),
                                                 half_select_u8x32);
    __m256i a_unsigned_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_u8x32, a_shuffle_idx_u8x32),
                                                  _mm256_shuffle_epi8(lut_high_u8x32, a_shuffle_idx_u8x32),
                                                  a_high_sel_b8x32);

    __m256i b_magnitude_u8x32 = _mm256_and_si256(b_e2m3_u8x32, magnitude_mask_u8x32);
    __m256i b_shuffle_idx_u8x32 = _mm256_and_si256(b_magnitude_u8x32, nibble_mask_u8x32);
    __m256i b_high_sel_b8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(b_magnitude_u8x32, half_select_u8x32),
                                                 half_select_u8x32);
    __m256i b_unsigned_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_u8x32, b_shuffle_idx_u8x32),
                                                  _mm256_shuffle_epi8(lut_high_u8x32, b_shuffle_idx_u8x32),
                                                  b_high_sel_b8x32);

    // Signed dot product: combined sign from (a XOR b) & 0x20
    __m256i sign_combined_u8x32 = _mm256_and_si256(_mm256_xor_si256(a_e2m3_u8x32, b_e2m3_u8x32), sign_mask_u8x32);
    __m256i negate_mask_b8x32 = _mm256_cmpeq_epi8(sign_combined_u8x32, sign_mask_u8x32);
    __m256i b_negated_i8x32 = _mm256_sub_epi8(_mm256_setzero_si256(), b_unsigned_u8x32);
    __m256i b_dot_i8x32 = _mm256_blendv_epi8(b_unsigned_u8x32, b_negated_i8x32, negate_mask_b8x32);

    dot_i32x8 = _mm256_dpbusd_avx_epi32(dot_i32x8, a_unsigned_u8x32, b_dot_i8x32);
    a_norm_i32x8 = _mm256_dpbusd_avx_epi32(a_norm_i32x8, a_unsigned_u8x32, a_unsigned_u8x32);
    b_norm_i32x8 = _mm256_dpbusd_avx_epi32(b_norm_i32x8, b_unsigned_u8x32, b_unsigned_u8x32);

    if (count_scalars) goto nk_sqeuclidean_e2m3_alder_cycle;

    nk_i32_t dot_i32 = nk_reduce_add_i32x8_haswell_(dot_i32x8);
    nk_i32_t a_norm_i32 = nk_reduce_add_i32x8_haswell_(a_norm_i32x8);
    nk_i32_t b_norm_i32 = nk_reduce_add_i32x8_haswell_(b_norm_i32x8);
    // ||a-b||^2 = ||a||^2 + ||b||^2 - 2*dot(a,b), scaled by 256
    *result = (nk_f32_t)(a_norm_i32 + b_norm_i32 - 2 * dot_i32) / 256.0f;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e2m3_alder(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars,
                                                  nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e2m3_alder_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e2m3_alder(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e2m3_alder_(a, b, n, result);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(*result)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e3m2_alder(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars,
                                              nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Angular distance for e3m2 using dual-VPSHUFB LUT decode to i16 + VPDPWSSD norm decomposition.
    // Every e3m2 value × 16 is an exact integer (max magnitude 448), requiring i16.
    // VPDPWSSD replaces Haswell's VPMADDWD + VPADDD, saving one instruction per accumulation.
    //
    __m256i const lut_low_byte_first_u8x32 = _mm256_set_epi8(  //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0, //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __m256i const lut_low_byte_second_u8x32 = _mm256_set_epi8(                                                    //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32, //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const magnitude_mask_u8x32 = _mm256_set1_epi8(0x1F);
    __m256i const half_select_u8x32 = _mm256_set1_epi8(0x10);
    __m256i const sign_mask_u8x32 = _mm256_set1_epi8(0x20);
    __m256i const high_threshold_u8x32 = _mm256_set1_epi8(27);
    __m256i const ones_u8x32 = _mm256_set1_epi8(1);
    __m256i const ones_i16x16 = _mm256_set1_epi16(1);
    __m256i dot_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_i32x8 = _mm256_setzero_si256();
    __m256i a_e3m2_u8x32, b_e3m2_u8x32;

nk_angular_e3m2_alder_cycle:
    if (count_scalars < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x32_haswell_(b_scalars, &b_vec, count_scalars);
        a_e3m2_u8x32 = a_vec.ymm;
        b_e3m2_u8x32 = b_vec.ymm;
        count_scalars = 0;
    }
    else {
        a_e3m2_u8x32 = _mm256_loadu_si256((__m256i const *)a_scalars);
        b_e3m2_u8x32 = _mm256_loadu_si256((__m256i const *)b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }

    // Extract 5-bit magnitude, split into low 4 bits and bit 4
    __m256i a_magnitude_u8x32 = _mm256_and_si256(a_e3m2_u8x32, magnitude_mask_u8x32);
    __m256i b_magnitude_u8x32 = _mm256_and_si256(b_e3m2_u8x32, magnitude_mask_u8x32);
    __m256i a_shuffle_index_u8x32 = _mm256_and_si256(a_magnitude_u8x32, nibble_mask_u8x32);
    __m256i b_shuffle_index_u8x32 = _mm256_and_si256(b_magnitude_u8x32, nibble_mask_u8x32);
    __m256i a_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(a_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);
    __m256i b_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(b_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);

    // Dual VPSHUFB: lookup low bytes in both halves, blend based on bit 4
    __m256i a_low_byte_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_byte_first_u8x32, a_shuffle_index_u8x32),
                                                  _mm256_shuffle_epi8(lut_low_byte_second_u8x32, a_shuffle_index_u8x32),
                                                  a_high_select_u8x32);
    __m256i b_low_byte_u8x32 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_low_byte_first_u8x32, b_shuffle_index_u8x32),
                                                  _mm256_shuffle_epi8(lut_low_byte_second_u8x32, b_shuffle_index_u8x32),
                                                  b_high_select_u8x32);

    // High byte: 1 iff magnitude >= 28 (signed compare safe: 27 < 128)
    __m256i a_high_byte_u8x32 = _mm256_and_si256(_mm256_cmpgt_epi8(a_magnitude_u8x32, high_threshold_u8x32),
                                                 ones_u8x32);
    __m256i b_high_byte_u8x32 = _mm256_and_si256(_mm256_cmpgt_epi8(b_magnitude_u8x32, high_threshold_u8x32),
                                                 ones_u8x32);

    // Interleave low and high bytes into i16 (little-endian: low byte first)
    __m256i a_low_i16x16 = _mm256_unpacklo_epi8(a_low_byte_u8x32, a_high_byte_u8x32);
    __m256i a_high_i16x16 = _mm256_unpackhi_epi8(a_low_byte_u8x32, a_high_byte_u8x32);
    __m256i b_low_i16x16 = _mm256_unpacklo_epi8(b_low_byte_u8x32, b_high_byte_u8x32);
    __m256i b_high_i16x16 = _mm256_unpackhi_epi8(b_low_byte_u8x32, b_high_byte_u8x32);

    // Combined sign: (a ^ b) & 0x20, widen to i16 via unpack, create +1/-1 sign vector
    __m256i sign_combined_u8x32 = _mm256_and_si256(_mm256_xor_si256(a_e3m2_u8x32, b_e3m2_u8x32), sign_mask_u8x32);
    __m256i negate_mask_u8x32 = _mm256_cmpeq_epi8(sign_combined_u8x32, sign_mask_u8x32);
    __m256i negate_low_i16x16 = _mm256_unpacklo_epi8(negate_mask_u8x32, negate_mask_u8x32);
    __m256i negate_high_i16x16 = _mm256_unpackhi_epi8(negate_mask_u8x32, negate_mask_u8x32);
    __m256i sign_low_i16x16 = _mm256_or_si256(negate_low_i16x16, ones_i16x16);
    __m256i sign_high_i16x16 = _mm256_or_si256(negate_high_i16x16, ones_i16x16);
    __m256i b_signed_low_i16x16 = _mm256_sign_epi16(b_low_i16x16, sign_low_i16x16);
    __m256i b_signed_high_i16x16 = _mm256_sign_epi16(b_high_i16x16, sign_high_i16x16);

    // VPDPWSSD: i16 × i16 → i32 fused dot-product-accumulate (replaces VPMADDWD + VPADDD)
    dot_i32x8 = _mm256_dpwssd_avx_epi32(dot_i32x8, a_low_i16x16, b_signed_low_i16x16);
    dot_i32x8 = _mm256_dpwssd_avx_epi32(dot_i32x8, a_high_i16x16, b_signed_high_i16x16);
    a_norm_i32x8 = _mm256_dpwssd_avx_epi32(a_norm_i32x8, a_low_i16x16, a_low_i16x16);
    a_norm_i32x8 = _mm256_dpwssd_avx_epi32(a_norm_i32x8, a_high_i16x16, a_high_i16x16);
    b_norm_i32x8 = _mm256_dpwssd_avx_epi32(b_norm_i32x8, b_low_i16x16, b_low_i16x16);
    b_norm_i32x8 = _mm256_dpwssd_avx_epi32(b_norm_i32x8, b_high_i16x16, b_high_i16x16);

    if (count_scalars) goto nk_angular_e3m2_alder_cycle;

    nk_i32_t dot_i32 = nk_reduce_add_i32x8_haswell_(dot_i32x8);
    nk_i32_t a_norm_i32 = nk_reduce_add_i32x8_haswell_(a_norm_i32x8);
    nk_i32_t b_norm_i32 = nk_reduce_add_i32x8_haswell_(b_norm_i32x8);
    // The 256.0f factor cancels in the angular normalization ratio
    *result = nk_angular_normalize_f32_haswell_((nk_f32_t)dot_i32, (nk_f32_t)a_norm_i32, (nk_f32_t)b_norm_i32);

    return nk_success_k;
}

/** Squared Euclidean distance between two e3m2 vectors. */
NUMKONG_INLINE void nk_squared_distance_e3m2_alder_(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars,
                                                    nk_size_t count_scalars, nk_f32_t *result) {
    // Squared Euclidean distance for e3m2 via direct difference squaring.
    // Computes Σ(a_i − b_i)² using signed i16 subtraction + VPMADDWD self-multiply.
    // 2 VPMADDWDs per 32 elements (one per i16 half). 0 ULP.
    //
    __m256i const lut_low_byte_first_u8x32 = _mm256_set_epi8(  //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0, //
        28, 24, 20, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __m256i const lut_low_byte_second_u8x32 = _mm256_set_epi8(                                                    //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32, //
        (char)192, (char)128, 64, 0, (char)224, (char)192, (char)160, (char)128, 112, 96, 80, 64, 56, 48, 40, 32);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const magnitude_mask_u8x32 = _mm256_set1_epi8(0x1F);
    __m256i const half_select_u8x32 = _mm256_set1_epi8(0x10);
    __m256i const sign_mask_u8x32 = _mm256_set1_epi8(0x20);
    __m256i const high_threshold_u8x32 = _mm256_set1_epi8(27);
    __m256i const ones_u8x32 = _mm256_set1_epi8(1);
    __m256i const ones_i16x16 = _mm256_set1_epi16(1);
    __m256i sum_i32x8 = _mm256_setzero_si256();
    __m256i a_e3m2_u8x32, b_e3m2_u8x32;

nk_sqeuclidean_e3m2_alder_cycle:
    if (count_scalars < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x32_haswell_(b_scalars, &b_vec, count_scalars);
        a_e3m2_u8x32 = a_vec.ymm;
        b_e3m2_u8x32 = b_vec.ymm;
        count_scalars = 0;
    }
    else {
        a_e3m2_u8x32 = _mm256_loadu_si256((__m256i const *)a_scalars);
        b_e3m2_u8x32 = _mm256_loadu_si256((__m256i const *)b_scalars);
        a_scalars += 32, b_scalars += 32, count_scalars -= 32;
    }

    // Decode both to unsigned i16 via dual-VPSHUFB + interleave
    __m256i a_magnitude_u8x32 = _mm256_and_si256(a_e3m2_u8x32, magnitude_mask_u8x32);
    __m256i b_magnitude_u8x32 = _mm256_and_si256(b_e3m2_u8x32, magnitude_mask_u8x32);
    __m256i a_shuffle_index_u8x32 = _mm256_and_si256(a_magnitude_u8x32, nibble_mask_u8x32);
    __m256i b_shuffle_index_u8x32 = _mm256_and_si256(b_magnitude_u8x32, nibble_mask_u8x32);
    __m256i a_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(a_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);
    __m256i b_high_select_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(b_magnitude_u8x32, half_select_u8x32),
                                                    half_select_u8x32);
    __m256i a_low_bytes_u8x32 = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(lut_low_byte_first_u8x32, a_shuffle_index_u8x32),
        _mm256_shuffle_epi8(lut_low_byte_second_u8x32, a_shuffle_index_u8x32), a_high_select_u8x32);
    __m256i b_low_bytes_u8x32 = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(lut_low_byte_first_u8x32, b_shuffle_index_u8x32),
        _mm256_shuffle_epi8(lut_low_byte_second_u8x32, b_shuffle_index_u8x32), b_high_select_u8x32);
    __m256i a_high_bytes_u8x32 = _mm256_and_si256(_mm256_cmpgt_epi8(a_magnitude_u8x32, high_threshold_u8x32),
                                                  ones_u8x32);
    __m256i b_high_bytes_u8x32 = _mm256_and_si256(_mm256_cmpgt_epi8(b_magnitude_u8x32, high_threshold_u8x32),
                                                  ones_u8x32);
    __m256i a_low_i16x16 = _mm256_unpacklo_epi8(a_low_bytes_u8x32, a_high_bytes_u8x32);
    __m256i a_high_i16x16 = _mm256_unpackhi_epi8(a_low_bytes_u8x32, a_high_bytes_u8x32);
    __m256i b_low_i16x16 = _mm256_unpacklo_epi8(b_low_bytes_u8x32, b_high_bytes_u8x32);
    __m256i b_high_i16x16 = _mm256_unpackhi_epi8(b_low_bytes_u8x32, b_high_bytes_u8x32);

    // Apply signs individually
    __m256i a_negative_mask_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(a_e3m2_u8x32, sign_mask_u8x32), sign_mask_u8x32);
    __m256i b_negative_mask_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(b_e3m2_u8x32, sign_mask_u8x32), sign_mask_u8x32);
    __m256i a_sign_low_i16x16 = _mm256_or_si256(_mm256_unpacklo_epi8(a_negative_mask_u8x32, a_negative_mask_u8x32),
                                                ones_i16x16);
    __m256i a_sign_high_i16x16 = _mm256_or_si256(_mm256_unpackhi_epi8(a_negative_mask_u8x32, a_negative_mask_u8x32),
                                                 ones_i16x16);
    __m256i b_sign_low_i16x16 = _mm256_or_si256(_mm256_unpacklo_epi8(b_negative_mask_u8x32, b_negative_mask_u8x32),
                                                ones_i16x16);
    __m256i b_sign_high_i16x16 = _mm256_or_si256(_mm256_unpackhi_epi8(b_negative_mask_u8x32, b_negative_mask_u8x32),
                                                 ones_i16x16);
    __m256i a_signed_low_i16x16 = _mm256_sign_epi16(a_low_i16x16, a_sign_low_i16x16);
    __m256i a_signed_high_i16x16 = _mm256_sign_epi16(a_high_i16x16, a_sign_high_i16x16);
    __m256i b_signed_low_i16x16 = _mm256_sign_epi16(b_low_i16x16, b_sign_low_i16x16);
    __m256i b_signed_high_i16x16 = _mm256_sign_epi16(b_high_i16x16, b_sign_high_i16x16);

    // Direct difference squaring: (a−b)² via VPMADDWD
    __m256i diff_low_i16x16 = _mm256_sub_epi16(a_signed_low_i16x16, b_signed_low_i16x16);
    __m256i diff_high_i16x16 = _mm256_sub_epi16(a_signed_high_i16x16, b_signed_high_i16x16);
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, _mm256_madd_epi16(diff_low_i16x16, diff_low_i16x16));
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, _mm256_madd_epi16(diff_high_i16x16, diff_high_i16x16));

    if (count_scalars) goto nk_sqeuclidean_e3m2_alder_cycle;

    *result = (nk_f32_t)nk_reduce_add_i32x8_haswell_(sum_i32x8) / 256.0f;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e3m2_alder(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars,
                                                  nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e3m2_alder_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e3m2_alder(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e3m2_alder_(a, b, n, result);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(*result)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e2m1_alder(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n,
                                                  nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256i const lut_i8x32 = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, //
                                               0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i sum_i32x8 = _mm256_setzero_si256();
    nk_b256_vec_t a_vec, b_vec;

nk_sqeuclidean_e2m1_alder_cycle:
    if (n < 64) {
        nk_partial_load_b4x64_haswell_(a, &a_vec, n);
        nk_partial_load_b4x64_haswell_(b, &b_vec, n);
        n = 0;
    }
    else {
        nk_load_b256_haswell_(a, &a_vec);
        nk_load_b256_haswell_(b, &b_vec);
        a += 32, b += 32, n -= 64;
    }
    __m256i const a_high_u8x32 = _mm256_and_si256(_mm256_srli_epi16(a_vec.ymm, 4), nibble_mask_u8x32);
    __m256i const b_high_u8x32 = _mm256_and_si256(_mm256_srli_epi16(b_vec.ymm, 4), nibble_mask_u8x32);
    __m256i low_i8x32 = _mm256_sub_epi8(_mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(a_vec.ymm, nibble_mask_u8x32)),
                                        _mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(b_vec.ymm, nibble_mask_u8x32)));
    __m256i high_i8x32 = _mm256_sub_epi8(_mm256_shuffle_epi8(lut_i8x32, a_high_u8x32),
                                         _mm256_shuffle_epi8(lut_i8x32, b_high_u8x32));
    low_i8x32 = _mm256_abs_epi8(low_i8x32), high_i8x32 = _mm256_abs_epi8(high_i8x32);
    sum_i32x8 = _mm256_dpbusd_avx_epi32(sum_i32x8, low_i8x32, low_i8x32);
    sum_i32x8 = _mm256_dpbusd_avx_epi32(sum_i32x8, high_i8x32, high_i8x32);
    if (n) goto nk_sqeuclidean_e2m1_alder_cycle;

    // Doubled operands make every squared difference 4× too large
    *result = (nk_f32_t)(nk_u32_t)nk_reduce_add_i32x8_haswell_(sum_i32x8) * 0.25f;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_ALDER

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_ALDER_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIAL_ALDER_H
