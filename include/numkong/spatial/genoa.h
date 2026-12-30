/**
 *  @file include/numkong/spatial/genoa.h
 *  @author Ash Vardanian
 *  @date June 4, 2024
 *  @brief SIMD-accelerated spatial similarity measures for Genoa.
 *
 *  @sa c/numkong/spatial.h
 */
#ifndef NUMKONG_SPATIAL_GENOA_H
#define NUMKONG_SPATIAL_GENOA_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_GENOA_

#include "numkong/types.h"           // `nk_bf16_t`
#include "numkong/spatial/haswell.h" // `nk_angular_normalize_f32_haswell_`
#include "numkong/reduce/skylake.h"  // `nk_reduce_add_f32x16_skylake_`
#include "numkong/cast/icelake.h"    // `nk_e4m3x32_to_bf16x32_icelake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512bf16", "f16c", "fma", "bmi", "bmi2")
#endif

/** Squared Euclidean distance between two bf16 vectors, squaring F32 differences, as a² + b² − 2ab
 *  cancels for close vectors. */
NUMKONG_INLINE void nk_squared_distance_bf16_genoa_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                    nk_f32_t *result) {
    __m512 distance_sq_even_f32x16 = _mm512_setzero_ps();
    __m512 distance_sq_odd_f32x16 = _mm512_setzero_ps();
    __m512i const mask_high_u32x16 = _mm512_set1_epi32((int)0xFFFF0000);
    __m512i a_bf16x32, b_bf16x32;

nk_sqeuclidean_bf16_genoa_cycle:
    if (n < 32) {
        __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, n);
        a_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, a);
        b_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, b);
        n = 0;
    }
    else {
        a_bf16x32 = _mm512_loadu_epi16(a);
        b_bf16x32 = _mm512_loadu_epi16(b);
        a += 32, b += 32, n -= 32;
    }
    __m512 const diff_even_f32x16 = _mm512_sub_ps(_mm512_castsi512_ps(_mm512_slli_epi32(a_bf16x32, 16)),
                                                  _mm512_castsi512_ps(_mm512_slli_epi32(b_bf16x32, 16)));
    distance_sq_even_f32x16 = _mm512_fmadd_ps(diff_even_f32x16, diff_even_f32x16, distance_sq_even_f32x16);
    __m512 const diff_odd_f32x16 = _mm512_sub_ps(_mm512_castsi512_ps(_mm512_and_si512(a_bf16x32, mask_high_u32x16)),
                                                 _mm512_castsi512_ps(_mm512_and_si512(b_bf16x32, mask_high_u32x16)));
    distance_sq_odd_f32x16 = _mm512_fmadd_ps(diff_odd_f32x16, diff_odd_f32x16, distance_sq_odd_f32x16);
    if (n) goto nk_sqeuclidean_bf16_genoa_cycle;

    *result = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(distance_sq_even_f32x16, distance_sq_odd_f32x16));
}

#if NUMKONG_TARGET_GENOA
#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_sqeuclidean_bf16_genoa(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_bf16_genoa_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_bf16_genoa(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t distance_sq;
    nk_squared_distance_bf16_genoa_(a, b, n, &distance_sq);
    *result = nk_euclidean_recompute_bf16_serial_(a, b, n, _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(distance_sq))));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_bf16_genoa(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_bf16_t const *const a_row = a, *const b_row = b;
    nk_size_t const depth = n;
    __m512 dot_product_f32x16 = _mm512_setzero_ps();
    __m512 a_norm_sq_f32x16 = _mm512_setzero_ps();
    __m512 b_norm_sq_f32x16 = _mm512_setzero_ps();
    __m512i a_bf16x32, b_bf16x32;

nk_angular_bf16_genoa_cycle:
    if (n < 32) {
        __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, n);
        a_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, a);
        b_bf16x32 = _mm512_maskz_loadu_epi16(mask_m32, b);
        n = 0;
    }
    else {
        a_bf16x32 = _mm512_loadu_epi16(a);
        b_bf16x32 = _mm512_loadu_epi16(b);
        a += 32, b += 32, n -= 32;
    }
    dot_product_f32x16 = _mm512_dpbf16_ps(dot_product_f32x16, nk_m512bh_from_m512i_(a_bf16x32),
                                          nk_m512bh_from_m512i_(b_bf16x32));
    a_norm_sq_f32x16 = _mm512_dpbf16_ps(a_norm_sq_f32x16, nk_m512bh_from_m512i_(a_bf16x32),
                                        nk_m512bh_from_m512i_(a_bf16x32));
    b_norm_sq_f32x16 = _mm512_dpbf16_ps(b_norm_sq_f32x16, nk_m512bh_from_m512i_(b_bf16x32),
                                        nk_m512bh_from_m512i_(b_bf16x32));
    if (n) goto nk_angular_bf16_genoa_cycle;

    nk_f32_t dot_product_f32 = nk_reduce_add_f32x16_skylake_(dot_product_f32x16);
    nk_f32_t a_norm_sq_f32 = nk_reduce_add_f32x16_skylake_(a_norm_sq_f32x16);
    nk_f32_t b_norm_sq_f32 = nk_reduce_add_f32x16_skylake_(b_norm_sq_f32x16);
    *result = nk_angular_recompute_bf16_serial_(
        a_row, b_row, depth, a_norm_sq_f32, b_norm_sq_f32,
        nk_angular_normalize_f32_haswell_(dot_product_f32, a_norm_sq_f32, b_norm_sq_f32));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

#endif // NUMKONG_TARGET_GENOA

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_GENOA_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIAL_GENOA_H
