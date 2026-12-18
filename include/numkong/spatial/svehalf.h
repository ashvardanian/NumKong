/**
 *  @file include/numkong/spatial/svehalf.h
 *  @author Ash Vardanian
 *  @date April 3, 2023
 *  @brief SIMD-accelerated spatial similarity measures for SVE FP16.
 *
 *  @sa c/numkong/spatial.h
 *
 *  @section spatial_svehalf_instructions ARM SVE+FP16 Instructions
 *
 *  @verbatim
 *  Intrinsic      Instruction                V1
 *  svld1_f16      LD1H (Z.H, P/Z, [Xn])      4-6cy @ 2p
 *  svsub_f16_x    FSUB (Z.H, P/M, Z.H, Z.H)  3cy @ 2p
 *  svmla_f16_x    FMLA (Z.H, P/M, Z.H, Z.H)  4cy @ 2p
 *  svaddv_f16     FADDV (H, P, Z.H)          6cy @ 1p
 *  svdupq_n_f16   DUP (Z.H, #imm)            1cy @ 2p
 *  svwhilelt_b16  WHILELT (P.H, Xn, Xm)      2cy @ 1p
 *  svptrue_b16    PTRUE (P.H, pattern)       1cy @ 2p
 *  svcnth         CNTH (Xd)                  1cy @ 2p
 *  @endverbatim
 *
 *  SVE vector widths vary across implementations: Graviton3 uses 256-bit, while Graviton4/5 and
 *  Apple M4+ use 128-bit. Code using svcntb() adapts automatically, but wider vectors process more
 *  elements per iteration with identical latencies.
 *
 *  FP16 spatial operations trade precision for throughput, processing twice as many elements per
 *  cycle, particularly effective for embedding similarity in ML applications.
 */
#ifndef NUMKONG_SPATIAL_SVEHALF_H
#define NUMKONG_SPATIAL_SVEHALF_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_SVEHALF_

#include "numkong/types.h"        // `nk_size_t`
#include "numkong/reduce/sve.h"   // `nk_svaddv_f64_`
#include "numkong/spatial/neon.h" // `nk_angular_normalize_f32_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+sve+fp16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+sve+fp16")
#endif

/** Sums the squared differences of @p n F16 pairs, widened to F32. */
NUMKONG_INLINE void nk_squared_distance_f16_svehalf_(nk_f16_t const *a_enum, nk_f16_t const *b_enum, nk_size_t n,
                                                     nk_f32_t *result) {
    nk_size_t i = 0;
    svfloat32_t d2_f32x = svdup_n_f32(0.0f);
    nk_f16_for_arm_simd_t const *a = (nk_f16_for_arm_simd_t const *)(a_enum);
    nk_f16_for_arm_simd_t const *b = (nk_f16_for_arm_simd_t const *)(b_enum);
    do {
        svbool_t predicate_b16x = svwhilelt_b16_u64(i, n);
        svfloat16_t a_f16x = svld1_f16(predicate_b16x, a + i);
        svfloat16_t b_f16x = svld1_f16(predicate_b16x, b + i);
        nk_size_t remaining = n - i < svcnth() ? n - i : svcnth();

        // SVE `svcvt_f32_f16_x` widens only even-indexed f16 elements (0, 2, 4, ...),
        // so we need two passes: one on the original vector (even elements) and one on
        // a vector shifted by one position via `svext` (odd elements become even).
        svbool_t pred_even_b32x = svwhilelt_b32_u64(0u, (remaining + 1) / 2);
        svfloat32_t a_even_f32x = svcvt_f32_f16_x(pred_even_b32x, a_f16x);
        svfloat32_t b_even_f32x = svcvt_f32_f16_x(pred_even_b32x, b_f16x);
        svfloat32_t diff_even_f32x = svsub_f32_x(pred_even_b32x, a_even_f32x, b_even_f32x);
        d2_f32x = svmla_f32_m(pred_even_b32x, d2_f32x, diff_even_f32x, diff_even_f32x);

        svbool_t pred_odd_b32x = svwhilelt_b32_u64(0u, remaining / 2);
        svfloat32_t a_odd_f32x = svcvt_f32_f16_x(pred_odd_b32x, svext_f16(a_f16x, a_f16x, 1));
        svfloat32_t b_odd_f32x = svcvt_f32_f16_x(pred_odd_b32x, svext_f16(b_f16x, b_f16x, 1));
        svfloat32_t diff_odd_f32x = svsub_f32_x(pred_odd_b32x, a_odd_f32x, b_odd_f32x);
        d2_f32x = svmla_f32_m(pred_odd_b32x, d2_f32x, diff_odd_f32x, diff_odd_f32x);

        i += svcnth();
    } while (i < n);
    *result = nk_svaddv_f32_(svptrue_b32(), d2_f32x);
}

#if NUMKONG_TARGET_SVEHALF
#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_sqeuclidean_f16_svehalf(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f16_svehalf_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f16_svehalf(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f16_svehalf_(a, b, n, result);
    *result = vget_lane_f32(vsqrt_f32(vdup_n_f32(*result)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f16_svehalf(nk_f16_t const *a_enum, nk_f16_t const *b_enum, nk_size_t n,
                                               nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t i = 0;
    svfloat32_t ab_f32x = svdup_n_f32(0.0f);
    svfloat32_t a2_f32x = svdup_n_f32(0.0f);
    svfloat32_t b2_f32x = svdup_n_f32(0.0f);
    nk_f16_for_arm_simd_t const *a = (nk_f16_for_arm_simd_t const *)(a_enum);
    nk_f16_for_arm_simd_t const *b = (nk_f16_for_arm_simd_t const *)(b_enum);
    do {
        svbool_t predicate_b16x = svwhilelt_b16_u64(i, n);
        svfloat16_t a_f16x = svld1_f16(predicate_b16x, a + i);
        svfloat16_t b_f16x = svld1_f16(predicate_b16x, b + i);
        nk_size_t remaining = n - i < svcnth() ? n - i : svcnth();

        // Even-indexed f16 elements (0, 2, 4, ...)
        svbool_t pred_even_b32x = svwhilelt_b32_u64(0u, (remaining + 1) / 2);
        svfloat32_t a_even_f32x = svcvt_f32_f16_x(pred_even_b32x, a_f16x);
        svfloat32_t b_even_f32x = svcvt_f32_f16_x(pred_even_b32x, b_f16x);
        ab_f32x = svmla_f32_m(pred_even_b32x, ab_f32x, a_even_f32x, b_even_f32x);
        a2_f32x = svmla_f32_m(pred_even_b32x, a2_f32x, a_even_f32x, a_even_f32x);
        b2_f32x = svmla_f32_m(pred_even_b32x, b2_f32x, b_even_f32x, b_even_f32x);

        // Odd-indexed f16 elements (1, 3, 5, ...) via svext shift-by-1
        svbool_t pred_odd_b32x = svwhilelt_b32_u64(0u, remaining / 2);
        svfloat32_t a_odd_f32x = svcvt_f32_f16_x(pred_odd_b32x, svext_f16(a_f16x, a_f16x, 1));
        svfloat32_t b_odd_f32x = svcvt_f32_f16_x(pred_odd_b32x, svext_f16(b_f16x, b_f16x, 1));
        ab_f32x = svmla_f32_m(pred_odd_b32x, ab_f32x, a_odd_f32x, b_odd_f32x);
        a2_f32x = svmla_f32_m(pred_odd_b32x, a2_f32x, a_odd_f32x, a_odd_f32x);
        b2_f32x = svmla_f32_m(pred_odd_b32x, b2_f32x, b_odd_f32x, b_odd_f32x);

        i += svcnth();
    } while (i < n);

    nk_f32_t ab_f32 = nk_svaddv_f32_(svptrue_b32(), ab_f32x);
    nk_f32_t a2_f32 = nk_svaddv_f32_(svptrue_b32(), a2_f32x);
    nk_f32_t b2_f32 = nk_svaddv_f32_(svptrue_b32(), b2_f32x);
    *result = nk_angular_normalize_f32_neon_(ab_f32, a2_f32, b2_f32);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

#endif // NUMKONG_TARGET_SVEHALF

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_SVEHALF_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIAL_SVEHALF_H
