/**
 *  @file include/numkong/spatial/svebfdot.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SIMD-accelerated spatial similarity measures for SVE BF16.
 *
 *  @sa c/numkong/spatial.h
 *
 *  @section spatial_svebfdot_instructions ARM SVE+BF16 Instructions
 *
 *  @verbatim
 *  Intrinsic      Instruction                V1
 *  svld1_bf16     LD1H (Z.H, P/Z, [Xn])      4-6cy @ 2p
 *  svld1_u16      LD1H (Z.H, P/Z, [Xn])      4-6cy @ 2p
 *  svbfdot_f32    BFDOT (Z.S, Z.H, Z.H)      4cy @ 2p
 *  svmla_f32_x    FMLA (Z.S, P/M, Z.S, Z.S)  4cy @ 2p
 *  svsub_f32_x    FSUB (Z.S, P/M, Z.S, Z.S)  3cy @ 2p
 *  svaddv_f32     FADDV (S, P, Z.S)          6cy @ 1p
 *  svunpklo_u32   UUNPKLO (Z.S, Z.H)         2cy @ 2p
 *  svunpkhi_u32   UUNPKHI (Z.S, Z.H)         2cy @ 2p
 *  svlsl_n_u32_x  LSL (Z.S, P/M, Z.S, #imm)  2cy @ 2p
 *  svwhilelt_b16  WHILELT (P.H, Xn, Xm)      2cy @ 1p
 *  svwhilelt_b32  WHILELT (P.S, Xn, Xm)      2cy @ 1p
 *  svcnth         CNTH (Xd)                  1cy @ 2p
 *  @endverbatim
 *
 *  SVE vector widths vary across implementations: Graviton3 uses 256-bit, while Graviton4/5 and
 *  Apple M4+ use 128-bit. Code using svcntb() adapts automatically, but wider vectors process more
 *  elements per iteration with identical latencies.
 *
 *  The BFDOT instruction fuses two BF16 multiplications with FP32 accumulation, providing efficient
 *  BF16 dot products without explicit conversion overhead.
 */
#ifndef NUMKONG_SPATIAL_SVEBFDOT_H
#define NUMKONG_SPATIAL_SVEBFDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_SVEBFDOT_

#include "numkong/types.h"        // `nk_f32_t`
#include "numkong/reduce/sve.h"   // `nk_svaddv_f64_`
#include "numkong/spatial/neon.h" // `nk_angular_normalize_f32_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+sve+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+sve+bf16")
#endif

/** Sums the squared differences of @p n BF16 pairs, widened to F32. */
NUMKONG_INLINE void nk_squared_distance_bf16_svebfdot_(nk_bf16_t const *a_enum, nk_bf16_t const *b_enum, nk_size_t n,
                                                       nk_f32_t *result) {
    nk_size_t i = 0;
    svfloat32_t d2_low_f32x = svdupq_n_f32(0.f, 0.f, 0.f, 0.f);
    svfloat32_t d2_high_f32x = svdupq_n_f32(0.f, 0.f, 0.f, 0.f);
    nk_u16_t const *a = (nk_u16_t const *)(a_enum);
    nk_u16_t const *b = (nk_u16_t const *)(b_enum);
    do {
        svbool_t predicate_b16x = svwhilelt_b16_u64(i, n);
        svuint16_t a_u16x = svld1_u16(predicate_b16x, a + i);
        svuint16_t b_u16x = svld1_u16(predicate_b16x, b + i);

        // There is no `bf16` subtraction in SVE, so we need to convert to `u32` and shift.
        svbool_t predicate_low_b32x = svwhilelt_b32_u64(i, n);
        svbool_t predicate_high_b32x = svwhilelt_b32_u64(i + svcnth() / 2, n);
        svfloat32_t a_low_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(predicate_low_b32x, svunpklo_u32(a_u16x), 16));
        svfloat32_t a_high_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(predicate_high_b32x, svunpkhi_u32(a_u16x), 16));
        svfloat32_t b_low_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(predicate_low_b32x, svunpklo_u32(b_u16x), 16));
        svfloat32_t b_high_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(predicate_high_b32x, svunpkhi_u32(b_u16x), 16));

        svfloat32_t a_minus_b_low_f32x = svsub_f32_x(predicate_low_b32x, a_low_f32x, b_low_f32x);
        svfloat32_t a_minus_b_high_f32x = svsub_f32_x(predicate_high_b32x, a_high_f32x, b_high_f32x);
        d2_low_f32x = svmla_f32_m(predicate_low_b32x, d2_low_f32x, a_minus_b_low_f32x, a_minus_b_low_f32x);
        d2_high_f32x = svmla_f32_m(predicate_high_b32x, d2_high_f32x, a_minus_b_high_f32x, a_minus_b_high_f32x);
        i += svcnth();
    } while (i < n);
    nk_f32_t d2_low = nk_svaddv_f32_(svptrue_b32(), d2_low_f32x);
    nk_f32_t d2_high = nk_svaddv_f32_(svptrue_b32(), d2_high_f32x);
    nk_f32_t d2 = d2_low + d2_high;
    *result = d2;
}

#if NUMKONG_TARGET_SVEBFDOT
#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_sqeuclidean_bf16_svebfdot(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_bf16_svebfdot_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_bf16_svebfdot(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                   nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t distance_sq;
    nk_squared_distance_bf16_svebfdot_(a, b, n, &distance_sq);
    *result = nk_euclidean_recompute_bf16_serial_(a, b, n, vget_lane_f32(vsqrt_f32(vdup_n_f32(distance_sq)), 0));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_bf16_svebfdot(nk_bf16_t const *a_enum, nk_bf16_t const *b_enum, nk_size_t n,
                                                 nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t i = 0;
    svfloat32_t ab_f32x = svdupq_n_f32(0.f, 0.f, 0.f, 0.f);
    svfloat32_t a2_f32x = svdupq_n_f32(0.f, 0.f, 0.f, 0.f);
    svfloat32_t b2_f32x = svdupq_n_f32(0.f, 0.f, 0.f, 0.f);
    nk_bf16_for_arm_simd_t const *a = (nk_bf16_for_arm_simd_t const *)(a_enum);
    nk_bf16_for_arm_simd_t const *b = (nk_bf16_for_arm_simd_t const *)(b_enum);
    do {
        svbool_t predicate_b16x = svwhilelt_b16_u64(i, n);
        svbfloat16_t a_bf16x = svld1_bf16(predicate_b16x, a + i);
        svbfloat16_t b_bf16x = svld1_bf16(predicate_b16x, b + i);
        ab_f32x = svbfdot_f32(ab_f32x, a_bf16x, b_bf16x);
        a2_f32x = svbfdot_f32(a2_f32x, a_bf16x, a_bf16x);
        b2_f32x = svbfdot_f32(b2_f32x, b_bf16x, b_bf16x);
        i += svcnth();
    } while (i < n);

    nk_f32_t ab = nk_svaddv_f32_(svptrue_b32(), ab_f32x);
    nk_f32_t a2 = nk_svaddv_f32_(svptrue_b32(), a2_f32x);
    nk_f32_t b2 = nk_svaddv_f32_(svptrue_b32(), b2_f32x);
    *result = nk_angular_recompute_bf16_serial_(a_enum, b_enum, n, a2, b2, nk_angular_normalize_f32_neon_(ab, a2, b2));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

#endif // NUMKONG_TARGET_SVEBFDOT

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_SVEBFDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIAL_SVEBFDOT_H
