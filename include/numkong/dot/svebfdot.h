/**
 *  @file include/numkong/dot/svebfdot.h
 *  @author Ash Vardanian
 *  @date March 16, 2026
 *  @brief SIMD-accelerated dot products for SVE BF16.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_svebfdot_instructions ARM SVE+BF16 Instructions
 *
 *  @verbatim
 *  Intrinsic      Instruction            V1
 *  svld1_bf16     LD1H (Z.H, P/Z, [Xn])  4-6cy @ 2p
 *  svbfdot_f32    BFDOT (Z.S, Z.H, Z.H)  4cy @ 2p
 *  svaddv_f32     FADDV (S, P, Z.S)      6cy @ 1p
 *  svdup_f32      DUP (Z.S, #imm)        1cy @ 2p
 *  svwhilelt_b16  WHILELT (P.H, Xn, Xm)  2cy @ 1p
 *  svcnth         CNTH (Xd)              1cy @ 2p
 *  @endverbatim
 *
 *  SVE vector widths vary across implementations: Graviton3 uses 256-bit, while Graviton4/5 and
 *  Apple M4+ use 128-bit. Code using svcnth() adapts automatically, but wider vectors process more
 *  elements per iteration with identical latencies.
 *
 *  The BFDOT instruction fuses two BF16 multiplications with FP32 accumulation per lane, providing
 *  4x the throughput of convert-then-FMA sequences. Each BFDOT processes pairs of BF16 values,
 *  accumulating directly into FP32 without explicit conversion.
 */
#ifndef NUMKONG_DOT_SVEBFDOT_H
#define NUMKONG_DOT_SVEBFDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_SVEBFDOT_

#include "numkong/types.h"      // `nk_size_t`
#include "numkong/reduce/sve.h" // `nk_svaddv_f64_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_SVEBFDOT // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_DOT
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+sve+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+sve+bf16")
#endif

NUMKONG_API nk_status_t nk_dot_bf16_svebfdot(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                             nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t idx_scalars = 0;
    svfloat32_t sum_f32x = svdup_f32(0);
    nk_bf16_for_arm_simd_t const *a = (nk_bf16_for_arm_simd_t const *)(a_scalars);
    nk_bf16_for_arm_simd_t const *b = (nk_bf16_for_arm_simd_t const *)(b_scalars);
    do {
        svbool_t predicate_b16x = svwhilelt_b16_u64(idx_scalars, count_scalars);
        svbfloat16_t a_bf16x = svld1_bf16(predicate_b16x, a + idx_scalars);
        svbfloat16_t b_bf16x = svld1_bf16(predicate_b16x, b + idx_scalars);
        sum_f32x = svbfdot_f32(sum_f32x, a_bf16x, b_bf16x);
        idx_scalars += svcnth();
    } while (idx_scalars < count_scalars);
    *result = nk_svaddv_f32_(svptrue_b32(), sum_f32x);
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_DOT
#endif // NUMKONG_TARGET_SVEBFDOT

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_SVEBFDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOT_SVEBFDOT_H
