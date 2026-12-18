/**
 *  @file include/numkong/dot/svesdot.h
 *  @author Ash Vardanian
 *  @date April 3, 2026
 *  @brief SIMD-accelerated dot products for SVE SDOT.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_svesdot_instructions ARM SVE+DotProd Instructions
 *
 *  @verbatim
 *  Intrinsic      Instruction             V1
 *  svld1_s8       LD1B (Z.B, P/Z, [Xn])   4-6cy @ 2p
 *  svld1_u8       LD1B (Z.B, P/Z, [Xn])   4-6cy @ 2p
 *  svdot_s32      SDOT (Z.S, Z.B, Z.B)    3cy @ 2p
 *  svdot_u32      UDOT (Z.S, Z.B, Z.B)    3cy @ 2p
 *  svaddv_s32     SADDV (D, P, Z.S)       6cy @ 1p
 *  svaddv_u32     UADDV (D, P, Z.S)       6cy @ 1p
 *  svdup_s32      DUP (Z.S, #imm)         1cy @ 2p
 *  svwhilelt_b8   WHILELT (P.B, Xn, Xm)   2cy @ 1p
 *  svcntb         CNTB (Xd)               1cy @ 2p
 *  @endverbatim
 *
 *  SVE vector widths vary across implementations: Graviton3 uses 256-bit, while Graviton4/5 and
 *  Apple M4+ use 128-bit. Code using svcntb() adapts automatically, but wider vectors process more
 *  elements per iteration with identical latencies.
 *
 *  The SDOT/UDOT instructions fuse four int8 multiplications with int32 accumulation per lane,
 *  providing the same 4-way dot product as NEON SDOT but with scalable vector widths.
 *  On 256-bit SVE, this processes 32 int8 elements per instruction vs NEON's fixed 16.
 */
#ifndef NUMKONG_DOT_SVESDOT_H
#define NUMKONG_DOT_SVESDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_SVESDOT_

#include "numkong/types.h"      // `nk_size_t`
#include "numkong/reduce/sve.h" // `nk_svaddv_f64_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_SVESDOT // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_DOT
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+sve+dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+sve+dotprod")
#endif

NUMKONG_API nk_status_t nk_dot_i8_svesdot(nk_i8_t const *a_scalars, nk_i8_t const *b_scalars, nk_size_t count_scalars,
                                          nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t idx_scalars = 0;
    svint32_t sum_i32x = svdup_s32(0);
    do {
        svbool_t predicate_b8x = svwhilelt_b8_u64(idx_scalars, count_scalars);
        svint8_t a_i8x = svld1_s8(predicate_b8x, a_scalars + idx_scalars);
        svint8_t b_i8x = svld1_s8(predicate_b8x, b_scalars + idx_scalars);
        sum_i32x = svdot_s32(sum_i32x, a_i8x, b_i8x);
        idx_scalars += svcntb();
    } while (idx_scalars < count_scalars);
    *result = (nk_i32_t)nk_svaddv_s32_(svptrue_b32(), sum_i32x);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u8_svesdot(nk_u8_t const *a_scalars, nk_u8_t const *b_scalars, nk_size_t count_scalars,
                                          nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t idx_scalars = 0;
    svuint32_t sum_u32x = svdup_u32(0);
    do {
        svbool_t predicate_b8x = svwhilelt_b8_u64(idx_scalars, count_scalars);
        svuint8_t a_u8x = svld1_u8(predicate_b8x, a_scalars + idx_scalars);
        svuint8_t b_u8x = svld1_u8(predicate_b8x, b_scalars + idx_scalars);
        sum_u32x = svdot_u32(sum_u32x, a_u8x, b_u8x);
        idx_scalars += svcntb();
    } while (idx_scalars < count_scalars);
    *result = (nk_u32_t)nk_svaddv_u32_(svptrue_b32(), sum_u32x);
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_DOT
#endif // NUMKONG_TARGET_SVESDOT

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_SVESDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOT_SVESDOT_H
