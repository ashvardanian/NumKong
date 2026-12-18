/**
 *  @file include/numkong/dot/rvvbb.h
 *  @author Ash Vardanian
 *  @date February 22, 2026
 *  @brief SIMD-accelerated dot products for RISC-V with Zvbb.
 *
 *  @sa c/numkong/dot.h
 *
 *  Zvbb, the Vector Basic Bit-manipulation extension, adds a per-element popcount, <tt>vcpop.v</tt>, which
 *  replaces the 11-instruction SWAR sequence with one instruction. Only @c nk_dot_u1_rvvbb
 *  benefits, as it needs a byte-level popcount of AND results.
 *
 *  Requires RVV 1.0 with Zvbb, from GCC 14 or Clang 18.
 */
#ifndef NUMKONG_DOT_RVVBB_H
#define NUMKONG_DOT_RVVBB_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVVBB_

#include "numkong/types.h"     // `nk_size_t`
#include "numkong/set/rvvbb.h" // `nk_popcount_u8m4_rvvbb_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_RVVBB // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_DOT
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v,+zvbb"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v,+zvbb")
#endif

NUMKONG_API nk_status_t nk_dot_u1_rvvbb(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t count_bytes = n_bits / NUMKONG_BITS_PER_BYTE;

    vuint32m1_t sum_u32m1 = __riscv_vmv_v_x_u32m1(0, 1);

    nk_size_t i = 0;
    for (nk_size_t vector_length; i + 1 <= count_bytes; i += vector_length) {
        vector_length = __riscv_vsetvl_e8m4(count_bytes - i);

        // Load and AND to find shared bits (dot product of binary vectors)
        vuint8m4_t a_u8m4 = __riscv_vle8_v_u8m4(a + i, vector_length);
        vuint8m4_t b_u8m4 = __riscv_vle8_v_u8m4(b + i, vector_length);
        vuint8m4_t and_u8m4 = __riscv_vand_vv_u8m4(a_u8m4, b_u8m4, vector_length);

        // Native per-element popcount via Zvbb (1 instruction vs 11 SWAR)
        vuint8m4_t popcount_u8m4 = nk_popcount_u8m4_rvvbb_(and_u8m4);

        // Widen to u16 and accumulate via widening reduction sum
        vuint16m8_t popcount_u16m8 = __riscv_vwaddu_vx_u16m8(popcount_u8m4, 0, vector_length);
        sum_u32m1 = __riscv_vwredsumu_vs_u16m8_u32m1(popcount_u16m8, sum_u32m1, vector_length);
    }

    *result = __riscv_vmv_x_s_u32m1_u32(sum_u32m1);
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_DOT
#endif // NUMKONG_TARGET_RVVBB

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVVBB_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_DOT_RVVBB_H
