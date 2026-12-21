/**
 *  @file include/numkong/spatial/rvvbb.h
 *  @author Ash Vardanian
 *  @date December 21, 2026
 *  @brief Squared Euclidean distance over packed bits on RISC-V with Zvbb.
 *
 *  @sa c/numkong/spatial.h
 *
 *  Each differing bit contributes one, so @c vcpop.v counts the squared differences.
 */
#ifndef NUMKONG_SPATIAL_RVVBB_H
#define NUMKONG_SPATIAL_RVVBB_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVVBB_

#include "numkong/types.h"     // `nk_u1x8_t`
#include "numkong/dot/rvvbb.h" // `nk_popcount_u8m4_rvvbb_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_RVVBB // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v,+zvbb"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v,+zvbb")
#endif

NUMKONG_API nk_status_t nk_sqeuclidean_u1_rvvbb(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n, nk_u32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t count_bytes = n / NUMKONG_BITS_PER_BYTE;

    vuint32m1_t sum_u32m1 = __riscv_vmv_v_x_u32m1(0, 1);
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e8m4();

    nk_size_t i = 0;
    while (i < count_bytes) {
        // U8 lanes hold 31 strips of popcounts, up to 8 per byte, before they must drain
        vuint8m4_t lanes_u8m4 = __riscv_vmv_v_x_u8m4(0, max_vector_length);
        for (unsigned strip = 0; strip != 31 && i < count_bytes; ++strip) {
            nk_size_t const vector_length = __riscv_vsetvl_e8m4(count_bytes - i);

            vuint8m4_t a_u8m4 = __riscv_vle8_v_u8m4(a + i, vector_length);
            vuint8m4_t b_u8m4 = __riscv_vle8_v_u8m4(b + i, vector_length);
            vuint8m4_t xor_u8m4 = __riscv_vxor_vv_u8m4(a_u8m4, b_u8m4, vector_length);

            // Native per-element popcount via Zvbb (1 instruction vs 11 SWAR)
            vuint8m4_t popcount_u8m4 = nk_popcount_u8m4_rvvbb_(xor_u8m4);

            lanes_u8m4 = __riscv_vadd_vv_u8m4_tu(lanes_u8m4, lanes_u8m4, popcount_u8m4, vector_length);
            i += vector_length;
        }
        vuint16m8_t lanes_u16m8 = __riscv_vwaddu_vx_u16m8(lanes_u8m4, 0, max_vector_length);
        sum_u32m1 = __riscv_vwredsumu_vs_u16m8_u32m1(lanes_u16m8, sum_u32m1, max_vector_length);
    }

    *result = __riscv_vmv_x_s_u32m1_u32(sum_u32m1);
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_SPATIAL
#endif // NUMKONG_TARGET_RVVBB

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVVBB_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_SPATIAL_RVVBB_H
