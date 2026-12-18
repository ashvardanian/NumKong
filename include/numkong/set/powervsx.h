/**
 *  @file include/numkong/set/powervsx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated set similarity measures for Power ISA VSX.
 *
 *  @sa c/numkong/set.h
 *
 *  @section set_powervsx_instructions Power9 VSX Set Instructions
 *
 *  Key Power9 VSX instructions for binary/bitwise operations:
 *
 *  @verbatim
 *  Intrinsic      Instruction          P9
 *  vec_popcnt     vpopcntb/h/w/d       2cy @ 2p    element-wise popcount
 *  vec_xor        xxlxor               1cy @ 4p
 *  vec_and        xxland               1cy @ 4p
 *  vec_or         xxlor                1cy @ 4p
 *  vec_cmpne      vcmpneb/h/w          2cy @ 2p    byte/half/word not-equal
 *  vec_xl_len     lxvll                6cy @ 1p    partial vector load
 *  @endverbatim
 *
 *  Power9 has native doubleword @c vpopcntd instruction, providing efficient SIMD popcount with
 *  minimal data flow complexity. @c vec_xl_len enables branchless tail handling.
 */
#ifndef NUMKONG_SET_POWERVSX_H
#define NUMKONG_SET_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/types.h"        // `nk_vu8x16_t`
#include "numkong/set/serial.h"   // `nk_u1x8_popcount_`
#include "numkong/dot/powervsx.h" // `nk_hsum_u32x4_powervsx_`, `nk_hsum_u64x2_powervsx_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

/** Hamming from_dot: computes pop_a + pop_b - 2 × dot for 4 pairs (Power VSX). */
NUMKONG_INLINE void nk_hamming_u32x4_from_dot_powervsx_(nk_b128_vec_t const *dots_vec, nk_u32_t query_pop,
                                                        nk_b128_vec_t const *target_pops_vec,
                                                        nk_b128_vec_t *result_vec) {
    nk_vu32x4_t dots_u32x4 = dots_vec->vu32x4;
    nk_vu32x4_t query_u32x4 = vec_splats(query_pop);
    nk_vu32x4_t target_u32x4 = target_pops_vec->vu32x4;
    nk_vu32x4_t two_dots_u32x4 = vec_add(dots_u32x4, dots_u32x4);
    result_vec->vu32x4 = vec_sub(vec_add(query_u32x4, target_u32x4), two_dots_u32x4);
}

/** Jaccard from_dot: computes 1 - dot / (pop_a + pop_b - dot) for 4 pairs (Power VSX). */
NUMKONG_INLINE void nk_jaccard_f32x4_from_dot_powervsx_(nk_b128_vec_t const *dots_vec, nk_u32_t query_pop,
                                                        nk_b128_vec_t const *target_pops_vec,
                                                        nk_b128_vec_t *result_vec) {
    nk_vf32x4_t dot_f32x4 = vec_ctf(dots_vec->vu32x4, 0);
    nk_vf32x4_t query_f32x4 = vec_splats((nk_f32_t)query_pop);
    nk_vf32x4_t target_f32x4 = vec_ctf(target_pops_vec->vu32x4, 0);
    nk_vf32x4_t union_f32x4 = vec_sub(vec_add(query_f32x4, target_f32x4), dot_f32x4);

    nk_vf32x4_t one_f32x4 = vec_splats(1.0f);
    nk_vf32x4_t zero_f32x4 = vec_splats(0.0f);
    nk_vu32x4_t zero_union_mask_u32x4 = (nk_vu32x4_t)vec_cmpeq(union_f32x4, zero_f32x4);
    nk_vf32x4_t safe_union_f32x4 = vec_sel(union_f32x4, one_f32x4, zero_union_mask_u32x4);

    // An IEEE division, not the `vec_re` estimate, keeps batches within the F32 bound.
    nk_vf32x4_t ratio_f32x4 = vec_div(dot_f32x4, safe_union_f32x4);
    nk_vf32x4_t jaccard_f32x4 = vec_sub(one_f32x4, ratio_f32x4);
    result_vec->vf32x4 = vec_sel(jaccard_f32x4, zero_f32x4, zero_union_mask_u32x4);
}

#if NUMKONG_TARGET_POWERVSX
#if NUMKONG_FAMILY_SET

NUMKONG_API nk_status_t nk_hamming_u1_powervsx(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n, nk_u32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n / NUMKONG_BITS_PER_BYTE;
    nk_vu64x2_t differences_u64x2 = vec_splats((nk_u64_t)0);
    nk_size_t i = 0;
    // Process 16 bytes at a time using doubleword popcount (vpopcntd)
    for (; i + 16 <= n_bytes; i += 16) {
        nk_vu8x16_t a_u8x16 = vec_xl(0, (nk_u8_t const *)(a + i));
        nk_vu8x16_t b_u8x16 = vec_xl(0, (nk_u8_t const *)(b + i));
        nk_vu8x16_t xor_u8x16 = vec_xor(a_u8x16, b_u8x16);
        nk_vu64x2_t popcnt_u64x2 = vec_popcnt((nk_vu64x2_t)xor_u8x16);
        differences_u64x2 = vec_add(differences_u64x2, popcnt_u64x2);
    }
    // Branchless tail: vec_xl_len zero-fills beyond remaining_bytes
    nk_size_t remaining_bytes = n_bytes - i;
    nk_vu8x16_t a_u8x16 = vec_xl_len((nk_u8_t *)(a + i), remaining_bytes);
    nk_vu8x16_t b_u8x16 = vec_xl_len((nk_u8_t *)(b + i), remaining_bytes);
    nk_vu8x16_t xor_u8x16 = vec_xor(a_u8x16, b_u8x16);
    nk_vu64x2_t popcnt_u64x2 = vec_popcnt((nk_vu64x2_t)xor_u8x16);
    differences_u64x2 = vec_add(differences_u64x2, popcnt_u64x2);
    *result = (nk_u32_t)nk_hsum_u64x2_powervsx_(differences_u64x2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jaccard_u1_powervsx(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n / NUMKONG_BITS_PER_BYTE;
    nk_vu64x2_t intersection_u64x2 = vec_splats((nk_u64_t)0);
    nk_vu64x2_t union_u64x2 = vec_splats((nk_u64_t)0);
    nk_size_t i = 0;
    for (; i + 16 <= n_bytes; i += 16) {
        nk_vu8x16_t a_u8x16 = vec_xl(0, (nk_u8_t const *)(a + i));
        nk_vu8x16_t b_u8x16 = vec_xl(0, (nk_u8_t const *)(b + i));
        nk_vu64x2_t and_popcnt_u64x2 = vec_popcnt((nk_vu64x2_t)vec_and(a_u8x16, b_u8x16));
        nk_vu64x2_t or_popcnt_u64x2 = vec_popcnt((nk_vu64x2_t)vec_or(a_u8x16, b_u8x16));
        intersection_u64x2 = vec_add(intersection_u64x2, and_popcnt_u64x2);
        union_u64x2 = vec_add(union_u64x2, or_popcnt_u64x2);
    }
    // Branchless tail
    nk_size_t remaining_bytes = n_bytes - i;
    nk_vu8x16_t a_u8x16 = vec_xl_len((nk_u8_t *)(a + i), remaining_bytes);
    nk_vu8x16_t b_u8x16 = vec_xl_len((nk_u8_t *)(b + i), remaining_bytes);
    nk_vu64x2_t and_popcnt_u64x2 = vec_popcnt((nk_vu64x2_t)vec_and(a_u8x16, b_u8x16));
    nk_vu64x2_t or_popcnt_u64x2 = vec_popcnt((nk_vu64x2_t)vec_or(a_u8x16, b_u8x16));
    intersection_u64x2 = vec_add(intersection_u64x2, and_popcnt_u64x2);
    union_u64x2 = vec_add(union_u64x2, or_popcnt_u64x2);
    nk_u32_t intersection_count = (nk_u32_t)nk_hsum_u64x2_powervsx_(intersection_u64x2);
    nk_u32_t union_count = (nk_u32_t)nk_hsum_u64x2_powervsx_(union_u64x2);
    *result = (union_count != 0) ? 1.0f - (nk_f32_t)intersection_count / (nk_f32_t)union_count : 0.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hamming_u8_powervsx(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_vu32x4_t differences_u32x4 = vec_splats((nk_u32_t)0);
    nk_vu8x16_t ones_u8x16 = vec_splats((nk_u8_t)1);
    nk_size_t i = 0;
    // Process 16 bytes at a time using vec_cmpne
    for (; i + 16 <= n; i += 16) {
        nk_vu8x16_t a_u8x16 = vec_xl(0, (nk_u8_t const *)(a + i));
        nk_vu8x16_t b_u8x16 = vec_xl(0, (nk_u8_t const *)(b + i));
        // vec_cmpne returns 0xFF for not-equal, 0x00 for equal
        // AND with 1 to get 0x01 for not-equal, then sum groups of 4 bytes → u32
        nk_vu8x16_t not_equal_u8x16 = vec_and((nk_vu8x16_t)vec_cmpne(a_u8x16, b_u8x16), ones_u8x16);
        differences_u32x4 = vec_sum4s(not_equal_u8x16, differences_u32x4);
    }
    // Branchless tail
    nk_size_t remaining_bytes = n - i;
    nk_vu8x16_t a_u8x16 = vec_xl_len((nk_u8_t *)(a + i), remaining_bytes);
    nk_vu8x16_t b_u8x16 = vec_xl_len((nk_u8_t *)(b + i), remaining_bytes);
    nk_vu8x16_t not_equal_u8x16 = vec_and((nk_vu8x16_t)vec_cmpne(a_u8x16, b_u8x16), ones_u8x16);
    differences_u32x4 = vec_sum4s(not_equal_u8x16, differences_u32x4);
    *result = nk_hsum_u32x4_powervsx_(differences_u32x4);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SET

#endif // NUMKONG_TARGET_POWERVSX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERVSX_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_SET_POWERVSX_H
