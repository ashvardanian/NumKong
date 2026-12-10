/**
 *  @file include/numkong/dot/neonsdot.h
 *  @author Ash Vardanian
 *  @date October 2, 2023
 *  @brief SIMD-accelerated dot products for NEON SDOT.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_neonsdot_instructions ARM NEON SDOT/UDOT Instructions (ARMv8.4-DotProd)
 *
 *  @verbatim
 *  Intrinsic   Instruction                A76         M5
 *  vdotq_s32   SDOT (V.4S, V.16B, V.16B)  3cy @ 2p    3cy @ 4p
 *  vdotq_u32   UDOT (V.4S, V.16B, V.16B)  3cy @ 2p    3cy @ 4p
 *  vld1q_s8    LD1 (V.16B)                4cy @ 2p    4cy @ 3p
 *  vld1q_u8    LD1 (V.16B)                4cy @ 2p    4cy @ 3p
 *  vaddvq_s32  ADDV (V.4S)                4cy @ 1p    5cy @ 1p
 *  vaddvq_u32  ADDV (V.4S)                4cy @ 1p    5cy @ 1p
 *  vpaddq_s32  ADDP (V.4S, V.4S, V.4S)    2cy @ 2p    2cy @ 4p
 *  vpaddq_u32  ADDP (V.4S, V.4S, V.4S)    2cy @ 2p    2cy @ 4p
 *  @endverbatim
 *
 *  Extraction ops used for i4/u4 nibble unpacking and e2m3/e3m2 LUT conversion:
 *
 *  @verbatim
 *  vshlq_n_s8  SHL (V.16B, #imm)           2cy @ 2p   2cy @ 4p
 *  vshrq_n_s8  SSHR (V.16B, #imm)          2cy @ 2p   2cy @ 4p
 *  vshrq_n_u8  USHR (V.16B, #imm)          2cy @ 2p   2cy @ 4p
 *  vandq_u8    AND (V.16B, V.16B)          1cy @ 2p   2cy @ 4p
 *  veorq_u8    EOR (V.16B, V.16B)          1cy @ 2p   2cy @ 4p
 *  vqtbl2q_u8  TBL (V.16B, {2reg}, V.16B)  2cy @ 1p   2cy @ 4p
 *  vqtbl4q_u8  TBL (V.16B, {4reg}, V.16B)  2cy @ 1p   4cy @ 2p+2p
 *  vmlal_s16   SMLAL (V.4S, V.4H, V.4H)    3cy @ 1p   2cy @ 4p
 *  @endverbatim
 *
 *  The ARMv8.4-DotProd extension provides SDOT/UDOT instructions critical for int8 quantized ML
 *  inference. Each instruction computes four dot products of 4-element int8 vectors, accumulating
 *  into int32 lanes, processing 16 multiply-accumulates per instruction.
 *
 *  SDOT handles signed int8 operands while UDOT handles unsigned. The 3-cycle latency with 2/cy
 *  throughput on A76 (4/cy on newer cores) enables int8 matrix multiplication for quantized neural
 *  network inference, where 8-bit weights reduce memory bandwidth by 4x vs FP32.
 *
 *  UDOT over ones looks like a one-instruction widening add, but it backfires with a single
 *  accumulator. M5 charges the full 3 cycles through the accumulator, where Neoverse V2 forwards it
 *  in about one, so a lone AND, CNT, UDOT chain over one pair ran at 0.57x the speed of the AND,
 *  CNT, ADD.16B byte accumulators of the NEON kernels on 8 KB bit-vectors. Only kernels with
 *  parallel accumulators, like batched ones with one state per column, gained: 1.16x to 1.32x on
 *  M5. That's why binary kernels are absent from this file.
 *
 *  @section dot_neonsdot_stateful Stateful Streaming Logic
 *
 *  To build memory-optimal tiled algorithms, this file defines following structures and
 *  force-inlined @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_i8x16 for 8-bit signed integer inputs using SDOT,
 *  - nk_dot_u8x16 for 8-bit unsigned integer inputs using UDOT,
 *  - nk_dot_i4x32 for 4-bit signed integer products,
 *  - nk_dot_u4x32 for 4-bit unsigned integer products.
 *
 *  @code{.c}
 *  nk_dot_i8x16_state_neonsdot_t state_first, state_second, state_third, state_fourth;
 *  int8x16_t query_i8x16, target_first_i8x16, target_second_i8x16, target_third_i8x16, target_fourth_i8x16;
 *  nk_dot_i8x16_init_neonsdot(&state_first);
 *  nk_dot_i8x16_init_neonsdot(&state_second);
 *  nk_dot_i8x16_init_neonsdot(&state_third);
 *  nk_dot_i8x16_init_neonsdot(&state_fourth);
 *  for (nk_size_t index = 0; index + 16 <= depth; index += 16) {
 *      query_i8x16 = vld1q_s8(query_ptr + index);
 *      target_first_i8x16 = vld1q_s8(target_first_ptr + index);
 *      target_second_i8x16 = vld1q_s8(target_second_ptr + index);
 *      target_third_i8x16 = vld1q_s8(target_third_ptr + index);
 *      target_fourth_i8x16 = vld1q_s8(target_fourth_ptr + index);
 *      nk_dot_i8x16_update_neonsdot(&state_first, query_i8x16, target_first_i8x16, index, 16);
 *      nk_dot_i8x16_update_neonsdot(&state_second, query_i8x16, target_second_i8x16, index, 16);
 *      nk_dot_i8x16_update_neonsdot(&state_third, query_i8x16, target_third_i8x16, index, 16);
 *      nk_dot_i8x16_update_neonsdot(&state_fourth, query_i8x16, target_fourth_i8x16, index, 16);
 *  }
 *  int32x4_t results_i32x4;
 *  nk_dot_i8x16_finalize_neonsdot(&state_first, &state_second, &state_third, &state_fourth, depth, &results_i32x4);
 *  @endcode
 *
 *  For 4-bit integers, the state manages unpacking and accumulation:
 *
 *  @code{.c}
 *  nk_dot_i4x32_state_neonsdot_t state_first, state_second, state_third, state_fourth;
 *  uint8x8_t query_packed, target_first_packed, target_second_packed, target_third_packed, target_fourth_packed;
 *  nk_dot_i4x32_init_neonsdot(&state_first);
 *  nk_dot_i4x32_init_neonsdot(&state_second);
 *  nk_dot_i4x32_init_neonsdot(&state_third);
 *  nk_dot_i4x32_init_neonsdot(&state_fourth);
 *  for (nk_size_t index = 0; index + 16 <= depth; index += 16) {
 *      query_packed = vld1_u8(query_ptr + index / 2);
 *      target_first_packed = vld1_u8(target_first_ptr + index / 2);
 *      target_second_packed = vld1_u8(target_second_ptr + index / 2);
 *      target_third_packed = vld1_u8(target_third_ptr + index / 2);
 *      target_fourth_packed = vld1_u8(target_fourth_ptr + index / 2);
 *      nk_dot_i4x32_update_neonsdot(&state_first, query_packed, target_first_packed, index, 16);
 *      nk_dot_i4x32_update_neonsdot(&state_second, query_packed, target_second_packed, index, 16);
 *      nk_dot_i4x32_update_neonsdot(&state_third, query_packed, target_third_packed, index, 16);
 *      nk_dot_i4x32_update_neonsdot(&state_fourth, query_packed, target_fourth_packed, index, 16);
 *  }
 *  int32x4_t results_i32x4;
 *  nk_dot_i4x32_finalize_neonsdot(&state_first, &state_second, &state_third, &state_fourth, depth, &results_i32x4);
 *  @endcode
 */
#ifndef NUMKONG_DOT_NEONSDOT_H
#define NUMKONG_DOT_NEONSDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONSDOT_

#include "numkong/types.h"
#include "numkong/cast/neon.h" // `nk_partial_load_b8x16_neon_`
#include "numkong/dot/neon.h"  // `nk_dot_scaled_f32_state_neon_t`, `nk_dot_scaled_i8x64_operand_neon_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_NEONSDOT // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_i8_neonsdot(nk_i8_t const *a_scalars, nk_i8_t const *b_scalars, nk_size_t count_scalars,
                                           nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    int32x4_t sum_i32x4 = vdupq_n_s32(0);
    nk_size_t idx_scalars = 0;
    for (; idx_scalars + 16 <= count_scalars; idx_scalars += 16) {
        int8x16_t a_i8x16 = vld1q_s8(a_scalars + idx_scalars);
        int8x16_t b_i8x16 = vld1q_s8(b_scalars + idx_scalars);
        sum_i32x4 = vdotq_s32(sum_i32x4, a_i8x16, b_i8x16);
    }
    nk_i32_t sum = vaddvq_s32(sum_i32x4);
    for (; idx_scalars < count_scalars; ++idx_scalars) sum += (nk_i32_t)a_scalars[idx_scalars] * b_scalars[idx_scalars];
    *result = sum;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u8_neonsdot(nk_u8_t const *a_scalars, nk_u8_t const *b_scalars, nk_size_t count_scalars,
                                           nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    uint32x4_t sum_u32x4 = vdupq_n_u32(0);
    nk_size_t idx_scalars = 0;
    for (; idx_scalars + 16 <= count_scalars; idx_scalars += 16) {
        uint8x16_t a_u8x16 = vld1q_u8(a_scalars + idx_scalars);
        uint8x16_t b_u8x16 = vld1q_u8(b_scalars + idx_scalars);
        sum_u32x4 = vdotq_u32(sum_u32x4, a_u8x16, b_u8x16);
    }
    nk_u32_t sum = vaddvq_u32(sum_u32x4);
    for (; idx_scalars < count_scalars; ++idx_scalars) sum += (nk_u32_t)a_scalars[idx_scalars] * b_scalars[idx_scalars];
    *result = sum;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

/** Running state for 128-bit dot accumulation over i8 scalars on NEON. */
typedef struct nk_dot_i8x16_state_neonsdot_t {
    int32x4_t sum_i32x4;
} nk_dot_i8x16_state_neonsdot_t;

NUMKONG_INLINE void nk_dot_i8x16_init_neonsdot(nk_dot_i8x16_state_neonsdot_t *state) {
    state->sum_i32x4 = vdupq_n_s32(0);
}

NUMKONG_INLINE void nk_dot_i8x16_update_neonsdot(nk_dot_i8x16_state_neonsdot_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    int32x4_t sum_i32x4 = state->sum_i32x4;
    sum_i32x4 = vdotq_s32(sum_i32x4, vreinterpretq_s8_u32(a.u32x4), vreinterpretq_s8_u32(b.u32x4));
    state->sum_i32x4 = sum_i32x4;
}

NUMKONG_INLINE void nk_dot_i8x16_finalize_neonsdot(                                             //
    nk_dot_i8x16_state_neonsdot_t const *state_a, nk_dot_i8x16_state_neonsdot_t const *state_b, //
    nk_dot_i8x16_state_neonsdot_t const *state_c, nk_dot_i8x16_state_neonsdot_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    int32x4_t ab_i32x4 = vpaddq_s32(state_a->sum_i32x4, state_b->sum_i32x4);
    int32x4_t cd_i32x4 = vpaddq_s32(state_c->sum_i32x4, state_d->sum_i32x4);
    result->i32x4 = vpaddq_s32(ab_i32x4, cd_i32x4);
}

/** Running state for 128-bit dot accumulation over u8 scalars on NEON. */
typedef struct nk_dot_u8x16_state_neonsdot_t {
    uint32x4_t sum_u32x4;
} nk_dot_u8x16_state_neonsdot_t;

NUMKONG_INLINE void nk_dot_u8x16_init_neonsdot(nk_dot_u8x16_state_neonsdot_t *state) {
    state->sum_u32x4 = vdupq_n_u32(0);
}

NUMKONG_INLINE void nk_dot_u8x16_update_neonsdot(nk_dot_u8x16_state_neonsdot_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    uint32x4_t sum_u32x4 = state->sum_u32x4;
    sum_u32x4 = vdotq_u32(sum_u32x4, vreinterpretq_u8_u32(a.u32x4), vreinterpretq_u8_u32(b.u32x4));
    state->sum_u32x4 = sum_u32x4;
}

NUMKONG_INLINE void nk_dot_u8x16_finalize_neonsdot(                                             //
    nk_dot_u8x16_state_neonsdot_t const *state_a, nk_dot_u8x16_state_neonsdot_t const *state_b, //
    nk_dot_u8x16_state_neonsdot_t const *state_c, nk_dot_u8x16_state_neonsdot_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    uint32x4_t ab_u32x4 = vpaddq_u32(state_a->sum_u32x4, state_b->sum_u32x4);
    uint32x4_t cd_u32x4 = vpaddq_u32(state_c->sum_u32x4, state_d->sum_u32x4);
    result->u32x4 = vpaddq_u32(ab_u32x4, cd_u32x4);
}

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_i4_neonsdot(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    // i4 values are packed as nibbles: two 4-bit signed values per byte.
    //
    // ARM NEON SDOT handles signed × signed directly, so we use direct sign-extension:
    // Extract nibbles [0,15], sign-extend to i8 [-8,7] via shift trick, then SDOT.
    // No algebraic correction needed unlike x86 DPBUSD.
    //
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    int32x4_t sum_i32x4 = vdupq_n_s32(0);
    uint8x16_t a_i4x32_u8x16, b_i4x32_u8x16;

nk_dot_i4_neonsdot_cycle:
    if (n_bytes < 16) {
        // Partial load for tail handling
        nk_b128_vec_t a_vec = {0}, b_vec = {0};
        nk_u8_t const *a_ptr = (nk_u8_t const *)a;
        nk_u8_t const *b_ptr = (nk_u8_t const *)b;
        for (nk_size_t i = 0; i < n_bytes; i++) {
            a_vec.u8s[i] = a_ptr[i];
            b_vec.u8s[i] = b_ptr[i];
        }
        a_i4x32_u8x16 = a_vec.u8x16;
        b_i4x32_u8x16 = b_vec.u8x16;
        n_bytes = 0;
    }
    else {
        a_i4x32_u8x16 = vld1q_u8((nk_u8_t const *)a);
        b_i4x32_u8x16 = vld1q_u8((nk_u8_t const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    // Sign-extend low nibbles: SHL 4 discards high nibble, arithmetic SHR 4 sign-extends
    int8x16_t a_low_i8x16 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(a_i4x32_u8x16), 4), 4);
    int8x16_t b_low_i8x16 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(b_i4x32_u8x16), 4), 4);
    // Sign-extend high nibbles: arithmetic SHR 4 directly sign-extends
    int8x16_t a_high_i8x16 = vshrq_n_s8(vreinterpretq_s8_u8(a_i4x32_u8x16), 4);
    int8x16_t b_high_i8x16 = vshrq_n_s8(vreinterpretq_s8_u8(b_i4x32_u8x16), 4);

    // SDOT for signed dot product - no correction needed!
    sum_i32x4 = vdotq_s32(sum_i32x4, a_low_i8x16, b_low_i8x16);
    sum_i32x4 = vdotq_s32(sum_i32x4, a_high_i8x16, b_high_i8x16);

    if (n_bytes) goto nk_dot_i4_neonsdot_cycle;

    *result = vaddvq_s32(sum_i32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u4_neonsdot(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    // u4 values are packed as nibbles: two 4-bit unsigned values per byte.
    // Values are ∈ [0,15], so UDOT can be used directly.
    //
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    uint8x16_t const nibble_mask_u8x16 = vdupq_n_u8(0x0F);
    uint32x4_t sum_u32x4 = vdupq_n_u32(0);
    uint8x16_t a_u4x32_u8x16, b_u4x32_u8x16;

nk_dot_u4_neonsdot_cycle:
    if (n_bytes < 16) {
        // Partial load for tail handling
        nk_b128_vec_t a_vec = {0}, b_vec = {0};
        nk_u8_t const *a_ptr = (nk_u8_t const *)a;
        nk_u8_t const *b_ptr = (nk_u8_t const *)b;
        for (nk_size_t i = 0; i < n_bytes; i++) {
            a_vec.u8s[i] = a_ptr[i];
            b_vec.u8s[i] = b_ptr[i];
        }
        a_u4x32_u8x16 = a_vec.u8x16;
        b_u4x32_u8x16 = b_vec.u8x16;
        n_bytes = 0;
    }
    else {
        a_u4x32_u8x16 = vld1q_u8((nk_u8_t const *)a);
        b_u4x32_u8x16 = vld1q_u8((nk_u8_t const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    // Extract low and high nibbles - values in [0,15] work directly with UDOT
    uint8x16_t a_low_u8x16 = vandq_u8(a_u4x32_u8x16, nibble_mask_u8x16);
    uint8x16_t a_high_u8x16 = vshrq_n_u8(a_u4x32_u8x16, 4);
    uint8x16_t b_low_u8x16 = vandq_u8(b_u4x32_u8x16, nibble_mask_u8x16);
    uint8x16_t b_high_u8x16 = vshrq_n_u8(b_u4x32_u8x16, 4);

    // UDOT directly on unsigned nibbles
    sum_u32x4 = vdotq_u32(sum_u32x4, a_low_u8x16, b_low_u8x16);
    sum_u32x4 = vdotq_u32(sum_u32x4, a_high_u8x16, b_high_u8x16);

    if (n_bytes) goto nk_dot_u4_neonsdot_cycle;

    *result = vaddvq_u32(sum_u32x4);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

typedef struct nk_dot_i4x32_state_neonsdot_t {
    int32x4_t product_sum_i32x4;
} nk_dot_i4x32_state_neonsdot_t;

NUMKONG_INLINE void nk_dot_i4x32_init_neonsdot(nk_dot_i4x32_state_neonsdot_t *state) {
    state->product_sum_i32x4 = vdupq_n_s32(0);
}

NUMKONG_INLINE void nk_dot_i4x32_update_neonsdot(nk_dot_i4x32_state_neonsdot_t *state, nk_b128_vec_t a_i4x32,
                                                 nk_b128_vec_t b_i4x32, nk_size_t depth_offset,
                                                 nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);

    // Sign-extend low nibbles: SHL 4 discards high nibble, arithmetic SHR 4 sign-extends (2 ops each)
    int8x16_t a_low_i8x16 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(a_i4x32.u8x16), 4), 4);
    int8x16_t b_low_i8x16 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(b_i4x32.u8x16), 4), 4);
    // Sign-extend high nibbles: arithmetic SHR 4 directly sign-extends (1 op each)
    int8x16_t a_high_i8x16 = vshrq_n_s8(vreinterpretq_s8_u8(a_i4x32.u8x16), 4);
    int8x16_t b_high_i8x16 = vshrq_n_s8(vreinterpretq_s8_u8(b_i4x32.u8x16), 4);

    // SDOT for signed dot product - no correction needed!
    int32x4_t product_sum_i32x4 = state->product_sum_i32x4;
    product_sum_i32x4 = vdotq_s32(product_sum_i32x4, a_low_i8x16, b_low_i8x16);
    product_sum_i32x4 = vdotq_s32(product_sum_i32x4, a_high_i8x16, b_high_i8x16);
    state->product_sum_i32x4 = product_sum_i32x4;
}

NUMKONG_INLINE void nk_dot_i4x32_finalize_neonsdot(                                             //
    nk_dot_i4x32_state_neonsdot_t const *state_a, nk_dot_i4x32_state_neonsdot_t const *state_b, //
    nk_dot_i4x32_state_neonsdot_t const *state_c, nk_dot_i4x32_state_neonsdot_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // Simple reduction - no correction formula needed with sign-extension approach!
    int32x4_t ab_i32x4 = vpaddq_s32(state_a->product_sum_i32x4, state_b->product_sum_i32x4);
    int32x4_t cd_i32x4 = vpaddq_s32(state_c->product_sum_i32x4, state_d->product_sum_i32x4);
    result->i32x4 = vpaddq_s32(ab_i32x4, cd_i32x4);
}

typedef struct nk_dot_u4x32_state_neonsdot_t {
    uint32x4_t product_sum_u32x4;
} nk_dot_u4x32_state_neonsdot_t;

NUMKONG_INLINE void nk_dot_u4x32_init_neonsdot(nk_dot_u4x32_state_neonsdot_t *state) {
    state->product_sum_u32x4 = vdupq_n_u32(0);
}

NUMKONG_INLINE void nk_dot_u4x32_update_neonsdot(nk_dot_u4x32_state_neonsdot_t *state, nk_b128_vec_t a_u4x32,
                                                 nk_b128_vec_t b_u4x32, nk_size_t depth_offset,
                                                 nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    uint8x16_t const nibble_mask_u8x16 = vdupq_n_u8(0x0F);

    // Extract nibbles - values in [0,15] work directly with UDOT
    uint8x16_t a_low_u8x16 = vandq_u8(a_u4x32.u8x16, nibble_mask_u8x16);
    uint8x16_t a_high_u8x16 = vshrq_n_u8(a_u4x32.u8x16, 4);
    uint8x16_t b_low_u8x16 = vandq_u8(b_u4x32.u8x16, nibble_mask_u8x16);
    uint8x16_t b_high_u8x16 = vshrq_n_u8(b_u4x32.u8x16, 4);

    // UDOT directly on unsigned nibbles
    uint32x4_t product_sum_u32x4 = state->product_sum_u32x4;
    product_sum_u32x4 = vdotq_u32(product_sum_u32x4, a_low_u8x16, b_low_u8x16);
    product_sum_u32x4 = vdotq_u32(product_sum_u32x4, a_high_u8x16, b_high_u8x16);
    state->product_sum_u32x4 = product_sum_u32x4;
}

NUMKONG_INLINE void nk_dot_u4x32_finalize_neonsdot(                                             //
    nk_dot_u4x32_state_neonsdot_t const *state_a, nk_dot_u4x32_state_neonsdot_t const *state_b, //
    nk_dot_u4x32_state_neonsdot_t const *state_c, nk_dot_u4x32_state_neonsdot_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // Simple reduction - no correction formula needed!
    uint32x4_t ab_u32x4 = vpaddq_u32(state_a->product_sum_u32x4, state_b->product_sum_u32x4);
    uint32x4_t cd_u32x4 = vpaddq_u32(state_c->product_sum_u32x4, state_d->product_sum_u32x4);
    result->u32x4 = vpaddq_u32(ab_u32x4, cd_u32x4);
}

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_e2m3_neonsdot(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars,
                                             nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    // Integer dot product for e2m3 using SDOT (signed × signed i8 → i32).
    // Every e2m3 value × 16 is an exact integer in [-120, +120], fits signed i8.
    // Result = i32_dot / 256.0f (exact, no rounding error).
    //
    // 32-entry LUT via vqtbl2q_u8 (handles 0-31 indices in one instruction).
    static nk_u8_t const lut_data[32] = {0,  2,  4,  6,  8,  10, 12, 14, 16, 18, 20, 22, 24, 26,  28,  30,
                                         32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120};
    uint8x16x2_t lut_magnitude_u8x16x2 = vld1q_u8_x2(lut_data);
    uint8x16_t magnitude_mask_u8x16 = vdupq_n_u8(0x1F);
    uint8x16_t sign_mask_u8x16 = vdupq_n_u8(0x20);
    int32x4_t sum_i32x4 = vdupq_n_s32(0);
    uint8x16_t a_e2m3_u8x16, b_e2m3_u8x16;

nk_dot_e2m3_neonsdot_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_neon_(b_scalars, &b_vec, count_scalars);
        a_e2m3_u8x16 = a_vec.u8x16;
        b_e2m3_u8x16 = b_vec.u8x16;
        count_scalars = 0;
    }
    else {
        a_e2m3_u8x16 = vld1q_u8((nk_u8_t const *)a_scalars);
        b_e2m3_u8x16 = vld1q_u8((nk_u8_t const *)b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }

    // Extract 5-bit magnitude indices and LUT lookup
    uint8x16_t a_magnitude_u8x16 = vandq_u8(a_e2m3_u8x16, magnitude_mask_u8x16);
    uint8x16_t b_magnitude_u8x16 = vandq_u8(b_e2m3_u8x16, magnitude_mask_u8x16);
    uint8x16_t a_unsigned_u8x16 = vqtbl2q_u8(lut_magnitude_u8x16x2, a_magnitude_u8x16);
    uint8x16_t b_unsigned_u8x16 = vqtbl2q_u8(lut_magnitude_u8x16x2, b_magnitude_u8x16);

    // Combined sign: (a ^ b) & 0x20 — nonzero means negative product
    uint8x16_t sign_combined_u8x16 = vandq_u8(veorq_u8(a_e2m3_u8x16, b_e2m3_u8x16), sign_mask_u8x16);
    uint8x16_t negate_mask_u8x16 = vceqq_u8(sign_combined_u8x16, sign_mask_u8x16);

    // Negate b where signs differ, keep positive otherwise
    int8x16_t b_signed_i8x16 = vbslq_s8(negate_mask_u8x16, vnegq_s8(vreinterpretq_s8_u8(b_unsigned_u8x16)),
                                        vreinterpretq_s8_u8(b_unsigned_u8x16));

    // SDOT: signed × signed, 4 bytes → i32
    sum_i32x4 = vdotq_s32(sum_i32x4, vreinterpretq_s8_u8(a_unsigned_u8x16), b_signed_i8x16);

    if (count_scalars) goto nk_dot_e2m3_neonsdot_cycle;
    *result = (nk_f32_t)vaddvq_s32(sum_i32x4) / 256.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e3m2_neonsdot(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars,
                                             nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    // Integer dot product for e3m2 using i16 LUT via vqtbl2q_u8 (low bytes) + comparison (high byte) + SMLAL.
    // Every e3m2 value × 16 is an exact integer, but magnitudes reach 448, requiring i16.
    // Result = i32_dot / 256.0f (exact, no rounding error).
    //
    // The 32-entry magnitude LUT low bytes are looked up via vqtbl2q_u8.
    // High byte is 1 only for indices 28-31 (values 256-448), replaced by a >= 28 comparison.
    static nk_u8_t const lut_data[32] = {0,  1,  2,  3,  4,  5,  6,  7,   8,   10,  12,  14,  16, 20, 24,  28,
                                         32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 0,  64, 128, 192};
    uint8x16x2_t lut_u8x16x2 = vld1q_u8_x2(lut_data);
    uint8x16_t high_threshold_u8x16 = vdupq_n_u8(28);
    uint8x16_t magnitude_mask_u8x16 = vdupq_n_u8(0x1F);
    uint8x16_t sign_mask_u8x16 = vdupq_n_u8(0x20);
    int32x4_t sum0_i32x4 = vdupq_n_s32(0);
    int32x4_t sum1_i32x4 = vdupq_n_s32(0);
    uint8x16_t a_e3m2_u8x16, b_e3m2_u8x16;

nk_dot_e3m2_neonsdot_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_neon_(b_scalars, &b_vec, count_scalars);
        a_e3m2_u8x16 = a_vec.u8x16;
        b_e3m2_u8x16 = b_vec.u8x16;
        count_scalars = 0;
    }
    else {
        a_e3m2_u8x16 = vld1q_u8((nk_u8_t const *)a_scalars);
        b_e3m2_u8x16 = vld1q_u8((nk_u8_t const *)b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }

    // Extract 5-bit magnitude indices
    uint8x16_t a_mag_u8x16 = vandq_u8(a_e3m2_u8x16, magnitude_mask_u8x16);
    uint8x16_t b_mag_u8x16 = vandq_u8(b_e3m2_u8x16, magnitude_mask_u8x16);

    // LUT lookup for low bytes; high byte via comparison (1 iff index >= 28)
    uint8x16_t a_low_u8x16 = vqtbl2q_u8(lut_u8x16x2, a_mag_u8x16);
    uint8x16_t b_low_u8x16 = vqtbl2q_u8(lut_u8x16x2, b_mag_u8x16);
    uint8x16_t a_high_u8x16 = vandq_u8(vcgeq_u8(a_mag_u8x16, high_threshold_u8x16), vdupq_n_u8(1));
    uint8x16_t b_high_u8x16 = vandq_u8(vcgeq_u8(b_mag_u8x16, high_threshold_u8x16), vdupq_n_u8(1));

    // Combine low and high bytes into i16 via byte interleave (little-endian: low byte first)
    int16x8_t a_unsigned_low_i16x8 = vreinterpretq_s16_u8(vzip1q_u8(a_low_u8x16, a_high_u8x16));
    int16x8_t a_unsigned_high_i16x8 = vreinterpretq_s16_u8(vzip2q_u8(a_low_u8x16, a_high_u8x16));
    int16x8_t b_unsigned_low_i16x8 = vreinterpretq_s16_u8(vzip1q_u8(b_low_u8x16, b_high_u8x16));
    int16x8_t b_unsigned_high_i16x8 = vreinterpretq_s16_u8(vzip2q_u8(b_low_u8x16, b_high_u8x16));

    // Combined sign: XOR sign bits, negate only b (saves ~15 ops vs independent negation)
    uint8x16_t sign_combined_u8x16 = vandq_u8(veorq_u8(a_e3m2_u8x16, b_e3m2_u8x16), sign_mask_u8x16);
    uint8x16_t negate_mask_u8x16 = vceqq_u8(sign_combined_u8x16, sign_mask_u8x16);
    uint16x8_t negate_low_u16x8 = vreinterpretq_u16_u8(vzip1q_u8(negate_mask_u8x16, negate_mask_u8x16));
    uint16x8_t negate_high_u16x8 = vreinterpretq_u16_u8(vzip2q_u8(negate_mask_u8x16, negate_mask_u8x16));
    b_unsigned_low_i16x8 = vbslq_s16(negate_low_u16x8, vnegq_s16(b_unsigned_low_i16x8), b_unsigned_low_i16x8);
    b_unsigned_high_i16x8 = vbslq_s16(negate_high_u16x8, vnegq_s16(b_unsigned_high_i16x8), b_unsigned_high_i16x8);

    // Widening multiply-accumulate: i16 × i16 → i32
    sum0_i32x4 = vmlal_s16(sum0_i32x4, vget_low_s16(a_unsigned_low_i16x8), vget_low_s16(b_unsigned_low_i16x8));
    sum0_i32x4 = vmlal_high_s16(sum0_i32x4, a_unsigned_low_i16x8, b_unsigned_low_i16x8);
    sum1_i32x4 = vmlal_s16(sum1_i32x4, vget_low_s16(a_unsigned_high_i16x8), vget_low_s16(b_unsigned_high_i16x8));
    sum1_i32x4 = vmlal_high_s16(sum1_i32x4, a_unsigned_high_i16x8, b_unsigned_high_i16x8);

    if (count_scalars) goto nk_dot_e3m2_neonsdot_cycle;
    int32x4_t total_i32x4 = vaddq_s32(sum0_i32x4, sum1_i32x4);
    *result = (nk_f32_t)vaddvq_s32(total_i32x4) / 256.0f;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

/**
 *  @brief Running state for 128-bit dot accumulation over e2m3 scalars on NEON SDOT.
 *
 *  Uses SDOT on signed bytes. Every e2m3 value × 8 is an exact integer in [-60, +60], fitting i8.
 *  Accumulator is i32; finalize divides by 64.0f.
 */
typedef struct nk_dot_e2m3x16_state_neonsdot_t {
    int32x4_t sum_i32x4;
} nk_dot_e2m3x16_state_neonsdot_t;

NUMKONG_INLINE void nk_dot_e2m3x16_init_neonsdot(nk_dot_e2m3x16_state_neonsdot_t *state) {
    state->sum_i32x4 = vdupq_n_s32(0);
}

/** Loads 16 E2M3 codes as the signed bytes @c nk_dot_e2m3x16_update_neonsdot multiplies. */
NUMKONG_INLINE void nk_load_e2m3x16_to_i8x16_neonsdot_(void const *src, nk_b128_vec_t *dst) {
    dst->i8x16 = nk_e2m3x16_to_i8x16_neon_(vld1q_u8((nk_u8_t const *)src));
}

NUMKONG_INLINE void nk_partial_load_e2m3x16_to_i8x16_neonsdot_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_neon_(src, dst, n);
    dst->i8x16 = nk_e2m3x16_to_i8x16_neon_(dst->u8x16);
}

NUMKONG_INLINE void nk_dot_e2m3x16_update_neonsdot(nk_dot_e2m3x16_state_neonsdot_t *state, nk_b128_vec_t a,
                                                   nk_b128_vec_t b, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->sum_i32x4 = vdotq_s32(state->sum_i32x4, a.i8x16, b.i8x16);
}

NUMKONG_INLINE void nk_dot_e2m3x16_finalize_neonsdot(                                               //
    nk_dot_e2m3x16_state_neonsdot_t const *state_a, nk_dot_e2m3x16_state_neonsdot_t const *state_b, //
    nk_dot_e2m3x16_state_neonsdot_t const *state_c, nk_dot_e2m3x16_state_neonsdot_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    nk_f32_t const scale = 1.0f / 64.0f;
    int32x4_t ab_i32x4 = vpaddq_s32(state_a->sum_i32x4, state_b->sum_i32x4);
    int32x4_t cd_i32x4 = vpaddq_s32(state_c->sum_i32x4, state_d->sum_i32x4);
    int32x4_t sums_i32x4 = vpaddq_s32(ab_i32x4, cd_i32x4);
    result->f32x4 = vmulq_n_f32(vcvtq_f32_s32(sums_i32x4), scale);
}

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_e2m1_neonsdot(nk_e2m1x2_t const *a_pairs, nk_e2m1x2_t const *b_pairs,
                                             nk_size_t count_dimensions, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    // Twice every E2M1 value is an exact i8 in [-12, +12], so one signed LUT feeds SDOT directly.
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    int8x16_t lut_i8x16 = vld1q_s8(lut_data);
    uint8x16_t nibble_mask_u8x16 = vdupq_n_u8(0x0F);
    int32x4_t sum_i32x4 = vdupq_n_s32(0);
    uint8x16_t a_e2m1_u8x16, b_e2m1_u8x16;

nk_dot_e2m1_neonsdot_cycle:
    if (count_dimensions < 32) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b4x32_neon_(a_pairs, &a_vec, count_dimensions);
        nk_partial_load_b4x32_neon_(b_pairs, &b_vec, count_dimensions);
        a_e2m1_u8x16 = a_vec.u8x16;
        b_e2m1_u8x16 = b_vec.u8x16;
        count_dimensions = 0;
    }
    else {
        a_e2m1_u8x16 = vld1q_u8((nk_u8_t const *)a_pairs);
        b_e2m1_u8x16 = vld1q_u8((nk_u8_t const *)b_pairs);
        a_pairs += 16, b_pairs += 16, count_dimensions -= 32;
    }

    int8x16_t a_low_i8x16 = vqtbl1q_s8(lut_i8x16, vandq_u8(a_e2m1_u8x16, nibble_mask_u8x16));
    int8x16_t b_low_i8x16 = vqtbl1q_s8(lut_i8x16, vandq_u8(b_e2m1_u8x16, nibble_mask_u8x16));
    int8x16_t a_high_i8x16 = vqtbl1q_s8(lut_i8x16, vshrq_n_u8(a_e2m1_u8x16, 4));
    int8x16_t b_high_i8x16 = vqtbl1q_s8(lut_i8x16, vshrq_n_u8(b_e2m1_u8x16, 4));
    sum_i32x4 = vdotq_s32(sum_i32x4, a_low_i8x16, b_low_i8x16);
    sum_i32x4 = vdotq_s32(sum_i32x4, a_high_i8x16, b_high_i8x16);

    if (count_dimensions) goto nk_dot_e2m1_neonsdot_cycle;
    *result = (nk_f32_t)vaddvq_s32(sum_i32x4) * 0.25f;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

/**
 *  @brief Running state for 128-bit dot accumulation over e2m1 nibble pairs on NEON SDOT.
 *
 *  One signed LUT maps each nibble to twice its value, an exact i8 in [-12, +12].
 *  Accumulator is i32; finalize multiplies by 0.25f.
 */
typedef struct nk_dot_e2m1x32_state_neonsdot_t {
    int32x4_t sum_i32x4;
} nk_dot_e2m1x32_state_neonsdot_t;

NUMKONG_INLINE void nk_dot_e2m1x32_init_neonsdot(nk_dot_e2m1x32_state_neonsdot_t *state) {
    state->sum_i32x4 = vdupq_n_s32(0);
}

NUMKONG_INLINE void nk_dot_e2m1x32_update_neonsdot(nk_dot_e2m1x32_state_neonsdot_t *state, nk_b128_vec_t a,
                                                   nk_b128_vec_t b, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    int8x16_t lut_i8x16 = vld1q_s8(lut_data);
    uint8x16_t nibble_mask_u8x16 = vdupq_n_u8(0x0F);

    int8x16_t a_low_i8x16 = vqtbl1q_s8(lut_i8x16, vandq_u8(a.u8x16, nibble_mask_u8x16));
    int8x16_t b_low_i8x16 = vqtbl1q_s8(lut_i8x16, vandq_u8(b.u8x16, nibble_mask_u8x16));
    int8x16_t a_high_i8x16 = vqtbl1q_s8(lut_i8x16, vshrq_n_u8(a.u8x16, 4));
    int8x16_t b_high_i8x16 = vqtbl1q_s8(lut_i8x16, vshrq_n_u8(b.u8x16, 4));
    int32x4_t sum_i32x4 = vdotq_s32(state->sum_i32x4, a_low_i8x16, b_low_i8x16);
    state->sum_i32x4 = vdotq_s32(sum_i32x4, a_high_i8x16, b_high_i8x16);
}

NUMKONG_INLINE void nk_dot_e2m1x32_finalize_neonsdot(                                               //
    nk_dot_e2m1x32_state_neonsdot_t const *state_a, nk_dot_e2m1x32_state_neonsdot_t const *state_b, //
    nk_dot_e2m1x32_state_neonsdot_t const *state_c, nk_dot_e2m1x32_state_neonsdot_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    int32x4_t ab_i32x4 = vpaddq_s32(state_a->sum_i32x4, state_b->sum_i32x4);
    int32x4_t cd_i32x4 = vpaddq_s32(state_c->sum_i32x4, state_d->sum_i32x4);
    int32x4_t sums_i32x4 = vpaddq_s32(ab_i32x4, cd_i32x4);
    result->f32x4 = vmulq_n_f32(vcvtq_f32_s32(sums_i32x4), 0.25f);
}

/**
 *  @brief Running state for 128-bit dot accumulation over e3m2 scalars on NEON SMLAL.
 *
 *  Uses i16 widening multiply (SMLAL) since e3m2 magnitudes reach 448, exceeding i8 range.
 *  Loads decode each operand into two i16x8 halves, so the update carries no sign logic.
 *  Finalize divides by 256.0f.
 */
typedef struct nk_dot_e3m2x16_state_neonsdot_t {
    int32x4_t sum_i32x4;
} nk_dot_e3m2x16_state_neonsdot_t;

NUMKONG_INLINE void nk_dot_e3m2x16_init_neonsdot(nk_dot_e3m2x16_state_neonsdot_t *state) {
    state->sum_i32x4 = vdupq_n_s32(0);
}

/** E3M2 values times sixteen as signed halfwords, magnitudes up to 448: the low byte through a
 *  table, the high byte through a compare. */
NUMKONG_INLINE void nk_e3m2x16_to_i16x8x2_neonsdot_(uint8x16_t codes_u8x16, int16x8_t *low_i16x8,
                                                    int16x8_t *high_i16x8) {
    static nk_u8_t const lut_data[32] = {0,  1,  2,  3,  4,  5,  6,  7,   8,   10,  12,  14,  16, 20, 24,  28,
                                         32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 0,  64, 128, 192};
    uint8x16_t magnitude_u8x16 = vandq_u8(codes_u8x16, vdupq_n_u8(0x1F));
    uint8x16_t low_byte_u8x16 = vqtbl2q_u8(vld1q_u8_x2(lut_data), magnitude_u8x16);
    uint8x16_t high_byte_u8x16 = vandq_u8(vcgeq_u8(magnitude_u8x16, vdupq_n_u8(28)), vdupq_n_u8(1));
    uint8x16_t negate_u8x16 = vtstq_u8(codes_u8x16, vdupq_n_u8(0x20));
    int16x8_t negate_low_i16x8 = vreinterpretq_s16_u8(vzip1q_u8(negate_u8x16, negate_u8x16));
    int16x8_t negate_high_i16x8 = vreinterpretq_s16_u8(vzip2q_u8(negate_u8x16, negate_u8x16));
    int16x8_t magnitude_low_i16x8 = vreinterpretq_s16_u8(vzip1q_u8(low_byte_u8x16, high_byte_u8x16));
    int16x8_t magnitude_high_i16x8 = vreinterpretq_s16_u8(vzip2q_u8(low_byte_u8x16, high_byte_u8x16));
    *low_i16x8 = vsubq_s16(veorq_s16(magnitude_low_i16x8, negate_low_i16x8), negate_low_i16x8);
    *high_i16x8 = vsubq_s16(veorq_s16(magnitude_high_i16x8, negate_high_i16x8), negate_high_i16x8);
}

/** Loads 16 E3M2 codes as the signed halfwords @c nk_dot_e3m2x16_update_neonsdot multiplies. */
NUMKONG_INLINE void nk_load_e3m2x16_to_i16x16_neonsdot_(void const *src, nk_b256_vec_t *dst) {
    nk_e3m2x16_to_i16x8x2_neonsdot_(vld1q_u8((nk_u8_t const *)src), &dst->i16x8s[0], &dst->i16x8s[1]);
}

NUMKONG_INLINE void nk_partial_load_e3m2x16_to_i16x16_neonsdot_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_neon_(src, &codes_vec, n);
    nk_e3m2x16_to_i16x8x2_neonsdot_(codes_vec.u8x16, &dst->i16x8s[0], &dst->i16x8s[1]);
}

NUMKONG_INLINE void nk_dot_e3m2x16_update_neonsdot(nk_dot_e3m2x16_state_neonsdot_t *state, nk_b256_vec_t a,
                                                   nk_b256_vec_t b, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->sum_i32x4 = vmlal_s16(state->sum_i32x4, vget_low_s16(a.i16x8s[0]), vget_low_s16(b.i16x8s[0]));
    state->sum_i32x4 = vmlal_high_s16(state->sum_i32x4, a.i16x8s[0], b.i16x8s[0]);
    state->sum_i32x4 = vmlal_s16(state->sum_i32x4, vget_low_s16(a.i16x8s[1]), vget_low_s16(b.i16x8s[1]));
    state->sum_i32x4 = vmlal_high_s16(state->sum_i32x4, a.i16x8s[1], b.i16x8s[1]);
}

NUMKONG_INLINE void nk_dot_e3m2x16_finalize_neonsdot(                                               //
    nk_dot_e3m2x16_state_neonsdot_t const *state_a, nk_dot_e3m2x16_state_neonsdot_t const *state_b, //
    nk_dot_e3m2x16_state_neonsdot_t const *state_c, nk_dot_e3m2x16_state_neonsdot_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    nk_f32_t const scale = 1.0f / 256.0f;
    int32x4_t ab_i32x4 = vpaddq_s32(state_a->sum_i32x4, state_b->sum_i32x4);
    int32x4_t cd_i32x4 = vpaddq_s32(state_c->sum_i32x4, state_d->sum_i32x4);
    int32x4_t sums_i32x4 = vpaddq_s32(ab_i32x4, cd_i32x4);
    result->f32x4 = vmulq_n_f32(vcvtq_f32_s32(sums_i32x4), scale);
}

/** Adds a step's squared differences to @p squares_f32x4, squaring code differences with SDOT, as
 *  @c nk_dot_nvfp4x128_differences_update_neon does. */
NUMKONG_INLINE void nk_dot_nvfp4x128_differences_update_neonsdot(float32x4_t *squares_f32x4,
                                                                 nk_dot_nvfp4x128_operand_neon_t a,
                                                                 nk_dot_nvfp4x128_operand_neon_t b, nk_f32_t a_factor,
                                                                 nk_f32_t b_factor) {
    int32x4_t code_squares_i32x4[4];
    int8x16_t low_i8x16, high_i8x16;
    low_i8x16 = vsubq_s8(a.low_i8x16[0], b.low_i8x16[0]), high_i8x16 = vsubq_s8(a.high_i8x16[0], b.high_i8x16[0]);
    code_squares_i32x4[0] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), low_i8x16, low_i8x16), high_i8x16, high_i8x16);
    low_i8x16 = vsubq_s8(a.low_i8x16[1], b.low_i8x16[1]), high_i8x16 = vsubq_s8(a.high_i8x16[1], b.high_i8x16[1]);
    code_squares_i32x4[1] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), low_i8x16, low_i8x16), high_i8x16, high_i8x16);
    low_i8x16 = vsubq_s8(a.low_i8x16[2], b.low_i8x16[2]), high_i8x16 = vsubq_s8(a.high_i8x16[2], b.high_i8x16[2]);
    code_squares_i32x4[2] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), low_i8x16, low_i8x16), high_i8x16, high_i8x16);
    low_i8x16 = vsubq_s8(a.low_i8x16[3], b.low_i8x16[3]), high_i8x16 = vsubq_s8(a.high_i8x16[3], b.high_i8x16[3]);
    code_squares_i32x4[3] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), low_i8x16, low_i8x16), high_i8x16, high_i8x16);
    nk_dot_nvfp4x128_differences_join_neon_(squares_f32x4, a, b, a_factor, b_factor, code_squares_i32x4);
}

/** Eight SDOTs leave lanes [2r, 2r, 2r + 1, 2r + 1] per code register; pairwise adds put blocks 0-3
 *  and 4-7 in lane order, and an exact integer partial times an exact scale product is exact. */
NUMKONG_INLINE void nk_dot_nvfp4x128_update_neonsdot(nk_dot_nvfp4x128_state_neon_t *state,
                                                     nk_dot_nvfp4x128_operand_neon_t a,
                                                     nk_dot_nvfp4x128_operand_neon_t b, nk_size_t depth_offset,
                                                     nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    int32x4_t const zero_i32x4 = vdupq_n_s32(0);
    int32x4_t const first_i32x4 = vdotq_s32(vdotq_s32(zero_i32x4, a.low_i8x16[0], b.low_i8x16[0]), a.high_i8x16[0],
                                            b.high_i8x16[0]);
    int32x4_t const second_i32x4 = vdotq_s32(vdotq_s32(zero_i32x4, a.low_i8x16[1], b.low_i8x16[1]), a.high_i8x16[1],
                                             b.high_i8x16[1]);
    int32x4_t const third_i32x4 = vdotq_s32(vdotq_s32(zero_i32x4, a.low_i8x16[2], b.low_i8x16[2]), a.high_i8x16[2],
                                            b.high_i8x16[2]);
    int32x4_t const fourth_i32x4 = vdotq_s32(vdotq_s32(zero_i32x4, a.low_i8x16[3], b.low_i8x16[3]), a.high_i8x16[3],
                                             b.high_i8x16[3]);
    float32x4_t const leading_f32x4 = vcvtq_f32_s32(vpaddq_s32(first_i32x4, second_i32x4));
    float32x4_t const trailing_f32x4 = vcvtq_f32_s32(vpaddq_s32(third_i32x4, fourth_i32x4));
    float32x4_t const sum_f32x4 = vfmaq_f32(state->sum_f32x4, leading_f32x4,
                                            vmulq_f32(a.scales_f32x4[0], b.scales_f32x4[0]));
    state->sum_f32x4 = vfmaq_f32(sum_f32x4, trailing_f32x4, vmulq_f32(a.scales_f32x4[1], b.scales_f32x4[1]));
}

/** One 128-element step of four MX blocks: 8 SDOT sum block j exactly in lane j, then one wide-sum
 *  flush per lane. */
NUMKONG_INLINE void nk_dot_ue8m0_i8x128_update_neonsdot(nk_dot_ue8m0_state_neon_t *state,
                                                        nk_dot_ue8m0_i8x128_operand_neon_t a,
                                                        nk_dot_ue8m0_i8x128_operand_neon_t b, nk_size_t depth_offset,
                                                        nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    int32x4_t blocks_i32x4 = vdotq_s32(vdupq_n_s32(0), a.values_i8x16[0], b.values_i8x16[0]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[1], b.values_i8x16[1]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[2], b.values_i8x16[2]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[3], b.values_i8x16[3]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[4], b.values_i8x16[4]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[5], b.values_i8x16[5]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[6], b.values_i8x16[6]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[7], b.values_i8x16[7]);
    nk_dot_ue8m0_flush_neon_(state, vcvtq_f32_s32(blocks_i32x4), a.scales_i32x4, b.scales_i32x4);
}

NUMKONG_API nk_status_t nk_dot_mxfp4_neonsdot(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_i8x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp4x128_neon_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp4x128_neon_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp4x128_neon_(nk_mxfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp4x128_neon_(nk_mxfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_i8x128_update_neonsdot(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, -2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_neonsdot(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_i8x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_i8x128_update_neonsdot(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, -6);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_nvfp4_neonsdot(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_dot_nvfp4x128_state_neon_t state;
    nk_dot_nvfp4x128_operand_neon_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_nvfp4x128_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_neon_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_neon_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_neon_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_neon_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_nvfp4x128_update_neonsdot(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_neon(&state, &state, &state, &state, n, &sums_vec);
    *result = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_nvfp4_neonsdot(           //
    nk_nvfp4_cref_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_dims_(count, nk_nvfp4_k);
    // Sums dot the run with ones and squares dot it with itself; other strides step one block
    nk_dot_nvfp4x128_state_neon_t sum_state, sumsq_state;
    nk_dot_nvfp4x128_operand_neon_t ones_operand, operand;
    nk_b128_vec_t sums_vec;
    nk_nvfp4x128_ones_neon_(&ones_operand);
    nk_dot_nvfp4x128_init_neon(&sum_state), nk_dot_nvfp4x128_init_neon(&sumsq_state);
    nk_size_t const step_dimensions = stride == 8 ? 128 : 16;
    for (nk_size_t dimensions = 0; dimensions < count; dimensions += step_dimensions) {
        nk_size_t const active_dimensions = count - dimensions < step_dimensions ? count - dimensions : step_dimensions;
        nk_nvfp4_cref_t source;
        source.elements = data->elements + dimensions / 16 * stride;
        source.scales = data->scales + dimensions / 16 * (stride / 8), source.tensor_scale = data->tensor_scale;
        if (active_dimensions == 128) nk_load_nvfp4x128_neon_(source, &operand);
        else nk_partial_load_nvfp4x128_neon_(source, &operand, active_dimensions);
        nk_dot_nvfp4x128_update_neonsdot(&sum_state, operand, ones_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_neonsdot(&sumsq_state, operand, operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_neon(&sum_state, &sumsq_state, &sum_state, &sumsq_state, count, &sums_vec);
    *sum_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], data->tensor_scale, NUMKONG_NULL);
    *sumsq_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], data->tensor_scale, data->tensor_scale);
    return nk_success_k;
}

#pragma region Block Scaled Floats

/** One 64-element step of the lane layout: 4 SDOT sum each lane's 16-element group of one block,
 *  and one F32 flush applies the lane scales. */
NUMKONG_INLINE void nk_dot_scaled_i8x64_update_neonsdot(nk_dot_scaled_f32_state_neon_t *state,
                                                        nk_dot_scaled_i8x64_operand_neon_t a,
                                                        nk_dot_scaled_i8x64_operand_neon_t b) {
    int32x4_t blocks_i32x4 = vdotq_s32(vdupq_n_s32(0), a.values_i8x16[0], b.values_i8x16[0]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[1], b.values_i8x16[1]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[2], b.values_i8x16[2]);
    blocks_i32x4 = vdotq_s32(blocks_i32x4, a.values_i8x16[3], b.values_i8x16[3]);
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, vcvtq_f32_s32(blocks_i32x4),
                                 vmulq_f32(a.scales_f32x4, b.scales_f32x4));
}

#pragma endregion Block Scaled Floats

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONSDOT

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONSDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOT_NEONSDOT_H
