/**
 *  @file include/numkong/dot/v128relaxed.h
 *  @author Ash Vardanian
 *  @date January 31, 2026
 *  @brief SIMD-accelerated dot products for WASM.
 *
 *  Requires Emscripten 3.1.27+ with <tt>-msimd128 -mrelaxed-simd</tt> flags.
 *
 *  Key optimizations:
 *  - Uses relaxed FMA (f32x4.relaxed_madd, f64x2.relaxed_madd) for 2x throughput
 *  - Smart i8/u8 dot products using algebraic decomposition + correction terms
 *  - F64 upcasting variant for improved numerical precision, NEON-style
 *
 *  Smart i8 optimization decomposes b = b_7bit − 128 × signbit, so a · b = a · b_7bit − 128 × Σ
 *  a[i] over the lanes where b[i] < 0: a fast relaxed_dot_i8x16_i7x16 plus a SAD-like correction.
 *
 *  Smart u8 optimization decomposes b = b_7bit + 128 × highbit, so a · b = a · b_7bit + 128 × Σ
 *  a[i] over the lanes where b[i] ≥ 128. It is simpler than i8: the correction is positive, and a
 *  shift can replace the multiplication.
 *
 *  @sa include/numkong/dot/v128.h for the SIMD128 twins of the bf16, i8, u8, and u1 dot kernels.
 */

#ifndef NUMKONG_DOT_V128RELAXED_H
#define NUMKONG_DOT_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/types.h"    // `nk_u8_t`
#include "numkong/dot/v128.h" // `nk_dot2_f64x2_v128_`, `nk_dot_stable_sum_f64x2_v128_`, `nk_load_e5m2x4_to_f32x4_v128_`
#include "numkong/reduce/v128.h" // `nk_reduce_add_i32x4_v128_`
#include "numkong/reduce/v128relaxed.h" // `nk_reduce_add_i32x4_v128_`
#include "numkong/cast/serial.h" // `nk_partial_load_b8x16_serial_`
#include "numkong/cast/v128.h" // `nk_load_b128_v128_`
#include "numkong/cast/v128relaxed.h" // `nk_e4m3x4_to_f32x4_v128relaxed_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

/** Dot product of @p n F32 pairs, each widened to F64 before the fused multiply-add. */
NUMKONG_INLINE nk_f64_t nk_dot_f32_widened_v128relaxed_(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n) {
    v128_t sum_f64x2 = wasm_f64x2_splat(0.0);
    nk_f32_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b64_vec_t a_f32_vec, b_f32_vec;

nk_dot_f32_widened_v128relaxed_cycle:
    if (count_scalars < 2) {
        nk_partial_load_b32x2_serial_(a_scalars, &a_f32_vec, count_scalars);
        nk_partial_load_b32x2_serial_(b_scalars, &b_f32_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b64_serial_(a_scalars, &a_f32_vec);
        nk_load_b64_serial_(b_scalars, &b_f32_vec);
        a_scalars += 2, b_scalars += 2, count_scalars -= 2;
    }
    v128_t a_f32x2 = wasm_i64x2_splat(a_f32_vec.u64);
    v128_t b_f32x2 = wasm_i64x2_splat(b_f32_vec.u64);
    v128_t a_f64x2 = wasm_f64x2_promote_low_f32x4(a_f32x2);
    v128_t b_f64x2 = wasm_f64x2_promote_low_f32x4(b_f32x2);
    sum_f64x2 = wasm_f64x2_relaxed_madd(a_f64x2, b_f64x2, sum_f64x2);
    if (count_scalars) goto nk_dot_f32_widened_v128relaxed_cycle;
    return nk_reduce_add_f64x2_v128_(sum_f64x2);
}

#pragma region Block Scaled Floats

/** Widens 8 UE4M3 scales to F32 of value × 2⁻⁸.
 *  The seven value bits under the F32 sign are value × 2⁻¹²⁰, exact for subnormals too, so an exact
 *  multiply by 2¹¹² lands them; 0x7F becomes NaN. */
NUMKONG_INLINE void nk_ue4m3x8_to_f32x8_shifted_v128relaxed_(v128_t scales_u8x8, v128_t *low_f32x4,
                                                             v128_t *high_f32x4) {
    v128_t const codes_u16x8 = wasm_u16x8_extend_low_u8x16(wasm_v128_and(scales_u8x8, wasm_u8x16_splat(0x7F)));
    v128_t const power_f32x4 = wasm_f32x4_splat(0x1p112f), nan_f32x4 = wasm_f32x4_splat(nk_f32_nan_());
    v128_t const nan_code_u32x4 = wasm_u32x4_splat(0x7F);
    v128_t const low_u32x4 = wasm_u32x4_extend_low_u16x8(codes_u16x8);
    v128_t const high_u32x4 = wasm_u32x4_extend_high_u16x8(codes_u16x8);
    *low_f32x4 = wasm_v128_bitselect(nan_f32x4, wasm_f32x4_mul(wasm_i32x4_shl(low_u32x4, 20), power_f32x4),
                                     wasm_i32x4_eq(low_u32x4, nan_code_u32x4));
    *high_f32x4 = wasm_v128_bitselect(nan_f32x4, wasm_f32x4_mul(wasm_i32x4_shl(high_u32x4, 20), power_f32x4),
                                      wasm_i32x4_eq(high_u32x4, nan_code_u32x4));
}

/** 128 NVFP4 values of one planar row: doubled codes as signed bytes, even elements in @c low_i8x16
 *  and odd ones in @c high_i8x16, so lanes 0-1 of register r hold block 2r and lanes 2-3 its
 *  successor, and the eight block scales in F32 times 2⁻⁸. */
typedef struct nk_dot_nvfp4x128_operand_v128relaxed_t {
    v128_t low_i8x16[4], high_i8x16[4];
    v128_t scales_f32x4[2];
} nk_dot_nvfp4x128_operand_v128relaxed_t;

/** Block partials times their scale products, relative to both tensor scales, times 2⁻¹⁴. */
typedef struct nk_dot_nvfp4x128_state_v128relaxed_t {
    v128_t sum_f32x4;
} nk_dot_nvfp4x128_state_v128relaxed_t;

/** Lifts 64 code bytes and 8 scale bytes into the operand both loaders fill. */
NUMKONG_INLINE void nk_nvfp4x128_to_operand_v128relaxed_(v128_t const *codes_u8x16, v128_t scales_u8x8,
                                                         nk_dot_nvfp4x128_operand_v128relaxed_t *destination) {
    v128_t const lut_i8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    v128_t const nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    destination->low_i8x16[0] = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_v128_and(codes_u8x16[0], nibble_mask_u8x16));
    destination->low_i8x16[1] = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_v128_and(codes_u8x16[1], nibble_mask_u8x16));
    destination->low_i8x16[2] = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_v128_and(codes_u8x16[2], nibble_mask_u8x16));
    destination->low_i8x16[3] = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_v128_and(codes_u8x16[3], nibble_mask_u8x16));
    destination->high_i8x16[0] = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_u8x16_shr(codes_u8x16[0], 4));
    destination->high_i8x16[1] = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_u8x16_shr(codes_u8x16[1], 4));
    destination->high_i8x16[2] = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_u8x16_shr(codes_u8x16[2], 4));
    destination->high_i8x16[3] = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_u8x16_shr(codes_u8x16[3], 4));
    nk_ue4m3x8_to_f32x8_shifted_v128relaxed_(scales_u8x8, &destination->scales_f32x4[0], &destination->scales_f32x4[1]);
}

NUMKONG_INLINE void nk_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_t source,
                                                   nk_dot_nvfp4x128_operand_v128relaxed_t *destination) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    v128_t const codes_u8x16[4] = {wasm_v128_load(codes), wasm_v128_load(codes + 16), wasm_v128_load(codes + 32),
                                   wasm_v128_load(codes + 48)};
    nk_nvfp4x128_to_operand_v128relaxed_(codes_u8x16, wasm_v128_load64_zero(source.scales), destination);
}

/** The first @p dimensions of a step, a multiple of 16; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_t source,
                                                           nk_dot_nvfp4x128_operand_v128relaxed_t *destination,
                                                           nk_size_t dimensions) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements, *scales = (nk_u8_t const *)source.scales;
    nk_size_t const blocks = dimensions / 16;
    v128_t const zero_u8x16 = wasm_i64x2_splat(0);
    // Every block holds 8 code bytes, so codes load in 64-bit halves
    v128_t const first_u8x16 = blocks > 0 ? wasm_v128_load64_zero(codes) : zero_u8x16;
    v128_t const second_u8x16 = blocks > 2 ? wasm_v128_load64_zero(codes + 16) : zero_u8x16;
    v128_t const third_u8x16 = blocks > 4 ? wasm_v128_load64_zero(codes + 32) : zero_u8x16;
    v128_t const fourth_u8x16 = blocks > 6 ? wasm_v128_load64_zero(codes + 48) : zero_u8x16;
    v128_t const codes_u8x16[4] = {blocks > 1 ? wasm_v128_load64_lane(codes + 8, first_u8x16, 1) : first_u8x16,
                                   blocks > 3 ? wasm_v128_load64_lane(codes + 24, second_u8x16, 1) : second_u8x16,
                                   blocks > 5 ? wasm_v128_load64_lane(codes + 40, third_u8x16, 1) : third_u8x16,
                                   fourth_u8x16};
    // At most 7 scale bytes, gathered as 4, 2 and 1 of them
    nk_u64_t scales_word = 0;
    if (blocks & 4) scales_word = *(nk_u32_unaligned_t const *)scales;
    if (blocks & 2)
        scales_word |= (nk_u64_t) * (nk_u16_unaligned_t const *)(scales + (blocks & 4)) << (8 * (blocks & 4));
    if (blocks & 1) scales_word |= (nk_u64_t)scales[blocks & 6] << (8 * (blocks & 6));
    nk_nvfp4x128_to_operand_v128relaxed_(codes_u8x16, wasm_i64x2_make((nk_i64_t)scales_word, 0), destination);
}

NUMKONG_INLINE void nk_dot_nvfp4x128_init_v128relaxed(nk_dot_nvfp4x128_state_v128relaxed_t *state) {
    state->sum_f32x4 = wasm_f32x4_splat(0);
}

/** The relaxed dot takes 7-bit magnitudes on its right, so B's signs move onto A; each lane sums
 *  four products of one block, and even and odd lanes add into blocks 0-3 and 4-7 in lane order. */
NUMKONG_INLINE void nk_dot_nvfp4x128_update_v128relaxed(nk_dot_nvfp4x128_state_v128relaxed_t *state,
                                                        nk_dot_nvfp4x128_operand_v128relaxed_t a,
                                                        nk_dot_nvfp4x128_operand_v128relaxed_t b,
                                                        nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    v128_t const zero_i32x4 = wasm_i32x4_splat(0);
    v128_t const first_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_bitselect(wasm_i8x16_neg(a.high_i8x16[0]), a.high_i8x16[0],
                            wasm_i8x16_lt(b.high_i8x16[0], zero_i32x4)),
        wasm_i8x16_abs(b.high_i8x16[0]),
        wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_bitselect(wasm_i8x16_neg(a.low_i8x16[0]), a.low_i8x16[0],
                                                                   wasm_i8x16_lt(b.low_i8x16[0], zero_i32x4)),
                                               wasm_i8x16_abs(b.low_i8x16[0]), zero_i32x4));
    v128_t const second_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_bitselect(wasm_i8x16_neg(a.high_i8x16[1]), a.high_i8x16[1],
                            wasm_i8x16_lt(b.high_i8x16[1], zero_i32x4)),
        wasm_i8x16_abs(b.high_i8x16[1]),
        wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_bitselect(wasm_i8x16_neg(a.low_i8x16[1]), a.low_i8x16[1],
                                                                   wasm_i8x16_lt(b.low_i8x16[1], zero_i32x4)),
                                               wasm_i8x16_abs(b.low_i8x16[1]), zero_i32x4));
    v128_t const third_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_bitselect(wasm_i8x16_neg(a.high_i8x16[2]), a.high_i8x16[2],
                            wasm_i8x16_lt(b.high_i8x16[2], zero_i32x4)),
        wasm_i8x16_abs(b.high_i8x16[2]),
        wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_bitselect(wasm_i8x16_neg(a.low_i8x16[2]), a.low_i8x16[2],
                                                                   wasm_i8x16_lt(b.low_i8x16[2], zero_i32x4)),
                                               wasm_i8x16_abs(b.low_i8x16[2]), zero_i32x4));
    v128_t const fourth_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_bitselect(wasm_i8x16_neg(a.high_i8x16[3]), a.high_i8x16[3],
                            wasm_i8x16_lt(b.high_i8x16[3], zero_i32x4)),
        wasm_i8x16_abs(b.high_i8x16[3]),
        wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_bitselect(wasm_i8x16_neg(a.low_i8x16[3]), a.low_i8x16[3],
                                                                   wasm_i8x16_lt(b.low_i8x16[3], zero_i32x4)),
                                               wasm_i8x16_abs(b.low_i8x16[3]), zero_i32x4));
    v128_t const leading_i32x4 = wasm_i32x4_add(wasm_i32x4_shuffle(first_i32x4, second_i32x4, 0, 2, 4, 6),
                                                wasm_i32x4_shuffle(first_i32x4, second_i32x4, 1, 3, 5, 7));
    v128_t const trailing_i32x4 = wasm_i32x4_add(wasm_i32x4_shuffle(third_i32x4, fourth_i32x4, 0, 2, 4, 6),
                                                 wasm_i32x4_shuffle(third_i32x4, fourth_i32x4, 1, 3, 5, 7));
    v128_t const sum_f32x4 = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(leading_i32x4),
                                                     wasm_f32x4_mul(a.scales_f32x4[0], b.scales_f32x4[0]),
                                                     state->sum_f32x4);
    state->sum_f32x4 = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(trailing_i32x4),
                                               wasm_f32x4_mul(a.scales_f32x4[1], b.scales_f32x4[1]), sum_f32x4);
}

NUMKONG_INLINE void nk_dot_nvfp4x128_finalize_v128relaxed(                                                    //
    nk_dot_nvfp4x128_state_v128relaxed_t const *state_a, nk_dot_nvfp4x128_state_v128relaxed_t const *state_b, //
    nk_dot_nvfp4x128_state_v128relaxed_t const *state_c, nk_dot_nvfp4x128_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // Doubled codes give 4, and scales held at 2⁻⁸ give 2⁻¹⁶: 2¹⁶ / 4
    result->f32s[0] = nk_reduce_add_f32x4_v128_(state_a->sum_f32x4) * 16384.0f;
    result->f32s[1] = nk_reduce_add_f32x4_v128_(state_b->sum_f32x4) * 16384.0f;
    result->f32s[2] = nk_reduce_add_f32x4_v128_(state_c->sum_f32x4) * 16384.0f;
    result->f32s[3] = nk_reduce_add_f32x4_v128_(state_d->sum_f32x4) * 16384.0f;
}

/** Adds a step's squared differences to @p squares_f32x4: elements are doubled codes under block
 *  scales held at 2⁻⁸ and times @p a_factor or @p b_factor, so the sum is 2⁻¹⁴ of the squares.
 *  Blocks whose scaled scales match square their exact integer code differences times the scale
 *  squared; the rest subtract exact F32 elements once. The step sums apart from the total. */
NUMKONG_INLINE void nk_dot_nvfp4x128_differences_update_v128relaxed(v128_t *squares_f32x4,
                                                                    nk_dot_nvfp4x128_operand_v128relaxed_t a,
                                                                    nk_dot_nvfp4x128_operand_v128relaxed_t b,
                                                                    nk_f32_t a_factor, nk_f32_t b_factor) {
    v128_t const a_scales_f32x4[2] = {wasm_f32x4_mul(a.scales_f32x4[0], wasm_f32x4_splat(a_factor)),
                                      wasm_f32x4_mul(a.scales_f32x4[1], wasm_f32x4_splat(a_factor))};
    v128_t const b_scales_f32x4[2] = {wasm_f32x4_mul(b.scales_f32x4[0], wasm_f32x4_splat(b_factor)),
                                      wasm_f32x4_mul(b.scales_f32x4[1], wasm_f32x4_splat(b_factor))};
    v128_t const first_matched_u32x4 = wasm_f32x4_eq(a_scales_f32x4[0], b_scales_f32x4[0]);
    v128_t const second_matched_u32x4 = wasm_f32x4_eq(a_scales_f32x4[1], b_scales_f32x4[1]);
    nk_u32_t const differing_bits = ~(wasm_i32x4_bitmask(first_matched_u32x4) | wasm_i32x4_bitmask(second_matched_u32x4)
                                                                                    << 4);
    // Code differences stay within ±24, inside the 7-bit operand the relaxed dot requires
    v128_t code_squares_i32x4[4], low_i8x16, high_i8x16;
    low_i8x16 = wasm_i8x16_sub(a.low_i8x16[0], b.low_i8x16[0]),
    high_i8x16 = wasm_i8x16_sub(a.high_i8x16[0], b.high_i8x16[0]);
    code_squares_i32x4[0] = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        low_i8x16, low_i8x16, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(high_i8x16, high_i8x16, wasm_i32x4_splat(0)));
    low_i8x16 = wasm_i8x16_sub(a.low_i8x16[1], b.low_i8x16[1]),
    high_i8x16 = wasm_i8x16_sub(a.high_i8x16[1], b.high_i8x16[1]);
    code_squares_i32x4[1] = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        low_i8x16, low_i8x16, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(high_i8x16, high_i8x16, wasm_i32x4_splat(0)));
    low_i8x16 = wasm_i8x16_sub(a.low_i8x16[2], b.low_i8x16[2]),
    high_i8x16 = wasm_i8x16_sub(a.high_i8x16[2], b.high_i8x16[2]);
    code_squares_i32x4[2] = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        low_i8x16, low_i8x16, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(high_i8x16, high_i8x16, wasm_i32x4_splat(0)));
    low_i8x16 = wasm_i8x16_sub(a.low_i8x16[3], b.low_i8x16[3]),
    high_i8x16 = wasm_i8x16_sub(a.high_i8x16[3], b.high_i8x16[3]);
    code_squares_i32x4[3] = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        low_i8x16, low_i8x16, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(high_i8x16, high_i8x16, wasm_i32x4_splat(0)));
    v128_t const first_squares_f32x4 = wasm_f32x4_mul(
        wasm_f32x4_convert_i32x4(
            wasm_i32x4_add(wasm_i32x4_shuffle(code_squares_i32x4[0], code_squares_i32x4[1], 0, 2, 4, 6),
                           wasm_i32x4_shuffle(code_squares_i32x4[0], code_squares_i32x4[1], 1, 3, 5, 7))),
        wasm_f32x4_mul(a_scales_f32x4[0], a_scales_f32x4[0]));
    v128_t const second_squares_f32x4 = wasm_f32x4_mul(
        wasm_f32x4_convert_i32x4(
            wasm_i32x4_add(wasm_i32x4_shuffle(code_squares_i32x4[2], code_squares_i32x4[3], 0, 2, 4, 6),
                           wasm_i32x4_shuffle(code_squares_i32x4[2], code_squares_i32x4[3], 1, 3, 5, 7))),
        wasm_f32x4_mul(a_scales_f32x4[1], a_scales_f32x4[1]));
    v128_t step_f32x4 = wasm_f32x4_add(wasm_v128_and(first_matched_u32x4, first_squares_f32x4),
                                       wasm_v128_and(second_matched_u32x4, second_squares_f32x4));
    v128_t a_scale_f32x4, b_scale_f32x4, difference_f32x4, a_i16x8, b_i16x8;
    if (differing_bits & 0x01) {
        a_scale_f32x4 = wasm_i32x4_shuffle(a_scales_f32x4[0], a_scales_f32x4[0], 0, 0, 0, 0);
        b_scale_f32x4 = wasm_i32x4_shuffle(b_scales_f32x4[0], b_scales_f32x4[0], 0, 0, 0, 0);
        a_i16x8 = wasm_i16x8_extend_low_i8x16(a.low_i8x16[0]), b_i16x8 = wasm_i16x8_extend_low_i8x16(b.low_i8x16[0]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = wasm_i16x8_extend_low_i8x16(a.high_i8x16[0]), b_i16x8 = wasm_i16x8_extend_low_i8x16(b.high_i8x16[0]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x02) {
        a_scale_f32x4 = wasm_i32x4_shuffle(a_scales_f32x4[0], a_scales_f32x4[0], 1, 1, 1, 1);
        b_scale_f32x4 = wasm_i32x4_shuffle(b_scales_f32x4[0], b_scales_f32x4[0], 1, 1, 1, 1);
        a_i16x8 = wasm_i16x8_extend_high_i8x16(a.low_i8x16[0]), b_i16x8 = wasm_i16x8_extend_high_i8x16(b.low_i8x16[0]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = wasm_i16x8_extend_high_i8x16(a.high_i8x16[0]),
        b_i16x8 = wasm_i16x8_extend_high_i8x16(b.high_i8x16[0]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x04) {
        a_scale_f32x4 = wasm_i32x4_shuffle(a_scales_f32x4[0], a_scales_f32x4[0], 2, 2, 2, 2);
        b_scale_f32x4 = wasm_i32x4_shuffle(b_scales_f32x4[0], b_scales_f32x4[0], 2, 2, 2, 2);
        a_i16x8 = wasm_i16x8_extend_low_i8x16(a.low_i8x16[1]), b_i16x8 = wasm_i16x8_extend_low_i8x16(b.low_i8x16[1]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = wasm_i16x8_extend_low_i8x16(a.high_i8x16[1]), b_i16x8 = wasm_i16x8_extend_low_i8x16(b.high_i8x16[1]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x08) {
        a_scale_f32x4 = wasm_i32x4_shuffle(a_scales_f32x4[0], a_scales_f32x4[0], 3, 3, 3, 3);
        b_scale_f32x4 = wasm_i32x4_shuffle(b_scales_f32x4[0], b_scales_f32x4[0], 3, 3, 3, 3);
        a_i16x8 = wasm_i16x8_extend_high_i8x16(a.low_i8x16[1]), b_i16x8 = wasm_i16x8_extend_high_i8x16(b.low_i8x16[1]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = wasm_i16x8_extend_high_i8x16(a.high_i8x16[1]),
        b_i16x8 = wasm_i16x8_extend_high_i8x16(b.high_i8x16[1]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x10) {
        a_scale_f32x4 = wasm_i32x4_shuffle(a_scales_f32x4[1], a_scales_f32x4[1], 0, 0, 0, 0);
        b_scale_f32x4 = wasm_i32x4_shuffle(b_scales_f32x4[1], b_scales_f32x4[1], 0, 0, 0, 0);
        a_i16x8 = wasm_i16x8_extend_low_i8x16(a.low_i8x16[2]), b_i16x8 = wasm_i16x8_extend_low_i8x16(b.low_i8x16[2]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = wasm_i16x8_extend_low_i8x16(a.high_i8x16[2]), b_i16x8 = wasm_i16x8_extend_low_i8x16(b.high_i8x16[2]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x20) {
        a_scale_f32x4 = wasm_i32x4_shuffle(a_scales_f32x4[1], a_scales_f32x4[1], 1, 1, 1, 1);
        b_scale_f32x4 = wasm_i32x4_shuffle(b_scales_f32x4[1], b_scales_f32x4[1], 1, 1, 1, 1);
        a_i16x8 = wasm_i16x8_extend_high_i8x16(a.low_i8x16[2]), b_i16x8 = wasm_i16x8_extend_high_i8x16(b.low_i8x16[2]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = wasm_i16x8_extend_high_i8x16(a.high_i8x16[2]),
        b_i16x8 = wasm_i16x8_extend_high_i8x16(b.high_i8x16[2]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x40) {
        a_scale_f32x4 = wasm_i32x4_shuffle(a_scales_f32x4[1], a_scales_f32x4[1], 2, 2, 2, 2);
        b_scale_f32x4 = wasm_i32x4_shuffle(b_scales_f32x4[1], b_scales_f32x4[1], 2, 2, 2, 2);
        a_i16x8 = wasm_i16x8_extend_low_i8x16(a.low_i8x16[3]), b_i16x8 = wasm_i16x8_extend_low_i8x16(b.low_i8x16[3]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = wasm_i16x8_extend_low_i8x16(a.high_i8x16[3]), b_i16x8 = wasm_i16x8_extend_low_i8x16(b.high_i8x16[3]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x80) {
        a_scale_f32x4 = wasm_i32x4_shuffle(a_scales_f32x4[1], a_scales_f32x4[1], 3, 3, 3, 3);
        b_scale_f32x4 = wasm_i32x4_shuffle(b_scales_f32x4[1], b_scales_f32x4[1], 3, 3, 3, 3);
        a_i16x8 = wasm_i16x8_extend_high_i8x16(a.low_i8x16[3]), b_i16x8 = wasm_i16x8_extend_high_i8x16(b.low_i8x16[3]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = wasm_i16x8_extend_high_i8x16(a.high_i8x16[3]),
        b_i16x8 = wasm_i16x8_extend_high_i8x16(b.high_i8x16[3]);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = wasm_f32x4_relaxed_nmadd(
            wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(b_i16x8)), b_scale_f32x4,
            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a_i16x8)), a_scale_f32x4));
        step_f32x4 = wasm_f32x4_relaxed_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    *squares_f32x4 = wasm_f32x4_add(*squares_f32x4, step_f32x4);
}

/** The operand of 128 values of 1 under unit scales, whose dot with a row sums the row. */
NUMKONG_INLINE void nk_nvfp4x128_ones_v128relaxed_(nk_dot_nvfp4x128_operand_v128relaxed_t *destination) {
    v128_t const twos_i8x16 = wasm_i8x16_splat(2);
    destination->low_i8x16[0] = destination->low_i8x16[1] = destination->low_i8x16[2] = twos_i8x16;
    destination->low_i8x16[3] = destination->high_i8x16[0] = destination->high_i8x16[1] = twos_i8x16;
    destination->high_i8x16[2] = destination->high_i8x16[3] = twos_i8x16;
    destination->scales_f32x4[0] = destination->scales_f32x4[1] = wasm_f32x4_splat(0x1p-8f);
}

/** Lane i is two to the power of lane i of @p exponents_i32x4, each in [−126, 127]. */
NUMKONG_INLINE v128_t nk_f32x4_powers_of_two_v128relaxed_(v128_t exponents_i32x4) {
    return wasm_i32x4_shl(wasm_i32x4_add(exponents_i32x4, wasm_i32x4_splat(127)), 23);
}

/** Squared norms as mantissas times four to the power of @p halves_i32x4, clamped to [−63, 63]:
 *  normal norms take mantissas in [1, 4), and zeros, NaNs and infinities stay themselves. */
NUMKONG_INLINE v128_t nk_f32x4_split_squares_v128relaxed_(v128_t squares_f32x4, v128_t *halves_i32x4) {
    v128_t const biased_i32x4 = wasm_v128_and(wasm_u32x4_shr(squares_f32x4, 23), wasm_i32x4_splat(0xFF));
    v128_t const exponents_i32x4 = wasm_i32x4_shr(wasm_i32x4_sub(biased_i32x4, wasm_i32x4_splat(127)), 1);
    *halves_i32x4 = wasm_i32x4_max(wasm_i32x4_min(exponents_i32x4, wasm_i32x4_splat(63)), wasm_i32x4_splat(-63));
    return wasm_f32x4_mul(squares_f32x4,
                          nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_neg(wasm_i32x4_shl(*halves_i32x4, 1))));
}

/*  Finishers of four relative sums, as on NEON: lane i's dot is values[i] · mantissa ·
 *  2^(row_exponent + column_exponents[i]), and its squared norms are row_norm · 4^row_exponent and
 *  column_norms[i] · 4^column_exponents[i]. */

/** Dot products in three power-of-two steps, so only subnormal results round twice; the norms go
 *  unused. */
NUMKONG_INLINE void nk_dot_f32x4_from_relative_v128relaxed_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                            nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                            nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_unused_(row_norm), nk_unused_(column_norms);
    v128_t const lowest_i32x4 = wasm_i32x4_splat(-126), highest_i32x4 = wasm_i32x4_splat(127);
    v128_t exponents_i32x4 = wasm_i32x4_add(wasm_v128_load(column_exponents), wasm_i32x4_splat(row_exponent));
    exponents_i32x4 = wasm_i32x4_max(wasm_i32x4_min(exponents_i32x4, wasm_i32x4_splat(381)), wasm_i32x4_splat(-378));
    v128_t values_f32x4 = wasm_f32x4_mul(values->v128, wasm_f32x4_splat(mantissa));
    v128_t part_i32x4 = wasm_i32x4_max(wasm_i32x4_min(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values_f32x4 = wasm_f32x4_mul(values_f32x4, nk_f32x4_powers_of_two_v128relaxed_(part_i32x4));
    exponents_i32x4 = wasm_i32x4_sub(exponents_i32x4, part_i32x4);
    part_i32x4 = wasm_i32x4_max(wasm_i32x4_min(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values_f32x4 = wasm_f32x4_mul(values_f32x4, nk_f32x4_powers_of_two_v128relaxed_(part_i32x4));
    exponents_i32x4 = wasm_i32x4_sub(exponents_i32x4, part_i32x4);
    part_i32x4 = wasm_i32x4_max(wasm_i32x4_min(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values->v128 = wasm_f32x4_mul(values_f32x4, nk_f32x4_powers_of_two_v128relaxed_(part_i32x4));
}

/** Angular distances, where the exponents cancel: 0 for two zero vectors, else 1 for a zero dot,
 *  else max(0, 1 − cosine); NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_relative_v128relaxed_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                                nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                                nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    v128_t const zeros_f32x4 = wasm_f32x4_splat(0), ones_f32x4 = wasm_f32x4_splat(1);
    v128_t const row_norms_f32x4 = wasm_f32x4_splat(row_norm), column_norms_f32x4 = wasm_v128_load(column_norms);
    v128_t row_halves_i32x4, column_halves_i32x4;
    v128_t const row_mantissas_f32x4 = nk_f32x4_split_squares_v128relaxed_(row_norms_f32x4, &row_halves_i32x4);
    v128_t const column_mantissas_f32x4 = nk_f32x4_split_squares_v128relaxed_(column_norms_f32x4, &column_halves_i32x4);
    v128_t const dots_f32x4 = wasm_f32x4_mul(values->v128, wasm_f32x4_splat(mantissa));
    // Over both halves the dot is the cosine times the root of the mantissas' product, at most 4
    v128_t const scaled_f32x4 = wasm_f32x4_mul(
        dots_f32x4,
        nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_neg(wasm_i32x4_add(row_halves_i32x4, column_halves_i32x4))));
    v128_t const cosines_f32x4 = wasm_f32x4_div(
        scaled_f32x4, wasm_f32x4_sqrt(wasm_f32x4_mul(row_mantissas_f32x4, column_mantissas_f32x4)));
    // The maximum passes NaNs on
    v128_t angular_f32x4 = wasm_f32x4_max(wasm_f32x4_sub(ones_f32x4, cosines_f32x4), zeros_f32x4);
    angular_f32x4 = wasm_v128_bitselect(ones_f32x4, angular_f32x4, wasm_f32x4_eq(dots_f32x4, zeros_f32x4));
    v128_t const empty_f32x4 = wasm_v128_and(wasm_f32x4_eq(row_norms_f32x4, zeros_f32x4),
                                             wasm_f32x4_eq(column_norms_f32x4, zeros_f32x4));
    values->v128 = wasm_v128_bitselect(zeros_f32x4, angular_f32x4, empty_f32x4);
}

/** Angular distances from relative dots and prepared lines, the inverse square roots of their
 *  squared norms, whose exponents cancel: 0 for two zero vectors, 1 for a zero dot, else one fused
 *  step per cell, clamped at zero; NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_prepared_v128relaxed_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                                nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                                nk_f32_t row_inverse, nk_f32_t const *column_inverses) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    v128_t const zeros_f32x4 = wasm_f32x4_splat(0), ones_f32x4 = wasm_f32x4_splat(1);
    v128_t const infinities_f32x4 = wasm_f32x4_splat(NUMKONG_F32_INF);
    v128_t const column_inverses_f32x4 = wasm_v128_load(column_inverses), dots_f32x4 = values->v128;
    v128_t const angular_f32x4 = wasm_f32x4_sub(
        ones_f32x4,
        wasm_f32x4_mul(wasm_f32x4_mul(dots_f32x4, wasm_f32x4_splat(mantissa * row_inverse)), column_inverses_f32x4));
    v128_t const empty_f32x4 = wasm_v128_and(wasm_f32x4_eq(wasm_f32x4_splat(row_inverse), infinities_f32x4),
                                             wasm_f32x4_eq(column_inverses_f32x4, infinities_f32x4));
    // The maximum passes NaNs on
    values->v128 = wasm_v128_bitselect(wasm_v128_bitselect(zeros_f32x4, ones_f32x4, empty_f32x4),
                                       wasm_f32x4_max(angular_f32x4, zeros_f32x4),
                                       wasm_f32x4_eq(dots_f32x4, zeros_f32x4));
}

/** Euclidean distances from dots over the leading squared norm's even power of two, clamped
 *  at zero, with the root scaled back by half that power and rounded once. A NaN in any
 *  operand gives NaN. */
NUMKONG_INLINE void nk_euclidean_f32x4_from_relative_v128relaxed_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                                  nk_i32_t row_exponent,
                                                                  nk_i32_t const *column_exponents, nk_f32_t row_norm,
                                                                  nk_f32_t const *column_norms) {
    v128_t const zeros_f32x4 = wasm_f32x4_splat(0);
    v128_t const row_norms_f32x4 = wasm_f32x4_splat(row_norm), column_norms_f32x4 = wasm_v128_load(column_norms);
    v128_t row_halves_i32x4, column_halves_i32x4;
    v128_t const row_mantissas_f32x4 = nk_f32x4_split_squares_v128relaxed_(row_norms_f32x4, &row_halves_i32x4);
    v128_t const column_mantissas_f32x4 = nk_f32x4_split_squares_v128relaxed_(column_norms_f32x4, &column_halves_i32x4);
    // Squared norms are their mantissas times 2^powers, even powers, and zero norms never lead
    v128_t const lowest_i32x4 = wasm_i32x4_splat(-126), floor_i32x4 = wasm_i32x4_splat(-(1 << 20));
    v128_t const row_powers_i32x4 = wasm_v128_bitselect(
        floor_i32x4, wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_splat(row_exponent), row_halves_i32x4), 1),
        wasm_f32x4_eq(row_norms_f32x4, zeros_f32x4));
    v128_t const column_powers_i32x4 = wasm_v128_bitselect(
        floor_i32x4, wasm_i32x4_shl(wasm_i32x4_add(wasm_v128_load(column_exponents), column_halves_i32x4), 1),
        wasm_f32x4_eq(column_norms_f32x4, zeros_f32x4));
    v128_t const top_i32x4 = wasm_i32x4_max(row_powers_i32x4, column_powers_i32x4);
    // Each term over 2^top is at most 8, so shifts clamped at 2^-126 only drop negligible bits
    v128_t const row_terms_f32x4 = wasm_f32x4_mul(
        row_mantissas_f32x4,
        nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_max(wasm_i32x4_sub(row_powers_i32x4, top_i32x4), lowest_i32x4)));
    v128_t const column_terms_f32x4 = wasm_f32x4_mul(
        column_mantissas_f32x4, nk_f32x4_powers_of_two_v128relaxed_(
                                    wasm_i32x4_max(wasm_i32x4_sub(column_powers_i32x4, top_i32x4), lowest_i32x4)));
    v128_t const mean_powers_i32x4 = wasm_i32x4_shr(wasm_i32x4_add(row_powers_i32x4, column_powers_i32x4), 1);
    v128_t dot_terms_f32x4 = wasm_f32x4_mul(values->v128, wasm_f32x4_splat(2 * mantissa));
    dot_terms_f32x4 = wasm_f32x4_mul(
        dot_terms_f32x4,
        nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_neg(wasm_i32x4_add(row_halves_i32x4, column_halves_i32x4))));
    dot_terms_f32x4 = wasm_f32x4_mul(dot_terms_f32x4, nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_max(
                                                          wasm_i32x4_sub(mean_powers_i32x4, top_i32x4), lowest_i32x4)));
    // The maximum passes NaNs on
    v128_t const squares_f32x4 = wasm_f32x4_max(
        wasm_f32x4_sub(wasm_f32x4_add(row_terms_f32x4, column_terms_f32x4), dot_terms_f32x4), zeros_f32x4);
    // Nonzero roots lie in 2^-75 … 4, so two powers of two reach every finite result
    v128_t const halves_i32x4 = wasm_i32x4_max(wasm_i32x4_min(wasm_i32x4_shr(top_i32x4, 1), wasm_i32x4_splat(254)),
                                               wasm_i32x4_splat(-252));
    v128_t const first_i32x4 = wasm_i32x4_max(wasm_i32x4_min(halves_i32x4, wasm_i32x4_splat(127)), lowest_i32x4);
    v128_t const roots_f32x4 = wasm_f32x4_mul(wasm_f32x4_sqrt(squares_f32x4),
                                              nk_f32x4_powers_of_two_v128relaxed_(first_i32x4));
    values->v128 = wasm_f32x4_mul(roots_f32x4,
                                  nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_sub(halves_i32x4, first_i32x4)));
}

#pragma endregion Block Scaled Floats

#pragma region MX One To One

/*  One-to-one MX kits: four 32-element blocks per step, every element widened exactly to F32, each
 *  block's F32 sum exact for MXFP4 and MXFP6 and rounded for MXFP8, added to lane j as a wide sum:
 *  an F32 sum relative to two to the power of its lane's largest scale-code sum so far. */

/** 128 MX values widened to F32, registers 8j to 8j + 7 in block j, and the four scale codes. */
typedef struct nk_dot_ue8m0_f32x128_operand_v128relaxed_t {
    v128_t values_f32x4[32];
    v128_t scales_i32x4;
} nk_dot_ue8m0_f32x128_operand_v128relaxed_t;

/** Lane j sums the partials of the blocks at position j of every step, relative to two to the power
 *  of its exponent, the largest code sum of its nonzero partials, less 254. */
typedef struct nk_dot_ue8m0_state_v128relaxed_t {
    v128_t sums_f32x4;
    v128_t exponents_i32x4;
} nk_dot_ue8m0_state_v128relaxed_t;

/** The four UE8M0 codes at @p scales, past @p blocks of them zero, widened to words. */
NUMKONG_INLINE v128_t nk_partial_load_ue8m0x4_v128relaxed_(nk_ue8m0_t const *scales, nk_size_t blocks) {
    nk_b128_vec_t scales_vec;
    nk_partial_load_b8x16_v128_(scales, &scales_vec, blocks);
    return wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(scales_vec.v128));
}

NUMKONG_INLINE v128_t nk_load_ue8m0x4_v128relaxed_(nk_ue8m0_t const *scales) {
    return wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_v128_load32_zero(scales)));
}

/** Doubled E2M1 values of 16 code bytes, one MX block, widened to eight F32 registers. */
NUMKONG_INLINE void nk_e2m1x32_to_f32x4x8_v128relaxed_(v128_t codes_u8x16, v128_t *destination_f32x4) {
    v128_t const lut_i8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    v128_t const low_i8x16 = wasm_i8x16_swizzle(lut_i8x16, wasm_v128_and(codes_u8x16, wasm_i8x16_splat(0x0F)));
    v128_t const high_i8x16 = wasm_i8x16_swizzle(lut_i8x16, wasm_u8x16_shr(codes_u8x16, 4));
    v128_t const low_first_i16x8 = wasm_i16x8_extend_low_i8x16(low_i8x16);
    v128_t const low_second_i16x8 = wasm_i16x8_extend_high_i8x16(low_i8x16);
    v128_t const high_first_i16x8 = wasm_i16x8_extend_low_i8x16(high_i8x16);
    v128_t const high_second_i16x8 = wasm_i16x8_extend_high_i8x16(high_i8x16);
    destination_f32x4[0] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(low_first_i16x8));
    destination_f32x4[1] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(low_first_i16x8));
    destination_f32x4[2] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(low_second_i16x8));
    destination_f32x4[3] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(low_second_i16x8));
    destination_f32x4[4] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(high_first_i16x8));
    destination_f32x4[5] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(high_first_i16x8));
    destination_f32x4[6] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(high_second_i16x8));
    destination_f32x4[7] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(high_second_i16x8));
}

/** Widens a 128-element MXFP4 step at @p codes, doubled, into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp4x128_to_operand_v128relaxed_(nk_u8_t const *codes, v128_t scales_i32x4,
                                                         nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    nk_e2m1x32_to_f32x4x8_v128relaxed_(wasm_v128_load(codes + 0), &destination->values_f32x4[0]);
    nk_e2m1x32_to_f32x4x8_v128relaxed_(wasm_v128_load(codes + 16), &destination->values_f32x4[8]);
    nk_e2m1x32_to_f32x4x8_v128relaxed_(wasm_v128_load(codes + 32), &destination->values_f32x4[16]);
    nk_e2m1x32_to_f32x4x8_v128relaxed_(wasm_v128_load(codes + 48), &destination->values_f32x4[24]);
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_t source,
                                                   nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    nk_mxfp4x128_to_operand_v128relaxed_((nk_u8_t const *)source.elements, nk_load_ue8m0x4_v128relaxed_(source.scales),
                                         destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_t source,
                                                           nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination,
                                                           nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[4];
    for (nk_size_t offset = 0; offset != 64; offset += 16)
        nk_partial_load_b8x16_v128_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 16],
                                    offset < dimensions / 2 ? 16 : 0);
    nk_mxfp4x128_to_operand_v128relaxed_(
        (nk_u8_t const *)codes_vec, nk_partial_load_ue8m0x4_v128relaxed_(source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP6E2M3 step at @p codes, into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp6e2m3x128_to_operand_v128relaxed_(nk_u8_t const *codes, v128_t scales_i32x4,
                                                             nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    v128_t const chunks_u8x16[8] = {wasm_v128_load(codes + 0),  wasm_v128_load(codes + 16), wasm_v128_load(codes + 32),
                                    wasm_v128_load(codes + 48), wasm_v128_load(codes + 64), wasm_v128_load(codes + 80),
                                    wasm_v128_load(codes + 96), wasm_v128_load(codes + 112)};
    nk_b32_vec_t codes_vec;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 0);
    destination->values_f32x4[0] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 1);
    destination->values_f32x4[1] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 2);
    destination->values_f32x4[2] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 3);
    destination->values_f32x4[3] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 0);
    destination->values_f32x4[4] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 1);
    destination->values_f32x4[5] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 2);
    destination->values_f32x4[6] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 3);
    destination->values_f32x4[7] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 0);
    destination->values_f32x4[8] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 1);
    destination->values_f32x4[9] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 2);
    destination->values_f32x4[10] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 3);
    destination->values_f32x4[11] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 0);
    destination->values_f32x4[12] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 1);
    destination->values_f32x4[13] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 2);
    destination->values_f32x4[14] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 3);
    destination->values_f32x4[15] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 0);
    destination->values_f32x4[16] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 1);
    destination->values_f32x4[17] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 2);
    destination->values_f32x4[18] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 3);
    destination->values_f32x4[19] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 0);
    destination->values_f32x4[20] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 1);
    destination->values_f32x4[21] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 2);
    destination->values_f32x4[22] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 3);
    destination->values_f32x4[23] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 0);
    destination->values_f32x4[24] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 1);
    destination->values_f32x4[25] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 2);
    destination->values_f32x4[26] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 3);
    destination->values_f32x4[27] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 0);
    destination->values_f32x4[28] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 1);
    destination->values_f32x4[29] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 2);
    destination->values_f32x4[30] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 3);
    destination->values_f32x4[31] = nk_e2m3x4_to_f32x4_v128_(codes_vec).v128;
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_t source,
                                                       nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    nk_mxfp6e2m3x128_to_operand_v128relaxed_((nk_u8_t const *)source.elements,
                                             nk_load_ue8m0x4_v128relaxed_(source.scales), destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_t source,
                                                               nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination,
                                                               nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[8];
    for (nk_size_t offset = 0; offset != 128; offset += 16)
        nk_partial_load_b8x16_v128_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 16],
                                    offset < dimensions ? 16 : 0);
    nk_mxfp6e2m3x128_to_operand_v128relaxed_(
        (nk_u8_t const *)codes_vec, nk_partial_load_ue8m0x4_v128relaxed_(source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP6E3M2 step at @p codes, into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp6e3m2x128_to_operand_v128relaxed_(nk_u8_t const *codes, v128_t scales_i32x4,
                                                             nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    v128_t const chunks_u8x16[8] = {wasm_v128_load(codes + 0),  wasm_v128_load(codes + 16), wasm_v128_load(codes + 32),
                                    wasm_v128_load(codes + 48), wasm_v128_load(codes + 64), wasm_v128_load(codes + 80),
                                    wasm_v128_load(codes + 96), wasm_v128_load(codes + 112)};
    nk_b32_vec_t codes_vec;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 0);
    destination->values_f32x4[0] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 1);
    destination->values_f32x4[1] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 2);
    destination->values_f32x4[2] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 3);
    destination->values_f32x4[3] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 0);
    destination->values_f32x4[4] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 1);
    destination->values_f32x4[5] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 2);
    destination->values_f32x4[6] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 3);
    destination->values_f32x4[7] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 0);
    destination->values_f32x4[8] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 1);
    destination->values_f32x4[9] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 2);
    destination->values_f32x4[10] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 3);
    destination->values_f32x4[11] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 0);
    destination->values_f32x4[12] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 1);
    destination->values_f32x4[13] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 2);
    destination->values_f32x4[14] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 3);
    destination->values_f32x4[15] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 0);
    destination->values_f32x4[16] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 1);
    destination->values_f32x4[17] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 2);
    destination->values_f32x4[18] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 3);
    destination->values_f32x4[19] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 0);
    destination->values_f32x4[20] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 1);
    destination->values_f32x4[21] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 2);
    destination->values_f32x4[22] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 3);
    destination->values_f32x4[23] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 0);
    destination->values_f32x4[24] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 1);
    destination->values_f32x4[25] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 2);
    destination->values_f32x4[26] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 3);
    destination->values_f32x4[27] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 0);
    destination->values_f32x4[28] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 1);
    destination->values_f32x4[29] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 2);
    destination->values_f32x4[30] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 3);
    destination->values_f32x4[31] = nk_e3m2x4_to_f32x4_v128_(codes_vec).v128;
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_t source,
                                                       nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    nk_mxfp6e3m2x128_to_operand_v128relaxed_((nk_u8_t const *)source.elements,
                                             nk_load_ue8m0x4_v128relaxed_(source.scales), destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_t source,
                                                               nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination,
                                                               nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[8];
    for (nk_size_t offset = 0; offset != 128; offset += 16)
        nk_partial_load_b8x16_v128_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 16],
                                    offset < dimensions ? 16 : 0);
    nk_mxfp6e3m2x128_to_operand_v128relaxed_(
        (nk_u8_t const *)codes_vec, nk_partial_load_ue8m0x4_v128relaxed_(source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP8E4M3 step at @p codes, into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp8e4m3x128_to_operand_v128relaxed_(nk_u8_t const *codes, v128_t scales_i32x4,
                                                             nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    v128_t const chunks_u8x16[8] = {wasm_v128_load(codes + 0),  wasm_v128_load(codes + 16), wasm_v128_load(codes + 32),
                                    wasm_v128_load(codes + 48), wasm_v128_load(codes + 64), wasm_v128_load(codes + 80),
                                    wasm_v128_load(codes + 96), wasm_v128_load(codes + 112)};
    nk_b32_vec_t codes_vec;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 0);
    destination->values_f32x4[0] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 1);
    destination->values_f32x4[1] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 2);
    destination->values_f32x4[2] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 3);
    destination->values_f32x4[3] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 0);
    destination->values_f32x4[4] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 1);
    destination->values_f32x4[5] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 2);
    destination->values_f32x4[6] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 3);
    destination->values_f32x4[7] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 0);
    destination->values_f32x4[8] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 1);
    destination->values_f32x4[9] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 2);
    destination->values_f32x4[10] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 3);
    destination->values_f32x4[11] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 0);
    destination->values_f32x4[12] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 1);
    destination->values_f32x4[13] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 2);
    destination->values_f32x4[14] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 3);
    destination->values_f32x4[15] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 0);
    destination->values_f32x4[16] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 1);
    destination->values_f32x4[17] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 2);
    destination->values_f32x4[18] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 3);
    destination->values_f32x4[19] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 0);
    destination->values_f32x4[20] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 1);
    destination->values_f32x4[21] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 2);
    destination->values_f32x4[22] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 3);
    destination->values_f32x4[23] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 0);
    destination->values_f32x4[24] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 1);
    destination->values_f32x4[25] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 2);
    destination->values_f32x4[26] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 3);
    destination->values_f32x4[27] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 0);
    destination->values_f32x4[28] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 1);
    destination->values_f32x4[29] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 2);
    destination->values_f32x4[30] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 3);
    destination->values_f32x4[31] = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec).v128;
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_t source,
                                                       nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    nk_mxfp8e4m3x128_to_operand_v128relaxed_((nk_u8_t const *)source.elements,
                                             nk_load_ue8m0x4_v128relaxed_(source.scales), destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_t source,
                                                               nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination,
                                                               nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[8];
    for (nk_size_t offset = 0; offset != 128; offset += 16)
        nk_partial_load_b8x16_v128_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 16],
                                    offset < dimensions ? 16 : 0);
    nk_mxfp8e4m3x128_to_operand_v128relaxed_(
        (nk_u8_t const *)codes_vec, nk_partial_load_ue8m0x4_v128relaxed_(source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP8E5M2 step at @p codes, into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp8e5m2x128_to_operand_v128relaxed_(nk_u8_t const *codes, v128_t scales_i32x4,
                                                             nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    v128_t const chunks_u8x16[8] = {wasm_v128_load(codes + 0),  wasm_v128_load(codes + 16), wasm_v128_load(codes + 32),
                                    wasm_v128_load(codes + 48), wasm_v128_load(codes + 64), wasm_v128_load(codes + 80),
                                    wasm_v128_load(codes + 96), wasm_v128_load(codes + 112)};
    nk_b32_vec_t codes_vec;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 0);
    destination->values_f32x4[0] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 1);
    destination->values_f32x4[1] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 2);
    destination->values_f32x4[2] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[0], 3);
    destination->values_f32x4[3] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 0);
    destination->values_f32x4[4] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 1);
    destination->values_f32x4[5] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 2);
    destination->values_f32x4[6] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[1], 3);
    destination->values_f32x4[7] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 0);
    destination->values_f32x4[8] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 1);
    destination->values_f32x4[9] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 2);
    destination->values_f32x4[10] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[2], 3);
    destination->values_f32x4[11] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 0);
    destination->values_f32x4[12] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 1);
    destination->values_f32x4[13] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 2);
    destination->values_f32x4[14] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[3], 3);
    destination->values_f32x4[15] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 0);
    destination->values_f32x4[16] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 1);
    destination->values_f32x4[17] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 2);
    destination->values_f32x4[18] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[4], 3);
    destination->values_f32x4[19] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 0);
    destination->values_f32x4[20] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 1);
    destination->values_f32x4[21] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 2);
    destination->values_f32x4[22] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[5], 3);
    destination->values_f32x4[23] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 0);
    destination->values_f32x4[24] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 1);
    destination->values_f32x4[25] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 2);
    destination->values_f32x4[26] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[6], 3);
    destination->values_f32x4[27] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 0);
    destination->values_f32x4[28] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 1);
    destination->values_f32x4[29] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 2);
    destination->values_f32x4[30] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    codes_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(chunks_u8x16[7], 3);
    destination->values_f32x4[31] = nk_e5m2x4_to_f32x4_v128_(codes_vec).v128;
    destination->scales_i32x4 = scales_i32x4;
}

NUMKONG_INLINE void nk_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_t source,
                                                       nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination) {
    nk_mxfp8e5m2x128_to_operand_v128relaxed_((nk_u8_t const *)source.elements,
                                             nk_load_ue8m0x4_v128relaxed_(source.scales), destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_t source,
                                                               nk_dot_ue8m0_f32x128_operand_v128relaxed_t *destination,
                                                               nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[8];
    for (nk_size_t offset = 0; offset != 128; offset += 16)
        nk_partial_load_b8x16_v128_((nk_u8_t const *)source.elements + offset, &codes_vec[offset / 16],
                                    offset < dimensions ? 16 : 0);
    nk_mxfp8e5m2x128_to_operand_v128relaxed_(
        (nk_u8_t const *)codes_vec, nk_partial_load_ue8m0x4_v128relaxed_(source.scales, dimensions / 32), destination);
}

NUMKONG_INLINE void nk_dot_ue8m0_init_v128relaxed(nk_dot_ue8m0_state_v128relaxed_t *state) {
    state->sums_f32x4 = wasm_f32x4_splat(0), state->exponents_i32x4 = wasm_i32x4_splat(0);
}

/** Adds block j's partial in lane j of @p partials_f32x4 at the sum of its scale codes, rescaling
 *  the lane to the larger exponent by powers of two clamped at 2⁻¹²⁶, so each add rounds once:
 *  0x00 codes zero their block, 0xFF codes make it NaN, and zero partials keep the exponent. */
NUMKONG_INLINE void nk_dot_ue8m0_flush_v128relaxed_(nk_dot_ue8m0_state_v128relaxed_t *state, v128_t partials_f32x4,
                                                    v128_t a_scales_i32x4, v128_t b_scales_i32x4) {
    v128_t const zero_i32x4 = wasm_i32x4_splat(0), lowest_i32x4 = wasm_i32x4_splat(-126);
    v128_t const nan_code_i32x4 = wasm_i32x4_splat(0xFF), zero_f32x4 = wasm_f32x4_splat(0);
    v128_t const zeroed_i32x4 = wasm_v128_or(wasm_i32x4_eq(a_scales_i32x4, zero_i32x4),
                                             wasm_i32x4_eq(b_scales_i32x4, zero_i32x4));
    v128_t const undefined_i32x4 = wasm_v128_or(wasm_i32x4_eq(a_scales_i32x4, nan_code_i32x4),
                                                wasm_i32x4_eq(b_scales_i32x4, nan_code_i32x4));
    partials_f32x4 = wasm_v128_andnot(partials_f32x4, zeroed_i32x4);
    partials_f32x4 = wasm_v128_bitselect(wasm_i32x4_splat(0x7FC00000), partials_f32x4, undefined_i32x4);
    v128_t const exponents_i32x4 = wasm_i32x4_add(a_scales_i32x4, b_scales_i32x4);
    // An empty lane takes the block's exponent, so cancelled blocks never clamp later ones
    v128_t const raised_i32x4 = wasm_v128_bitselect(exponents_i32x4,
                                                    wasm_i32x4_max(state->exponents_i32x4, exponents_i32x4),
                                                    wasm_f32x4_eq(state->sums_f32x4, zero_f32x4));
    v128_t const top_i32x4 = wasm_v128_bitselect(state->exponents_i32x4, raised_i32x4,
                                                 wasm_f32x4_eq(partials_f32x4, zero_f32x4));
    v128_t const kept_f32x4 = wasm_f32x4_mul(
        state->sums_f32x4,
        nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_max(
            wasm_i32x4_min(wasm_i32x4_sub(state->exponents_i32x4, top_i32x4), zero_i32x4), lowest_i32x4)));
    state->sums_f32x4 = wasm_f32x4_relaxed_madd(
        partials_f32x4,
        nk_f32x4_powers_of_two_v128relaxed_(
            wasm_i32x4_max(wasm_i32x4_min(wasm_i32x4_sub(exponents_i32x4, top_i32x4), zero_i32x4), lowest_i32x4)),
        kept_f32x4);
    state->exponents_i32x4 = top_i32x4;
}

/** Lane j of the result sums the four lanes of @p first_f32x4 for j = 0, and so on. */
NUMKONG_INLINE v128_t nk_f32x4x4_transpose_add_v128relaxed_(v128_t first_f32x4, v128_t second_f32x4, v128_t third_f32x4,
                                                            v128_t fourth_f32x4) {
    v128_t const leading_f32x4 = wasm_f32x4_add(wasm_i32x4_shuffle(first_f32x4, second_f32x4, 0, 1, 4, 5),
                                                wasm_i32x4_shuffle(first_f32x4, second_f32x4, 2, 3, 6, 7));
    v128_t const trailing_f32x4 = wasm_f32x4_add(wasm_i32x4_shuffle(third_f32x4, fourth_f32x4, 0, 1, 4, 5),
                                                 wasm_i32x4_shuffle(third_f32x4, fourth_f32x4, 2, 3, 6, 7));
    return wasm_f32x4_add(wasm_i32x4_shuffle(leading_f32x4, trailing_f32x4, 0, 2, 4, 6),
                          wasm_i32x4_shuffle(leading_f32x4, trailing_f32x4, 1, 3, 5, 7));
}

/** Exact F32 products, 8 per lane per block, then a transposing reduction: each block sum is exact
 *  for MXFP4 and MXFP6 and rounds for MXFP8. */
NUMKONG_INLINE void nk_dot_ue8m0_f32x128_update_v128relaxed(nk_dot_ue8m0_state_v128relaxed_t *state,
                                                            nk_dot_ue8m0_f32x128_operand_v128relaxed_t a,
                                                            nk_dot_ue8m0_f32x128_operand_v128relaxed_t b,
                                                            nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    v128_t first_f32x4 = wasm_f32x4_mul(a.values_f32x4[0], b.values_f32x4[0]);
    v128_t second_f32x4 = wasm_f32x4_mul(a.values_f32x4[8], b.values_f32x4[8]);
    v128_t third_f32x4 = wasm_f32x4_mul(a.values_f32x4[16], b.values_f32x4[16]);
    v128_t fourth_f32x4 = wasm_f32x4_mul(a.values_f32x4[24], b.values_f32x4[24]);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[1], b.values_f32x4[1], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[9], b.values_f32x4[9], second_f32x4);
    third_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[17], b.values_f32x4[17], third_f32x4);
    fourth_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[25], b.values_f32x4[25], fourth_f32x4);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[2], b.values_f32x4[2], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[10], b.values_f32x4[10], second_f32x4);
    third_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[18], b.values_f32x4[18], third_f32x4);
    fourth_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[26], b.values_f32x4[26], fourth_f32x4);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[3], b.values_f32x4[3], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[11], b.values_f32x4[11], second_f32x4);
    third_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[19], b.values_f32x4[19], third_f32x4);
    fourth_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[27], b.values_f32x4[27], fourth_f32x4);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[4], b.values_f32x4[4], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[12], b.values_f32x4[12], second_f32x4);
    third_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[20], b.values_f32x4[20], third_f32x4);
    fourth_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[28], b.values_f32x4[28], fourth_f32x4);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[5], b.values_f32x4[5], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[13], b.values_f32x4[13], second_f32x4);
    third_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[21], b.values_f32x4[21], third_f32x4);
    fourth_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[29], b.values_f32x4[29], fourth_f32x4);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[6], b.values_f32x4[6], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[14], b.values_f32x4[14], second_f32x4);
    third_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[22], b.values_f32x4[22], third_f32x4);
    fourth_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[30], b.values_f32x4[30], fourth_f32x4);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[7], b.values_f32x4[7], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[15], b.values_f32x4[15], second_f32x4);
    third_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[23], b.values_f32x4[23], third_f32x4);
    fourth_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[31], b.values_f32x4[31], fourth_f32x4);
    nk_dot_ue8m0_flush_v128relaxed_(
        state, nk_f32x4x4_transpose_add_v128relaxed_(first_f32x4, second_f32x4, third_f32x4, fourth_f32x4),
        a.scales_i32x4, b.scales_i32x4);
}

/** Each state's lanes added in descending exponent order by the flush's rule, so lanes that cancel
 *  exactly empty the sum before smaller ones join: @p sums gets the sums and @p exponents their
 *  powers of two, the code sums less 254. */
NUMKONG_INLINE void nk_dot_ue8m0_finalize_v128relaxed(                                                //
    nk_dot_ue8m0_state_v128relaxed_t const *state_a, nk_dot_ue8m0_state_v128relaxed_t const *state_b, //
    nk_dot_ue8m0_state_v128relaxed_t const *state_c, nk_dot_ue8m0_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *sums, nk_b128_vec_t *exponents) {
    nk_unused_(total_dimensions);
    nk_dot_ue8m0_state_v128relaxed_t const *states[4] = {state_a, state_b, state_c, state_d};
    for (nk_size_t index = 0; index != 4; ++index) {
        nk_b128_vec_t lane_sums_vec, lane_exponents_vec;
        lane_sums_vec.v128 = states[index]->sums_f32x4, lane_exponents_vec.v128 = states[index]->exponents_i32x4;
        // Sorting network of 4 lanes by descending exponent
        nk_size_t order[4] = {0, 1, 2, 3}, swap;
        if (lane_exponents_vec.i32s[order[0]] < lane_exponents_vec.i32s[order[1]])
            swap = order[0], order[0] = order[1], order[1] = swap;
        if (lane_exponents_vec.i32s[order[2]] < lane_exponents_vec.i32s[order[3]])
            swap = order[2], order[2] = order[3], order[3] = swap;
        if (lane_exponents_vec.i32s[order[0]] < lane_exponents_vec.i32s[order[2]])
            swap = order[0], order[0] = order[2], order[2] = swap;
        if (lane_exponents_vec.i32s[order[1]] < lane_exponents_vec.i32s[order[3]])
            swap = order[1], order[1] = order[3], order[3] = swap;
        if (lane_exponents_vec.i32s[order[1]] < lane_exponents_vec.i32s[order[2]])
            swap = order[1], order[1] = order[2], order[2] = swap;
        nk_f32_t sum = 0;
        nk_i32_t exponent = 0;
        for (nk_size_t rank = 0; rank != 4; ++rank) {
            nk_f32_t const lane_sum = lane_sums_vec.f32s[order[rank]];
            nk_i32_t const lane_exponent = lane_exponents_vec.i32s[order[rank]];
            if (lane_sum == 0) continue;
            if (sum == 0) {
                sum = lane_sum, exponent = lane_exponent;
                continue;
            }
            nk_i32_t const shift = lane_exponent - exponent < -126 ? -126 : lane_exponent - exponent;
            nk_fui32_t factor;
            factor.u = (nk_u32_t)(shift + 127) << 23;
            sum += lane_sum * factor.f;
        }
        sums->f32s[index] = sum, exponents->i32s[index] = exponent - 254;
    }
}

/** Squared differences of four blocks: both blocks of each lane align to its larger scale code, so
 *  each difference subtracts before it rounds, and the sums of squares join the wide sums at twice
 *  that code; a 0x00 scale reads its block as zeros and 0xFF makes the lane NaN. */
NUMKONG_INLINE void nk_dot_ue8m0_f32x128_differences_update_v128relaxed(nk_dot_ue8m0_state_v128relaxed_t *state,
                                                                        nk_dot_ue8m0_f32x128_operand_v128relaxed_t a,
                                                                        nk_dot_ue8m0_f32x128_operand_v128relaxed_t b,
                                                                        nk_size_t depth_offset,
                                                                        nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    v128_t const larger_i32x4 = wasm_i32x4_max(a.scales_i32x4, b.scales_i32x4);
    v128_t const lowest_i32x4 = wasm_i32x4_splat(-126), zero_i32x4 = wasm_i32x4_splat(0);
    v128_t const a_factors_f32x4 = wasm_v128_andnot(
        nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_max(wasm_i32x4_sub(a.scales_i32x4, larger_i32x4), lowest_i32x4)),
        wasm_i32x4_eq(a.scales_i32x4, zero_i32x4));
    v128_t const b_factors_f32x4 = wasm_v128_andnot(
        nk_f32x4_powers_of_two_v128relaxed_(wasm_i32x4_max(wasm_i32x4_sub(b.scales_i32x4, larger_i32x4), lowest_i32x4)),
        wasm_i32x4_eq(b.scales_i32x4, zero_i32x4));
    v128_t const a_first_factor_f32x4 = wasm_i32x4_shuffle(a_factors_f32x4, a_factors_f32x4, 0, 0, 0, 0);
    v128_t const b_first_factor_f32x4 = wasm_i32x4_shuffle(b_factors_f32x4, b_factors_f32x4, 0, 0, 0, 0);
    v128_t const a_second_factor_f32x4 = wasm_i32x4_shuffle(a_factors_f32x4, a_factors_f32x4, 1, 1, 1, 1);
    v128_t const b_second_factor_f32x4 = wasm_i32x4_shuffle(b_factors_f32x4, b_factors_f32x4, 1, 1, 1, 1);
    v128_t const a_third_factor_f32x4 = wasm_i32x4_shuffle(a_factors_f32x4, a_factors_f32x4, 2, 2, 2, 2);
    v128_t const b_third_factor_f32x4 = wasm_i32x4_shuffle(b_factors_f32x4, b_factors_f32x4, 2, 2, 2, 2);
    v128_t const a_fourth_factor_f32x4 = wasm_i32x4_shuffle(a_factors_f32x4, a_factors_f32x4, 3, 3, 3, 3);
    v128_t const b_fourth_factor_f32x4 = wasm_i32x4_shuffle(b_factors_f32x4, b_factors_f32x4, 3, 3, 3, 3);
    v128_t first_f32x4 = wasm_f32x4_splat(0), first_difference_f32x4;
    v128_t second_f32x4 = wasm_f32x4_splat(0), second_difference_f32x4;
    v128_t third_f32x4 = wasm_f32x4_splat(0), third_difference_f32x4;
    v128_t fourth_f32x4 = wasm_f32x4_splat(0), fourth_difference_f32x4;
    first_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[0], b_first_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[0], a_first_factor_f32x4));
    first_f32x4 = wasm_f32x4_relaxed_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
    second_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[8], b_second_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[8], a_second_factor_f32x4));
    second_f32x4 = wasm_f32x4_relaxed_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
    third_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[16], b_third_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[16], a_third_factor_f32x4));
    third_f32x4 = wasm_f32x4_relaxed_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
    fourth_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[24], b_fourth_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[24], a_fourth_factor_f32x4));
    fourth_f32x4 = wasm_f32x4_relaxed_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    first_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[1], b_first_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[1], a_first_factor_f32x4));
    first_f32x4 = wasm_f32x4_relaxed_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
    second_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[9], b_second_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[9], a_second_factor_f32x4));
    second_f32x4 = wasm_f32x4_relaxed_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
    third_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[17], b_third_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[17], a_third_factor_f32x4));
    third_f32x4 = wasm_f32x4_relaxed_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
    fourth_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[25], b_fourth_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[25], a_fourth_factor_f32x4));
    fourth_f32x4 = wasm_f32x4_relaxed_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    first_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[2], b_first_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[2], a_first_factor_f32x4));
    first_f32x4 = wasm_f32x4_relaxed_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
    second_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[10], b_second_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[10], a_second_factor_f32x4));
    second_f32x4 = wasm_f32x4_relaxed_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
    third_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[18], b_third_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[18], a_third_factor_f32x4));
    third_f32x4 = wasm_f32x4_relaxed_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
    fourth_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[26], b_fourth_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[26], a_fourth_factor_f32x4));
    fourth_f32x4 = wasm_f32x4_relaxed_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    first_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[3], b_first_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[3], a_first_factor_f32x4));
    first_f32x4 = wasm_f32x4_relaxed_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
    second_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[11], b_second_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[11], a_second_factor_f32x4));
    second_f32x4 = wasm_f32x4_relaxed_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
    third_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[19], b_third_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[19], a_third_factor_f32x4));
    third_f32x4 = wasm_f32x4_relaxed_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
    fourth_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[27], b_fourth_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[27], a_fourth_factor_f32x4));
    fourth_f32x4 = wasm_f32x4_relaxed_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    first_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[4], b_first_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[4], a_first_factor_f32x4));
    first_f32x4 = wasm_f32x4_relaxed_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
    second_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[12], b_second_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[12], a_second_factor_f32x4));
    second_f32x4 = wasm_f32x4_relaxed_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
    third_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[20], b_third_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[20], a_third_factor_f32x4));
    third_f32x4 = wasm_f32x4_relaxed_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
    fourth_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[28], b_fourth_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[28], a_fourth_factor_f32x4));
    fourth_f32x4 = wasm_f32x4_relaxed_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    first_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[5], b_first_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[5], a_first_factor_f32x4));
    first_f32x4 = wasm_f32x4_relaxed_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
    second_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[13], b_second_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[13], a_second_factor_f32x4));
    second_f32x4 = wasm_f32x4_relaxed_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
    third_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[21], b_third_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[21], a_third_factor_f32x4));
    third_f32x4 = wasm_f32x4_relaxed_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
    fourth_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[29], b_fourth_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[29], a_fourth_factor_f32x4));
    fourth_f32x4 = wasm_f32x4_relaxed_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    first_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[6], b_first_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[6], a_first_factor_f32x4));
    first_f32x4 = wasm_f32x4_relaxed_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
    second_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[14], b_second_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[14], a_second_factor_f32x4));
    second_f32x4 = wasm_f32x4_relaxed_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
    third_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[22], b_third_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[22], a_third_factor_f32x4));
    third_f32x4 = wasm_f32x4_relaxed_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
    fourth_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[30], b_fourth_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[30], a_fourth_factor_f32x4));
    fourth_f32x4 = wasm_f32x4_relaxed_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    first_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[7], b_first_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[7], a_first_factor_f32x4));
    first_f32x4 = wasm_f32x4_relaxed_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
    second_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[15], b_second_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[15], a_second_factor_f32x4));
    second_f32x4 = wasm_f32x4_relaxed_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
    third_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[23], b_third_factor_f32x4,
                                                      wasm_f32x4_mul(a.values_f32x4[23], a_third_factor_f32x4));
    third_f32x4 = wasm_f32x4_relaxed_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
    fourth_difference_f32x4 = wasm_f32x4_relaxed_nmadd(b.values_f32x4[31], b_fourth_factor_f32x4,
                                                       wasm_f32x4_mul(a.values_f32x4[31], a_fourth_factor_f32x4));
    fourth_f32x4 = wasm_f32x4_relaxed_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    nk_dot_ue8m0_flush_v128relaxed_(
        state, nk_f32x4x4_transpose_add_v128relaxed_(first_f32x4, second_f32x4, third_f32x4, fourth_f32x4),
        larger_i32x4, larger_i32x4);
}

#pragma endregion MX One To One

typedef struct nk_dot_through_f32x4_state_v128relaxed_t_ {
    v128_t sum_f32x4;
} nk_dot_through_f32x4_state_v128relaxed_t_;

NUMKONG_INLINE void nk_dot_through_f32x4_init_v128relaxed_(nk_dot_through_f32x4_state_v128relaxed_t_ *state) {
    state->sum_f32x4 = wasm_f32x4_splat(0.0f);
}

NUMKONG_INLINE void nk_dot_through_f32x4_update_v128relaxed_(nk_dot_through_f32x4_state_v128relaxed_t_ *state,
                                                             nk_b128_vec_t a, nk_b128_vec_t b, nk_size_t depth_offset,
                                                             nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->sum_f32x4 = wasm_f32x4_relaxed_madd(a.v128, b.v128, state->sum_f32x4);
}

/** Two F32 FMA chains folded into one sum, for 8-value steps such as FP8 against BF16 packs. */
NUMKONG_INLINE void nk_dot_through_f32x8_update_v128relaxed_(nk_dot_through_f32x4_state_v128relaxed_t_ *state,
                                                             nk_b256_vec_t a, nk_b256_vec_t b, nk_size_t depth_offset,
                                                             nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    v128_t const sum_f32x4 = wasm_f32x4_relaxed_madd(a.v128s[0], b.v128s[0], state->sum_f32x4);
    state->sum_f32x4 = wasm_f32x4_relaxed_madd(a.v128s[1], b.v128s[1], sum_f32x4);
}

NUMKONG_INLINE void nk_dot_through_f32x4_finalize_v128relaxed_( //
    nk_dot_through_f32x4_state_v128relaxed_t_ const *state_a, nk_dot_through_f32x4_state_v128relaxed_t_ const *state_b,
    nk_dot_through_f32x4_state_v128relaxed_t_ const *state_c, nk_dot_through_f32x4_state_v128relaxed_t_ const *state_d,
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = nk_reduce_add_f32x4_v128_(state_a->sum_f32x4);
    result->f32s[1] = nk_reduce_add_f32x4_v128_(state_b->sum_f32x4);
    result->f32s[2] = nk_reduce_add_f32x4_v128_(state_c->sum_f32x4);
    result->f32s[3] = nk_reduce_add_f32x4_v128_(state_d->sum_f32x4);
}

typedef struct nk_dot_through_f32x4_state_v128relaxed_t_ nk_dot_bf16x8_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_bf16x8_init_v128relaxed(nk_dot_bf16x8_state_v128relaxed_t *state) {
    nk_dot_through_f32x4_init_v128relaxed_(state);
}

NUMKONG_INLINE void nk_dot_bf16x8_update_v128relaxed(nk_dot_bf16x8_state_v128relaxed_t *state, nk_b128_vec_t a,
                                                     nk_b128_vec_t b, nk_size_t depth_offset,
                                                     nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    v128_t mask_high_u32x4 = wasm_i32x4_splat((int)0xFFFF0000);
    v128_t a_even_f32x4 = wasm_i32x4_shl(a.v128, 16);
    v128_t b_even_f32x4 = wasm_i32x4_shl(b.v128, 16);
    state->sum_f32x4 = wasm_f32x4_relaxed_madd(a_even_f32x4, b_even_f32x4, state->sum_f32x4);
    v128_t a_odd_f32x4 = wasm_v128_and(a.v128, mask_high_u32x4);
    v128_t b_odd_f32x4 = wasm_v128_and(b.v128, mask_high_u32x4);
    state->sum_f32x4 = wasm_f32x4_relaxed_madd(a_odd_f32x4, b_odd_f32x4, state->sum_f32x4);
}

NUMKONG_INLINE void nk_dot_bf16x8_finalize_v128relaxed(                                                 //
    nk_dot_bf16x8_state_v128relaxed_t const *state_a, nk_dot_bf16x8_state_v128relaxed_t const *state_b, //
    nk_dot_bf16x8_state_v128relaxed_t const *state_c, nk_dot_bf16x8_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_through_f32x4_finalize_v128relaxed_(state_a, state_b, state_c, state_d, total_dimensions, result);
}

typedef struct nk_dot_f32x2_state_v128relaxed_t {
    v128_t sum_f64x2;
} nk_dot_f32x2_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_f32x2_init_v128relaxed(nk_dot_f32x2_state_v128relaxed_t *state) {
    state->sum_f64x2 = wasm_f64x2_splat(0.0);
}

NUMKONG_INLINE void nk_dot_f32x2_update_v128relaxed(nk_dot_f32x2_state_v128relaxed_t *state, nk_b64_vec_t a,
                                                    nk_b64_vec_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    v128_t a_f32x2 = wasm_i64x2_splat(a.u64);
    v128_t b_f32x2 = wasm_i64x2_splat(b.u64);
    v128_t a_f64x2 = wasm_f64x2_promote_low_f32x4(a_f32x2);
    v128_t b_f64x2 = wasm_f64x2_promote_low_f32x4(b_f32x2);
    state->sum_f64x2 = wasm_f64x2_relaxed_madd(a_f64x2, b_f64x2, state->sum_f64x2);
}

NUMKONG_INLINE void nk_dot_f32x2_finalize_v128relaxed(                                                //
    nk_dot_f32x2_state_v128relaxed_t const *state_a, nk_dot_f32x2_state_v128relaxed_t const *state_b, //
    nk_dot_f32x2_state_v128relaxed_t const *state_c, nk_dot_f32x2_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f64s[0] = nk_reduce_add_f64x2_v128_(state_a->sum_f64x2);
    result->f64s[1] = nk_reduce_add_f64x2_v128_(state_b->sum_f64x2);
    result->f64s[2] = nk_reduce_add_f64x2_v128_(state_c->sum_f64x2);
    result->f64s[3] = nk_reduce_add_f64x2_v128_(state_d->sum_f64x2);
}

typedef struct nk_dot_f64x2_state_v128relaxed_t {
    v128_t sum_f64x2;
    v128_t compensation_f64x2;
} nk_dot_f64x2_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_f64x2_init_v128relaxed(nk_dot_f64x2_state_v128relaxed_t *state) {
    state->sum_f64x2 = wasm_f64x2_splat(0.0);
    state->compensation_f64x2 = wasm_f64x2_splat(0.0);
}

NUMKONG_INLINE void nk_dot_f64x2_update_v128relaxed(nk_dot_f64x2_state_v128relaxed_t *state, nk_b128_vec_t a,
                                                    nk_b128_vec_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_dot2_f64x2_v128_(&state->sum_f64x2, &state->compensation_f64x2, a.v128, b.v128);
}

NUMKONG_INLINE void nk_dot_f64x2_finalize_v128relaxed(                                                //
    nk_dot_f64x2_state_v128relaxed_t const *state_a, nk_dot_f64x2_state_v128relaxed_t const *state_b, //
    nk_dot_f64x2_state_v128relaxed_t const *state_c, nk_dot_f64x2_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f64s[0] = nk_dot_stable_sum_f64x2_v128_(state_a->sum_f64x2, state_a->compensation_f64x2);
    result->f64s[1] = nk_dot_stable_sum_f64x2_v128_(state_b->sum_f64x2, state_b->compensation_f64x2);
    result->f64s[2] = nk_dot_stable_sum_f64x2_v128_(state_c->sum_f64x2, state_c->compensation_f64x2);
    result->f64s[3] = nk_dot_stable_sum_f64x2_v128_(state_d->sum_f64x2, state_d->compensation_f64x2);
}

NUMKONG_INLINE void nk_load_f16x4_to_f32x4_v128relaxed_(void const *src, nk_b128_vec_t *dst) {
    nk_b64_vec_t raw_f16x4;
    raw_f16x4.u64 = (nk_u64_t)wasm_i64x2_extract_lane(wasm_v128_load64_zero(src), 0);
    *dst = nk_f16x4_to_f32x4_v128relaxed_(raw_f16x4);
}

NUMKONG_INLINE void nk_partial_load_f16x4_to_f32x4_v128relaxed_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t raw_vec;
    nk_partial_load_b16x8_serial_(src, &raw_vec, n);
    nk_b64_vec_t halves_vec;
    halves_vec.u64 = raw_vec.u64s[0];
    *dst = nk_f16x4_to_f32x4_v128relaxed_(halves_vec);
}

typedef struct nk_dot_i8x16_state_v128relaxed_t {

    /** Relaxed-dot accumulator. */
    v128_t product_sum_i32x4;

    /** Σ(a[i] where b[i]<0), widened to i32. */
    v128_t negative_sum_a_i32x4;
} nk_dot_i8x16_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_i8x16_init_v128relaxed(nk_dot_i8x16_state_v128relaxed_t *state) {
    state->product_sum_i32x4 = wasm_i32x4_splat(0);
    state->negative_sum_a_i32x4 = wasm_i32x4_splat(0);
}

NUMKONG_INLINE void nk_dot_i8x16_update_v128relaxed(nk_dot_i8x16_state_v128relaxed_t *state, nk_b128_vec_t a,
                                                    nk_b128_vec_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Split b = b_low − 128 · b_high, with b_low = b & 0x7F ∈ [0,127] and b_high = b >> 7 ∈ {0,1}.
    // So a · b = a · b_low − 128 · a · b_high, and both operands fit i7 for relaxed_dot.
    v128_t b_low_u8x16 = wasm_v128_and(b.v128, wasm_i8x16_splat(0x7F));
    v128_t b_high_u8x16 = wasm_u8x16_shr(b.v128, 7);
    state->product_sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a.v128, b_low_u8x16, state->product_sum_i32x4);
    state->negative_sum_a_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a.v128, b_high_u8x16,
                                                                         state->negative_sum_a_i32x4);
}

NUMKONG_INLINE void nk_dot_i8x16_finalize_v128relaxed(                                                //
    nk_dot_i8x16_state_v128relaxed_t const *state_a, nk_dot_i8x16_state_v128relaxed_t const *state_b, //
    nk_dot_i8x16_state_v128relaxed_t const *state_c, nk_dot_i8x16_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // For each state: result = reduce(product_sum) − 128 × reduce(negative_sum_a)
    result->i32s[0] = nk_reduce_add_i32x4_v128_(state_a->product_sum_i32x4) -
                      128 * nk_reduce_add_i32x4_v128_(state_a->negative_sum_a_i32x4);
    result->i32s[1] = nk_reduce_add_i32x4_v128_(state_b->product_sum_i32x4) -
                      128 * nk_reduce_add_i32x4_v128_(state_b->negative_sum_a_i32x4);
    result->i32s[2] = nk_reduce_add_i32x4_v128_(state_c->product_sum_i32x4) -
                      128 * nk_reduce_add_i32x4_v128_(state_c->negative_sum_a_i32x4);
    result->i32s[3] = nk_reduce_add_i32x4_v128_(state_d->product_sum_i32x4) -
                      128 * nk_reduce_add_i32x4_v128_(state_d->negative_sum_a_i32x4);
}

typedef struct nk_dot_u8x16_state_v128relaxed_t {

    /** Accumulator of relaxed_dot(a_signed, b_low). */
    v128_t product_low_i32x4;

    /** Accumulator of relaxed_dot(a_signed, b_high). */
    v128_t product_high_i32x4;
} nk_dot_u8x16_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_u8x16_init_v128relaxed(nk_dot_u8x16_state_v128relaxed_t *state) {
    state->product_low_i32x4 = wasm_i32x4_splat(0);
    state->product_high_i32x4 = wasm_i32x4_splat(0);
}

NUMKONG_INLINE void nk_dot_u8x16_update_v128relaxed(nk_dot_u8x16_state_v128relaxed_t *state, nk_b128_vec_t a,
                                                    nk_b128_vec_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Bit-split b: b = b_low + 128 · b_high, with a_signed = a ^ 0x80 = a - 128 (u8 read as i8)
    // Σ a · b = Σ (a_signed + 128) · (b_low + 128 · b_high)
    //         = relaxed_dot(a_signed, b_low) + 128 · relaxed_dot(a_signed, b_high) + 128 · Σb
    v128_t a_signed_i8x16 = wasm_v128_xor(a.v128, wasm_i8x16_splat((signed char)0x80));
    v128_t b_low_u8x16 = wasm_v128_and(b.v128, wasm_i8x16_splat(0x7F));
    v128_t b_high_u8x16 = wasm_u8x16_shr(b.v128, 7);
    state->product_low_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_signed_i8x16, b_low_u8x16,
                                                                      state->product_low_i32x4);
    state->product_high_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_signed_i8x16, b_high_u8x16,
                                                                       state->product_high_i32x4);
}

NUMKONG_INLINE void nk_dot_u8x16_finalize_v128relaxed(                                                //
    nk_dot_u8x16_state_v128relaxed_t const *state_a, nk_dot_u8x16_state_v128relaxed_t const *state_b, //
    nk_dot_u8x16_state_v128relaxed_t const *state_c, nk_dot_u8x16_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_u32_t a_sum, nk_b128_vec_t const *b_sums_vec, nk_b128_vec_t *result_vec) {
    nk_unused_(total_dimensions);
    nk_unused_(a_sum);
    // Σ a · b = reduce(low) + 128 · reduce(high) + 128 · Σb
    result_vec->u32s[0] = (nk_u32_t)(nk_reduce_add_i32x4_v128_(state_a->product_low_i32x4) +
                                     128 * nk_reduce_add_i32x4_v128_(state_a->product_high_i32x4) +
                                     128 * (nk_i32_t)b_sums_vec->u32s[0]);
    result_vec->u32s[1] = (nk_u32_t)(nk_reduce_add_i32x4_v128_(state_b->product_low_i32x4) +
                                     128 * nk_reduce_add_i32x4_v128_(state_b->product_high_i32x4) +
                                     128 * (nk_i32_t)b_sums_vec->u32s[1]);
    result_vec->u32s[2] = (nk_u32_t)(nk_reduce_add_i32x4_v128_(state_c->product_low_i32x4) +
                                     128 * nk_reduce_add_i32x4_v128_(state_c->product_high_i32x4) +
                                     128 * (nk_i32_t)b_sums_vec->u32s[2]);
    result_vec->u32s[3] = (nk_u32_t)(nk_reduce_add_i32x4_v128_(state_d->product_low_i32x4) +
                                     128 * nk_reduce_add_i32x4_v128_(state_d->product_high_i32x4) +
                                     128 * (nk_i32_t)b_sums_vec->u32s[3]);
}

typedef struct nk_dot_e2m3x16_state_v128relaxed_t {

    /** Accumulator of relaxed_dot(a_signed, b_unsigned). */
    v128_t sum_i32x4;
} nk_dot_e2m3x16_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_e2m3x16_init_v128relaxed(nk_dot_e2m3x16_state_v128relaxed_t *state) {
    state->sum_i32x4 = wasm_i32x4_splat(0);
}

NUMKONG_INLINE void nk_dot_e2m3x16_update_v128relaxed(nk_dot_e2m3x16_state_v128relaxed_t *state, nk_b128_vec_t a,
                                                      nk_b128_vec_t b, nk_size_t depth_offset,
                                                      nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Same LUT-based approach as 1:1 dot, accumulating into state
    v128_t lut_low_u8x16 = wasm_i8x16_const(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    v128_t lut_high_u8x16 = wasm_i8x16_const(32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120);
    v128_t magnitude_mask_u8x16 = wasm_u8x16_splat(0x1F);
    v128_t nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t half_select_u8x16 = wasm_u8x16_splat(0x10);
    v128_t sign_mask_u8x16 = wasm_u8x16_splat(0x20);

    // Extract magnitude indices
    v128_t a_mag_u8x16 = wasm_v128_and(a.v128, magnitude_mask_u8x16);
    v128_t b_mag_u8x16 = wasm_v128_and(b.v128, magnitude_mask_u8x16);

    // Dual swizzle LUT for a
    v128_t a_idx_u8x16 = wasm_v128_and(a_mag_u8x16, nibble_mask_u8x16);
    v128_t a_low_u8x16 = wasm_i8x16_relaxed_swizzle(lut_low_u8x16, a_idx_u8x16);
    v128_t a_high_u8x16 = wasm_i8x16_relaxed_swizzle(lut_high_u8x16, a_idx_u8x16);
    v128_t a_sel_u8x16 = wasm_i8x16_eq(wasm_v128_and(a_mag_u8x16, half_select_u8x16), half_select_u8x16);
    v128_t a_unsigned_u8x16 = wasm_i8x16_relaxed_laneselect(a_high_u8x16, a_low_u8x16, a_sel_u8x16);

    // Dual swizzle LUT for b
    v128_t b_idx_u8x16 = wasm_v128_and(b_mag_u8x16, nibble_mask_u8x16);
    v128_t b_low_u8x16 = wasm_i8x16_relaxed_swizzle(lut_low_u8x16, b_idx_u8x16);
    v128_t b_high_u8x16 = wasm_i8x16_relaxed_swizzle(lut_high_u8x16, b_idx_u8x16);
    v128_t b_sel_u8x16 = wasm_i8x16_eq(wasm_v128_and(b_mag_u8x16, half_select_u8x16), half_select_u8x16);
    v128_t b_unsigned_u8x16 = wasm_i8x16_relaxed_laneselect(b_high_u8x16, b_low_u8x16, b_sel_u8x16);

    // Combined sign → apply to a (relaxed_dot wants i8 × u7)
    v128_t sign_u8x16 = wasm_v128_and(wasm_v128_xor(a.v128, b.v128), sign_mask_u8x16);
    v128_t neg_mask_u8x16 = wasm_i8x16_eq(sign_u8x16, sign_mask_u8x16);
    v128_t a_neg_u8x16 = wasm_i8x16_neg(a_unsigned_u8x16);
    v128_t a_signed_i8x16 = wasm_i8x16_relaxed_laneselect(a_neg_u8x16, a_unsigned_u8x16, neg_mask_u8x16);

    // relaxed_dot accumulate
    state->sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_signed_i8x16, b_unsigned_u8x16, state->sum_i32x4);
}

NUMKONG_INLINE void nk_dot_e2m3x16_finalize_v128relaxed(                                                  //
    nk_dot_e2m3x16_state_v128relaxed_t const *state_a, nk_dot_e2m3x16_state_v128relaxed_t const *state_b, //
    nk_dot_e2m3x16_state_v128relaxed_t const *state_c, nk_dot_e2m3x16_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // Standard 4-way reduce, divide by 256.0f (LUT values are scaled × 16 for each operand)
    nk_f32_t inv_256 = 1.0f / 256.0f;
    result->f32s[0] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_a->sum_i32x4) * inv_256;
    result->f32s[1] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_b->sum_i32x4) * inv_256;
    result->f32s[2] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_c->sum_i32x4) * inv_256;
    result->f32s[3] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_d->sum_i32x4) * inv_256;
}

/** E2M1 state: 16 bytes (32 nibbles) per update, doubled values accumulated exactly in i32.
 *  The relaxed dot wants a non-negative second operand, so B contributes magnitudes and A
 *  carries both signs. */
typedef struct nk_dot_e2m1x32_state_v128relaxed_t {
    v128_t sum_i32x4;
} nk_dot_e2m1x32_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_e2m1x32_init_v128relaxed(nk_dot_e2m1x32_state_v128relaxed_t *state) {
    state->sum_i32x4 = wasm_i32x4_splat(0);
}

/** Flipping A's sign bit by B's sign moves the product sign onto A, since LUT[x ^ 8] = -LUT[x]. */
NUMKONG_INLINE void nk_dot_e2m1x32_update_v128relaxed(nk_dot_e2m1x32_state_v128relaxed_t *state, nk_b128_vec_t a,
                                                      nk_b128_vec_t b, nk_size_t depth_offset,
                                                      nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    v128_t const signed_lut_i8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    v128_t const magnitude_lut_u8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12);
    v128_t const nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t const sign_mask_u8x16 = wasm_u8x16_splat(0x08);

    v128_t a_low_u8x16 = wasm_v128_and(a.v128, nibble_mask_u8x16);
    v128_t a_high_u8x16 = wasm_v128_and(wasm_u16x8_shr(a.v128, 4), nibble_mask_u8x16);
    v128_t b_low_u8x16 = wasm_v128_and(b.v128, nibble_mask_u8x16);
    v128_t b_high_u8x16 = wasm_v128_and(wasm_u16x8_shr(b.v128, 4), nibble_mask_u8x16);

    v128_t a_low_i8x16 = wasm_i8x16_relaxed_swizzle(
        signed_lut_i8x16, wasm_v128_xor(a_low_u8x16, wasm_v128_and(b_low_u8x16, sign_mask_u8x16)));
    v128_t a_high_i8x16 = wasm_i8x16_relaxed_swizzle(
        signed_lut_i8x16, wasm_v128_xor(a_high_u8x16, wasm_v128_and(b_high_u8x16, sign_mask_u8x16)));
    v128_t b_low_magnitude_u8x16 = wasm_i8x16_relaxed_swizzle(magnitude_lut_u8x16, b_low_u8x16);
    v128_t b_high_magnitude_u8x16 = wasm_i8x16_relaxed_swizzle(magnitude_lut_u8x16, b_high_u8x16);

    v128_t sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_low_i8x16, b_low_magnitude_u8x16, state->sum_i32x4);
    state->sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_high_i8x16, b_high_magnitude_u8x16, sum_i32x4);
}

NUMKONG_INLINE void nk_dot_e2m1x32_finalize_v128relaxed(                                                  //
    nk_dot_e2m1x32_state_v128relaxed_t const *state_a, nk_dot_e2m1x32_state_v128relaxed_t const *state_b, //
    nk_dot_e2m1x32_state_v128relaxed_t const *state_c, nk_dot_e2m1x32_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_a->sum_i32x4) * 0.25f;
    result->f32s[1] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_b->sum_i32x4) * 0.25f;
    result->f32s[2] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_c->sum_i32x4) * 0.25f;
    result->f32s[3] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_d->sum_i32x4) * 0.25f;
}

typedef struct nk_dot_e3m2x16_state_v128relaxed_t {
    v128_t sum_i32x4;
} nk_dot_e3m2x16_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_e3m2x16_init_v128relaxed(nk_dot_e3m2x16_state_v128relaxed_t *state) {
    state->sum_i32x4 = wasm_i32x4_splat(0);
}

/** E3M2 values times sixteen as signed halfwords, magnitudes up to 448: the signed mantissa with
 *  its implicit bit, widened by multiplying with two to the exponent minus one. */
NUMKONG_INLINE void nk_e3m2x16_to_i16x8x2_v128relaxed_(v128_t codes_u8x16, v128_t *low_i16x8, v128_t *high_i16x8) {
    v128_t const powers_u8x16 = wasm_u8x16_const(1, 1, 2, 4, 8, 16, 32, 64, 0, 0, 0, 0, 0, 0, 0, 0);
    v128_t exponent_u8x16 = wasm_v128_and(wasm_u8x16_shr(codes_u8x16, 2), wasm_u8x16_splat(7));
    v128_t implicit_u8x16 = wasm_v128_and(wasm_i8x16_ne(exponent_u8x16, wasm_u8x16_splat(0)), wasm_u8x16_splat(4));
    v128_t mantissa_u8x16 = wasm_v128_or(wasm_v128_and(codes_u8x16, wasm_u8x16_splat(3)), implicit_u8x16);
    v128_t negate_u8x16 = wasm_i8x16_ne(wasm_v128_and(codes_u8x16, wasm_u8x16_splat(0x20)), wasm_u8x16_splat(0));
    v128_t mantissa_i8x16 = wasm_i8x16_sub(wasm_v128_xor(mantissa_u8x16, negate_u8x16), negate_u8x16);
    v128_t scale_u8x16 = wasm_i8x16_swizzle(powers_u8x16, exponent_u8x16);
    *low_i16x8 = wasm_i16x8_extmul_low_i8x16(mantissa_i8x16, scale_u8x16);
    *high_i16x8 = wasm_i16x8_extmul_high_i8x16(mantissa_i8x16, scale_u8x16);
}

/** Loads 16 E3M2 codes as the signed halfwords @c nk_dot_e3m2x16_update_v128relaxed multiplies. */
NUMKONG_INLINE void nk_load_e3m2x16_to_i16x16_v128relaxed_(void const *src, nk_b256_vec_t *dst) {
    nk_e3m2x16_to_i16x8x2_v128relaxed_(wasm_v128_load(src), &dst->v128s[0], &dst->v128s[1]);
}

NUMKONG_INLINE void nk_partial_load_e3m2x16_to_i16x16_v128relaxed_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_v128_(src, &codes_vec, n);
    nk_e3m2x16_to_i16x8x2_v128relaxed_(codes_vec.v128, &dst->v128s[0], &dst->v128s[1]);
}

NUMKONG_INLINE void nk_dot_e3m2x16_update_v128relaxed(nk_dot_e3m2x16_state_v128relaxed_t *state, nk_b256_vec_t a,
                                                      nk_b256_vec_t b, nk_size_t depth_offset,
                                                      nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    v128_t sum_i32x4 = wasm_i32x4_add(state->sum_i32x4, wasm_i32x4_dot_i16x8(a.v128s[0], b.v128s[0]));
    state->sum_i32x4 = wasm_i32x4_add(sum_i32x4, wasm_i32x4_dot_i16x8(a.v128s[1], b.v128s[1]));
}

NUMKONG_INLINE void nk_dot_e3m2x16_finalize_v128relaxed(                                                  //
    nk_dot_e3m2x16_state_v128relaxed_t const *state_a, nk_dot_e3m2x16_state_v128relaxed_t const *state_b, //
    nk_dot_e3m2x16_state_v128relaxed_t const *state_c, nk_dot_e3m2x16_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    nk_f32_t const scale = 1.0f / 256.0f;
    result->f32s[0] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_a->sum_i32x4) * scale;
    result->f32s[1] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_b->sum_i32x4) * scale;
    result->f32s[2] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_c->sum_i32x4) * scale;
    result->f32s[3] = (nk_f32_t)nk_reduce_add_i32x4_v128_(state_d->sum_i32x4) * scale;
}

typedef struct nk_dot_through_f32x4_state_v128relaxed_t_ nk_dot_e4m3x4_state_v128relaxed_t;

typedef struct nk_dot_through_f32x4_state_v128relaxed_t_ nk_dot_e5m2x4_state_v128relaxed_t;

/** Loads 8 E4M3 or E5M2 codes as BF16 for the FP8 packs, 2 bytes per value. */
NUMKONG_INLINE void nk_load_e4m3x8_to_bf16x8_v128relaxed_(void const *src, nk_b128_vec_t *dst) {
    nk_b64_vec_t codes_vec;
    codes_vec.u64 = (nk_u64_t)wasm_i64x2_extract_lane(wasm_v128_load64_zero(src), 0);
    *dst = nk_e4m3x8_to_bf16x8_v128relaxed_(codes_vec);
}

/** The first @p n of 8 E4M3 codes as BF16, zero past them. */
NUMKONG_INLINE void nk_partial_load_e4m3x8_to_bf16x8_v128relaxed_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t raw_vec;
    nk_partial_load_b8x16_v128_(src, &raw_vec, n);
    nk_b64_vec_t codes_vec;
    codes_vec.u64 = raw_vec.u64s[0];
    *dst = nk_e4m3x8_to_bf16x8_v128relaxed_(codes_vec);
}

NUMKONG_INLINE void nk_load_e5m2x8_to_bf16x8_v128relaxed_(void const *src, nk_b128_vec_t *dst) {
    nk_b64_vec_t codes_vec;
    codes_vec.u64 = (nk_u64_t)wasm_i64x2_extract_lane(wasm_v128_load64_zero(src), 0);
    *dst = nk_e5m2x8_to_bf16x8_v128relaxed_(codes_vec);
}

/** The first @p n of 8 E5M2 codes as BF16, zero past them. */
NUMKONG_INLINE void nk_partial_load_e5m2x8_to_bf16x8_v128relaxed_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t raw_vec;
    nk_partial_load_b8x16_v128_(src, &raw_vec, n);
    nk_b64_vec_t codes_vec;
    codes_vec.u64 = raw_vec.u64s[0];
    *dst = nk_e5m2x8_to_bf16x8_v128relaxed_(codes_vec);
}

/** Loads 8 E4M3 codes as F32 in order, the A side against BF16 FP8 packs. */
NUMKONG_INLINE void nk_load_e4m3x8_to_f32x8_v128relaxed_(void const *src, nk_b256_vec_t *dst) {
    nk_b64_vec_t codes_vec;
    codes_vec.u64 = (nk_u64_t)wasm_i64x2_extract_lane(wasm_v128_load64_zero(src), 0);
    nk_b32_vec_t low_vec, high_vec;
    low_vec.u32 = codes_vec.u32s[0], high_vec.u32 = codes_vec.u32s[1];
    dst->v128s[0] = nk_e4m3x4_to_f32x4_v128relaxed_(low_vec).v128;
    dst->v128s[1] = nk_e4m3x4_to_f32x4_v128relaxed_(high_vec).v128;
}

/** The first @p n of 8 E4M3 codes as F32, zero past them. */
NUMKONG_INLINE void nk_partial_load_e4m3x8_to_f32x8_v128relaxed_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t raw_vec;
    nk_partial_load_b8x16_v128_(src, &raw_vec, n);
    nk_b64_vec_t codes_vec;
    codes_vec.u64 = raw_vec.u64s[0];
    nk_b32_vec_t low_vec, high_vec;
    low_vec.u32 = codes_vec.u32s[0], high_vec.u32 = codes_vec.u32s[1];
    dst->v128s[0] = nk_e4m3x4_to_f32x4_v128relaxed_(low_vec).v128;
    dst->v128s[1] = nk_e4m3x4_to_f32x4_v128relaxed_(high_vec).v128;
}

/** Loads 8 E5M2 codes as F32 in order, the A side against BF16 FP8 packs. */
NUMKONG_INLINE void nk_load_e5m2x8_to_f32x8_v128relaxed_(void const *src, nk_b256_vec_t *dst) {
    nk_b64_vec_t codes_vec;
    codes_vec.u64 = (nk_u64_t)wasm_i64x2_extract_lane(wasm_v128_load64_zero(src), 0);
    nk_b32_vec_t low_vec, high_vec;
    low_vec.u32 = codes_vec.u32s[0], high_vec.u32 = codes_vec.u32s[1];
    dst->v128s[0] = nk_e5m2x4_to_f32x4_v128_(low_vec).v128;
    dst->v128s[1] = nk_e5m2x4_to_f32x4_v128_(high_vec).v128;
}

/** The first @p n of 8 E5M2 codes as F32, zero past them. */
NUMKONG_INLINE void nk_partial_load_e5m2x8_to_f32x8_v128relaxed_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t raw_vec;
    nk_partial_load_b8x16_v128_(src, &raw_vec, n);
    nk_b64_vec_t codes_vec;
    codes_vec.u64 = raw_vec.u64s[0];
    nk_b32_vec_t low_vec, high_vec;
    low_vec.u32 = codes_vec.u32s[0], high_vec.u32 = codes_vec.u32s[1];
    dst->v128s[0] = nk_e5m2x4_to_f32x4_v128_(low_vec).v128;
    dst->v128s[1] = nk_e5m2x4_to_f32x4_v128_(high_vec).v128;
}

/** Loads 8 packed BF16 values widened to F32 in order by shifts under the F32 sign. */
NUMKONG_INLINE void nk_load_bf16x8_to_f32x8_v128relaxed_(void const *src, nk_b256_vec_t *dst) {
    v128_t const values_u16x8 = wasm_v128_load(src);
    dst->v128s[0] = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(values_u16x8), 16);
    dst->v128s[1] = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(values_u16x8), 16);
}

/** The first @p n of 8 packed BF16 values widened to F32, zero past them. */
NUMKONG_INLINE void nk_partial_load_bf16x8_to_f32x8_v128relaxed_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t values_vec;
    nk_partial_load_b8x16_v128_(src, &values_vec, n * sizeof(nk_bf16_t));
    dst->v128s[0] = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(values_vec.v128), 16);
    dst->v128s[1] = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(values_vec.v128), 16);
}

typedef struct nk_dot_u4x32_state_v128relaxed_t {
    v128_t sum_i32x4;
} nk_dot_u4x32_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_u4x32_init_v128relaxed(nk_dot_u4x32_state_v128relaxed_t *state) {
    state->sum_i32x4 = wasm_i32x4_splat(0);
}

NUMKONG_INLINE void nk_dot_u4x32_update_v128relaxed(nk_dot_u4x32_state_v128relaxed_t *state, nk_b128_vec_t a,
                                                    nk_b128_vec_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    v128_t nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t a_low_u8x16 = wasm_v128_and(a.v128, nibble_mask_u8x16);
    v128_t a_high_u8x16 = wasm_v128_and(wasm_u16x8_shr(a.v128, 4), nibble_mask_u8x16);
    v128_t b_low_u8x16 = wasm_v128_and(b.v128, nibble_mask_u8x16);
    v128_t b_high_u8x16 = wasm_v128_and(wasm_u16x8_shr(b.v128, 4), nibble_mask_u8x16);
    state->sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_low_u8x16, b_low_u8x16, state->sum_i32x4);
    state->sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_high_u8x16, b_high_u8x16, state->sum_i32x4);
}

NUMKONG_INLINE void nk_dot_u4x32_finalize_v128relaxed(                                                //
    nk_dot_u4x32_state_v128relaxed_t const *state_a, nk_dot_u4x32_state_v128relaxed_t const *state_b, //
    nk_dot_u4x32_state_v128relaxed_t const *state_c, nk_dot_u4x32_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->u32s[0] = (nk_u32_t)nk_reduce_add_i32x4_v128_(state_a->sum_i32x4);
    result->u32s[1] = (nk_u32_t)nk_reduce_add_i32x4_v128_(state_b->sum_i32x4);
    result->u32s[2] = (nk_u32_t)nk_reduce_add_i32x4_v128_(state_c->sum_i32x4);
    result->u32s[3] = (nk_u32_t)nk_reduce_add_i32x4_v128_(state_d->sum_i32x4);
}

typedef struct nk_dot_i4x32_state_v128relaxed_t {
    v128_t biased_product_sum_i32x4;
} nk_dot_i4x32_state_v128relaxed_t;

NUMKONG_INLINE void nk_dot_i4x32_init_v128relaxed(nk_dot_i4x32_state_v128relaxed_t *state) {
    state->biased_product_sum_i32x4 = wasm_i32x4_splat(0);
}

NUMKONG_INLINE void nk_dot_i4x32_update_v128relaxed(nk_dot_i4x32_state_v128relaxed_t *state, nk_b128_vec_t a,
                                                    nk_b128_vec_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    v128_t nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t bias_mask_u8x16 = wasm_u8x16_splat(0x08);
    v128_t a_low_u8x16 = wasm_v128_xor(wasm_v128_and(a.v128, nibble_mask_u8x16), bias_mask_u8x16);
    v128_t a_high_u8x16 = wasm_v128_xor(wasm_v128_and(wasm_u16x8_shr(a.v128, 4), nibble_mask_u8x16), bias_mask_u8x16);
    v128_t b_low_u8x16 = wasm_v128_xor(wasm_v128_and(b.v128, nibble_mask_u8x16), bias_mask_u8x16);
    v128_t b_high_u8x16 = wasm_v128_xor(wasm_v128_and(wasm_u16x8_shr(b.v128, 4), nibble_mask_u8x16), bias_mask_u8x16);
    v128_t b_low_i8x16 = wasm_i8x16_sub(b_low_u8x16, bias_mask_u8x16);
    v128_t b_high_i8x16 = wasm_i8x16_sub(b_high_u8x16, bias_mask_u8x16);
    // The second operand of the relaxed dot must stay within 7 bits, so it takes the biased values
    state->biased_product_sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(b_low_i8x16, a_low_u8x16,
                                                                             state->biased_product_sum_i32x4);
    state->biased_product_sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(b_high_i8x16, a_high_u8x16,
                                                                             state->biased_product_sum_i32x4);
}

NUMKONG_INLINE void nk_dot_i4x32_finalize_v128relaxed(                                                //
    nk_dot_i4x32_state_v128relaxed_t const *state_a, nk_dot_i4x32_state_v128relaxed_t const *state_b, //
    nk_dot_i4x32_state_v128relaxed_t const *state_c, nk_dot_i4x32_state_v128relaxed_t const *state_d, //
    nk_size_t total_dimensions,                                                                       //
    nk_i32_t a_sum, /* Row sum of A (unused for i4) */                                                //
    nk_b128_vec_t const *b_sums_vec, /* 4 × i32 column sums of B */                                   //
    nk_b128_vec_t *result_vec) {
    nk_unused_(total_dimensions);
    nk_unused_(a_sum);
    // Only A carries the bias: result = biased_dot - 8*b_sum
    result_vec->i32s[0] = nk_reduce_add_i32x4_v128_(state_a->biased_product_sum_i32x4) - 8 * b_sums_vec->i32s[0];
    result_vec->i32s[1] = nk_reduce_add_i32x4_v128_(state_b->biased_product_sum_i32x4) - 8 * b_sums_vec->i32s[1];
    result_vec->i32s[2] = nk_reduce_add_i32x4_v128_(state_c->biased_product_sum_i32x4) - 8 * b_sums_vec->i32s[2];
    result_vec->i32s[3] = nk_reduce_add_i32x4_v128_(state_d->biased_product_sum_i32x4) - 8 * b_sums_vec->i32s[3];
}

#if NUMKONG_TARGET_V128RELAXED
#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_f32_v128relaxed(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    *result = nk_dot_f32_widened_v128relaxed_(a, b, n);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

/** Dot product of @p n F16 pairs, each widened to F32 before the fused multiply-add. */
NUMKONG_INLINE nk_f32_t nk_dot_f16_widened_v128relaxed_(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n) {
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);
    nk_f16_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b64_vec_t a_f16_vec, b_f16_vec;

nk_dot_f16_widened_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b16x4_serial_(a_scalars, &a_f16_vec, count_scalars);
        nk_partial_load_b16x4_serial_(b_scalars, &b_f16_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b64_serial_(a_scalars, &a_f16_vec);
        nk_load_b64_serial_(b_scalars, &b_f16_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(a_f16_vec);
    nk_b128_vec_t b_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(b_f16_vec);
    sum_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, b_f32_vec.v128, sum_f32x4);
    if (count_scalars) goto nk_dot_f16_widened_v128relaxed_cycle;
    return nk_reduce_add_f32x4_v128_(sum_f32x4);
}

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    *result = nk_dot_f16_widened_v128relaxed_(a, b, n);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

/** Dot product of @p n BF16 pairs, each widened to F32 before the fused multiply-add. */
NUMKONG_INLINE nk_f32_t nk_dot_bf16_widened_v128relaxed_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n) {
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t mask_high_u32x4 = wasm_i32x4_splat((int)0xFFFF0000);
    nk_bf16_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b128_vec_t a_bf16_vec, b_bf16_vec;

nk_dot_bf16_widened_v128relaxed_cycle:
    if (count_scalars < 8) {
        nk_partial_load_b16x8_serial_(a_scalars, &a_bf16_vec, count_scalars);
        nk_partial_load_b16x8_serial_(b_scalars, &b_bf16_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b128_v128_(a_scalars, &a_bf16_vec);
        nk_load_b128_v128_(b_scalars, &b_bf16_vec);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    v128_t a_even_f32x4 = wasm_i32x4_shl(a_bf16_vec.v128, 16);
    v128_t b_even_f32x4 = wasm_i32x4_shl(b_bf16_vec.v128, 16);
    sum_f32x4 = wasm_f32x4_relaxed_madd(a_even_f32x4, b_even_f32x4, sum_f32x4);
    v128_t a_odd_f32x4 = wasm_v128_and(a_bf16_vec.v128, mask_high_u32x4);
    v128_t b_odd_f32x4 = wasm_v128_and(b_bf16_vec.v128, mask_high_u32x4);
    sum_f32x4 = wasm_f32x4_relaxed_madd(a_odd_f32x4, b_odd_f32x4, sum_f32x4);
    if (count_scalars) goto nk_dot_bf16_widened_v128relaxed_cycle;
    return nk_reduce_add_f32x4_v128_(sum_f32x4);
}

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_bf16_v128relaxed(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    *result = nk_dot_bf16_widened_v128relaxed_(a, b, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64_v128relaxed(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t sum_f64x2 = wasm_f64x2_splat(0.0);
    v128_t compensation_f64x2 = wasm_f64x2_splat(0.0);
    nk_f64_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b128_vec_t a_vec, b_vec;

nk_dot_f64_v128relaxed_cycle:
    if (count_scalars < 2) {
        nk_partial_load_b64x2_serial_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b64x2_serial_(b_scalars, &b_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b128_serial_(a_scalars, &a_vec);
        nk_load_b128_serial_(b_scalars, &b_vec);
        a_scalars += 2, b_scalars += 2, count_scalars -= 2;
    }
    nk_dot2_f64x2_v128_(&sum_f64x2, &compensation_f64x2, a_vec.v128, b_vec.v128);
    if (count_scalars) goto nk_dot_f64_v128relaxed_cycle;

    *result = nk_dot_stable_sum_f64x2_v128_(sum_f64x2, compensation_f64x2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_i8_v128relaxed(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_i64_t sum_total = 0;
    nk_size_t i = 0;

    // Windowed accumulation loop
    while (i + 16 <= n) {
        v128_t sum_i32x4 = wasm_i32x4_splat(0);
        v128_t correction_i16x8 = wasm_i16x8_splat(0);

        // Inner loop: accumulate 127 iterations before widening correction
        nk_size_t cycle = 0;
        for (; cycle < 127 && i + 16 <= n; ++cycle, i += 16) {
            v128_t a_i8x16 = wasm_v128_load(a + i);
            v128_t b_i8x16 = wasm_v128_load(b + i);

            // Extract sign bit: b_neg_mask = (b < 0) ? 0xFF : 0x00
            v128_t b_neg_mask_i8x16 = wasm_i8x16_lt(b_i8x16, wasm_i8x16_splat(0));

            // b_7bit = b & 0x7F (clears sign bit)
            v128_t b_7bit_i8x16 = wasm_v128_and(b_i8x16, wasm_i8x16_splat(0x7F));

            // Fast path: a · b_7bit
            sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_i8x16, b_7bit_i8x16, sum_i32x4);

            // Accumulate correction in i16 (only one extadd per iteration!)
            v128_t a_where_b_neg_i8x16 = wasm_v128_and(a_i8x16, b_neg_mask_i8x16);
            v128_t a_neg_i16x8 = wasm_i16x8_extadd_pairwise_i8x16(a_where_b_neg_i8x16);
            correction_i16x8 = wasm_i16x8_add(correction_i16x8, a_neg_i16x8);
        }

        // Widen correction once per window: i16 → i32
        v128_t corr_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(correction_i16x8);

        // Apply correction: sum -= 128 × correction
        v128_t corr_scaled_i32x4 = wasm_i32x4_mul(corr_i32x4, wasm_i32x4_splat(-128));
        sum_i32x4 = wasm_i32x4_add(sum_i32x4, corr_scaled_i32x4);

        // Reduce window to scalar
        sum_total += (nk_i32_t)nk_reduce_add_i32x4_v128_(sum_i32x4);
    }

    // Handle tail elements
    for (; i < n; i++) { sum_total += (nk_i32_t)a[i] * (nk_i32_t)b[i]; }

    *result = (nk_i32_t)sum_total;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u8_v128relaxed(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_i64_t biased_sum_total = 0;
    nk_i64_t sum_a_total = 0;
    nk_i64_t sum_b_total = 0;
    nk_size_t i = 0;

    // Bias u8 [0,255] → i8 [-128,127] before relaxed_dot to avoid the internal i16 saturation.
    while (i + 16 <= n) {
        v128_t biased_dot_i32x4 = wasm_i32x4_splat(0);
        v128_t correction_i16x8 = wasm_i16x8_splat(0);
        v128_t sum_a_u16x8 = wasm_u16x8_splat(0);
        v128_t sum_b_u16x8 = wasm_u16x8_splat(0);

        // Overflow safety:
        // - correction_i16x8 max lane magnitude is 127 * 128 = 16256 < 32767
        // - sum_a/sum_b max lane is 127 * 510 = 64770 < 65535
        nk_size_t cycle = 0;
        for (; cycle < 127 && i + 16 <= n; ++cycle, i += 16) {
            v128_t a_u8x16 = wasm_v128_load(a + i);
            v128_t b_u8x16 = wasm_v128_load(b + i);
            v128_t a_i8x16 = wasm_v128_xor(a_u8x16, wasm_i8x16_splat((char)0x80));
            v128_t b_i8x16 = wasm_v128_xor(b_u8x16, wasm_i8x16_splat((char)0x80));
            v128_t b_7bit_u8x16 = wasm_v128_and(b_i8x16, wasm_i8x16_splat(0x7F));
            v128_t b_neg_mask_i8x16 = wasm_i8x16_lt(b_i8x16, wasm_i8x16_splat(0));

            biased_dot_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_i8x16, b_7bit_u8x16, biased_dot_i32x4);
            correction_i16x8 = wasm_i16x8_add(
                correction_i16x8, wasm_i16x8_extadd_pairwise_i8x16(wasm_v128_and(a_i8x16, b_neg_mask_i8x16)));
            sum_a_u16x8 = wasm_i16x8_add(sum_a_u16x8, wasm_u16x8_extadd_pairwise_u8x16(a_u8x16));
            sum_b_u16x8 = wasm_i16x8_add(sum_b_u16x8, wasm_u16x8_extadd_pairwise_u8x16(b_u8x16));
        }

        v128_t correction_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(correction_i16x8);
        v128_t sum_a_u32x4 = wasm_u32x4_extadd_pairwise_u16x8(sum_a_u16x8);
        v128_t sum_b_u32x4 = wasm_u32x4_extadd_pairwise_u16x8(sum_b_u16x8);
        biased_sum_total += nk_reduce_add_i32x4_v128_(biased_dot_i32x4) -
                            128LL * nk_reduce_add_i32x4_v128_(correction_i32x4);
        sum_a_total += nk_reduce_add_u32x4_v128_(sum_a_u32x4);
        sum_b_total += nk_reduce_add_u32x4_v128_(sum_b_u32x4);
    }

    for (; i < n; i++) {
        nk_i32_t a_biased = (nk_i32_t)a[i] - 128;
        nk_i32_t b_biased = (nk_i32_t)b[i] - 128;
        biased_sum_total += (nk_i64_t)a_biased * b_biased;
        sum_a_total += a[i];
        sum_b_total += b[i];
    }

    biased_sum_total += 128LL * (sum_a_total + sum_b_total) - (nk_i64_t)n * 16384LL;
    *result = (nk_u32_t)biased_sum_total;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e2m3_v128relaxed(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars,
                                                nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Integer dot product for e2m3 using relaxed SIMD: wasm_i32x4_relaxed_dot_i8x16_i7x16_add.
    // Every e2m3 value × 16 is an exact integer in [-120, +120].
    // The relaxed dot takes i8 × u7, first signed, second unsigned [0,127]; magnitudes [0,120] fit.
    // Result = i32_dot / 256.0f (exact, no rounding error).
    //
    // 32-entry LUT split into two 16-entry halves for wasm_i8x16_relaxed_swizzle (indexes 0-15).
    v128_t lut_low_u8x16 = wasm_i8x16_const(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    v128_t lut_high_u8x16 = wasm_i8x16_const(32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120);
    v128_t magnitude_mask_u8x16 = wasm_u8x16_splat(0x1F);
    v128_t nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t half_select_u8x16 = wasm_u8x16_splat(0x10);
    v128_t sign_mask_u8x16 = wasm_u8x16_splat(0x20);
    v128_t sum_i32x4 = wasm_i32x4_splat(0);
    v128_t a_e2m3_u8x16, b_e2m3_u8x16;

nk_dot_e2m3_v128relaxed_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_serial_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_serial_(b_scalars, &b_vec, count_scalars);
        a_e2m3_u8x16 = a_vec.v128;
        b_e2m3_u8x16 = b_vec.v128;
        count_scalars = 0;
    }
    else {
        a_e2m3_u8x16 = wasm_v128_load(a_scalars);
        b_e2m3_u8x16 = wasm_v128_load(b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }

    // Extract 5-bit magnitude indices
    v128_t a_magnitude_u8x16 = wasm_v128_and(a_e2m3_u8x16, magnitude_mask_u8x16);
    v128_t b_magnitude_u8x16 = wasm_v128_and(b_e2m3_u8x16, magnitude_mask_u8x16);

    // Dual swizzle + bitselect for 32-entry LUT (a)
    v128_t a_shuffle_index_u8x16 = wasm_v128_and(a_magnitude_u8x16, nibble_mask_u8x16);
    v128_t a_low_u8x16 = wasm_i8x16_relaxed_swizzle(lut_low_u8x16, a_shuffle_index_u8x16);
    v128_t a_high_u8x16 = wasm_i8x16_relaxed_swizzle(lut_high_u8x16, a_shuffle_index_u8x16);
    v128_t a_high_select_u8x16 = wasm_i8x16_eq(wasm_v128_and(a_magnitude_u8x16, half_select_u8x16), half_select_u8x16);
    v128_t a_unsigned_u8x16 = wasm_i8x16_relaxed_laneselect(a_high_u8x16, a_low_u8x16, a_high_select_u8x16);

    // Dual swizzle + bitselect for 32-entry LUT (b)
    v128_t b_shuffle_index_u8x16 = wasm_v128_and(b_magnitude_u8x16, nibble_mask_u8x16);
    v128_t b_low_u8x16 = wasm_i8x16_relaxed_swizzle(lut_low_u8x16, b_shuffle_index_u8x16);
    v128_t b_high_u8x16 = wasm_i8x16_relaxed_swizzle(lut_high_u8x16, b_shuffle_index_u8x16);
    v128_t b_high_select_u8x16 = wasm_i8x16_eq(wasm_v128_and(b_magnitude_u8x16, half_select_u8x16), half_select_u8x16);
    v128_t b_unsigned_u8x16 = wasm_i8x16_relaxed_laneselect(b_high_u8x16, b_low_u8x16, b_high_select_u8x16);

    // Combined sign: (a ^ b) & 0x20 — nonzero means negative product
    // Apply sign to a (relaxed_dot wants i8 × u7: a_signed, b_unsigned)
    v128_t sign_combined_u8x16 = wasm_v128_and(wasm_v128_xor(a_e2m3_u8x16, b_e2m3_u8x16), sign_mask_u8x16);
    v128_t negate_mask_u8x16 = wasm_i8x16_eq(sign_combined_u8x16, sign_mask_u8x16);
    v128_t a_negated_u8x16 = wasm_i8x16_neg(a_unsigned_u8x16);
    v128_t a_signed_i8x16 = wasm_i8x16_relaxed_laneselect(a_negated_u8x16, a_unsigned_u8x16, negate_mask_u8x16);

    // relaxed_dot: a_signed[i8] × b_unsigned[u7] → i32 accumulate
    sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_signed_i8x16, b_unsigned_u8x16, sum_i32x4);

    if (count_scalars) goto nk_dot_e2m3_v128relaxed_cycle;
    *result = (nk_f32_t)nk_reduce_add_i32x4_v128_(sum_i32x4) / 256.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e3m2_v128relaxed(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars,
                                                nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Integer dot product for e3m2 using i16 arithmetic with widening multiply.
    // Every e3m2 value × 16 is an exact integer, but magnitudes reach 448, requiring i16.
    // Result = i32_dot / 256.0f (exact, no rounding error).
    //
    // 32-entry magnitude LUT split into low-byte halves for dual swizzle lookup.
    // High byte is 0 for indices 0-27 and 1 for indices 28-31, so a simple comparison
    // replaces the high-byte LUT entirely.
    //
    // Low-byte LUT entries (magnitude[i] & 0xFF):
    //   [0,1,2,3,4,5,6,7,8,10,12,14,16,20,24,28] lower half
    //   [32,40,48,56,64,80,96,112,128,160,192,224,0,64,128,192] upper half
    v128_t lut_low_byte_first_u8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28);
    v128_t lut_low_byte_second_u8x16 = wasm_u8x16_const(32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 0, 64, 128,
                                                        192);
    v128_t magnitude_mask_u8x16 = wasm_u8x16_splat(0x1F);
    v128_t nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t half_select_u8x16 = wasm_u8x16_splat(0x10);
    v128_t high_threshold_u8x16 = wasm_u8x16_splat(28);
    v128_t sign_mask_u8x16 = wasm_u8x16_splat(0x20);
    v128_t sum_i32x4 = wasm_i32x4_splat(0);
    v128_t a_e3m2_u8x16, b_e3m2_u8x16;

nk_dot_e3m2_v128relaxed_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_serial_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_serial_(b_scalars, &b_vec, count_scalars);
        a_e3m2_u8x16 = a_vec.v128;
        b_e3m2_u8x16 = b_vec.v128;
        count_scalars = 0;
    }
    else {
        a_e3m2_u8x16 = wasm_v128_load(a_scalars);
        b_e3m2_u8x16 = wasm_v128_load(b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }

    // Extract 5-bit magnitude indices
    v128_t a_magnitude_u8x16 = wasm_v128_and(a_e3m2_u8x16, magnitude_mask_u8x16);
    v128_t b_magnitude_u8x16 = wasm_v128_and(b_e3m2_u8x16, magnitude_mask_u8x16);

    // Dual swizzle + bitselect for 32-entry low-byte LUT (a)
    v128_t a_shuffle_index_u8x16 = wasm_v128_and(a_magnitude_u8x16, nibble_mask_u8x16);
    v128_t a_low_u8x16 = wasm_i8x16_relaxed_swizzle(lut_low_byte_first_u8x16, a_shuffle_index_u8x16);
    v128_t a_high_u8x16 = wasm_i8x16_relaxed_swizzle(lut_low_byte_second_u8x16, a_shuffle_index_u8x16);
    v128_t a_high_select_u8x16 = wasm_i8x16_eq(wasm_v128_and(a_magnitude_u8x16, half_select_u8x16), half_select_u8x16);
    v128_t a_low_byte_u8x16 = wasm_i8x16_relaxed_laneselect(a_high_u8x16, a_low_u8x16, a_high_select_u8x16);

    // High byte is 1 iff magnitude index >= 28 (values 256, 320, 384, 448), else 0
    v128_t a_high_byte_u8x16 = wasm_v128_and(wasm_u8x16_ge(a_magnitude_u8x16, high_threshold_u8x16),
                                             wasm_u8x16_splat(1));

    // Dual swizzle + bitselect for 32-entry low-byte LUT (b)
    v128_t b_shuffle_index_u8x16 = wasm_v128_and(b_magnitude_u8x16, nibble_mask_u8x16);
    v128_t b_low_u8x16 = wasm_i8x16_relaxed_swizzle(lut_low_byte_first_u8x16, b_shuffle_index_u8x16);
    v128_t b_high_u8x16 = wasm_i8x16_relaxed_swizzle(lut_low_byte_second_u8x16, b_shuffle_index_u8x16);
    v128_t b_high_select_u8x16 = wasm_i8x16_eq(wasm_v128_and(b_magnitude_u8x16, half_select_u8x16), half_select_u8x16);
    v128_t b_low_byte_u8x16 = wasm_i8x16_relaxed_laneselect(b_high_u8x16, b_low_u8x16, b_high_select_u8x16);

    // High byte is 1 iff magnitude index >= 28
    v128_t b_high_byte_u8x16 = wasm_v128_and(wasm_u8x16_ge(b_magnitude_u8x16, high_threshold_u8x16),
                                             wasm_u8x16_splat(1));

    // Combine low and high bytes into i16 by a byte interleave, little-endian: low byte first
    v128_t a_unsigned_low_i16x8 = wasm_i8x16_shuffle(a_low_byte_u8x16, a_high_byte_u8x16, 0, 16, 1, 17, 2, 18, 3, 19, 4,
                                                     20, 5, 21, 6, 22, 7, 23);
    v128_t a_unsigned_high_i16x8 = wasm_i8x16_shuffle(a_low_byte_u8x16, a_high_byte_u8x16, 8, 24, 9, 25, 10, 26, 11, 27,
                                                      12, 28, 13, 29, 14, 30, 15, 31);
    v128_t b_unsigned_low_i16x8 = wasm_i8x16_shuffle(b_low_byte_u8x16, b_high_byte_u8x16, 0, 16, 1, 17, 2, 18, 3, 19, 4,
                                                     20, 5, 21, 6, 22, 7, 23);
    v128_t b_unsigned_high_i16x8 = wasm_i8x16_shuffle(b_low_byte_u8x16, b_high_byte_u8x16, 8, 24, 9, 25, 10, 26, 11, 27,
                                                      12, 28, 13, 29, 14, 30, 15, 31);

    // Combined sign: XOR sign bits, negate only b (saves ~15 ops vs independent negation)
    v128_t sign_combined_u8x16 = wasm_v128_and(wasm_v128_xor(a_e3m2_u8x16, b_e3m2_u8x16), sign_mask_u8x16);
    v128_t negate_mask_u8x16 = wasm_i8x16_eq(sign_combined_u8x16, sign_mask_u8x16);
    v128_t negate_low_i16x8 = wasm_i8x16_shuffle(negate_mask_u8x16, negate_mask_u8x16, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5,
                                                 5, 6, 6, 7, 7);
    v128_t negate_high_i16x8 = wasm_i8x16_shuffle(negate_mask_u8x16, negate_mask_u8x16, 8, 8, 9, 9, 10, 10, 11, 11, 12,
                                                  12, 13, 13, 14, 14, 15, 15);
    b_unsigned_low_i16x8 = wasm_i16x8_relaxed_laneselect(wasm_i16x8_neg(b_unsigned_low_i16x8), b_unsigned_low_i16x8,
                                                         negate_low_i16x8);
    b_unsigned_high_i16x8 = wasm_i16x8_relaxed_laneselect(wasm_i16x8_neg(b_unsigned_high_i16x8), b_unsigned_high_i16x8,
                                                          negate_high_i16x8);

    // Widening multiply: i16 × i16 → i32, accumulate (a is unsigned magnitude, b has combined sign)
    sum_i32x4 = wasm_i32x4_add(sum_i32x4, wasm_i32x4_extmul_low_i16x8(a_unsigned_low_i16x8, b_unsigned_low_i16x8));
    sum_i32x4 = wasm_i32x4_add(sum_i32x4, wasm_i32x4_extmul_high_i16x8(a_unsigned_low_i16x8, b_unsigned_low_i16x8));
    sum_i32x4 = wasm_i32x4_add(sum_i32x4, wasm_i32x4_extmul_low_i16x8(a_unsigned_high_i16x8, b_unsigned_high_i16x8));
    sum_i32x4 = wasm_i32x4_add(sum_i32x4, wasm_i32x4_extmul_high_i16x8(a_unsigned_high_i16x8, b_unsigned_high_i16x8));

    if (count_scalars) goto nk_dot_e3m2_v128relaxed_cycle;
    *result = (nk_f32_t)nk_reduce_add_i32x4_v128_(sum_i32x4) / 256.0f;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

/*  Stateful GEMM kernels for batched dot products (4-way parallel accumulation).
 *  Used by nk_define_cross_packed_ / nk_define_cross_compensated_packed_ macros. */

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_e2m1_v128relaxed(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_e2m1x32_state_v128relaxed_t state;
    nk_dot_e2m1x32_init_v128relaxed(&state);
    nk_b128_vec_t a_vec, b_vec;
    nk_size_t dimension = 0;
    for (; dimension + 32 <= n; dimension += 32) {
        a_vec.v128 = wasm_v128_load(a + dimension / 2);
        b_vec.v128 = wasm_v128_load(b + dimension / 2);
        nk_dot_e2m1x32_update_v128relaxed(&state, a_vec, b_vec, dimension, 32);
    }
    if (dimension < n) {
        nk_partial_load_b4x32_serial_(a + dimension / 2, &a_vec, n - dimension);
        nk_partial_load_b4x32_serial_(b + dimension / 2, &b_vec, n - dimension);
        nk_dot_e2m1x32_update_v128relaxed(&state, a_vec, b_vec, dimension, n - dimension);
    }
    *result = (nk_f32_t)nk_reduce_add_i32x4_v128_(state.sum_i32x4) * 0.25f;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

NUMKONG_INLINE void nk_load_e4m3x4_to_f32x4_v128relaxed_(void const *src, nk_b128_vec_t *dst) {
    nk_b32_vec_t raw;
    raw.u32 = (nk_u32_t)wasm_i32x4_extract_lane(wasm_v128_load32_zero(src), 0);
    *dst = nk_e4m3x4_to_f32x4_v128relaxed_(raw);
}

NUMKONG_INLINE void nk_partial_load_e4m3x4_to_f32x4_v128relaxed_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t raw_vec;
    nk_partial_load_b8x16_v128_(src, &raw_vec, n);
    nk_b32_vec_t codes_vec;
    codes_vec.u32 = raw_vec.u32s[0];
    *dst = nk_e4m3x4_to_f32x4_v128relaxed_(codes_vec);
}

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_e4m3_v128relaxed(nk_e4m3_t const *a_scalars, nk_e4m3_t const *b_scalars,
                                                nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);

nk_dot_e4m3_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_e4m3x4_to_f32x4_v128relaxed_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_e4m3x4_to_f32x4_v128relaxed_(b_scalars, &b_vec, count_scalars);
        sum_f32x4 = wasm_f32x4_relaxed_madd(a_vec.v128, b_vec.v128, sum_f32x4);
        count_scalars = 0;
    }
    else {
        nk_b128_vec_t a_vec, b_vec;
        nk_load_e4m3x4_to_f32x4_v128relaxed_(a_scalars, &a_vec);
        nk_load_e4m3x4_to_f32x4_v128relaxed_(b_scalars, &b_vec);
        sum_f32x4 = wasm_f32x4_relaxed_madd(a_vec.v128, b_vec.v128, sum_f32x4);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    if (count_scalars) goto nk_dot_e4m3_v128relaxed_cycle;

    *result = nk_reduce_add_f32x4_v128_(sum_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_v128relaxed(nk_e5m2_t const *a_scalars, nk_e5m2_t const *b_scalars,
                                                nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);

nk_dot_e5m2_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_e5m2x4_to_f32x4_v128_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_e5m2x4_to_f32x4_v128_(b_scalars, &b_vec, count_scalars);
        sum_f32x4 = wasm_f32x4_relaxed_madd(a_vec.v128, b_vec.v128, sum_f32x4);
        count_scalars = 0;
    }
    else {
        nk_b128_vec_t a_vec, b_vec;
        nk_load_e5m2x4_to_f32x4_v128_(a_scalars, &a_vec);
        nk_load_e5m2x4_to_f32x4_v128_(b_scalars, &b_vec);
        sum_f32x4 = wasm_f32x4_relaxed_madd(a_vec.v128, b_vec.v128, sum_f32x4);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    if (count_scalars) goto nk_dot_e5m2_v128relaxed_cycle;

    *result = nk_reduce_add_f32x4_v128_(sum_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u4_v128relaxed(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    v128_t nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t sum_i32x4 = wasm_i32x4_splat(0);
    v128_t a_u4x32, b_u4x32;

nk_dot_u4_v128relaxed_cycle:
    if (n_bytes < 16) {
        nk_b128_vec_t a_vec = {0}, b_vec = {0};
        nk_partial_load_b8x16_serial_(a, &a_vec, n_bytes);
        nk_partial_load_b8x16_serial_(b, &b_vec, n_bytes);
        a_u4x32 = a_vec.v128;
        b_u4x32 = b_vec.v128;
        n_bytes = 0;
    }
    else {
        a_u4x32 = wasm_v128_load(a);
        b_u4x32 = wasm_v128_load(b);
        a = (nk_u4x2_t const *)((nk_u8_t const *)a + 16);
        b = (nk_u4x2_t const *)((nk_u8_t const *)b + 16);
        n_bytes -= 16;
    }

    // Extract low and high nibbles
    v128_t a_low_u8x16 = wasm_v128_and(a_u4x32, nibble_mask_u8x16);
    v128_t a_high_u8x16 = wasm_v128_and(wasm_u16x8_shr(a_u4x32, 4), nibble_mask_u8x16);
    v128_t b_low_u8x16 = wasm_v128_and(b_u4x32, nibble_mask_u8x16);
    v128_t b_high_u8x16 = wasm_v128_and(wasm_u16x8_shr(b_u4x32, 4), nibble_mask_u8x16);

    // Values in [0,15] fit u7 slot directly
    sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_low_u8x16, b_low_u8x16, sum_i32x4);
    sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_high_u8x16, b_high_u8x16, sum_i32x4);
    if (n_bytes) goto nk_dot_u4_v128relaxed_cycle;

    *result = (nk_u32_t)nk_reduce_add_i32x4_v128_(sum_i32x4);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_i4_v128relaxed(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    nk_u8_t const *a_bytes = (nk_u8_t const *)a;
    nk_u8_t const *b_bytes = (nk_u8_t const *)b;
    v128_t nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t bias_mask_u8x16 = wasm_u8x16_splat(0x08);
    nk_i64_t cd_total = 0, cx_total = 0, dx_total = 0;
    nk_size_t i = 0;

    // Windowed accumulation loop
    while (i + 16 <= n_bytes) {
        v128_t sum_cd_i32x4 = wasm_i32x4_splat(0);
        v128_t sum_cx_low_u16x8 = wasm_u16x8_splat(0);
        v128_t sum_cx_high_u16x8 = wasm_u16x8_splat(0);
        v128_t sum_dx_low_u16x8 = wasm_u16x8_splat(0);
        v128_t sum_dx_high_u16x8 = wasm_u16x8_splat(0);

        // Inner loop: accumulate 128 iterations before widening
        // Overflow safety: max u16 lane = 128 × 30 = 3840 < 65535
        nk_size_t cycle = 0;
        for (; cycle < 128 && i + 16 <= n_bytes; ++cycle, i += 16) {
            v128_t a_i4x32 = wasm_v128_load(a_bytes + i);
            v128_t b_i4x32 = wasm_v128_load(b_bytes + i);

            // Extract nibbles
            v128_t a_low_u8x16 = wasm_v128_and(a_i4x32, nibble_mask_u8x16);
            v128_t a_high_u8x16 = wasm_v128_and(wasm_u16x8_shr(a_i4x32, 4), nibble_mask_u8x16);
            v128_t b_low_u8x16 = wasm_v128_and(b_i4x32, nibble_mask_u8x16);
            v128_t b_high_u8x16 = wasm_v128_and(wasm_u16x8_shr(b_i4x32, 4), nibble_mask_u8x16);

            // XOR with 8 to get biased values cx, dx in [0,15]
            v128_t c_low_u8x16 = wasm_v128_xor(a_low_u8x16, bias_mask_u8x16);
            v128_t c_high_u8x16 = wasm_v128_xor(a_high_u8x16, bias_mask_u8x16);
            v128_t d_low_u8x16 = wasm_v128_xor(b_low_u8x16, bias_mask_u8x16);
            v128_t d_high_u8x16 = wasm_v128_xor(b_high_u8x16, bias_mask_u8x16);

            // Compute biased dot products
            sum_cd_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(c_low_u8x16, d_low_u8x16, sum_cd_i32x4);
            sum_cd_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(c_high_u8x16, d_high_u8x16, sum_cd_i32x4);

            // Accumulate sums in u16 (1 widening/iter instead of 2)
            sum_cx_low_u16x8 = wasm_i16x8_add(sum_cx_low_u16x8, wasm_u16x8_extadd_pairwise_u8x16(c_low_u8x16));
            sum_cx_high_u16x8 = wasm_i16x8_add(sum_cx_high_u16x8, wasm_u16x8_extadd_pairwise_u8x16(c_high_u8x16));
            sum_dx_low_u16x8 = wasm_i16x8_add(sum_dx_low_u16x8, wasm_u16x8_extadd_pairwise_u8x16(d_low_u8x16));
            sum_dx_high_u16x8 = wasm_i16x8_add(sum_dx_high_u16x8, wasm_u16x8_extadd_pairwise_u8x16(d_high_u8x16));
        }

        // Deferred widening: u16 → u32 once per window
        v128_t sum_cx_u32x4 = wasm_i32x4_add(wasm_u32x4_extadd_pairwise_u16x8(sum_cx_low_u16x8),
                                             wasm_u32x4_extadd_pairwise_u16x8(sum_cx_high_u16x8));
        v128_t sum_dx_u32x4 = wasm_i32x4_add(wasm_u32x4_extadd_pairwise_u16x8(sum_dx_low_u16x8),
                                             wasm_u32x4_extadd_pairwise_u16x8(sum_dx_high_u16x8));
        cd_total += nk_reduce_add_i32x4_v128_(sum_cd_i32x4);
        cx_total += nk_reduce_add_u32x4_v128_(sum_cx_u32x4);
        dx_total += nk_reduce_add_u32x4_v128_(sum_dx_u32x4);
    }

    // SIMD portion covers i*2 elements (2 nibbles per byte)
    nk_i64_t n_simd_elements = (nk_i64_t)i * 2;

    // Scalar tail: use signed helpers directly (no bias/correction needed)
    nk_i64_t tail_dot = 0;
    nk_i4x2_t const *a_pairs = (nk_i4x2_t const *)a_bytes;
    nk_i4x2_t const *b_pairs = (nk_i4x2_t const *)b_bytes;
    for (; i < n_bytes; i++) {
        nk_i4x2_t ai = a_pairs[i];
        nk_i4x2_t bi = b_pairs[i];
        tail_dot += (nk_i32_t)nk_i4x2_low_(ai) * (nk_i32_t)nk_i4x2_low_(bi) +
                    (nk_i32_t)nk_i4x2_high_(ai) * (nk_i32_t)nk_i4x2_high_(bi);
    }

    // Apply algebraic correction to SIMD portion only, add unbiased scalar tail
    *result = (nk_i32_t)(cd_total - 8 * (cx_total + dx_total) + 64 * n_simd_elements + tail_dot);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_f32c_v128relaxed(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs,
                                                nk_size_t count_pairs, nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t sum_real_f64x2 = wasm_f64x2_splat(0.0);
    v128_t sum_imag_f64x2 = wasm_f64x2_splat(0.0);
    v128_t sign_flip_i64x2 = wasm_i64x2_const(0, 0x8000000000000000ULL);

    nk_size_t idx_pairs = 0;
    for (; idx_pairs != count_pairs; ++idx_pairs) {
        // Load [real, imag] as 64 bits, promote to f64x2
        v128_t a_f32x2 = wasm_v128_load64_zero((nk_f32_t const *)(a_pairs + idx_pairs));
        v128_t b_f32x2 = wasm_v128_load64_zero((nk_f32_t const *)(b_pairs + idx_pairs));
        v128_t a_real_imag_f64x2 = wasm_f64x2_promote_low_f32x4(a_f32x2);
        v128_t b_real_imag_f64x2 = wasm_f64x2_promote_low_f32x4(b_f32x2);

        // Swap b: [imag, real]
        v128_t b_swapped_f64x2 = wasm_i64x2_shuffle(b_real_imag_f64x2, b_real_imag_f64x2, 1, 0);

        // Accumulate: real part uses a*b directly, imag part uses a*b_swapped
        sum_real_f64x2 = wasm_f64x2_relaxed_madd(a_real_imag_f64x2, b_real_imag_f64x2, sum_real_f64x2);
        sum_imag_f64x2 = wasm_f64x2_relaxed_madd(a_real_imag_f64x2, b_swapped_f64x2, sum_imag_f64x2);
    }

    // Flip sign of lane 1 in sum_real: real = Σ(aᵣ*bᵣ) - Σ(aᵢ*bᵢ)
    sum_real_f64x2 = wasm_v128_xor(sum_real_f64x2, sign_flip_i64x2);

    // Finalize: real = sum_real[0] + sum_real[1], imag = sum_imag[0] + sum_imag[1]
    nk_f64_t real_part = wasm_f64x2_extract_lane(sum_real_f64x2, 0) + wasm_f64x2_extract_lane(sum_real_f64x2, 1);
    nk_f64_t imag_part = wasm_f64x2_extract_lane(sum_imag_f64x2, 0) + wasm_f64x2_extract_lane(sum_imag_f64x2, 1);
    result->real = real_part;
    result->imag = imag_part;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f32c_v128relaxed(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs,
                                                 nk_size_t count_pairs, nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t sum_real_f64x2 = wasm_f64x2_splat(0.0);
    v128_t sum_imag_f64x2 = wasm_f64x2_splat(0.0);
    v128_t sign_flip_i64x2 = wasm_i64x2_const(0, 0x8000000000000000ULL);

    nk_size_t idx_pairs = 0;
    for (; idx_pairs != count_pairs; ++idx_pairs) {
        v128_t a_f32x2 = wasm_v128_load64_zero((nk_f32_t const *)(a_pairs + idx_pairs));
        v128_t b_f32x2 = wasm_v128_load64_zero((nk_f32_t const *)(b_pairs + idx_pairs));
        v128_t a_real_imag_f64x2 = wasm_f64x2_promote_low_f32x4(a_f32x2);
        v128_t b_real_imag_f64x2 = wasm_f64x2_promote_low_f32x4(b_f32x2);
        v128_t b_swapped_f64x2 = wasm_i64x2_shuffle(b_real_imag_f64x2, b_real_imag_f64x2, 1, 0);

        sum_real_f64x2 = wasm_f64x2_relaxed_madd(a_real_imag_f64x2, b_real_imag_f64x2, sum_real_f64x2);
        sum_imag_f64x2 = wasm_f64x2_relaxed_madd(a_real_imag_f64x2, b_swapped_f64x2, sum_imag_f64x2);
    }

    // For vdot (conjugate dot): flip sign of imag lane 1 instead
    sum_imag_f64x2 = wasm_v128_xor(sum_imag_f64x2, sign_flip_i64x2);

    nk_f64_t real_part = wasm_f64x2_extract_lane(sum_real_f64x2, 0) + wasm_f64x2_extract_lane(sum_real_f64x2, 1);
    nk_f64_t imag_part = wasm_f64x2_extract_lane(sum_imag_f64x2, 0) + wasm_f64x2_extract_lane(sum_imag_f64x2, 1);
    result->real = real_part;
    result->imag = imag_part;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64c_v128relaxed(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs,
                                                nk_size_t count_pairs, nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t sum_real_f64x2 = wasm_f64x2_splat(0.0), compensation_real_f64x2 = wasm_f64x2_splat(0.0);
    v128_t sum_imag_f64x2 = wasm_f64x2_splat(0.0), compensation_imag_f64x2 = wasm_f64x2_splat(0.0);
    v128_t sign_flip_i64x2 = wasm_i64x2_const(0, 0x8000000000000000ULL);

    nk_size_t idx_pairs = 0;
    for (; idx_pairs != count_pairs; ++idx_pairs) {
        v128_t a_real_imag_f64x2 = wasm_v128_load((nk_f64_t const *)(a_pairs + idx_pairs));
        v128_t b_real_imag_f64x2 = wasm_v128_load((nk_f64_t const *)(b_pairs + idx_pairs));
        v128_t b_swapped_f64x2 = wasm_i64x2_shuffle(b_real_imag_f64x2, b_real_imag_f64x2, 1, 0);
        // Negating bᵢ is exact, so −aᵢ × bᵢ joins the compensated real sum
        v128_t b_real_negated_imag_f64x2 = wasm_v128_xor(b_real_imag_f64x2, sign_flip_i64x2);
        nk_dot2_f64x2_v128_(&sum_real_f64x2, &compensation_real_f64x2, a_real_imag_f64x2, b_real_negated_imag_f64x2);
        nk_dot2_f64x2_v128_(&sum_imag_f64x2, &compensation_imag_f64x2, a_real_imag_f64x2, b_swapped_f64x2);
    }

    result->real = nk_dot_stable_sum_f64x2_v128_(sum_real_f64x2, compensation_real_f64x2);
    result->imag = nk_dot_stable_sum_f64x2_v128_(sum_imag_f64x2, compensation_imag_f64x2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f64c_v128relaxed(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs,
                                                 nk_size_t count_pairs, nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t sum_real_f64x2 = wasm_f64x2_splat(0.0), compensation_real_f64x2 = wasm_f64x2_splat(0.0);
    v128_t sum_imag_f64x2 = wasm_f64x2_splat(0.0), compensation_imag_f64x2 = wasm_f64x2_splat(0.0);
    v128_t sign_flip_i64x2 = wasm_i64x2_const(0, 0x8000000000000000ULL);

    nk_size_t idx_pairs = 0;
    for (; idx_pairs != count_pairs; ++idx_pairs) {
        v128_t a_real_imag_f64x2 = wasm_v128_load((nk_f64_t const *)(a_pairs + idx_pairs));
        v128_t b_real_imag_f64x2 = wasm_v128_load((nk_f64_t const *)(b_pairs + idx_pairs));
        v128_t b_swapped_f64x2 = wasm_i64x2_shuffle(b_real_imag_f64x2, b_real_imag_f64x2, 1, 0);
        // Negating bᵣ is exact, so −aᵢ × bᵣ joins the compensated imaginary sum
        v128_t b_imag_negated_real_f64x2 = wasm_v128_xor(b_swapped_f64x2, sign_flip_i64x2);
        nk_dot2_f64x2_v128_(&sum_real_f64x2, &compensation_real_f64x2, a_real_imag_f64x2, b_real_imag_f64x2);
        nk_dot2_f64x2_v128_(&sum_imag_f64x2, &compensation_imag_f64x2, a_real_imag_f64x2, b_imag_negated_real_f64x2);
    }

    result->real = nk_dot_stable_sum_f64x2_v128_(sum_real_f64x2, compensation_real_f64x2);
    result->imag = nk_dot_stable_sum_f64x2_v128_(sum_imag_f64x2, compensation_imag_f64x2);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_nvfp4_v128relaxed(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                 nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_dot_nvfp4x128_state_v128relaxed_t state;
    nk_dot_nvfp4x128_operand_v128relaxed_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_nvfp4x128_init_v128relaxed(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_nvfp4x128_update_v128relaxed(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_v128relaxed(&state, &state, &state, &state, n, &sums_vec);
    *result = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_mxfp4_v128relaxed(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                 nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_v128relaxed_t state;
    nk_dot_ue8m0_f32x128_operand_v128relaxed_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_v128relaxed(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_v128relaxed(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_v128relaxed(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_v128relaxed_(&sums_vec, 1, exponents_vec.i32s[0] - 2, lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_v128relaxed(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_v128relaxed_t state;
    nk_dot_ue8m0_f32x128_operand_v128relaxed_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_v128relaxed(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_v128relaxed(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_v128relaxed(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_v128relaxed_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_v128relaxed(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_ue8m0_state_v128relaxed_t state;
    nk_dot_ue8m0_f32x128_operand_v128relaxed_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_v128relaxed(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_v128relaxed(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_v128relaxed(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_v128relaxed_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_v128relaxed(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_v128relaxed_t state;
    nk_dot_ue8m0_f32x128_operand_v128relaxed_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_v128relaxed(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_v128relaxed(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_v128relaxed(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_v128relaxed_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_v128relaxed(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_v128relaxed_t state;
    nk_dot_ue8m0_f32x128_operand_v128relaxed_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_v128relaxed(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_v128relaxed(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_v128relaxed(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_v128relaxed_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_nvfp4_v128relaxed(        //
    nk_nvfp4_cref_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(count, nk_nvfp4_k);
    // Sums dot the run with ones and squares dot it with itself; other strides step one block
    nk_dot_nvfp4x128_state_v128relaxed_t sum_state, sumsq_state;
    nk_dot_nvfp4x128_operand_v128relaxed_t ones_operand, operand;
    nk_b128_vec_t sums_vec;
    nk_nvfp4x128_ones_v128relaxed_(&ones_operand);
    nk_dot_nvfp4x128_init_v128relaxed(&sum_state), nk_dot_nvfp4x128_init_v128relaxed(&sumsq_state);
    nk_size_t const step_dimensions = stride == 8 ? 128 : 16;
    for (nk_size_t dimensions = 0; dimensions < count; dimensions += step_dimensions) {
        nk_size_t const active_dimensions = count - dimensions < step_dimensions ? count - dimensions : step_dimensions;
        nk_nvfp4_cref_t source;
        source.elements = data->elements + dimensions / 16 * stride;
        source.scales = data->scales + dimensions / 16 * (stride / 8), source.tensor_scale = data->tensor_scale;
        if (active_dimensions == 128) nk_load_nvfp4x128_v128relaxed_(source, &operand);
        else nk_partial_load_nvfp4x128_v128relaxed_(source, &operand, active_dimensions);
        nk_dot_nvfp4x128_update_v128relaxed(&sum_state, operand, ones_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_v128relaxed(&sumsq_state, operand, operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_v128relaxed(&sum_state, &sumsq_state, &sum_state, &sumsq_state, count, &sums_vec);
    *sum_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], data->tensor_scale, NUMKONG_NULL);
    *sumsq_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], data->tensor_scale, data->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE

#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_DOT_V128RELAXED_H
