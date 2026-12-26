/**
 *  @file include/numkong/cast/v128relaxed.h
 *  @author Ash Vardanian
 *  @date July 25, 2026
 *  @brief SIMD-accelerated Type Conversions for WASM Relaxed SIMD.
 */

#ifndef NUMKONG_CAST_V128RELAXED_H
#define NUMKONG_CAST_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/types.h"     // `nk_u8_t`
#include "numkong/cast/v128.h" // `nk_bf16x4_to_f32x4_v128_`, `nk_f32x4_to_bf16x4_v128_`
#include "numkong/cast/serial.h" // `nk_cast_operand_t`, `nk_ue8m0_to_f32_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

/**
 *  @brief F16 → F32 via Giesen's magic-number multiply trick.
 *  @see https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/
 *
 *  Shifts the 15-bit magnitude into F32 exponent+mantissa position, then multiplies
 *  by 2^112 (magic = 0x77800000) to rebias the exponent. This single multiply also
 *  correctly normalizes F16 subnormals into F32 normals — no branching or FPU
 *  integer-to-float conversion needed. Inf/NaN (exp=31) would scale to 65536 instead,
 *  so a comparison + blend rebiases it directly.
 */
NUMKONG_INLINE nk_b128_vec_t nk_f16x4_to_f32x4_v128relaxed_(nk_b64_vec_t f16_vec) {
    v128_t raw_i64x2 = wasm_i64x2_splat(f16_vec.u64);
    v128_t raw_u32x4 = wasm_u32x4_extend_low_u16x8(raw_i64x2);

    // Extract sign and unsigned magnitude
    v128_t sign_u32x4 = wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x8000));
    v128_t sign_f32_u32x4 = wasm_i32x4_shl(sign_u32x4, 16);
    v128_t magnitude_u32x4 = wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x7FFF));

    // Shift mantissa+exponent into F32 position and multiply by magic 2^112
    v128_t shifted_u32x4 = wasm_i32x4_shl(magnitude_u32x4, 13);
    v128_t magic_f32x4 = wasm_i32x4_splat(0x77800000);
    v128_t rebiased_f32x4 = wasm_f32x4_mul((v128_t)shifted_u32x4, (v128_t)magic_f32x4);

    // Exponent 31 lands at 0x0F800000 after the shift and would scale to 65536; rebias it directly
    v128_t infnan_threshold_u32x4 = wasm_i32x4_splat(0x0F800000);
    v128_t infnan_mask_u32x4 = wasm_u32x4_ge(shifted_u32x4, infnan_threshold_u32x4);
    v128_t direct_u32x4 = wasm_v128_or(shifted_u32x4, wasm_i32x4_splat(0x70000000));
    v128_t result_u32x4 = wasm_i32x4_relaxed_laneselect(direct_u32x4, rebiased_f32x4, infnan_mask_u32x4);

    // Apply sign
    result_u32x4 = wasm_v128_or(result_u32x4, sign_f32_u32x4);

    nk_b128_vec_t result;
    result.v128 = result_u32x4;
    return result;
}

/** E4M3 → F32 via Giesen's magic multiply (× 2^120). Shift 7-bit magnitude left by 20 into f32
 *  position, multiply by 2^120 to rebias exponent. The multiply also normalizes subnormals. NaN
 *  fixup for magnitude 0x7F only. */
NUMKONG_INLINE nk_b128_vec_t nk_e4m3x4_to_f32x4_v128relaxed_(nk_b32_vec_t e4m3_vec) {
    v128_t raw_u32x4 = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_i32x4_splat(e4m3_vec.u32)));
    v128_t sign_u32x4 = wasm_i32x4_shl(wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x80)), 24);
    v128_t nonsign_u32x4 = wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x7F));
    v128_t shifted_u32x4 = wasm_i32x4_shl(nonsign_u32x4, 20);
    v128_t rebiased_f32x4 = wasm_f32x4_mul((v128_t)shifted_u32x4, (v128_t)wasm_i32x4_splat(0x7B800000)); // 2^120
    v128_t is_nan_u32x4 = wasm_i32x4_eq(nonsign_u32x4, wasm_i32x4_splat(0x7F));
    v128_t nan_u32x4 = wasm_v128_or(sign_u32x4, wasm_i32x4_splat(0x7FC00000));
    v128_t result_u32x4 = wasm_i32x4_relaxed_laneselect(nan_u32x4, rebiased_f32x4, is_nan_u32x4);
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_v128_or(result_u32x4, sign_u32x4);
    return result_vec;
}

/** Eight E4M3 codes as BF16, the upper halves of their exact F32 values: E4M3's three mantissa bits
 *  fit BF16's seven, and its exponents fit BF16's range, subnormals included. */
NUMKONG_INLINE nk_b128_vec_t nk_e4m3x8_to_bf16x8_v128relaxed_(nk_b64_vec_t e4m3_vec) {
    nk_b32_vec_t low_vec, high_vec;
    low_vec.u32 = e4m3_vec.u32s[0], high_vec.u32 = e4m3_vec.u32s[1];
    v128_t const low_f32x4 = nk_e4m3x4_to_f32x4_v128relaxed_(low_vec).v128;
    v128_t const high_f32x4 = nk_e4m3x4_to_f32x4_v128relaxed_(high_vec).v128;
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_i8x16_shuffle(low_f32x4, high_f32x4, 2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30,
                                         31);
    return result_vec;
}

/** Eight E5M2 codes as BF16, the upper halves of their exact F32 values, infinities and NaNs
 *  included. */
NUMKONG_INLINE nk_b128_vec_t nk_e5m2x8_to_bf16x8_v128relaxed_(nk_b64_vec_t e5m2_vec) {
    nk_b32_vec_t low_vec, high_vec;
    low_vec.u32 = e5m2_vec.u32s[0], high_vec.u32 = e5m2_vec.u32s[1];
    v128_t const low_f32x4 = nk_e5m2x4_to_f32x4_v128_(low_vec).v128;
    v128_t const high_f32x4 = nk_e5m2x4_to_f32x4_v128_(high_vec).v128;
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_i8x16_shuffle(low_f32x4, high_f32x4, 2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30,
                                         31);
    return result_vec;
}

/** F32 → F16 via bit manipulation with RNE (WASM). Handles normal, subnormal, and inf/NaN cases,
 *  with overflow going to inf. */
NUMKONG_INLINE nk_b64_vec_t nk_f32x4_to_f16x4_v128relaxed_(nk_b128_vec_t hub_vec) {
    v128_t bits_u32x4 = hub_vec.v128;
    v128_t sign_u32x4 = wasm_i32x4_shl(wasm_u32x4_shr(bits_u32x4, 31), 15);
    v128_t f32_exp_u32x4 = wasm_v128_and(wasm_u32x4_shr(bits_u32x4, 23), wasm_i32x4_splat(0xFF));
    v128_t f32_mant_u32x4 = wasm_v128_and(bits_u32x4, wasm_i32x4_splat(0x007FFFFF));

    // Normal path: rebias exponent (127→15), RNE round mantissa 23→10 bits
    v128_t f16_exp_i32x4 = wasm_i32x4_sub(f32_exp_u32x4, wasm_i32x4_splat(112));
    v128_t significand_u32x4 = wasm_v128_or(f32_mant_u32x4, wasm_i32x4_splat(0x00800000));
    v128_t lsb_u32x4 = wasm_v128_and(wasm_u32x4_shr(significand_u32x4, 13), wasm_i32x4_splat(1));
    v128_t rounded_u32x4 = wasm_i32x4_add(significand_u32x4, wasm_i32x4_add(wasm_i32x4_splat(0x0FFF), lsb_u32x4));
    v128_t carry_u32x4 = wasm_u32x4_shr(rounded_u32x4, 24);
    v128_t f16_mant_u32x4 = wasm_v128_and(wasm_u32x4_shr(rounded_u32x4, 13), wasm_i32x4_splat(0x3FF));
    v128_t carry_mask_u32x4 = wasm_i32x4_eq(carry_u32x4, wasm_i32x4_splat(1));
    f16_mant_u32x4 = wasm_v128_andnot(f16_mant_u32x4, carry_mask_u32x4);
    f16_exp_i32x4 = wasm_i32x4_add(f16_exp_i32x4, carry_u32x4);

    // Clamp exponent and assemble normal result
    v128_t clamped_exp_i32x4 = wasm_i32x4_max(f16_exp_i32x4, wasm_i32x4_splat(1));
    clamped_exp_i32x4 = wasm_i32x4_min(clamped_exp_i32x4, wasm_i32x4_splat(30));
    v128_t normal_result_u32x4 = wasm_v128_or(sign_u32x4,
                                              wasm_v128_or(wasm_i32x4_shl(clamped_exp_i32x4, 10), f16_mant_u32x4));

    // Overflow → infinity
    v128_t overflow_mask_u32x4 = wasm_i32x4_gt(f16_exp_i32x4, wasm_i32x4_splat(30));
    v128_t inf_result_u32x4 = wasm_v128_or(sign_u32x4, wasm_i32x4_splat(0x7C00));
    normal_result_u32x4 = wasm_i32x4_relaxed_laneselect(inf_result_u32x4, normal_result_u32x4, overflow_mask_u32x4);

    // Subnormals, zeros and F32 denormals: the F16 code is |x| × 2²⁴, exact in F32, rounded to
    // nearest even by adding 1.5 × 2²³, and a round up to 0x400 is already the smallest normal
    v128_t abs_f32x4 = wasm_v128_and(bits_u32x4, wasm_i32x4_splat(0x7FFFFFFF));
    v128_t scaled_f32x4 = wasm_f32x4_mul(abs_f32x4, wasm_f32x4_splat(16777216.0f));
    v128_t subnormal_u32x4 = wasm_i32x4_sub(wasm_f32x4_add(scaled_f32x4, wasm_f32x4_splat(12582912.0f)),
                                            wasm_i32x4_splat(0x4B400000));
    v128_t subnormal_mask_u32x4 = wasm_i32x4_lt(f32_exp_u32x4, wasm_i32x4_splat(113));
    normal_result_u32x4 = wasm_i32x4_relaxed_laneselect(wasm_v128_or(sign_u32x4, subnormal_u32x4), normal_result_u32x4,
                                                        subnormal_mask_u32x4);

    // Inf/NaN passthrough: f32 exp=255, a NaN quieted keeping its top payload bits, as serial does
    v128_t infnan_mask_u32x4 = wasm_i32x4_eq(f32_exp_u32x4, wasm_i32x4_splat(255));
    v128_t nan_payload_u32x4 = wasm_v128_or(wasm_u32x4_shr(f32_mant_u32x4, 13), wasm_i32x4_splat(0x200));
    v128_t mant_nonzero_u32x4 = wasm_i32x4_ne(f32_mant_u32x4, wasm_i32x4_splat(0));
    v128_t nan_result_u32x4 = wasm_v128_or(
        sign_u32x4, wasm_v128_or(wasm_i32x4_splat(0x7C00), wasm_v128_and(nan_payload_u32x4, mant_nonzero_u32x4)));
    normal_result_u32x4 = wasm_i32x4_relaxed_laneselect(nan_result_u32x4, normal_result_u32x4, infnan_mask_u32x4);

    // Pack 4x u32 → 4x u16
    v128_t packed_u16x8 = wasm_u16x8_narrow_i32x4(normal_result_u32x4, normal_result_u32x4);
    nk_b64_vec_t result_vec;
    result_vec.u64 = (nk_u64_t)wasm_i64x2_extract_lane(packed_u16x8, 0);
    return result_vec;
}

/** Convert f32x4 → 4x e4m3 via bit manipulation with RNE (WASM). */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_e4m3x4_v128relaxed_(nk_b128_vec_t hub_vec) {
    v128_t bits_u32x4 = hub_vec.v128;
    v128_t sign_u32x4 = wasm_u32x4_shr(bits_u32x4, 31);
    v128_t f32_exp_u32x4 = wasm_v128_and(wasm_u32x4_shr(bits_u32x4, 23), wasm_i32x4_splat(0xFF));

    // RNE mantissa rounding from 23 to 3 bits
    v128_t significand_u32x4 = wasm_v128_or(wasm_v128_and(bits_u32x4, wasm_i32x4_splat(0x007FFFFF)),
                                            wasm_i32x4_splat(0x00800000));
    v128_t lsb_u32x4 = wasm_v128_and(wasm_u32x4_shr(significand_u32x4, 20), wasm_i32x4_splat(1));
    v128_t rounded_u32x4 = wasm_i32x4_add(significand_u32x4, wasm_i32x4_add(wasm_i32x4_splat(0x0007FFFF), lsb_u32x4));
    v128_t carry_u32x4 = wasm_u32x4_shr(rounded_u32x4, 24);
    v128_t f32_mant_u32x4 = wasm_v128_and(wasm_u32x4_shr(rounded_u32x4, 20), wasm_i32x4_splat(0x07));
    v128_t carry_mask_u32x4 = wasm_i32x4_eq(carry_u32x4, wasm_i32x4_splat(1));
    f32_mant_u32x4 = wasm_v128_andnot(f32_mant_u32x4, carry_mask_u32x4);
    v128_t e4m3_exp_i32x4 = wasm_i32x4_sub(wasm_i32x4_add(f32_exp_u32x4, carry_u32x4), wasm_i32x4_splat(120));

    v128_t is_subnormal_u32x4 = wasm_i32x4_lt(e4m3_exp_i32x4, wasm_i32x4_splat(1));
    v128_t overflow_u32x4 = wasm_i32x4_gt(e4m3_exp_i32x4, wasm_i32x4_splat(15));

    // Normal path
    v128_t clamped_exp_i32x4 = wasm_i32x4_max(e4m3_exp_i32x4, wasm_i32x4_splat(1));
    clamped_exp_i32x4 = wasm_i32x4_min(clamped_exp_i32x4, wasm_i32x4_splat(15));
    v128_t is_max_exp_u32x4 = wasm_i32x4_eq(clamped_exp_i32x4, wasm_i32x4_splat(15));
    v128_t max_mant_u32x4 = wasm_i32x4_relaxed_laneselect(wasm_i32x4_splat(6), wasm_i32x4_splat(7), is_max_exp_u32x4);
    v128_t normal_mant_u32x4 = wasm_i32x4_min(f32_mant_u32x4, max_mant_u32x4);
    normal_mant_u32x4 = wasm_i32x4_relaxed_laneselect(wasm_i32x4_splat(0x06), normal_mant_u32x4, overflow_u32x4);
    v128_t normal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 7),
                                       wasm_v128_or(wasm_i32x4_shl(clamped_exp_i32x4, 3), normal_mant_u32x4));

    // Subnormal path
    v128_t abs_f32x4 = wasm_v128_and(hub_vec.v128, wasm_i32x4_splat(0x7FFFFFFF));
    v128_t scaled_f32x4 = wasm_f32x4_mul((v128_t)abs_f32x4, wasm_f32x4_splat(512.0f));
    v128_t sub_mant_i32x4 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(scaled_f32x4));
    v128_t promotes_u32x4 = wasm_i32x4_gt(sub_mant_i32x4, wasm_i32x4_splat(7));
    sub_mant_i32x4 = wasm_i32x4_min(sub_mant_i32x4, wasm_i32x4_splat(7));
    sub_mant_i32x4 = wasm_i32x4_max(sub_mant_i32x4, wasm_i32x4_splat(0));
    v128_t subnormal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 7), sub_mant_i32x4);
    v128_t first_normal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 7), wasm_i32x4_splat(0x08));
    subnormal_u32x4 = wasm_i32x4_relaxed_laneselect(first_normal_u32x4, subnormal_u32x4, promotes_u32x4);

    v128_t e4m3_u32x4 = wasm_i32x4_relaxed_laneselect(subnormal_u32x4, normal_u32x4, is_subnormal_u32x4);
    // NaNs overflowed to 0x7E above, and setting every magnitude bit makes them the 0x7F NaN
    e4m3_u32x4 = wasm_v128_or(e4m3_u32x4, wasm_v128_and(wasm_f32x4_ne(bits_u32x4, bits_u32x4), wasm_i32x4_splat(0x7F)));

    // Pack 4x u32 → 4x u8
    v128_t packed_u16x8 = wasm_u16x8_narrow_i32x4(e4m3_u32x4, e4m3_u32x4);
    v128_t packed_u8x16 = wasm_u8x16_narrow_i16x8(packed_u16x8, packed_u16x8);
    nk_b32_vec_t result_vec;
    result_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(packed_u8x16, 0);
    return result_vec;
}

/** Convert f32x4 → 4x e5m2 via bit manipulation with RNE (WASM). */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_e5m2x4_v128relaxed_(nk_b128_vec_t hub_vec) {
    v128_t bits_u32x4 = hub_vec.v128;
    v128_t sign_u32x4 = wasm_u32x4_shr(bits_u32x4, 31);
    v128_t f32_exp_u32x4 = wasm_v128_and(wasm_u32x4_shr(bits_u32x4, 23), wasm_i32x4_splat(0xFF));

    // RNE mantissa rounding from 23 to 2 bits
    v128_t significand_u32x4 = wasm_v128_or(wasm_v128_and(bits_u32x4, wasm_i32x4_splat(0x007FFFFF)),
                                            wasm_i32x4_splat(0x00800000));
    v128_t lsb_u32x4 = wasm_v128_and(wasm_u32x4_shr(significand_u32x4, 21), wasm_i32x4_splat(1));
    v128_t rounded_u32x4 = wasm_i32x4_add(significand_u32x4, wasm_i32x4_add(wasm_i32x4_splat(0x000FFFFF), lsb_u32x4));
    v128_t carry_u32x4 = wasm_u32x4_shr(rounded_u32x4, 24);
    v128_t f32_mant_u32x4 = wasm_v128_and(wasm_u32x4_shr(rounded_u32x4, 21), wasm_i32x4_splat(0x03));
    v128_t carry_mask_u32x4 = wasm_i32x4_eq(carry_u32x4, wasm_i32x4_splat(1));
    f32_mant_u32x4 = wasm_v128_andnot(f32_mant_u32x4, carry_mask_u32x4);
    v128_t e5m2_exp_i32x4 = wasm_i32x4_sub(wasm_i32x4_add(f32_exp_u32x4, carry_u32x4), wasm_i32x4_splat(112));

    v128_t is_subnormal_u32x4 = wasm_i32x4_lt(e5m2_exp_i32x4, wasm_i32x4_splat(1));
    v128_t overflow_u32x4 = wasm_i32x4_gt(e5m2_exp_i32x4, wasm_i32x4_splat(30)); // only ∞ and NaN have exp=31

    // Normal path: overflow → infinity (exp=31, mant=0)
    v128_t clamped_exp_i32x4 = wasm_i32x4_max(e5m2_exp_i32x4, wasm_i32x4_splat(1));
    clamped_exp_i32x4 = wasm_i32x4_min(clamped_exp_i32x4, wasm_i32x4_splat(31));
    v128_t normal_mant_u32x4 = wasm_i32x4_relaxed_laneselect(wasm_i32x4_splat(0), f32_mant_u32x4, overflow_u32x4);
    v128_t normal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 7),
                                       wasm_v128_or(wasm_i32x4_shl(clamped_exp_i32x4, 2), normal_mant_u32x4));

    // Subnormal path
    v128_t abs_f32x4 = wasm_v128_and(hub_vec.v128, wasm_i32x4_splat(0x7FFFFFFF));
    v128_t scaled_f32x4 = wasm_f32x4_mul((v128_t)abs_f32x4, wasm_f32x4_splat(65536.0f));
    v128_t sub_mant_i32x4 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(scaled_f32x4));
    v128_t promotes_u32x4 = wasm_i32x4_gt(sub_mant_i32x4, wasm_i32x4_splat(3));
    sub_mant_i32x4 = wasm_i32x4_min(sub_mant_i32x4, wasm_i32x4_splat(3));
    sub_mant_i32x4 = wasm_i32x4_max(sub_mant_i32x4, wasm_i32x4_splat(0));
    v128_t subnormal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 7), sub_mant_i32x4);
    v128_t first_normal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 7), wasm_i32x4_splat(0x04));
    subnormal_u32x4 = wasm_i32x4_relaxed_laneselect(first_normal_u32x4, subnormal_u32x4, promotes_u32x4);

    v128_t e5m2_u32x4 = wasm_i32x4_relaxed_laneselect(subnormal_u32x4, normal_u32x4, is_subnormal_u32x4);
    // NaNs overflowed to 0x7C above, and the low mantissa bit makes them the 0x7D NaN
    e5m2_u32x4 = wasm_v128_or(e5m2_u32x4, wasm_v128_and(wasm_f32x4_ne(bits_u32x4, bits_u32x4), wasm_i32x4_splat(0x7D)));

    v128_t packed_u16x8 = wasm_u16x8_narrow_i32x4(e5m2_u32x4, e5m2_u32x4);
    v128_t packed_u8x16 = wasm_u8x16_narrow_i16x8(packed_u16x8, packed_u16x8);
    nk_b32_vec_t result_vec;
    result_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(packed_u8x16, 0);
    return result_vec;
}

/** Convert f32x4 → 4x e2m3 via bit manipulation with RNE (WASM). */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_e2m3x4_v128relaxed_(nk_b128_vec_t hub_vec) {
    v128_t bits_u32x4 = hub_vec.v128;
    v128_t sign_u32x4 = wasm_u32x4_shr(bits_u32x4, 31);
    v128_t f32_exp_u32x4 = wasm_v128_and(wasm_u32x4_shr(bits_u32x4, 23), wasm_i32x4_splat(0xFF));

    v128_t significand_u32x4 = wasm_v128_or(wasm_v128_and(bits_u32x4, wasm_i32x4_splat(0x007FFFFF)),
                                            wasm_i32x4_splat(0x00800000));
    v128_t lsb_u32x4 = wasm_v128_and(wasm_u32x4_shr(significand_u32x4, 20), wasm_i32x4_splat(1));
    v128_t rounded_u32x4 = wasm_i32x4_add(significand_u32x4, wasm_i32x4_add(wasm_i32x4_splat(0x0007FFFF), lsb_u32x4));
    v128_t carry_u32x4 = wasm_u32x4_shr(rounded_u32x4, 24);
    v128_t f32_mant_u32x4 = wasm_v128_and(wasm_u32x4_shr(rounded_u32x4, 20), wasm_i32x4_splat(0x07));
    v128_t carry_mask_u32x4 = wasm_i32x4_eq(carry_u32x4, wasm_i32x4_splat(1));
    f32_mant_u32x4 = wasm_v128_andnot(f32_mant_u32x4, carry_mask_u32x4);
    v128_t e2m3_exp_i32x4 = wasm_i32x4_sub(wasm_i32x4_add(f32_exp_u32x4, carry_u32x4), wasm_i32x4_splat(126));

    v128_t is_subnormal_u32x4 = wasm_i32x4_lt(e2m3_exp_i32x4, wasm_i32x4_splat(1));
    v128_t overflow_u32x4 = wasm_i32x4_gt(e2m3_exp_i32x4, wasm_i32x4_splat(3));

    v128_t clamped_exp_i32x4 = wasm_i32x4_max(e2m3_exp_i32x4, wasm_i32x4_splat(1));
    clamped_exp_i32x4 = wasm_i32x4_min(clamped_exp_i32x4, wasm_i32x4_splat(3));
    v128_t normal_mant_u32x4 = wasm_i32x4_relaxed_laneselect(wasm_i32x4_splat(0x07), f32_mant_u32x4, overflow_u32x4);
    v128_t normal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 5),
                                       wasm_v128_or(wasm_i32x4_shl(clamped_exp_i32x4, 3), normal_mant_u32x4));

    v128_t abs_f32x4 = wasm_v128_and(hub_vec.v128, wasm_i32x4_splat(0x7FFFFFFF));
    v128_t scaled_f32x4 = wasm_f32x4_mul((v128_t)abs_f32x4, wasm_f32x4_splat(8.0f));
    v128_t sub_mant_i32x4 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(scaled_f32x4));
    v128_t promotes_u32x4 = wasm_i32x4_gt(sub_mant_i32x4, wasm_i32x4_splat(7));
    sub_mant_i32x4 = wasm_i32x4_min(sub_mant_i32x4, wasm_i32x4_splat(7));
    sub_mant_i32x4 = wasm_i32x4_max(sub_mant_i32x4, wasm_i32x4_splat(0));
    v128_t subnormal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 5), sub_mant_i32x4);
    v128_t first_normal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 5), wasm_i32x4_splat(0x08));
    subnormal_u32x4 = wasm_i32x4_relaxed_laneselect(first_normal_u32x4, subnormal_u32x4, promotes_u32x4);

    v128_t e2m3_u32x4 = wasm_i32x4_relaxed_laneselect(subnormal_u32x4, normal_u32x4, is_subnormal_u32x4);

    v128_t packed_u16x8 = wasm_u16x8_narrow_i32x4(e2m3_u32x4, e2m3_u32x4);
    v128_t packed_u8x16 = wasm_u8x16_narrow_i16x8(packed_u16x8, packed_u16x8);
    nk_b32_vec_t result_vec;
    result_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(packed_u8x16, 0);
    return result_vec;
}

/** Convert f32x4 → 4x e3m2 via bit manipulation with RNE (WASM). */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_e3m2x4_v128relaxed_(nk_b128_vec_t hub_vec) {
    v128_t bits_u32x4 = hub_vec.v128;
    v128_t sign_u32x4 = wasm_u32x4_shr(bits_u32x4, 31);
    v128_t f32_exp_u32x4 = wasm_v128_and(wasm_u32x4_shr(bits_u32x4, 23), wasm_i32x4_splat(0xFF));

    v128_t significand_u32x4 = wasm_v128_or(wasm_v128_and(bits_u32x4, wasm_i32x4_splat(0x007FFFFF)),
                                            wasm_i32x4_splat(0x00800000));
    v128_t lsb_u32x4 = wasm_v128_and(wasm_u32x4_shr(significand_u32x4, 21), wasm_i32x4_splat(1));
    v128_t rounded_u32x4 = wasm_i32x4_add(significand_u32x4, wasm_i32x4_add(wasm_i32x4_splat(0x000FFFFF), lsb_u32x4));
    v128_t carry_u32x4 = wasm_u32x4_shr(rounded_u32x4, 24);
    v128_t f32_mant_u32x4 = wasm_v128_and(wasm_u32x4_shr(rounded_u32x4, 21), wasm_i32x4_splat(0x03));
    v128_t carry_mask_u32x4 = wasm_i32x4_eq(carry_u32x4, wasm_i32x4_splat(1));
    f32_mant_u32x4 = wasm_v128_andnot(f32_mant_u32x4, carry_mask_u32x4);
    v128_t e3m2_exp_i32x4 = wasm_i32x4_sub(wasm_i32x4_add(f32_exp_u32x4, carry_u32x4), wasm_i32x4_splat(124));

    v128_t is_subnormal_u32x4 = wasm_i32x4_lt(e3m2_exp_i32x4, wasm_i32x4_splat(1));
    v128_t overflow_u32x4 = wasm_i32x4_gt(e3m2_exp_i32x4, wasm_i32x4_splat(7));

    v128_t clamped_exp_i32x4 = wasm_i32x4_max(e3m2_exp_i32x4, wasm_i32x4_splat(1));
    clamped_exp_i32x4 = wasm_i32x4_min(clamped_exp_i32x4, wasm_i32x4_splat(7));
    v128_t normal_mant_u32x4 = wasm_i32x4_relaxed_laneselect(wasm_i32x4_splat(0x03), f32_mant_u32x4, overflow_u32x4);
    v128_t normal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 5),
                                       wasm_v128_or(wasm_i32x4_shl(clamped_exp_i32x4, 2), normal_mant_u32x4));

    v128_t abs_f32x4 = wasm_v128_and(hub_vec.v128, wasm_i32x4_splat(0x7FFFFFFF));
    v128_t scaled_f32x4 = wasm_f32x4_mul((v128_t)abs_f32x4, wasm_f32x4_splat(16.0f));
    v128_t sub_mant_i32x4 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(scaled_f32x4));
    v128_t promotes_u32x4 = wasm_i32x4_gt(sub_mant_i32x4, wasm_i32x4_splat(3));
    sub_mant_i32x4 = wasm_i32x4_min(sub_mant_i32x4, wasm_i32x4_splat(3));
    sub_mant_i32x4 = wasm_i32x4_max(sub_mant_i32x4, wasm_i32x4_splat(0));
    v128_t subnormal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 5), sub_mant_i32x4);
    v128_t first_normal_u32x4 = wasm_v128_or(wasm_i32x4_shl(sign_u32x4, 5), wasm_i32x4_splat(0x04));
    subnormal_u32x4 = wasm_i32x4_relaxed_laneselect(first_normal_u32x4, subnormal_u32x4, promotes_u32x4);

    v128_t e3m2_u32x4 = wasm_i32x4_relaxed_laneselect(subnormal_u32x4, normal_u32x4, is_subnormal_u32x4);

    v128_t packed_u16x8 = wasm_u16x8_narrow_i32x4(e3m2_u32x4, e3m2_u32x4);
    v128_t packed_u8x16 = wasm_u8x16_narrow_i16x8(packed_u16x8, packed_u16x8);
    nk_b32_vec_t result_vec;
    result_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(packed_u8x16, 0);
    return result_vec;
}

/** Widens 16 E2M1 code bytes, element 0 in the low nibble, to 32 F32 in element order by swizzling
 *  their doubled values from a table, then restores the sign the table drops from negative zero. */
NUMKONG_INLINE void nk_e2m1x32_to_f32x32_v128relaxed_(v128_t codes_u8x16, v128_t *values_f32x4) {
    v128_t const lut_i8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    v128_t const low_u8x16 = wasm_v128_and(codes_u8x16, wasm_u8x16_splat(0x0F));
    v128_t const high_u8x16 = wasm_u8x16_shr(codes_u8x16, 4);
    v128_t nibbles_u8x16[2];
    nibbles_u8x16[0] = wasm_i8x16_shuffle(low_u8x16, high_u8x16, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7,
                                          23);
    nibbles_u8x16[1] = wasm_i8x16_shuffle(low_u8x16, high_u8x16, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30,
                                          15, 31);
    for (nk_size_t half = 0; half != 2; ++half) {
        v128_t const doubled_i8x16 = wasm_i8x16_relaxed_swizzle(lut_i8x16, nibbles_u8x16[half]);
        v128_t const negative_i8x16 = wasm_u8x16_gt(nibbles_u8x16[half], wasm_u8x16_splat(7));
        v128_t doubled_i16x8[2], negative_i16x8[2];
        doubled_i16x8[0] = wasm_i16x8_extend_low_i8x16(doubled_i8x16);
        doubled_i16x8[1] = wasm_i16x8_extend_high_i8x16(doubled_i8x16);
        negative_i16x8[0] = wasm_i16x8_extend_low_i8x16(negative_i8x16);
        negative_i16x8[1] = wasm_i16x8_extend_high_i8x16(negative_i8x16);
        for (nk_size_t quarter = 0; quarter != 2; ++quarter) {
            nk_size_t const quad = half * 4 + quarter * 2;
            v128_t const low_f32x4 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(doubled_i16x8[quarter]));
            v128_t const high_f32x4 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(doubled_i16x8[quarter]));
            v128_t const low_sign_u32x4 = wasm_i32x4_extend_low_i16x8(negative_i16x8[quarter]);
            v128_t const high_sign_u32x4 = wasm_i32x4_extend_high_i16x8(negative_i16x8[quarter]);
            values_f32x4[quad] = wasm_v128_or(wasm_f32x4_mul(low_f32x4, wasm_f32x4_splat(0.5f)),
                                              wasm_v128_and(low_sign_u32x4, wasm_u32x4_splat(0x80000000u)));
            values_f32x4[quad + 1] = wasm_v128_or(wasm_f32x4_mul(high_f32x4, wasm_f32x4_splat(0.5f)),
                                                  wasm_v128_and(high_sign_u32x4, wasm_u32x4_splat(0x80000000u)));
        }
    }
}

/** Narrows 32 F32 in eight registers to 16 E2M1 code bytes, element 0 in the low nibble, rounding
 *  to nearest even, saturating at ±6, NaN to ±6 with its sign. */
NUMKONG_INLINE v128_t nk_f32x32_to_e2m1x32_v128relaxed_(v128_t const *values_f32x4) {
    v128_t codes_u32x4[8];
    for (nk_size_t quad = 0; quad != 8; ++quad) {
        v128_t const magnitude_f32x4 = wasm_f32x4_abs(values_f32x4[quad]);
        // Midpoints at 0.25, 1.25, 2.5 and 5 round down to an even code, at 0.75, 1.75 and 3.5 up
        v128_t codes_i32x4 = wasm_i32x4_neg(wasm_f32x4_gt(magnitude_f32x4, wasm_f32x4_splat(0.25f)));
        codes_i32x4 = wasm_i32x4_sub(codes_i32x4, wasm_f32x4_ge(magnitude_f32x4, wasm_f32x4_splat(0.75f)));
        codes_i32x4 = wasm_i32x4_sub(codes_i32x4, wasm_f32x4_gt(magnitude_f32x4, wasm_f32x4_splat(1.25f)));
        codes_i32x4 = wasm_i32x4_sub(codes_i32x4, wasm_f32x4_ge(magnitude_f32x4, wasm_f32x4_splat(1.75f)));
        codes_i32x4 = wasm_i32x4_sub(codes_i32x4, wasm_f32x4_gt(magnitude_f32x4, wasm_f32x4_splat(2.5f)));
        codes_i32x4 = wasm_i32x4_sub(codes_i32x4, wasm_f32x4_ge(magnitude_f32x4, wasm_f32x4_splat(3.5f)));
        codes_i32x4 = wasm_i32x4_sub(codes_i32x4, wasm_f32x4_gt(magnitude_f32x4, wasm_f32x4_splat(5.0f)));
        v128_t const is_nan_u32x4 = wasm_f32x4_ne(values_f32x4[quad], values_f32x4[quad]);
        codes_i32x4 = wasm_i32x4_relaxed_laneselect(wasm_i32x4_splat(7), codes_i32x4, is_nan_u32x4);
        codes_u32x4[quad] = wasm_v128_or(codes_i32x4, wasm_i32x4_shl(wasm_u32x4_shr(values_f32x4[quad], 31), 3));
    }
    v128_t const first_u8x16 = wasm_u8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(codes_u32x4[0], codes_u32x4[1]),
                                                       wasm_i16x8_narrow_i32x4(codes_u32x4[2], codes_u32x4[3]));
    v128_t const second_u8x16 = wasm_u8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(codes_u32x4[4], codes_u32x4[5]),
                                                        wasm_i16x8_narrow_i32x4(codes_u32x4[6], codes_u32x4[7]));
    v128_t const even_u8x16 = wasm_i8x16_shuffle(first_u8x16, second_u8x16, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22,
                                                 24, 26, 28, 30);
    v128_t const odd_u8x16 = wasm_i8x16_shuffle(first_u8x16, second_u8x16, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23,
                                                25, 27, 29, 31);
    return wasm_v128_or(even_u8x16, wasm_i8x16_shl(odd_u8x16, 4));
}

/** The largest magnitude among @p block_count values, at most 32, a NaN if any is one. */
NUMKONG_INLINE nk_f32_t nk_block_amax_f32_v128relaxed_(nk_f32_t const *block, nk_size_t block_count) {
    v128_t amax_f32x4 = wasm_f32x4_splat(0.0f);
    nk_b128_vec_t quad_vec;
    for (nk_size_t index = 0; index < block_count; index += 4) {
        nk_partial_load_b8x16_v128_(block + index, &quad_vec,
                                    (block_count - index < 4 ? block_count - index : 4) * sizeof(nk_f32_t));
        amax_f32x4 = wasm_f32x4_max(amax_f32x4, wasm_f32x4_abs(quad_vec.v128));
    }
    amax_f32x4 = wasm_f32x4_max(amax_f32x4, wasm_i32x4_shuffle(amax_f32x4, amax_f32x4, 2, 3, 0, 1));
    amax_f32x4 = wasm_f32x4_max(amax_f32x4, wasm_i32x4_shuffle(amax_f32x4, amax_f32x4, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(amax_f32x4, 0);
}

/** Picks the UE8M0 @p scale of one MX block of @p count values from their amax and @p element_max,
 *  and returns the reciprocal of that scale, zero for a zero or NaN scale. */
NUMKONG_INLINE nk_f32_t nk_f32_block_to_ue8m0_v128relaxed_(nk_f32_t const *values, nk_size_t count,
                                                           nk_f32_t element_max, nk_u8_t *scale) {
    nk_f32_t effective_scale;
    *scale = nk_f32_block_amax_to_ue8m0_serial_(nk_block_amax_f32_v128relaxed_(values, count), element_max);
    nk_ue8m0_to_f32_serial_(scale, &effective_scale);
    return effective_scale > 0 ? 1.0f / effective_scale : 0.0f;
}

/** Multiplies @p values_f32x4 by @p multiplier and clamps finite lanes to @p limit in magnitude,
 *  while NaN and infinities stay. */
NUMKONG_INLINE v128_t nk_f32x4_saturate_v128relaxed_(v128_t values_f32x4, nk_f32_t multiplier, nk_f32_t limit) {
    v128_t const scaled_f32x4 = wasm_f32x4_mul(values_f32x4, wasm_f32x4_splat(multiplier));
    // NaN propagates through min and max
    v128_t const clamped_f32x4 = wasm_f32x4_max(wasm_f32x4_splat(-limit),
                                                wasm_f32x4_min(wasm_f32x4_splat(limit), scaled_f32x4));
    v128_t const infinite_u32x4 = wasm_i32x4_eq(wasm_f32x4_abs(scaled_f32x4), wasm_i32x4_splat(0x7F800000));
    return wasm_i32x4_relaxed_laneselect(scaled_f32x4, clamped_f32x4, infinite_u32x4);
}

/** Decodes @p count E2M1 values, at most 32 and a whole number of @p pairs, into @p values times
 *  @p multiplier. */
NUMKONG_INLINE void nk_e2m1x2_to_f32_scaled_v128relaxed_(nk_e2m1x2_t const *pairs, nk_size_t count, nk_f32_t multiplier,
                                                         nk_f32_t *values) {
    nk_b128_vec_t codes_vec, quad_vec;
    v128_t values_f32x4[8];
    nk_partial_load_b8x16_v128_(pairs, &codes_vec, count / 2);
    nk_e2m1x32_to_f32x32_v128relaxed_(codes_vec.v128, values_f32x4);
    for (nk_size_t index = 0; index < count; index += 4) {
        quad_vec.v128 = wasm_f32x4_mul(values_f32x4[index / 4], wasm_f32x4_splat(multiplier));
        nk_partial_store_b8x16_v128_(&quad_vec, values + index,
                                     (count - index < 4 ? count - index : 4) * sizeof(nk_f32_t));
    }
}

/** Encodes @p count @p values, at most 32 and a whole number of pairs, times @p multiplier as E2M1
 *  @p pairs. */
NUMKONG_INLINE void nk_f32_to_e2m1x2_scaled_v128relaxed_(nk_f32_t const *values, nk_size_t count, nk_f32_t multiplier,
                                                         nk_e2m1x2_t *pairs) {
    nk_b128_vec_t quad_vec, codes_vec;
    v128_t values_f32x4[8];
    for (nk_size_t index = 0; index != 32; index += 4) {
        nk_size_t const remaining = index < count ? count - index : 0;
        nk_partial_load_b8x16_v128_(values + index, &quad_vec, (remaining < 4 ? remaining : 4) * sizeof(nk_f32_t));
        values_f32x4[index / 4] = wasm_f32x4_mul(quad_vec.v128, wasm_f32x4_splat(multiplier));
    }
    codes_vec.v128 = nk_f32x32_to_e2m1x32_v128relaxed_(values_f32x4);
    nk_partial_store_b8x16_v128_(&codes_vec, pairs, count / 2);
}

NUMKONG_INLINE void nk_nvfp4_codes_to_f32_v128relaxed_(void const *codes, nk_u8_t const *scales, nk_f32_t tensor_scale,
                                                       nk_size_t start, nk_size_t valid, nk_f32_t *values) {
    nk_e2m1x2_t const *pairs = (nk_e2m1x2_t const *)codes + start / 2;
    scales += start / 16;
    for (nk_size_t block = 0; block < valid; block += 16) {
        nk_f32_t multiplier;
        nk_ue4m3_to_f32_serial_(scales + block / 16, &multiplier);
        nk_e2m1x2_to_f32_scaled_v128relaxed_(pairs + block / 2, valid - block < 16 ? valid - block : 16,
                                             multiplier * tensor_scale, values + block);
    }
}

NUMKONG_INLINE void nk_f32_to_nvfp4_codes_v128relaxed_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                       void *codes, nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_e2m1x2_t *pairs = (nk_e2m1x2_t *)codes + start / 2;
    scales += start / 16;
    for (nk_size_t block = 0; block < valid; block += 16) {
        nk_size_t const block_count = valid - block < 16 ? valid - block : 16;
        nk_f32_t const target = nk_block_amax_f32_v128relaxed_(values + block, block_count) / 6.0f /
                                (tensor_scale != 0.0f ? tensor_scale : 1.0f);
        nk_f32_t effective_scale;
        nk_f32_to_ue4m3_serial_(&target, scales + block / 16);
        nk_ue4m3_to_f32_serial_(scales + block / 16, &effective_scale);
        effective_scale *= tensor_scale;
        nk_f32_to_e2m1x2_scaled_v128relaxed_(values + block, block_count,
                                             effective_scale > 0 ? 1.0f / effective_scale : 0.0f, pairs + block / 2);
    }
}

NUMKONG_INLINE void nk_mxfp4_codes_to_f32_v128relaxed_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                       nk_size_t valid, nk_f32_t *values) {
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    nk_e2m1x2_to_f32_scaled_v128relaxed_((nk_e2m1x2_t const *)codes + start / 2, valid, multiplier, values);
}

NUMKONG_INLINE void nk_f32_to_mxfp4_codes_v128relaxed_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                       void *codes, nk_u8_t *scales) {
    nk_f32_to_e2m1x2_scaled_v128relaxed_(values, valid,
                                         nk_f32_block_to_ue8m0_v128relaxed_(values, valid, 6.0f, scales + start / 32),
                                         (nk_e2m1x2_t *)codes + start / 2);
}

NUMKONG_INLINE void nk_mxfp6e2m3_codes_to_f32_v128relaxed_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                           nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    nk_b128_vec_t codes_vec, values_vec;
    nk_b32_vec_t quad_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(elements + index, &codes_vec, lanes);
        quad_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(codes_vec.v128, 0);
        values_vec.v128 = wasm_f32x4_mul(nk_e2m3x4_to_f32x4_v128_(quad_vec).v128, wasm_f32x4_splat(multiplier));
        nk_partial_store_b8x16_v128_(&values_vec, values + index, lanes * sizeof(nk_f32_t));
    }
}

NUMKONG_INLINE void nk_f32_to_mxfp6e2m3_codes_v128relaxed_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                           void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_v128relaxed_(values, valid, 7.5f, scales + start / 32);
    nk_b128_vec_t values_vec, codes_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(values + index, &values_vec, lanes * sizeof(nk_f32_t));
        values_vec.v128 = nk_f32x4_saturate_v128relaxed_(values_vec.v128, multiplier, 7.5f);
        codes_vec.v128 = wasm_i32x4_splat((nk_i32_t)nk_f32x4_to_e2m3x4_v128relaxed_(values_vec).u32);
        nk_partial_store_b8x16_v128_(&codes_vec, elements + index, lanes);
    }
}

NUMKONG_INLINE void nk_mxfp6e3m2_codes_to_f32_v128relaxed_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                           nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    nk_b128_vec_t codes_vec, values_vec;
    nk_b32_vec_t quad_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(elements + index, &codes_vec, lanes);
        quad_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(codes_vec.v128, 0);
        values_vec.v128 = wasm_f32x4_mul(nk_e3m2x4_to_f32x4_v128_(quad_vec).v128, wasm_f32x4_splat(multiplier));
        nk_partial_store_b8x16_v128_(&values_vec, values + index, lanes * sizeof(nk_f32_t));
    }
}

NUMKONG_INLINE void nk_f32_to_mxfp6e3m2_codes_v128relaxed_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                           void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_v128relaxed_(values, valid, 28.0f, scales + start / 32);
    nk_b128_vec_t values_vec, codes_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(values + index, &values_vec, lanes * sizeof(nk_f32_t));
        values_vec.v128 = nk_f32x4_saturate_v128relaxed_(values_vec.v128, multiplier, 28.0f);
        codes_vec.v128 = wasm_i32x4_splat((nk_i32_t)nk_f32x4_to_e3m2x4_v128relaxed_(values_vec).u32);
        nk_partial_store_b8x16_v128_(&codes_vec, elements + index, lanes);
    }
}

NUMKONG_INLINE void nk_mxfp8e4m3_codes_to_f32_v128relaxed_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                           nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    nk_b128_vec_t codes_vec, values_vec;
    nk_b32_vec_t quad_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(elements + index, &codes_vec, lanes);
        quad_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(codes_vec.v128, 0);
        values_vec.v128 = wasm_f32x4_mul(nk_e4m3x4_to_f32x4_v128relaxed_(quad_vec).v128, wasm_f32x4_splat(multiplier));
        nk_partial_store_b8x16_v128_(&values_vec, values + index, lanes * sizeof(nk_f32_t));
    }
}

NUMKONG_INLINE void nk_f32_to_mxfp8e4m3_codes_v128relaxed_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                           void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_v128relaxed_(values, valid, 448.0f, scales + start / 32);
    nk_b128_vec_t values_vec, codes_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(values + index, &values_vec, lanes * sizeof(nk_f32_t));
        values_vec.v128 = nk_f32x4_saturate_v128relaxed_(values_vec.v128, multiplier, 448.0f);
        codes_vec.v128 = wasm_i32x4_splat((nk_i32_t)nk_f32x4_to_e4m3x4_v128relaxed_(values_vec).u32);
        nk_partial_store_b8x16_v128_(&codes_vec, elements + index, lanes);
    }
}

NUMKONG_INLINE void nk_mxfp8e5m2_codes_to_f32_v128relaxed_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                           nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    nk_b128_vec_t codes_vec, values_vec;
    nk_b32_vec_t quad_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(elements + index, &codes_vec, lanes);
        quad_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(codes_vec.v128, 0);
        values_vec.v128 = wasm_f32x4_mul(nk_e5m2x4_to_f32x4_v128_(quad_vec).v128, wasm_f32x4_splat(multiplier));
        nk_partial_store_b8x16_v128_(&values_vec, values + index, lanes * sizeof(nk_f32_t));
    }
}

NUMKONG_INLINE void nk_f32_to_mxfp8e5m2_codes_v128relaxed_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                           void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_v128relaxed_(values, valid, 57344.0f, scales + start / 32);
    nk_b128_vec_t values_vec, codes_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(values + index, &values_vec, lanes * sizeof(nk_f32_t));
        values_vec.v128 = nk_f32x4_saturate_v128relaxed_(values_vec.v128, multiplier, 57344.0f);
        codes_vec.v128 = wasm_i32x4_splat((nk_i32_t)nk_f32x4_to_e5m2x4_v128relaxed_(values_vec).u32);
        nk_partial_store_b8x16_v128_(&codes_vec, elements + index, lanes);
    }
}

NUMKONG_INLINE void nk_mxint8_codes_to_f32_v128relaxed_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                        nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    nk_b128_vec_t codes_vec, values_vec;
    nk_b32_vec_t quad_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(elements + index, &codes_vec, lanes);
        quad_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(codes_vec.v128, 0);
        values_vec.v128 = wasm_f32x4_mul(nk_i8x4_to_f32x4_v128_(quad_vec).v128, wasm_f32x4_splat(multiplier));
        nk_partial_store_b8x16_v128_(&values_vec, values + index, lanes * sizeof(nk_f32_t));
    }
}

NUMKONG_INLINE void nk_f32_to_mxint8_codes_v128relaxed_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                        void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_v128relaxed_(values, valid, 127.0f, scales + start / 32);
    nk_b128_vec_t values_vec, codes_vec;
    for (nk_size_t index = 0; index < valid; index += 4) {
        nk_size_t const lanes = valid - index < 4 ? valid - index : 4;
        nk_partial_load_b8x16_v128_(values + index, &values_vec, lanes * sizeof(nk_f32_t));
        values_vec.v128 = nk_f32x4_saturate_v128relaxed_(values_vec.v128, multiplier, 127.0f);
        codes_vec.v128 = wasm_i32x4_splat((nk_i32_t)nk_f32x4_to_i8x4_v128_(values_vec).u32);
        nk_partial_store_b8x16_v128_(&codes_vec, elements + index, lanes);
    }
}

#if NUMKONG_TARGET_V128RELAXED
NUMKONG_API void nk_nvfp4_to_f32x16_v128relaxed(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest) {
    nk_nvfp4_codes_to_f32_v128relaxed_(src->elements_, &src->scale_, tensor_scale, 0, 16, dest);
}

NUMKONG_API void nk_f32x16_to_nvfp4_v128relaxed(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest) {
    nk_f32_to_nvfp4_codes_v128relaxed_(src, 0, 16, dest->elements_, &dest->scale_, tensor_scale);
}

NUMKONG_API void nk_mxfp4_to_f32x32_v128relaxed(nk_mxfp4_t const *src, nk_f32_t *dest) {
    nk_mxfp4_codes_to_f32_v128relaxed_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp4_v128relaxed(nk_f32_t const *src, nk_mxfp4_t *dest) {
    nk_f32_to_mxfp4_codes_v128relaxed_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp6e2m3_to_f32x32_v128relaxed(nk_mxfp6e2m3_t const *src, nk_f32_t *dest) {
    nk_mxfp6e2m3_codes_to_f32_v128relaxed_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e2m3_v128relaxed(nk_f32_t const *src, nk_mxfp6e2m3_t *dest) {
    nk_f32_to_mxfp6e2m3_codes_v128relaxed_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp6e3m2_to_f32x32_v128relaxed(nk_mxfp6e3m2_t const *src, nk_f32_t *dest) {
    nk_mxfp6e3m2_codes_to_f32_v128relaxed_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e3m2_v128relaxed(nk_f32_t const *src, nk_mxfp6e3m2_t *dest) {
    nk_f32_to_mxfp6e3m2_codes_v128relaxed_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp8e4m3_to_f32x32_v128relaxed(nk_mxfp8e4m3_t const *src, nk_f32_t *dest) {
    nk_mxfp8e4m3_codes_to_f32_v128relaxed_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e4m3_v128relaxed(nk_f32_t const *src, nk_mxfp8e4m3_t *dest) {
    nk_f32_to_mxfp8e4m3_codes_v128relaxed_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp8e5m2_to_f32x32_v128relaxed(nk_mxfp8e5m2_t const *src, nk_f32_t *dest) {
    nk_mxfp8e5m2_codes_to_f32_v128relaxed_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e5m2_v128relaxed(nk_f32_t const *src, nk_mxfp8e5m2_t *dest) {
    nk_f32_to_mxfp8e5m2_codes_v128relaxed_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxint8_to_f32x32_v128relaxed(nk_mxint8_t const *src, nk_f32_t *dest) {
    nk_mxint8_codes_to_f32_v128relaxed_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxint8_v128relaxed(nk_f32_t const *src, nk_mxint8_t *dest) {
    nk_f32_to_mxint8_codes_v128relaxed_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API nk_status_t nk_cast_v128relaxed(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                            nk_size_t count, nk_stream_t stream) {
    if (stream) return nk_device_memory_mismatch_k;
    int const block_scaled = nk_dtype_is_block_scaled(from_dtype) || nk_dtype_is_block_scaled(to_dtype);
    nk_cast_operand_t const source = nk_cast_operand_serial_(from_dtype, from),
                            target = nk_cast_operand_serial_(to_dtype, to);
    nk_f32_t const from_tensor_scale = source.tensor_scale != NUMKONG_NULL ? *source.tensor_scale : 1.0f;
    nk_f32_t to_tensor_scale = target.tensor_scale != NUMKONG_NULL ? *target.tensor_scale : 1.0f;
    nk_f32_t values[32], tensor_amax = 0.0f;
    // Plain dtypes skip to the F32 hub; a zero NVFP4 tensor scale is derived first, as serial does
    for (int measuring = block_scaled ? to_tensor_scale == 0.0f : -1; measuring >= 0; --measuring) {
        for (nk_size_t start = 0; start < count; start += 32) {
            nk_size_t const valid = count - start < 32 ? count - start : 32;
            switch (from_dtype) {
            case nk_nvfp4_k:
                nk_nvfp4_codes_to_f32_v128relaxed_(source.codes, source.scales, from_tensor_scale, start, valid,
                                                   values);
                break;
            case nk_mxfp4_k:
                nk_mxfp4_codes_to_f32_v128relaxed_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp6e2m3_k:
                nk_mxfp6e2m3_codes_to_f32_v128relaxed_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp6e3m2_k:
                nk_mxfp6e3m2_codes_to_f32_v128relaxed_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e4m3_k:
                nk_mxfp8e4m3_codes_to_f32_v128relaxed_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e5m2_k:
                nk_mxfp8e5m2_codes_to_f32_v128relaxed_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxint8_k:
                nk_mxint8_codes_to_f32_v128relaxed_(source.codes, source.scales, start, valid, values);
                break;
            default:
                nk_cast_elementwise_serial_(
                    (nk_u8_t const *)from + start * nk_dtype_bits(from_dtype) / NUMKONG_BITS_PER_BYTE, from_dtype,
                    valid, values, nk_f32_k);
                break;
            }
            if (measuring) {
                tensor_amax = nk_tensor_amax_f32_serial_(values, valid, tensor_amax);
                continue;
            }
            switch (to_dtype) {
            case nk_nvfp4_k:
                nk_f32_to_nvfp4_codes_v128relaxed_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp4_k:
                nk_f32_to_mxfp4_codes_v128relaxed_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp6e2m3_k:
                nk_f32_to_mxfp6e2m3_codes_v128relaxed_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp6e3m2_k:
                nk_f32_to_mxfp6e3m2_codes_v128relaxed_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp8e4m3_k:
                nk_f32_to_mxfp8e4m3_codes_v128relaxed_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp8e5m2_k:
                nk_f32_to_mxfp8e5m2_codes_v128relaxed_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxint8_k:
                nk_f32_to_mxint8_codes_v128relaxed_(values, start, valid, target.codes, target.scales);
                break;
            default:
                nk_cast_elementwise_serial_(values, nk_f32_k, valid,
                                            (nk_u8_t *)to + start * nk_dtype_bits(to_dtype) / NUMKONG_BITS_PER_BYTE,
                                            to_dtype);
                break;
            }
        }
        if (measuring) to_tensor_scale = *target.tensor_scale = tensor_amax > 0 ? tensor_amax / (6.0f * 448.0f) : 1.0f;
    }
    if (block_scaled) return nk_success_k;
    // Same-type fast path
    if (from_dtype == to_dtype) {
        nk_size_t size_bits = nk_dtype_bits(from_dtype);
        nk_size_t size_bytes = count * size_bits / 8;
        nk_u8_t const *from_bytes = (nk_u8_t const *)from;
        nk_u8_t *to_bytes = (nk_u8_t *)to;
        nk_size_t offset = 0;
        for (; offset + 16 <= size_bytes; offset += 16)
            wasm_v128_store(to_bytes + offset, wasm_v128_load(from_bytes + offset));
        if (offset + 8 <= size_bytes) {
            wasm_v128_store64_lane(to_bytes + offset, wasm_v128_load64_zero(from_bytes + offset), 0);
            offset += 8;
        }
        if (offset + 4 <= size_bytes) {
            wasm_v128_store32_lane(to_bytes + offset, wasm_v128_load32_zero(from_bytes + offset), 0);
            offset += 4;
        }
        if (offset + 2 <= size_bytes) {
            wasm_v128_store16_lane(to_bytes + offset, wasm_v128_load16_splat(from_bytes + offset), 0);
            offset += 2;
        }
        if (offset < size_bytes)
            wasm_v128_store8_lane(to_bytes + offset, wasm_v128_load8_splat(from_bytes + offset), 0);
        return nk_success_k;
    }

    // Validate supported types
    int from_ok = (from_dtype == nk_f32_k || from_dtype == nk_f16_k || from_dtype == nk_bf16_k ||
                   from_dtype == nk_e4m3_k || from_dtype == nk_e5m2_k || from_dtype == nk_e2m3_k ||
                   from_dtype == nk_e3m2_k || from_dtype == nk_i8_k || from_dtype == nk_u8_k);
    int to_ok = (to_dtype == nk_f32_k || to_dtype == nk_f16_k || to_dtype == nk_bf16_k || to_dtype == nk_e4m3_k ||
                 to_dtype == nk_e5m2_k || to_dtype == nk_e2m3_k || to_dtype == nk_e3m2_k || to_dtype == nk_i8_k ||
                 to_dtype == nk_u8_k);

    if (!from_ok || !to_ok) {
        nk_cast_elementwise_serial_(from, from_dtype, count, to, to_dtype);
        return nk_success_k;
    }

    // F32 hub: 4 elements per iteration
    nk_size_t batches = count / 4;
    nk_size_t tail = count % 4;
    nk_size_t from_step = nk_size_divide_round_up_(4 * nk_dtype_bits(from_dtype), NUMKONG_BITS_PER_BYTE);
    nk_size_t to_step = nk_size_divide_round_up_(4 * nk_dtype_bits(to_dtype), NUMKONG_BITS_PER_BYTE);
    nk_u8_t const *from_ptr = (nk_u8_t const *)from;
    nk_u8_t *to_ptr = (nk_u8_t *)to;

    for (nk_size_t i = 0; i < batches; ++i, from_ptr += from_step, to_ptr += to_step) {
        nk_b128_vec_t hub_vec;

        // Upcast to f32x4 hub using size-appropriate loads
        if (from_step == 16) { hub_vec.v128 = wasm_v128_load(from_ptr); }
        else if (from_step == 8) {
            nk_b64_vec_t from_b64_vec;
            from_b64_vec.u64 = (nk_u64_t)wasm_i64x2_extract_lane(wasm_v128_load64_zero(from_ptr), 0);
            switch (from_dtype) {
            case nk_f16_k: hub_vec = nk_f16x4_to_f32x4_v128relaxed_(from_b64_vec); break;
            case nk_bf16_k: hub_vec = nk_bf16x4_to_f32x4_v128_(from_b64_vec); break;
            default: break;
            }
        }
        else if (from_step == 4) {
            nk_b32_vec_t from_b32_vec;
            from_b32_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(wasm_v128_load32_zero(from_ptr), 0);
            switch (from_dtype) {
            case nk_e4m3_k: hub_vec = nk_e4m3x4_to_f32x4_v128relaxed_(from_b32_vec); break;
            case nk_e5m2_k: hub_vec = nk_e5m2x4_to_f32x4_v128_(from_b32_vec); break;
            case nk_e2m3_k: hub_vec = nk_e2m3x4_to_f32x4_v128_(from_b32_vec); break;
            case nk_e3m2_k: hub_vec = nk_e3m2x4_to_f32x4_v128_(from_b32_vec); break;
            case nk_i8_k: hub_vec = nk_i8x4_to_f32x4_v128_(from_b32_vec); break;
            case nk_u8_k: hub_vec = nk_u8x4_to_f32x4_v128_(from_b32_vec); break;
            default: break;
            }
        }
        else hub_vec.v128 = wasm_f32x4_splat(0);

        // Downcast from f32x4 hub and store using half-register stores
        switch (to_dtype) {
        case nk_f32_k: wasm_v128_store(to_ptr, hub_vec.v128); break;
        case nk_f16_k: *(nk_u64_t *)to_ptr = nk_f32x4_to_f16x4_v128relaxed_(hub_vec).u64; break;
        case nk_bf16_k: *(nk_u64_t *)to_ptr = nk_f32x4_to_bf16x4_v128_(hub_vec).u64; break;
        case nk_e4m3_k: *(nk_u32_t *)to_ptr = nk_f32x4_to_e4m3x4_v128relaxed_(hub_vec).u32; break;
        case nk_e5m2_k: *(nk_u32_t *)to_ptr = nk_f32x4_to_e5m2x4_v128relaxed_(hub_vec).u32; break;
        case nk_e2m3_k: *(nk_u32_t *)to_ptr = nk_f32x4_to_e2m3x4_v128relaxed_(hub_vec).u32; break;
        case nk_e3m2_k: *(nk_u32_t *)to_ptr = nk_f32x4_to_e3m2x4_v128relaxed_(hub_vec).u32; break;
        case nk_i8_k: *(nk_u32_t *)to_ptr = nk_f32x4_to_i8x4_v128_(hub_vec).u32; break;
        case nk_u8_k: *(nk_u32_t *)to_ptr = nk_f32x4_to_u8x4_v128_(hub_vec).u32; break;
        default: break;
        }
    }

    // Handle tail elements with serial fallback
    if (tail) nk_cast_elementwise_serial_(from_ptr, from_dtype, tail, to_ptr, to_dtype);
    return nk_success_k;
}

#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_CAST_V128RELAXED_H
