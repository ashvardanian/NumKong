/**
 *  @file include/numkong/cast/v128.h
 *  @author Ash Vardanian
 *  @date September 12, 2026
 *  @brief SIMD-accelerated Type Conversions for WASM.
 */

#ifndef NUMKONG_CAST_V128_H
#define NUMKONG_CAST_V128_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128_

#include "numkong/types.h" // `nk_b128_vec_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif

/** Native WASM SIMD 128-bit load. */
NUMKONG_INLINE void nk_load_b128_v128_(void const *src, nk_b128_vec_t *dst) { dst->v128 = wasm_v128_load(src); }

/** Native WASM SIMD 256-bit load using two v128 loads. */
NUMKONG_INLINE void nk_load_b256_v128_(void const *src, nk_b256_vec_t *dst) {
    dst->v128s[0] = wasm_v128_load(src);
    dst->v128s[1] = wasm_v128_load((char const *)src + 16);
}

/** Native WASM SIMD 128-bit store. */
NUMKONG_INLINE void nk_store_b128_v128_(nk_b128_vec_t const *src, void *dst) { wasm_v128_store(dst, src->v128); }

/** Native WASM SIMD 256-bit store using two v128 stores. */
NUMKONG_INLINE void nk_store_b256_v128_(nk_b256_vec_t const *src, void *dst) {
    wasm_v128_store(dst, src->v128s[0]);
    wasm_v128_store((char *)dst + 16, src->v128s[1]);
}

/** Loads @p count of at most 16 bytes, zeros past them: a first and a last lane load of equal
 *  width, overlapping, the last shifted past the bytes the first already holds. */
NUMKONG_INLINE void nk_partial_load_b8x16_v128_(void const *source, nk_b128_vec_t *destination, nk_size_t count) {
    nk_byte_t const *bytes = (nk_byte_t const *)source;
    v128_t const zero_u8x16 = wasm_i64x2_const(0, 0);
    if (count == 16) destination->v128 = wasm_v128_load(bytes);
    else if (count > 8)
        destination->v128 = wasm_i64x2_shuffle(
            wasm_v128_load64_zero(bytes), wasm_u64x2_shr(wasm_v128_load64_zero(bytes + count - 8), 8 * (16 - count)), 0,
            2);
    else if (count > 4)
        destination->v128 = wasm_v128_or(wasm_v128_load32_zero(bytes),
                                         wasm_i64x2_shl(wasm_v128_load32_zero(bytes + count - 4), 8 * (count - 4)));
    else if (count > 1)
        destination->v128 = wasm_v128_or(
            wasm_v128_load16_lane(bytes, zero_u8x16, 0),
            wasm_i64x2_shl(wasm_v128_load16_lane(bytes + count - 2, zero_u8x16, 0), 8 * (count - 2)));
    else destination->v128 = count ? wasm_v128_load8_lane(bytes, zero_u8x16, 0) : zero_u8x16;
}

/** Stores @p count of at most 16 bytes, a lane store per bit of @p count, shifting each out. */
NUMKONG_INLINE void nk_partial_store_b8x16_v128_(nk_b128_vec_t const *source, void *destination, nk_size_t count) {
    nk_byte_t *bytes = (nk_byte_t *)destination;
    v128_t value_u8x16 = source->v128;
    if (count & 16) wasm_v128_store(bytes, value_u8x16);
    if (count & 8) {
        wasm_v128_store64_lane(bytes, value_u8x16, 0);
        value_u8x16 = wasm_i64x2_shuffle(value_u8x16, value_u8x16, 1, 1), bytes += 8;
    }
    if (count & 4) {
        wasm_v128_store32_lane(bytes, value_u8x16, 0);
        value_u8x16 = wasm_u64x2_shr(value_u8x16, 32), bytes += 4;
    }
    if (count & 2) {
        wasm_v128_store16_lane(bytes, value_u8x16, 0);
        value_u8x16 = wasm_u64x2_shr(value_u8x16, 16), bytes += 2;
    }
    if (count & 1) wasm_v128_store8_lane(bytes, value_u8x16, 0);
}

/** Stores @p count of at most 8 16-bit values. */
NUMKONG_INLINE void nk_partial_store_b16x8_v128_(nk_b128_vec_t const *source, void *destination, nk_size_t count) {
    nk_partial_store_b8x16_v128_(source, destination, count * sizeof(nk_u16_t));
}

/** Stores @p count of at most 16 16-bit values: the low half whole past 8, then a partial half. */
NUMKONG_INLINE void nk_partial_store_b16x16_v128_(nk_b256_vec_t const *source, void *destination, nk_size_t count) {
    nk_u16_t *values = (nk_u16_t *)destination;
    nk_b128_vec_t half_vec;
    half_vec.v128 = source->v128s[0];
    if (count > 8) {
        wasm_v128_store(values, half_vec.v128);
        half_vec.v128 = source->v128s[1], values += 8, count -= 8;
    }
    nk_partial_store_b16x8_v128_(&half_vec, values, count);
}

/** BF16 is the upper 16 bits of F32, so zero-extend to u32 and shift left by 16. */
NUMKONG_INLINE nk_b128_vec_t nk_bf16x4_to_f32x4_v128_(nk_b64_vec_t bf16_vec) {
    v128_t bf16_i64x2 = wasm_i64x2_splat(bf16_vec.u64);
    v128_t bf16_low_u32x4 = wasm_u32x4_extend_low_u16x8(bf16_i64x2);
    nk_b128_vec_t result;
    result.v128 = wasm_i32x4_shl(bf16_low_u32x4, 16);
    return result;
}

/** F16 → F32 via Giesen's magic multiply (× 2^112). Shift the 15-bit magnitude left by 13, multiply
 *  by 2^112 to rebias, normalizing subnormals too. Exponent 31 lands at 143 and an OR of the F32
 *  exponent field turns it into infinity or NaN, keeping the payload. */
NUMKONG_INLINE nk_b128_vec_t nk_f16x4_to_f32x4_v128_(nk_b64_vec_t f16_vec) {
    v128_t raw_u32x4 = wasm_u32x4_extend_low_u16x8(wasm_i64x2_splat(f16_vec.u64));
    v128_t sign_u32x4 = wasm_i32x4_shl(wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x8000)), 16);
    v128_t shifted_u32x4 = wasm_i32x4_shl(wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x7FFF)), 13);
    v128_t rebiased_f32x4 = wasm_f32x4_mul((v128_t)shifted_u32x4, (v128_t)wasm_i32x4_splat(0x77800000)); // 2^112
    v128_t is_infnan_u32x4 = wasm_u32x4_ge(shifted_u32x4, wasm_i32x4_splat(0x0F800000));
    v128_t result_u32x4 = wasm_v128_or(rebiased_f32x4, wasm_v128_and(is_infnan_u32x4, wasm_i32x4_splat(0x7F800000)));
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_v128_or(result_u32x4, sign_u32x4);
    return result_vec;
}

/** E5M2 → F32 via Giesen's magic multiply (× 2^112). Same exponent encoding as F16 (5-bit,
 *  bias=15). Shift 7-bit magnitude left by 21, multiply by 2^112 to rebias. Inf and NaN get fixed
 *  up for exp = 31, where the unsigned magnitude exceeds 123. */
NUMKONG_INLINE nk_b128_vec_t nk_e5m2x4_to_f32x4_v128_(nk_b32_vec_t e5m2_vec) {
    v128_t raw_u32x4 = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_i32x4_splat(e5m2_vec.u32)));
    v128_t sign_u32x4 = wasm_i32x4_shl(wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x80)), 24);
    v128_t nonsign_u32x4 = wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x7F));
    v128_t is_nan_u32x4 = wasm_u32x4_gt(nonsign_u32x4, wasm_i32x4_splat(0x7C));
    nonsign_u32x4 = wasm_v128_bitselect(wasm_i32x4_splat(0x7E), nonsign_u32x4, is_nan_u32x4);
    v128_t shifted_u32x4 = wasm_i32x4_shl(nonsign_u32x4, 21);
    v128_t rebiased_f32x4 = wasm_f32x4_mul((v128_t)shifted_u32x4, (v128_t)wasm_i32x4_splat(0x77800000)); // 2^112
    v128_t is_infnan_u32x4 = wasm_u32x4_gt(nonsign_u32x4, wasm_i32x4_splat(123));
    v128_t result_u32x4 = wasm_v128_or(rebiased_f32x4, wasm_v128_and(is_infnan_u32x4, wasm_i32x4_splat(0x7F800000)));
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_v128_or(result_u32x4, sign_u32x4);
    return result_vec;
}

/** E2M3 → F32 via Giesen's magic multiply (× 2^126). S EE MMM (bias=1). Shift 5-bit magnitude left
 *  by 20, multiply by 2^126 to rebias. No inf/NaN in E2M3FN format, so no fixup needed. */
NUMKONG_INLINE nk_b128_vec_t nk_e2m3x4_to_f32x4_v128_(nk_b32_vec_t e2m3_vec) {
    v128_t raw_u32x4 = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_i32x4_splat(e2m3_vec.u32)));
    v128_t sign_u32x4 = wasm_i32x4_shl(wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x20)), 26);
    v128_t nonsign_u32x4 = wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x1F));
    v128_t shifted_u32x4 = wasm_i32x4_shl(nonsign_u32x4, 20);
    v128_t rebiased_f32x4 = wasm_f32x4_mul((v128_t)shifted_u32x4, (v128_t)wasm_i32x4_splat(0x7E800000)); // 2^126
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_v128_or(rebiased_f32x4, sign_u32x4);
    return result_vec;
}

/** E3M2 → F32 via Giesen's magic multiply (× 2^124). S EEE MM (bias=3). Shift 5-bit magnitude left
 *  by 21, multiply by 2^124 to rebias. No inf/NaN in E3M2FN format, so no fixup needed. */
NUMKONG_INLINE nk_b128_vec_t nk_e3m2x4_to_f32x4_v128_(nk_b32_vec_t e3m2_vec) {
    v128_t raw_u32x4 = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_i32x4_splat(e3m2_vec.u32)));
    v128_t sign_u32x4 = wasm_i32x4_shl(wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x20)), 26);
    v128_t nonsign_u32x4 = wasm_v128_and(raw_u32x4, wasm_i32x4_splat(0x1F));
    v128_t shifted_u32x4 = wasm_i32x4_shl(nonsign_u32x4, 21);
    v128_t rebiased_f32x4 = wasm_f32x4_mul((v128_t)shifted_u32x4, (v128_t)wasm_i32x4_splat(0x7D800000)); // 2^124
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_v128_or(rebiased_f32x4, sign_u32x4);
    return result_vec;
}

/** Convert 4x i8 → f32x4 (WASM). Widen i8 → i16 → i32, convert to f32. */
NUMKONG_INLINE nk_b128_vec_t nk_i8x4_to_f32x4_v128_(nk_b32_vec_t in_vec) {
    v128_t in_i8x16 = wasm_i32x4_splat(in_vec.u32);
    v128_t in_i16x8 = wasm_i16x8_extend_low_i8x16(in_i8x16);
    v128_t in_i32x4 = wasm_i32x4_extend_low_i16x8(in_i16x8);
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_f32x4_convert_i32x4(in_i32x4);
    return result_vec;
}

/** Convert 4x u8 → f32x4 (WASM). Widen u8 → u16 → u32, convert to f32. */
NUMKONG_INLINE nk_b128_vec_t nk_u8x4_to_f32x4_v128_(nk_b32_vec_t in_vec) {
    v128_t in_u8x16 = wasm_i32x4_splat(in_vec.u32);
    v128_t in_u16x8 = wasm_u16x8_extend_low_u8x16(in_u8x16);
    v128_t in_u32x4 = wasm_u32x4_extend_low_u16x8(in_u16x8);
    nk_b128_vec_t result_vec;
    result_vec.v128 = wasm_f32x4_convert_u32x4(in_u32x4);
    return result_vec;
}

/** Convert f32x4 → 4x bf16 via RNE rounding (WASM). */
NUMKONG_INLINE nk_b64_vec_t nk_f32x4_to_bf16x4_v128_(nk_b128_vec_t hub_vec) {
    v128_t bits_u32x4 = hub_vec.v128;
    v128_t lsb_u32x4 = wasm_v128_and(wasm_u32x4_shr(bits_u32x4, 16), wasm_i32x4_splat(1));
    v128_t rounded_u32x4 = wasm_i32x4_add(bits_u32x4, wasm_i32x4_add(wasm_i32x4_splat(0x7FFF), lsb_u32x4));
    // NaNs skip rounding, which could carry them into infinity or zero, and keep a quiet payload
    v128_t quiet_nan_u32x4 = wasm_v128_or(bits_u32x4, wasm_i32x4_splat(0x00400000));
    rounded_u32x4 = wasm_v128_bitselect(rounded_u32x4, quiet_nan_u32x4, wasm_f32x4_eq(bits_u32x4, bits_u32x4));
    v128_t bf16_u32x4 = wasm_u32x4_shr(rounded_u32x4, 16);
    v128_t packed_u16x8 = wasm_u16x8_narrow_i32x4(bf16_u32x4, bf16_u32x4);
    nk_b64_vec_t result_vec;
    result_vec.u64 = (nk_u64_t)wasm_i64x2_extract_lane(packed_u16x8, 0);
    return result_vec;
}

/** Convert f32x4 → 4x i8 with saturation (WASM). */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_i8x4_v128_(nk_b128_vec_t hub_vec) {
    v128_t clamped_f32x4 = wasm_f32x4_min(wasm_f32x4_max(hub_vec.v128, wasm_f32x4_splat(-128.0f)),
                                          wasm_f32x4_splat(127.0f));
    v128_t result_i32x4 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(clamped_f32x4));
    v128_t result_i16x8 = wasm_i16x8_narrow_i32x4(result_i32x4, result_i32x4);
    v128_t result_i8x16 = wasm_i8x16_narrow_i16x8(result_i16x8, result_i16x8);
    nk_b32_vec_t result_vec;
    result_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(result_i8x16, 0);
    return result_vec;
}

/** Convert f32x4 → 4x u8 with saturation (WASM). */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_u8x4_v128_(nk_b128_vec_t hub_vec) {
    v128_t clamped_f32x4 = wasm_f32x4_min(wasm_f32x4_max(hub_vec.v128, wasm_f32x4_splat(0.0f)),
                                          wasm_f32x4_splat(255.0f));
    v128_t result_u32x4 = wasm_u32x4_trunc_sat_f32x4(wasm_f32x4_nearest(clamped_f32x4));
    v128_t result_u16x8 = wasm_u16x8_narrow_i32x4(result_u32x4, result_u32x4);
    v128_t result_u8x16 = wasm_u8x16_narrow_i16x8(result_u16x8, result_u16x8);
    nk_b32_vec_t result_vec;
    result_vec.u32 = (nk_u32_t)wasm_i32x4_extract_lane(result_u8x16, 0);
    return result_vec;
}

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_CAST_V128_H
