/**
 *  @file include/numkong/cast/powervsx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated Type Conversions for Power VSX.
 *
 *  @sa c/numkong/cast.h
 *
 *  @section powervsx_cast_instructions Power VSX Conversion Instructions (POWER9+)
 *
 *  Float16 hardware conversion (POWER9+):
 *
 *  @verbatim
 *  Intrinsic                        Instruction       Notes
 *  vec_extract_fp32_from_shorth     xvcvhpsp          High 4 f16 → f32x4, one instruction
 *  vec_extract_fp32_from_shortl     xvcvhpsp          Low 4 f16 → f32x4, one instruction
 *  @endverbatim
 *
 *  Scalar f16 ↔ f32 (POWER9 inline asm):
 *
 *  @verbatim
 *  Instruction   Notes
 *  lxsihzx       Load f16 → VSR, zero-extended
 *  xscvhpdp      Convert half → double precision
 *  xscvdphp      Convert double → half precision
 *  stxsihx       Store f16 from VSR
 *  @endverbatim
 *
 *  Scalar sqrt (POWER9 inline asm):
 *
 *  @verbatim
 *  Instruction   Notes
 *  xssqrtsp      Scalar single-precision sqrt
 *  xssqrtdp      Scalar double-precision sqrt
 *  @endverbatim
 *
 *  Float ↔ integer conversions:
 *
 *  @verbatim
 *  Intrinsic   Instruction   Notes
 *  vec_cts     xvcvspsxws    f32x4 → i32x4, truncation
 *  vec_ctu     xvcvspuxws    f32x4 → u32x4, truncation
 *  vec_ctf     xvcvsxwsp     i32x4 → f32x4
 *  vec_ctf     xvcvuxwsp     u32x4 → f32x4
 *  @endverbatim
 *
 *  Integer narrowing/widening:
 *
 *  @verbatim
 *  Intrinsic     Instruction   Notes
 *  vec_pack      vpkuwum       u32x4 → u16x8, modular
 *  vec_packs     vpkswss       i32x4 → i16x8, signed saturation
 *  vec_packsu    vpkswus       i32x4 → u16x8, unsigned saturation from signed
 *  vec_unpackh   vupkhsh       i16x8 → i32x4, sign-extend high half
 *  vec_mergeh    vmrghh        Interleave high halves, zero-extend via merge with zero
 *  @endverbatim
 *
 *  Partial-length loads and stores:
 *
 *  @verbatim
 *  Intrinsic     Instruction   Notes
 *  vec_xl_len    lxvl          Load up to 16 bytes with runtime length, POWER9
 *  vec_xst_len   stxvl         Store up to 16 bytes with runtime length, POWER9
 *  @endverbatim
 *
 *  Load/store:
 *
 *  @verbatim
 *  Intrinsic   Instruction   Notes
 *  vec_xl      lxvd2x        Aligned/unaligned load
 *  vec_xst     stxvd2x       Aligned/unaligned store
 *  @endverbatim
 *
 *  BF16 conversions use bit manipulation (no hardware support):
 *  - bf16 → f32: zero-extend u16 → u32 via vec_mergeh with zero, reinterpret
 *  - f32 → bf16: RNE rounding + vec_sr by 16 + vec_pack
 *
 *  FP8 types — E4M3, E5M2, E2M3, E3M2 — have no Power hardware support, so cast/serial.h supplies
 *  the fallback for those formats.
 */
#ifndef NUMKONG_CAST_POWERVSX_H
#define NUMKONG_CAST_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/types.h"       // `nk_vu32x4_t`
#include "numkong/cast/serial.h" // `nk_cast_elementwise_serial_`, `nk_dtype_bits`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

/** Type-agnostic 128-bit full load (Power VSX). */
NUMKONG_INLINE void nk_load_b128_powervsx_(void const *source, nk_b128_vec_t *destination) {
    destination->vu8x16 = vec_xl(0, (nk_u8_t const *)source);
}

/** Type-agnostic 256-bit full load (Power VSX). */
NUMKONG_INLINE void nk_load_b256_powervsx_(void const *source, nk_b256_vec_t *destination) {
    destination->vu8x16s[0] = vec_xl(0, (nk_u8_t const *)source);
    destination->vu8x16s[1] = vec_xl(16, (nk_u8_t const *)source);
}

/** Type-agnostic 128-bit full store (Power VSX). */
NUMKONG_INLINE void nk_store_b128_powervsx_(nk_b128_vec_t const *source, void *destination) {
    vec_xst(source->vu8x16, 0, (nk_u8_t *)destination);
}

/** Type-agnostic 256-bit full store (Power VSX). */
NUMKONG_INLINE void nk_store_b256_powervsx_(nk_b256_vec_t const *source, void *destination) {
    vec_xst(source->vu8x16s[0], 0, (nk_u8_t *)destination);
    vec_xst(source->vu8x16s[1], 16, (nk_u8_t *)destination);
}

/** Type-agnostic 64-bit load (Power VSX). */
NUMKONG_INLINE void nk_load_b64_powervsx_(void const *source, nk_b64_vec_t *destination) {
    destination->u64 = *(nk_u64_t const *)source;
}

/** Partial load for 64-bit elements (n elements, max 4) into 256-bit vector. Uses vec_xl_len to
 *  load exactly n × 8 bytes, zero-filling the remainder. vec_xl_len with length=0 produces a zero
 *  vector (no branch needed). */
NUMKONG_INLINE void nk_partial_load_b64x4_powervsx_(void const *source, nk_b256_vec_t *destination, nk_size_t n) {
    nk_size_t bytes = n * 8;
    nk_size_t first_half = bytes < 16 ? bytes : 16;
    nk_size_t second_half = bytes > 16 ? bytes - 16 : 0;
    destination->vu8x16s[0] = vec_xl_len((nk_u8_t *)source, first_half);
    destination->vu8x16s[1] = vec_xl_len((nk_u8_t *)source + 16, second_half);
}

/** Partial load for 64-bit elements (n elements, max 2) into 128-bit vector. */
NUMKONG_INLINE void nk_partial_load_b64x2_powervsx_(void const *source, nk_b128_vec_t *destination, nk_size_t n) {
    destination->vu8x16 = vec_xl_len((nk_u8_t *)source, n * 8);
}

/** Partial load for 32-bit elements (n elements, max 4) into 128-bit vector. */
NUMKONG_INLINE void nk_partial_load_b32x4_powervsx_(void const *source, nk_b128_vec_t *destination, nk_size_t n) {
    destination->vu8x16 = vec_xl_len((nk_u8_t *)source, n * 4);
}

/** Partial load for 32-bit elements (n elements, max 2) into 64-bit vector. */
NUMKONG_INLINE void nk_partial_load_b32x2_powervsx_(void const *source, nk_b64_vec_t *destination, nk_size_t n) {
    destination->u64 = vec_extract((nk_vu64x2_t)vec_xl_len((nk_u8_t *)source, n * 4), 0);
}

/** Partial load for 16-bit elements (n elements, max 8) into 128-bit vector. */
NUMKONG_INLINE void nk_partial_load_b16x8_powervsx_(void const *source, nk_b128_vec_t *destination, nk_size_t n) {
    destination->vu8x16 = vec_xl_len((nk_u8_t *)source, n * 2);
}

/** Partial load for 8-bit elements (n elements, max 16) into 128-bit vector. */
NUMKONG_INLINE void nk_partial_load_b8x16_powervsx_(void const *source, nk_b128_vec_t *destination, nk_size_t n) {
    destination->vu8x16 = vec_xl_len((nk_u8_t *)source, n);
}

/** Partial load for 1-bit elements (n bits, max 128) into 128-bit vector. */
NUMKONG_INLINE void nk_partial_load_b1x128_powervsx_(void const *source, nk_b128_vec_t *destination, nk_size_t n_bits) {
    destination->vu8x16 = vec_xl_len((nk_u8_t *)source, n_bits / NUMKONG_BITS_PER_BYTE);
}

/** Partial store for 64-bit elements (n elements, max 4) from 256-bit vector. vec_xst_len with
 *  length=0 stores nothing (no branch needed). */
NUMKONG_INLINE void nk_partial_store_b64x4_powervsx_(nk_b256_vec_t const *source, void *destination, nk_size_t n) {
    nk_size_t bytes = n * 8;
    nk_size_t first_half = bytes < 16 ? bytes : 16;
    nk_size_t second_half = bytes > 16 ? bytes - 16 : 0;
    vec_xst_len(source->vu8x16s[0], (nk_u8_t *)destination, first_half);
    vec_xst_len(source->vu8x16s[1], (nk_u8_t *)destination + 16, second_half);
}

/** Partial store for 64-bit elements (n elements, max 2) from 128-bit vector. */
NUMKONG_INLINE void nk_partial_store_b64x2_powervsx_(nk_b128_vec_t const *source, void *destination, nk_size_t n) {
    vec_xst_len(source->vu8x16, (nk_u8_t *)destination, n * 8);
}

/** Partial store for 32-bit elements (n elements, max 4) from 128-bit vector. */
NUMKONG_INLINE void nk_partial_store_b32x4_powervsx_(nk_b128_vec_t const *source, void *destination, nk_size_t n) {
    vec_xst_len(source->vu8x16, (nk_u8_t *)destination, n * 4);
}

/** Partial store for 16-bit elements (n elements, max 8) from 128-bit vector. */
NUMKONG_INLINE void nk_partial_store_b16x8_powervsx_(nk_b128_vec_t const *source, void *destination, nk_size_t n) {
    vec_xst_len(source->vu8x16, (nk_u8_t *)destination, n * 2);
}

/** Partial store for 8-bit elements (n elements, max 16) from 128-bit vector. */
NUMKONG_INLINE void nk_partial_store_b8x16_powervsx_(nk_b128_vec_t const *source, void *destination, nk_size_t n) {
    vec_xst_len(source->vu8x16, (nk_u8_t *)destination, n);
}

/** Stores @p count of at most 32 bytes: the low half whole past 16, then the rest of a half. */
NUMKONG_INLINE void nk_partial_store_b8x32_powervsx_(nk_b256_vec_t const *source, void *destination, nk_size_t count) {
    nk_u8_t *bytes = (nk_u8_t *)destination;
    nk_vu8x16_t half_u8x16 = source->vu8x16s[0];
    if (count > 16) {
        vec_xst(half_u8x16, 0, bytes);
        half_u8x16 = source->vu8x16s[1], bytes += 16, count -= 16;
    }
    vec_xst_len(half_u8x16, bytes, count);
}

/** Stores @p count of at most 8 32-bit values. */
NUMKONG_INLINE void nk_partial_store_b32x8_powervsx_(nk_b256_vec_t const *source, void *destination, nk_size_t count) {
    nk_partial_store_b8x32_powervsx_(source, destination, count * sizeof(nk_u32_t));
}

/** Stores @p count of at most 16 16-bit values. */
NUMKONG_INLINE void nk_partial_store_b16x16_powervsx_(nk_b256_vec_t const *source, void *destination, nk_size_t count) {
    nk_partial_store_b8x32_powervsx_(source, destination, count * sizeof(nk_u16_t));
}

/** The first four bytes of @p bytes_u8x16 widened to words. */
NUMKONG_INLINE nk_vu32x4_t nk_u8x4_to_u32x4_powervsx_(nk_vu8x16_t bytes_u8x16) {
    nk_vu8x16_t const zero_u8x16 = vec_splats((nk_u8_t)0);
    return (nk_vu32x4_t)vec_mergeh((nk_vu16x8_t)vec_mergeh(bytes_u8x16, zero_u8x16), (nk_vu16x8_t)zero_u8x16);
}

/** Sixteen bytes widened to four registers of words. */
NUMKONG_INLINE void nk_u8x16_to_u32x4x4_powervsx_(nk_vu8x16_t bytes_u8x16, nk_vu32x4_t *destination_u32x4) {
    nk_vu8x16_t const zero_u8x16 = vec_splats((nk_u8_t)0);
    nk_vu16x8_t const zero_u16x8 = vec_splats((nk_u16_t)0);
    nk_vu16x8_t const first_u16x8 = (nk_vu16x8_t)vec_mergeh(bytes_u8x16, zero_u8x16);
    nk_vu16x8_t const second_u16x8 = (nk_vu16x8_t)vec_mergel(bytes_u8x16, zero_u8x16);
    destination_u32x4[0] = (nk_vu32x4_t)vec_mergeh(first_u16x8, zero_u16x8);
    destination_u32x4[1] = (nk_vu32x4_t)vec_mergel(first_u16x8, zero_u16x8);
    destination_u32x4[2] = (nk_vu32x4_t)vec_mergeh(second_u16x8, zero_u16x8);
    destination_u32x4[3] = (nk_vu32x4_t)vec_mergel(second_u16x8, zero_u16x8);
}

/** Doubled E2M1 values of 16 code bytes, low nibbles then high, widened to eight F32 registers. */
NUMKONG_INLINE void nk_e2m1x32_to_f32x4x8_powervsx_(nk_vu8x16_t codes_u8x16, nk_vf32x4_t *destination_f32x4) {
    nk_vi8x16_t const lut_i8x16 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    nk_vi8x16_t const low_i8x16 = vec_perm(lut_i8x16, lut_i8x16, vec_and(codes_u8x16, vec_splats((nk_u8_t)0x0F)));
    nk_vi8x16_t const high_i8x16 = vec_perm(lut_i8x16, lut_i8x16, vec_sr(codes_u8x16, vec_splats((nk_u8_t)4)));
    nk_vi16x8_t const low_first_i16x8 = vec_unpackh(low_i8x16), low_second_i16x8 = vec_unpackl(low_i8x16);
    nk_vi16x8_t const high_first_i16x8 = vec_unpackh(high_i8x16), high_second_i16x8 = vec_unpackl(high_i8x16);
    destination_f32x4[0] = vec_ctf(vec_unpackh(low_first_i16x8), 0);
    destination_f32x4[1] = vec_ctf(vec_unpackl(low_first_i16x8), 0);
    destination_f32x4[2] = vec_ctf(vec_unpackh(low_second_i16x8), 0);
    destination_f32x4[3] = vec_ctf(vec_unpackl(low_second_i16x8), 0);
    destination_f32x4[4] = vec_ctf(vec_unpackh(high_first_i16x8), 0);
    destination_f32x4[5] = vec_ctf(vec_unpackl(high_first_i16x8), 0);
    destination_f32x4[6] = vec_ctf(vec_unpackh(high_second_i16x8), 0);
    destination_f32x4[7] = vec_ctf(vec_unpackl(high_second_i16x8), 0);
}

/** The first 8 of 16 E2M1 code bytes, 16 values low nibble first, as signed bytes of their values
 *  times 2. */
NUMKONG_INLINE nk_vi8x16_t nk_e2m1x16_to_i8x16_powervsx_(nk_vu8x16_t codes_u8x16) {
    nk_vi8x16_t const values_i8x16 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    nk_vu8x16_t const nibbles_u8x16 = vec_mergeh(vec_and(codes_u8x16, vec_splats((nk_u8_t)0x0F)),
                                                 vec_sr(codes_u8x16, vec_splats((nk_u8_t)4)));
    return vec_perm(values_i8x16, values_i8x16, nibbles_u8x16);
}

/** 16 E2M3 codes as signed bytes of their values times 8. */
NUMKONG_INLINE nk_vi8x16_t nk_e2m3x16_to_i8x16_powervsx_(nk_vu8x16_t codes_u8x16) {
    nk_vu8x16_t const low_u8x16 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    nk_vu8x16_t const high_u8x16 = {16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60};
    nk_vi8x16_t const magnitudes_i8x16 = (nk_vi8x16_t)vec_perm(low_u8x16, high_u8x16, codes_u8x16);
    nk_vu8x16_t const signs_u8x16 = vec_and(codes_u8x16, vec_splats((nk_u8_t)0x20));
    return vec_sel(magnitudes_i8x16, vec_sub(vec_splats((nk_i8_t)0), magnitudes_i8x16),
                   vec_cmpne(signs_u8x16, vec_splats((nk_u8_t)0)));
}

/** Four E2M3 codes in words to F32: the magnitude shifted under the F32 exponent and multiplied by
 *  2^126 is exact for normals and subnormals alike, and the sign joins last. */
NUMKONG_INLINE nk_vf32x4_t nk_e2m3x4_to_f32x4_powervsx_(nk_vu32x4_t codes_u32x4) {
    nk_vu32x4_t const magnitudes_u32x4 = vec_and(codes_u32x4, vec_splats((nk_u32_t)0x1f));
    nk_vu32x4_t const signs_u32x4 = vec_sl(vec_and(codes_u32x4, vec_splats((nk_u32_t)0x20)), vec_splats((nk_u32_t)26));
    nk_vf32x4_t values_f32x4 = vec_mul((nk_vf32x4_t)vec_sl(magnitudes_u32x4, vec_splats((nk_u32_t)20)),
                                       (nk_vf32x4_t)vec_splats((nk_u32_t)0x7E800000));
    return (nk_vf32x4_t)vec_or((nk_vu32x4_t)values_f32x4, signs_u32x4);
}

/** Four E3M2 codes in words to F32: the magnitude shifted under the F32 exponent and multiplied by
 *  2^124 is exact for normals and subnormals alike, and the sign joins last. */
NUMKONG_INLINE nk_vf32x4_t nk_e3m2x4_to_f32x4_powervsx_(nk_vu32x4_t codes_u32x4) {
    nk_vu32x4_t const magnitudes_u32x4 = vec_and(codes_u32x4, vec_splats((nk_u32_t)0x1f));
    nk_vu32x4_t const signs_u32x4 = vec_sl(vec_and(codes_u32x4, vec_splats((nk_u32_t)0x20)), vec_splats((nk_u32_t)26));
    nk_vf32x4_t values_f32x4 = vec_mul((nk_vf32x4_t)vec_sl(magnitudes_u32x4, vec_splats((nk_u32_t)21)),
                                       (nk_vf32x4_t)vec_splats((nk_u32_t)0x7D800000));
    return (nk_vf32x4_t)vec_or((nk_vu32x4_t)values_f32x4, signs_u32x4);
}

/** Four E4M3 codes in words to F32: the magnitude shifted under the F32 exponent and multiplied by
 *  2^120 is exact for normals and subnormals alike, and the sign joins last. */
NUMKONG_INLINE nk_vf32x4_t nk_e4m3x4_to_f32x4_powervsx_(nk_vu32x4_t codes_u32x4) {
    nk_vu32x4_t const magnitudes_u32x4 = vec_and(codes_u32x4, vec_splats((nk_u32_t)0x7f));
    nk_vu32x4_t const signs_u32x4 = vec_sl(vec_and(codes_u32x4, vec_splats((nk_u32_t)0x80)), vec_splats((nk_u32_t)24));
    nk_vf32x4_t values_f32x4 = vec_mul((nk_vf32x4_t)vec_sl(magnitudes_u32x4, vec_splats((nk_u32_t)20)),
                                       (nk_vf32x4_t)vec_splats((nk_u32_t)0x7B800000));
    // The magnitude 0x7F is the only NaN
    values_f32x4 = vec_sel(values_f32x4, (nk_vf32x4_t)vec_splats((nk_u32_t)0x7FC00000),
                           vec_cmpeq(magnitudes_u32x4, vec_splats((nk_u32_t)0x7F)));
    return (nk_vf32x4_t)vec_or((nk_vu32x4_t)values_f32x4, signs_u32x4);
}

/** Four E5M2 codes in words to F32: the magnitude shifted under the F32 exponent and multiplied by
 *  2^112 is exact for normals and subnormals alike, and the sign joins last. */
NUMKONG_INLINE nk_vf32x4_t nk_e5m2x4_to_f32x4_powervsx_(nk_vu32x4_t codes_u32x4) {
    nk_vu32x4_t const magnitudes_u32x4 = vec_and(codes_u32x4, vec_splats((nk_u32_t)0x7f));
    nk_vu32x4_t const signs_u32x4 = vec_sl(vec_and(codes_u32x4, vec_splats((nk_u32_t)0x80)), vec_splats((nk_u32_t)24));
    nk_vf32x4_t values_f32x4 = vec_mul((nk_vf32x4_t)vec_sl(magnitudes_u32x4, vec_splats((nk_u32_t)21)),
                                       (nk_vf32x4_t)vec_splats((nk_u32_t)0x77800000));
    // Magnitudes past 0x7B have the all-ones exponent: 0x7C is infinity, the rest NaNs
    values_f32x4 = vec_sel(values_f32x4,
                           (nk_vf32x4_t)vec_or((nk_vu32x4_t)values_f32x4, vec_splats((nk_u32_t)0x7F800000)),
                           vec_cmpgt(magnitudes_u32x4, vec_splats((nk_u32_t)0x7B)));
    return (nk_vf32x4_t)vec_or((nk_vu32x4_t)values_f32x4, signs_u32x4);
}

/** Loads four f16 values and widens them to f32 lanes with @c xvcvhpsp. */
NUMKONG_INLINE nk_vf32x4_t nk_load_f16x4_as_f32_powervsx_(nk_f16_t const *source) {
    return vec_extract_fp32_from_shorth((nk_vu16x8_t)vec_xl_len((nk_u16_t *)source, 8));
}

/** Convert f32x4 → bf16 packed in u16x8 with RNE rounding (Power VSX). Round-to-nearest-even: add
 *  (0x7FFF + lsb) before truncation. Uses vec_sr by 16, then vec_pack to narrow u32x4 → u16x8.
 *  Result is in low 4 lanes of the returned u16x8. */
NUMKONG_INLINE nk_vu16x8_t nk_f32x4_to_bf16_pack_powervsx_(nk_vf32x4_t values_f32x4) {
    nk_vu32x4_t shift_u32x4 = vec_splats((nk_u32_t)16);
    nk_vu32x4_t one_u32x4 = vec_splats((nk_u32_t)1);
    nk_vu32x4_t rounding_base_u32x4 = vec_splats((nk_u32_t)0x7FFF);

    nk_vu32x4_t bits_u32x4 = (nk_vu32x4_t)values_f32x4;

    // RNE rounding: lsb = (bits >> 16) & 1; bits += 0x7FFF + lsb
    nk_vu32x4_t lsb_u32x4 = vec_and(vec_sr(bits_u32x4, shift_u32x4), one_u32x4);
    nk_vu32x4_t rounding_u32x4 = vec_add(rounding_base_u32x4, lsb_u32x4);
    nk_vu32x4_t rounded_u32x4 = vec_add(bits_u32x4, rounding_u32x4);
    // NaNs skip rounding, which could carry them into infinity or zero, and keep a quiet payload
    nk_vu32x4_t quiet_nan_u32x4 = vec_or(bits_u32x4, vec_splats((nk_u32_t)0x00400000));
    rounded_u32x4 = vec_sel(quiet_nan_u32x4, rounded_u32x4, (nk_vu32x4_t)vec_cmpeq(values_f32x4, values_f32x4));
    rounded_u32x4 = vec_sr(rounded_u32x4, shift_u32x4);
    return vec_pack(rounded_u32x4, rounded_u32x4);
}

#if NUMKONG_TARGET_POWERVSX

NUMKONG_API void nk_f16_to_f32_powervsx(nk_f16_t const *source, nk_f32_t *destination) {
    nk_vu16x8_t values_u16x8 = (nk_vu16x8_t)vec_xl_len((nk_u8_t *)source, 2);
    *destination = vec_extract(vec_extract_fp32_from_shorth(values_u16x8), 0);
}

NUMKONG_API void nk_f32_to_f16_powervsx(nk_f32_t const *source, nk_f16_t *destination) {
    nk_vu16x8_t packed_u16x8 = vec_pack_to_short_fp32(vec_splats(*source), vec_splats(*source));
    *destination = vec_extract(packed_u16x8, 0);
}

NUMKONG_API nk_status_t nk_cast_powervsx(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                         nk_size_t count, nk_stream_t stream) {
    if (stream) return nk_device_memory_mismatch_k;
    if (nk_dtype_is_block_scaled(from_dtype) || nk_dtype_is_block_scaled(to_dtype))
        return nk_cast_serial(from, from_dtype, to, to_dtype, count, stream);
    // Same-type fast path
    if (from_dtype == to_dtype) {
        nk_size_t size_bits = nk_dtype_bits(from_dtype);
        nk_size_t size_bytes = count * size_bits / 8;
        nk_u8_t const *from_bytes = (nk_u8_t const *)from;
        nk_u8_t *to_bytes = (nk_u8_t *)to;
        nk_size_t offset = 0;
        for (; offset + 16 <= size_bytes; offset += 16) vec_xst(vec_xl(0, from_bytes + offset), 0, to_bytes + offset);
        if (offset < size_bytes) {
            nk_b128_vec_t tail_vec;
            nk_partial_load_b8x16_powervsx_(from_bytes + offset, &tail_vec, size_bytes - offset);
            nk_partial_store_b8x16_powervsx_(&tail_vec, to_bytes + offset, size_bytes - offset);
        }
        return nk_success_k;
    }

    // Validate supported types (f32 and smaller, no FP8 vectorization on Power)
    int from_ok = (from_dtype == nk_f32_k || from_dtype == nk_f16_k || from_dtype == nk_bf16_k ||
                   from_dtype == nk_i8_k || from_dtype == nk_u8_k || from_dtype == nk_i16_k || from_dtype == nk_u16_k ||
                   from_dtype == nk_i32_k || from_dtype == nk_u32_k);
    int to_ok = (to_dtype == nk_f32_k || to_dtype == nk_f16_k || to_dtype == nk_bf16_k || to_dtype == nk_i8_k ||
                 to_dtype == nk_u8_k || to_dtype == nk_i16_k || to_dtype == nk_u16_k || to_dtype == nk_i32_k ||
                 to_dtype == nk_u32_k);

    // Fall back to serial for unsupported types or i32 ↔ u32 (loses precision through f32)
    if (!from_ok || !to_ok || (from_dtype == nk_i32_k && to_dtype == nk_u32_k) ||
        (from_dtype == nk_u32_k && to_dtype == nk_i32_k)) {
        nk_cast_elementwise_serial_(from, from_dtype, count, to, to_dtype);
        return nk_success_k;
    }

    // F32 hub with predicated loads/stores — no serial fallback needed
    nk_size_t from_element_bytes = nk_size_divide_round_up_(nk_dtype_bits(from_dtype), NUMKONG_BITS_PER_BYTE);
    nk_size_t to_element_bytes = nk_size_divide_round_up_(nk_dtype_bits(to_dtype), NUMKONG_BITS_PER_BYTE);
    nk_u8_t const *from_ptr = (nk_u8_t const *)from;
    nk_u8_t *to_ptr = (nk_u8_t *)to;

    for (nk_size_t index = 0; index < count; index += 4) {
        nk_size_t remaining = count - index < 4 ? count - index : 4;
        nk_size_t from_bytes = remaining * from_element_bytes;
        nk_size_t to_bytes = remaining * to_element_bytes;

        // Predicated load → upcast to f32x4 hub
        nk_vu8x16_t raw_u8x16 = vec_xl_len((nk_u8_t *)from_ptr, from_bytes);
        nk_vf32x4_t hub_f32x4;
        switch (from_dtype) {
        case nk_f32_k: hub_f32x4 = (nk_vf32x4_t)raw_u8x16; break;
        case nk_f16_k: hub_f32x4 = vec_extract_fp32_from_shorth((nk_vu16x8_t)raw_u8x16); break;
        case nk_bf16_k: hub_f32x4 = (nk_vf32x4_t)vec_mergeh(vec_splats((nk_u16_t)0), (nk_vu16x8_t)raw_u8x16); break;
        case nk_i32_k: hub_f32x4 = vec_ctf((nk_vi32x4_t)raw_u8x16, 0); break;
        case nk_u32_k: hub_f32x4 = vec_ctf((nk_vu32x4_t)raw_u8x16, 0); break;
        case nk_i16_k: hub_f32x4 = vec_ctf(vec_unpackh((nk_vi16x8_t)raw_u8x16), 0); break;
        case nk_u16_k:
            hub_f32x4 = vec_ctf((nk_vu32x4_t)vec_mergeh((nk_vu16x8_t)raw_u8x16, vec_splats((nk_u16_t)0)), 0);
            break;
        case nk_i8_k: hub_f32x4 = vec_ctf(vec_unpackh(vec_unpackh((nk_vi8x16_t)raw_u8x16)), 0); break;
        case nk_u8_k:
            hub_f32x4 = vec_ctf((nk_vu32x4_t)vec_mergeh((nk_vu16x8_t)vec_mergeh(raw_u8x16, vec_splats((nk_u8_t)0)),
                                                        vec_splats((nk_u16_t)0)),
                                0);
            break;
        default: hub_f32x4 = vec_splats(0.0f); break;
        }

        // Downcast from f32x4 hub → predicated store
        switch (to_dtype) {
        case nk_f32_k: vec_xst_len(hub_f32x4, (nk_f32_t *)to_ptr, to_bytes); break;
        case nk_f16_k:
            vec_xst_len((nk_vu8x16_t)vec_pack_to_short_fp32(hub_f32x4, hub_f32x4), (nk_u8_t *)to_ptr, to_bytes);
            break;
        case nk_bf16_k:
            vec_xst_len((nk_vu8x16_t)nk_f32x4_to_bf16_pack_powervsx_(hub_f32x4), (nk_u8_t *)to_ptr, to_bytes);
            break;
        case nk_i32_k: vec_xst_len(vec_cts(vec_round(hub_f32x4), 0), (nk_i32_t *)to_ptr, to_bytes); break;
        case nk_u32_k: vec_xst_len(vec_ctu(vec_round(hub_f32x4), 0), (nk_u32_t *)to_ptr, to_bytes); break;
        case nk_i16_k:
            vec_xst_len((nk_vu8x16_t)vec_packs(vec_cts(vec_round(hub_f32x4), 0), vec_cts(vec_round(hub_f32x4), 0)),
                        (nk_u8_t *)to_ptr, to_bytes);
            break;
        case nk_u16_k:
            vec_xst_len((nk_vu8x16_t)vec_packsu(vec_ctu(vec_round(hub_f32x4), 0), vec_ctu(vec_round(hub_f32x4), 0)),
                        (nk_u8_t *)to_ptr, to_bytes);
            break;
        case nk_i8_k:
            vec_xst_len(
                (nk_vu8x16_t)vec_packs(vec_packs(vec_cts(vec_round(hub_f32x4), 0), vec_cts(vec_round(hub_f32x4), 0)),
                                       vec_packs(vec_cts(vec_round(hub_f32x4), 0), vec_cts(vec_round(hub_f32x4), 0))),
                (nk_u8_t *)to_ptr, to_bytes);
            break;
        case nk_u8_k:
            vec_xst_len(
                (nk_vu8x16_t)vec_packsu(vec_packsu(vec_ctu(vec_round(hub_f32x4), 0), vec_ctu(vec_round(hub_f32x4), 0)),
                                        vec_packsu(vec_ctu(vec_round(hub_f32x4), 0), vec_ctu(vec_round(hub_f32x4), 0))),
                (nk_u8_t *)to_ptr, to_bytes);
            break;
        default: break;
        }

        from_ptr += from_bytes;
        to_ptr += to_bytes;
    }
    return nk_success_k;
}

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
#endif // NUMKONG_CAST_POWERVSX_H
