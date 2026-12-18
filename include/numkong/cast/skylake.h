/**
 *  @file include/numkong/cast/skylake.h
 *  @author Ash Vardanian
 *  @date December 27, 2025
 *  @brief SIMD-accelerated Type Conversions for Skylake.
 *
 *  @sa c/numkong/cast.h
 *
 *  @section skylake_cast_instructions AVX-512 Conversion Instructions
 *
 *  @verbatim
 *  Intrinsic              Instruction                SKL        ICL        Genoa
 *  _mm512_cvtph_ps        VCVTPH2PS (ZMM, YMM)       5cy @ p05  5cy @ p05  4cy @ p01
 *  _mm512_cvtps_ph        VCVTPS2PH (YMM, ZMM, imm)  5cy @ p05  5cy @ p05  4cy @ p01
 *  _mm512_cvtps_epi32     VCVTPS2DQ (ZMM, ZMM)       4cy @ p0   4cy @ p0   3cy @ p01
 *  _mm512_cvtepi32_ps     VCVTDQ2PS (ZMM, ZMM)       4cy @ p0   4cy @ p0   3cy @ p01
 *  _mm512_cvtepi32_epi16  VPMOVDW (YMM, ZMM)         3cy @ p5   3cy @ p5   2cy @ p12
 *  _mm512_cvtsepi32_epi8  VPMOVSDB (XMM, ZMM)        3cy @ p5   3cy @ p5   2cy @ p12
 *  @endverbatim
 *
 *  F16 conversions use hardware F16C via VCVTPH2PS/VCVTPS2PH. BF16 has no hardware support on
 *  Skylake, so it is emulated via VPMOVZXWD + VPSLLD for bf16-to-f32, at roughly 4 cycles total.
 *  FP8 conversions - E4M3 and E5M2 - use VPTERNLOGD bit manipulation for sign, exponent, and
 *  mantissa composition.
 */
#ifndef NUMKONG_CAST_SKYLAKE_H
#define NUMKONG_CAST_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/types.h"       // `nk_u8_t`
#include "numkong/cast/serial.h" // `nk_dtype_bits`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

#pragma region Type Punned Loads and Stores

/** Type-agnostic 512-bit full load (Skylake AVX-512). */
NUMKONG_INLINE void nk_load_b512_skylake_(void const *src, nk_b512_vec_t *dst) { dst->zmm = _mm512_loadu_si512(src); }

/** Type-agnostic partial load for 64-bit elements (8 elements max) into 512-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_load_b64x8_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)n);
    dst->zmm = _mm512_maskz_loadu_epi64(mask_m8, src);
}

/** Type-agnostic partial load for 32-bit elements (16 elements max) into 512-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_load_b32x16_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
    dst->zmm = _mm512_maskz_loadu_epi32(mask_m16, src);
}

/** Type-agnostic partial load for 16-bit elements (32 elements max) into 512-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_load_b16x32_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)n);
    dst->zmm = _mm512_maskz_loadu_epi16(mask_m32, src);
}

/** Partial load for 8-bit elements (64 max) into 512-bit vector (zeros in remaining slots). */
NUMKONG_INLINE void nk_partial_load_b8x64_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    __mmask64 mask_m64 = _bzhi_u64(0xFFFFFFFFFFFFFFFFULL, (unsigned int)n);
    dst->zmm = _mm512_maskz_loadu_epi8(mask_m64, src);
}

/** Partial load for 4-bit nibbles (128 max = 64 bytes) into 512-bit vector (Skylake AVX-512). */
NUMKONG_INLINE void nk_partial_load_b4x128_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    __mmask64 mask_m64 = _bzhi_u64(0xFFFFFFFFFFFFFFFFULL, (unsigned int)n_bytes);
    dst->zmm = _mm512_maskz_loadu_epi8(mask_m64, src);
}

/** Type-agnostic partial load for 32-bit elements (8 elements max) into 256-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_load_b32x8_skylake_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)n);
    dst->ymm = _mm256_maskz_loadu_epi32(mask_m8, src);
}

/** Type-agnostic partial load for 16-bit elements (16 elements max) into 256-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_load_b16x16_skylake_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
    dst->ymm = _mm256_maskz_loadu_epi16(mask_m16, src);
}

/** Type-agnostic partial load for 8-bit elements (16 elements max) into 128-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_load_b8x16_skylake_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
    dst->xmm = _mm_maskz_loadu_epi8(mask_m16, src);
}

/** Partial load for 1-bit elements (512 max bits = 64 bytes) into 512-bit vector (Skylake AVX-512).
 *  Wrapper that converts bit count to byte count and delegates to byte-level masked load. */
NUMKONG_INLINE void nk_partial_load_b1x512_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n_bits) {
    nk_size_t const n_bytes = n_bits / NUMKONG_BITS_PER_BYTE;
    nk_partial_load_b8x64_skylake_(src, dst, n_bytes);
}

/** Type-agnostic partial load for 32-bit elements (4 elements max) into 128-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_load_b32x4_skylake_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xF, (unsigned int)n);
    dst->xmm = _mm_maskz_loadu_epi32(mask_m8, src);
}

/** Type-agnostic partial load for 64-bit elements (4 elements max) into 256-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_load_b64x4_skylake_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xF, (unsigned int)n);
    dst->ymm = _mm256_maskz_loadu_epi64(mask_m8, src);
}

/** Type-agnostic partial store for 32-bit elements (16 elements max) from 512-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_store_b32x16_skylake_(nk_b512_vec_t const *src, void *dst, nk_size_t n) {
    __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)n);
    _mm512_mask_storeu_epi32(dst, mask_m16, src->zmm);
}

/** Type-agnostic partial store for 32-bit elements (4 elements max) from 128-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_store_b32x4_skylake_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xF, (unsigned int)n);
    _mm_mask_storeu_epi32(dst, mask_m8, src->xmm);
}

/** Type-agnostic partial store for 64-bit elements (4 elements max) from 256-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_store_b64x4_skylake_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xF, (unsigned int)n);
    _mm256_mask_storeu_epi64(dst, mask_m8, src->ymm);
}

/** Type-agnostic full store for 512-bit vector (Skylake AVX-512). */
NUMKONG_INLINE void nk_store_b512_skylake_(nk_b512_vec_t const *src, void *dst) {
    _mm512_storeu_si512((__m512i *)dst, src->zmm);
}

/** Type-agnostic partial store for 16-bit elements (32 elements max) from 512-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_store_b16x32_skylake_(nk_b512_vec_t const *src, void *dst, nk_size_t n) {
    __mmask32 mask_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)n);
    _mm512_mask_storeu_epi16(dst, mask_m32, src->zmm);
}

/** Type-agnostic partial store for 8-bit elements (64 elements max) from 512-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_store_b8x64_skylake_(nk_b512_vec_t const *src, void *dst, nk_size_t n) {
    __mmask64 mask_m64 = _bzhi_u64(0xFFFFFFFFFFFFFFFFULL, (unsigned int)n);
    _mm512_mask_storeu_epi8(dst, mask_m64, src->zmm);
}

/** Type-agnostic partial store for 64-bit elements (8 elements max) from 512-bit vector (Skylake
 *  AVX-512). */
NUMKONG_INLINE void nk_partial_store_b64x8_skylake_(nk_b512_vec_t const *src, void *dst, nk_size_t n) {
    __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)n);
    _mm512_mask_storeu_epi64(dst, mask_m8, src->zmm);
}

/** Stores @p count of at most 16 16-bit values from a 256-bit vector with an AVX-512BW mask. */
NUMKONG_INLINE void nk_partial_store_b16x16_skylake_(nk_b256_vec_t const *source, void *destination, nk_size_t count) {
    __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)count);
    _mm256_mask_storeu_epi16(destination, mask_m16, source->ymm);
}

#pragma endregion Type Punned Loads and Stores

#pragma region Vectorized Conversions

/** Convert 16x bf16 → 16x f32 (Skylake AVX-512). */
NUMKONG_INLINE __m512 nk_bf16x16_to_f32x16_skylake_(__m256i a) {
    // Upcasting from `bf16` to `f32` is done by shifting the `bf16` values by 16 bits to the left, like:
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(a), 16));
}

/** Convert 16x f32 → 16x bf16 (Skylake AVX-512). */
NUMKONG_INLINE __m256i nk_f32x16_to_bf16x16_skylake_(__m512 a) {
    // Round-to-nearest-even: add (0x7FFF + lsb) to match hardware BF16 behavior
    __m512i bits_i32x16 = _mm512_castps_si512(a);
    __m512i lsb_i32x16 = _mm512_and_si512(_mm512_srli_epi32(bits_i32x16, 16), _mm512_set1_epi32(1));
    __m512i rounded_i32x16 = _mm512_add_epi32(bits_i32x16, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb_i32x16));
    // NaNs skip rounding, which could carry them into infinity or zero, and keep a quiet payload
    __mmask16 is_nan_m16 = _mm512_cmp_ps_mask(a, a, _CMP_UNORD_Q);
    rounded_i32x16 = _mm512_mask_or_epi32(rounded_i32x16, is_nan_m16, bits_i32x16, _mm512_set1_epi32(0x00400000));
    __m512i x_i32x16 = _mm512_srli_epi32(rounded_i32x16, 16);
    return _mm512_cvtepi32_epi16(x_i32x16);
}

/**
 *  @brief Convert 16x e4m3 → 16x f32 via Giesen-style fake-F16 cast (AVX-512 + F16C).
 *
 *  E4M3 packs each byte as S EEEE MMM with bias 7. Shifting the magnitude into F16 positions yields
 *  a fake F16 whose value differs from the true E4M3 magnitude by exactly 2⁸, a bias delta of 8:
 *
 *  @verbatim
 *      fake_f16 = ((byte & 0x7F) << 7) | ((byte & 0x80) << 8)
 *  @endverbatim
 *
 *  The fake F16 is widened via @c vcvtph2ps and corrected by × 256 in F32. Subnormal handling falls
 *  out for free via F16 subnormal semantics. NaN, where |byte| = 0x7F, is the only E4M3 special
 *  value that would read as finite, so it is blended explicitly with F32 quiet-NaN bits.
 */
NUMKONG_INLINE __m512 nk_e4m3x16_to_f32x16_skylake_(__m128i e4m3_i8x16) {
    __m256i const magnitude_mask_u16x16 = _mm256_set1_epi16(0x7F);
    __m256i const sign_mask_u16x16 = _mm256_set1_epi16((short)0x80);
    __m256i const f16_nan_u16x16 = _mm256_set1_epi16(0x7E00);
    __m256i word_u16x16 = _mm256_cvtepu8_epi16(e4m3_i8x16);
    __m256i magnitude_u16x16 = _mm256_and_si256(word_u16x16, magnitude_mask_u16x16);
    __mmask16 is_nan_m16 = _mm256_cmpeq_epi16_mask(magnitude_u16x16, magnitude_mask_u16x16);
    __m256i shifted_magnitude_u16x16 = _mm256_mask_mov_epi16(_mm256_slli_epi16(magnitude_u16x16, 7), is_nan_m16,
                                                             f16_nan_u16x16);
    __m256i shifted_sign_u16x16 = _mm256_slli_epi16(_mm256_and_si256(word_u16x16, sign_mask_u16x16), 8);
    __m256i f16_u16x16 = _mm256_or_si256(shifted_magnitude_u16x16, shifted_sign_u16x16);
    __m512 fake_f32x16 = _mm512_cvtph_ps(f16_u16x16);
    return _mm512_mul_ps(fake_f32x16, _mm512_set1_ps(256.0f));
}

/**
 *  @brief Convert 16x e4m3 → 16x f16 via arithmetic and an 8-entry subnormal LUT (AVX-512BW, VL).
 *
 *  E4M3 is S EEEE MMM with bias 7, and F16 is S EEEEE MMMMMMMMMM with bias 15. Normals, where the
 *  exponent is non-zero, place the magnitude bits at F16 positions 13..7 and add the bias delta 8
 *  at the exponent position, 8 << 10 = 0x2000:
 *
 *  @verbatim
 *      f16 = ((lower7 << 7) + 0x2000) | (sign << 8)
 *  @endverbatim
 *
 *  Subnormals, where the exponent is zero, come from an 8-entry F16 LUT of the values 0, 1/512, …,
 *  7/512, all encoded as F16 normals, as the smallest E4M3 subnormal 1/512 = 2⁻⁹ is well within the
 *  F16 normal range. NaN, where |byte| = 0x7F, becomes an F16 quiet NaN keeping the original sign.
 */
NUMKONG_INLINE __m256i nk_e4m3x16_to_f16x16_skylake_(__m128i e4m3_u8x16) {
    __m256i e4m3_i16x16 = _mm256_cvtepu8_epi16(e4m3_u8x16);
    __m256i sign_i16x16 = _mm256_and_si256(e4m3_i16x16, _mm256_set1_epi16((short)0x80));
    __m256i lower7_i16x16 = _mm256_and_si256(e4m3_i16x16, _mm256_set1_epi16(0x7F));
    __m256i normal_abs_i16x16 = _mm256_add_epi16(_mm256_slli_epi16(lower7_i16x16, 7), _mm256_set1_epi16(0x2000));
    __m256i subn_lut_i16x16 = _mm256_set_epi16( //
        0x2300, 0x2200, 0x2100, 0x2000, 0x1E00, 0x1C00, 0x1800, 0x0000, 0x2300, 0x2200, 0x2100, 0x2000, 0x1E00, 0x1C00,
        0x1800, 0x0000);
    __m256i mantissa_index_i16x16 = _mm256_and_si256(e4m3_i16x16, _mm256_set1_epi16(0x07));
    __m256i subn_abs_i16x16 = _mm256_permutexvar_epi16(mantissa_index_i16x16, subn_lut_i16x16);
    __mmask16 is_subnormal_m16 = _mm256_testn_epi16_mask(e4m3_i16x16, _mm256_set1_epi16(0x78));
    __m256i abs_i16x16 = _mm256_mask_blend_epi16(is_subnormal_m16, normal_abs_i16x16, subn_abs_i16x16);
    __m256i shifted_sign_i16x16 = _mm256_slli_epi16(sign_i16x16, 8);
    __m256i result_i16x16 = _mm256_or_si256(abs_i16x16, shifted_sign_i16x16);
    __mmask16 is_nan_m16 = _mm256_cmpeq_epi16_mask(lower7_i16x16, _mm256_set1_epi16(0x7F));
    __m256i nan_i16x16 = _mm256_or_si256(shifted_sign_i16x16, _mm256_set1_epi16(0x7E00));
    return _mm256_mask_blend_epi16(is_nan_m16, result_i16x16, nan_i16x16);
}

/** Convert 16x e5m2 → 16x f32 via free-shift widen (AVX-512 + F16C). E5M2 shares F16's exponent
 *  bias (15): <tt>(byte << 8)</tt> is the matching F16 bit pattern for every E5M2 value but NaN, whose
 *  codes first become the canonical quiet 0x7E like the serial kernel. Then VCVTPH2PS to F32. */
NUMKONG_INLINE __m512 nk_e5m2x16_to_f32x16_skylake_(__m128i e5m2_i8x16) {
    __m256i e5m2_u16x16 = _mm256_cvtepu8_epi16(e5m2_i8x16);
    __m256i sign_u16x16 = _mm256_and_si256(e5m2_u16x16, _mm256_set1_epi16(0x80));
    __m256i lower7_u16x16 = _mm256_and_si256(e5m2_u16x16, _mm256_set1_epi16(0x7F));
    __mmask16 is_nan_m16 = _mm256_cmpgt_epu16_mask(lower7_u16x16, _mm256_set1_epi16(0x7C));
    lower7_u16x16 = _mm256_mask_mov_epi16(lower7_u16x16, is_nan_m16, _mm256_set1_epi16(0x7E));
    __m256i f16_u16x16 = _mm256_slli_epi16(_mm256_or_si256(lower7_u16x16, sign_u16x16), 8);
    return _mm512_cvtph_ps(f16_u16x16);
}

/** Decodes the 16 E2M1 nibbles in the low 8 bytes, element 0 in the first byte's low nibble. */
NUMKONG_INLINE __m512 nk_e2m1x16_to_f32x16_skylake_(__m128i e2m1_u8x16) {
    __m512i const doubled_u32x16 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(e2m1_u8x16, e2m1_u8x16));
    __m512i const shifts_u32x16 = _mm512_set_epi32(4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0);
    __m512i const codes_u32x16 = _mm512_and_si512(_mm512_srlv_epi32(doubled_u32x16, shifts_u32x16),
                                                  _mm512_set1_epi32(0x0F));
    __m512 const values_f32x16 = _mm512_set_ps(-6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, -0.0f, 6.0f, 4.0f, 3.0f,
                                               2.0f, 1.5f, 1.0f, 0.5f, 0.0f);
    return _mm512_permutexvar_ps(codes_u32x16, values_f32x16);
}

/** Convert 16x e2m3 → 16x f32 via bit manipulation (AVX-512). E2M3 format: S EE MMM (bias=1, only 6
 *  bits used). F32: sign<<31, (exp+126)<<23, mantissa<<20. Subnormals (exp=0): value = mantissa ×
 *  2⁽¹⁻¹⁾ × 2⁻³ = mantissa ÷ 8. */
NUMKONG_INLINE __m512 nk_e2m3x16_to_f32x16_skylake_(__m128i e2m3_i8x16) {
    __m512i e2m3_i32x16 = _mm512_cvtepu8_epi32(e2m3_i8x16);

    // Extract fields (only 6 bits used: S EE MMM)
    __m512i exponent_i32x16 = _mm512_and_si512(_mm512_srli_epi32(e2m3_i32x16, 3), _mm512_set1_epi32(0x03));
    __m512i mantissa_i32x16 = _mm512_and_si512(e2m3_i32x16, _mm512_set1_epi32(0x07));
    __m512i sign_i32x16 = _mm512_slli_epi32(_mm512_srli_epi32(e2m3_i32x16, 5), 31);

    // Normal path: sign | ((exp+126)<<23) | (mantissa<<20)
    __m512i f32_exponent_i32x16 = _mm512_slli_epi32(_mm512_add_epi32(exponent_i32x16, _mm512_set1_epi32(126)), 23);
    __m512i f32_mantissa_i32x16 = _mm512_slli_epi32(mantissa_i32x16, 20);
    __m512 result_f32x16 = _mm512_castsi512_ps(
        _mm512_ternarylogic_epi32(sign_i32x16, f32_exponent_i32x16, f32_mantissa_i32x16, 0xFE));

    // Subnormal fix: for exp==0 lanes, replace with (mantissa / 8) | sign using masked OR
    __mmask16 is_subnormal_m16 = _mm512_testn_epi32_mask(e2m3_i32x16, _mm512_set1_epi32(0x18));
    __m512 subnorm_abs_f32x16 = _mm512_mul_ps(_mm512_cvtepi32_ps(mantissa_i32x16), _mm512_set1_ps(1.0f / 8.0f));
    return _mm512_mask_or_ps(result_f32x16, is_subnormal_m16, subnorm_abs_f32x16, _mm512_castsi512_ps(sign_i32x16));
}

/** Convert 16x e3m2 → 16x f32 via bit manipulation (AVX-512). E3M2 format: S EEE MM (bias=3, only 6
 *  bits used). F32: sign<<31, (exp+124)<<23, mantissa<<21. Subnormals (exp=0): value = mantissa ×
 *  2⁽¹⁻³⁾ × 2⁻² = mantissa ÷ 16. */
NUMKONG_INLINE __m512 nk_e3m2x16_to_f32x16_skylake_(__m128i e3m2_i8x16) {
    __m512i e3m2_i32x16 = _mm512_cvtepu8_epi32(e3m2_i8x16);

    // Extract fields (only 6 bits used: S EEE MM)
    __m512i exponent_i32x16 = _mm512_and_si512(_mm512_srli_epi32(e3m2_i32x16, 2), _mm512_set1_epi32(0x07));
    __m512i mantissa_i32x16 = _mm512_and_si512(e3m2_i32x16, _mm512_set1_epi32(0x03));
    __m512i sign_i32x16 = _mm512_slli_epi32(_mm512_srli_epi32(e3m2_i32x16, 5), 31);

    // Normal path: sign | ((exp+124)<<23) | (mantissa<<21)
    __m512i f32_exponent_i32x16 = _mm512_slli_epi32(_mm512_add_epi32(exponent_i32x16, _mm512_set1_epi32(124)), 23);
    __m512i f32_mantissa_i32x16 = _mm512_slli_epi32(mantissa_i32x16, 21);
    __m512 result_f32x16 = _mm512_castsi512_ps(
        _mm512_ternarylogic_epi32(sign_i32x16, f32_exponent_i32x16, f32_mantissa_i32x16, 0xFE));

    // Subnormal fix: for exp==0 lanes, replace with (mantissa / 16) | sign using masked OR
    __mmask16 is_subnormal_m16 = _mm512_testn_epi32_mask(e3m2_i32x16, _mm512_set1_epi32(0x1C));
    __m512 subnorm_abs_f32x16 = _mm512_mul_ps(_mm512_cvtepi32_ps(mantissa_i32x16), _mm512_set1_ps(1.0f / 16.0f));
    return _mm512_mask_or_ps(result_f32x16, is_subnormal_m16, subnorm_abs_f32x16, _mm512_castsi512_ps(sign_i32x16));
}

/** Convert 16x f32 → 16x e2m3 via bit manipulation (AVX-512). E2M3 format: S EE MMM (bias=1).
 *  Handles normal, subnormal, and overflow cases. Subnormals (f32_exp ≤ 126): mantissa =
 *  round(abs_f32 * 8), clamped to [0,7]. */
NUMKONG_INLINE __m128i nk_f32x16_to_e2m3x16_skylake_(__m512 f32x16) {
    __m512i bits_i32x16 = _mm512_castps_si512(f32x16);
    __m512i sign_i32x16 = _mm512_srli_epi32(bits_i32x16, 31);
    __m512i f32_exponent_i32x16 = _mm512_and_si512(_mm512_srli_epi32(bits_i32x16, 23), _mm512_set1_epi32(0xFF));

    // Round mantissa from 23 to 3 bits using RNE (round to nearest, ties to even)
    __m512i significand_i32x16 = _mm512_or_si512(_mm512_and_si512(bits_i32x16, _mm512_set1_epi32(0x007FFFFF)),
                                                 _mm512_set1_epi32(0x00800000)); // (a & mask) | implicit_one
    __m512i lsb_i32x16 = _mm512_and_si512(_mm512_srli_epi32(significand_i32x16, 20), _mm512_set1_epi32(1));
    __m512i rounding_bias_i32x16 = _mm512_add_epi32(_mm512_set1_epi32(0x0007FFFF), lsb_i32x16);
    __m512i rounded_sig_i32x16 = _mm512_add_epi32(significand_i32x16, rounding_bias_i32x16);
    __m512i carry_i32x16 = _mm512_srli_epi32(rounded_sig_i32x16, 24); // Carry into exponent if bit 24 set
    __m512i f32_mantissa_i32x16 = _mm512_and_si512(_mm512_srli_epi32(rounded_sig_i32x16, 20), _mm512_set1_epi32(0x07));
    // If carry, mantissa becomes 0 (we rounded up to next power of 2)
    f32_mantissa_i32x16 = _mm512_andnot_si512(_mm512_slli_epi32(carry_i32x16, 31), f32_mantissa_i32x16);
    __m512i e2m3_exponent_i32x16 = _mm512_sub_epi32(_mm512_add_epi32(f32_exponent_i32x16, carry_i32x16),
                                                    _mm512_set1_epi32(126));

    // Detect underflow (exp <= 0, maps to subnormal/zero) and overflow (exp > 3)
    __mmask16 is_subnormal_m16 = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32(1), e2m3_exponent_i32x16);
    __mmask16 overflow_m16 = _mm512_cmpgt_epi32_mask(e2m3_exponent_i32x16, _mm512_set1_epi32(3));

    // Normal path: clamp exp to [1,3], extract mantissa bits
    __m512i clamped_exponent_i32x16 = _mm512_max_epi32(e2m3_exponent_i32x16, _mm512_set1_epi32(1));
    clamped_exponent_i32x16 = _mm512_min_epi32(clamped_exponent_i32x16, _mm512_set1_epi32(3));
    __m512i normal_mantissa_i32x16 = _mm512_mask_blend_epi32(overflow_m16, f32_mantissa_i32x16,
                                                             _mm512_set1_epi32(0x07));
    __m512i normal_e2m3_i32x16 = _mm512_ternarylogic_epi32(_mm512_slli_epi32(sign_i32x16, 5),
                                                           _mm512_slli_epi32(clamped_exponent_i32x16, 3),
                                                           normal_mantissa_i32x16, 0xFE); // a | b | c

    // Subnormal path: mantissa = round(abs_f32 * 8)
    // If mantissa rounds to 8 or higher, promote to first normal (exp_field=1, mantissa=0) = 0x08
    __m512 abs_f32x16 = _mm512_and_ps(f32x16, _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF)));
    __m512 scaled_f32x16 = _mm512_mul_ps(abs_f32x16, _mm512_set1_ps(8.0f));
    __m512i subnorm_mantissa_i32x16 = _mm512_cvtps_epi32(scaled_f32x16);
    __mmask16 promotes_to_normal_m16 = _mm512_cmpgt_epi32_mask(subnorm_mantissa_i32x16, _mm512_set1_epi32(7));
    subnorm_mantissa_i32x16 = _mm512_min_epi32(subnorm_mantissa_i32x16, _mm512_set1_epi32(7));
    subnorm_mantissa_i32x16 = _mm512_max_epi32(subnorm_mantissa_i32x16, _mm512_setzero_si512());
    __m512i subnorm_e2m3_i32x16 = _mm512_or_si512(_mm512_slli_epi32(sign_i32x16, 5), subnorm_mantissa_i32x16);
    // When mantissa rounds to 8, use first normal value (0x08) instead of clamped subnormal
    __m512i first_normal_e2m3_i32x16 = _mm512_or_si512(_mm512_slli_epi32(sign_i32x16, 5), _mm512_set1_epi32(0x08));
    subnorm_e2m3_i32x16 = _mm512_mask_blend_epi32(promotes_to_normal_m16, subnorm_e2m3_i32x16,
                                                  first_normal_e2m3_i32x16);

    // Blend: use subnormal result when exp <= 0, else normal
    __m512i e2m3_i32x16 = _mm512_mask_blend_epi32(is_subnormal_m16, normal_e2m3_i32x16, subnorm_e2m3_i32x16);

    // Pack 16 i32s to 16 unsigned i8s via AVX-512 cvtepi32_epi8
    return _mm512_cvtepi32_epi8(e2m3_i32x16);
}

/** Convert 16x f32 → 16x e3m2 via bit manipulation (AVX-512). E3M2 format: S EEE MM (bias=3).
 *  Handles normal, subnormal, and overflow cases. Subnormals (f32_exp ≤ 124): mantissa =
 *  round(abs_f32 * 16), clamped to [0,3]. */
NUMKONG_INLINE __m128i nk_f32x16_to_e3m2x16_skylake_(__m512 f32x16) {
    __m512i bits_i32x16 = _mm512_castps_si512(f32x16);
    __m512i sign_i32x16 = _mm512_srli_epi32(bits_i32x16, 31);
    __m512i f32_exponent_i32x16 = _mm512_and_si512(_mm512_srli_epi32(bits_i32x16, 23), _mm512_set1_epi32(0xFF));

    // Round mantissa from 23 to 2 bits using RNE (round to nearest, ties to even)
    __m512i significand_i32x16 = _mm512_or_si512(_mm512_and_si512(bits_i32x16, _mm512_set1_epi32(0x007FFFFF)),
                                                 _mm512_set1_epi32(0x00800000)); // (a & mask) | implicit_one
    __m512i lsb_i32x16 = _mm512_and_si512(_mm512_srli_epi32(significand_i32x16, 21), _mm512_set1_epi32(1));
    __m512i rounding_bias_i32x16 = _mm512_add_epi32(_mm512_set1_epi32(0x000FFFFF), lsb_i32x16);
    __m512i rounded_sig_i32x16 = _mm512_add_epi32(significand_i32x16, rounding_bias_i32x16);
    __m512i carry_i32x16 = _mm512_srli_epi32(rounded_sig_i32x16, 24); // Carry into exponent if bit 24 set
    __m512i f32_mantissa_i32x16 = _mm512_and_si512(_mm512_srli_epi32(rounded_sig_i32x16, 21), _mm512_set1_epi32(0x03));
    // If carry, mantissa becomes 0 (we rounded up to next power of 2)
    f32_mantissa_i32x16 = _mm512_andnot_si512(_mm512_slli_epi32(carry_i32x16, 31), f32_mantissa_i32x16);
    __m512i e3m2_exponent_i32x16 = _mm512_sub_epi32(_mm512_add_epi32(f32_exponent_i32x16, carry_i32x16),
                                                    _mm512_set1_epi32(124));

    // Detect underflow (exp <= 0, maps to subnormal/zero) and overflow (exp > 7)
    __mmask16 is_subnormal_m16 = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32(1), e3m2_exponent_i32x16);
    __mmask16 overflow_m16 = _mm512_cmpgt_epi32_mask(e3m2_exponent_i32x16, _mm512_set1_epi32(7));

    // Normal path: clamp exp to [1,7], extract mantissa bits
    __m512i clamped_exponent_i32x16 = _mm512_max_epi32(e3m2_exponent_i32x16, _mm512_set1_epi32(1));
    clamped_exponent_i32x16 = _mm512_min_epi32(clamped_exponent_i32x16, _mm512_set1_epi32(7));
    __m512i normal_mantissa_i32x16 = _mm512_mask_blend_epi32(overflow_m16, f32_mantissa_i32x16,
                                                             _mm512_set1_epi32(0x03));
    __m512i normal_e3m2_i32x16 = _mm512_ternarylogic_epi32(_mm512_slli_epi32(sign_i32x16, 5),
                                                           _mm512_slli_epi32(clamped_exponent_i32x16, 2),
                                                           normal_mantissa_i32x16, 0xFE); // a | b | c

    // Subnormal path: mantissa = round(abs_f32 * 16)
    // If mantissa rounds to 4 or higher, promote to first normal (exp_field=1, mantissa=0) = 0x04
    __m512 abs_f32x16 = _mm512_and_ps(f32x16, _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF)));
    __m512 scaled_f32x16 = _mm512_mul_ps(abs_f32x16, _mm512_set1_ps(16.0f));
    __m512i subnorm_mantissa_i32x16 = _mm512_cvtps_epi32(scaled_f32x16);
    __mmask16 promotes_to_normal_m16 = _mm512_cmpgt_epi32_mask(subnorm_mantissa_i32x16, _mm512_set1_epi32(3));
    subnorm_mantissa_i32x16 = _mm512_min_epi32(subnorm_mantissa_i32x16, _mm512_set1_epi32(3));
    subnorm_mantissa_i32x16 = _mm512_max_epi32(subnorm_mantissa_i32x16, _mm512_setzero_si512());
    __m512i subnorm_e3m2_i32x16 = _mm512_or_si512(_mm512_slli_epi32(sign_i32x16, 5), subnorm_mantissa_i32x16);
    // When mantissa rounds to 4, use first normal value (0x04) instead of clamped subnormal
    __m512i first_normal_e3m2_i32x16 = _mm512_or_si512(_mm512_slli_epi32(sign_i32x16, 5), _mm512_set1_epi32(0x04));
    subnorm_e3m2_i32x16 = _mm512_mask_blend_epi32(promotes_to_normal_m16, subnorm_e3m2_i32x16,
                                                  first_normal_e3m2_i32x16);

    // Blend: use subnormal result when exp <= 0, else normal
    __m512i e3m2_i32x16 = _mm512_mask_blend_epi32(is_subnormal_m16, normal_e3m2_i32x16, subnorm_e3m2_i32x16);

    // Pack 16 i32s to 16 unsigned i8s via AVX-512 cvtepi32_epi8
    return _mm512_cvtepi32_epi8(e3m2_i32x16);
}

/** Convert 16x f32 → 16x e4m3 via bit manipulation (AVX-512). E4M3 format: S EEEE MMM (bias=7).
 *  Handles normal, subnormal, and overflow cases. Subnormals (f32_exp ≤ 120): mantissa =
 *  round(abs_f32 * 512), clamped to [0,7]. */
NUMKONG_INLINE __m128i nk_f32x16_to_e4m3x16_skylake_(__m512 f32x16) {
    __m512i bits_i32x16 = _mm512_castps_si512(f32x16);
    __m512i sign_i32x16 = _mm512_srli_epi32(bits_i32x16, 31);
    __m512i f32_exponent_i32x16 = _mm512_and_si512(_mm512_srli_epi32(bits_i32x16, 23), _mm512_set1_epi32(0xFF));

    // Round mantissa from 23 to 3 bits using RNE (round to nearest, ties to even)
    // RNE trick: add (half - 1 + lsb) where lsb is the bit that will become the new lsb after shift
    __m512i significand_i32x16 = _mm512_or_si512(_mm512_and_si512(bits_i32x16, _mm512_set1_epi32(0x007FFFFF)),
                                                 _mm512_set1_epi32(0x00800000)); // (a & mask) | implicit_one
    __m512i lsb_i32x16 = _mm512_and_si512(_mm512_srli_epi32(significand_i32x16, 20), _mm512_set1_epi32(1));
    __m512i rounding_bias_i32x16 = _mm512_add_epi32(_mm512_set1_epi32(0x0007FFFF), lsb_i32x16);
    __m512i rounded_sig_i32x16 = _mm512_add_epi32(significand_i32x16, rounding_bias_i32x16);
    __m512i carry_i32x16 = _mm512_srli_epi32(rounded_sig_i32x16, 24); // Carry into exponent if bit 24 set
    __m512i f32_mantissa_i32x16 = _mm512_and_si512(_mm512_srli_epi32(rounded_sig_i32x16, 20), _mm512_set1_epi32(0x07));
    // If carry, mantissa becomes 0 (we rounded up to next power of 2)
    f32_mantissa_i32x16 = _mm512_andnot_si512(_mm512_slli_epi32(carry_i32x16, 31), f32_mantissa_i32x16);
    __m512i e4m3_exponent_i32x16 = _mm512_sub_epi32(_mm512_add_epi32(f32_exponent_i32x16, carry_i32x16),
                                                    _mm512_set1_epi32(120));

    // Detect underflow (exp <= 0, maps to subnormal/zero) and overflow (exp > 15)
    __mmask16 is_subnormal_m16 = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32(1), e4m3_exponent_i32x16);
    __mmask16 overflow_m16 = _mm512_cmpgt_epi32_mask(e4m3_exponent_i32x16, _mm512_set1_epi32(15));

    // Normal path: clamp exp to [1,15], extract mantissa bits
    // e4m3FN quirk: exp=15 with mantissa=7 is NaN (0x7F), so clamp mantissa to 6 when exp=15.
    __m512i clamped_exponent_i32x16 = _mm512_max_epi32(e4m3_exponent_i32x16, _mm512_set1_epi32(1));
    clamped_exponent_i32x16 = _mm512_min_epi32(clamped_exponent_i32x16, _mm512_set1_epi32(15));
    __mmask16 is_max_exponent_m16 = _mm512_cmpeq_epi32_mask(clamped_exponent_i32x16, _mm512_set1_epi32(15));
    __m512i max_mantissa_i32x16 = _mm512_mask_blend_epi32(is_max_exponent_m16, _mm512_set1_epi32(7),
                                                          _mm512_set1_epi32(6));
    __m512i normal_mantissa_i32x16 = _mm512_min_epi32(f32_mantissa_i32x16, max_mantissa_i32x16);
    normal_mantissa_i32x16 = _mm512_mask_blend_epi32(overflow_m16, normal_mantissa_i32x16, _mm512_set1_epi32(0x06));
    __m512i normal_e4m3_i32x16 = _mm512_ternarylogic_epi32(_mm512_slli_epi32(sign_i32x16, 7),
                                                           _mm512_slli_epi32(clamped_exponent_i32x16, 3),
                                                           normal_mantissa_i32x16, 0xFE); // a | b | c

    // Subnormal path: mantissa = round(abs_f32 * 512)
    // If mantissa rounds to 8 or higher, promote to first normal (exp_field=1, mantissa=0) = 0x08
    __m512 abs_f32x16 = _mm512_and_ps(f32x16, _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF)));
    __m512 scaled_f32x16 = _mm512_mul_ps(abs_f32x16, _mm512_set1_ps(512.0f));
    __m512i subnorm_mantissa_i32x16 = _mm512_cvtps_epi32(scaled_f32x16);
    __mmask16 promotes_to_normal_m16 = _mm512_cmpgt_epi32_mask(subnorm_mantissa_i32x16, _mm512_set1_epi32(7));
    subnorm_mantissa_i32x16 = _mm512_min_epi32(subnorm_mantissa_i32x16, _mm512_set1_epi32(7));
    subnorm_mantissa_i32x16 = _mm512_max_epi32(subnorm_mantissa_i32x16, _mm512_setzero_si512());
    __m512i subnorm_e4m3_i32x16 = _mm512_or_si512(_mm512_slli_epi32(sign_i32x16, 7), subnorm_mantissa_i32x16);
    // When mantissa rounds to 8, use first normal value (0x08) instead of clamped subnormal
    __m512i first_normal_e4m3_i32x16 = _mm512_or_si512(_mm512_slli_epi32(sign_i32x16, 7), _mm512_set1_epi32(0x08));
    subnorm_e4m3_i32x16 = _mm512_mask_blend_epi32(promotes_to_normal_m16, subnorm_e4m3_i32x16,
                                                  first_normal_e4m3_i32x16);

    // Blend: use subnormal result when exp <= 0, else normal
    __m512i e4m3_i32x16 = _mm512_mask_blend_epi32(is_subnormal_m16, normal_e4m3_i32x16, subnorm_e4m3_i32x16);
    // NaNs overflowed to 0x7E above, and setting every magnitude bit makes them the 0x7F NaN
    __mmask16 is_nan_m16 = _mm512_cmp_ps_mask(f32x16, f32x16, _CMP_UNORD_Q);
    e4m3_i32x16 = _mm512_mask_or_epi32(e4m3_i32x16, is_nan_m16, e4m3_i32x16, _mm512_set1_epi32(0x7F));

    // Pack 16 i32s to 16 unsigned i8s via AVX-512 cvtepi32_epi8
    return _mm512_cvtepi32_epi8(e4m3_i32x16);
}

/** Convert 16x f32 → 16x e5m2 via bit manipulation (AVX-512). E5M2 format: S EEEEE MM (bias=15).
 *  Handles normal, subnormal, and overflow cases, rounding the mantissa to nearest even. */
NUMKONG_INLINE __m128i nk_f32x16_to_e5m2x16_skylake_(__m512 f32x16) {
    __m512i bits_i32x16 = _mm512_castps_si512(f32x16);
    __m512i sign_i32x16 = _mm512_srli_epi32(bits_i32x16, 31);
    __m512i f32_exponent_i32x16 = _mm512_and_si512(_mm512_srli_epi32(bits_i32x16, 23), _mm512_set1_epi32(0xFF));

    // Round mantissa from 23 to 2 bits using RNE (round to nearest, ties to even)
    // RNE trick: add (half - 1 + lsb) where lsb is the bit that will become the new lsb after shift
    __m512i significand_i32x16 = _mm512_or_si512(_mm512_and_si512(bits_i32x16, _mm512_set1_epi32(0x007FFFFF)),
                                                 _mm512_set1_epi32(0x00800000)); // (a & mask) | implicit_one
    __m512i lsb_i32x16 = _mm512_and_si512(_mm512_srli_epi32(significand_i32x16, 21), _mm512_set1_epi32(1));
    __m512i rounding_bias_i32x16 = _mm512_add_epi32(_mm512_set1_epi32(0x000FFFFF), lsb_i32x16); // half = 0x100000
    __m512i rounded_sig_i32x16 = _mm512_add_epi32(significand_i32x16, rounding_bias_i32x16);
    __m512i carry_i32x16 = _mm512_srli_epi32(rounded_sig_i32x16, 24); // Carry into exponent if bit 24 set
    __m512i f32_mantissa_i32x16 = _mm512_and_si512(_mm512_srli_epi32(rounded_sig_i32x16, 21), _mm512_set1_epi32(0x03));
    // If carry, mantissa becomes 0 (we rounded up to next power of 2)
    f32_mantissa_i32x16 = _mm512_andnot_si512(_mm512_slli_epi32(carry_i32x16, 31), f32_mantissa_i32x16);
    __m512i e5m2_exponent_i32x16 = _mm512_sub_epi32(_mm512_add_epi32(f32_exponent_i32x16, carry_i32x16),
                                                    _mm512_set1_epi32(112));

    // Detect subnormal (exp <= 0) and overflow (exp ≥ 31, where only infinity and NaN live)
    __mmask16 is_subnormal_m16 = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32(1), e5m2_exponent_i32x16);
    __mmask16 overflow_m16 = _mm512_cmpgt_epi32_mask(e5m2_exponent_i32x16, _mm512_set1_epi32(30));

    // Normal path: clamp exp to [1,31], on overflow return infinity (exp=31, mantissa=0 = 0x7C)
    __m512i clamped_exponent_i32x16 = _mm512_max_epi32(e5m2_exponent_i32x16, _mm512_set1_epi32(1));
    clamped_exponent_i32x16 = _mm512_min_epi32(clamped_exponent_i32x16, _mm512_set1_epi32(31));
    __m512i normal_mantissa_i32x16 = _mm512_mask_blend_epi32(overflow_m16, f32_mantissa_i32x16, _mm512_setzero_si512());
    __m512i normal_e5m2_i32x16 = _mm512_ternarylogic_epi32(_mm512_slli_epi32(sign_i32x16, 7),
                                                           _mm512_slli_epi32(clamped_exponent_i32x16, 2),
                                                           normal_mantissa_i32x16, 0xFE); // a | b | c

    // Subnormal path: mantissa = round(abs_f32 * 65536)
    // If mantissa rounds to 4 or higher, promote to first normal (exp_field=1, mantissa=0) = 0x04
    __m512 abs_f32x16 = _mm512_and_ps(f32x16, _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF)));
    __m512 scaled_f32x16 = _mm512_mul_ps(abs_f32x16, _mm512_set1_ps(65536.0f));
    __m512i subnorm_mantissa_i32x16 = _mm512_cvtps_epi32(scaled_f32x16);
    __mmask16 promotes_to_normal_m16 = _mm512_cmpgt_epi32_mask(subnorm_mantissa_i32x16, _mm512_set1_epi32(3));
    subnorm_mantissa_i32x16 = _mm512_min_epi32(subnorm_mantissa_i32x16, _mm512_set1_epi32(3));
    subnorm_mantissa_i32x16 = _mm512_max_epi32(subnorm_mantissa_i32x16, _mm512_setzero_si512());
    __m512i subnorm_e5m2_i32x16 = _mm512_or_si512(_mm512_slli_epi32(sign_i32x16, 7), subnorm_mantissa_i32x16);
    // When mantissa rounds to 4, use first normal value (0x04) instead of clamped subnormal
    __m512i first_normal_e5m2_i32x16 = _mm512_or_si512(_mm512_slli_epi32(sign_i32x16, 7), _mm512_set1_epi32(0x04));
    subnorm_e5m2_i32x16 = _mm512_mask_blend_epi32(promotes_to_normal_m16, subnorm_e5m2_i32x16,
                                                  first_normal_e5m2_i32x16);

    // Blend: use subnormal result when exp <= 0
    __m512i e5m2_i32x16 = _mm512_mask_blend_epi32(is_subnormal_m16, normal_e5m2_i32x16, subnorm_e5m2_i32x16);
    // NaNs overflowed to 0x7C above, and the low mantissa bit makes them the 0x7D NaN
    __mmask16 is_nan_m16 = _mm512_cmp_ps_mask(f32x16, f32x16, _CMP_UNORD_Q);
    e5m2_i32x16 = _mm512_mask_or_epi32(e5m2_i32x16, is_nan_m16, e5m2_i32x16, _mm512_set1_epi32(0x7D));

    // Pack 16 i32s to 16 unsigned i8s via AVX-512 cvtepi32_epi8
    return _mm512_cvtepi32_epi8(e5m2_i32x16);
}

NUMKONG_INLINE __m512 nk_i8x16_to_f32x16_skylake_(__m128i i8x16) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i8x16));
}
NUMKONG_INLINE __m512 nk_u8x16_to_f32x16_skylake_(__m128i u8x16) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(u8x16));
}
NUMKONG_INLINE __m512 nk_i16x16_to_f32x16_skylake_(__m256i i16x16) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(i16x16));
}
NUMKONG_INLINE __m512 nk_u16x16_to_f32x16_skylake_(__m256i u16x16) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(u16x16));
}

NUMKONG_INLINE __m128i nk_f32x16_to_i8x16_skylake_(__m512 f32x16) {
    __mmask16 ordered_m16 = _mm512_cmp_ps_mask(f32x16, f32x16, _CMP_ORD_Q);
    __m512 clamped_f32x16 = _mm512_min_ps(_mm512_max_ps(f32x16, _mm512_set1_ps(-128.0f)), _mm512_set1_ps(127.0f));
    return _mm512_cvtsepi32_epi8(_mm512_maskz_cvtps_epi32(ordered_m16, clamped_f32x16));
}
NUMKONG_INLINE __m128i nk_f32x16_to_u8x16_skylake_(__m512 f32x16) {
    __m512 clamped_f32x16 = _mm512_min_ps(_mm512_max_ps(f32x16, _mm512_setzero_ps()), _mm512_set1_ps(255.0f));
    return _mm512_cvtusepi32_epi8(_mm512_cvtps_epu32(clamped_f32x16));
}
NUMKONG_INLINE __m256i nk_f32x16_to_i16x16_skylake_(__m512 f32x16) {
    __mmask16 ordered_m16 = _mm512_cmp_ps_mask(f32x16, f32x16, _CMP_ORD_Q);
    __m512 clamped_f32x16 = _mm512_min_ps(_mm512_max_ps(f32x16, _mm512_set1_ps(-32768.0f)), _mm512_set1_ps(32767.0f));
    return _mm512_cvtsepi32_epi16(_mm512_maskz_cvtps_epi32(ordered_m16, clamped_f32x16));
}
NUMKONG_INLINE __m256i nk_f32x16_to_u16x16_skylake_(__m512 f32x16) {
    __m512 clamped_f32x16 = _mm512_min_ps(_mm512_max_ps(f32x16, _mm512_setzero_ps()), _mm512_set1_ps(65535.0f));
    return _mm512_cvtusepi32_epi16(_mm512_cvtps_epu32(clamped_f32x16));
}

NUMKONG_INLINE __m512i nk_u8x8_to_u64x8_skylake_(__m128i u8x8) { return _mm512_cvtepu8_epi64(u8x8); }
NUMKONG_INLINE __m512i nk_u16x8_to_u64x8_skylake_(__m128i u16x8) { return _mm512_cvtepu16_epi64(u16x8); }
NUMKONG_INLINE __m512i nk_u32x8_to_u64x8_skylake_(__m256i u32x8) { return _mm512_cvtepu32_epi64(u32x8); }

NUMKONG_INLINE __m128i nk_u64x8_to_u8x8_skylake_(__m512i u64x8) {
    __m512i clamped_u64x8 = _mm512_min_epu64(u64x8, _mm512_set1_epi64(255));
    return _mm512_cvtepi64_epi8(clamped_u64x8);
}
NUMKONG_INLINE __m128i nk_u64x8_to_u16x8_skylake_(__m512i u64x8) {
    __m512i clamped_u64x8 = _mm512_min_epu64(u64x8, _mm512_set1_epi64(65535));
    return _mm512_cvtepi64_epi16(clamped_u64x8);
}
NUMKONG_INLINE __m256i nk_u64x8_to_u32x8_skylake_(__m512i u64x8) {
    __m512i clamped_u64x8 = _mm512_min_epu64(u64x8, _mm512_set1_epi64(0xFFFFFFFFULL));
    return _mm512_cvtepi64_epi32(clamped_u64x8);
}

NUMKONG_INLINE __m512i nk_i8x8_to_i64x8_skylake_(__m128i i8x8) { return _mm512_cvtepi8_epi64(i8x8); }
NUMKONG_INLINE __m512i nk_i16x8_to_i64x8_skylake_(__m128i i16x8) { return _mm512_cvtepi16_epi64(i16x8); }
NUMKONG_INLINE __m512i nk_i32x8_to_i64x8_skylake_(__m256i i32x8) { return _mm512_cvtepi32_epi64(i32x8); }
NUMKONG_INLINE __m512i nk_u8x8_to_i64x8_skylake_(__m128i u8x8) { return _mm512_cvtepu8_epi64(u8x8); }
NUMKONG_INLINE __m512i nk_u16x8_to_i64x8_skylake_(__m128i u16x8) { return _mm512_cvtepu16_epi64(u16x8); }
NUMKONG_INLINE __m512i nk_u32x8_to_i64x8_skylake_(__m256i u32x8) { return _mm512_cvtepu32_epi64(u32x8); }

NUMKONG_INLINE __m128i nk_i64x8_to_i8x8_skylake_(__m512i i64x8) {
    __m512i clamped_i64x8 = _mm512_max_epi64(_mm512_min_epi64(i64x8, _mm512_set1_epi64(127)), _mm512_set1_epi64(-128));
    return _mm512_cvtepi64_epi8(clamped_i64x8);
}
NUMKONG_INLINE __m128i nk_i64x8_to_u8x8_skylake_(__m512i i64x8) {
    __m512i clamped_i64x8 = _mm512_max_epi64(_mm512_min_epi64(i64x8, _mm512_set1_epi64(255)), _mm512_setzero_si512());
    return _mm512_cvtepi64_epi8(clamped_i64x8);
}
NUMKONG_INLINE __m128i nk_i64x8_to_i16x8_skylake_(__m512i i64x8) {
    __m512i clamped_i64x8 = _mm512_max_epi64(_mm512_min_epi64(i64x8, _mm512_set1_epi64(32767)),
                                             _mm512_set1_epi64(-32768));
    return _mm512_cvtepi64_epi16(clamped_i64x8);
}
NUMKONG_INLINE __m128i nk_i64x8_to_u16x8_skylake_(__m512i i64x8) {
    __m512i clamped_i64x8 = _mm512_max_epi64(_mm512_min_epi64(i64x8, _mm512_set1_epi64(65535)), _mm512_setzero_si512());
    return _mm512_cvtepi64_epi16(clamped_i64x8);
}
NUMKONG_INLINE __m256i nk_i64x8_to_i32x8_skylake_(__m512i i64x8) {
    __m512i clamped_i64x8 = _mm512_max_epi64(_mm512_min_epi64(i64x8, _mm512_set1_epi64(NUMKONG_I32_MAX)),
                                             _mm512_set1_epi64(NUMKONG_I32_MIN));
    return _mm512_cvtepi64_epi32(clamped_i64x8);
}
NUMKONG_INLINE __m256i nk_i64x8_to_u32x8_skylake_(__m512i i64x8) {
    __m512i clamped_i64x8 = _mm512_max_epi64(_mm512_min_epi64(i64x8, _mm512_set1_epi64(NUMKONG_U32_MAX)),
                                             _mm512_setzero_si512());
    return _mm512_cvtepi64_epi32(clamped_i64x8);
}

NUMKONG_INLINE __m512d nk_f32x8_to_f64x8_skylake_(__m256 f32x8) { return _mm512_cvtps_pd(f32x8); }
NUMKONG_INLINE __m512d nk_i32x8_to_f64x8_skylake_(__m256i i32x8) { return _mm512_cvtepi32_pd(i32x8); }
NUMKONG_INLINE __m512d nk_u32x8_to_f64x8_skylake_(__m256i u32x8) { return _mm512_cvtepu32_pd(u32x8); }

NUMKONG_INLINE __m256 nk_f64x8_to_f32x8_skylake_(__m512d f64x8) { return _mm512_cvtpd_ps(f64x8); }
NUMKONG_INLINE __m256i nk_f64x8_to_i32x8_skylake_(__m512d f64x8) {
    __mmask8 ordered_m8 = _mm512_cmp_pd_mask(f64x8, f64x8, _CMP_ORD_Q);
    __m512d clamped_f64x8 = _mm512_min_pd(_mm512_max_pd(f64x8, _mm512_set1_pd((double)NUMKONG_I32_MIN)),
                                          _mm512_set1_pd((double)NUMKONG_I32_MAX));
    return _mm512_maskz_cvtpd_epi32(ordered_m8, clamped_f64x8);
}
NUMKONG_INLINE __m256i nk_f64x8_to_u32x8_skylake_(__m512d f64x8) {
    __m512d clamped_f64x8 = _mm512_min_pd(_mm512_max_pd(f64x8, _mm512_setzero_pd()),
                                          _mm512_set1_pd((double)NUMKONG_U32_MAX));
    return _mm512_cvtpd_epu32(clamped_f64x8);
}

/**
 *  @brief Convert 64x E2M3 → 64x I8 using VPSHUFB LUT (Skylake AVX-512).
 *
 *  E2M3 format: [sign:1][magnitude:5] where magnitude indexes a 32-entry LUT
 *  that produces the scaled integer value. Sign bit negates the result.
 *  The 32-entry LUT is split into two 16-entry halves for VPSHUFB (which
 *  indexes within 16-byte lanes). Bit 4 of the magnitude selects the half.
 */
NUMKONG_INLINE __m512i nk_e2m3x64_to_i8x64_skylake_(__m512i raw_i8x64) {
    // lut_magnitude[0..15]  = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30}
    // lut_magnitude[16..31] = {32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120}
    // _mm512_set4_epi32(d3, d2, d1, d0) fills bytes [0..3]=d0, [4..7]=d1, [8..11]=d2, [12..15]=d3
    // per 128-bit lane, matching VPSHUFB's per-lane indexing.
    __m512i lut_low_i8x64 = _mm512_set4_epi32( //
        0x1E1C1A18, 0x16141210, 0x0E0C0A08, 0x06040200);
    __m512i lut_high_i8x64 = _mm512_set4_epi32( //
        0x78706860, 0x58504840, 0x3C383430, 0x2C282420);

    __m512i magnitude_i8x64 = _mm512_and_si512(raw_i8x64, _mm512_set1_epi8(0x1F));
    __m512i index_i8x64 = _mm512_and_si512(magnitude_i8x64, _mm512_set1_epi8(0x0F));

    __m512i value_low_i8x64 = _mm512_shuffle_epi8(lut_low_i8x64, index_i8x64);
    __m512i value_high_i8x64 = _mm512_shuffle_epi8(lut_high_i8x64, index_i8x64);

    // Select high half when bit 4 of magnitude is set (magnitude >= 16)
    __mmask64 use_high_mask_m64 = _mm512_test_epi8_mask(magnitude_i8x64, _mm512_set1_epi8(0x10));
    __m512i value_i8x64 = _mm512_mask_blend_epi8(use_high_mask_m64, value_low_i8x64, value_high_i8x64);

    // Negate if sign bit (bit 5) is set
    __mmask64 sign_mask_m64 = _mm512_test_epi8_mask(raw_i8x64, _mm512_set1_epi8(0x20));
    __m512i negated_i8x64 = _mm512_sub_epi8(_mm512_setzero_si512(), value_i8x64);
    return _mm512_mask_blend_epi8(sign_mask_m64, value_i8x64, negated_i8x64);
}

#pragma endregion Vectorized Conversions

#pragma region Converting Loads and Stores

/** Load 16 f16 values and convert to 16 f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_load_f16x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst) {
    dst->zmm_ps = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)src));
}

/** Partial load of up to 16 f16 values with conversion to f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_partial_load_f16x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    nk_b256_vec_t f16_partial;
    nk_partial_load_b16x16_skylake_(src, &f16_partial, n);
    dst->zmm_ps = _mm512_cvtph_ps(f16_partial.ymm);
}

/** Load 16 bf16 values and convert to 16 f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_load_bf16x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst) {
    dst->zmm_ps = nk_bf16x16_to_f32x16_skylake_(_mm256_loadu_si256((__m256i const *)src));
}

/** Partial load of up to 16 bf16 values with conversion to f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_partial_load_bf16x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    nk_b256_vec_t bf16_partial;
    nk_partial_load_b16x16_skylake_(src, &bf16_partial, n);
    dst->zmm_ps = nk_bf16x16_to_f32x16_skylake_(bf16_partial.ymm);
}

/** Load 16 e4m3 values and convert to 16 f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_load_e4m3x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst) {
    dst->zmm_ps = nk_e4m3x16_to_f32x16_skylake_(_mm_loadu_si128((__m128i const *)src));
}

/** Partial load of up to 16 e4m3 values with conversion to f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_partial_load_e4m3x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t e4m3_partial;
    nk_partial_load_b8x16_skylake_(src, &e4m3_partial, n);
    dst->zmm_ps = nk_e4m3x16_to_f32x16_skylake_(e4m3_partial.xmm);
}

/** Load 16 e4m3 values and convert to 16 f16 (Skylake AVX-512BW). */
NUMKONG_INLINE void nk_load_e4m3x16_to_f16x16_skylake_(void const *src, nk_b256_vec_t *dst) {
    dst->ymm = nk_e4m3x16_to_f16x16_skylake_(_mm_loadu_si128((__m128i const *)src));
}

/** Partial load of up to 16 e4m3 values with conversion to f16 (Skylake AVX-512BW). */
NUMKONG_INLINE void nk_partial_load_e4m3x16_to_f16x16_skylake_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t e4m3_partial;
    nk_partial_load_b8x16_skylake_(src, &e4m3_partial, n);
    dst->ymm = nk_e4m3x16_to_f16x16_skylake_(e4m3_partial.xmm);
}

/** Partial load of up to 16 e5m2 values with conversion to f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_partial_load_e5m2x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t e5m2_partial;
    nk_partial_load_b8x16_skylake_(src, &e5m2_partial, n);
    dst->zmm_ps = nk_e5m2x16_to_f32x16_skylake_(e5m2_partial.xmm);
}

/** Partial load of up to 16 e2m3 values with conversion to f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_partial_load_e2m3x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t e2m3_partial;
    nk_partial_load_b8x16_skylake_(src, &e2m3_partial, n);
    dst->zmm_ps = nk_e2m3x16_to_f32x16_skylake_(e2m3_partial.xmm);
}

/** Partial load of up to 16 e3m2 values with conversion to f32 (Skylake AVX-512). */
NUMKONG_INLINE void nk_partial_load_e3m2x16_to_f32x16_skylake_(void const *src, nk_b512_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t e3m2_partial;
    nk_partial_load_b8x16_skylake_(src, &e3m2_partial, n);
    dst->zmm_ps = nk_e3m2x16_to_f32x16_skylake_(e3m2_partial.xmm);
}

#pragma endregion Converting Loads and Stores

#pragma region Public API

/** Converts @p n elements between any two dtypes through the F32, I32 or F64 hub that fits them. */
NUMKONG_OUTLINED void nk_cast_elementwise_skylake_(void const *from, nk_dtype_t from_type, nk_size_t n, void *to,
                                                   nk_dtype_t to_type) {
    // Same-type fast path
    if (from_type == to_type) {
        nk_size_t size_bits = nk_dtype_bits(from_type);
        nk_size_t bytes = n * size_bits / 8;
        nk_u8_t const *source = (nk_u8_t const *)from;
        nk_u8_t *target = (nk_u8_t *)to;
        for (; bytes; bytes -= bytes < 64 ? bytes : 64, source += 64, target += 64) {
            __mmask64 mask_m64 = bytes < 64 ? _bzhi_u64(~0ULL, (unsigned int)bytes) : ~0ULL;
            _mm512_mask_storeu_epi8(target, mask_m64, _mm512_maskz_loadu_epi8(mask_m64, source));
        }
        return;
    }

    // Type classification for hub selection
    int from_f32_hub = (from_type == nk_f32_k || from_type == nk_f16_k || from_type == nk_bf16_k ||
                        from_type == nk_e4m3_k || from_type == nk_e5m2_k || from_type == nk_e2m3_k ||
                        from_type == nk_e3m2_k || from_type == nk_i8_k || from_type == nk_u8_k ||
                        from_type == nk_i16_k || from_type == nk_u16_k);
    int to_f32_hub = (to_type == nk_f32_k || to_type == nk_f16_k || to_type == nk_bf16_k || to_type == nk_e4m3_k ||
                      to_type == nk_e5m2_k || to_type == nk_e2m3_k || to_type == nk_e3m2_k || to_type == nk_i8_k ||
                      to_type == nk_u8_k || to_type == nk_i16_k || to_type == nk_u16_k);
    int from_unsigned = (from_type == nk_u8_k || from_type == nk_u16_k || from_type == nk_u32_k ||
                         from_type == nk_u64_k);
    int to_unsigned = (to_type == nk_u8_k || to_type == nk_u16_k || to_type == nk_u32_k || to_type == nk_u64_k);
    int from_signed = (from_type == nk_i8_k || from_type == nk_i16_k || from_type == nk_i32_k || from_type == nk_i64_k);
    int to_signed = (to_type == nk_i8_k || to_type == nk_i16_k || to_type == nk_i32_k || to_type == nk_i64_k);
    int from_f64 = (from_type == nk_f64_k);
    int to_f64 = (to_type == nk_f64_k);

    nk_u8_t const *from_ptr = (nk_u8_t const *)from;
    nk_u8_t *to_ptr = (nk_u8_t *)to;

    // Hub 1: f32x16 - float types + small integers (16 elements/batch)
    if (from_f32_hub && to_f32_hub) {
        nk_size_t from_bytes = nk_size_divide_round_up_(nk_dtype_bits(from_type), NUMKONG_BITS_PER_BYTE);
        nk_size_t to_bytes = nk_size_divide_round_up_(nk_dtype_bits(to_type), NUMKONG_BITS_PER_BYTE);
        while (n > 0) {
            nk_size_t batch = n < 16 ? n : 16;
            __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)batch);
            __m512 hub_f32x16;

            // Upcast to f32x16
            if (from_type == nk_f32_k) hub_f32x16 = _mm512_maskz_loadu_ps(mask_m16, from_ptr);
            else if (from_type == nk_f16_k) hub_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask_m16, from_ptr));
            else if (from_type == nk_bf16_k)
                hub_f32x16 = nk_bf16x16_to_f32x16_skylake_(_mm256_maskz_loadu_epi16(mask_m16, from_ptr));
            else if (from_type == nk_e4m3_k)
                hub_f32x16 = nk_e4m3x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, from_ptr));
            else if (from_type == nk_e5m2_k)
                hub_f32x16 = nk_e5m2x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, from_ptr));
            else if (from_type == nk_e2m3_k)
                hub_f32x16 = nk_e2m3x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, from_ptr));
            else if (from_type == nk_e3m2_k)
                hub_f32x16 = nk_e3m2x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, from_ptr));
            else if (from_type == nk_i8_k)
                hub_f32x16 = nk_i8x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, from_ptr));
            else if (from_type == nk_u8_k)
                hub_f32x16 = nk_u8x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, from_ptr));
            else if (from_type == nk_i16_k)
                hub_f32x16 = nk_i16x16_to_f32x16_skylake_(_mm256_maskz_loadu_epi16(mask_m16, from_ptr));
            else if (from_type == nk_u16_k)
                hub_f32x16 = nk_u16x16_to_f32x16_skylake_(_mm256_maskz_loadu_epi16(mask_m16, from_ptr));
            else hub_f32x16 = _mm512_setzero_ps();

            // Downcast from f32x16
            if (to_type == nk_f32_k) _mm512_mask_storeu_ps(to_ptr, mask_m16, hub_f32x16);
            else if (to_type == nk_f16_k)
                _mm256_mask_storeu_epi16(to_ptr, mask_m16, _mm512_cvtps_ph(hub_f32x16, _MM_FROUND_TO_NEAREST_INT));
            else if (to_type == nk_bf16_k)
                _mm256_mask_storeu_epi16(to_ptr, mask_m16, nk_f32x16_to_bf16x16_skylake_(hub_f32x16));
            else if (to_type == nk_e4m3_k)
                _mm_mask_storeu_epi8(to_ptr, mask_m16, nk_f32x16_to_e4m3x16_skylake_(hub_f32x16));
            else if (to_type == nk_e5m2_k)
                _mm_mask_storeu_epi8(to_ptr, mask_m16, nk_f32x16_to_e5m2x16_skylake_(hub_f32x16));
            else if (to_type == nk_e2m3_k)
                _mm_mask_storeu_epi8(to_ptr, mask_m16, nk_f32x16_to_e2m3x16_skylake_(hub_f32x16));
            else if (to_type == nk_e3m2_k)
                _mm_mask_storeu_epi8(to_ptr, mask_m16, nk_f32x16_to_e3m2x16_skylake_(hub_f32x16));
            else if (to_type == nk_i8_k)
                _mm_mask_storeu_epi8(to_ptr, mask_m16, nk_f32x16_to_i8x16_skylake_(hub_f32x16));
            else if (to_type == nk_u8_k)
                _mm_mask_storeu_epi8(to_ptr, mask_m16, nk_f32x16_to_u8x16_skylake_(hub_f32x16));
            else if (to_type == nk_i16_k)
                _mm256_mask_storeu_epi16(to_ptr, mask_m16, nk_f32x16_to_i16x16_skylake_(hub_f32x16));
            else if (to_type == nk_u16_k)
                _mm256_mask_storeu_epi16(to_ptr, mask_m16, nk_f32x16_to_u16x16_skylake_(hub_f32x16));

            from_ptr += batch * from_bytes;
            to_ptr += batch * to_bytes;
            n -= batch;
        }
        return;
    }

    // Hub 2: u64x8 - unsigned ↔ unsigned integers (8 elements/batch)
    if (from_unsigned && to_unsigned) {
        nk_size_t from_bytes = nk_size_divide_round_up_(nk_dtype_bits(from_type), NUMKONG_BITS_PER_BYTE);
        nk_size_t to_bytes = nk_size_divide_round_up_(nk_dtype_bits(to_type), NUMKONG_BITS_PER_BYTE);
        while (n > 0) {
            nk_size_t batch = n < 8 ? n : 8;
            __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)batch);
            __m512i hub_u64x8;

            // Upcast to u64x8
            if (from_type == nk_u8_k) hub_u64x8 = nk_u8x8_to_u64x8_skylake_(_mm_maskz_loadu_epi8(mask_m8, from_ptr));
            else if (from_type == nk_u16_k)
                hub_u64x8 = nk_u16x8_to_u64x8_skylake_(_mm_maskz_loadu_epi16(mask_m8, from_ptr));
            else if (from_type == nk_u32_k)
                hub_u64x8 = nk_u32x8_to_u64x8_skylake_(_mm256_maskz_loadu_epi32(mask_m8, from_ptr));
            else if (from_type == nk_u64_k) hub_u64x8 = _mm512_maskz_loadu_epi64(mask_m8, from_ptr);
            else hub_u64x8 = _mm512_setzero_si512();

            // Downcast from u64x8
            if (to_type == nk_u8_k) _mm_mask_storeu_epi8(to_ptr, mask_m8, nk_u64x8_to_u8x8_skylake_(hub_u64x8));
            else if (to_type == nk_u16_k) _mm_mask_storeu_epi16(to_ptr, mask_m8, nk_u64x8_to_u16x8_skylake_(hub_u64x8));
            else if (to_type == nk_u32_k)
                _mm256_mask_storeu_epi32(to_ptr, mask_m8, nk_u64x8_to_u32x8_skylake_(hub_u64x8));
            else if (to_type == nk_u64_k) _mm512_mask_storeu_epi64(to_ptr, mask_m8, hub_u64x8);

            from_ptr += batch * from_bytes;
            to_ptr += batch * to_bytes;
            n -= batch;
        }
        return;
    }

    // Hub 3: i64x8 - signed/mixed integer conversions (8 elements/batch)
    if ((from_signed || from_unsigned) && (to_signed || to_unsigned)) {
        nk_size_t from_bytes = nk_size_divide_round_up_(nk_dtype_bits(from_type), NUMKONG_BITS_PER_BYTE);
        nk_size_t to_bytes = nk_size_divide_round_up_(nk_dtype_bits(to_type), NUMKONG_BITS_PER_BYTE);
        while (n > 0) {
            nk_size_t batch = n < 8 ? n : 8;
            __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)batch);
            __m512i hub_i64x8;

            // Upcast to i64x8
            if (from_type == nk_i8_k) hub_i64x8 = nk_i8x8_to_i64x8_skylake_(_mm_maskz_loadu_epi8(mask_m8, from_ptr));
            else if (from_type == nk_u8_k)
                hub_i64x8 = nk_u8x8_to_i64x8_skylake_(_mm_maskz_loadu_epi8(mask_m8, from_ptr));
            else if (from_type == nk_i16_k)
                hub_i64x8 = nk_i16x8_to_i64x8_skylake_(_mm_maskz_loadu_epi16(mask_m8, from_ptr));
            else if (from_type == nk_u16_k)
                hub_i64x8 = nk_u16x8_to_i64x8_skylake_(_mm_maskz_loadu_epi16(mask_m8, from_ptr));
            else if (from_type == nk_i32_k)
                hub_i64x8 = nk_i32x8_to_i64x8_skylake_(_mm256_maskz_loadu_epi32(mask_m8, from_ptr));
            else if (from_type == nk_u32_k)
                hub_i64x8 = nk_u32x8_to_i64x8_skylake_(_mm256_maskz_loadu_epi32(mask_m8, from_ptr));
            else if (from_type == nk_i64_k) hub_i64x8 = _mm512_maskz_loadu_epi64(mask_m8, from_ptr);
            else if (from_type == nk_u64_k) // u64 past INT64_MAX would read as negative
                hub_i64x8 = _mm512_min_epu64(_mm512_maskz_loadu_epi64(mask_m8, from_ptr),
                                             _mm512_set1_epi64(NUMKONG_I64_MAX));
            else hub_i64x8 = _mm512_setzero_si512();

            // Downcast from i64x8
            if (to_type == nk_i8_k) _mm_mask_storeu_epi8(to_ptr, mask_m8, nk_i64x8_to_i8x8_skylake_(hub_i64x8));
            else if (to_type == nk_u8_k) _mm_mask_storeu_epi8(to_ptr, mask_m8, nk_i64x8_to_u8x8_skylake_(hub_i64x8));
            else if (to_type == nk_i16_k) _mm_mask_storeu_epi16(to_ptr, mask_m8, nk_i64x8_to_i16x8_skylake_(hub_i64x8));
            else if (to_type == nk_u16_k) _mm_mask_storeu_epi16(to_ptr, mask_m8, nk_i64x8_to_u16x8_skylake_(hub_i64x8));
            else if (to_type == nk_i32_k)
                _mm256_mask_storeu_epi32(to_ptr, mask_m8, nk_i64x8_to_i32x8_skylake_(hub_i64x8));
            else if (to_type == nk_u32_k)
                _mm256_mask_storeu_epi32(to_ptr, mask_m8, nk_i64x8_to_u32x8_skylake_(hub_i64x8));
            else if (to_type == nk_i64_k) _mm512_mask_storeu_epi64(to_ptr, mask_m8, hub_i64x8);
            else if (to_type == nk_u64_k)
                _mm512_mask_storeu_epi64(to_ptr, mask_m8, _mm512_max_epi64(hub_i64x8, _mm512_setzero_si512()));

            from_ptr += batch * from_bytes;
            to_ptr += batch * to_bytes;
            n -= batch;
        }
        return;
    }

    // Hub 4: f64x8 - f64 conversions (8 elements/batch)
    // Only enter when both sides are types we can actually handle: f64, f32, i32, u32.
    // Unsupported pairs (e.g. i8→f64, f16→f64) fall through to serial fallback.
    if ((from_f64 || to_f64) &&                                                                               //
        (from_type == nk_f64_k || from_type == nk_f32_k || from_type == nk_i32_k || from_type == nk_u32_k) && //
        (to_type == nk_f64_k || to_type == nk_f32_k || to_type == nk_i32_k || to_type == nk_u32_k)) {
        nk_size_t from_bytes = nk_size_divide_round_up_(nk_dtype_bits(from_type), NUMKONG_BITS_PER_BYTE);
        nk_size_t to_bytes = nk_size_divide_round_up_(nk_dtype_bits(to_type), NUMKONG_BITS_PER_BYTE);
        while (n > 0) {
            nk_size_t batch = n < 8 ? n : 8;
            __mmask8 mask_m8 = (__mmask8)_bzhi_u32(0xFF, (unsigned int)batch);
            __m512d hub_f64x8;

            // Upcast to f64x8
            if (from_type == nk_f64_k) hub_f64x8 = _mm512_maskz_loadu_pd(mask_m8, from_ptr);
            else if (from_type == nk_f32_k)
                hub_f64x8 = nk_f32x8_to_f64x8_skylake_(_mm256_maskz_loadu_ps(mask_m8, from_ptr));
            else if (from_type == nk_i32_k)
                hub_f64x8 = nk_i32x8_to_f64x8_skylake_(_mm256_maskz_loadu_epi32(mask_m8, from_ptr));
            else if (from_type == nk_u32_k)
                hub_f64x8 = nk_u32x8_to_f64x8_skylake_(_mm256_maskz_loadu_epi32(mask_m8, from_ptr));
            else hub_f64x8 = _mm512_setzero_pd();

            // Downcast from f64x8
            if (to_type == nk_f64_k) _mm512_mask_storeu_pd(to_ptr, mask_m8, hub_f64x8);
            else if (to_type == nk_f32_k) _mm256_mask_storeu_ps(to_ptr, mask_m8, nk_f64x8_to_f32x8_skylake_(hub_f64x8));
            else if (to_type == nk_i32_k)
                _mm256_mask_storeu_epi32(to_ptr, mask_m8, nk_f64x8_to_i32x8_skylake_(hub_f64x8));
            else if (to_type == nk_u32_k)
                _mm256_mask_storeu_epi32(to_ptr, mask_m8, nk_f64x8_to_u32x8_skylake_(hub_f64x8));

            from_ptr += batch * from_bytes;
            to_ptr += batch * to_bytes;
            n -= batch;
        }
        return;
    }

    // Fallback: complex types, i4/u4/u1, unsupported combinations
    nk_cast_elementwise_serial_(from, from_type, n, to, to_type);
}

/** Reduce a block of @p block_count f32s to <tt>amax = max(|x|)</tt>. @p block_count ≤ 32. */
NUMKONG_INLINE nk_f32_t nk_block_amax_f32_skylake_(nk_f32_t const *block, nk_size_t block_count) {
    __m512i abs_mask_i32x16 = _mm512_set1_epi32(0x7FFFFFFF);
    __mmask16 const full_mask_m16 = 0xFFFF;
    nk_fui32_t qnan;
    qnan.u = 0x7FC00000u; // NaN in any lane → propagate so the block scale becomes the NaN sentinel
    __m512 block_low_f32x16 = _mm512_maskz_loadu_ps(block_count >= 16 ? full_mask_m16 : ((1u << block_count) - 1u),
                                                    block);
    if (_mm512_cmp_ps_mask(block_low_f32x16, block_low_f32x16, _CMP_UNORD_Q))
        return qnan.f; // masked-off lanes are 0 (ordered)
    __m512 abs_low_f32x16 = _mm512_and_ps(block_low_f32x16, _mm512_castsi512_ps(abs_mask_i32x16));
    if (block_count <= 16) return _mm512_reduce_max_ps(abs_low_f32x16);
    __m512 block_high_f32x16 = _mm512_maskz_loadu_ps((1u << (block_count - 16)) - 1u, block + 16);
    if (_mm512_cmp_ps_mask(block_high_f32x16, block_high_f32x16, _CMP_UNORD_Q)) return qnan.f;
    __m512 abs_high_f32x16 = _mm512_and_ps(block_high_f32x16, _mm512_castsi512_ps(abs_mask_i32x16));
    return _mm512_reduce_max_ps(_mm512_max_ps(abs_low_f32x16, abs_high_f32x16));
}

/** Multiplies @p count, at most 32, @p values by @p scale in place. */
NUMKONG_INLINE void nk_block_scale_f32_skylake_(nk_f32_t *values, nk_size_t count, nk_f32_t scale) {
    __m512 const scale_f32x16 = _mm512_set1_ps(scale);
    __mmask16 const low_m16 = count >= 16 ? 0xFFFF : (1u << count) - 1u;
    _mm512_mask_storeu_ps(values, low_m16, _mm512_mul_ps(_mm512_maskz_loadu_ps(low_m16, values), scale_f32x16));
    if (count <= 16) return;
    __mmask16 const high_m16 = (1u << (count - 16)) - 1u;
    _mm512_mask_storeu_ps(values + 16, high_m16,
                          _mm512_mul_ps(_mm512_maskz_loadu_ps(high_m16, values + 16), scale_f32x16));
}

/** The lanes of @p values holding an infinity of either sign. */
NUMKONG_INLINE __mmask16 nk_infinite_f32x16_skylake_(__m512 values) {
    __m512i const magnitude_u32x16 = _mm512_and_si512(_mm512_castps_si512(values), _mm512_set1_epi32(0x7FFFFFFF));
    return _mm512_cmpeq_epi32_mask(magnitude_u32x16, _mm512_set1_epi32(0x7F800000));
}

/** Writes @p count, at most 32, @p values times @p multiplier into @p saturated, finite ones
 *  clamped to @p limit in magnitude: NaN stays as the second operand of min and max, and the
 *  infinities are masked off the clamp. */
NUMKONG_INLINE void nk_block_saturate_f32_skylake_(nk_f32_t const *values, nk_size_t count, nk_f32_t multiplier,
                                                   nk_f32_t limit, nk_f32_t *saturated) {
    __m512 const multiplier_f32x16 = _mm512_set1_ps(multiplier);
    __m512 const limit_f32x16 = _mm512_set1_ps(limit), negated_limit_f32x16 = _mm512_set1_ps(-limit);
    __mmask16 const low_m16 = count >= 16 ? 0xFFFF : (1u << count) - 1u;
    __m512 low_f32x16 = _mm512_mul_ps(_mm512_maskz_loadu_ps(low_m16, values), multiplier_f32x16);
    low_f32x16 = _mm512_mask_max_ps(low_f32x16, ~nk_infinite_f32x16_skylake_(low_f32x16), negated_limit_f32x16,
                                    _mm512_min_ps(limit_f32x16, low_f32x16));
    _mm512_mask_storeu_ps(saturated, low_m16, low_f32x16);
    if (count <= 16) return;
    __mmask16 const high_m16 = (1u << (count - 16)) - 1u;
    __m512 high_f32x16 = _mm512_mul_ps(_mm512_maskz_loadu_ps(high_m16, values + 16), multiplier_f32x16);
    high_f32x16 = _mm512_mask_max_ps(high_f32x16, ~nk_infinite_f32x16_skylake_(high_f32x16), negated_limit_f32x16,
                                     _mm512_min_ps(limit_f32x16, high_f32x16));
    _mm512_mask_storeu_ps(saturated + 16, high_m16, high_f32x16);
}

/** Multiplies @p count values of one MX block by its UE8M0 @p scale. */
NUMKONG_INLINE void nk_mx_block_to_f32_skylake_(nk_f32_t *values, nk_size_t count, nk_u8_t const *scale) {
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scale, &multiplier);
    nk_block_scale_f32_skylake_(values, count, multiplier);
}

/** Multiplies @p count values, at most two NVFP4 blocks, by each block's UE4M3 scale from @p scales
 *  and by @p tensor_scale. */
NUMKONG_INLINE void nk_nvfp4_blocks_to_f32_skylake_(nk_f32_t *values, nk_size_t count, nk_u8_t const *scales,
                                                    nk_f32_t tensor_scale) {
    for (nk_size_t block = 0; block < count; block += 16) {
        nk_f32_t multiplier;
        nk_ue4m3_to_f32_serial_(scales + block / 16, &multiplier);
        nk_block_scale_f32_skylake_(values + block, count - block < 16 ? count - block : 16, multiplier * tensor_scale);
    }
}

/** Picks the UE8M0 @p scale of one MX block from its amax and @p element_max, then writes the
 *  values over that scale into @p saturated, clamped to @p element_max in magnitude. */
NUMKONG_INLINE void nk_f32_to_mx_block_skylake_(nk_f32_t const *values, nk_size_t count, nk_f32_t element_max,
                                                nk_u8_t *scale, nk_f32_t *saturated) {
    nk_f32_t effective_scale;
    *scale = nk_f32_block_amax_to_ue8m0_serial_(nk_block_amax_f32_skylake_(values, count), element_max);
    nk_ue8m0_to_f32_serial_(scale, &effective_scale);
    nk_block_saturate_f32_skylake_(values, count, effective_scale > 0 ? 1.0f / effective_scale : 0.0f, element_max,
                                   saturated);
}

/** Picks the UE4M3 scale of each of at most two NVFP4 blocks from its amax and @p tensor_scale,
 *  then writes the values over both scales into @p saturated, clamped to 6 in magnitude. */
NUMKONG_INLINE void nk_f32_to_nvfp4_blocks_skylake_(nk_f32_t const *values, nk_size_t count, nk_f32_t tensor_scale,
                                                    nk_u8_t *scales, nk_f32_t *saturated) {
    for (nk_size_t block = 0; block < count; block += 16) {
        nk_size_t const block_count = count - block < 16 ? count - block : 16;
        nk_f32_t const target = nk_block_amax_f32_skylake_(values + block, block_count) / 6.0f /
                                (tensor_scale != 0.0f ? tensor_scale : 1.0f);
        nk_f32_t effective_scale;
        nk_f32_to_ue4m3_serial_(&target, scales + block / 16);
        nk_ue4m3_to_f32_serial_(scales + block / 16, &effective_scale);
        effective_scale *= tensor_scale;
        nk_block_saturate_f32_skylake_(values + block, block_count, effective_scale > 0 ? 1.0f / effective_scale : 0.0f,
                                       6.0f, saturated + block);
    }
}

NUMKONG_INLINE void nk_mxfp6e2m3_codes_to_f32_skylake_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                       nk_size_t valid, nk_f32_t *values) {
    nk_e2m3_t const *elements = (nk_e2m3_t const *)codes + start;
    for (nk_size_t index = 0; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm512_mask_storeu_ps(values + index, mask_m16,
                              nk_e2m3x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, elements + index)));
    }
    nk_mx_block_to_f32_skylake_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp6e2m3_codes_skylake_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                       void *codes, nk_u8_t *scales) {
    nk_e2m3_t *elements = (nk_e2m3_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_skylake_(values, valid, 7.5f, scales + start / 32, saturated);
    for (; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm_mask_storeu_epi8(elements + index, mask_m16,
                             nk_f32x16_to_e2m3x16_skylake_(_mm512_maskz_loadu_ps(mask_m16, saturated + index)));
    }
}

NUMKONG_INLINE void nk_mxfp6e3m2_codes_to_f32_skylake_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                       nk_size_t valid, nk_f32_t *values) {
    nk_e3m2_t const *elements = (nk_e3m2_t const *)codes + start;
    for (nk_size_t index = 0; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm512_mask_storeu_ps(values + index, mask_m16,
                              nk_e3m2x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, elements + index)));
    }
    nk_mx_block_to_f32_skylake_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp6e3m2_codes_skylake_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                       void *codes, nk_u8_t *scales) {
    nk_e3m2_t *elements = (nk_e3m2_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_skylake_(values, valid, 28.0f, scales + start / 32, saturated);
    for (; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm_mask_storeu_epi8(elements + index, mask_m16,
                             nk_f32x16_to_e3m2x16_skylake_(_mm512_maskz_loadu_ps(mask_m16, saturated + index)));
    }
}

NUMKONG_INLINE void nk_mxfp8e4m3_codes_to_f32_skylake_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                       nk_size_t valid, nk_f32_t *values) {
    nk_e4m3_t const *elements = (nk_e4m3_t const *)codes + start;
    for (nk_size_t index = 0; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm512_mask_storeu_ps(values + index, mask_m16,
                              nk_e4m3x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, elements + index)));
    }
    nk_mx_block_to_f32_skylake_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp8e4m3_codes_skylake_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                       void *codes, nk_u8_t *scales) {
    nk_e4m3_t *elements = (nk_e4m3_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_skylake_(values, valid, 448.0f, scales + start / 32, saturated);
    for (; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm_mask_storeu_epi8(elements + index, mask_m16,
                             nk_f32x16_to_e4m3x16_skylake_(_mm512_maskz_loadu_ps(mask_m16, saturated + index)));
    }
}

NUMKONG_INLINE void nk_mxfp8e5m2_codes_to_f32_skylake_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                       nk_size_t valid, nk_f32_t *values) {
    nk_e5m2_t const *elements = (nk_e5m2_t const *)codes + start;
    for (nk_size_t index = 0; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm512_mask_storeu_ps(values + index, mask_m16,
                              nk_e5m2x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, elements + index)));
    }
    nk_mx_block_to_f32_skylake_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp8e5m2_codes_skylake_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                       void *codes, nk_u8_t *scales) {
    nk_e5m2_t *elements = (nk_e5m2_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_skylake_(values, valid, 57344.0f, scales + start / 32, saturated);
    for (; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm_mask_storeu_epi8(elements + index, mask_m16,
                             nk_f32x16_to_e5m2x16_skylake_(_mm512_maskz_loadu_ps(mask_m16, saturated + index)));
    }
}

NUMKONG_INLINE void nk_mxint8_codes_to_f32_skylake_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                    nk_size_t valid, nk_f32_t *values) {
    nk_i8_t const *elements = (nk_i8_t const *)codes + start;
    for (nk_size_t index = 0; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm512_mask_storeu_ps(values + index, mask_m16,
                              nk_i8x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(mask_m16, elements + index)));
    }
    nk_mx_block_to_f32_skylake_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxint8_codes_skylake_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                    void *codes, nk_u8_t *scales) {
    nk_i8_t *elements = (nk_i8_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_skylake_(values, valid, 127.0f, scales + start / 32, saturated);
    for (; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        _mm_mask_storeu_epi8(elements + index, mask_m16,
                             nk_f32x16_to_i8x16_skylake_(_mm512_maskz_loadu_ps(mask_m16, saturated + index)));
    }
}

NUMKONG_INLINE void nk_nvfp4_codes_to_f32_skylake_(void const *codes, nk_u8_t const *scales, nk_f32_t tensor_scale,
                                                   nk_size_t start, nk_size_t valid, nk_f32_t *values) {
    nk_e2m1x2_t const *pairs = (nk_e2m1x2_t const *)codes + start / 2;
    for (nk_size_t index = 0; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        __mmask16 const bytes_m16 = (__mmask16)_bzhi_u32(0xFF, (unsigned int)((valid - index) / 2));
        _mm512_mask_storeu_ps(values + index, mask_m16,
                              nk_e2m1x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(bytes_m16, pairs + index / 2)));
    }
    nk_nvfp4_blocks_to_f32_skylake_(values, valid, scales + start / 16, tensor_scale);
}

NUMKONG_INLINE void nk_f32_to_nvfp4_codes_skylake_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                   void *codes, nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_f32_t saturated[32];
    nk_f32_to_nvfp4_blocks_skylake_(values, valid, tensor_scale, scales + start / 16, saturated);
    for (nk_size_t index = 0; index + 2 <= valid; index += 2)
        nk_f32x2_to_e2m1x2_serial_(saturated + index, (nk_e2m1x2_t *)codes + (start + index) / 2);
}

NUMKONG_INLINE void nk_mxfp4_codes_to_f32_skylake_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                   nk_size_t valid, nk_f32_t *values) {
    nk_e2m1x2_t const *pairs = (nk_e2m1x2_t const *)codes + start / 2;
    for (nk_size_t index = 0; index < valid; index += 16) {
        __mmask16 const mask_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(valid - index));
        __mmask16 const bytes_m16 = (__mmask16)_bzhi_u32(0xFF, (unsigned int)((valid - index) / 2));
        _mm512_mask_storeu_ps(values + index, mask_m16,
                              nk_e2m1x16_to_f32x16_skylake_(_mm_maskz_loadu_epi8(bytes_m16, pairs + index / 2)));
    }
    nk_mx_block_to_f32_skylake_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp4_codes_skylake_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                   void *codes, nk_u8_t *scales) {
    nk_f32_t saturated[32];
    nk_f32_to_mx_block_skylake_(values, valid, 6.0f, scales + start / 32, saturated);
    for (nk_size_t index = 0; index + 2 <= valid; index += 2)
        nk_f32x2_to_e2m1x2_serial_(saturated + index, (nk_e2m1x2_t *)codes + (start + index) / 2);
}

#if NUMKONG_TARGET_SKYLAKE
NUMKONG_API void nk_nvfp4_to_f32x16_skylake(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest) {
    nk_nvfp4_codes_to_f32_skylake_(src->elements_, &src->scale_, tensor_scale, 0, 16, dest);
}

NUMKONG_API void nk_f32x16_to_nvfp4_skylake(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest) {
    nk_f32_to_nvfp4_codes_skylake_(src, 0, 16, dest->elements_, &dest->scale_, tensor_scale);
}

NUMKONG_API void nk_mxfp4_to_f32x32_skylake(nk_mxfp4_t const *src, nk_f32_t *dest) {
    nk_mxfp4_codes_to_f32_skylake_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp4_skylake(nk_f32_t const *src, nk_mxfp4_t *dest) {
    nk_f32_to_mxfp4_codes_skylake_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp6e2m3_to_f32x32_skylake(nk_mxfp6e2m3_t const *src, nk_f32_t *dest) {
    nk_mxfp6e2m3_codes_to_f32_skylake_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e2m3_skylake(nk_f32_t const *src, nk_mxfp6e2m3_t *dest) {
    nk_f32_to_mxfp6e2m3_codes_skylake_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp6e3m2_to_f32x32_skylake(nk_mxfp6e3m2_t const *src, nk_f32_t *dest) {
    nk_mxfp6e3m2_codes_to_f32_skylake_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e3m2_skylake(nk_f32_t const *src, nk_mxfp6e3m2_t *dest) {
    nk_f32_to_mxfp6e3m2_codes_skylake_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp8e4m3_to_f32x32_skylake(nk_mxfp8e4m3_t const *src, nk_f32_t *dest) {
    nk_mxfp8e4m3_codes_to_f32_skylake_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e4m3_skylake(nk_f32_t const *src, nk_mxfp8e4m3_t *dest) {
    nk_f32_to_mxfp8e4m3_codes_skylake_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp8e5m2_to_f32x32_skylake(nk_mxfp8e5m2_t const *src, nk_f32_t *dest) {
    nk_mxfp8e5m2_codes_to_f32_skylake_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e5m2_skylake(nk_f32_t const *src, nk_mxfp8e5m2_t *dest) {
    nk_f32_to_mxfp8e5m2_codes_skylake_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxint8_to_f32x32_skylake(nk_mxint8_t const *src, nk_f32_t *dest) {
    nk_mxint8_codes_to_f32_skylake_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxint8_skylake(nk_f32_t const *src, nk_mxint8_t *dest) {
    nk_f32_to_mxint8_codes_skylake_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API nk_status_t nk_cast_skylake(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                        nk_size_t count, nk_stream_t stream) {
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_dtype_is_block_scaled(from_dtype) && !nk_dtype_is_block_scaled(to_dtype)) {
        nk_cast_elementwise_skylake_(from, from_dtype, count, to, to_dtype);
        return nk_success_k;
    }
    nk_cast_operand_t const source = nk_cast_operand_serial_(from_dtype, from),
                            target = nk_cast_operand_serial_(to_dtype, to);
    nk_f32_t const from_tensor_scale = source.tensor_scale != NUMKONG_NULL ? *source.tensor_scale : 1.0f;
    nk_f32_t to_tensor_scale = target.tensor_scale != NUMKONG_NULL ? *target.tensor_scale : 1.0f;
    nk_f32_t values[32], tensor_amax = 0.0f;
    // A zero NVFP4 tensor scale is derived first: the source amax over E2M1's 6 times UE4M3's 448
    for (int measuring = to_tensor_scale == 0.0f; measuring >= 0; --measuring) {
        for (nk_size_t start = 0; start < count; start += 32) {
            nk_size_t const valid = count - start < 32 ? count - start : 32;
            switch (from_dtype) {
            case nk_nvfp4_k:
                nk_nvfp4_codes_to_f32_skylake_(source.codes, source.scales, from_tensor_scale, start, valid, values);
                break;
            case nk_mxfp4_k: nk_mxfp4_codes_to_f32_skylake_(source.codes, source.scales, start, valid, values); break;
            case nk_mxfp6e2m3_k:
                nk_mxfp6e2m3_codes_to_f32_skylake_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp6e3m2_k:
                nk_mxfp6e3m2_codes_to_f32_skylake_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e4m3_k:
                nk_mxfp8e4m3_codes_to_f32_skylake_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e5m2_k:
                nk_mxfp8e5m2_codes_to_f32_skylake_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxint8_k: nk_mxint8_codes_to_f32_skylake_(source.codes, source.scales, start, valid, values); break;
            default:
                nk_cast_elementwise_skylake_(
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
                nk_f32_to_nvfp4_codes_skylake_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp4_k: nk_f32_to_mxfp4_codes_skylake_(values, start, valid, target.codes, target.scales); break;
            case nk_mxfp6e2m3_k:
                nk_f32_to_mxfp6e2m3_codes_skylake_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp6e3m2_k:
                nk_f32_to_mxfp6e3m2_codes_skylake_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp8e4m3_k:
                nk_f32_to_mxfp8e4m3_codes_skylake_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp8e5m2_k:
                nk_f32_to_mxfp8e5m2_codes_skylake_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxint8_k: nk_f32_to_mxint8_codes_skylake_(values, start, valid, target.codes, target.scales); break;
            default:
                nk_cast_elementwise_skylake_(values, nk_f32_k, valid,
                                             (nk_u8_t *)to + start * nk_dtype_bits(to_dtype) / NUMKONG_BITS_PER_BYTE,
                                             to_dtype);
                break;
            }
        }
        if (measuring) to_tensor_scale = *target.tensor_scale = tensor_amax > 0 ? tensor_amax / (6.0f * 448.0f) : 1.0f;
    }
    return nk_success_k;
}
#endif // NUMKONG_TARGET_SKYLAKE

#pragma endregion Public API

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SKYLAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_CAST_SKYLAKE_H
