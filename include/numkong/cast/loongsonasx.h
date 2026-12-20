/**
 *  @file include/numkong/cast/loongsonasx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated type conversions and load/store helpers for LoongArch LASX, 256-bit.
 *
 *  @sa c/numkong/cast.h
 *
 *  @section loongsonasx_cast_instructions Key LASX Load/Store Instructions
 *
 *  @verbatim
 *  Intrinsic                      Instruction       Description
 *  __lasx_xvld(address, 0)        XVLD              256-bit aligned/unaligned load
 *  __lasx_xvst(v, address, 0)     XVST              256-bit aligned/unaligned store
 *  @endverbatim
 *
 *  LASX is a 256-bit extension; all vector registers are 256-bit @c __m256i. @c __lasx_xvld always
 *  reads 32 bytes, so 128-bit @c nk_b128_vec_t loads and loads of 16 one-byte codes read their 16
 *  bytes with @c __lsx_vld, and 128-bit stores write exactly 16 bytes with @c __lsx_vst. LASX lacks
 *  masked load/store instructions, so partial loads shift overlapping reads into place and partial
 *  stores use LSX element stores.
 */
#ifndef NUMKONG_CAST_LOONGSONASX_H
#define NUMKONG_CAST_LOONGSONASX_H

#if NUMKONG_ARCH_LOONGARCH64_
#if NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_

#include "numkong/types.h"              // `nk_b256_vec_t`
#include "numkong/cast/serial.h"        // `nk_partial_load_b32x4_serial_`, `nk_partial_load_b64x4_serial_`
#include "numkong/scalar/loongsonasx.h" // `nk_xvreplgr2vr_s_128_loongsonasx_`, `nk_xvfreplgr2vr_s_loongsonasx_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

#pragma region Type Punned Loads and Stores

/** LSX and LASX share the same physical register file, so widening __m128i → __m256i and extracting
 *  __m256i → __m128i need no data movement. Vector shuffles express both without the stack
 *  round-trip of union punning, unlike an empty asm, whose untied output may land in another
 *  register. The widened upper half is unspecified. The helpers are named after the x86 intrinsics
 *  _mm256_castsi128_si256, _mm256_castsi256_si128 and _mm256_castps256_ps128. */
NUMKONG_INLINE __m256i nk_lasx_castsi128_si256_loongsonasx_(__m128i low_i64x2) {
    return __builtin_shufflevector(low_i64x2, low_i64x2, 0, 1, -1, -1);
}
NUMKONG_INLINE __m128i nk_lasx_castsi256_si128_loongsonasx_(__m256i wide_i64x4) {
    return __builtin_shufflevector(wide_i64x4, wide_i64x4, 0, 1);
}
NUMKONG_INLINE __m128 nk_lasx_castps256_ps128_loongsonasx_(__m256 wide_f32x8) {
    return __builtin_shufflevector(wide_f32x8, wide_f32x8, 0, 1, 2, 3);
}

/** Type-agnostic 256-bit full load (LASX). */
NUMKONG_INLINE void nk_load_b256_loongsonasx_(void const *src, nk_b256_vec_t *dst) { dst->ymm = __lasx_xvld(src, 0); }

/** Type-agnostic 256-bit full store (LASX). */
NUMKONG_INLINE void nk_store_b256_loongsonasx_(nk_b256_vec_t const *src, void *dst) { __lasx_xvst(src->ymm, dst, 0); }

/** Type-agnostic 128-bit full load (LSX subset of LASX). */
NUMKONG_INLINE void nk_load_b128_loongsonasx_(void const *src, nk_b128_vec_t *dst) { dst->xmm = __lsx_vld(src, 0); }

/** Type-agnostic 128-bit full store (LSX subset of LASX). */
NUMKONG_INLINE void nk_store_b128_loongsonasx_(nk_b128_vec_t const *src, void *dst) { __lsx_vst(src->xmm, dst, 0); }

/** Loads @p count of at most 16 bytes, zeros past them: past 8, the first 8 plus the 8 ending at
 *  @p count shifted past the bytes the first already holds. */
NUMKONG_INLINE void nk_partial_load_b8x16_loongsonasx_(void const *source, nk_b128_vec_t *destination,
                                                       nk_size_t count) {
    nk_byte_t const *bytes = (nk_byte_t const *)source;
    if (count <= 8) {
        nk_u64_t word = count ? bytes[0] : 0;
        if (count >= 4) {
            nk_u64_t const last = *(nk_u32_unaligned_t const *)(bytes + count - 4);
            word = *(nk_u32_unaligned_t const *)bytes | last << (8 * (count - 4));
        }
        else if (count >= 2) {
            nk_u64_t const last = *(nk_u16_unaligned_t const *)(bytes + count - 2);
            word = *(nk_u16_unaligned_t const *)bytes | last << (8 * (count - 2));
        }
        destination->xmm = __lsx_vinsgr2vr_d(__lsx_vreplgr2vr_d(0), (long long)word, 0);
    }
    else if (count < 16) {
        __m128i const last_u64x2 = __lsx_vsrl_d(__lsx_vldrepl_d(bytes + count - 8, 0),
                                                __lsx_vreplgr2vr_d((long long)(8 * (16 - count))));
        destination->xmm = __lsx_vilvl_d(last_u64x2, __lsx_vldrepl_d(bytes, 0));
    }
    else destination->xmm = __lsx_vld(bytes, 0);
}

/** Stores @p count of at most 16 bytes, an element store per bit of @p count, shifting each out. */
NUMKONG_INLINE void nk_partial_store_b8x16_loongsonasx_(nk_b128_vec_t const *source, void *destination,
                                                        nk_size_t count) {
    nk_byte_t *bytes = (nk_byte_t *)destination;
    __m128i value_u8x16 = source->xmm;
    if (count & 16) __lsx_vst(value_u8x16, bytes, 0);
    if (count & 8) {
        __lsx_vstelm_d(value_u8x16, bytes, 0, 0);
        value_u8x16 = __lsx_vbsrl_v(value_u8x16, 8), bytes += 8;
    }
    if (count & 4) {
        __lsx_vstelm_w(value_u8x16, bytes, 0, 0);
        value_u8x16 = __lsx_vbsrl_v(value_u8x16, 4), bytes += 4;
    }
    if (count & 2) {
        __lsx_vstelm_h(value_u8x16, bytes, 0, 0);
        value_u8x16 = __lsx_vbsrl_v(value_u8x16, 2), bytes += 2;
    }
    if (count & 1) __lsx_vstelm_b(value_u8x16, bytes, 0, 0);
}

/** Loads @p count of at most 32 bytes, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b8x32_loongsonasx_(void const *source, nk_b256_vec_t *destination,
                                                       nk_size_t count) {
    nk_byte_t const *bytes = (nk_byte_t const *)source;
    nk_b128_vec_t low_vec, high_vec;
    if (count <= 16) {
        nk_partial_load_b8x16_loongsonasx_(bytes, &low_vec, count);
        high_vec.xmm = __lsx_vreplgr2vr_d(0);
    }
    else {
        low_vec.xmm = __lsx_vld(bytes, 0);
        nk_partial_load_b8x16_loongsonasx_(bytes + 16, &high_vec, count - 16);
    }
    destination->ymm = __lasx_xvpermi_q(nk_lasx_castsi128_si256_loongsonasx_(high_vec.xmm),
                                        nk_lasx_castsi128_si256_loongsonasx_(low_vec.xmm), 0x20);
}

/** Stores @p count of at most 32 bytes: the low half whole past 16, then the rest of a half. */
NUMKONG_INLINE void nk_partial_store_b8x32_loongsonasx_(nk_b256_vec_t const *source, void *destination,
                                                        nk_size_t count) {
    nk_byte_t *bytes = (nk_byte_t *)destination;
    nk_b128_vec_t half_vec;
    half_vec.xmm = nk_lasx_castsi256_si128_loongsonasx_(source->ymm);
    if (count > 16) {
        __lsx_vst(half_vec.xmm, bytes, 0);
        half_vec.xmm = nk_lasx_castsi256_si128_loongsonasx_(__lasx_xvpermi_q(source->ymm, source->ymm, 0x01));
        bytes += 16, count -= 16;
    }
    nk_partial_store_b8x16_loongsonasx_(&half_vec, bytes, count);
}

/** Loads @p count of at most 16 16-bit values, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b16x16_loongsonasx_(void const *source, nk_b256_vec_t *destination,
                                                        nk_size_t count) {
    nk_partial_load_b8x32_loongsonasx_(source, destination, count * sizeof(nk_u16_t));
}

/** Stores @p count of at most 16 16-bit values. */
NUMKONG_INLINE void nk_partial_store_b16x16_loongsonasx_(nk_b256_vec_t const *source, void *destination,
                                                         nk_size_t count) {
    nk_partial_store_b8x32_loongsonasx_(source, destination, count * sizeof(nk_u16_t));
}

/** Loads @p count of at most 8 32-bit values, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b32x8_loongsonasx_(void const *source, nk_b256_vec_t *destination,
                                                       nk_size_t count) {
    nk_partial_load_b8x32_loongsonasx_(source, destination, count * sizeof(nk_u32_t));
}

/** Stores @p count of at most 8 32-bit values. */
NUMKONG_INLINE void nk_partial_store_b32x8_loongsonasx_(nk_b256_vec_t const *source, void *destination,
                                                        nk_size_t count) {
    nk_partial_store_b8x32_loongsonasx_(source, destination, count * sizeof(nk_u32_t));
}

/** Loads @p count of at most 4 32-bit values, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b32x4_loongsonasx_(void const *source, nk_b128_vec_t *destination,
                                                       nk_size_t count) {
    nk_partial_load_b8x16_loongsonasx_(source, destination, count * sizeof(nk_u32_t));
}

/** Stores @p count of at most 4 32-bit values. */
NUMKONG_INLINE void nk_partial_store_b32x4_loongsonasx_(nk_b128_vec_t const *source, void *destination,
                                                        nk_size_t count) {
    nk_partial_store_b8x16_loongsonasx_(source, destination, count * sizeof(nk_u32_t));
}

/** Loads @p count of at most 64 E2M1 values, in whole bytes, zeros past them. */
NUMKONG_INLINE void nk_partial_load_e2m1x64_loongsonasx_(void const *source, nk_b256_vec_t *destination,
                                                         nk_size_t count) {
    nk_partial_load_b8x32_loongsonasx_(source, destination, count / NUMKONG_NIBBLES_PER_BYTE);
}

/** Convert 8 × f16 → 8 × f32 via native LASX hardware conversion. */
NUMKONG_INLINE __m256i nk_f16x8_to_f32x8_loongsonasx_(__m128i f16_i16x8) {
    __m256i f16_i16x16 = nk_lasx_castsi128_si256_loongsonasx_(f16_i16x8);
    __m256i low_f32x8 = (__m256i)__lasx_xvfcvtl_s_h(f16_i16x16);
    __m256i high_f32x8 = (__m256i)__lasx_xvfcvth_s_h(f16_i16x16);
    return __lasx_xvpermi_q(high_f32x8, low_f32x8, 0x20);
}

/** Load 8 × f16 from memory, convert to 8 × f32 via native LASX conversion. */
NUMKONG_INLINE void nk_load_f16x8_to_f32x8_loongsonasx_(void const *src, nk_b256_vec_t *dst) {
    dst->ymm = nk_f16x8_to_f32x8_loongsonasx_(__lsx_vld(src, 0));
}

/** Partial load for f16 elements (up to 8) with conversion to f32 (LASX). */
NUMKONG_INLINE void nk_partial_load_f16x8_to_f32x8_loongsonasx_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t vec;
    nk_partial_load_b16x8_serial_(src, &vec, n);
    dst->ymm = nk_f16x8_to_f32x8_loongsonasx_(vec.xmm);
}

#pragma endregion Type Punned Loads and Stores

/*  E2M3 widens to signed bytes of its values times 8, E3M2 to halfwords times 16, and E4M3 and E5M2
 *  to BF16, which holds each of their values exactly. */
#pragma region Narrow Float Conversions

/** 32 E2M3 codes as signed bytes of their values times 8. */
NUMKONG_INLINE __m256i nk_e2m3x32_to_i8x32_loongsonasx_(__m256i codes_u8x32) {
    __m256i const exponents_u8x32 = __lasx_xvandi_b(__lasx_xvsrli_b(codes_u8x32, 3), 3);
    __m256i const mantissas_u8x32 = __lasx_xvandi_b(codes_u8x32, 7);
    // Normals shift the mantissa with its implicit bit, subnormals are the mantissa
    __m256i const normals_u8x32 = __lasx_xvsll_b(__lasx_xvori_b(mantissas_u8x32, 8),
                                                 __lasx_xvsubi_bu(exponents_u8x32, 1));
    __m256i const magnitudes_u8x32 = __lasx_xvbitsel_v(normals_u8x32, mantissas_u8x32,
                                                       __lasx_xvseqi_b(exponents_u8x32, 0));
    return __lasx_xvbitsel_v(__lasx_xvneg_b(magnitudes_u8x32), magnitudes_u8x32,
                             __lasx_xvseqi_b(__lasx_xvandi_b(codes_u8x32, 0x20), 0));
}

/** 16 E3M2 codes, zero-extended into halfwords, as signed halfwords of their values times 16. */
NUMKONG_INLINE __m256i nk_e3m2x16_to_i16x16_loongsonasx_(__m256i codes_u16x16) {
    __m256i const exponents_u16x16 = __lasx_xvandi_b(__lasx_xvsrli_h(codes_u16x16, 2), 7);
    __m256i const mantissas_u16x16 = __lasx_xvandi_b(codes_u16x16, 3);
    __m256i const normals_u16x16 = __lasx_xvsll_h(__lasx_xvor_v(mantissas_u16x16, __lasx_xvreplgr2vr_h(4)),
                                                  __lasx_xvsubi_hu(exponents_u16x16, 1));
    __m256i const magnitudes_u16x16 = __lasx_xvbitsel_v(normals_u16x16, mantissas_u16x16,
                                                        __lasx_xvseqi_h(exponents_u16x16, 0));
    return __lasx_xvbitsel_v(__lasx_xvneg_h(magnitudes_u16x16), magnitudes_u16x16,
                             __lasx_xvseqi_h(__lasx_xvandi_b(codes_u16x16, 0x20), 0));
}

/** 16 F32 values that BF16 holds exactly, in two halves, as BF16 in order. */
NUMKONG_INLINE __m256i nk_f32x8x2_to_bf16x16_loongsonasx_(__m256i first_f32x8, __m256i second_f32x8) {
    // Odd halfwords are the upper halves, picked per 128-bit lane, then the lanes are put in order
    return __lasx_xvpermi_d(__lasx_xvpickod_h(second_f32x8, first_f32x8), 0xD8);
}

/** 8 E4M3 codes, zero-extended into words, as F32: the magnitude shifted under the F32 exponent and
 *  multiplied by 2^120 is exact for normals and subnormals, the sign joins last. */
NUMKONG_INLINE __m256i nk_e4m3x8_to_f32x8_loongsonasx_(__m256i codes_u32x8) {
    __m256i const magnitudes_u32x8 = __lasx_xvandi_b(codes_u32x8, 0x7F);
    __m256i const signs_u32x8 = __lasx_xvslli_w(__lasx_xvandi_b(codes_u32x8, 0x80), 24);
    __m256i values_f32x8 = (__m256i)__lasx_xvfmul_s((__m256)__lasx_xvslli_w(magnitudes_u32x8, 20),
                                                    (__m256)__lasx_xvreplgr2vr_w(0x7B800000));
    // The magnitude 0x7F is the only NaN
    values_f32x8 = __lasx_xvbitsel_v(values_f32x8, __lasx_xvreplgr2vr_w(0x7FC00000),
                                     __lasx_xvseq_w(magnitudes_u32x8, __lasx_xvreplgr2vr_w(0x7F)));
    return __lasx_xvor_v(values_f32x8, signs_u32x8);
}

/** 8 E5M2 codes, zero-extended into words, as F32: the magnitude shifted under the F32 exponent and
 *  multiplied by 2^112 is exact for normals and subnormals, the sign joins last. */
NUMKONG_INLINE __m256i nk_e5m2x8_to_f32x8_loongsonasx_(__m256i codes_u32x8) {
    __m256i const magnitudes_u32x8 = __lasx_xvandi_b(codes_u32x8, 0x7F);
    __m256i const signs_u32x8 = __lasx_xvslli_w(__lasx_xvandi_b(codes_u32x8, 0x80), 24);
    __m256i const values_f32x8 = (__m256i)__lasx_xvfmul_s((__m256)__lasx_xvslli_w(magnitudes_u32x8, 21),
                                                          (__m256)__lasx_xvreplgr2vr_w(0x77800000));
    // Magnitudes past 0x7B have the all-ones exponent: 0x7C is infinity, the rest NaNs
    __m256i const specials_u32x8 = __lasx_xvslt_wu(__lasx_xvreplgr2vr_w(0x7B), magnitudes_u32x8);
    return __lasx_xvor_v(__lasx_xvor_v(values_f32x8, __lasx_xvand_v(specials_u32x8, __lasx_xvreplgr2vr_w(0x7F800000))),
                         signs_u32x8);
}

NUMKONG_INLINE void nk_load_e2m3x32_to_i8x32_loongsonasx_(void const *src, nk_b256_vec_t *dst) {
    dst->ymm = nk_e2m3x32_to_i8x32_loongsonasx_(__lasx_xvld(src, 0));
}

NUMKONG_INLINE void nk_partial_load_e2m3x32_to_i8x32_loongsonasx_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b256_vec_t codes_vec;
    nk_partial_load_b8x32_loongsonasx_(src, &codes_vec, n);
    dst->ymm = nk_e2m3x32_to_i8x32_loongsonasx_(codes_vec.ymm);
}

NUMKONG_INLINE void nk_load_e3m2x16_to_i16x16_loongsonasx_(void const *src, nk_b256_vec_t *dst) {
    __m256i const codes_u8x32 = nk_lasx_castsi128_si256_loongsonasx_(__lsx_vld(src, 0));
    dst->ymm = nk_e3m2x16_to_i16x16_loongsonasx_(__lasx_vext2xv_hu_bu(codes_u8x32));
}

NUMKONG_INLINE void nk_partial_load_e3m2x16_to_i16x16_loongsonasx_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b256_vec_t codes_vec;
    nk_partial_load_b8x32_loongsonasx_(src, &codes_vec, n);
    dst->ymm = nk_e3m2x16_to_i16x16_loongsonasx_(__lasx_vext2xv_hu_bu(codes_vec.ymm));
}

/** 16 E4M3 codes from @p codes_vec as BF16. */
NUMKONG_INLINE __m256i nk_e4m3x16_to_bf16x16_loongsonasx_(nk_b256_vec_t const *codes_vec) {
    __m256i const high_u8x32 = __lasx_xvpermi_d(codes_vec->ymm, 0x01);
    return nk_f32x8x2_to_bf16x16_loongsonasx_(nk_e4m3x8_to_f32x8_loongsonasx_(__lasx_vext2xv_wu_bu(codes_vec->ymm)),
                                              nk_e4m3x8_to_f32x8_loongsonasx_(__lasx_vext2xv_wu_bu(high_u8x32)));
}

/** 16 E5M2 codes from @p codes_vec as BF16. */
NUMKONG_INLINE __m256i nk_e5m2x16_to_bf16x16_loongsonasx_(nk_b256_vec_t const *codes_vec) {
    __m256i const high_u8x32 = __lasx_xvpermi_d(codes_vec->ymm, 0x01);
    return nk_f32x8x2_to_bf16x16_loongsonasx_(nk_e5m2x8_to_f32x8_loongsonasx_(__lasx_vext2xv_wu_bu(codes_vec->ymm)),
                                              nk_e5m2x8_to_f32x8_loongsonasx_(__lasx_vext2xv_wu_bu(high_u8x32)));
}

NUMKONG_INLINE void nk_load_e4m3x16_to_bf16x16_loongsonasx_(void const *src, nk_b256_vec_t *dst) {
    nk_b256_vec_t codes_vec;
    codes_vec.ymm = nk_lasx_castsi128_si256_loongsonasx_(__lsx_vld(src, 0));
    dst->ymm = nk_e4m3x16_to_bf16x16_loongsonasx_(&codes_vec);
}

NUMKONG_INLINE void nk_partial_load_e4m3x16_to_bf16x16_loongsonasx_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b256_vec_t codes_vec;
    nk_partial_load_b8x32_loongsonasx_(src, &codes_vec, n);
    dst->ymm = nk_e4m3x16_to_bf16x16_loongsonasx_(&codes_vec);
}

NUMKONG_INLINE void nk_load_e5m2x16_to_bf16x16_loongsonasx_(void const *src, nk_b256_vec_t *dst) {
    nk_b256_vec_t codes_vec;
    codes_vec.ymm = nk_lasx_castsi128_si256_loongsonasx_(__lsx_vld(src, 0));
    dst->ymm = nk_e5m2x16_to_bf16x16_loongsonasx_(&codes_vec);
}

NUMKONG_INLINE void nk_partial_load_e5m2x16_to_bf16x16_loongsonasx_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b256_vec_t codes_vec;
    nk_partial_load_b8x32_loongsonasx_(src, &codes_vec, n);
    dst->ymm = nk_e5m2x16_to_bf16x16_loongsonasx_(&codes_vec);
}

#pragma endregion Narrow Float Conversions

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_
#endif // NUMKONG_ARCH_LOONGARCH64_
#endif // NUMKONG_CAST_LOONGSONASX_H
