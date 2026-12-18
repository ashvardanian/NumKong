/**
 *  @file include/numkong/cast/neon.h
 *  @author Ash Vardanian
 *  @date December 27, 2025
 *  @brief SIMD-accelerated Type Conversions for NEON.
 *
 *  @sa c/numkong/cast.h
 *
 *  @section neon_cast_instructions ARM NEON Conversion Instructions
 *
 *  Float ↔ integer conversions:
 *
 *  @verbatim
 *  Intrinsic      Instruction          A76       M5
 *  vcvtq_f32_s32  SCVTF (V.4S, V.4S)   3cy @ 2p  3cy @ 4p
 *  vcvtq_f32_u32  UCVTF (V.4S, V.4S)   3cy @ 2p  3cy @ 4p
 *  vcvtq_s32_f32  FCVTZS (V.4S, V.4S)  3cy @ 2p  3cy @ 4p
 *  vcvtq_u32_f32  FCVTZU (V.4S, V.4S)  3cy @ 2p  3cy @ 4p
 *  @endverbatim
 *
 *  Float precision conversions:
 *
 *  @verbatim
 *  Intrinsic     Instruction         A76       M5
 *  vcvt_f32_f16  FCVTL (V.4S, V.4H)  3cy @ 2p  3cy @ 4p
 *  vcvt_f16_f32  FCVTN (V.4H, V.4S)  3cy @ 2p  3cy @ 4p
 *  vcvt_f64_f32  FCVTL (V.2D, V.2S)  3cy @ 2p  3cy @ 4p
 *  vcvt_f32_f64  FCVTN (V.2S, V.2D)  3cy @ 2p  3cy @ 4p
 *  @endverbatim
 *
 *  Integer narrowing with saturation:
 *
 *  @verbatim
 *  Intrinsic    Instruction          A76       M5
 *  vqmovn_s32   SQXTN (V.4H, V.4S)   3cy @ 2p  3cy @ 4p
 *  vqmovn_u32   UQXTN (V.4H, V.4S)   3cy @ 2p  3cy @ 4p
 *  vqmovun_s32  SQXTUN (V.4H, V.4S)  3cy @ 2p  3cy @ 4p
 *  @endverbatim
 *
 *  BF16 support (ARMv8.6-A+):
 *
 *  @verbatim
 *  Intrinsic            Instruction           A76       M5
 *  vcvtq_low_bf16_f32   BFCVTN (V.4H, V.4S)   3cy @ 2p  3cy @ 4p
 *  vcvtq_high_bf16_f32  BFCVTN2 (V.8H, V.4S)  3cy @ 2p  3cy @ 4p
 *  @endverbatim
 *
 *  BF16 conversions on baseline NEON (emulated via bit shifts):
 *  - bf16 → f32: vmovl_u16 + vshlq_n_u32 by 16
 *  - f32 → bf16: round-to-nearest + vshrn_n_u32 by 16
 *
 *  FP8 (E4M3/E5M2) conversions use NEON bit manipulation:
 *  - Field extraction: vandq, vshrq, vshlq
 *  - Blending: vbslq for conditional selection
 *  - Subnormal handling: vmulq_n_f32 with scale factors (1/512, 1/65536)
 */
#ifndef NUMKONG_CAST_NEON_H
#define NUMKONG_CAST_NEON_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEON_

#include "numkong/types.h"       // `nk_u8_t`
#include "numkong/cast/serial.h" // `nk_cast_serial`, `nk_dtype_bits`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif

#pragma region Type Punned Loads and Stores

/** Type-agnostic 128-bit full load (NEON). */
NUMKONG_INLINE void nk_load_b128_neon_(void const *src, nk_b128_vec_t *dst) {
    dst->u8x16 = vld1q_u8((nk_u8_t const *)src);
}

/** Type-agnostic 256-bit full load (NEON). */
NUMKONG_INLINE void nk_load_b256_neon_(void const *src, nk_b256_vec_t *dst) {
    dst->u8x16s[0] = vld1q_u8((nk_u8_t const *)src);
    dst->u8x16s[1] = vld1q_u8((nk_u8_t const *)src + 16);
}

/** Type-agnostic 128-bit full store (NEON). */
NUMKONG_INLINE void nk_store_b128_neon_(nk_b128_vec_t const *src, void *dst) { vst1q_u8((nk_u8_t *)dst, src->u8x16); }

/** Type-agnostic 256-bit full store (NEON). */
NUMKONG_INLINE void nk_store_b256_neon_(nk_b256_vec_t const *src, void *dst) {
    vst1q_u8((nk_u8_t *)dst, src->u8x16s[0]);
    vst1q_u8((nk_u8_t *)dst + 16, src->u8x16s[1]);
}

/** Type-agnostic 512-bit full store (NEON). */
NUMKONG_INLINE void nk_store_b512_neon_(nk_b512_vec_t const *src, void *dst) {
    vst1q_u8((nk_u8_t *)dst, src->u8x16s[0]), vst1q_u8((nk_u8_t *)dst + 16, src->u8x16s[1]);
    vst1q_u8((nk_u8_t *)dst + 32, src->u8x16s[2]), vst1q_u8((nk_u8_t *)dst + 48, src->u8x16s[3]);
}

/** Type-agnostic 64-bit full load (NEON). */
NUMKONG_INLINE void nk_load_b64_neon_(void const *src, nk_b64_vec_t *dst) { dst->u8x8 = vld1_u8((nk_u8_t const *)src); }

/**
 *  @brief 8-lane @c uint16x8_t splat that hides the source from the optimizer.
 *
 *  GCC 13 lowers <tt>vdupq_n_u16(X)</tt> to <tt>fmov v.8h, #imm</tt> (a FEAT_FP16 encoding) whenever X matches a
 *  representable FP16 immediate, including bf16 bit patterns like 1.0 (<tt>0x3F80</tt>). That fails to
 *  assemble under a @c +bf16-only pragma. The empty @c __asm__ constraint instead forces the pair
 *  <tt>mov w; dup v.8h, w</tt>, valid on plain @c armv8-a+simd. No-op on Clang, and skipped on MSVC, as
 *  neither is affected.
 */
NUMKONG_INLINE uint16x8_t nk_splat_u16x8_neon_(nk_u16_t bits) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+r"(bits));
#endif
    return vdupq_n_u16(bits);
}

/** Type-agnostic partial load of @p n bytes, up to 8, as two overlapping words, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b8x8_neon_(void const *src, nk_b64_vec_t *dst, nk_size_t n) {
    nk_byte_t const *bytes = (nk_byte_t const *)src;
    nk_u64_t word = 0;
    if (n < 2) {
        if (n) word = bytes[0];
    }
    else if (n < 4) {
        nk_u64_t const first = *(nk_u16_unaligned_t const *)bytes, last = *(nk_u16_unaligned_t const *)(bytes + n - 2);
        word = first | last << (8 * (n - 2));
    }
    else if (n < 8) {
        nk_u64_t const first = *(nk_u32_unaligned_t const *)bytes, last = *(nk_u32_unaligned_t const *)(bytes + n - 4);
        word = first | last << (8 * (n - 4));
    }
    else word = *(nk_u64_unaligned_t const *)bytes;
    dst->u8x8 = vcreate_u8(word);
}

/** Type-agnostic partial store of @p n bytes, up to 8, as two overlapping words. */
NUMKONG_INLINE void nk_partial_store_b8x8_neon_(nk_b64_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *bytes = (nk_byte_t *)dst;
    nk_u64_t const word = vget_lane_u64(vreinterpret_u64_u8(src->u8x8), 0);
    if (n < 2) {
        if (n) bytes[0] = (nk_byte_t)word;
    }
    else if (n < 4) {
        *(nk_u16_unaligned_t *)bytes = (nk_u16_t)word;
        *(nk_u16_unaligned_t *)(bytes + n - 2) = (nk_u16_t)(word >> (8 * (n - 2)));
    }
    else if (n < 8) {
        *(nk_u32_unaligned_t *)bytes = (nk_u32_t)word;
        *(nk_u32_unaligned_t *)(bytes + n - 4) = (nk_u32_t)(word >> (8 * (n - 4)));
    }
    else vst1_u8(bytes, src->u8x8);
}

/** Type-agnostic partial load of @p n bytes, up to 16: past 8, the first 8 plus the 8 ending at
 *  @p n shifted past the bytes the first already holds. */
NUMKONG_INLINE void nk_partial_load_b8x16_neon_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_byte_t const *bytes = (nk_byte_t const *)src;
    if (n <= 8) {
        nk_b64_vec_t low_vec;
        nk_partial_load_b8x8_neon_(bytes, &low_vec, n);
        dst->u8x16 = vcombine_u8(low_vec.u8x8, vdup_n_u8(0));
    }
    else if (n < 16) {
        uint64x1_t const last_u64x1 = vreinterpret_u64_u8(vld1_u8(bytes + n - 8));
        uint64x1_t const high_u64x1 = vshl_u64(last_u64x1, vdup_n_s64(-8 * (nk_i64_t)(16 - n)));
        dst->u8x16 = vcombine_u8(vld1_u8(bytes), vreinterpret_u8_u64(high_u64x1));
    }
    else dst->u8x16 = vld1q_u8(bytes);
}

/** Type-agnostic partial store of @p n bytes, up to 16: past 8, the first 8 plus the 8 ending at
 *  @p n picked by <tt>TBL</tt>, whose overlap rewrites equal bytes. */
NUMKONG_INLINE void nk_partial_store_b8x16_neon_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *bytes = (nk_byte_t *)dst;
    uint8x16_t const values_u8x16 = src->u8x16;
    if (n <= 8) {
        nk_b64_vec_t low_vec;
        low_vec.u8x8 = vget_low_u8(values_u8x16);
        nk_partial_store_b8x8_neon_(&low_vec, bytes, n);
    }
    else if (n < 16) {
        uint8x8_t const last_u8x8 = vadd_u8(vcreate_u8(0x0706050403020100ull), vdup_n_u8((nk_u8_t)(n - 8)));
        vst1_u8(bytes, vget_low_u8(values_u8x16));
        vst1_u8(bytes + n - 8, vqtbl1_u8(values_u8x16, last_u8x8));
    }
    else vst1q_u8(bytes, values_u8x16);
}

/** Type-agnostic partial load of @p n bytes, up to 32, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b8x32_neon_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_byte_t const *bytes = (nk_byte_t const *)src;
    nk_size_t const count = n < 32 ? n : 32;
    nk_b128_vec_t low_vec, high_vec;
    if (count <= 16) nk_partial_load_b8x16_neon_(bytes, &low_vec, count), high_vec.u8x16 = vdupq_n_u8(0);
    else low_vec.u8x16 = vld1q_u8(bytes), nk_partial_load_b8x16_neon_(bytes + 16, &high_vec, count - 16);
    dst->u8x16s[0] = low_vec.u8x16, dst->u8x16s[1] = high_vec.u8x16;
}

/** Type-agnostic partial store of @p n bytes, up to 32. */
NUMKONG_INLINE void nk_partial_store_b8x32_neon_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    nk_byte_t *bytes = (nk_byte_t *)dst;
    nk_size_t const count = n < 32 ? n : 32;
    nk_b128_vec_t half_vec;
    if (count <= 16) {
        half_vec.u8x16 = src->u8x16s[0];
        nk_partial_store_b8x16_neon_(&half_vec, bytes, count);
    }
    else {
        vst1q_u8(bytes, src->u8x16s[0]);
        half_vec.u8x16 = src->u8x16s[1];
        nk_partial_store_b8x16_neon_(&half_vec, bytes + 16, count - 16);
    }
}

/** Type-agnostic partial load of @p n bytes, up to 4, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b8x4_neon_(void const *src, nk_b32_vec_t *dst, nk_size_t n) {
    nk_b64_vec_t word_vec;
    nk_partial_load_b8x8_neon_(src, &word_vec, n < 4 ? n : 4);
    dst->u32 = vget_lane_u32(word_vec.u32x2, 0);
}

/** Type-agnostic partial store of @p n bytes, up to 4. */
NUMKONG_INLINE void nk_partial_store_b8x4_neon_(nk_b32_vec_t const *src, void *dst, nk_size_t n) {
    nk_b64_vec_t word_vec;
    word_vec.u32x2 = vdup_n_u32(src->u32);
    nk_partial_store_b8x8_neon_(&word_vec, dst, n < 4 ? n : 4);
}

/** Type-agnostic partial load of @p n 16-bit elements, up to 8, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b16x8_neon_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_neon_(src, dst, (n < 8 ? n : 8) * sizeof(nk_u16_t));
}

/** Type-agnostic partial store of @p n 16-bit elements, up to 8. */
NUMKONG_INLINE void nk_partial_store_b16x8_neon_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b8x16_neon_(src, dst, (n < 8 ? n : 8) * sizeof(nk_u16_t));
}

/** Type-agnostic partial load of @p n 16-bit elements, up to 16, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b16x16_neon_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x32_neon_(src, dst, (n < 16 ? n : 16) * sizeof(nk_u16_t));
}

/** Type-agnostic partial store of @p n 16-bit elements, up to 16. */
NUMKONG_INLINE void nk_partial_store_b16x16_neon_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b8x32_neon_(src, dst, (n < 16 ? n : 16) * sizeof(nk_u16_t));
}

/** Type-agnostic partial load of @p n 16-bit elements, up to 4, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b16x4_neon_(void const *src, nk_b64_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x8_neon_(src, dst, (n < 4 ? n : 4) * sizeof(nk_u16_t));
}

/** Type-agnostic partial store of @p n 16-bit elements, up to 4. */
NUMKONG_INLINE void nk_partial_store_b16x4_neon_(nk_b64_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b8x8_neon_(src, dst, (n < 4 ? n : 4) * sizeof(nk_u16_t));
}

/** Type-agnostic partial load of @p n 32-bit elements, up to 4, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b32x4_neon_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_neon_(src, dst, (n < 4 ? n : 4) * sizeof(nk_u32_t));
}

/** Type-agnostic partial store of @p n 32-bit elements, up to 4. */
NUMKONG_INLINE void nk_partial_store_b32x4_neon_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b8x16_neon_(src, dst, (n < 4 ? n : 4) * sizeof(nk_u32_t));
}

/** Type-agnostic partial load of @p n 32-bit elements, up to 8, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b32x8_neon_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x32_neon_(src, dst, (n < 8 ? n : 8) * sizeof(nk_u32_t));
}

/** Type-agnostic partial store of @p n 32-bit elements, up to 8. */
NUMKONG_INLINE void nk_partial_store_b32x8_neon_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b8x32_neon_(src, dst, (n < 8 ? n : 8) * sizeof(nk_u32_t));
}

/** Type-agnostic partial load of @p n 32-bit elements, up to 2, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b32x2_neon_(void const *src, nk_b64_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x8_neon_(src, dst, (n < 2 ? n : 2) * sizeof(nk_u32_t));
}

/** Type-agnostic partial store of @p n 32-bit elements, up to 2. */
NUMKONG_INLINE void nk_partial_store_b32x2_neon_(nk_b64_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b8x8_neon_(src, dst, (n < 2 ? n : 2) * sizeof(nk_u32_t));
}

/** Type-agnostic partial load of @p n 64-bit elements, up to 2, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b64x2_neon_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_neon_(src, dst, (n < 2 ? n : 2) * sizeof(nk_u64_t));
}

/** Type-agnostic partial store of @p n 64-bit elements, up to 2. */
NUMKONG_INLINE void nk_partial_store_b64x2_neon_(nk_b128_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b8x16_neon_(src, dst, (n < 2 ? n : 2) * sizeof(nk_u64_t));
}

/** Type-agnostic partial load of @p n 64-bit elements, up to 4, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b64x4_neon_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x32_neon_(src, dst, (n < 4 ? n : 4) * sizeof(nk_u64_t));
}

/** Type-agnostic partial store of @p n 64-bit elements, up to 4. */
NUMKONG_INLINE void nk_partial_store_b64x4_neon_(nk_b256_vec_t const *src, void *dst, nk_size_t n) {
    nk_partial_store_b8x32_neon_(src, dst, (n < 4 ? n : 4) * sizeof(nk_u64_t));
}

/** Partial load of @p n 4-bit values, up to 32, in whole bytes, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b4x32_neon_(void const *src, nk_b128_vec_t *dst, nk_size_t n) {
    nk_partial_load_b8x16_neon_(src, dst, n / NUMKONG_NIBBLES_PER_BYTE);
}

/** Partial load of @p n_bits 1-bit values, up to 128, in whole bytes, zeros past them. */
NUMKONG_INLINE void nk_partial_load_b1x128_neon_(void const *src, nk_b128_vec_t *dst, nk_size_t n_bits) {
    nk_partial_load_b8x16_neon_(src, dst, n_bits / NUMKONG_BITS_PER_BYTE);
}

/** Gathers @p n 8-bit elements, up to 16, @p stride_elements apart, zeros past them. */
NUMKONG_INLINE void nk_strided_load_b8x16_neon_(void const *src, nk_size_t stride_elements, nk_b128_vec_t *dst,
                                                nk_size_t n) {
    nk_byte_t const *bytes = (nk_byte_t const *)src;
    nk_size_t const count = n < 16 ? n : 16;
    nk_u64_t low = 0, high = 0;
    nk_size_t i = 0;
    for (; i < count && i < 8; ++i) low |= (nk_u64_t)bytes[i * stride_elements] << (8 * i);
    for (; i < count; ++i) high |= (nk_u64_t)bytes[i * stride_elements] << (8 * (i - 8));
    dst->u64x2 = vcombine_u64(vcreate_u64(low), vcreate_u64(high));
}

/** Gathers @p n 16-bit elements, up to 8, @p stride_elements apart, zeros past them. */
NUMKONG_INLINE void nk_strided_load_b16x8_neon_(void const *src, nk_size_t stride_elements, nk_b128_vec_t *dst,
                                                nk_size_t n) {
    nk_byte_t const *bytes = (nk_byte_t const *)src;
    nk_size_t const stride_bytes = stride_elements * sizeof(nk_u16_t), count = n < 8 ? n : 8;
    nk_u64_t low = 0, high = 0;
    nk_size_t i = 0;
    for (; i < count && i < 4; ++i)
        low |= (nk_u64_t)(*(nk_u16_unaligned_t const *)(bytes + i * stride_bytes)) << (16 * i);
    for (; i < count; ++i)
        high |= (nk_u64_t)(*(nk_u16_unaligned_t const *)(bytes + i * stride_bytes)) << (16 * (i - 4));
    dst->u64x2 = vcombine_u64(vcreate_u64(low), vcreate_u64(high));
}

/** Gathers @p n 32-bit elements, up to 4, @p stride_elements apart, zeros past them. */
NUMKONG_INLINE void nk_strided_load_b32x4_neon_(void const *src, nk_size_t stride_elements, nk_b128_vec_t *dst,
                                                nk_size_t n) {
    nk_byte_t const *bytes = (nk_byte_t const *)src;
    nk_size_t const stride_bytes = stride_elements * sizeof(nk_u32_t), count = n < 4 ? n : 4;
    nk_u64_t low = 0, high = 0;
    nk_size_t i = 0;
    for (; i < count && i < 2; ++i)
        low |= (nk_u64_t)(*(nk_u32_unaligned_t const *)(bytes + i * stride_bytes)) << (32 * i);
    for (; i < count; ++i)
        high |= (nk_u64_t)(*(nk_u32_unaligned_t const *)(bytes + i * stride_bytes)) << (32 * (i - 2));
    dst->u64x2 = vcombine_u64(vcreate_u64(low), vcreate_u64(high));
}

#pragma endregion Type Punned Loads and Stores

#pragma region Vectorized Conversions

/**
 *  @brief Convert 4x e4m3 → f32x4 via Giesen magic-multiply (NEON).
 *
 *  Reinterprets magnitude bits as a tiny f32, then multiplies by 2^(127-bias) to rebias. Handles
 *  zero, subnormals, and normals in a single VMUL. NaN fixup for magnitude 0x7F.
 *
 *  @see Half to float done quic: https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/
 */
NUMKONG_INLINE float32x4_t nk_e4m3x4_to_f32x4_neon_(nk_b32_vec_t src) {
    uint8x8_t e4m3_u8x8 = vcreate_u8(src.u32);
    uint16x8_t e4m3_u16x8 = vmovl_u8(e4m3_u8x8);
    uint32x4_t e4m3_u32x4 = vmovl_u16(vget_low_u16(e4m3_u16x8));

    // Extract sign: (raw & 0x80) << 24 → f32 sign bit
    uint32x4_t sign_u32x4 = vshlq_n_u32(vandq_u32(e4m3_u32x4, vdupq_n_u32(0x80)), 24);
    // Strip sign to get 7-bit magnitude, shift left by 20 so E4M3 exponent overlaps f32 exponent
    uint32x4_t nonsign_u32x4 = vandq_u32(e4m3_u32x4, vdupq_n_u32(0x7F));
    uint32x4_t shifted_u32x4 = vshlq_n_u32(nonsign_u32x4, 20);

    // Magic multiply: reinterpret as f32 × 2^120 rebiases from E4M3 (bias=7) to f32 (bias=127).
    float32x4_t result_f32x4 = vmulq_f32(vreinterpretq_f32_u32(shifted_u32x4),
                                         vreinterpretq_f32_u32(vdupq_n_u32(0x7B800000))); // 2^120

    // NaN fixup: E4M3FN NaN only at magnitude 0x7F → force to f32 quiet NaN
    uint32x4_t is_nan_mask_u32x4 = vceqq_u32(nonsign_u32x4, vdupq_n_u32(0x7F));
    uint32x4_t nan_u32x4 = vorrq_u32(sign_u32x4, vdupq_n_u32(0x7FC00000));
    uint32x4_t result_u32x4 = vbslq_u32(is_nan_mask_u32x4, nan_u32x4, vreinterpretq_u32_f32(result_f32x4));

    // Restore sign
    return vreinterpretq_f32_u32(vorrq_u32(result_u32x4, sign_u32x4));
}

/**
 *  @brief Convert 4x e5m2 → f32x4 via Giesen magic-multiply (NEON).
 *
 *  Reinterprets magnitude bits as a tiny f32, then multiplies by 2^(127-bias) to rebias. Handles
 *  zero, subnormals, and normals in a single VMUL. Inf/NaN fixup for exp=31.
 *
 *  @see Half to float done quic: https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/
 */
NUMKONG_INLINE float32x4_t nk_e5m2x4_to_f32x4_neon_(nk_b32_vec_t src) {
    uint8x8_t e5m2_u8x8 = vcreate_u8(src.u32);
    uint16x8_t e5m2_u16x8 = vmovl_u8(e5m2_u8x8);
    uint32x4_t e5m2_u32x4 = vmovl_u16(vget_low_u16(e5m2_u16x8));

    // Extract sign: (raw & 0x80) << 24 → f32 sign bit
    uint32x4_t sign_u32x4 = vshlq_n_u32(vandq_u32(e5m2_u32x4, vdupq_n_u32(0x80)), 24);
    // Strip sign to get 7-bit magnitude, shift left by 21 so E5M2 exponent overlaps f32 exponent
    uint32x4_t nonsign_u32x4 = vandq_u32(e5m2_u32x4, vdupq_n_u32(0x7F));
    uint32x4_t is_nan_u32x4 = vcgtq_u32(nonsign_u32x4, vdupq_n_u32(0x7C));
    nonsign_u32x4 = vbslq_u32(is_nan_u32x4, vdupq_n_u32(0x7E), nonsign_u32x4);
    uint32x4_t shifted_u32x4 = vshlq_n_u32(nonsign_u32x4, 21);

    // Magic multiply: reinterpret as f32 × 2^112 rebiases from E5M2 (bias=15) to f32 (bias=127).
    float32x4_t result_f32x4 = vmulq_f32(vreinterpretq_f32_u32(shifted_u32x4),
                                         vreinterpretq_f32_u32(vdupq_n_u32(0x77800000))); // 2^112

    // Inf/NaN fixup: nonsign > 123 means exp=31 → force f32 exponent to 255
    uint32x4_t is_infnan_u32x4 = vcgtq_u32(nonsign_u32x4, vdupq_n_u32(123));
    uint32x4_t result_u32x4 = vorrq_u32(vreinterpretq_u32_f32(result_f32x4),
                                        vandq_u32(is_infnan_u32x4, vdupq_n_u32(0x7F800000)));

    // Restore sign
    return vreinterpretq_f32_u32(vorrq_u32(result_u32x4, sign_u32x4));
}

/** Convert 8x e4m3 → f16x8 via bit manipulation (NEON). E4M3FN format: S EEEE MMM (bias=7). F16: S
 *  EEEEE MMMMMMMMMM (bias=15). E4M3FN has no ∞; only exp=15, mant=7 is NaN. exp=15, mant ∈ [0,6]
 *  are valid normals. */
NUMKONG_INLINE float16x8_t nk_e4m3x8_to_f16x8_neon_(uint8x8_t e4m3_u8x8) {
    uint16x8_t e4m3_u16x8 = vmovl_u8(e4m3_u8x8);
    uint16x8_t sign_u16x8 = vshlq_n_u16(vandq_u16(e4m3_u16x8, vdupq_n_u16(0x80)), 8); // sign << 15
    uint16x8_t exponent_u16x8 = vandq_u16(vshrq_n_u16(e4m3_u16x8, 3), vdupq_n_u16(0x0F));
    uint16x8_t mantissa_u16x8 = vandq_u16(e4m3_u16x8, vdupq_n_u16(0x07));

    // Normal path: F16_exp = E4M3_exp + 8, F16_mant = E4M3_mant << 7
    uint16x8_t f16_exponent_u16x8 = vshlq_n_u16(vaddq_u16(exponent_u16x8, vdupq_n_u16(8)), 10);
    uint16x8_t f16_mantissa_u16x8 = vshlq_n_u16(mantissa_u16x8, 7);
    uint16x8_t normal_u16x8 = vorrq_u16(sign_u16x8, vorrq_u16(f16_exponent_u16x8, f16_mantissa_u16x8));

    // Subnormal path (exp=0, mant ≠ 0): E4M3 subnormal value = mant × 2⁻⁹ = mant ÷ 512
    // Compute arithmetically: mant → f32 → multiply → f16
    float32x4_t subnormal_low_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mantissa_u16x8))),
                                                  1.0f / 512.0f);
    float32x4_t subnormal_high_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(mantissa_u16x8)), 1.0f / 512.0f);
    uint16x8_t subnormal_abs_u16x8 = vreinterpretq_u16_f16(
        vcombine_f16(vcvt_f16_f32(subnormal_low_f32x4), vcvt_f16_f32(subnormal_high_f32x4)));
    uint16x8_t subnormal_u16x8 = vorrq_u16(subnormal_abs_u16x8, sign_u16x8);

    // NaN path: E4M3FN only has NaN when exp=15 and mant=7 (0x7F or 0xFF)
    uint16x8_t nan_u16x8 = vorrq_u16(sign_u16x8, vdupq_n_u16(0x7E00)); // F16 quiet NaN
    uint16x8_t is_nan_mask_u16x8 = vandq_u16(vceqq_u16(exponent_u16x8, vdupq_n_u16(15)),
                                             vceqq_u16(mantissa_u16x8, vdupq_n_u16(7)));

    // Blend paths: subnormal when exp=0, NaN when exp=15 && mant=7, else normal
    uint16x8_t exponent_zero_mask_u16x8 = vceqq_u16(exponent_u16x8, vdupq_n_u16(0));
    uint16x8_t result_u16x8 = vbslq_u16(exponent_zero_mask_u16x8, subnormal_u16x8, normal_u16x8);
    result_u16x8 = vbslq_u16(is_nan_mask_u16x8, nan_u16x8, result_u16x8);
    return vreinterpretq_f16_u16(result_u16x8);
}

/**
 *  @brief Convert 16x e4m3 → 2x f16x8 via TBL lookup (NEON).
 *
 *  E4M3FN format: S EEEE MMM (bias=7) → F16: S EEEEE MMMMMMMMMM (bias=15). Uses sign symmetry, as
 *  negative LUT entries equal positive ones XOR 0x80: strips the sign, looks up the 7-bit absolute
 *  value in 2× VQTBL4 over 128 bytes, then ORs the sign back. The low byte comes from arithmetic,
 *  (has_exp && !nan) ? (lsb << 7) : 0. Exact for all 256 input values, subnormals and NaN included.
 *
 *  Performance per 16 elements: ~10-12 instructions, versus ~40 for 2× @c nk_e4m3x8_to_f16x8_neon_.
 */
NUMKONG_INLINE void nk_e4m3x16_to_f16x8x2_neon_(uint8x16_t input_u8x16, float16x8_t *result_low_f16x8,
                                                float16x8_t *result_high_f16x8) {
    // Precomputed LUT: F16 high byte for unsigned 7-bit e4m3 values (sign handled separately).
    // Quadrant 0: |e4m3| bytes 0x00..0x3F (exp=0..7)
    static nk_u8_t const table_q0_u8x64[64] = {
        0x00, 0x18, 0x1C, 0x1E, 0x20, 0x21, 0x22, 0x23, 0x24, 0x24, 0x25, 0x25, 0x26, 0x26, 0x27, 0x27,
        0x28, 0x28, 0x29, 0x29, 0x2A, 0x2A, 0x2B, 0x2B, 0x2C, 0x2C, 0x2D, 0x2D, 0x2E, 0x2E, 0x2F, 0x2F,
        0x30, 0x30, 0x31, 0x31, 0x32, 0x32, 0x33, 0x33, 0x34, 0x34, 0x35, 0x35, 0x36, 0x36, 0x37, 0x37,
        0x38, 0x38, 0x39, 0x39, 0x3A, 0x3A, 0x3B, 0x3B, 0x3C, 0x3C, 0x3D, 0x3D, 0x3E, 0x3E, 0x3F, 0x3F,
    };
    // Quadrant 1: |e4m3| bytes 0x40..0x7F (exp=8..15)
    static nk_u8_t const table_q1_u8x64[64] = {
        0x40, 0x40, 0x41, 0x41, 0x42, 0x42, 0x43, 0x43, 0x44, 0x44, 0x45, 0x45, 0x46, 0x46, 0x47, 0x47,
        0x48, 0x48, 0x49, 0x49, 0x4A, 0x4A, 0x4B, 0x4B, 0x4C, 0x4C, 0x4D, 0x4D, 0x4E, 0x4E, 0x4F, 0x4F,
        0x50, 0x50, 0x51, 0x51, 0x52, 0x52, 0x53, 0x53, 0x54, 0x54, 0x55, 0x55, 0x56, 0x56, 0x57, 0x57,
        0x58, 0x58, 0x59, 0x59, 0x5A, 0x5A, 0x5B, 0x5B, 0x5C, 0x5C, 0x5D, 0x5D, 0x5E, 0x5E, 0x5F, 0x7E,
    };

    uint8x16x4_t lut_q0_u8x16x4 = vld1q_u8_x4(table_q0_u8x64);
    uint8x16x4_t lut_q1_u8x16x4 = vld1q_u8_x4(table_q1_u8x64);

    // Strip sign bit, work with 7-bit absolute value
    uint8x16_t sign_u8x16 = vandq_u8(input_u8x16, vdupq_n_u8(0x80));
    uint8x16_t abs_u8x16 = vandq_u8(input_u8x16, vdupq_n_u8(0x7F));

    // High byte via 2× VQTBL4 on unsigned index, then OR sign back.
    // VQTBL4 returns 0 for out-of-range indices (>= 64), so results OR together cleanly.
    uint8x16_t high_q0_u8x16 = vqtbl4q_u8(lut_q0_u8x16x4, abs_u8x16);
    uint8x16_t offset_q1_u8x16 = vsubq_u8(abs_u8x16, vdupq_n_u8(64));
    uint8x16_t high_q1_u8x16 = vqtbl4q_u8(lut_q1_u8x16x4, offset_q1_u8x16);
    uint8x16_t high_bytes_u8x16 = vorrq_u8(vorrq_u8(high_q0_u8x16, high_q1_u8x16), sign_u8x16);

    // Low byte: (lsb << 7), masked to 0 for subnormals (exp=0) and NaN (exp=15, mant=7)
    uint8x16_t lsb_shifted_u8x16 = vshlq_n_u8(input_u8x16, 7);
    uint8x16_t exponent_u8x16 = vandq_u8(input_u8x16, vdupq_n_u8(0x78));
    uint8x16_t has_exponent_u8x16 = vcgtq_u8(exponent_u8x16, vdupq_n_u8(0));
    // Exclude NaN: |input| == 0x7F means exp=15, mant=7
    uint8x16_t abs_input_u8x16 = vandq_u8(input_u8x16, vdupq_n_u8(0x7F));
    uint8x16_t not_nan_u8x16 = vmvnq_u8(vceqq_u8(abs_input_u8x16, vdupq_n_u8(0x7F)));
    uint8x16_t low_bytes_u8x16 = vandq_u8(lsb_shifted_u8x16, vandq_u8(has_exponent_u8x16, not_nan_u8x16));

    // ZIP to interleave: [l0,l1..l15] + [h0,h1..h15] → [l0,h0,l1,h1..] (little-endian f16)
    uint8x16x2_t interleaved_u8x16x2 = vzipq_u8(low_bytes_u8x16, high_bytes_u8x16);
    *result_low_f16x8 = vreinterpretq_f16_u8(interleaved_u8x16x2.val[0]);
    *result_high_f16x8 = vreinterpretq_f16_u8(interleaved_u8x16x2.val[1]);
}

/** Widens 16 E4M3 codes to F16 of value × 2⁻⁸, exactly, subnormals included, NaN codes staying NaN.
 *  Subnormal codes become F16 subnormals, which FMLAL reads as zero once FPCR.FZ16 is set, so FMLAL
 *  kernels on these values need FZ16 clear, as NumKong's builds leave it. */
NUMKONG_INLINE void nk_e4m3x16_to_f16x8x2_shifted_neon_(uint8x16_t codes_u8x16, float16x8_t *low_f16x8,
                                                        float16x8_t *high_f16x8) {
    uint8x16_t const magnitudes_u8x16 = vandq_u8(codes_u8x16, vdupq_n_u8(0x7F));
    // The NaN magnitude 0x7F becomes 0xFF, which shifts into the F16 NaN 0x7F80
    uint8x16_t const marked_u8x16 = vorrq_u8(magnitudes_u8x16, vceqq_u8(magnitudes_u8x16, vdupq_n_u8(0x7F)));
    uint16x8_t const sign_u16x8 = vdupq_n_u16(0x8000);
    *low_f16x8 = vreinterpretq_f16_u16(
        vbslq_u16(sign_u16x8, vshll_n_u8(vget_low_u8(codes_u8x16), 8), vshll_n_u8(vget_low_u8(marked_u8x16), 7)));
    *high_f16x8 = vreinterpretq_f16_u16(
        vbslq_u16(sign_u16x8, vshll_high_n_u8(codes_u8x16, 8), vshll_high_n_u8(marked_u8x16, 7)));
}

/** Widens 8 UE4M3 scales to F16 of value × 2⁻⁸, exactly, subnormals included, 0x7F staying NaN. */
NUMKONG_INLINE float16x8_t nk_ue4m3x8_to_f16x8_shifted_neon_(uint8x8_t scales_u8x8) {
    uint8x8_t const codes_u8x8 = vand_u8(scales_u8x8, vdup_n_u8(0x7F));
    // The NaN code 0x7F becomes 0xFF, which shifts into the F16 NaN 0x7F80
    uint8x8_t const marked_u8x8 = vorr_u8(codes_u8x8, vceq_u8(codes_u8x8, vdup_n_u8(0x7F)));
    return vreinterpretq_f16_u16(vshll_n_u8(marked_u8x8, 7));
}

/** Loads 16 E4M3 codes as F16 of value × 2⁻⁸ through @c nk_e4m3x16_to_f16x8x2_shifted_neon_. */
NUMKONG_INLINE void nk_load_e4m3x16_to_f16x16_shifted_neon_(void const *src, nk_b256_vec_t *dst) {
    float16x8_t low_f16x8, high_f16x8;
    nk_e4m3x16_to_f16x8x2_shifted_neon_(vld1q_u8((nk_u8_t const *)src), &low_f16x8, &high_f16x8);
    dst->u16x8s[0] = vreinterpretq_u16_f16(low_f16x8), dst->u16x8s[1] = vreinterpretq_u16_f16(high_f16x8);
}

/** Loads the first @p n of 16 E4M3 codes as F16 of value × 2⁻⁸, zeros past them. */
NUMKONG_INLINE void nk_partial_load_e4m3x16_to_f16x16_shifted_neon_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_neon_(src, &codes_vec, n);
    nk_load_e4m3x16_to_f16x16_shifted_neon_(&codes_vec, dst);
}

/** Convert 8x e5m2 → f16x8 via bit shift (NEON). E5M2 (bias=15) and F16 (bias=15) share the same
 *  exponent bias, so conversion is trivial. E5M2: S EEEEE MM → F16: S EEEEE MM 00000000. Zero,
 *  subnormals, normals and infinities pass through, and NaN codes become the canonical 0x7E. */
NUMKONG_INLINE float16x8_t nk_e5m2x8_to_f16x8_neon_(uint8x8_t e5m2_u8x8) {
    uint16x8_t e5m2_u16x8 = vmovl_u8(e5m2_u8x8);
    uint16x8_t sign_u16x8 = vandq_u16(e5m2_u16x8, vdupq_n_u16(0x80));
    uint16x8_t lower7_u16x8 = vandq_u16(e5m2_u16x8, vdupq_n_u16(0x7F));
    uint16x8_t is_nan_u16x8 = vcgtq_u16(lower7_u16x8, vdupq_n_u16(0x7C));
    lower7_u16x8 = vbslq_u16(is_nan_u16x8, vdupq_n_u16(0x7E), lower7_u16x8);
    return vreinterpretq_f16_u16(vshlq_n_u16(vorrq_u16(lower7_u16x8, sign_u16x8), 8));
}

/** Convert 8x e2m3 → f16x8 via direct bit manipulation (NEON). E2M3FN (FP6): S EE MMM (bias=1) →
 *  F16: S EEEEE MMMMMMMMMM (bias=15). Handles subnormals (exp=0) via arithmetic conversion. No
 *  Inf/NaN in E2M3FN. */
NUMKONG_INLINE float16x8_t nk_e2m3x8_to_f16x8_neon_(uint8x8_t e2m3_u8x8) {
    // Widen to 16-bit for NEON operations
    uint16x8_t e2m3_u16x8 = vmovl_u8(e2m3_u8x8);

    // Extract fields: format is 0b00SEEMMM (6 bits used)
    uint16x8_t sign_u16x8 = vshlq_n_u16(vandq_u16(e2m3_u16x8, vdupq_n_u16(0x20)), 10);    // sign << 15
    uint16x8_t exponent_u16x8 = vandq_u16(vshrq_n_u16(e2m3_u16x8, 3), vdupq_n_u16(0x03)); // 2-bit exp
    uint16x8_t mantissa_u16x8 = vandq_u16(e2m3_u16x8, vdupq_n_u16(0x07));                 // 3-bit mant

    // Normal path: F16_exp = E2M3_exp + 14, F16_mant = E2M3_mant << 7
    uint16x8_t exponent_rebiased_u16x8 = vaddq_u16(exponent_u16x8, vdupq_n_u16(14));
    uint16x8_t exponent_positioned_u16x8 = vshlq_n_u16(exponent_rebiased_u16x8, 10);
    uint16x8_t mantissa_positioned_u16x8 = vshlq_n_u16(mantissa_u16x8, 7);
    uint16x8_t normal_u16x8 = vorrq_u16(sign_u16x8, vorrq_u16(exponent_positioned_u16x8, mantissa_positioned_u16x8));

    // Subnormal path (exp=0): E2M3 subnormal = mant / 8
    // Compute via f32: mant → f32 → multiply → f16
    float32x4_t subnormal_low_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mantissa_u16x8))), 1.0f / 8.0f);
    float32x4_t subnormal_high_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(mantissa_u16x8)), 1.0f / 8.0f);
    uint16x8_t subnormal_abs_u16x8 = vreinterpretq_u16_f16(
        vcombine_f16(vcvt_f16_f32(subnormal_low_f32x4), vcvt_f16_f32(subnormal_high_f32x4)));
    uint16x8_t subnormal_u16x8 = vorrq_u16(subnormal_abs_u16x8, sign_u16x8);

    // Blend: use subnormal result when exp=0, else normal
    uint16x8_t exponent_zero_mask_u16x8 = vceqq_u16(exponent_u16x8, vdupq_n_u16(0));
    uint16x8_t result_u16x8 = vbslq_u16(exponent_zero_mask_u16x8, subnormal_u16x8, normal_u16x8);

    return vreinterpretq_f16_u16(result_u16x8);
}

/** Convert 8x e3m2 → f16x8 via direct bit manipulation (NEON). E3M2FN (FP6): S EEE MM (bias=3) →
 *  F16: S EEEEE MMMMMMMMMM (bias=15). Handles subnormals (exp=0) via arithmetic conversion. No
 *  Inf/NaN in E3M2FN. */
NUMKONG_INLINE float16x8_t nk_e3m2x8_to_f16x8_neon_(uint8x8_t e3m2_u8x8) {
    // Widen to 16-bit for NEON operations
    uint16x8_t e3m2_u16x8 = vmovl_u8(e3m2_u8x8);

    // Extract fields: format is 0b00SEEEMM (6 bits used)
    uint16x8_t sign_u16x8 = vshlq_n_u16(vandq_u16(e3m2_u16x8, vdupq_n_u16(0x20)), 10);    // sign << 15
    uint16x8_t exponent_u16x8 = vandq_u16(vshrq_n_u16(e3m2_u16x8, 2), vdupq_n_u16(0x07)); // 3-bit exp
    uint16x8_t mantissa_u16x8 = vandq_u16(e3m2_u16x8, vdupq_n_u16(0x03));                 // 2-bit mant

    // Normal path: F16_exp = E3M2_exp + 12, F16_mant = E3M2_mant << 8
    uint16x8_t exponent_rebiased_u16x8 = vaddq_u16(exponent_u16x8, vdupq_n_u16(12));
    uint16x8_t exponent_positioned_u16x8 = vshlq_n_u16(exponent_rebiased_u16x8, 10);
    uint16x8_t mantissa_positioned_u16x8 = vshlq_n_u16(mantissa_u16x8, 8);
    uint16x8_t normal_u16x8 = vorrq_u16(sign_u16x8, vorrq_u16(exponent_positioned_u16x8, mantissa_positioned_u16x8));

    // Subnormal path (exp=0): E3M2 subnormal = mant × 2^(-2) × (1/4) = mant / 16
    // Compute via f32: mant → f32 → multiply → f16
    float32x4_t subnormal_low_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mantissa_u16x8))), 1.0f / 16.0f);
    float32x4_t subnormal_high_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(mantissa_u16x8)), 1.0f / 16.0f);
    uint16x8_t subnormal_abs_u16x8 = vreinterpretq_u16_f16(
        vcombine_f16(vcvt_f16_f32(subnormal_low_f32x4), vcvt_f16_f32(subnormal_high_f32x4)));
    uint16x8_t subnormal_u16x8 = vorrq_u16(subnormal_abs_u16x8, sign_u16x8);

    // Blend: use subnormal result when exp=0, else normal
    uint16x8_t exponent_zero_mask_u16x8 = vceqq_u16(exponent_u16x8, vdupq_n_u16(0));
    uint16x8_t result_u16x8 = vbslq_u16(exponent_zero_mask_u16x8, subnormal_u16x8, normal_u16x8);

    return vreinterpretq_f16_u16(result_u16x8);
}

/** Convert 16x e2m3 → 2x f16x8 via TBL lookup (NEON). E2M3FN (FP6): S EE MMM (bias=1) → F16: S
 *  EEEEE MMMMMMMMMM (bias=15). Uses precomputed lookup tables for 64 possible 6-bit values. VQTBL4
 *  byte shuffle (p01) + VZIP interleave (p01) (~6 instructions, parallel execution) */
NUMKONG_INLINE void nk_e2m3x16_to_f16x8x2_neon_(uint8x16_t input_u8x16, float16x8_t *result_low_f16x8,
                                                float16x8_t *result_high_f16x8) {
    // E2M3FN → F16 conversion using TBL for high byte, arithmetic for low byte.
    // Sign symmetry: negative half = positive XOR 0x80, so we strip sign (bit 5),
    // lookup unsigned 5-bit value in VQTBL2 (32 bytes), then OR sign back.
    // E2M3FN: sign(1) exp(2) mant(3), bias=1
    // F16: sign(1) exp(5) mant(10), bias=15
    // Normal (exp!=0): f16 = (sign << 15) | ((exp + 14) << 10) | (mant << 7)
    // Subnormal (exp=0): f16 = mant/8 converted to f16
    //
    // Low byte pattern: E2M3 has 3 mantissa bits → f16 bits 9-7, so low byte (bits 7-0) is:
    //   - Subnormals (exp=0): always 0x00
    //   - Normals (exp ≠ 0): (mant & 1) << 7 = 0x00 or 0x80
    //
    // This simple pattern can be computed arithmetically, saving table registers!
    static nk_u8_t const table_high_u8x32[32] = {
        0x00, 0x30, 0x34, 0x36, 0x38, 0x39, 0x3A, 0x3B, // exp=0 (subnormals)
        0x3C, 0x3C, 0x3D, 0x3D, 0x3E, 0x3E, 0x3F, 0x3F, // exp=1 → f16_exp=15 (0x3C-0x3F)
        0x40, 0x40, 0x41, 0x41, 0x42, 0x42, 0x43, 0x43, // exp=2 → f16_exp=16 (0x40-0x43)
        0x44, 0x44, 0x45, 0x45, 0x46, 0x46, 0x47, 0x47, // exp=3 → f16_exp=17 (0x44-0x47)
    };

    // Load unsigned high byte table (2 registers instead of 4)
    uint8x16x2_t table_high_u8x16x2 = vld1q_u8_x2(table_high_u8x32);

    // Extract sign (bit 5 → bit 7 for F16 high byte) and 5-bit unsigned index
    uint8x16_t sign_u8x16 = vshlq_n_u8(vandq_u8(input_u8x16, vdupq_n_u8(0x20)), 2);
    uint8x16_t abs_indices_u8x16 = vandq_u8(input_u8x16, vdupq_n_u8(0x1F));

    // High bytes via VQTBL2 on unsigned index, then OR sign back
    uint8x16_t high_bytes_u8x16 = vorrq_u8(vqtbl2q_u8(table_high_u8x16x2, abs_indices_u8x16), sign_u8x16);

    // Low bytes via arithmetic: (exp != 0) ? (bit0 << 7) : 0
    // This uses shift/logic ports instead of permute port, and frees 4 registers
    uint8x16_t shifted_u8x16 = vshlq_n_u8(input_u8x16, 7);                 // bit 0 → bit 7
    uint8x16_t exponent_u8x16 = vandq_u8(input_u8x16, vdupq_n_u8(0x18));   // isolate exp (bits 4-3)
    uint8x16_t is_normal_u8x16 = vcgtq_u8(exponent_u8x16, vdupq_n_u8(0));  // 0xFF if exp ≠ 0
    uint8x16_t low_bytes_u8x16 = vandq_u8(shifted_u8x16, is_normal_u8x16); // mask off subnormals

    // ZIP to interleave bytes into uint16 values: [l0,l1...l15] + [h0,h1...h15] → [l0,h0,l1,h1...]
    uint8x16x2_t interleaved_u8x16x2 = vzipq_u8(low_bytes_u8x16, high_bytes_u8x16);

    *result_low_f16x8 = vreinterpretq_f16_u8(interleaved_u8x16x2.val[0]);  // elements 0-7
    *result_high_f16x8 = vreinterpretq_f16_u8(interleaved_u8x16x2.val[1]); // elements 8-15
}

/**
 *  @brief Convert 16x e3m2 → 2x f16x8 via TBL lookup (NEON).
 *
 *  E3M2FN (FP6): S EEE MM (bias=3) → F16: S EEEEE MMMMMMMMMM (bias=15). Uses precomputed lookup
 *  tables for the 64 possible 6-bit values. Performance per 16 elements:
 *
 *  @verbatim
 *      VLD1Q x4 (4 loads)         4 cy latency, 1 cy throughput each
 *      VAND (mask)                2 cy latency, 0.5 cy throughput
 *      VQTBL4 (table lookup)      3 cy latency, 1 cy throughput
 *      VZIP (interleave)          2 cy latency, 1 cy throughput
 *  @endverbatim
 *
 *  Total: ~6-8 cy latency and ~2.5 cy amortized throughput, dominated by the table lookup and zip.
 */
NUMKONG_INLINE void nk_e3m2x16_to_f16x8x2_neon_(uint8x16_t input_u8x16, float16x8_t *result_low_f16x8,
                                                float16x8_t *result_high_f16x8) {
    // Precomputed lookup table for E3M2FN → F16 conversion (high byte only, unsigned).
    // Sign symmetry: negative half = positive XOR 0x80, so we strip sign (bit 5),
    // lookup unsigned 5-bit value in VQTBL2 (32 bytes), then OR sign back.
    // E3M2FN: sign(1) exp(3) mant(2), bias=3
    // F16: sign(1) exp(5) mant(10), bias=15
    // Normal (exp!=0): f16 = (sign << 15) | ((exp + 12) << 10) | (mant << 8)
    // Subnormal (exp=0): f16 = mant/16 converted to f16
    // E3M2 mantissa (2 bits) maps to F16 bits [9:8]; F16 bits [7:0] = 0
    static nk_u8_t const table_high_u8x32[32] = {
        0x00, 0x2C, 0x30, 0x32, // exp=0 (subnormals): 0, 1/16, 2/16, 3/16
        0x34, 0x35, 0x36, 0x37, // exp=1 → f16_exp=13 (0x34-0x37)
        0x38, 0x39, 0x3A, 0x3B, // exp=2 → f16_exp=14 (0x38-0x3B)
        0x3C, 0x3D, 0x3E, 0x3F, // exp=3 → f16_exp=15 (0x3C-0x3F)
        0x40, 0x41, 0x42, 0x43, // exp=4 → f16_exp=16 (0x40-0x43)
        0x44, 0x45, 0x46, 0x47, // exp=5 → f16_exp=17 (0x44-0x47)
        0x48, 0x49, 0x4A, 0x4B, // exp=6 → f16_exp=18 (0x48-0x4B)
        0x4C, 0x4D, 0x4E, 0x4F, // exp=7 → f16_exp=19 (0x4C-0x4F)
    };

    // Load unsigned high byte table (2 registers instead of 4 - low bytes are always zero!)
    uint8x16x2_t table_high_u8x16x2 = vld1q_u8_x2(table_high_u8x32);

    // Extract sign (bit 5 → bit 7 for F16 high byte) and 5-bit unsigned index
    uint8x16_t sign_u8x16 = vshlq_n_u8(vandq_u8(input_u8x16, vdupq_n_u8(0x20)), 2);
    uint8x16_t abs_indices_u8x16 = vandq_u8(input_u8x16, vdupq_n_u8(0x1F));

    // Table lookup for high bytes on unsigned index, then OR sign back
    uint8x16_t high_bytes_u8x16 = vorrq_u8(vqtbl2q_u8(table_high_u8x16x2, abs_indices_u8x16), sign_u8x16);

    // ZIP zeros with high bytes: [0,0...0] + [h0,h1...h15] → [0,h0,0,h1...]
    uint8x16x2_t interleaved_u8x16x2 = vzipq_u8(vdupq_n_u8(0), high_bytes_u8x16);

    *result_low_f16x8 = vreinterpretq_f16_u8(interleaved_u8x16x2.val[0]);  // elements 0-7
    *result_high_f16x8 = vreinterpretq_f16_u8(interleaved_u8x16x2.val[1]); // elements 8-15
}

/** E2M3 values times eight as signed bytes, sign included, through one 64-entry table. */
NUMKONG_INLINE int8x16_t nk_e2m3x16_to_i8x16_neon_(uint8x16_t codes_u8x16) {
    static nk_i8_t const lut_data[64] = {
        0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  //
        16,  18,  20,  22,  24,  26,  28,  30,  32,  36,  40,  44,  48,  52,  56,  60,  //
        0,   -1,  -2,  -3,  -4,  -5,  -6,  -7,  -8,  -9,  -10, -11, -12, -13, -14, -15, //
        -16, -18, -20, -22, -24, -26, -28, -30, -32, -36, -40, -44, -48, -52, -56, -60};
    return vqtbl4q_s8(vld1q_s8_x4(lut_data), vandq_u8(codes_u8x16, vdupq_n_u8(0x3F)));
}

/** E3M2 values times sixteen as signed halfwords, magnitudes up to 448: the low byte through a
 *  table, the high byte through a compare. */
NUMKONG_INLINE void nk_e3m2x16_to_i16x8x2_neon_(uint8x16_t codes_u8x16, int16x8_t *low_i16x8, int16x8_t *high_i16x8) {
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

/** Convert @p f16x8 → 8x e4m3 with RNE rounding (NEON). F16: S EEEEE MMMMMMMMMM (bias=15) → E4M3: S
 *  EEEE MMM (bias=7). Handles subnormals (exp < 9 → E4M3 subnormal), overflow (> 448 → clamp), inf
 *  → max, nan → nan. */
NUMKONG_INLINE uint8x8_t nk_f16x8_to_e4m3x8_neon_(float16x8_t f16x8) {
    uint16x8_t bits_u16x8 = vreinterpretq_u16_f16(f16x8);
    uint16x8_t sign_byte_u16x8 = vshrq_n_u16(vandq_u16(bits_u16x8, vdupq_n_u16(0x8000)), 8);
    uint16x8_t f16_exponent_u16x8 = vandq_u16(vshrq_n_u16(bits_u16x8, 10), vdupq_n_u16(0x1F));
    uint16x8_t f16_mantissa_u16x8 = vandq_u16(bits_u16x8, vdupq_n_u16(0x03FF));

    // Rebias exponent: F16 bias=15 → E4M3 bias=7, subtract 8
    int16x8_t e4m3_exponent_i16x8 = vsubq_s16(vreinterpretq_s16_u16(f16_exponent_u16x8), vdupq_n_s16(8));

    // Detect special cases
    uint16x8_t is_f16_zero_u16x8 = vceqq_u16(vandq_u16(bits_u16x8, vdupq_n_u16(0x7FFF)), vdupq_n_u16(0));
    uint16x8_t is_f16_special_u16x8 = vceqq_u16(f16_exponent_u16x8, vdupq_n_u16(31)); // inf or nan
    uint16x8_t is_f16_nan_u16x8 = vandq_u16(is_f16_special_u16x8, vcgtq_u16(f16_mantissa_u16x8, vdupq_n_u16(0)));
    uint16x8_t is_underflow_u16x8 = vcltq_s16(e4m3_exponent_i16x8, vdupq_n_s16(1)); // exp < 1 → subnormal/zero
    uint16x8_t is_overflow_u16x8 = vcgtq_s16(e4m3_exponent_i16x8, vdupq_n_s16(15)); // exp > 15 → overflow

    // Normal path with RNE rounding: round mantissa from 10 to 3 bits
    // RNE: add (0x3F + lsb) where lsb = bit 7 of mantissa
    uint16x8_t lsb_u16x8 = vandq_u16(vshrq_n_u16(f16_mantissa_u16x8, 7), vdupq_n_u16(1));
    uint16x8_t rounded_mantissa_u16x8 = vaddq_u16(f16_mantissa_u16x8, vaddq_u16(vdupq_n_u16(0x3F), lsb_u16x8));
    uint16x8_t carry_u16x8 = vshrq_n_u16(rounded_mantissa_u16x8, 10); // Mantissa overflow → carry to exponent
    e4m3_exponent_i16x8 = vaddq_s16(e4m3_exponent_i16x8, vreinterpretq_s16_u16(carry_u16x8));
    uint16x8_t e4m3_mantissa_u16x8 = vandq_u16(vshrq_n_u16(rounded_mantissa_u16x8, 7), vdupq_n_u16(0x07));
    e4m3_mantissa_u16x8 = vbicq_u16(e4m3_mantissa_u16x8, vceqq_u16(carry_u16x8, vdupq_n_u16(1))); // Clear mant if carry

    // Recheck overflow after rounding (carry might have pushed us over)
    is_overflow_u16x8 = vorrq_u16(is_overflow_u16x8, vcgtq_s16(e4m3_exponent_i16x8, vdupq_n_s16(15)));

    // Clamp exponent to [1, 15] for normal values
    int16x8_t clamped_exponent_i16x8 = vmaxq_s16(e4m3_exponent_i16x8, vdupq_n_s16(1));
    clamped_exponent_i16x8 = vminq_s16(clamped_exponent_i16x8, vdupq_n_s16(15));

    // E4M3FN quirk: exp=15, mant=7 is NaN, so clamp mantissa to 6 when exp=15
    uint16x8_t is_max_exponent_u16x8 = vceqq_s16(clamped_exponent_i16x8, vdupq_n_s16(15));
    e4m3_mantissa_u16x8 = vbslq_u16(is_max_exponent_u16x8, vminq_u16(e4m3_mantissa_u16x8, vdupq_n_u16(6)),
                                    e4m3_mantissa_u16x8);

    // Assemble normal result
    uint16x8_t normal_result_u16x8 = vorrq_u16(
        sign_byte_u16x8, vorrq_u16(vshlq_n_u16(vreinterpretq_u16_s16(clamped_exponent_i16x8), 3), e4m3_mantissa_u16x8));

    // Subnormals round abs(f16) × 512 to nearest even, so 8 encodes the first normal, 0x08
    float32x4_t abs_low_f32x4 = vabsq_f32(vcvt_f32_f16(vget_low_f16(f16x8)));
    float32x4_t abs_high_f32x4 = vabsq_f32(vcvt_high_f32_f16(f16x8));
    float32x4_t scaled_low_f32x4 = vmulq_n_f32(abs_low_f32x4, 512.0f);
    float32x4_t scaled_high_f32x4 = vmulq_n_f32(abs_high_f32x4, 512.0f);
    int32x4_t subnormal_mantissa_low_i32x4 = vcvtnq_s32_f32(scaled_low_f32x4);
    int32x4_t subnormal_mantissa_high_i32x4 = vcvtnq_s32_f32(scaled_high_f32x4);
    int16x4_t subnormal_mantissa_low_i16x4 = vmovn_s32(subnormal_mantissa_low_i32x4);
    int16x4_t subnormal_mantissa_high_i16x4 = vmovn_s32(subnormal_mantissa_high_i32x4);
    uint16x8_t subnormal_mantissa_u16x8 = vreinterpretq_u16_s16(
        vcombine_s16(subnormal_mantissa_low_i16x4, subnormal_mantissa_high_i16x4));
    uint16x8_t subnormal_result_u16x8 = vorrq_u16(sign_byte_u16x8, subnormal_mantissa_u16x8);

    // Special values: E4M3FN has no ∞, max normal = 0x7E (exp=15, mant=6 = 448)
    uint16x8_t e4m3_max_u16x8 = vorrq_u16(sign_byte_u16x8, vdupq_n_u16(0x7E)); // ±448 (exp=15, mant=6)
    uint16x8_t e4m3_nan_u16x8 = vorrq_u16(sign_byte_u16x8, vdupq_n_u16(0x7F)); // ±NaN (exp=15, mant=7)
    uint16x8_t e4m3_zero_u16x8 = sign_byte_u16x8;                              // ±0

    // Blend results (order matters: later conditions override earlier)
    uint16x8_t result_u16x8 = normal_result_u16x8;
    result_u16x8 = vbslq_u16(is_underflow_u16x8, subnormal_result_u16x8, result_u16x8);
    result_u16x8 = vbslq_u16(is_overflow_u16x8, e4m3_max_u16x8, result_u16x8);
    result_u16x8 = vbslq_u16(is_f16_special_u16x8, e4m3_max_u16x8,
                             result_u16x8);                                     // F16 inf → E4M3 max (no inf in E4M3FN)
    result_u16x8 = vbslq_u16(is_f16_nan_u16x8, e4m3_nan_u16x8, result_u16x8);   // F16 nan → E4M3 nan
    result_u16x8 = vbslq_u16(is_f16_zero_u16x8, e4m3_zero_u16x8, result_u16x8); // Preserve ±0

    return vmovn_u16(result_u16x8);
}

/** Convert @p f16x8 → 8x e5m2 with RNE rounding (NEON). F16 (bias=15) and E5M2 (bias=15) share the
 *  same bias, so conversion is truncation with RNE rounding. F16: S EEEEE MMMMMMMMMM → E5M2: S
 *  EEEEE MM. Mantissa overflow carries into exponent. */
NUMKONG_INLINE uint8x8_t nk_f16x8_to_e5m2x8_neon_(float16x8_t f16x8) {
    uint16x8_t bits_u16x8 = vreinterpretq_u16_f16(f16x8);

    // Detect inf/nan (exp=31) - these should not be rounded, just truncated
    uint16x8_t exponent_u16x8 = vandq_u16(vshrq_n_u16(bits_u16x8, 10), vdupq_n_u16(0x1F));
    uint16x8_t is_special_mask_u16x8 = vceqq_u16(exponent_u16x8, vdupq_n_u16(31));

    // RNE rounding: add (0x7F + lsb) where lsb = bit 8 of F16
    // This rounds the lower 8 bits correctly and may carry into exponent
    uint16x8_t lsb_u16x8 = vandq_u16(vshrq_n_u16(bits_u16x8, 8), vdupq_n_u16(1));
    uint16x8_t rounding_bias_u16x8 = vaddq_u16(vdupq_n_u16(0x7F), lsb_u16x8);
    uint16x8_t rounded_u16x8 = vaddq_u16(bits_u16x8, rounding_bias_u16x8);

    // For special values (inf/nan), use original bits without rounding
    uint16x8_t final_u16x8 = vbslq_u16(is_special_mask_u16x8, bits_u16x8, rounded_u16x8);
    // NaN payloads would truncate to any of 0x7D-0x7F, so keep only the sign and the 0x7D NaN
    uint16x8_t is_nan_u16x8 = vcgtq_u16(vandq_u16(bits_u16x8, vdupq_n_u16(0x7FFF)), vdupq_n_u16(0x7C00));
    final_u16x8 = vbslq_u16(is_nan_u16x8, vorrq_u16(vandq_u16(bits_u16x8, vdupq_n_u16(0x8000)), vdupq_n_u16(0x7D00)),
                            final_u16x8);

    // Shift right by 8 to get E5M2 format
    uint16x8_t e5m2_u16x8 = vshrq_n_u16(final_u16x8, 8);
    return vmovn_u16(e5m2_u16x8);
}

/** Convert 4x bf16 → f32x4 via bit shift (NEON). BF16 format: S EEEEEEEE MMMMMMM (bias=127, same as
 *  f32 but truncated mantissa). F32 = bf16 << 16. */
NUMKONG_INLINE float32x4_t nk_bf16x4_to_f32x4_neon_(uint16x4_t bf16_u16x4) {
    uint32x4_t bits_u32x4 = vshlq_n_u32(vmovl_u16(bf16_u16x4), 16);
    return vreinterpretq_f32_u32(bits_u32x4);
}

/** Convert @p f32x4 → 4x bf16 with RNE rounding (NEON). Round-to-nearest-even: add (0x7FFF + lsb)
 *  before truncation. */
NUMKONG_INLINE uint16x4_t nk_f32x4_to_bf16x4_neon_(float32x4_t f32x4) {
    uint32x4_t bits_u32x4 = vreinterpretq_u32_f32(f32x4);
    uint32x4_t lsb_u32x4 = vandq_u32(vshrq_n_u32(bits_u32x4, 16), vdupq_n_u32(1));
    uint32x4_t rounding_u32x4 = vaddq_u32(vdupq_n_u32(0x7FFF), lsb_u32x4);
    uint32x4_t rounded_u32x4 = vaddq_u32(bits_u32x4, rounding_u32x4);
    // NaNs skip rounding, which could carry them into infinity or zero, and keep a quiet payload
    uint32x4_t quiet_nan_u32x4 = vorrq_u32(bits_u32x4, vdupq_n_u32(0x00400000));
    rounded_u32x4 = vbslq_u32(vceqq_f32(f32x4, f32x4), rounded_u32x4, quiet_nan_u32x4);
    return vmovn_u32(vshrq_n_u32(rounded_u32x4, 16));
}

/** Convert 8x e4m3 → bf16x8 via direct bit manipulation (NEON). E4M3FN format: S EEEE MMM (bias=7).
 *  BF16: S EEEEEEEE MMMMMMM (bias=127). Converts directly, with no F16 or F32 intermediate, for
 *  hot-loop efficiency. */
NUMKONG_INLINE uint16x8_t nk_e4m3x8_to_bf16x8_neon_(uint8x8_t e4m3_u8x8) {
    uint16x8_t e4m3_u16x8 = vmovl_u8(e4m3_u8x8);
    uint16x8_t sign_u16x8 = vshlq_n_u16(vandq_u16(e4m3_u16x8, vdupq_n_u16(0x80)), 8); // sign << 15
    uint16x8_t exponent_u16x8 = vandq_u16(vshrq_n_u16(e4m3_u16x8, 3), vdupq_n_u16(0x0F));
    uint16x8_t mantissa_u16x8 = vandq_u16(e4m3_u16x8, vdupq_n_u16(0x07));

    // Normal path: BF16_exp = E4M3_exp + 120, BF16_mant = E4M3_mant << 4
    uint16x8_t bf16_exponent_u16x8 = vshlq_n_u16(vaddq_u16(exponent_u16x8, vdupq_n_u16(120)), 7);
    uint16x8_t bf16_mantissa_u16x8 = vshlq_n_u16(mantissa_u16x8, 4);
    uint16x8_t normal_u16x8 = vorrq_u16(sign_u16x8, vorrq_u16(bf16_exponent_u16x8, bf16_mantissa_u16x8));

    // Subnormal path (exp=0): E4M3 subnormal = mant × 2⁻⁹ = mant ÷ 512 → BF16
    // Compute via f32: mant → f32 → multiply → truncate to bf16
    float32x4_t subnormal_low_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mantissa_u16x8))),
                                                  1.0f / 512.0f);
    float32x4_t subnormal_high_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(mantissa_u16x8)), 1.0f / 512.0f);
    uint16x8_t subnormal_abs_u16x8 = vcombine_u16(nk_f32x4_to_bf16x4_neon_(subnormal_low_f32x4),
                                                  nk_f32x4_to_bf16x4_neon_(subnormal_high_f32x4));
    uint16x8_t subnormal_u16x8 = vorrq_u16(subnormal_abs_u16x8, sign_u16x8);

    // NaN path: E4M3FN only has NaN when exp=15 and mant=7 (0x7F or 0xFF)
    uint16x8_t nan_u16x8 = vorrq_u16(sign_u16x8, vdupq_n_u16(0x7FC0)); // BF16 quiet NaN
    uint16x8_t is_nan_mask_u16x8 = vandq_u16(vceqq_u16(exponent_u16x8, vdupq_n_u16(15)),
                                             vceqq_u16(mantissa_u16x8, vdupq_n_u16(7)));

    // Blend paths: subnormal when exp=0, NaN when exp=15 && mant=7, else normal
    uint16x8_t exponent_zero_mask_u16x8 = vceqq_u16(exponent_u16x8, vdupq_n_u16(0));
    uint16x8_t result_u16x8 = vbslq_u16(exponent_zero_mask_u16x8, subnormal_u16x8, normal_u16x8);
    result_u16x8 = vbslq_u16(is_nan_mask_u16x8, nan_u16x8, result_u16x8);
    return result_u16x8;
}

/** Convert 8x e5m2 → bf16x8 via direct bit manipulation (NEON). E5M2 format: S EEEEE MM (bias=15).
 *  BF16: S EEEEEEEE MMMMMMM (bias=127). Converts directly, with no F16 or F32 intermediate, for
 *  hot-loop efficiency. */
NUMKONG_INLINE uint16x8_t nk_e5m2x8_to_bf16x8_neon_(uint8x8_t e5m2_u8x8) {
    uint16x8_t e5m2_u16x8 = vmovl_u8(e5m2_u8x8);
    uint16x8_t sign_u16x8 = vshlq_n_u16(vandq_u16(e5m2_u16x8, vdupq_n_u16(0x80)), 8); // sign << 15
    uint16x8_t exponent_u16x8 = vandq_u16(vshrq_n_u16(e5m2_u16x8, 2), vdupq_n_u16(0x1F));
    uint16x8_t mantissa_u16x8 = vandq_u16(e5m2_u16x8, vdupq_n_u16(0x03));

    // Normal path: BF16_exp = E5M2_exp + 112, BF16_mant = E5M2_mant << 5
    uint16x8_t bf16_exponent_u16x8 = vshlq_n_u16(vaddq_u16(exponent_u16x8, vdupq_n_u16(112)), 7);
    uint16x8_t bf16_mantissa_u16x8 = vshlq_n_u16(mantissa_u16x8, 5);
    uint16x8_t normal_u16x8 = vorrq_u16(sign_u16x8, vorrq_u16(bf16_exponent_u16x8, bf16_mantissa_u16x8));

    // Subnormal path (exp=0): E5M2 subnormal = mant × 2⁻¹⁶ = mant ÷ 65536 → BF16
    // Compute via f32: mant → f32 → multiply → truncate to bf16
    float32x4_t subnormal_low_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mantissa_u16x8))),
                                                  1.0f / 65536.0f);
    float32x4_t subnormal_high_f32x4 = vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(mantissa_u16x8)), 1.0f / 65536.0f);
    uint16x8_t subnormal_abs_u16x8 = vcombine_u16(nk_f32x4_to_bf16x4_neon_(subnormal_low_f32x4),
                                                  nk_f32x4_to_bf16x4_neon_(subnormal_high_f32x4));
    uint16x8_t subnormal_u16x8 = vorrq_u16(subnormal_abs_u16x8, sign_u16x8);

    // Special path (exp=31): inf (mant=0) or nan (mant ≠ 0)
    uint16x8_t infinity_u16x8 = vorrq_u16(sign_u16x8, vdupq_n_u16(0x7F80));
    uint16x8_t nan_u16x8 = vorrq_u16(sign_u16x8, vdupq_n_u16(0x7FC0));
    uint16x8_t mantissa_zero_mask_u16x8 = vceqq_u16(mantissa_u16x8, vdupq_n_u16(0));
    uint16x8_t special_u16x8 = vbslq_u16(mantissa_zero_mask_u16x8, infinity_u16x8, nan_u16x8);

    // Blend paths based on exponent value
    uint16x8_t exponent_zero_mask_u16x8 = vceqq_u16(exponent_u16x8, vdupq_n_u16(0));
    uint16x8_t exponent_max_mask_u16x8 = vceqq_u16(exponent_u16x8, vdupq_n_u16(31));
    uint16x8_t result_u16x8 = vbslq_u16(exponent_zero_mask_u16x8, subnormal_u16x8, normal_u16x8);
    result_u16x8 = vbslq_u16(exponent_max_mask_u16x8, special_u16x8, result_u16x8);
    return result_u16x8;
}

/** Convert 4x i16 → f32x4 (NEON). Widen to i32, then convert. */
NUMKONG_INLINE float32x4_t nk_i16x4_to_f32x4_neon_(int16x4_t i16x4) { return vcvtq_f32_s32(vmovl_s16(i16x4)); }

/** Convert 4x u16 → f32x4 (NEON). Widen to u32, then convert. */
NUMKONG_INLINE float32x4_t nk_u16x4_to_f32x4_neon_(uint16x4_t u16x4) { return vcvtq_f32_u32(vmovl_u16(u16x4)); }

/** Convert 4x i8 → f32x4 (NEON). Loads exactly 4 bytes via nk_b32_vec_t to avoid overread. */
NUMKONG_INLINE float32x4_t nk_i8x4_to_f32x4_neon_(nk_b32_vec_t in_vec) {
    int8x8_t in_i8x8 = vcreate_s8((nk_u64_t)in_vec.u32);
    int16x8_t wide_i16x8 = vmovl_s8(in_i8x8);
    return vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide_i16x8)));
}

/** Convert 4x u8 → f32x4 (NEON). Loads exactly 4 bytes via nk_b32_vec_t to avoid overread. */
NUMKONG_INLINE float32x4_t nk_u8x4_to_f32x4_neon_(nk_b32_vec_t in_vec) {
    uint8x8_t in_u8x8 = vcreate_u8((nk_u64_t)in_vec.u32);
    uint16x8_t wide_u16x8 = vmovl_u8(in_u8x8);
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(wide_u16x8)));
}

/** Convert @p f32x4 → 4x i16 with saturation (NEON). Convert to i32, narrow. */
NUMKONG_INLINE int16x4_t nk_f32x4_to_i16x4_neon_(float32x4_t f32x4) {
    int32x4_t wide_i32x4 = vcvtnq_s32_f32(f32x4);
    return vqmovn_s32(wide_i32x4);
}

/** Convert @p f32x4 → 4x u16 with saturation (NEON). Convert to u32, narrow. */
NUMKONG_INLINE uint16x4_t nk_f32x4_to_u16x4_neon_(float32x4_t f32x4) {
    uint32x4_t wide_u32x4 = vcvtnq_u32_f32(f32x4);
    return vqmovn_u32(wide_u32x4);
}

/** Convert @p f32x4 → 4x i8 with saturation (NEON). Convert to i32, narrow twice. */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_i8x4_neon_(float32x4_t f32x4) {
    int32x4_t wide_i32x4 = vcvtnq_s32_f32(f32x4);
    int16x4_t narrow_i16x4 = vqmovn_s32(wide_i32x4);
    int8x8_t packed_i8x8 = vqmovn_s16(vcombine_s16(narrow_i16x4, narrow_i16x4));
    nk_b32_vec_t result_vec;
    result_vec.u32 = vget_lane_u32(vreinterpret_u32_s8(packed_i8x8), 0);
    return result_vec;
}

/** Convert @p f32x4 → 4x u8 with saturation (NEON). Convert to u32, narrow twice. */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_u8x4_neon_(float32x4_t f32x4) {
    uint32x4_t wide_u32x4 = vcvtnq_u32_f32(f32x4);
    uint16x4_t narrow_u16x4 = vqmovn_u32(wide_u32x4);
    uint8x8_t packed_u8x8 = vqmovn_u16(vcombine_u16(narrow_u16x4, narrow_u16x4));
    nk_b32_vec_t result_vec;
    result_vec.u32 = vget_lane_u32(vreinterpret_u32_u8(packed_u8x8), 0);
    return result_vec;
}

/** Convert @p f32x4 → 4x e4m3 via bit manipulation (NEON). E4M3 format: S EEEE MMM (bias=7).
 *  Handles normal, subnormal, and overflow cases, rounding the mantissa to nearest even.
 *  Returns the packed result in an @c nk_b32_vec_t. */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_e4m3x4_neon_(float32x4_t f32x4) {
    uint32x4_t const bits_u32x4 = vreinterpretq_u32_f32(f32x4);
    uint32x4_t const magnitude_u32x4 = vandq_u32(bits_u32x4, vdupq_n_u32(0x7FFFFFFF));
    uint32x4_t const sign_u32x4 = vandq_u32(vshrq_n_u32(bits_u32x4, 24), vdupq_n_u32(0x80));
    uint32x4_t const bias_u32x4 = vaddq_u32(vdupq_n_u32(0x7FFFF),
                                            vandq_u32(vshrq_n_u32(magnitude_u32x4, 20), vdupq_n_u32(1)));
    uint32x4_t const rounded_u32x4 = vaddq_u32(magnitude_u32x4, bias_u32x4);
    uint32x4_t const normal_u32x4 = vminq_u32(vshrq_n_u32(vsubq_u32(rounded_u32x4, vdupq_n_u32(0x3C000000)), 20),
                                              vdupq_n_u32(0x7E));
    // Subnormals round on the fixed 2^-9 grid, including promotion into the first normal.
    uint32x4_t const subnormal_u32x4 = vcvtnq_u32_f32(vmulq_n_f32(vabsq_f32(f32x4), 512.0f));
    uint32x4_t encoded_u32x4 = vbslq_u32(vcltq_u32(magnitude_u32x4, vdupq_n_u32(0x3C800000)), subnormal_u32x4,
                                         normal_u32x4);
    encoded_u32x4 = vbslq_u32(vcgtq_u32(magnitude_u32x4, vdupq_n_u32(0x7F800000)), vdupq_n_u32(0x7F), encoded_u32x4);
    uint16x4_t const encoded_u16x4 = vmovn_u32(vorrq_u32(sign_u32x4, encoded_u32x4));
    uint8x8_t const encoded_u8x8 = vmovn_u16(vcombine_u16(encoded_u16x4, encoded_u16x4));
    nk_b32_vec_t result;
    result.u32 = vget_lane_u32(vreinterpret_u32_u8(encoded_u8x8), 0);
    return result;
}

/** Convert @p f32x4 → 4x e5m2 via bit manipulation (NEON). E5M2 format: S EEEEE MM (bias=15).
 *  Handles normal, subnormal, and overflow cases, rounding the mantissa to nearest even.
 *  Returns the packed result in an @c nk_b32_vec_t. */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_e5m2x4_neon_(float32x4_t f32x4) {
    uint32x4_t bits_u32x4 = vreinterpretq_u32_f32(f32x4);
    uint32x4_t sign_u32x4 = vshrq_n_u32(bits_u32x4, 31);
    uint32x4_t f32_exponent_u32x4 = vandq_u32(vshrq_n_u32(bits_u32x4, 23), vdupq_n_u32(0xFF));

    // Round mantissa from 23 to 2 bits using RNE (round to nearest, ties to even)
    // RNE trick: add (half - 1 + lsb) where lsb is the bit that will become the new lsb after shift
    uint32x4_t significand_u32x4 = vorrq_u32(vandq_u32(bits_u32x4, vdupq_n_u32(0x007FFFFF)),
                                             vdupq_n_u32(0x00800000)); // Add implicit 1 bit
    uint32x4_t lsb_u32x4 = vandq_u32(vshrq_n_u32(significand_u32x4, 21), vdupq_n_u32(1));
    uint32x4_t rounding_bias_u32x4 = vaddq_u32(vdupq_n_u32(0x000FFFFF), lsb_u32x4); // half = 0x100000
    uint32x4_t rounded_sig_u32x4 = vaddq_u32(significand_u32x4, rounding_bias_u32x4);
    uint32x4_t carry_u32x4 = vshrq_n_u32(rounded_sig_u32x4, 24); // Carry into exponent if bit 24 set
    uint32x4_t f32_mantissa_u32x4 = vandq_u32(vshrq_n_u32(rounded_sig_u32x4, 21), vdupq_n_u32(0x03));
    // If carry, mantissa becomes 0 (we rounded up to next power of 2)
    uint32x4_t carry_mask_u32x4 = vceqq_u32(carry_u32x4, vdupq_n_u32(1));
    f32_mantissa_u32x4 = vbicq_u32(f32_mantissa_u32x4, carry_mask_u32x4);

    // Rebias exponent: f32 bias 127 → e5m2 bias 15 (subtract 112)
    int32x4_t e5m2_exponent_i32x4 = vsubq_s32(
        vaddq_s32(vreinterpretq_s32_u32(f32_exponent_u32x4), vreinterpretq_s32_u32(carry_u32x4)), vdupq_n_s32(112));

    // Detect subnormal (exp <= 0) and overflow (exp ≥ 31, where only infinity and NaN live)
    uint32x4_t is_subnormal_u32x4 = vcltq_s32(e5m2_exponent_i32x4, vdupq_n_s32(1));
    uint32x4_t overflow_u32x4 = vcgtq_s32(e5m2_exponent_i32x4, vdupq_n_s32(30));

    // Normal path: clamp exp to [1,31], on overflow return infinity (exp=31, mantissa=0 = 0x7C)
    int32x4_t clamped_exponent_i32x4 = vmaxq_s32(e5m2_exponent_i32x4, vdupq_n_s32(1));
    clamped_exponent_i32x4 = vminq_s32(clamped_exponent_i32x4, vdupq_n_s32(31));
    uint32x4_t normal_mantissa_u32x4 = vbslq_u32(overflow_u32x4, vdupq_n_u32(0), f32_mantissa_u32x4);
    uint32x4_t normal_e5m2_u32x4 = vorrq_u32(
        vshlq_n_u32(sign_u32x4, 7),
        vorrq_u32(vshlq_n_u32(vreinterpretq_u32_s32(clamped_exponent_i32x4), 2), normal_mantissa_u32x4));

    // Subnormal path: mantissa = round(abs_f32 * 65536)
    // If mantissa rounds to 4 or higher, promote to first normal (exp_field=1, mantissa=0) = 0x04
    float32x4_t abs_f32x4 = vabsq_f32(f32x4);
    float32x4_t scaled_f32x4 = vmulq_n_f32(abs_f32x4, 65536.0f);
    int32x4_t subnormal_mantissa_i32x4 = vcvtnq_s32_f32(scaled_f32x4);
    uint32x4_t promotes_to_normal_u32x4 = vcgtq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(3));
    subnormal_mantissa_i32x4 = vminq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(3));
    subnormal_mantissa_i32x4 = vmaxq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(0));
    uint32x4_t subnormal_e5m2_u32x4 = vorrq_u32(vshlq_n_u32(sign_u32x4, 7),
                                                vreinterpretq_u32_s32(subnormal_mantissa_i32x4));
    // When mantissa rounds to 4, use first normal value (0x04) instead of clamped subnormal
    uint32x4_t first_normal_e5m2_u32x4 = vorrq_u32(vshlq_n_u32(sign_u32x4, 7), vdupq_n_u32(0x04));
    subnormal_e5m2_u32x4 = vbslq_u32(promotes_to_normal_u32x4, first_normal_e5m2_u32x4, subnormal_e5m2_u32x4);

    // Blend: use subnormal result when exp <= 0
    uint32x4_t e5m2_u32x4 = vbslq_u32(is_subnormal_u32x4, subnormal_e5m2_u32x4, normal_e5m2_u32x4);
    // NaNs overflowed to 0x7C above, and the low mantissa bit makes them the 0x7D NaN
    e5m2_u32x4 = vorrq_u32(e5m2_u32x4, vbicq_u32(vdupq_n_u32(0x7D), vceqq_f32(f32x4, f32x4)));

    // Pack 4 u32s to 4 u8s
    uint16x4_t e5m2_u16x4 = vmovn_u32(e5m2_u32x4);
    uint8x8_t e5m2_u8x8 = vmovn_u16(vcombine_u16(e5m2_u16x4, e5m2_u16x4));
    nk_b32_vec_t result;
    result.u32 = vget_lane_u32(vreinterpret_u32_u8(e5m2_u8x8), 0);
    return result;
}

/** Convert 4x e2m3 → f32x4 via bit manipulation (NEON). E2M3 format: S EE MMM (bias=1). F32:
 *  sign<<31, (exp+126)<<23, mantissa<<20. Handles subnormals (exp=0, mant ≠ 0). */
NUMKONG_INLINE float32x4_t nk_e2m3x4_to_f32x4_neon_(nk_b32_vec_t src) {
    uint8x8_t e2m3_u8x8 = vcreate_u8(src.u32);
    uint16x8_t e2m3_u16x8 = vmovl_u8(e2m3_u8x8);
    uint32x4_t e2m3_u32x4 = vmovl_u16(vget_low_u16(e2m3_u16x8));

    // Extract sign: bit 5 → bit 31
    uint32x4_t sign_u32x4 = vshlq_n_u32(vandq_u32(e2m3_u32x4, vdupq_n_u32(0x20)), 26);
    uint32x4_t exponent_u32x4 = vandq_u32(vshrq_n_u32(e2m3_u32x4, 3), vdupq_n_u32(0x03));
    uint32x4_t mantissa_u32x4 = vandq_u32(e2m3_u32x4, vdupq_n_u32(0x07));

    // Normal path: f32 = sign | ((exp+126)<<23) | (mant<<20)
    uint32x4_t f32_exponent_u32x4 = vshlq_n_u32(vaddq_u32(exponent_u32x4, vdupq_n_u32(126)), 23);
    uint32x4_t f32_mantissa_u32x4 = vshlq_n_u32(mantissa_u32x4, 20);
    uint32x4_t normal_u32x4 = vorrq_u32(sign_u32x4, vorrq_u32(f32_exponent_u32x4, f32_mantissa_u32x4));

    // Subnormal path (exp=0, mant ≠ 0): value = ±mantissa × 2⁻³
    float32x4_t subnormal_f32x4 = vmulq_n_f32(vcvtq_f32_u32(mantissa_u32x4), 1.0f / 8.0f);
    uint32x4_t subnormal_u32x4 = vorrq_u32(vreinterpretq_u32_f32(subnormal_f32x4), sign_u32x4);

    // Blend paths: subnormal when exp=0, else normal
    uint32x4_t exponent_zero_mask_u32x4 = vceqq_u32(exponent_u32x4, vdupq_n_u32(0));
    uint32x4_t result_u32x4 = vbslq_u32(exponent_zero_mask_u32x4, subnormal_u32x4, normal_u32x4);
    return vreinterpretq_f32_u32(result_u32x4);
}

/** Convert 4x e3m2 → f32x4 via bit manipulation (NEON). E3M2 format: S EEE MM (bias=3). F32:
 *  sign<<31, (exp+124)<<23, mantissa<<21. Handles subnormals (exp=0, mant ≠ 0). */
NUMKONG_INLINE float32x4_t nk_e3m2x4_to_f32x4_neon_(nk_b32_vec_t src) {
    uint8x8_t e3m2_u8x8 = vcreate_u8(src.u32);
    uint16x8_t e3m2_u16x8 = vmovl_u8(e3m2_u8x8);
    uint32x4_t e3m2_u32x4 = vmovl_u16(vget_low_u16(e3m2_u16x8));

    // Extract sign: bit 5 → bit 31
    uint32x4_t sign_u32x4 = vshlq_n_u32(vandq_u32(e3m2_u32x4, vdupq_n_u32(0x20)), 26);
    uint32x4_t exponent_u32x4 = vandq_u32(vshrq_n_u32(e3m2_u32x4, 2), vdupq_n_u32(0x07));
    uint32x4_t mantissa_u32x4 = vandq_u32(e3m2_u32x4, vdupq_n_u32(0x03));

    // Normal path: f32 = sign | ((exp+124)<<23) | (mant<<21)
    uint32x4_t f32_exponent_u32x4 = vshlq_n_u32(vaddq_u32(exponent_u32x4, vdupq_n_u32(124)), 23);
    uint32x4_t f32_mantissa_u32x4 = vshlq_n_u32(mantissa_u32x4, 21);
    uint32x4_t normal_u32x4 = vorrq_u32(sign_u32x4, vorrq_u32(f32_exponent_u32x4, f32_mantissa_u32x4));

    // Subnormal path (exp=0, mant ≠ 0): value = ±mantissa × 2⁻⁴
    float32x4_t subnormal_f32x4 = vmulq_n_f32(vcvtq_f32_u32(mantissa_u32x4), 1.0f / 16.0f);
    uint32x4_t subnormal_u32x4 = vorrq_u32(vreinterpretq_u32_f32(subnormal_f32x4), sign_u32x4);

    // Blend paths: subnormal when exp=0, else normal
    uint32x4_t exponent_zero_mask_u32x4 = vceqq_u32(exponent_u32x4, vdupq_n_u32(0));
    uint32x4_t result_u32x4 = vbslq_u32(exponent_zero_mask_u32x4, subnormal_u32x4, normal_u32x4);
    return vreinterpretq_f32_u32(result_u32x4);
}

/** Convert @p f32x4 → 4x e2m3 via bit manipulation (NEON). E2M3 format: S EE MMM (bias=1).
 *  Handles normal, subnormal, and overflow cases, rounding the mantissa to nearest even.
 *  Returns the packed result in an @c nk_b32_vec_t. */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_e2m3x4_neon_(float32x4_t f32x4) {
    uint32x4_t bits_u32x4 = vreinterpretq_u32_f32(f32x4);
    uint32x4_t sign_u32x4 = vshrq_n_u32(bits_u32x4, 31);
    uint32x4_t f32_exponent_u32x4 = vandq_u32(vshrq_n_u32(bits_u32x4, 23), vdupq_n_u32(0xFF));

    // Round mantissa from 23 to 3 bits using RNE (round to nearest, ties to even)
    uint32x4_t significand_u32x4 = vorrq_u32(vandq_u32(bits_u32x4, vdupq_n_u32(0x007FFFFF)),
                                             vdupq_n_u32(0x00800000)); // Add implicit 1 bit
    uint32x4_t lsb_u32x4 = vandq_u32(vshrq_n_u32(significand_u32x4, 20), vdupq_n_u32(1));
    uint32x4_t rounding_bias_u32x4 = vaddq_u32(vdupq_n_u32(0x0007FFFF), lsb_u32x4);
    uint32x4_t rounded_sig_u32x4 = vaddq_u32(significand_u32x4, rounding_bias_u32x4);
    uint32x4_t carry_u32x4 = vshrq_n_u32(rounded_sig_u32x4, 24); // Carry into exponent if bit 24 set
    uint32x4_t f32_mantissa_u32x4 = vandq_u32(vshrq_n_u32(rounded_sig_u32x4, 20), vdupq_n_u32(0x07));
    // If carry, mantissa becomes 0 (we rounded up to next power of 2)
    uint32x4_t carry_mask_u32x4 = vceqq_u32(carry_u32x4, vdupq_n_u32(1));
    f32_mantissa_u32x4 = vbicq_u32(f32_mantissa_u32x4, carry_mask_u32x4);

    // Rebias exponent: f32 bias 127 → e2m3 bias 1 (subtract 126)
    int32x4_t e2m3_exponent_i32x4 = vsubq_s32(
        vaddq_s32(vreinterpretq_s32_u32(f32_exponent_u32x4), vreinterpretq_s32_u32(carry_u32x4)), vdupq_n_s32(126));

    // Detect underflow (exp <= 0, maps to subnormal/zero) and overflow (exp > 3)
    uint32x4_t is_subnormal_u32x4 = vcltq_s32(e2m3_exponent_i32x4, vdupq_n_s32(1));
    uint32x4_t overflow_u32x4 = vcgtq_s32(e2m3_exponent_i32x4, vdupq_n_s32(3));

    // Normal path: clamp exp to [1,3], extract mantissa bits
    int32x4_t clamped_exponent_i32x4 = vmaxq_s32(e2m3_exponent_i32x4, vdupq_n_s32(1));
    clamped_exponent_i32x4 = vminq_s32(clamped_exponent_i32x4, vdupq_n_s32(3));
    uint32x4_t normal_mantissa_u32x4 = vbslq_u32(overflow_u32x4, vdupq_n_u32(0x07), f32_mantissa_u32x4);
    uint32x4_t normal_e2m3_u32x4 = vorrq_u32(
        vshlq_n_u32(sign_u32x4, 5),
        vorrq_u32(vshlq_n_u32(vreinterpretq_u32_s32(clamped_exponent_i32x4), 3), normal_mantissa_u32x4));

    // Subnormal path: mantissa = round(abs_f32 * 8)
    // If mantissa rounds to 8 or higher, promote to first normal (exp_field=1, mantissa=0) = 0x08
    float32x4_t abs_f32x4 = vabsq_f32(f32x4);
    float32x4_t scaled_f32x4 = vmulq_n_f32(abs_f32x4, 8.0f);
    int32x4_t subnormal_mantissa_i32x4 = vcvtnq_s32_f32(scaled_f32x4);
    uint32x4_t promotes_to_normal_u32x4 = vcgtq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(7));
    subnormal_mantissa_i32x4 = vminq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(7));
    subnormal_mantissa_i32x4 = vmaxq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(0));
    uint32x4_t subnormal_e2m3_u32x4 = vorrq_u32(vshlq_n_u32(sign_u32x4, 5),
                                                vreinterpretq_u32_s32(subnormal_mantissa_i32x4));
    // When mantissa rounds to 8, use first normal value (0x08) instead of clamped subnormal
    uint32x4_t first_normal_e2m3_u32x4 = vorrq_u32(vshlq_n_u32(sign_u32x4, 5), vdupq_n_u32(0x08));
    subnormal_e2m3_u32x4 = vbslq_u32(promotes_to_normal_u32x4, first_normal_e2m3_u32x4, subnormal_e2m3_u32x4);

    // Blend: use subnormal result when exp <= 0, else normal
    uint32x4_t e2m3_u32x4 = vbslq_u32(is_subnormal_u32x4, subnormal_e2m3_u32x4, normal_e2m3_u32x4);

    // Pack 4 u32s to 4 u8s
    uint16x4_t e2m3_u16x4 = vmovn_u32(e2m3_u32x4);
    uint8x8_t e2m3_u8x8 = vmovn_u16(vcombine_u16(e2m3_u16x4, e2m3_u16x4));
    nk_b32_vec_t result;
    result.u32 = vget_lane_u32(vreinterpret_u32_u8(e2m3_u8x8), 0);
    return result;
}

/** Convert @p f32x4 → 4x e3m2 via bit manipulation (NEON). E3M2 format: S EEE MM (bias=3).
 *  Handles normal, subnormal, and overflow cases, rounding the mantissa to nearest even.
 *  Returns the packed result in an @c nk_b32_vec_t. */
NUMKONG_INLINE nk_b32_vec_t nk_f32x4_to_e3m2x4_neon_(float32x4_t f32x4) {
    uint32x4_t bits_u32x4 = vreinterpretq_u32_f32(f32x4);
    uint32x4_t sign_u32x4 = vshrq_n_u32(bits_u32x4, 31);
    uint32x4_t f32_exponent_u32x4 = vandq_u32(vshrq_n_u32(bits_u32x4, 23), vdupq_n_u32(0xFF));

    // Round mantissa from 23 to 2 bits using RNE (round to nearest, ties to even)
    uint32x4_t significand_u32x4 = vorrq_u32(vandq_u32(bits_u32x4, vdupq_n_u32(0x007FFFFF)),
                                             vdupq_n_u32(0x00800000)); // Add implicit 1 bit
    uint32x4_t lsb_u32x4 = vandq_u32(vshrq_n_u32(significand_u32x4, 21), vdupq_n_u32(1));
    uint32x4_t rounding_bias_u32x4 = vaddq_u32(vdupq_n_u32(0x000FFFFF), lsb_u32x4);
    uint32x4_t rounded_sig_u32x4 = vaddq_u32(significand_u32x4, rounding_bias_u32x4);
    uint32x4_t carry_u32x4 = vshrq_n_u32(rounded_sig_u32x4, 24); // Carry into exponent if bit 24 set
    uint32x4_t f32_mantissa_u32x4 = vandq_u32(vshrq_n_u32(rounded_sig_u32x4, 21), vdupq_n_u32(0x03));
    // If carry, mantissa becomes 0 (we rounded up to next power of 2)
    uint32x4_t carry_mask_u32x4 = vceqq_u32(carry_u32x4, vdupq_n_u32(1));
    f32_mantissa_u32x4 = vbicq_u32(f32_mantissa_u32x4, carry_mask_u32x4);

    // Rebias exponent: f32 bias 127 → e3m2 bias 3 (subtract 124)
    int32x4_t e3m2_exponent_i32x4 = vsubq_s32(
        vaddq_s32(vreinterpretq_s32_u32(f32_exponent_u32x4), vreinterpretq_s32_u32(carry_u32x4)), vdupq_n_s32(124));

    // Detect underflow (exp <= 0, maps to subnormal/zero) and overflow (exp > 7)
    uint32x4_t is_subnormal_u32x4 = vcltq_s32(e3m2_exponent_i32x4, vdupq_n_s32(1));
    uint32x4_t overflow_u32x4 = vcgtq_s32(e3m2_exponent_i32x4, vdupq_n_s32(7));

    // Normal path: clamp exp to [1,7], extract mantissa bits
    int32x4_t clamped_exponent_i32x4 = vmaxq_s32(e3m2_exponent_i32x4, vdupq_n_s32(1));
    clamped_exponent_i32x4 = vminq_s32(clamped_exponent_i32x4, vdupq_n_s32(7));
    uint32x4_t normal_mantissa_u32x4 = vbslq_u32(overflow_u32x4, vdupq_n_u32(0x03), f32_mantissa_u32x4);
    uint32x4_t normal_e3m2_u32x4 = vorrq_u32(
        vshlq_n_u32(sign_u32x4, 5),
        vorrq_u32(vshlq_n_u32(vreinterpretq_u32_s32(clamped_exponent_i32x4), 2), normal_mantissa_u32x4));

    // Subnormal path: mantissa = round(abs_f32 * 16)
    // If mantissa rounds to 4 or higher, promote to first normal (exp_field=1, mantissa=0) = 0x04
    float32x4_t abs_f32x4 = vabsq_f32(f32x4);
    float32x4_t scaled_f32x4 = vmulq_n_f32(abs_f32x4, 16.0f);
    int32x4_t subnormal_mantissa_i32x4 = vcvtnq_s32_f32(scaled_f32x4);
    uint32x4_t promotes_to_normal_u32x4 = vcgtq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(3));
    subnormal_mantissa_i32x4 = vminq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(3));
    subnormal_mantissa_i32x4 = vmaxq_s32(subnormal_mantissa_i32x4, vdupq_n_s32(0));
    uint32x4_t subnormal_e3m2_u32x4 = vorrq_u32(vshlq_n_u32(sign_u32x4, 5),
                                                vreinterpretq_u32_s32(subnormal_mantissa_i32x4));
    // When mantissa rounds to 4, use first normal value (0x04) instead of clamped subnormal
    uint32x4_t first_normal_e3m2_u32x4 = vorrq_u32(vshlq_n_u32(sign_u32x4, 5), vdupq_n_u32(0x04));
    subnormal_e3m2_u32x4 = vbslq_u32(promotes_to_normal_u32x4, first_normal_e3m2_u32x4, subnormal_e3m2_u32x4);

    // Blend: use subnormal result when exp <= 0
    uint32x4_t e3m2_u32x4 = vbslq_u32(is_subnormal_u32x4, subnormal_e3m2_u32x4, normal_e3m2_u32x4);

    // Pack 4 u32s to 4 u8s
    uint16x4_t e3m2_u16x4 = vmovn_u32(e3m2_u32x4);
    uint8x8_t e3m2_u8x8 = vmovn_u16(vcombine_u16(e3m2_u16x4, e3m2_u16x4));
    nk_b32_vec_t result;
    result.u32 = vget_lane_u32(vreinterpret_u32_u8(e3m2_u8x8), 0);
    return result;
}

NUMKONG_INLINE float32x4_t nk_load_f32x4_as_f32_neon_(nk_f32_t const *src) { return vld1q_f32(src); }
NUMKONG_INLINE void nk_store_f32x4_as_f32_neon_(nk_f32_t *dst, float32x4_t values_f32x4) {
    vst1q_f32(dst, values_f32x4);
}

NUMKONG_INLINE float32x4_t nk_load_f16x4_as_f32_neon_(nk_f16_t const *src) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((nk_u16_t const *)src)));
}

NUMKONG_INLINE void nk_store_f32x4_as_f16_neon_(nk_f16_t *dst, float32x4_t values_f32x4) {
    vst1_u16((nk_u16_t *)dst, vreinterpret_u16_f16(vcvt_f16_f32(values_f32x4)));
}

NUMKONG_INLINE float32x4_t nk_load_bf16x4_as_f32_neon_(nk_bf16_t const *src) {
    return nk_bf16x4_to_f32x4_neon_(vld1_u16((nk_u16_t const *)src));
}

NUMKONG_INLINE void nk_store_f32x4_as_bf16_neon_(nk_bf16_t *dst, float32x4_t values_f32x4) {
    vst1_u16((nk_u16_t *)dst, nk_f32x4_to_bf16x4_neon_(values_f32x4));
}

NUMKONG_INLINE float32x4_t nk_load_e4m3x4_as_f32_neon_(nk_e4m3_t const *src) {
    nk_b32_vec_t packed_vec;
    packed_vec.u32 = vget_lane_u32(vld1_dup_u32((nk_u32_t const *)src), 0);
    return nk_e4m3x4_to_f32x4_neon_(packed_vec);
}

NUMKONG_INLINE void nk_store_f32x4_as_e4m3_neon_(nk_e4m3_t *dst, float32x4_t values_f32x4) {
    nk_b32_vec_t packed_vec = nk_f32x4_to_e4m3x4_neon_(values_f32x4);
    vst1_lane_u32((nk_u32_t *)dst, vdup_n_u32(packed_vec.u32), 0);
}

/** Four nibbles of two bytes as U32 lanes, element 0 from the low nibble. */
NUMKONG_INLINE uint32x4_t nk_load_u4x4_as_u32_neon_(nk_u8_t const *src) {
    uint8x8_t packed_u8x8 = vld1_lane_u8(src + 1, vld1_dup_u8(src), 1);
    uint8x8_t unpacked_u8x8 = vand_u8(vzip1_u8(packed_u8x8, vshr_n_u8(packed_u8x8, 4)), vdup_n_u8(15));
    return vmovl_u16(vget_low_u16(vmovl_u8(unpacked_u8x8)));
}

/** Packs the low nibbles of four U32 lanes into two bytes, element 0 into the low nibble. */
NUMKONG_INLINE void nk_store_u32x4_as_u4_neon_(nk_u8_t *dst, uint32x4_t values_u32x4) {
    uint16x4_t narrow_u16x4 = vmovn_u32(vandq_u32(values_u32x4, vdupq_n_u32(15)));
    uint8x8_t narrow_u8x8 = vmovn_u16(vcombine_u16(narrow_u16x4, narrow_u16x4));
    uint8x8_t pairs_u8x8 = vorr_u8(narrow_u8x8, vshl_n_u8(vext_u8(narrow_u8x8, narrow_u8x8, 1), 4));
    uint8x8_t packed_u8x8 = vuzp1_u8(pairs_u8x8, pairs_u8x8);
    vst1_lane_u16((nk_u16_t *)dst, vreinterpret_u16_u8(packed_u8x8), 0);
}

NUMKONG_INLINE float32x4_t nk_e2m1x4_to_f32x4_neon_(uint32x4_t nibbles_u32x4) {
    static nk_u8_t const values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};
    uint8x16_t indices_u8x16 = vreinterpretq_u8_u32(nibbles_u32x4);
    uint32x4_t doubled_u32x4 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(values), indices_u8x16)),
                                         vdupq_n_u32(255));
    float32x4_t magnitudes_f32x4 = vmulq_n_f32(vcvtq_f32_u32(doubled_u32x4), 0.5f);
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(magnitudes_f32x4), vshlq_n_u32(vandq_u32(nibbles_u32x4, vdupq_n_u32(8)), 28)));
}

NUMKONG_INLINE uint32x4_t nk_f32x4_to_e2m1x4_neon_(float32x4_t values_f32x4) {
    float32x4_t magnitude_f32x4 = vabsq_f32(values_f32x4);
    uint32x4_t encoded_u32x4 = vandq_u32(vcgtq_f32(magnitude_f32x4, vdupq_n_f32(0.25f)), vdupq_n_u32(1));
    encoded_u32x4 = vaddq_u32(encoded_u32x4, vandq_u32(vcgeq_f32(magnitude_f32x4, vdupq_n_f32(0.75f)), vdupq_n_u32(1)));
    encoded_u32x4 = vaddq_u32(encoded_u32x4, vandq_u32(vcgtq_f32(magnitude_f32x4, vdupq_n_f32(1.25f)), vdupq_n_u32(1)));
    encoded_u32x4 = vaddq_u32(encoded_u32x4, vandq_u32(vcgeq_f32(magnitude_f32x4, vdupq_n_f32(1.75f)), vdupq_n_u32(1)));
    encoded_u32x4 = vaddq_u32(encoded_u32x4, vandq_u32(vcgtq_f32(magnitude_f32x4, vdupq_n_f32(2.5f)), vdupq_n_u32(1)));
    encoded_u32x4 = vaddq_u32(encoded_u32x4, vandq_u32(vcgeq_f32(magnitude_f32x4, vdupq_n_f32(3.5f)), vdupq_n_u32(1)));
    encoded_u32x4 = vaddq_u32(encoded_u32x4, vandq_u32(vcgtq_f32(magnitude_f32x4, vdupq_n_f32(5.0f)), vdupq_n_u32(1)));
    encoded_u32x4 = vbslq_u32(vceqq_f32(values_f32x4, values_f32x4), encoded_u32x4, vdupq_n_u32(7));
    return vorrq_u32(encoded_u32x4,
                     vshrq_n_u32(vandq_u32(vreinterpretq_u32_f32(values_f32x4), vdupq_n_u32(0x80000000u)), 28));
}

#pragma endregion Vectorized Conversions

#pragma region Public API

/** Converts @p n elements between plain dtypes via an F16 or F32 hub, serially where NEON can't. */
NUMKONG_OUTLINED void nk_cast_elementwise_neon_(void const *from, nk_dtype_t from_type, nk_size_t n, void *to,
                                                nk_dtype_t to_type) {
    // Same-type fast path
    if (from_type == to_type) {
        nk_size_t size_bits = nk_dtype_bits(from_type);
        nk_size_t size_bytes = n * size_bits / 8;
        nk_u8_t const *from_bytes = (nk_u8_t const *)from;
        nk_u8_t *to_bytes = (nk_u8_t *)to;
        nk_size_t offset = 0;
        for (; offset + 16 <= size_bytes; offset += 16) vst1q_u8(to_bytes + offset, vld1q_u8(from_bytes + offset));
        if (offset + 8 <= size_bytes) {
            vst1_u8(to_bytes + offset, vld1_u8(from_bytes + offset));
            offset += 8;
        }
        if (offset + 4 <= size_bytes) {
            vst1_lane_u32((nk_u32_t *)(to_bytes + offset), vld1_dup_u32((nk_u32_t const *)(from_bytes + offset)), 0);
            offset += 4;
        }
        if (offset + 2 <= size_bytes) {
            vst1_lane_u16((nk_u16_t *)(to_bytes + offset), vld1_dup_u16((nk_u16_t const *)(from_bytes + offset)), 0);
            offset += 2;
        }
        if (offset < size_bytes) vst1_lane_u8(to_bytes + offset, vld1_dup_u8(from_bytes + offset), 0);
        return;
    }

    // Validate supported types (f32 and smaller)
    int from_ok = (from_type == nk_f32_k || from_type == nk_f16_k || from_type == nk_bf16_k || from_type == nk_e4m3_k ||
                   from_type == nk_e5m2_k || from_type == nk_e2m3_k || from_type == nk_e3m2_k || from_type == nk_i8_k ||
                   from_type == nk_u8_k || from_type == nk_i16_k || from_type == nk_u16_k || from_type == nk_i32_k ||
                   from_type == nk_u32_k || from_type == nk_e2m1_k || from_type == nk_i4_k || from_type == nk_u4_k);
    int to_ok = (to_type == nk_f32_k || to_type == nk_f16_k || to_type == nk_bf16_k || to_type == nk_e4m3_k ||
                 to_type == nk_e5m2_k || to_type == nk_e2m3_k || to_type == nk_e3m2_k || to_type == nk_i8_k ||
                 to_type == nk_u8_k || to_type == nk_i16_k || to_type == nk_u16_k || to_type == nk_i32_k ||
                 to_type == nk_u32_k || to_type == nk_e2m1_k || to_type == nk_i4_k || to_type == nk_u4_k);

    // Fall back to serial for unsupported or i32 ↔ u32 (loses precision through f32)
    if (!from_ok || !to_ok || (from_type == nk_i32_k && to_type == nk_u32_k) ||
        (from_type == nk_u32_k && to_type == nk_i32_k)) {
        nk_cast_elementwise_serial_(from, from_type, n, to, to_type);
        return;
    }

    // F16 hub, 8 elements per iteration; BF16 skips it, as F16 turns |x| past 65504 into infinity
    // Exception: F16 → BF16 skips F16 hub since it needs F32 intermediate anyway
    int from_f16_hub = (from_type == nk_e4m3_k || from_type == nk_e5m2_k || from_type == nk_e2m3_k ||
                        from_type == nk_e3m2_k || from_type == nk_f16_k);
    int to_f16_hub = (to_type == nk_e4m3_k || to_type == nk_e5m2_k || to_type == nk_f16_k || to_type == nk_bf16_k ||
                      to_type == nk_f32_k);
    int is_bf16_f16 = (from_type == nk_f16_k && to_type == nk_bf16_k);

    if (from_f16_hub && to_f16_hub && !is_bf16_f16) {
        // F16 hub: 8 elements per iteration (float16x8_t intermediate)
        nk_size_t batches = n / 8;
        nk_size_t from_step = nk_size_divide_round_up_(8 * nk_dtype_bits(from_type), NUMKONG_BITS_PER_BYTE);
        nk_size_t to_step = nk_size_divide_round_up_(8 * nk_dtype_bits(to_type), NUMKONG_BITS_PER_BYTE);
        nk_u8_t const *from_ptr = (nk_u8_t const *)from;
        nk_u8_t *to_ptr = (nk_u8_t *)to;

        for (nk_size_t i = 0; i < batches; ++i, from_ptr += from_step, to_ptr += to_step) {
            nk_b128_vec_t hub_vec;

            // Upcast to f16x8 hub
            switch (from_type) {
            case nk_e4m3_k: hub_vec.u16x8 = vreinterpretq_u16_f16(nk_e4m3x8_to_f16x8_neon_(vld1_u8(from_ptr))); break;
            case nk_e5m2_k: hub_vec.u16x8 = vreinterpretq_u16_f16(nk_e5m2x8_to_f16x8_neon_(vld1_u8(from_ptr))); break;
            case nk_e2m3_k: hub_vec.u16x8 = vreinterpretq_u16_f16(nk_e2m3x8_to_f16x8_neon_(vld1_u8(from_ptr))); break;
            case nk_e3m2_k: hub_vec.u16x8 = vreinterpretq_u16_f16(nk_e3m2x8_to_f16x8_neon_(vld1_u8(from_ptr))); break;
            case nk_f16_k: hub_vec.u16x8 = vld1q_u16((nk_u16_t const *)from_ptr); break;
            default: hub_vec.u16x8 = vdupq_n_u16(0); break;
            }

            // Downcast from f16x8 hub
            switch (to_type) {
            case nk_e4m3_k: vst1_u8(to_ptr, nk_f16x8_to_e4m3x8_neon_(vreinterpretq_f16_u16(hub_vec.u16x8))); break;
            case nk_e5m2_k: vst1_u8(to_ptr, nk_f16x8_to_e5m2x8_neon_(vreinterpretq_f16_u16(hub_vec.u16x8))); break;
            case nk_f16_k: vst1q_u16((nk_u16_t *)to_ptr, hub_vec.u16x8); break;
            case nk_bf16_k: {
                float32x4_t low_f32x4 = vcvt_f32_f16(vget_low_f16(vreinterpretq_f16_u16(hub_vec.u16x8)));
                float32x4_t high_f32x4 = vcvt_high_f32_f16(vreinterpretq_f16_u16(hub_vec.u16x8));
                vst1_u16((nk_u16_t *)to_ptr, nk_f32x4_to_bf16x4_neon_(low_f32x4));
                vst1_u16((nk_u16_t *)(to_ptr + 8), nk_f32x4_to_bf16x4_neon_(high_f32x4));
            } break;
            case nk_f32_k: {
                vst1q_f32((nk_f32_t *)to_ptr, vcvt_f32_f16(vget_low_f16(vreinterpretq_f16_u16(hub_vec.u16x8))));
                vst1q_f32((nk_f32_t *)(to_ptr + 16), vcvt_high_f32_f16(vreinterpretq_f16_u16(hub_vec.u16x8)));
            } break;
            default: break;
            }
        }

        // Handle remaining elements (0-7) with F32 hub or serial
        n = n % 8;
        from = from_ptr;
        to = to_ptr;
        if (n == 0) return;
    }

    // F32 hub: 4 elements per iteration (f32x4 intermediate)
    nk_size_t batches = n / 4;
    nk_size_t tail = n % 4;
    nk_size_t from_step = 4 * nk_dtype_bits(from_type) / NUMKONG_BITS_PER_BYTE;
    nk_size_t to_step = 4 * nk_dtype_bits(to_type) / NUMKONG_BITS_PER_BYTE;
    nk_u8_t const *from_ptr = (nk_u8_t const *)from;
    nk_u8_t *to_ptr = (nk_u8_t *)to;

    for (nk_size_t i = 0; i < batches; ++i, from_ptr += from_step, to_ptr += to_step) {
        nk_b128_vec_t hub_vec;

        // Upcast to f32x4 hub
        switch (from_type) {
        case nk_e2m1_k: hub_vec.f32x4 = nk_e2m1x4_to_f32x4_neon_(nk_load_u4x4_as_u32_neon_(from_ptr)); break;
        case nk_u4_k: hub_vec.f32x4 = vcvtq_f32_u32(nk_load_u4x4_as_u32_neon_(from_ptr)); break;
        case nk_i4_k:
            hub_vec.f32x4 = vcvtq_f32_s32(vsubq_s32(
                vreinterpretq_s32_u32(veorq_u32(nk_load_u4x4_as_u32_neon_(from_ptr), vdupq_n_u32(8))), vdupq_n_s32(8)));
            break;
        case nk_f32_k: hub_vec.f32x4 = nk_load_f32x4_as_f32_neon_((nk_f32_t const *)from_ptr); break;
        case nk_f16_k: hub_vec.f32x4 = nk_load_f16x4_as_f32_neon_((nk_f16_t const *)from_ptr); break;
        case nk_bf16_k: hub_vec.f32x4 = nk_load_bf16x4_as_f32_neon_((nk_bf16_t const *)from_ptr); break;
        case nk_e4m3_k: hub_vec.f32x4 = nk_load_e4m3x4_as_f32_neon_((nk_e4m3_t const *)from_ptr); break;
        case nk_e5m2_k:
            hub_vec.u32s[0] = *(nk_u32_t const *)from_ptr;
            hub_vec.f32x4 = nk_e5m2x4_to_f32x4_neon_(*(nk_b32_vec_t *)&hub_vec);
            break;
        case nk_e2m3_k:
            hub_vec.u32s[0] = *(nk_u32_t const *)from_ptr;
            hub_vec.f32x4 = nk_e2m3x4_to_f32x4_neon_(*(nk_b32_vec_t *)&hub_vec);
            break;
        case nk_e3m2_k:
            hub_vec.u32s[0] = *(nk_u32_t const *)from_ptr;
            hub_vec.f32x4 = nk_e3m2x4_to_f32x4_neon_(*(nk_b32_vec_t *)&hub_vec);
            break;
        case nk_i32_k: hub_vec.f32x4 = vcvtq_f32_s32(vld1q_s32((nk_i32_t const *)from_ptr)); break;
        case nk_u32_k: hub_vec.f32x4 = vcvtq_f32_u32(vld1q_u32((nk_u32_t const *)from_ptr)); break;
        case nk_i16_k: hub_vec.f32x4 = nk_i16x4_to_f32x4_neon_(vld1_s16((nk_i16_t const *)from_ptr)); break;
        case nk_u16_k: hub_vec.f32x4 = nk_u16x4_to_f32x4_neon_(vld1_u16((nk_u16_t const *)from_ptr)); break;
        case nk_i8_k:
            hub_vec.u32s[0] = *(nk_u32_t const *)from_ptr;
            hub_vec.f32x4 = nk_i8x4_to_f32x4_neon_(*(nk_b32_vec_t *)&hub_vec);
            break;
        case nk_u8_k:
            hub_vec.u32s[0] = *(nk_u32_t const *)from_ptr;
            hub_vec.f32x4 = nk_u8x4_to_f32x4_neon_(*(nk_b32_vec_t *)&hub_vec);
            break;
        default: hub_vec.f32x4 = vdupq_n_f32(0); break;
        }

        // Downcast from f32x4 hub and store
        switch (to_type) {
        case nk_e2m1_k: nk_store_u32x4_as_u4_neon_(to_ptr, nk_f32x4_to_e2m1x4_neon_(hub_vec.f32x4)); break;
        case nk_i4_k:
            nk_store_u32x4_as_u4_neon_(to_ptr, vreinterpretq_u32_s32(vcvtnq_s32_f32(vmaxq_f32(
                                                   vdupq_n_f32(-8), vminq_f32(vdupq_n_f32(7), hub_vec.f32x4)))));
            break;
        case nk_u4_k:
            nk_store_u32x4_as_u4_neon_(
                to_ptr, vcvtnq_u32_f32(vmaxq_f32(vdupq_n_f32(0), vminq_f32(vdupq_n_f32(15), hub_vec.f32x4))));
            break;
        case nk_f32_k: nk_store_f32x4_as_f32_neon_((nk_f32_t *)to_ptr, hub_vec.f32x4); break;
        case nk_f16_k: nk_store_f32x4_as_f16_neon_((nk_f16_t *)to_ptr, hub_vec.f32x4); break;
        case nk_bf16_k: nk_store_f32x4_as_bf16_neon_((nk_bf16_t *)to_ptr, hub_vec.f32x4); break;
        case nk_e4m3_k: nk_store_f32x4_as_e4m3_neon_((nk_e4m3_t *)to_ptr, hub_vec.f32x4); break;
        case nk_e5m2_k:
            vst1_lane_u32((nk_u32_t *)to_ptr, vcreate_u32(nk_f32x4_to_e5m2x4_neon_(hub_vec.f32x4).u32), 0);
            break;
        case nk_e2m3_k:
            vst1_lane_u32((nk_u32_t *)to_ptr, vcreate_u32(nk_f32x4_to_e2m3x4_neon_(hub_vec.f32x4).u32), 0);
            break;
        case nk_e3m2_k:
            vst1_lane_u32((nk_u32_t *)to_ptr, vcreate_u32(nk_f32x4_to_e3m2x4_neon_(hub_vec.f32x4).u32), 0);
            break;
        case nk_i32_k: vst1q_s32((nk_i32_t *)to_ptr, vcvtnq_s32_f32(hub_vec.f32x4)); break;
        case nk_u32_k: vst1q_u32((nk_u32_t *)to_ptr, vcvtnq_u32_f32(hub_vec.f32x4)); break;
        case nk_i16_k: vst1_s16((nk_i16_t *)to_ptr, nk_f32x4_to_i16x4_neon_(hub_vec.f32x4)); break;
        case nk_u16_k: vst1_u16((nk_u16_t *)to_ptr, nk_f32x4_to_u16x4_neon_(hub_vec.f32x4)); break;
        case nk_i8_k:
            vst1_lane_u32((nk_u32_t *)to_ptr, vcreate_u32(nk_f32x4_to_i8x4_neon_(hub_vec.f32x4).u32), 0);
            break;
        case nk_u8_k:
            vst1_lane_u32((nk_u32_t *)to_ptr, vcreate_u32(nk_f32x4_to_u8x4_neon_(hub_vec.f32x4).u32), 0);
            break;
        default: break;
        }
    }

    // Handle tail elements with serial fallback
    if (tail) nk_cast_elementwise_serial_(from_ptr, from_type, tail, to_ptr, to_type);
}

/** Reduce @p block_count f32s to <tt>max(|x|)</tt> via NEON (f32x4 horizontal max). */
NUMKONG_INLINE nk_f32_t nk_block_amax_f32_neon_(nk_f32_t const *block, nk_size_t block_count) {
    nk_fui32_t qnan;
    qnan.u = 0x7FC00000u; // NaN in any lane → propagate so the block scale becomes the NaN sentinel
    float32x4_t running_max_vec = vdupq_n_f32(0.0f);
    nk_size_t i = 0;
    for (; i + 4 <= block_count; i += 4) {
        float32x4_t values_vec = vld1q_f32(block + i);
        // vmaxq_f32 follows IEEE maxNum (drops NaN), so detect NaN lanes explicitly (v != v).
        if (vmaxvq_u32(vmvnq_u32(vceqq_f32(values_vec, values_vec)))) return qnan.f;
        running_max_vec = vmaxq_f32(running_max_vec, vabsq_f32(values_vec));
    }
    nk_f32_t result = vmaxvq_f32(running_max_vec);
    for (; i < block_count; ++i) {
        nk_f32_t v = block[i];
        if (v != v) return qnan.f;
        nk_f32_t absolute = v < 0 ? -v : v;
        if (absolute > result) result = absolute;
    }
    return result;
}

/** Multiplies @p count @p values by @p scale in place. */
NUMKONG_INLINE void nk_block_scale_f32_neon_(nk_f32_t *values, nk_size_t count, nk_f32_t scale) {
    float32x4_t const scale_f32x4 = vdupq_n_f32(scale);
    nk_size_t index = 0;
    for (; index + 4 <= count; index += 4) vst1q_f32(values + index, vmulq_f32(vld1q_f32(values + index), scale_f32x4));
    for (; index < count; ++index) values[index] *= scale;
}

/** Writes @p count @p values times @p multiplier into @p saturated, finite ones clamped to
 *  @p limit in magnitude, while NaN and infinities stay. */
NUMKONG_INLINE void nk_block_saturate_f32_neon_(nk_f32_t const *values, nk_size_t count, nk_f32_t multiplier,
                                                nk_f32_t limit, nk_f32_t *saturated) {
    float32x4_t const multiplier_f32x4 = vdupq_n_f32(multiplier);
    float32x4_t const limit_f32x4 = vdupq_n_f32(limit), negated_limit_f32x4 = vdupq_n_f32(-limit);
    uint32x4_t const infinity_u32x4 = vdupq_n_u32(0x7F800000u);
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_b128_vec_t values_vec;
        nk_partial_load_b32x4_neon_(values + index, &values_vec, count - index);
        float32x4_t const scaled_f32x4 = vmulq_f32(values_vec.f32x4, multiplier_f32x4);
        float32x4_t const clamped_f32x4 = vmaxq_f32(negated_limit_f32x4, vminq_f32(limit_f32x4, scaled_f32x4));
        uint32x4_t const infinite_u32x4 = vceqq_u32(vreinterpretq_u32_f32(vabsq_f32(scaled_f32x4)), infinity_u32x4);
        values_vec.f32x4 = vbslq_f32(infinite_u32x4, scaled_f32x4, clamped_f32x4);
        nk_partial_store_b32x4_neon_(&values_vec, saturated + index, count - index);
    }
}

/** Multiplies @p count values of one MX block by its UE8M0 @p scale. */
NUMKONG_INLINE void nk_mx_block_to_f32_neon_(nk_f32_t *values, nk_size_t count, nk_u8_t const *scale) {
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scale, &multiplier);
    nk_block_scale_f32_neon_(values, count, multiplier);
}

/** Multiplies @p count values, at most two NVFP4 blocks, by each block's UE4M3 scale from @p scales
 *  and by @p tensor_scale. */
NUMKONG_INLINE void nk_nvfp4_blocks_to_f32_neon_(nk_f32_t *values, nk_size_t count, nk_u8_t const *scales,
                                                 nk_f32_t tensor_scale) {
    for (nk_size_t block = 0; block < count; block += 16) {
        nk_f32_t multiplier;
        nk_ue4m3_to_f32_serial_(scales + block / 16, &multiplier);
        nk_block_scale_f32_neon_(values + block, count - block < 16 ? count - block : 16, multiplier * tensor_scale);
    }
}

/** Picks the UE8M0 @p scale of one MX block from its amax and @p element_max, then writes the
 *  values over that scale into @p saturated, clamped to @p element_max in magnitude. */
NUMKONG_INLINE void nk_f32_to_mx_block_neon_(nk_f32_t const *values, nk_size_t count, nk_f32_t element_max,
                                             nk_u8_t *scale, nk_f32_t *saturated) {
    nk_f32_t effective_scale;
    *scale = nk_f32_block_amax_to_ue8m0_serial_(nk_block_amax_f32_neon_(values, count), element_max);
    nk_ue8m0_to_f32_serial_(scale, &effective_scale);
    nk_block_saturate_f32_neon_(values, count, effective_scale > 0 ? 1.0f / effective_scale : 0.0f, element_max,
                                saturated);
}

/** Picks the UE4M3 scale of each of at most two NVFP4 blocks from its amax and @p tensor_scale,
 *  then writes the values over both scales into @p saturated, clamped to 6 in magnitude. */
NUMKONG_INLINE void nk_f32_to_nvfp4_blocks_neon_(nk_f32_t const *values, nk_size_t count, nk_f32_t tensor_scale,
                                                 nk_u8_t *scales, nk_f32_t *saturated) {
    for (nk_size_t block = 0; block < count; block += 16) {
        nk_size_t const block_count = count - block < 16 ? count - block : 16;
        nk_f32_t const target = nk_block_amax_f32_neon_(values + block, block_count) / 6.0f /
                                (tensor_scale != 0.0f ? tensor_scale : 1.0f);
        nk_f32_t effective_scale;
        nk_f32_to_ue4m3_serial_(&target, scales + block / 16);
        nk_ue4m3_to_f32_serial_(scales + block / 16, &effective_scale);
        effective_scale *= tensor_scale;
        nk_block_saturate_f32_neon_(values + block, block_count, effective_scale > 0 ? 1.0f / effective_scale : 0.0f,
                                    6.0f, saturated + block);
    }
}

NUMKONG_INLINE void nk_mxfp6e2m3_codes_to_f32_neon_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                    nk_size_t valid, nk_f32_t *values) {
    nk_e2m3_t const *elements = (nk_e2m3_t const *)codes + start;
    nk_size_t index = 0;
    for (; index + 8 <= valid; index += 8) {
        float16x8_t const values_f16x8 = nk_e2m3x8_to_f16x8_neon_(vld1_u8(elements + index));
        vst1q_f32(values + index, vcvt_f32_f16(vget_low_f16(values_f16x8)));
        vst1q_f32(values + index + 4, vcvt_high_f32_f16(values_f16x8));
    }
    if (index < valid) {
        nk_b64_vec_t codes_vec;
        nk_b256_vec_t tail_vec;
        nk_partial_load_b8x8_neon_(elements + index, &codes_vec, valid - index);
        float16x8_t const tail_f16x8 = nk_e2m3x8_to_f16x8_neon_(codes_vec.u8x8);
        tail_vec.f32x4s[0] = vcvt_f32_f16(vget_low_f16(tail_f16x8));
        tail_vec.f32x4s[1] = vcvt_high_f32_f16(tail_f16x8);
        nk_partial_store_b32x8_neon_(&tail_vec, values + index, valid - index);
    }
    nk_mx_block_to_f32_neon_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp6e2m3_codes_neon_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                    void *codes, nk_u8_t *scales) {
    nk_e2m3_t *elements = (nk_e2m3_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_neon_(values, valid, 7.5f, scales + start / 32, saturated);
    for (; index + 4 <= valid; index += 4) {
        nk_b32_vec_t const codes_vec = nk_f32x4_to_e2m3x4_neon_(vld1q_f32(saturated + index));
        vst1_lane_u32((nk_u32_t *)(elements + index), vdup_n_u32(codes_vec.u32), 0);
    }
    if (index < valid) {
        nk_b128_vec_t tail_vec;
        nk_partial_load_b32x4_neon_(saturated + index, &tail_vec, valid - index);
        nk_b32_vec_t const codes_vec = nk_f32x4_to_e2m3x4_neon_(tail_vec.f32x4);
        nk_partial_store_b8x4_neon_(&codes_vec, elements + index, valid - index);
    }
}

NUMKONG_INLINE void nk_mxfp6e3m2_codes_to_f32_neon_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                    nk_size_t valid, nk_f32_t *values) {
    nk_e3m2_t const *elements = (nk_e3m2_t const *)codes + start;
    nk_size_t index = 0;
    for (; index + 8 <= valid; index += 8) {
        float16x8_t const values_f16x8 = nk_e3m2x8_to_f16x8_neon_(vld1_u8(elements + index));
        vst1q_f32(values + index, vcvt_f32_f16(vget_low_f16(values_f16x8)));
        vst1q_f32(values + index + 4, vcvt_high_f32_f16(values_f16x8));
    }
    if (index < valid) {
        nk_b64_vec_t codes_vec;
        nk_b256_vec_t tail_vec;
        nk_partial_load_b8x8_neon_(elements + index, &codes_vec, valid - index);
        float16x8_t const tail_f16x8 = nk_e3m2x8_to_f16x8_neon_(codes_vec.u8x8);
        tail_vec.f32x4s[0] = vcvt_f32_f16(vget_low_f16(tail_f16x8));
        tail_vec.f32x4s[1] = vcvt_high_f32_f16(tail_f16x8);
        nk_partial_store_b32x8_neon_(&tail_vec, values + index, valid - index);
    }
    nk_mx_block_to_f32_neon_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp6e3m2_codes_neon_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                    void *codes, nk_u8_t *scales) {
    nk_e3m2_t *elements = (nk_e3m2_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_neon_(values, valid, 28.0f, scales + start / 32, saturated);
    for (; index + 4 <= valid; index += 4) {
        nk_b32_vec_t const codes_vec = nk_f32x4_to_e3m2x4_neon_(vld1q_f32(saturated + index));
        vst1_lane_u32((nk_u32_t *)(elements + index), vdup_n_u32(codes_vec.u32), 0);
    }
    if (index < valid) {
        nk_b128_vec_t tail_vec;
        nk_partial_load_b32x4_neon_(saturated + index, &tail_vec, valid - index);
        nk_b32_vec_t const codes_vec = nk_f32x4_to_e3m2x4_neon_(tail_vec.f32x4);
        nk_partial_store_b8x4_neon_(&codes_vec, elements + index, valid - index);
    }
}

NUMKONG_INLINE void nk_mxfp8e4m3_codes_to_f32_neon_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                    nk_size_t valid, nk_f32_t *values) {
    nk_e4m3_t const *elements = (nk_e4m3_t const *)codes + start;
    nk_size_t index = 0;
    for (; index + 8 <= valid; index += 8) {
        float16x8_t const values_f16x8 = nk_e4m3x8_to_f16x8_neon_(vld1_u8(elements + index));
        vst1q_f32(values + index, vcvt_f32_f16(vget_low_f16(values_f16x8)));
        vst1q_f32(values + index + 4, vcvt_high_f32_f16(values_f16x8));
    }
    if (index < valid) {
        nk_b64_vec_t codes_vec;
        nk_b256_vec_t tail_vec;
        nk_partial_load_b8x8_neon_(elements + index, &codes_vec, valid - index);
        float16x8_t const tail_f16x8 = nk_e4m3x8_to_f16x8_neon_(codes_vec.u8x8);
        tail_vec.f32x4s[0] = vcvt_f32_f16(vget_low_f16(tail_f16x8));
        tail_vec.f32x4s[1] = vcvt_high_f32_f16(tail_f16x8);
        nk_partial_store_b32x8_neon_(&tail_vec, values + index, valid - index);
    }
    nk_mx_block_to_f32_neon_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp8e4m3_codes_neon_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                    void *codes, nk_u8_t *scales) {
    nk_e4m3_t *elements = (nk_e4m3_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_neon_(values, valid, 448.0f, scales + start / 32, saturated);
    for (; index + 4 <= valid; index += 4) {
        nk_b32_vec_t const codes_vec = nk_f32x4_to_e4m3x4_neon_(vld1q_f32(saturated + index));
        vst1_lane_u32((nk_u32_t *)(elements + index), vdup_n_u32(codes_vec.u32), 0);
    }
    if (index < valid) {
        nk_b128_vec_t tail_vec;
        nk_partial_load_b32x4_neon_(saturated + index, &tail_vec, valid - index);
        nk_b32_vec_t const codes_vec = nk_f32x4_to_e4m3x4_neon_(tail_vec.f32x4);
        nk_partial_store_b8x4_neon_(&codes_vec, elements + index, valid - index);
    }
}

NUMKONG_INLINE void nk_mxfp8e5m2_codes_to_f32_neon_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                    nk_size_t valid, nk_f32_t *values) {
    nk_e5m2_t const *elements = (nk_e5m2_t const *)codes + start;
    nk_size_t index = 0;
    for (; index + 8 <= valid; index += 8) {
        float16x8_t const values_f16x8 = nk_e5m2x8_to_f16x8_neon_(vld1_u8(elements + index));
        vst1q_f32(values + index, vcvt_f32_f16(vget_low_f16(values_f16x8)));
        vst1q_f32(values + index + 4, vcvt_high_f32_f16(values_f16x8));
    }
    if (index < valid) {
        nk_b64_vec_t codes_vec;
        nk_b256_vec_t tail_vec;
        nk_partial_load_b8x8_neon_(elements + index, &codes_vec, valid - index);
        float16x8_t const tail_f16x8 = nk_e5m2x8_to_f16x8_neon_(codes_vec.u8x8);
        tail_vec.f32x4s[0] = vcvt_f32_f16(vget_low_f16(tail_f16x8));
        tail_vec.f32x4s[1] = vcvt_high_f32_f16(tail_f16x8);
        nk_partial_store_b32x8_neon_(&tail_vec, values + index, valid - index);
    }
    nk_mx_block_to_f32_neon_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp8e5m2_codes_neon_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                    void *codes, nk_u8_t *scales) {
    nk_e5m2_t *elements = (nk_e5m2_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_neon_(values, valid, 57344.0f, scales + start / 32, saturated);
    for (; index + 4 <= valid; index += 4) {
        nk_b32_vec_t const codes_vec = nk_f32x4_to_e5m2x4_neon_(vld1q_f32(saturated + index));
        vst1_lane_u32((nk_u32_t *)(elements + index), vdup_n_u32(codes_vec.u32), 0);
    }
    if (index < valid) {
        nk_b128_vec_t tail_vec;
        nk_partial_load_b32x4_neon_(saturated + index, &tail_vec, valid - index);
        nk_b32_vec_t const codes_vec = nk_f32x4_to_e5m2x4_neon_(tail_vec.f32x4);
        nk_partial_store_b8x4_neon_(&codes_vec, elements + index, valid - index);
    }
}

NUMKONG_INLINE void nk_mxint8_codes_to_f32_neon_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                 nk_size_t valid, nk_f32_t *values) {
    nk_i8_t const *elements = (nk_i8_t const *)codes + start;
    nk_size_t index = 0;
    for (; index + 4 <= valid; index += 4) {
        nk_b32_vec_t codes_vec;
        codes_vec.u32 = vget_lane_u32(vld1_dup_u32((nk_u32_t const *)(elements + index)), 0);
        vst1q_f32(values + index, nk_i8x4_to_f32x4_neon_(codes_vec));
    }
    if (index < valid) {
        nk_b32_vec_t codes_vec;
        nk_b128_vec_t tail_vec;
        nk_partial_load_b8x4_neon_(elements + index, &codes_vec, valid - index);
        tail_vec.f32x4 = nk_i8x4_to_f32x4_neon_(codes_vec);
        nk_partial_store_b32x4_neon_(&tail_vec, values + index, valid - index);
    }
    nk_mx_block_to_f32_neon_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxint8_codes_neon_(nk_f32_t const *values, nk_size_t start, nk_size_t valid, void *codes,
                                                 nk_u8_t *scales) {
    nk_i8_t *elements = (nk_i8_t *)codes + start;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_neon_(values, valid, 127.0f, scales + start / 32, saturated);
    for (; index + 4 <= valid; index += 4) {
        nk_b32_vec_t const codes_vec = nk_f32x4_to_i8x4_neon_(vld1q_f32(saturated + index));
        vst1_lane_u32((nk_u32_t *)(elements + index), vdup_n_u32(codes_vec.u32), 0);
    }
    if (index < valid) {
        nk_b128_vec_t tail_vec;
        nk_partial_load_b32x4_neon_(saturated + index, &tail_vec, valid - index);
        nk_b32_vec_t const codes_vec = nk_f32x4_to_i8x4_neon_(tail_vec.f32x4);
        nk_partial_store_b8x4_neon_(&codes_vec, elements + index, valid - index);
    }
}

NUMKONG_INLINE void nk_nvfp4_codes_to_f32_neon_(void const *codes, nk_u8_t const *scales, nk_f32_t tensor_scale,
                                                nk_size_t start, nk_size_t valid, nk_f32_t *values) {
    nk_e2m1x2_t const *pairs = (nk_e2m1x2_t const *)codes + start / 2;
    nk_size_t index = 0;
    for (; index + 4 <= valid; index += 4)
        vst1q_f32(values + index, nk_e2m1x4_to_f32x4_neon_(nk_load_u4x4_as_u32_neon_(pairs + index / 2)));
    for (; index + 2 <= valid; index += 2) nk_e2m1x2_to_f32x2_serial_(pairs + index / 2, values + index);
    nk_nvfp4_blocks_to_f32_neon_(values, valid, scales + start / 16, tensor_scale);
}

NUMKONG_INLINE void nk_f32_to_nvfp4_codes_neon_(nk_f32_t const *values, nk_size_t start, nk_size_t valid, void *codes,
                                                nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_e2m1x2_t *pairs = (nk_e2m1x2_t *)codes + start / 2;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_nvfp4_blocks_neon_(values, valid, tensor_scale, scales + start / 16, saturated);
    for (; index + 4 <= valid; index += 4)
        nk_store_u32x4_as_u4_neon_(pairs + index / 2, nk_f32x4_to_e2m1x4_neon_(vld1q_f32(saturated + index)));
    for (; index + 2 <= valid; index += 2) nk_f32x2_to_e2m1x2_serial_(saturated + index, pairs + index / 2);
}

NUMKONG_INLINE void nk_mxfp4_codes_to_f32_neon_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                nk_size_t valid, nk_f32_t *values) {
    nk_e2m1x2_t const *pairs = (nk_e2m1x2_t const *)codes + start / 2;
    nk_size_t index = 0;
    for (; index + 4 <= valid; index += 4)
        vst1q_f32(values + index, nk_e2m1x4_to_f32x4_neon_(nk_load_u4x4_as_u32_neon_(pairs + index / 2)));
    for (; index + 2 <= valid; index += 2) nk_e2m1x2_to_f32x2_serial_(pairs + index / 2, values + index);
    nk_mx_block_to_f32_neon_(values, valid, scales + start / 32);
}

NUMKONG_INLINE void nk_f32_to_mxfp4_codes_neon_(nk_f32_t const *values, nk_size_t start, nk_size_t valid, void *codes,
                                                nk_u8_t *scales) {
    nk_e2m1x2_t *pairs = (nk_e2m1x2_t *)codes + start / 2;
    nk_f32_t saturated[32];
    nk_size_t index = 0;
    nk_f32_to_mx_block_neon_(values, valid, 6.0f, scales + start / 32, saturated);
    for (; index + 4 <= valid; index += 4)
        nk_store_u32x4_as_u4_neon_(pairs + index / 2, nk_f32x4_to_e2m1x4_neon_(vld1q_f32(saturated + index)));
    for (; index + 2 <= valid; index += 2) nk_f32x2_to_e2m1x2_serial_(saturated + index, pairs + index / 2);
}

#if NUMKONG_TARGET_NEON

NUMKONG_API void nk_f16_to_f32_neon(nk_f16_t const *src, nk_f32_t *dest) {
    float16x4_t f16_f16x4 = vreinterpret_f16_u16(vld1_dup_u16((nk_u16_t const *)src));
    float32x4_t f32_f32x4 = vcvt_f32_f16(f16_f16x4);
    *dest = vgetq_lane_f32(f32_f32x4, 0);
}

NUMKONG_API void nk_f32_to_f16_neon(nk_f32_t const *src, nk_f16_t *dest) {
    float32x4_t f32_f32x4 = vdupq_n_f32(*src);
    float16x4_t f16_f16x4 = vcvt_f16_f32(f32_f32x4);
    vst1_lane_u16((nk_u16_t *)dest, vreinterpret_u16_f16(f16_f16x4), 0);
}

NUMKONG_API void nk_nvfp4_to_f32x16_neon(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest) {
    nk_nvfp4_codes_to_f32_neon_(src->elements_, &src->scale_, tensor_scale, 0, 16, dest);
}

NUMKONG_API void nk_f32x16_to_nvfp4_neon(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest) {
    nk_f32_to_nvfp4_codes_neon_(src, 0, 16, dest->elements_, &dest->scale_, tensor_scale);
}

NUMKONG_API void nk_mxfp4_to_f32x32_neon(nk_mxfp4_t const *src, nk_f32_t *dest) {
    nk_mxfp4_codes_to_f32_neon_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp4_neon(nk_f32_t const *src, nk_mxfp4_t *dest) {
    nk_f32_to_mxfp4_codes_neon_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp6e2m3_to_f32x32_neon(nk_mxfp6e2m3_t const *src, nk_f32_t *dest) {
    nk_mxfp6e2m3_codes_to_f32_neon_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e2m3_neon(nk_f32_t const *src, nk_mxfp6e2m3_t *dest) {
    nk_f32_to_mxfp6e2m3_codes_neon_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp6e3m2_to_f32x32_neon(nk_mxfp6e3m2_t const *src, nk_f32_t *dest) {
    nk_mxfp6e3m2_codes_to_f32_neon_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e3m2_neon(nk_f32_t const *src, nk_mxfp6e3m2_t *dest) {
    nk_f32_to_mxfp6e3m2_codes_neon_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp8e4m3_to_f32x32_neon(nk_mxfp8e4m3_t const *src, nk_f32_t *dest) {
    nk_mxfp8e4m3_codes_to_f32_neon_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e4m3_neon(nk_f32_t const *src, nk_mxfp8e4m3_t *dest) {
    nk_f32_to_mxfp8e4m3_codes_neon_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp8e5m2_to_f32x32_neon(nk_mxfp8e5m2_t const *src, nk_f32_t *dest) {
    nk_mxfp8e5m2_codes_to_f32_neon_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e5m2_neon(nk_f32_t const *src, nk_mxfp8e5m2_t *dest) {
    nk_f32_to_mxfp8e5m2_codes_neon_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxint8_to_f32x32_neon(nk_mxint8_t const *src, nk_f32_t *dest) {
    nk_mxint8_codes_to_f32_neon_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxint8_neon(nk_f32_t const *src, nk_mxint8_t *dest) {
    nk_f32_to_mxint8_codes_neon_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API nk_status_t nk_cast_neon(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                     nk_size_t count, nk_stream_t stream) {
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_dtype_is_block_scaled(from_dtype) && !nk_dtype_is_block_scaled(to_dtype)) {
        nk_cast_elementwise_neon_(from, from_dtype, count, to, to_dtype);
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
                nk_nvfp4_codes_to_f32_neon_(source.codes, source.scales, from_tensor_scale, start, valid, values);
                break;
            case nk_mxfp4_k: nk_mxfp4_codes_to_f32_neon_(source.codes, source.scales, start, valid, values); break;
            case nk_mxfp6e2m3_k:
                nk_mxfp6e2m3_codes_to_f32_neon_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp6e3m2_k:
                nk_mxfp6e3m2_codes_to_f32_neon_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e4m3_k:
                nk_mxfp8e4m3_codes_to_f32_neon_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e5m2_k:
                nk_mxfp8e5m2_codes_to_f32_neon_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxint8_k: nk_mxint8_codes_to_f32_neon_(source.codes, source.scales, start, valid, values); break;
            default:
                nk_cast_elementwise_neon_(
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
                nk_f32_to_nvfp4_codes_neon_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp4_k: nk_f32_to_mxfp4_codes_neon_(values, start, valid, target.codes, target.scales); break;
            case nk_mxfp6e2m3_k:
                nk_f32_to_mxfp6e2m3_codes_neon_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp6e3m2_k:
                nk_f32_to_mxfp6e3m2_codes_neon_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp8e4m3_k:
                nk_f32_to_mxfp8e4m3_codes_neon_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp8e5m2_k:
                nk_f32_to_mxfp8e5m2_codes_neon_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxint8_k: nk_f32_to_mxint8_codes_neon_(values, start, valid, target.codes, target.scales); break;
            default:
                nk_cast_elementwise_neon_(values, nk_f32_k, valid,
                                          (nk_u8_t *)to + start * nk_dtype_bits(to_dtype) / NUMKONG_BITS_PER_BYTE,
                                          to_dtype);
                break;
            }
        }
        if (measuring) to_tensor_scale = *target.tensor_scale = tensor_amax > 0 ? tensor_amax / (6.0f * 448.0f) : 1.0f;
    }
    return nk_success_k;
}

#endif // NUMKONG_TARGET_NEON

#pragma endregion Public API

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEON_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_CAST_NEON_H
