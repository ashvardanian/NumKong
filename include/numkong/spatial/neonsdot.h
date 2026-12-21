/**
 *  @file include/numkong/spatial/neonsdot.h
 *  @author Ash Vardanian
 *  @date June 15, 2023
 *  @brief SIMD-accelerated spatial similarity measures for NEON SDOT.
 *
 *  @sa c/numkong/spatial.h
 *
 *  @section spatial_neonsdot_instructions ARM NEON SDOT/UDOT Instructions (ARMv8.4-DotProd)
 *
 *  @verbatim
 *  Intrinsic   Instruction                 A76       M5
 *  vdotq_s32   SDOT (V.4S, V.16B, V.16B)   3cy @ 2p  3cy @ 4p
 *  vdotq_u32   UDOT (V.4S, V.16B, V.16B)   3cy @ 2p  3cy @ 4p
 *  vabdq_s8    SABD (V.16B, V.16B, V.16B)  3cy @ 2p  3cy @ 2p
 *  vabdq_u8    UABD (V.16B, V.16B, V.16B)  3cy @ 2p  3cy @ 2p
 *  vld1q_s8    LD1 (V.16B)                 4cy @ 2p  4cy @ 3p
 *  vld1q_u8    LD1 (V.16B)                 4cy @ 2p  4cy @ 3p
 *  vaddvq_s32  ADDV (V.4S)                 4cy @ 1p  5cy @ 1p
 *  vaddvq_u32  ADDV (V.4S)                 4cy @ 1p  5cy @ 1p
 *  @endverbatim
 *
 *  The ARMv8.4-DotProd extension provides SDOT/UDOT for int8 dot products and SABD/UABD for
 *  absolute differences, enabling L2 and angular distance on quantized embeddings.
 *  For L2 distance, SABD computes |a-b| per byte, then UDOT squares and accumulates.
 *
 *  Angular distance uses SDOT/UDOT directly for dot product and norm computations. This enables
 *  similarity search on int8-quantized embeddings, achieving 4x memory reduction vs FP32 while
 *  maintaining reasonable precision for nearest-neighbor search applications.
 */
#ifndef NUMKONG_SPATIAL_NEONSDOT_H
#define NUMKONG_SPATIAL_NEONSDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONSDOT_

#include "numkong/types.h"        // `nk_u32_t`
#include "numkong/cast/neon.h"    // `nk_partial_load_b4x32_neon_`, `nk_partial_load_b8x16_neon_`
#include "numkong/spatial/neon.h" // `nk_angular_normalize_f32_neon_`
#include "numkong/dot/neonsdot.h" // `nk_dot_nvfp4_with_norms_neonsdot_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif

/** Sums the squared differences of @p n I8 pairs. */
NUMKONG_INLINE void nk_squared_distance_i8_neonsdot_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n,
                                                     nk_u32_t *result) {
    // The naive approach is to upcast 8-bit signed integers into 16-bit signed integers
    // for subtraction, then multiply within 16-bit integers and accumulate the results
    // into 32-bit integers. This approach is slow on modern Arm CPUs. On Graviton 4,
    // that approach results in 17 GB/s of throughput, compared to 39 GB/s for `i8`
    // dot-products.
    //
    // Luckily we can use the `vabdq_s8` which technically returns `i8` values, but it's a
    // matter of reinterpret-casting! That approach boosts us to 33 GB/s of throughput.
    uint32x4_t distance_sq_u32x4 = vdupq_n_u32(0);
    int8x16_t a_i8x16, b_i8x16;

nk_sqeuclidean_i8_neonsdot_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a, &a_vec, n);
        nk_partial_load_b8x16_neon_(b, &b_vec, n);
        a_i8x16 = a_vec.i8x16;
        b_i8x16 = b_vec.i8x16;
        n = 0;
    }
    else {
        a_i8x16 = vld1q_s8(a);
        b_i8x16 = vld1q_s8(b);
        a += 16, b += 16, n -= 16;
    }

    uint8x16_t diff_u8x16 = vreinterpretq_u8_s8(vabdq_s8(a_i8x16, b_i8x16));
    distance_sq_u32x4 = vdotq_u32(distance_sq_u32x4, diff_u8x16, diff_u8x16);

    if (n) goto nk_sqeuclidean_i8_neonsdot_cycle;

    nk_u32_t distance_sq_u32 = vaddvq_u32(distance_sq_u32x4);
    *result = distance_sq_u32;
}

#if NUMKONG_TARGET_NEONSDOT
#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_sqeuclidean_e2m1_neonsdot(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    int32x4_t sum_i32x4 = vdupq_n_s32(0);
    nk_b128_vec_t a_vec, b_vec;

nk_sqeuclidean_e2m1_neonsdot_cycle:
    if (n < 32) {
        nk_partial_load_b4x32_neon_(a, &a_vec, n);
        nk_partial_load_b4x32_neon_(b, &b_vec, n);
        n = 0;
    }
    else {
        nk_load_b128_neon_(a, &a_vec);
        nk_load_b128_neon_(b, &b_vec);
        a += 16, b += 16, n -= 32;
    }
    int8x16_t a_low_i8x16, a_high_i8x16, b_low_i8x16, b_high_i8x16;
    nk_e2m1x32_to_i8x16x2_neon_(a_vec.u8x16, &a_low_i8x16, &a_high_i8x16);
    nk_e2m1x32_to_i8x16x2_neon_(b_vec.u8x16, &b_low_i8x16, &b_high_i8x16);
    int8x16_t const low_i8x16 = vsubq_s8(a_low_i8x16, b_low_i8x16);
    int8x16_t const high_i8x16 = vsubq_s8(a_high_i8x16, b_high_i8x16);
    sum_i32x4 = vdotq_s32(sum_i32x4, low_i8x16, low_i8x16);
    sum_i32x4 = vdotq_s32(sum_i32x4, high_i8x16, high_i8x16);
    if (n) goto nk_sqeuclidean_e2m1_neonsdot_cycle;

    // Doubled operands make every squared difference 4× too large
    *result = (nk_f32_t)(nk_u32_t)vaddvq_s32(sum_i32x4) * 0.25f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_i8_neonsdot(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_i8_neonsdot_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_i8_neonsdot(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq_u32;
    nk_squared_distance_i8_neonsdot_(a, b, n, &distance_sq_u32);
    *result = vget_lane_f32(vsqrt_f32(vdup_n_f32((nk_f32_t)distance_sq_u32)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_i8_neonsdot(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    // Variant 1.
    // If the 128-bit `vdot_s32` intrinsic is unavailable, we can use the 64-bit `vdot_s32`.
    //
    //  int32x4_t ab_vec = vdupq_n_s32(0);
    //  int32x4_t a2_vec = vdupq_n_s32(0);
    //  int32x4_t b2_vec = vdupq_n_s32(0);
    //  for (nk_size_t i = 0; i != n; i += 8) {
    //      int16x8_t a_vec = vmovl_s8(vld1_s8(a + i));
    //      int16x8_t b_vec = vmovl_s8(vld1_s8(b + i));
    //      int16x8_t ab_part_vec = vmulq_s16(a_vec, b_vec);
    //      int16x8_t a2_part_vec = vmulq_s16(a_vec, a_vec);
    //      int16x8_t b2_part_vec = vmulq_s16(b_vec, b_vec);
    //      ab_vec = vaddq_s32(ab_vec, vaddq_s32(vmovl_s16(vget_high_s16(ab_part_vec)), //
    //                                           vmovl_s16(vget_low_s16(ab_part_vec))));
    //      a2_vec = vaddq_s32(a2_vec, vaddq_s32(vmovl_s16(vget_high_s16(a2_part_vec)), //
    //                                           vmovl_s16(vget_low_s16(a2_part_vec))));
    //      b2_vec = vaddq_s32(b2_vec, vaddq_s32(vmovl_s16(vget_high_s16(b2_part_vec)), //
    //                                           vmovl_s16(vget_low_s16(b2_part_vec))));
    //  }
    //
    // Variant 2.
    // With the 128-bit `vdotq_s32` intrinsic, we can use the following code:
    //
    //  for (; i + 16 <= n; i += 16) {
    //      int8x16_t a_vec = vld1q_s8(a + i);
    //      int8x16_t b_vec = vld1q_s8(b + i);
    //      ab_vec = vdotq_s32(ab_vec, a_vec, b_vec);
    //      a2_vec = vdotq_s32(a2_vec, a_vec, a_vec);
    //      b2_vec = vdotq_s32(b2_vec, b_vec, b_vec);
    //  }
    //
    // Variant 3.
    // To use MMLA instructions, we need to reorganize the contents of the vectors.
    // On input we have `a_vec` and `b_vec`:
    //
    //   a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]
    //   b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    //
    // We will be multiplying matrices of size 2x8 and 8x2. So we need to perform a few shuffles:
    //
    //   X =
    //      a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
    //      b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    //   Y =
    //      a[0], b[0],
    //      a[1], b[1],
    //      a[2], b[2],
    //      a[3], b[3],
    //      a[4], b[4],
    //      a[5], b[5],
    //      a[6], b[6],
    //      a[7], b[7]
    //
    //   V =
    //      a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15],
    //      b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    //   W =
    //      a[8],   b[8],
    //      a[9],   b[9],
    //      a[10],  b[10],
    //      a[11],  b[11],
    //      a[12],  b[12],
    //      a[13],  b[13],
    //      a[14],  b[14],
    //      a[15],  b[15]
    //
    // Performing matrix multiplications we can aggregate into a matrix `products_low_vec` and `products_high_vec`:
    //
    //      X * X, X * Y                V * W, V * V
    //      Y * X, Y * Y                W * W, W * V
    //
    // Of those values we need only 3/4, as the (X * Y) and (Y * X) are the same.
    //
    //      int32x4_t products_low_vec = vdupq_n_s32(0), products_high_vec = vdupq_n_s32(0);
    //      int8x16_t a_low_b_low_vec, a_high_b_high_vec;
    //      for (; i + 16 <= n; i += 16) {
    //          int8x16_t a_vec = vld1q_s8(a + i);
    //          int8x16_t b_vec = vld1q_s8(b + i);
    //          int8x16x2_t y_w_vecs = vzipq_s8(a_vec, b_vec);
    //          int8x16_t x_vec = vcombine_s8(vget_low_s8(a_vec), vget_low_s8(b_vec));
    //          int8x16_t v_vec = vcombine_s8(vget_high_s8(a_vec), vget_high_s8(b_vec));
    //          products_low_vec = vmmlaq_s32(products_low_vec, x_vec, y_w_vecs.val[0]);
    //          products_high_vec = vmmlaq_s32(products_high_vec, v_vec, y_w_vecs.val[1]);
    //      }
    //      int32x4_t products_vec = vaddq_s32(products_high_vec, products_low_vec);
    //      nk_i32_t a2 = products_vec[0];
    //      nk_i32_t ab = products_vec[1];
    //      nk_i32_t b2 = products_vec[3];
    //
    // That solution is elegant, but it requires the additional `+i8mm` extension and is currently slower,
    // at least on AWS Graviton 3.
    int32x4_t dot_product_i32x4 = vdupq_n_s32(0);
    int32x4_t a_norm_sq_i32x4 = vdupq_n_s32(0);
    int32x4_t b_norm_sq_i32x4 = vdupq_n_s32(0);
    int8x16_t a_i8x16, b_i8x16;

nk_angular_i8_neonsdot_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a, &a_vec, n);
        nk_partial_load_b8x16_neon_(b, &b_vec, n);
        a_i8x16 = a_vec.i8x16;
        b_i8x16 = b_vec.i8x16;
        n = 0;
    }
    else {
        a_i8x16 = vld1q_s8(a);
        b_i8x16 = vld1q_s8(b);
        a += 16, b += 16, n -= 16;
    }

    dot_product_i32x4 = vdotq_s32(dot_product_i32x4, a_i8x16, b_i8x16);
    a_norm_sq_i32x4 = vdotq_s32(a_norm_sq_i32x4, a_i8x16, a_i8x16);
    b_norm_sq_i32x4 = vdotq_s32(b_norm_sq_i32x4, b_i8x16, b_i8x16);

    if (n) goto nk_angular_i8_neonsdot_cycle;

    nk_i32_t dot_product_i32 = vaddvq_s32(dot_product_i32x4);
    nk_u32_t a_norm_sq_u32 = (nk_u32_t)vaddvq_s32(a_norm_sq_i32x4);
    nk_u32_t b_norm_sq_u32 = (nk_u32_t)vaddvq_s32(b_norm_sq_i32x4);

    *result = nk_angular_normalize_f32_neon_((nk_f32_t)dot_product_i32, (nk_f32_t)a_norm_sq_u32,
                                             (nk_f32_t)b_norm_sq_u32);
    return nk_success_k;
}

/** Sums the squared differences of @p n U8 pairs. */
NUMKONG_INLINE void nk_squared_distance_u8_neonsdot_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n,
                                                     nk_u32_t *result) {
    uint32x4_t distance_sq_u32x4 = vdupq_n_u32(0);
    uint8x16_t a_u8x16, b_u8x16;

nk_sqeuclidean_u8_neonsdot_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a, &a_vec, n);
        nk_partial_load_b8x16_neon_(b, &b_vec, n);
        a_u8x16 = a_vec.u8x16;
        b_u8x16 = b_vec.u8x16;
        n = 0;
    }
    else {
        a_u8x16 = vld1q_u8(a);
        b_u8x16 = vld1q_u8(b);
        a += 16, b += 16, n -= 16;
    }

    uint8x16_t diff_u8x16 = vabdq_u8(a_u8x16, b_u8x16);
    distance_sq_u32x4 = vdotq_u32(distance_sq_u32x4, diff_u8x16, diff_u8x16);

    if (n) goto nk_sqeuclidean_u8_neonsdot_cycle;

    nk_u32_t distance_sq_u32 = vaddvq_u32(distance_sq_u32x4);
    *result = distance_sq_u32;
}

NUMKONG_API nk_status_t nk_sqeuclidean_u8_neonsdot(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_u8_neonsdot_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_u8_neonsdot(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t d2;
    nk_squared_distance_u8_neonsdot_(a, b, n, &d2);
    *result = vget_lane_f32(vsqrt_f32(vdup_n_f32((nk_f32_t)d2)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_u8_neonsdot(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    uint32x4_t ab_vec = vdupq_n_u32(0);
    uint32x4_t a2_vec = vdupq_n_u32(0);
    uint32x4_t b2_vec = vdupq_n_u32(0);
    uint8x16_t a_u8x16, b_u8x16;

nk_angular_u8_neonsdot_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a, &a_vec, n);
        nk_partial_load_b8x16_neon_(b, &b_vec, n);
        a_u8x16 = a_vec.u8x16;
        b_u8x16 = b_vec.u8x16;
        n = 0;
    }
    else {
        a_u8x16 = vld1q_u8(a);
        b_u8x16 = vld1q_u8(b);
        a += 16, b += 16, n -= 16;
    }

    ab_vec = vdotq_u32(ab_vec, a_u8x16, b_u8x16);
    a2_vec = vdotq_u32(a2_vec, a_u8x16, a_u8x16);
    b2_vec = vdotq_u32(b2_vec, b_u8x16, b_u8x16);

    if (n) goto nk_angular_u8_neonsdot_cycle;

    nk_u32_t ab = vaddvq_u32(ab_vec);
    nk_u32_t a2 = vaddvq_u32(a2_vec);
    nk_u32_t b2 = vaddvq_u32(b2_vec);

    *result = nk_angular_normalize_f32_neon_((nk_f32_t)ab, (nk_f32_t)a2, (nk_f32_t)b2);
    return nk_success_k;
}

/** Sums the squared differences of @p n I4 pairs. */
NUMKONG_INLINE void nk_squared_distance_i4_neonsdot_(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n,
                                                     nk_u32_t *result) {
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    uint32x4_t d2_u32x4 = vdupq_n_u32(0);
    uint8x16_t a_u8x16, b_u8x16;

nk_sqeuclidean_i4_neonsdot_cycle:
    if (n_bytes < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a, &a_vec, n_bytes);
        nk_partial_load_b8x16_neon_(b, &b_vec, n_bytes);
        a_u8x16 = a_vec.u8x16;
        b_u8x16 = b_vec.u8x16;
        n_bytes = 0;
    }
    else {
        a_u8x16 = vld1q_u8((nk_u8_t const *)a);
        b_u8x16 = vld1q_u8((nk_u8_t const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    // Sign-extend low nibbles, compute |a-b|, reinterpret as unsigned for UDOT squaring
    int8x16_t a_low_i8x16 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(a_u8x16), 4), 4);
    int8x16_t b_low_i8x16 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(b_u8x16), 4), 4);
    int8x16_t a_high_i8x16 = vshrq_n_s8(vreinterpretq_s8_u8(a_u8x16), 4);
    int8x16_t b_high_i8x16 = vshrq_n_s8(vreinterpretq_s8_u8(b_u8x16), 4);

    uint8x16_t diff_low_u8x16 = vreinterpretq_u8_s8(vabdq_s8(a_low_i8x16, b_low_i8x16));
    uint8x16_t diff_high_u8x16 = vreinterpretq_u8_s8(vabdq_s8(a_high_i8x16, b_high_i8x16));
    d2_u32x4 = vdotq_u32(d2_u32x4, diff_low_u8x16, diff_low_u8x16);
    d2_u32x4 = vdotq_u32(d2_u32x4, diff_high_u8x16, diff_high_u8x16);

    if (n_bytes) goto nk_sqeuclidean_i4_neonsdot_cycle;

    *result = vaddvq_u32(d2_u32x4);
}

NUMKONG_API nk_status_t nk_sqeuclidean_i4_neonsdot(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n,
                                                   nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_i4_neonsdot_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_i4_neonsdot(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_f32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t d2;
    nk_squared_distance_i4_neonsdot_(a, b, n, &d2);
    *result = vget_lane_f32(vsqrt_f32(vdup_n_f32((nk_f32_t)d2)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_i4_neonsdot(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    int32x4_t ab_i32x4 = vdupq_n_s32(0);
    int32x4_t a2_i32x4 = vdupq_n_s32(0);
    int32x4_t b2_i32x4 = vdupq_n_s32(0);
    uint8x16_t a_u8x16, b_u8x16;

nk_angular_i4_neonsdot_cycle:
    if (n_bytes < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a, &a_vec, n_bytes);
        nk_partial_load_b8x16_neon_(b, &b_vec, n_bytes);
        a_u8x16 = a_vec.u8x16;
        b_u8x16 = b_vec.u8x16;
        n_bytes = 0;
    }
    else {
        a_u8x16 = vld1q_u8((nk_u8_t const *)a);
        b_u8x16 = vld1q_u8((nk_u8_t const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    int8x16_t a_low_i8x16 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(a_u8x16), 4), 4);
    int8x16_t b_low_i8x16 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(b_u8x16), 4), 4);
    int8x16_t a_high_i8x16 = vshrq_n_s8(vreinterpretq_s8_u8(a_u8x16), 4);
    int8x16_t b_high_i8x16 = vshrq_n_s8(vreinterpretq_s8_u8(b_u8x16), 4);

    ab_i32x4 = vdotq_s32(ab_i32x4, a_low_i8x16, b_low_i8x16);
    ab_i32x4 = vdotq_s32(ab_i32x4, a_high_i8x16, b_high_i8x16);
    a2_i32x4 = vdotq_s32(a2_i32x4, a_low_i8x16, a_low_i8x16);
    a2_i32x4 = vdotq_s32(a2_i32x4, a_high_i8x16, a_high_i8x16);
    b2_i32x4 = vdotq_s32(b2_i32x4, b_low_i8x16, b_low_i8x16);
    b2_i32x4 = vdotq_s32(b2_i32x4, b_high_i8x16, b_high_i8x16);

    if (n_bytes) goto nk_angular_i4_neonsdot_cycle;

    *result = nk_angular_normalize_f32_neon_((nk_f32_t)vaddvq_s32(ab_i32x4), (nk_f32_t)vaddvq_s32(a2_i32x4),
                                             (nk_f32_t)vaddvq_s32(b2_i32x4));

    return nk_success_k;
}

/** Sums the squared differences of @p n U4 pairs. */
NUMKONG_INLINE void nk_squared_distance_u4_neonsdot_(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n,
                                                     nk_u32_t *result) {
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    uint8x16_t const nibble_mask_u8x16 = vdupq_n_u8(0x0F);
    uint32x4_t d2_u32x4 = vdupq_n_u32(0);
    uint8x16_t a_u8x16, b_u8x16;

nk_sqeuclidean_u4_neonsdot_cycle:
    if (n_bytes < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a, &a_vec, n_bytes);
        nk_partial_load_b8x16_neon_(b, &b_vec, n_bytes);
        a_u8x16 = a_vec.u8x16;
        b_u8x16 = b_vec.u8x16;
        n_bytes = 0;
    }
    else {
        a_u8x16 = vld1q_u8((nk_u8_t const *)a);
        b_u8x16 = vld1q_u8((nk_u8_t const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    uint8x16_t a_low_u8x16 = vandq_u8(a_u8x16, nibble_mask_u8x16);
    uint8x16_t a_high_u8x16 = vshrq_n_u8(a_u8x16, 4);
    uint8x16_t b_low_u8x16 = vandq_u8(b_u8x16, nibble_mask_u8x16);
    uint8x16_t b_high_u8x16 = vshrq_n_u8(b_u8x16, 4);

    uint8x16_t diff_low_u8x16 = vabdq_u8(a_low_u8x16, b_low_u8x16);
    uint8x16_t diff_high_u8x16 = vabdq_u8(a_high_u8x16, b_high_u8x16);
    d2_u32x4 = vdotq_u32(d2_u32x4, diff_low_u8x16, diff_low_u8x16);
    d2_u32x4 = vdotq_u32(d2_u32x4, diff_high_u8x16, diff_high_u8x16);

    if (n_bytes) goto nk_sqeuclidean_u4_neonsdot_cycle;

    *result = vaddvq_u32(d2_u32x4);
}

NUMKONG_API nk_status_t nk_sqeuclidean_u4_neonsdot(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n,
                                                   nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_u4_neonsdot_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_u4_neonsdot(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_f32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t d2;
    nk_squared_distance_u4_neonsdot_(a, b, n, &d2);
    *result = vget_lane_f32(vsqrt_f32(vdup_n_f32((nk_f32_t)d2)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_u4_neonsdot(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    uint8x16_t const nibble_mask_u8x16 = vdupq_n_u8(0x0F);
    uint32x4_t ab_u32x4 = vdupq_n_u32(0);
    uint32x4_t a2_u32x4 = vdupq_n_u32(0);
    uint32x4_t b2_u32x4 = vdupq_n_u32(0);
    uint8x16_t a_u8x16, b_u8x16;

nk_angular_u4_neonsdot_cycle:
    if (n_bytes < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a, &a_vec, n_bytes);
        nk_partial_load_b8x16_neon_(b, &b_vec, n_bytes);
        a_u8x16 = a_vec.u8x16;
        b_u8x16 = b_vec.u8x16;
        n_bytes = 0;
    }
    else {
        a_u8x16 = vld1q_u8((nk_u8_t const *)a);
        b_u8x16 = vld1q_u8((nk_u8_t const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    uint8x16_t a_low_u8x16 = vandq_u8(a_u8x16, nibble_mask_u8x16);
    uint8x16_t a_high_u8x16 = vshrq_n_u8(a_u8x16, 4);
    uint8x16_t b_low_u8x16 = vandq_u8(b_u8x16, nibble_mask_u8x16);
    uint8x16_t b_high_u8x16 = vshrq_n_u8(b_u8x16, 4);

    ab_u32x4 = vdotq_u32(ab_u32x4, a_low_u8x16, b_low_u8x16);
    ab_u32x4 = vdotq_u32(ab_u32x4, a_high_u8x16, b_high_u8x16);
    a2_u32x4 = vdotq_u32(a2_u32x4, a_low_u8x16, a_low_u8x16);
    a2_u32x4 = vdotq_u32(a2_u32x4, a_high_u8x16, a_high_u8x16);
    b2_u32x4 = vdotq_u32(b2_u32x4, b_low_u8x16, b_low_u8x16);
    b2_u32x4 = vdotq_u32(b2_u32x4, b_high_u8x16, b_high_u8x16);

    if (n_bytes) goto nk_angular_u4_neonsdot_cycle;

    *result = nk_angular_normalize_f32_neon_((nk_f32_t)vaddvq_u32(ab_u32x4), (nk_f32_t)vaddvq_u32(a2_u32x4),
                                             (nk_f32_t)vaddvq_u32(b2_u32x4));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

/** One pass over two NVFP4 rows: their dot in every lane of @p dots_vec, the first's squared norm
 *  in @p a_norm and the second's in every lane of @p b_norms_vec, each times its tensor scales. */
NUMKONG_INLINE void nk_dot_nvfp4_with_norms_neonsdot_(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                      nk_b128_vec_t *dots_vec, nk_f32_t *a_norm,
                                                      nk_b128_vec_t *b_norms_vec) {
    nk_dot_nvfp4x128_state_neon_t dot_state, a_state, b_state;
    nk_dot_nvfp4x128_operand_neon_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_nvfp4x128_init_neon(&dot_state), nk_dot_nvfp4x128_init_neon(&a_state), nk_dot_nvfp4x128_init_neon(&b_state);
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
        nk_dot_nvfp4x128_update_neonsdot(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_neonsdot(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_neonsdot(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_neon(&dot_state, &a_state, &b_state, &dot_state, n, &sums_vec);
    nk_f32_t const dot = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    nk_f32_t const b_norm = nk_f32_tensor_scaled_serial_(sums_vec.f32s[2], b->tensor_scale, b->tensor_scale);
    *a_norm = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], a->tensor_scale, a->tensor_scale);
    dots_vec->f32s[0] = dots_vec->f32s[1] = dots_vec->f32s[2] = dots_vec->f32s[3] = dot;
    b_norms_vec->f32s[0] = b_norms_vec->f32s[1] = b_norms_vec->f32s[2] = b_norms_vec->f32s[3] = b_norm;
}

/** The squared differences of two NVFP4 rows, subtracting before squaring, in @p squares. Returns
 *  zero when their tensor scales leave the folding window of @c nk_nvfp4_difference_factors_. */
NUMKONG_INLINE int nk_nvfp4_squared_differences_neonsdot_(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b,
                                                          nk_size_t n, nk_f32_t *squares) {
    nk_f32_t a_factor, b_factor;
    nk_nvfp4_difference_t const mode = nk_nvfp4_difference_factors_(a->tensor_scale, b->tensor_scale, &a_factor,
                                                                    &b_factor);
    if (mode == nk_nvfp4_difference_three_dot_k) return 0;
    nk_dot_nvfp4x128_operand_neon_t a_operand, b_operand;
    float32x4_t squares_f32x4 = vdupq_n_f32(0);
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
        nk_dot_nvfp4x128_differences_update_neonsdot(&squares_f32x4, a_operand, b_operand, a_factor, b_factor);
    }
    // Elements held at 2⁻⁷ of their values square to 2⁻¹⁴ of theirs
    nk_f32_t const sum = vaddvq_f32(squares_f32x4) * 16384.0f;
    *squares = mode == nk_nvfp4_difference_equal_k ? nk_f32_tensor_scaled_serial_(sum, a->tensor_scale, a->tensor_scale)
                                                   : sum;
    return mode;
}

#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_angular_nvfp4_neonsdot(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                  nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_b128_vec_t dots_vec, b_norms_vec, results_vec;
    nk_f32_t a_norm;
    nk_dot_nvfp4_with_norms_neonsdot_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_angular_through_f32_from_dot_neon_(&dots_vec, a_norm, &b_norms_vec, &results_vec);
    *result = results_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_nvfp4_neonsdot(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    // Three exact-block dots answer when certified; near-equal rows subtract first instead
    nk_b128_vec_t dots_vec, b_norms_vec;
    nk_f32_t a_norm;
    nk_dot_nvfp4_with_norms_neonsdot_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_f32_t const norms = a_norm + b_norms_vec.f32s[0];
    nk_f32_t squares = norms - 2 * dots_vec.f32s[0];
    if (!nk_nvfp4_three_dot_certified_(squares, norms, n)) nk_nvfp4_squared_differences_neonsdot_(a, b, n, &squares);
    squares = squares < 0 ? 0 : squares;
    *result = vget_lane_f32(vsqrt_f32(vdup_n_f32(squares)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_nvfp4_neonsdot(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    // Three exact-block dots answer when certified; near-equal rows subtract first instead
    nk_b128_vec_t dots_vec, b_norms_vec;
    nk_f32_t a_norm;
    nk_dot_nvfp4_with_norms_neonsdot_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_f32_t const norms = a_norm + b_norms_vec.f32s[0];
    nk_f32_t squares = norms - 2 * dots_vec.f32s[0];
    if (!nk_nvfp4_three_dot_certified_(squares, norms, n)) nk_nvfp4_squared_differences_neonsdot_(a, b, n, &squares);
    squares = squares < 0 ? 0 : squares;
    *result = squares;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

/** @copydoc nk_dot_mxfp4_with_norms_neon_ */
NUMKONG_INLINE void nk_dot_mxfp4_with_norms_neonsdot_(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                      nk_dot_ue8m0_state_neon_t *dot_state,
                                                      nk_dot_ue8m0_state_neon_t *a_state,
                                                      nk_dot_ue8m0_state_neon_t *b_state) {
    nk_dot_ue8m0_i8x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(dot_state), nk_dot_ue8m0_init_neon(a_state), nk_dot_ue8m0_init_neon(b_state);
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
        nk_dot_ue8m0_i8x128_update_neonsdot(dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_i8x128_update_neonsdot(a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_i8x128_update_neonsdot(b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_dot_mxfp4_with_norms_neon_ */
NUMKONG_INLINE void nk_dot_mxfp6e2m3_with_norms_neonsdot_(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                          nk_size_t n, nk_dot_ue8m0_state_neon_t *dot_state,
                                                          nk_dot_ue8m0_state_neon_t *a_state,
                                                          nk_dot_ue8m0_state_neon_t *b_state) {
    nk_dot_ue8m0_i8x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(dot_state), nk_dot_ue8m0_init_neon(a_state), nk_dot_ue8m0_init_neon(b_state);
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
        nk_dot_ue8m0_i8x128_update_neonsdot(dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_i8x128_update_neonsdot(a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_i8x128_update_neonsdot(b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
}

#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_angular_mxfp4_neonsdot(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                  nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_neon_t dot_state, a_state, b_state;
    nk_dot_mxfp4_with_norms_neonsdot_(a, b, n, &dot_state, &a_state, &b_state);
    *result = nk_angular_from_wide_f32_neon_(&dot_state, &a_state, &b_state, n, -2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp4_neonsdot(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_mxfp4_squared_differences_neon_(a, b, n, &state);
    *result = nk_euclidean_from_wide_differences_neon_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp4_neonsdot(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_mxfp4_squared_differences_neon_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_differences_neon_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp6e2m3_neonsdot(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                      nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_neon_t dot_state, a_state, b_state;
    nk_dot_mxfp6e2m3_with_norms_neonsdot_(a, b, n, &dot_state, &a_state, &b_state);
    *result = nk_angular_from_wide_f32_neon_(&dot_state, &a_state, &b_state, n, -6);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp6e2m3_neonsdot(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                        nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_mxfp6e2m3_squared_differences_neon_(a, b, n, &state);
    *result = nk_euclidean_from_wide_differences_neon_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp6e2m3_neonsdot(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                          nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_mxfp6e2m3_squared_differences_neon_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_differences_neon_(&state, n);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

#endif // NUMKONG_TARGET_NEONSDOT

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONSDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIAL_NEONSDOT_H
