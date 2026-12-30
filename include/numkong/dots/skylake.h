/**
 *  @file include/numkong/dots/skylake.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SIMD-accelerated Batched Dot Products for Skylake.
 *
 *  @sa c/numkong/dots.h
 *
 *  @section skylake_dots_instructions Relevant Instructions
 *
 *  @verbatim
 *  Intrinsic        Instruction                  SKL        ICL        Genoa
 *  _mm512_fmadd_ps  VFMADD132PS (ZMM, ZMM, ZMM)  4cy @ p05  4cy @ p05  4cy @ p01
 *  _mm512_fmadd_pd  VFMADD132PD (ZMM, ZMM, ZMM)  4cy @ p05  4cy @ p05  4cy @ p01
 *  _mm512_cvtph_ps  VCVTPH2PS (ZMM, YMM)         5cy @ p05  5cy @ p05  5cy @ p01
 *  _mm512_loadu_ps  VMOVUPS (ZMM, M512)          7cy @ p23  7cy @ p23  7cy @ p23
 *  @endverbatim
 *
 *  GEMM micro-kernels tile the K dimension to maximize FMA throughput. Skylake-X server chips with
 *  dual FMA units achieve 0.5cy throughput, enabling 32 FLOPs/cycle for f32 or 16 FLOPs/cycle for
 *  f64. FP8 types, E4M3 and E5M2, convert to f32 first, costing ~5cy of extra latency each.
 */
#ifndef NUMKONG_DOTS_SKYLAKE_H
#define NUMKONG_DOTS_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/dot/skylake.h"    // `nk_dot_state_nvfp4x128_skylake_t`
#include "numkong/cast/skylake.h"   // `nk_partial_load_b32x16_skylake_`
#include "numkong/reduce/skylake.h" // `nk_reduce_moments_chunked_f32_skylake_`
#include "numkong/dots/serial.h"    // `nk_define_dots_pack_`
#include "numkong/dots/haswell.h"   // `nk_dots_zero_row_spans_haswell_`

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

#pragma region Norms

NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f64_skylake_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f64_skylake_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f32_skylake_(nk_f32_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_reduce_moments_chunked_f32_skylake_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_f16_skylake_(nk_f16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f16_skylake_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_bf16_skylake_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_bf16_skylake_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e4m3_skylake_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e4m3_skylake_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e5m2_skylake_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e5m2_skylake_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m3_skylake_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e2m3_skylake_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m1_skylake_(nk_e2m1x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_unused_(stride);
    // Quadrupled squares of the doubled magnitudes, indexed by the nibble without its sign bit.
    __m512i squares_lut_u8x64 = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 4, 9, 16, 36, 64, (char)144, //
                                                                     0, 1, 4, 9, 16, 36, 64, (char)144));
    __m512i mask_0f_u8x64 = _mm512_set1_epi8(0x0F);
    __m512i zero_u8x64 = _mm512_setzero_si512();
    __m512i squares_u64x8 = zero_u8x64;
    nk_size_t bytes = nk_size_divide_round_up_(count, 2);
    unsigned char const *ptr = (unsigned char const *)data;
    while (bytes > 0) {
        __m512i raw_u8x64;
        nk_size_t chunk;
        if (bytes < 64) {
            __mmask64 tail_m64 = (__mmask64)_bzhi_u64(~0ull, (unsigned int)bytes);
            raw_u8x64 = _mm512_maskz_loadu_epi8(tail_m64, ptr);
            chunk = bytes;
        }
        else {
            raw_u8x64 = _mm512_loadu_si512(ptr);
            chunk = 64;
        }
        __m512i low_u8x64 = _mm512_and_si512(raw_u8x64, mask_0f_u8x64);
        __m512i high_u8x64 = _mm512_and_si512(_mm512_srli_epi16(raw_u8x64, 4), mask_0f_u8x64);
        // An odd count leaves the last high nibble outside the row.
        if ((count & 1) && chunk == bytes) high_u8x64 = _mm512_maskz_mov_epi8(~(1ull << (chunk - 1)), high_u8x64);
        squares_u64x8 = _mm512_add_epi64(
            squares_u64x8, _mm512_sad_epu8(_mm512_shuffle_epi8(squares_lut_u8x64, low_u8x64), zero_u8x64));
        squares_u64x8 = _mm512_add_epi64(
            squares_u64x8, _mm512_sad_epu8(_mm512_shuffle_epi8(squares_lut_u8x64, high_u8x64), zero_u8x64));
        ptr += chunk, bytes -= chunk;
    }
    return (nk_f32_t)nk_reduce_add_u64x8_skylake_(squares_u64x8) * 0.25f;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e3m2_skylake_(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e3m2_skylake_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i8_skylake_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i8_skylake_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u8_skylake_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u8_skylake_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i4_skylake_(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i4_skylake_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u4_skylake_(nk_u4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u4_skylake_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sum_u1_skylake_(nk_u1x8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u1_skylake_(data, count, &sum, &sumsq);
    return (nk_u32_t)sum;
}

NUMKONG_INLINE void nk_dots_moments_i4_skylake_(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride, nk_i32_t *sum,
                                                nk_u32_t *norm) {
    nk_i64_t row_sum;
    nk_u64_t row_sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i4_skylake_(data, count, &row_sum, &row_sumsq);
    *sum = (nk_i32_t)row_sum, *norm = (nk_u32_t)row_sumsq;
}

#pragma endregion Norms

#pragma region Transposed Packs and Gradients

/**
 *  @brief C += A · B over a dB tile of @p rows columns of B, up to 12, by @p depth_live values of
 *      depth, up to 32: 12 × 2 zmm accumulators, one broadcast of dC and two widened loads of A.
 *
 *  Operands as in @c nk_dots_gradients_tile_6x16_bf16_haswell_.
 */
NUMKONG_INLINE void nk_dots_gradients_tile_12x32_bf16_skylake_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                               nk_bf16_t const *a, nk_size_t a_stride,
                                                               nk_size_t reduction, nk_f32_t *b_gradient,
                                                               nk_size_t b_gradient_stride, nk_size_t rows,
                                                               nk_size_t depth_live, nk_size_t reduction_first) {
    __mmask16 const low_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(depth_live < 16 ? depth_live : 16));
    __mmask16 const high_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(depth_live > 16 ? depth_live - 16 : 0));
    // An empty upper mask points at the row's start, so no address forms past a short row
    nk_size_t const high_offset = depth_live > 16 ? 16 : 0;
    __m512 c0_low_f32x16 = _mm512_setzero_ps(), c0_high_f32x16 = _mm512_setzero_ps();
    __m512 c1_low_f32x16 = _mm512_setzero_ps(), c1_high_f32x16 = _mm512_setzero_ps();
    __m512 c2_low_f32x16 = _mm512_setzero_ps(), c2_high_f32x16 = _mm512_setzero_ps();
    __m512 c3_low_f32x16 = _mm512_setzero_ps(), c3_high_f32x16 = _mm512_setzero_ps();
    __m512 c4_low_f32x16 = _mm512_setzero_ps(), c4_high_f32x16 = _mm512_setzero_ps();
    __m512 c5_low_f32x16 = _mm512_setzero_ps(), c5_high_f32x16 = _mm512_setzero_ps();
    __m512 c6_low_f32x16 = _mm512_setzero_ps(), c6_high_f32x16 = _mm512_setzero_ps();
    __m512 c7_low_f32x16 = _mm512_setzero_ps(), c7_high_f32x16 = _mm512_setzero_ps();
    __m512 c8_low_f32x16 = _mm512_setzero_ps(), c8_high_f32x16 = _mm512_setzero_ps();
    __m512 c9_low_f32x16 = _mm512_setzero_ps(), c9_high_f32x16 = _mm512_setzero_ps();
    __m512 c10_low_f32x16 = _mm512_setzero_ps(), c10_high_f32x16 = _mm512_setzero_ps();
    __m512 c11_low_f32x16 = _mm512_setzero_ps(), c11_high_f32x16 = _mm512_setzero_ps();
    if (reduction_first) {
        c0_low_f32x16 = depth_live == 32 ? _mm512_loadu_ps(b_gradient) : _mm512_maskz_loadu_ps(low_m16, b_gradient),
        c0_high_f32x16 = depth_live == 32 ? _mm512_loadu_ps(b_gradient + 16)
                                          : _mm512_maskz_loadu_ps(high_m16, b_gradient + high_offset);
        if (rows > 1)
            c1_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride))
                                : _mm512_maskz_loadu_ps(low_m16,
                                                        (nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride)),
            c1_high_f32x16 = depth_live == 32
                                 ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + 16)
                                 : _mm512_maskz_loadu_ps(
                                       high_m16,
                                       (nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + high_offset);
        if (rows > 2)
            c2_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride)),
            c2_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + high_offset);
        if (rows > 3)
            c3_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride)),
            c3_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + high_offset);
        if (rows > 4)
            c4_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride)),
            c4_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + high_offset);
        if (rows > 5)
            c5_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride)),
            c5_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + high_offset);
        if (rows > 6)
            c6_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride)),
            c6_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride) + high_offset);
        if (rows > 7)
            c7_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride)),
            c7_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride) + high_offset);
        if (rows > 8)
            c8_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride)),
            c8_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride) + high_offset);
        if (rows > 9)
            c9_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride)),
            c9_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride) + high_offset);
        if (rows > 10)
            c10_low_f32x16 = depth_live == 32
                                 ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride))
                                 : _mm512_maskz_loadu_ps(
                                       low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride)),
            c10_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride) + high_offset);
        if (rows > 11)
            c11_low_f32x16 = depth_live == 32
                                 ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride))
                                 : _mm512_maskz_loadu_ps(
                                       low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride)),
            c11_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride) + high_offset);
    }
    for (nk_size_t step = 0; step < reduction; step++) {
        nk_bf16_t const *a_step = (nk_bf16_t const *)nk_advance_bytes_const_(a, step * a_stride);
        nk_byte_t const *c_gradient_step = (nk_byte_t const *)c_gradient + step * c_gradient_stride;
        __m512i const a_bits_i16x32 = depth_live == 32
                                          ? _mm512_loadu_si512(a_step)
                                          : _mm512_maskz_loadu_epi16(
                                                (__mmask32)_bzhi_u32(0xFFFFFFFFu, (unsigned int)depth_live), a_step);
        __m512 const b_low_f32x16 = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(a_bits_i16x32)), 16));
        __m512 const b_high_f32x16 = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(a_bits_i16x32, 1)), 16));
        __m512 a_f32x16;
        a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step));
        c0_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c0_low_f32x16);
        c0_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c0_high_f32x16);
        if (rows > 1) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + sizeof(nk_f32_t)));
            c1_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c1_low_f32x16);
            c1_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c1_high_f32x16);
        }
        if (rows > 2) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 2 * sizeof(nk_f32_t)));
            c2_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c2_low_f32x16);
            c2_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c2_high_f32x16);
        }
        if (rows > 3) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 3 * sizeof(nk_f32_t)));
            c3_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c3_low_f32x16);
            c3_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c3_high_f32x16);
        }
        if (rows > 4) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 4 * sizeof(nk_f32_t)));
            c4_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c4_low_f32x16);
            c4_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c4_high_f32x16);
        }
        if (rows > 5) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 5 * sizeof(nk_f32_t)));
            c5_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c5_low_f32x16);
            c5_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c5_high_f32x16);
        }
        if (rows > 6) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 6 * sizeof(nk_f32_t)));
            c6_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c6_low_f32x16);
            c6_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c6_high_f32x16);
        }
        if (rows > 7) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 7 * sizeof(nk_f32_t)));
            c7_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c7_low_f32x16);
            c7_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c7_high_f32x16);
        }
        if (rows > 8) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 8 * sizeof(nk_f32_t)));
            c8_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c8_low_f32x16);
            c8_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c8_high_f32x16);
        }
        if (rows > 9) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 9 * sizeof(nk_f32_t)));
            c9_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c9_low_f32x16);
            c9_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c9_high_f32x16);
        }
        if (rows > 10) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 10 * sizeof(nk_f32_t)));
            c10_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c10_low_f32x16);
            c10_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c10_high_f32x16);
        }
        if (rows > 11) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 11 * sizeof(nk_f32_t)));
            c11_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c11_low_f32x16);
            c11_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c11_high_f32x16);
        }
    }
    if (depth_live == 32)
        _mm512_storeu_ps(b_gradient, c0_low_f32x16), _mm512_storeu_ps(b_gradient + 16, c0_high_f32x16);
    else
        _mm512_mask_storeu_ps(b_gradient, low_m16, c0_low_f32x16),
            _mm512_mask_storeu_ps(b_gradient + high_offset, high_m16, c0_high_f32x16);
    if (rows > 1) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride), c1_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + 16, c1_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride), low_m16, c1_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + high_offset,
                                      high_m16, c1_high_f32x16);
    }
    if (rows > 2) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride), c2_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + 16, c2_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride), low_m16,
                                  c2_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + high_offset,
                                      high_m16, c2_high_f32x16);
    }
    if (rows > 3) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride), c3_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + 16, c3_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride), low_m16,
                                  c3_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + high_offset,
                                      high_m16, c3_high_f32x16);
    }
    if (rows > 4) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride), c4_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + 16, c4_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride), low_m16,
                                  c4_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + high_offset,
                                      high_m16, c4_high_f32x16);
    }
    if (rows > 5) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride), c5_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + 16, c5_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride), low_m16,
                                  c5_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + high_offset,
                                      high_m16, c5_high_f32x16);
    }
    if (rows > 6) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride), c6_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride) + 16, c6_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride), low_m16,
                                  c6_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride) + high_offset,
                                      high_m16, c6_high_f32x16);
    }
    if (rows > 7) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride), c7_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride) + 16, c7_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride), low_m16,
                                  c7_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride) + high_offset,
                                      high_m16, c7_high_f32x16);
    }
    if (rows > 8) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride), c8_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride) + 16, c8_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride), low_m16,
                                  c8_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride) + high_offset,
                                      high_m16, c8_high_f32x16);
    }
    if (rows > 9) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride), c9_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride) + 16, c9_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride), low_m16,
                                  c9_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride) + high_offset,
                                      high_m16, c9_high_f32x16);
    }
    if (rows > 10) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride), c10_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride) + 16,
                                 c10_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride), low_m16,
                                  c10_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride) + high_offset,
                                      high_m16, c10_high_f32x16);
    }
    if (rows > 11) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride), c11_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride) + 16,
                                 c11_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride), low_m16,
                                  c11_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride) + high_offset,
                                      high_m16, c11_high_f32x16);
    }
}

/** The F16 twin of @c nk_dots_gradients_tile_12x32_bf16_skylake_, widening A with @c VCVTPH2PS. */
NUMKONG_INLINE void nk_dots_gradients_tile_12x32_f16_skylake_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                              nk_f16_t const *a, nk_size_t a_stride,
                                                              nk_size_t reduction, nk_f32_t *b_gradient,
                                                              nk_size_t b_gradient_stride, nk_size_t rows,
                                                              nk_size_t depth_live, nk_size_t reduction_first) {
    __mmask16 const low_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(depth_live < 16 ? depth_live : 16));
    __mmask16 const high_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(depth_live > 16 ? depth_live - 16 : 0));
    // An empty upper mask points at the row's start, so no address forms past a short row
    nk_size_t const high_offset = depth_live > 16 ? 16 : 0;
    __m512 c0_low_f32x16 = _mm512_setzero_ps(), c0_high_f32x16 = _mm512_setzero_ps();
    __m512 c1_low_f32x16 = _mm512_setzero_ps(), c1_high_f32x16 = _mm512_setzero_ps();
    __m512 c2_low_f32x16 = _mm512_setzero_ps(), c2_high_f32x16 = _mm512_setzero_ps();
    __m512 c3_low_f32x16 = _mm512_setzero_ps(), c3_high_f32x16 = _mm512_setzero_ps();
    __m512 c4_low_f32x16 = _mm512_setzero_ps(), c4_high_f32x16 = _mm512_setzero_ps();
    __m512 c5_low_f32x16 = _mm512_setzero_ps(), c5_high_f32x16 = _mm512_setzero_ps();
    __m512 c6_low_f32x16 = _mm512_setzero_ps(), c6_high_f32x16 = _mm512_setzero_ps();
    __m512 c7_low_f32x16 = _mm512_setzero_ps(), c7_high_f32x16 = _mm512_setzero_ps();
    __m512 c8_low_f32x16 = _mm512_setzero_ps(), c8_high_f32x16 = _mm512_setzero_ps();
    __m512 c9_low_f32x16 = _mm512_setzero_ps(), c9_high_f32x16 = _mm512_setzero_ps();
    __m512 c10_low_f32x16 = _mm512_setzero_ps(), c10_high_f32x16 = _mm512_setzero_ps();
    __m512 c11_low_f32x16 = _mm512_setzero_ps(), c11_high_f32x16 = _mm512_setzero_ps();
    if (reduction_first) {
        c0_low_f32x16 = depth_live == 32 ? _mm512_loadu_ps(b_gradient) : _mm512_maskz_loadu_ps(low_m16, b_gradient),
        c0_high_f32x16 = depth_live == 32 ? _mm512_loadu_ps(b_gradient + 16)
                                          : _mm512_maskz_loadu_ps(high_m16, b_gradient + high_offset);
        if (rows > 1)
            c1_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride))
                                : _mm512_maskz_loadu_ps(low_m16,
                                                        (nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride)),
            c1_high_f32x16 = depth_live == 32
                                 ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + 16)
                                 : _mm512_maskz_loadu_ps(
                                       high_m16,
                                       (nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + high_offset);
        if (rows > 2)
            c2_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride)),
            c2_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + high_offset);
        if (rows > 3)
            c3_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride)),
            c3_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + high_offset);
        if (rows > 4)
            c4_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride)),
            c4_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + high_offset);
        if (rows > 5)
            c5_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride)),
            c5_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + high_offset);
        if (rows > 6)
            c6_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride)),
            c6_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride) + high_offset);
        if (rows > 7)
            c7_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride)),
            c7_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride) + high_offset);
        if (rows > 8)
            c8_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride)),
            c8_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride) + high_offset);
        if (rows > 9)
            c9_low_f32x16 = depth_live == 32
                                ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride))
                                : _mm512_maskz_loadu_ps(
                                      low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride)),
            c9_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride) + high_offset);
        if (rows > 10)
            c10_low_f32x16 = depth_live == 32
                                 ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride))
                                 : _mm512_maskz_loadu_ps(
                                       low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride)),
            c10_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride) + high_offset);
        if (rows > 11)
            c11_low_f32x16 = depth_live == 32
                                 ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride))
                                 : _mm512_maskz_loadu_ps(
                                       low_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride)),
            c11_high_f32x16 =
                depth_live == 32
                    ? _mm512_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride) + 16)
                    : _mm512_maskz_loadu_ps(
                          high_m16, (nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride) + high_offset);
    }
    for (nk_size_t step = 0; step < reduction; step++) {
        nk_f16_t const *a_step = (nk_f16_t const *)nk_advance_bytes_const_(a, step * a_stride);
        nk_byte_t const *c_gradient_step = (nk_byte_t const *)c_gradient + step * c_gradient_stride;
        __m512i const a_bits_i16x32 = depth_live == 32
                                          ? _mm512_loadu_si512(a_step)
                                          : _mm512_maskz_loadu_epi16(
                                                (__mmask32)_bzhi_u32(0xFFFFFFFFu, (unsigned int)depth_live), a_step);
        __m512 const b_low_f32x16 = _mm512_cvtph_ps(_mm512_castsi512_si256(a_bits_i16x32));
        __m512 const b_high_f32x16 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(a_bits_i16x32, 1));
        __m512 a_f32x16;
        a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step));
        c0_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c0_low_f32x16);
        c0_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c0_high_f32x16);
        if (rows > 1) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + sizeof(nk_f32_t)));
            c1_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c1_low_f32x16);
            c1_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c1_high_f32x16);
        }
        if (rows > 2) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 2 * sizeof(nk_f32_t)));
            c2_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c2_low_f32x16);
            c2_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c2_high_f32x16);
        }
        if (rows > 3) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 3 * sizeof(nk_f32_t)));
            c3_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c3_low_f32x16);
            c3_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c3_high_f32x16);
        }
        if (rows > 4) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 4 * sizeof(nk_f32_t)));
            c4_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c4_low_f32x16);
            c4_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c4_high_f32x16);
        }
        if (rows > 5) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 5 * sizeof(nk_f32_t)));
            c5_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c5_low_f32x16);
            c5_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c5_high_f32x16);
        }
        if (rows > 6) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 6 * sizeof(nk_f32_t)));
            c6_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c6_low_f32x16);
            c6_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c6_high_f32x16);
        }
        if (rows > 7) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 7 * sizeof(nk_f32_t)));
            c7_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c7_low_f32x16);
            c7_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c7_high_f32x16);
        }
        if (rows > 8) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 8 * sizeof(nk_f32_t)));
            c8_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c8_low_f32x16);
            c8_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c8_high_f32x16);
        }
        if (rows > 9) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 9 * sizeof(nk_f32_t)));
            c9_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c9_low_f32x16);
            c9_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c9_high_f32x16);
        }
        if (rows > 10) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 10 * sizeof(nk_f32_t)));
            c10_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c10_low_f32x16);
            c10_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c10_high_f32x16);
        }
        if (rows > 11) {
            a_f32x16 = _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 11 * sizeof(nk_f32_t)));
            c11_low_f32x16 = _mm512_fmadd_ps(a_f32x16, b_low_f32x16, c11_low_f32x16);
            c11_high_f32x16 = _mm512_fmadd_ps(a_f32x16, b_high_f32x16, c11_high_f32x16);
        }
    }
    if (depth_live == 32)
        _mm512_storeu_ps(b_gradient, c0_low_f32x16), _mm512_storeu_ps(b_gradient + 16, c0_high_f32x16);
    else
        _mm512_mask_storeu_ps(b_gradient, low_m16, c0_low_f32x16),
            _mm512_mask_storeu_ps(b_gradient + high_offset, high_m16, c0_high_f32x16);
    if (rows > 1) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride), c1_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + 16, c1_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride), low_m16, c1_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + high_offset,
                                      high_m16, c1_high_f32x16);
    }
    if (rows > 2) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride), c2_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + 16, c2_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride), low_m16,
                                  c2_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + high_offset,
                                      high_m16, c2_high_f32x16);
    }
    if (rows > 3) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride), c3_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + 16, c3_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride), low_m16,
                                  c3_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + high_offset,
                                      high_m16, c3_high_f32x16);
    }
    if (rows > 4) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride), c4_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + 16, c4_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride), low_m16,
                                  c4_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + high_offset,
                                      high_m16, c4_high_f32x16);
    }
    if (rows > 5) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride), c5_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + 16, c5_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride), low_m16,
                                  c5_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + high_offset,
                                      high_m16, c5_high_f32x16);
    }
    if (rows > 6) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride), c6_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride) + 16, c6_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride), low_m16,
                                  c6_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 6 * b_gradient_stride) + high_offset,
                                      high_m16, c6_high_f32x16);
    }
    if (rows > 7) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride), c7_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride) + 16, c7_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride), low_m16,
                                  c7_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 7 * b_gradient_stride) + high_offset,
                                      high_m16, c7_high_f32x16);
    }
    if (rows > 8) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride), c8_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride) + 16, c8_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride), low_m16,
                                  c8_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 8 * b_gradient_stride) + high_offset,
                                      high_m16, c8_high_f32x16);
    }
    if (rows > 9) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride), c9_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride) + 16, c9_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride), low_m16,
                                  c9_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 9 * b_gradient_stride) + high_offset,
                                      high_m16, c9_high_f32x16);
    }
    if (rows > 10) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride), c10_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride) + 16,
                                 c10_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride), low_m16,
                                  c10_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 10 * b_gradient_stride) + high_offset,
                                      high_m16, c10_high_f32x16);
    }
    if (rows > 11) {
        if (depth_live == 32)
            _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride), c11_low_f32x16),
                _mm512_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride) + 16,
                                 c11_high_f32x16);
        else
            _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride), low_m16,
                                  c11_low_f32x16),
                _mm512_mask_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 11 * b_gradient_stride) + high_offset,
                                      high_m16, c11_high_f32x16);
    }
}

/** Splits each finite nonzero lane of @p values_f32x16 as
 *  @c nk_dots_gradients_split_f32_serial_ does. */
NUMKONG_INLINE __m512 nk_dots_rebased_split_f32x16_skylake_(__m512 values_f32x16, __m512i *exponent_i32x16) {
    __mmask16 const subnormal_m16 = _mm512_testn_epi32_mask(_mm512_castps_si512(values_f32x16),
                                                            _mm512_set1_epi32(0x7F800000));
    __m512i const bits_i32x16 = _mm512_castps_si512(
        _mm512_mask_mul_ps(values_f32x16, subnormal_m16, values_f32x16, _mm512_set1_ps(0x1p64f)));
    __m512i const field_exponent_i32x16 = _mm512_sub_epi32(
        _mm512_and_si512(_mm512_srli_epi32(bits_i32x16, 23), _mm512_set1_epi32(0xFF)), _mm512_set1_epi32(126));
    *exponent_i32x16 = _mm512_mask_sub_epi32(field_exponent_i32x16, subnormal_m16, field_exponent_i32x16,
                                             _mm512_set1_epi32(64));
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_and_si512(bits_i32x16, _mm512_set1_epi32((int)0x807FFFFF)),
                                               _mm512_set1_epi32(0x3F000000)));
}

/** @c nk_dots_gradients_rebased_scan_serial_ over 16 lanes of terms @p first_f32x16 times
 *  @p second_f32x16. */
NUMKONG_INLINE void nk_dots_rebased_scan_f32x16_skylake_(__m512 first_f32x16, __m512 second_f32x16,
                                                         __m512i *classes_i32x16, __m512i *exponent_i32x16) {
    __m512i const infinity_i32x16 = _mm512_set1_epi32(0x7F800000);
    __m512i const first_bits_i32x16 = _mm512_castps_si512(first_f32x16);
    __m512i const second_bits_i32x16 = _mm512_castps_si512(second_f32x16);
    __m512i const first_magnitude_i32x16 = _mm512_and_si512(first_bits_i32x16, _mm512_set1_epi32(0x7FFFFFFF));
    __m512i const second_magnitude_i32x16 = _mm512_and_si512(second_bits_i32x16, _mm512_set1_epi32(0x7FFFFFFF));
    __mmask16 const first_infinite_m16 = _mm512_cmpeq_epi32_mask(first_magnitude_i32x16, infinity_i32x16);
    __mmask16 const second_infinite_m16 = _mm512_cmpeq_epi32_mask(second_magnitude_i32x16, infinity_i32x16);
    __mmask16 const first_zero_m16 = _mm512_testn_epi32_mask(first_magnitude_i32x16, first_magnitude_i32x16);
    __mmask16 const second_zero_m16 = _mm512_testn_epi32_mask(second_magnitude_i32x16, second_magnitude_i32x16);
    __mmask16 const undefined_m16 = _mm512_cmpgt_epi32_mask(first_magnitude_i32x16, infinity_i32x16) |
                                    _mm512_cmpgt_epi32_mask(second_magnitude_i32x16, infinity_i32x16) |
                                    (first_infinite_m16 & second_zero_m16) | (second_infinite_m16 & first_zero_m16);
    __mmask16 const infinite_m16 = first_infinite_m16 | second_infinite_m16;
    __mmask16 const negative_m16 = _mm512_cmplt_epi32_mask(_mm512_xor_si512(first_bits_i32x16, second_bits_i32x16),
                                                           _mm512_setzero_si512());
    __m512i updated_i32x16 = _mm512_mask_or_epi32(*classes_i32x16, undefined_m16, *classes_i32x16,
                                                  _mm512_set1_epi32(1));
    updated_i32x16 = _mm512_mask_or_epi32(updated_i32x16, infinite_m16 & ~negative_m16, updated_i32x16,
                                          _mm512_set1_epi32(2));
    *classes_i32x16 = _mm512_mask_or_epi32(updated_i32x16, infinite_m16 & negative_m16, updated_i32x16,
                                           _mm512_set1_epi32(4));
    __mmask16 const finite_m16 = _mm512_cmplt_epi32_mask(first_magnitude_i32x16, infinity_i32x16) &
                                 _mm512_cmplt_epi32_mask(second_magnitude_i32x16, infinity_i32x16) & ~first_zero_m16 &
                                 ~second_zero_m16;
    __m512i first_exponent_i32x16, second_exponent_i32x16;
    nk_dots_rebased_split_f32x16_skylake_(first_f32x16, &first_exponent_i32x16);
    nk_dots_rebased_split_f32x16_skylake_(second_f32x16, &second_exponent_i32x16);
    *exponent_i32x16 = _mm512_mask_max_epi32(*exponent_i32x16, finite_m16, *exponent_i32x16,
                                             _mm512_add_epi32(first_exponent_i32x16, second_exponent_i32x16));
}

/** @c nk_dots_gradients_rebased_add_serial_ over 16 lanes of terms @p first_f32x16 times
 *  @p second_f32x16. */
NUMKONG_INLINE __m512 nk_dots_rebased_add_f32x16_skylake_(__m512 first_f32x16, __m512 second_f32x16,
                                                          __m512i exponent_i32x16, __m512 sum_f32x16) {
    __m512i first_exponent_i32x16, second_exponent_i32x16;
    __m512 const first_mantissa_f32x16 = nk_dots_rebased_split_f32x16_skylake_(first_f32x16, &first_exponent_i32x16);
    __m512 const second_mantissa_f32x16 = nk_dots_rebased_split_f32x16_skylake_(second_f32x16, &second_exponent_i32x16);
    __m512i const product_exponent_i32x16 = _mm512_add_epi32(first_exponent_i32x16, second_exponent_i32x16);
    __m512i const shift_i32x16 = _mm512_sub_epi32(product_exponent_i32x16, exponent_i32x16);
    __m512i const lifted_i32x16 = _mm512_max_epi32(_mm512_add_epi32(shift_i32x16, _mm512_set1_epi32(126)),
                                                   _mm512_set1_epi32(-24));
    __m512 const rebased_first_f32x16 = _mm512_mul_ps(
        _mm512_castsi512_ps(
            _mm512_add_epi32(_mm512_castps_si512(first_mantissa_f32x16), _mm512_slli_epi32(lifted_i32x16, 23))),
        _mm512_set1_ps(0x1p-126f));
    __mmask16 const live_m16 = _mm512_cmp_ps_mask(first_f32x16, _mm512_setzero_ps(), _CMP_NEQ_UQ) &
                               _mm512_cmp_ps_mask(second_f32x16, _mm512_setzero_ps(), _CMP_NEQ_UQ);
    return _mm512_mask3_fmadd_ps(rebased_first_f32x16, second_mantissa_f32x16, sum_f32x16, live_m16);
}

/** Writes the rebased sum of @c nk_dots_gradients_rebased_f32_serial_ from each lane to the
 *  matching one of the first @p live outputs at @p b_gradient that is infinite or NaN. */
NUMKONG_INLINE void nk_dots_rebased_store_f32x16_skylake_(__m512 sum_f32x16, __m512i exponent_i32x16,
                                                          __m512i classes_i32x16, nk_f32_t *b_gradient,
                                                          nk_size_t live) {
    nk_b512_vec_t sum_vec, exponent_vec, classes_vec;
    sum_vec.zmm_ps = sum_f32x16, exponent_vec.zmm = exponent_i32x16, classes_vec.zmm = classes_i32x16;
    for (nk_size_t lane = 0; lane != live; ++lane) {
        if (nk_dots_gradients_finite_serial_(b_gradient + lane, 1)) continue;
        nk_dots_gradients_rebased_serial_t const rebased = {sum_vec.f32s[lane], exponent_vec.i32s[lane],
                                                            classes_vec.u32s[lane]};
        b_gradient[lane] = nk_dots_gradients_rebased_f32_serial_(&rebased);
    }
}

/** Widens the first @p live of at most 16 BF16 values at @p source to F32, zero past them. */
NUMKONG_INLINE __m512 nk_dots_rebased_load_bf16x16_skylake_(void const *source, nk_size_t live) {
    __m256i const values_i16x16 = _mm256_maskz_loadu_epi16((__mmask16)_bzhi_u32(0xFFFF, (unsigned int)live), source);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(values_i16x16), 16));
}

/** Widens the first @p live of at most 16 F16 values at @p source to F32, zero past them. */
NUMKONG_INLINE __m512 nk_dots_rebased_load_f16x16_skylake_(void const *source, nk_size_t live) {
    return _mm512_cvtph_ps(_mm256_maskz_loadu_epi16((__mmask16)_bzhi_u32(0xFFFF, (unsigned int)live), source));
}

/** @c nk_dots_gradients_rebase_row_bf16_serial_ 16 depth values at a time: each lane sums its
 *  rows in order with the same operations, so the outputs match it bit for bit. */
NUMKONG_INLINE void nk_dots_gradients_rebase_row_bf16_skylake_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                               nk_bf16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                               nk_size_t depth, nk_f32_t *b_gradient) {
    if (nk_dots_gradients_finite_serial_(b_gradient, depth)) return;
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 16) {
        nk_size_t const live = depth - depth_index < 16 ? depth - depth_index : 16;
        if (nk_dots_gradients_finite_serial_(b_gradient + depth_index, live)) continue;
        nk_byte_t const *a_column = (nk_byte_t const *)(a + depth_index), *c_column = (nk_byte_t const *)c_gradient;
        __m512i classes_i32x16 = _mm512_setzero_si512(), exponent_i32x16 = _mm512_set1_epi32(-(1 << 30));
        __m512 sum_f32x16 = _mm512_setzero_ps();
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_rebased_scan_f32x16_skylake_(
                _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_bf16x16_skylake_(a_column + row * a_stride, live), &classes_i32x16,
                &exponent_i32x16);
        for (nk_size_t row = 0; row < rows; ++row)
            sum_f32x16 = nk_dots_rebased_add_f32x16_skylake_(
                _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_bf16x16_skylake_(a_column + row * a_stride, live), exponent_i32x16, sum_f32x16);
        nk_dots_rebased_store_f32x16_skylake_(sum_f32x16, exponent_i32x16, classes_i32x16, b_gradient + depth_index,
                                              live);
    }
}

/** The F16 twin of @c nk_dots_gradients_rebase_row_bf16_skylake_. */
NUMKONG_INLINE void nk_dots_gradients_rebase_row_f16_skylake_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                              nk_f16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                              nk_size_t depth, nk_f32_t *b_gradient) {
    if (nk_dots_gradients_finite_serial_(b_gradient, depth)) return;
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 16) {
        nk_size_t const live = depth - depth_index < 16 ? depth - depth_index : 16;
        if (nk_dots_gradients_finite_serial_(b_gradient + depth_index, live)) continue;
        nk_byte_t const *a_column = (nk_byte_t const *)(a + depth_index), *c_column = (nk_byte_t const *)c_gradient;
        __m512i classes_i32x16 = _mm512_setzero_si512(), exponent_i32x16 = _mm512_set1_epi32(-(1 << 30));
        __m512 sum_f32x16 = _mm512_setzero_ps();
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_rebased_scan_f32x16_skylake_(
                _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_f16x16_skylake_(a_column + row * a_stride, live), &classes_i32x16,
                &exponent_i32x16);
        for (nk_size_t row = 0; row < rows; ++row)
            sum_f32x16 = nk_dots_rebased_add_f32x16_skylake_(
                _mm512_set1_ps(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_f16x16_skylake_(a_column + row * a_stride, live), exponent_i32x16, sum_f32x16);
        nk_dots_rebased_store_f32x16_skylake_(sum_f32x16, exponent_i32x16, classes_i32x16, b_gradient + depth_index,
                                              live);
    }
}

/** One block of @c nk_dots_packed_gradients_bf16_skylake_: @p reduction rows of dC and A from
 *  @p row_first into the depth values @p depth_first to @p depth_end of every dB row, in tiles of
 *  12 columns by 32 depth values. */
NUMKONG_INLINE void nk_dots_gradients_block_bf16_skylake_(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                          nk_f32_t *b_gradient, nk_size_t columns, nk_size_t row_first,
                                                          nk_size_t reduction, nk_size_t depth_first,
                                                          nk_size_t depth_end, nk_size_t c_gradient_stride,
                                                          nk_size_t a_stride, nk_size_t b_gradient_stride) {
    for (nk_size_t column = 0; column < columns; column += 12) {
        nk_size_t const tile_rows = columns - column < 12 ? columns - column : 12;
        nk_f32_t const *c_gradient_tile =
            (nk_f32_t const *)nk_advance_bytes_const_(c_gradient, row_first * c_gradient_stride) + column;
        for (nk_size_t depth_index = depth_first; depth_index < depth_end; depth_index += 32) {
            nk_size_t const live = depth_end - depth_index < 32 ? depth_end - depth_index : 32;
            nk_bf16_t const *a_tile = (nk_bf16_t const *)nk_advance_bytes_const_(a, row_first * a_stride) + depth_index;
            nk_f32_t *b_gradient_tile = (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride) +
                                        depth_index;
            if (tile_rows == 12 && live == 32)
                nk_dots_gradients_tile_12x32_bf16_skylake_(c_gradient_tile, c_gradient_stride, a_tile, a_stride,
                                                           reduction, b_gradient_tile, b_gradient_stride, 12, 32,
                                                           row_first);
            else
                nk_dots_gradients_tile_12x32_bf16_skylake_(c_gradient_tile, c_gradient_stride, a_tile, a_stride,
                                                           reduction, b_gradient_tile, b_gradient_stride, tile_rows,
                                                           live, row_first);
        }
    }
}

/** dB = dCᵀ · A over BF16 A, F32 throughout: depth blocks of 256 outside row blocks of 256, so
 *  every dB value sums its rows in order, starting from zero in the first row block. */
NUMKONG_INLINE void nk_dots_packed_gradients_bf16_skylake_(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                           nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t depth, nk_size_t c_gradient_stride,
                                                           nk_size_t a_stride, nk_size_t b_gradient_stride) {
    if (rows == 0) nk_dots_zero_row_spans_haswell_(b_gradient, columns, b_gradient_stride, 0, depth * sizeof(nk_f32_t));
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 256) {
        nk_size_t const depth_end = depth - depth_first < 256 ? depth : depth_first + 256;
        for (nk_size_t row_first = 0; row_first < rows; row_first += 256)
            nk_dots_gradients_block_bf16_skylake_(c_gradient, a, b_gradient, columns, row_first,
                                                  rows - row_first < 256 ? rows - row_first : 256, depth_first,
                                                  depth_end, c_gradient_stride, a_stride, b_gradient_stride);
    }
    for (nk_size_t column = 0; column < columns; ++column)
        nk_dots_gradients_rebase_row_bf16_skylake_(
            c_gradient + column, c_gradient_stride, a, a_stride, rows, depth,
            (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride));
}

/** One block of @c nk_dots_packed_gradients_f16_skylake_: @p reduction rows of dC and A from
 *  @p row_first into the depth values @p depth_first to @p depth_end of every dB row, in tiles of
 *  12 columns by 32 depth values. */
NUMKONG_INLINE void nk_dots_gradients_block_f16_skylake_(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                         nk_f32_t *b_gradient, nk_size_t columns, nk_size_t row_first,
                                                         nk_size_t reduction, nk_size_t depth_first,
                                                         nk_size_t depth_end, nk_size_t c_gradient_stride,
                                                         nk_size_t a_stride, nk_size_t b_gradient_stride) {
    for (nk_size_t column = 0; column < columns; column += 12) {
        nk_size_t const tile_rows = columns - column < 12 ? columns - column : 12;
        nk_f32_t const *c_gradient_tile =
            (nk_f32_t const *)nk_advance_bytes_const_(c_gradient, row_first * c_gradient_stride) + column;
        for (nk_size_t depth_index = depth_first; depth_index < depth_end; depth_index += 32) {
            nk_size_t const live = depth_end - depth_index < 32 ? depth_end - depth_index : 32;
            nk_f16_t const *a_tile = (nk_f16_t const *)nk_advance_bytes_const_(a, row_first * a_stride) + depth_index;
            nk_f32_t *b_gradient_tile = (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride) +
                                        depth_index;
            if (tile_rows == 12 && live == 32)
                nk_dots_gradients_tile_12x32_f16_skylake_(c_gradient_tile, c_gradient_stride, a_tile, a_stride,
                                                          reduction, b_gradient_tile, b_gradient_stride, 12, 32,
                                                          row_first);
            else
                nk_dots_gradients_tile_12x32_f16_skylake_(c_gradient_tile, c_gradient_stride, a_tile, a_stride,
                                                          reduction, b_gradient_tile, b_gradient_stride, tile_rows,
                                                          live, row_first);
        }
    }
}

/** dB = dCᵀ · A over F16 A, F32 throughout: depth blocks of 256 outside row blocks of 256, so
 *  every dB value sums its rows in order, starting from zero in the first row block. */
NUMKONG_INLINE void nk_dots_packed_gradients_f16_skylake_(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                          nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t depth, nk_size_t c_gradient_stride,
                                                          nk_size_t a_stride, nk_size_t b_gradient_stride) {
    if (rows == 0) nk_dots_zero_row_spans_haswell_(b_gradient, columns, b_gradient_stride, 0, depth * sizeof(nk_f32_t));
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 256) {
        nk_size_t const depth_end = depth - depth_first < 256 ? depth : depth_first + 256;
        for (nk_size_t row_first = 0; row_first < rows; row_first += 256)
            nk_dots_gradients_block_f16_skylake_(c_gradient, a, b_gradient, columns, row_first,
                                                 rows - row_first < 256 ? rows - row_first : 256, depth_first,
                                                 depth_end, c_gradient_stride, a_stride, b_gradient_stride);
    }
    for (nk_size_t column = 0; column < columns; ++column)
        nk_dots_gradients_rebase_row_f16_skylake_(
            c_gradient + column, c_gradient_stride, a, a_stride, rows, depth,
            (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride));
}

#pragma endregion Transposed Packs and Gradients

#pragma region Block Scaled Floats

/** One 128-element step of an NVFP4 pack or panel in the Haswell layout, @p offset in dims, into
 *  the kit's operand: each register joins the even or the odd halves of two 64-element steps. */
NUMKONG_INLINE void nk_load_scaled_nvfp4x128_skylake_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                      nk_dot_operand_nvfp4x128_skylake_t *destination) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    __m512i const leading_i8x64 = _mm512_loadu_si512(source), trailing_i8x64 = _mm512_loadu_si512(source + 64);
    destination->low_i8x64 = _mm512_shuffle_i64x2(leading_i8x64, trailing_i8x64, 0x44);
    destination->high_i8x64 = _mm512_shuffle_i64x2(leading_i8x64, trailing_i8x64, 0xEE);
    // Staged scales sit right before the scale bytes, last block first
    __m256 const staged_f32x8 = _mm256_loadu_ps((nk_f32_t const *)(scales - sizeof(nk_f32_t) * (offset / 16 + 8)));
    destination->scales_f32x8 = _mm256_mul_ps(
        _mm256_permutevar8x32_ps(staged_f32x8, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)), _mm256_set1_ps(0x1p-8f));
}

/** Starts a sum at @p seed, the partial an earlier depth chunk stored, held at 2⁻¹⁴ as the kit
 *  holds its sums. */
NUMKONG_INLINE void nk_dot_init_scaled_nvfp4x128_skylake_(nk_dot_state_nvfp4x128_skylake_t *state, nk_f32_t seed) {
    state->sum_f32x16 = _mm512_zextps128_ps512(_mm_set_ss(seed * 0x1p-14f));
}

NUMKONG_INLINE void nk_dot_update_scaled_nvfp4x128_skylake_(nk_dot_state_nvfp4x128_skylake_t *state,
                                                            nk_dot_operand_nvfp4x128_skylake_t a,
                                                            nk_dot_operand_nvfp4x128_skylake_t b) {
    nk_dot_update_nvfp4x128_skylake(state, a, b, 0, 128);
}

NUMKONG_INLINE void nk_dot_reduce_scaled_nvfp4x128_skylake_(                                          //
    nk_dot_state_nvfp4x128_skylake_t const *state_a, nk_dot_state_nvfp4x128_skylake_t const *state_b, //
    nk_dot_state_nvfp4x128_skylake_t const *state_c, nk_dot_state_nvfp4x128_skylake_t const *state_d, //
    nk_b128_vec_t *result) {
    nk_dot_finalize_nvfp4x128_skylake(state_a, state_b, state_c, state_d, 0, result);
}

/** One 128-element step of an MXFP4 pack or panel in the Haswell layout, @p offset in dims, into
 *  the NVFP4 kit's operand: each block's rebased scale, halved for the doubled codes, fills the
 *  two slots of its 16-element halves. */
NUMKONG_INLINE void nk_load_scaled_mxfp4x128_skylake_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                      nk_dot_operand_nvfp4x128_skylake_t *destination) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    __m512i const leading_i8x64 = _mm512_loadu_si512(source), trailing_i8x64 = _mm512_loadu_si512(source + 64);
    // Staged scales sit right before the scale bytes, last block first
    __m128 const staged_f32x4 = _mm_loadu_ps((nk_f32_t const *)(scales - sizeof(nk_f32_t) * (offset / 32 + 4)));
    destination->low_i8x64 = _mm512_shuffle_i64x2(leading_i8x64, trailing_i8x64, 0x44);
    destination->high_i8x64 = _mm512_shuffle_i64x2(leading_i8x64, trailing_i8x64, 0xEE);
    destination->scales_f32x8 = _mm256_mul_ps(
        _mm256_permutevar8x32_ps(_mm256_castps128_ps256(staged_f32x4), _mm256_setr_epi32(3, 3, 2, 2, 1, 1, 0, 0)),
        _mm256_set1_ps(0.5f));
}

/** Starts an MXFP4 sum at @p seed, the partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_mxfp4x128_skylake_(nk_dot_state_nvfp4x128_skylake_t *state, nk_f32_t seed) {
    state->sum_f32x16 = _mm512_zextps128_ps512(_mm_set_ss(seed));
}

/** Four MXFP4 sums with their lanes added; halved scales already took the doubled codes back. */
NUMKONG_INLINE void nk_dot_reduce_scaled_mxfp4x128_skylake_(                                          //
    nk_dot_state_nvfp4x128_skylake_t const *state_a, nk_dot_state_nvfp4x128_skylake_t const *state_b, //
    nk_dot_state_nvfp4x128_skylake_t const *state_c, nk_dot_state_nvfp4x128_skylake_t const *state_d, //
    nk_b128_vec_t *result) {
    result->xmm_ps = _mm_setr_ps(_mm512_reduce_add_ps(state_a->sum_f32x16), _mm512_reduce_add_ps(state_b->sum_f32x16),
                                 _mm512_reduce_add_ps(state_c->sum_f32x16), _mm512_reduce_add_ps(state_d->sum_f32x16));
}

#pragma endregion Block Scaled Floats

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F64
nk_define_dots_pack_(nk_dots_pack_f64_skylake_, nk_f64_k, nk_f64_t, nk_f64_t, nk_f64_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b64x8_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b64x8_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f64_skylake_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f64_skylake_, nk_f64_t, nk_f64_t, nk_f64_t, nk_b512_vec_t,
                     nk_dot_state_f64x8_skylake_t, nk_b256_vec_t, nk_dot_init_f64x8_skylake, nk_load_b512_skylake_,
                     nk_partial_load_b64x8_skylake_, nk_load_b512_skylake_, nk_partial_load_b64x8_skylake_,
                     nk_dot_update_f64x8_skylake, nk_dot_finalize_f64x8_skylake, nk_store_b256_haswell_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f64_skylake_, nk_dots_tile_f64_skylake_, nk_f64_t, nk_f64_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f64_skylake_, nk_dots_tile_f64_skylake_, nk_dots_sums_none_serial_,
                          nk_f64_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F32
nk_define_dots_pack_(nk_dots_pack_f32_skylake_, nk_f32_k, nk_f32_t, nk_f32_t, nk_f64_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b32x16_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b32x16_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f32_skylake_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f32_skylake_, nk_f32_t, nk_f32_t, nk_f64_t, nk_b256_vec_t,
                     nk_dot_state_f32x8_skylake_t, nk_b256_vec_t, nk_dot_init_f32x8_skylake, nk_load_b256_haswell_,
                     nk_partial_load_b32x8_skylake_, nk_load_b256_haswell_, nk_partial_load_b32x8_skylake_,
                     nk_dot_update_f32x8_skylake, nk_dot_finalize_f32x8_skylake, nk_store_b256_haswell_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f32_skylake_, nk_dots_tile_f32_skylake_, nk_f32_t, nk_f32_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f32_skylake_, nk_dots_tile_f32_skylake_, nk_dots_sums_none_serial_,
                          nk_f32_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_(nk_dots_pack_bf16_skylake_, nk_bf16_k, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b16x32_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b16x32_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_bf16_skylake_,
                     /*simd_width=*/32, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_bf16_skylake_, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_bf16x32_skylake_t, nk_b128_vec_t, nk_dot_init_bf16x32_skylake, nk_load_b512_skylake_,
                     nk_partial_load_b16x32_skylake_, nk_load_b512_skylake_, nk_partial_load_b16x32_skylake_,
                     nk_dot_update_bf16x32_skylake, nk_dot_finalize_bf16x32_skylake, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_bf16_skylake_, nk_dots_tile_bf16_skylake_, nk_bf16_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_bf16_skylake_, nk_dots_tile_bf16_skylake_, nk_dots_sums_none_serial_,
                          nk_bf16_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_pack_(nk_dots_pack_f16_skylake_, nk_f16_k, nk_f16_t, nk_f32_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_f16x16_to_f32x16_skylake_, nk_partial_load_f16x16_to_f32x16_skylake_,
                     nk_store_b512_skylake_, nk_partial_store_b32x16_skylake_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_f16_skylake_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f16_skylake_, nk_f16_t, nk_f32_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_through_f32_skylake_t_, nk_b128_vec_t, nk_dot_init_through_f32_skylake_,
                     nk_load_f16x16_to_f32x16_skylake_, nk_partial_load_f16x16_to_f32x16_skylake_,
                     nk_load_b512_skylake_, nk_partial_load_b32x16_skylake_, nk_dot_update_through_f32_skylake_,
                     nk_dot_finalize_through_f32_skylake_, nk_store_b128_haswell_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_f16_skylake_, nk_f16_t, nk_f16_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_through_f32_skylake_t_, nk_b128_vec_t, nk_dot_init_through_f32_skylake_,
                     nk_load_f16x16_to_f32x16_skylake_, nk_partial_load_f16x16_to_f32x16_skylake_,
                     nk_load_f16x16_to_f32x16_skylake_, nk_partial_load_f16x16_to_f32x16_skylake_,
                     nk_dot_update_through_f32_skylake_, nk_dot_finalize_through_f32_skylake_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f16_skylake_, nk_dots_tile_f16_skylake_, nk_f16_t, nk_f32_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f16_skylake_, nk_dots_tile_symmetric_f16_skylake_,
                          nk_dots_sums_none_serial_, nk_f16_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_(nk_dots_pack_e4m3_skylake_, nk_e4m3_k, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e4m3x16_to_f16x16_skylake_, nk_partial_load_e4m3x16_to_f16x16_skylake_,
                     nk_store_b256_haswell_, nk_partial_store_b16x16_skylake_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e4m3_skylake_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e4m3_skylake_, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_through_f32_skylake_t_, nk_b128_vec_t, nk_dot_init_through_f32_skylake_,
                     nk_load_e4m3x16_to_f32x16_skylake_, nk_partial_load_e4m3x16_to_f32x16_skylake_,
                     nk_load_f16x16_to_f32x16_skylake_, nk_partial_load_f16x16_to_f32x16_skylake_,
                     nk_dot_update_through_f32_skylake_, nk_dot_finalize_through_f32_skylake_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e4m3_skylake_, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_through_f32_skylake_t_, nk_b128_vec_t, nk_dot_init_through_f32_skylake_,
                     nk_load_e4m3x16_to_f32x16_skylake_, nk_partial_load_e4m3x16_to_f32x16_skylake_,
                     nk_load_e4m3x16_to_f32x16_skylake_, nk_partial_load_e4m3x16_to_f32x16_skylake_,
                     nk_dot_update_through_f32_skylake_, nk_dot_finalize_through_f32_skylake_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e4m3_skylake_, nk_dots_tile_e4m3_skylake_, nk_e4m3_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e4m3_skylake_, nk_dots_tile_symmetric_e4m3_skylake_,
                          nk_dots_sums_none_serial_, nk_e4m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_(nk_dots_pack_e5m2_skylake_, nk_e5m2_k, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e5m2x16_to_f16x16_skylake_, nk_partial_load_e5m2x16_to_f16x16_skylake_,
                     nk_store_b256_haswell_, nk_partial_store_b16x16_skylake_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e5m2_skylake_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e5m2_skylake_, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_through_f32_skylake_t_, nk_b128_vec_t, nk_dot_init_through_f32_skylake_,
                     nk_load_e5m2x16_to_f32x16_skylake_, nk_partial_load_e5m2x16_to_f32x16_skylake_,
                     nk_load_f16x16_to_f32x16_skylake_, nk_partial_load_f16x16_to_f32x16_skylake_,
                     nk_dot_update_through_f32_skylake_, nk_dot_finalize_through_f32_skylake_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e5m2_skylake_, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_through_f32_skylake_t_, nk_b128_vec_t, nk_dot_init_through_f32_skylake_,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_load_b512_skylake_,
                     nk_partial_load_b8x64_skylake_, nk_dot_update_e5m2x64_skylake_,
                     nk_dot_finalize_through_f32_skylake_, nk_store_b128_haswell_, /*depth_simd_dimensions=*/64,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e5m2_skylake_, nk_dots_tile_e5m2_skylake_, nk_e5m2_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e5m2_skylake_, nk_dots_tile_symmetric_e5m2_skylake_,
                          nk_dots_sums_none_serial_, nk_e5m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_(nk_dots_pack_e2m3_skylake_, nk_e2m3_k, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m3_skylake_,
                     /*simd_width=*/64, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e2m3_skylake_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_e2m3x64_skylake_t, nk_b128_vec_t, nk_dot_init_e2m3x64_skylake, nk_load_b512_skylake_,
                     nk_partial_load_b8x64_skylake_, nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_,
                     nk_dot_update_e2m3x64_skylake, nk_dot_finalize_e2m3x64_skylake, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e2m3_skylake_, nk_dots_tile_e2m3_skylake_, nk_e2m3_t, nk_e2m3_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m3_skylake_, nk_dots_tile_e2m3_skylake_, nk_dots_sums_none_serial_,
                          nk_e2m3_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_(nk_dots_pack_e2m1_skylake_, nk_e2m1_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_skylake_,
                     /*simd_width=*/64, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_e2m1_skylake_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_e2m1x128_skylake_t, nk_b128_vec_t, nk_dot_init_e2m1x128_skylake,
                     nk_load_b512_skylake_, nk_partial_load_b4x128_skylake_, nk_load_b512_skylake_,
                     nk_partial_load_b4x128_skylake_, nk_dot_update_e2m1x128_skylake, nk_dot_finalize_e2m1x128_skylake,
                     nk_store_b128_haswell_, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_e2m1_skylake_, nk_dots_tile_e2m1_skylake_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m1_skylake_, nk_dots_tile_e2m1_skylake_, nk_dots_sums_none_serial_,
                          nk_e2m1x2_t, nk_f32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_skylake_, nk_nvfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_haswell_, nk_partial_load_e2m1x64_to_i8x64_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_i8x64_haswell_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e2m1_skylake_, /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_skylake_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                  nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_nvfp4x128_skylake_,
                                  nk_load_scaled_nvfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_skylake_,
                                  nk_dot_reduce_scaled_nvfp4x128_skylake_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_skylake_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                   nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_nvfp4x128_skylake_,
                                   nk_load_scaled_nvfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_skylake_,
                                   nk_dot_reduce_scaled_nvfp4x128_skylake_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_skylake_, nk_dots_pack_nvfp4_skylake_,
                                    nk_dots_tile_nvfp4_skylake_, nk_dots_sumsq_nvfp4_skylake_,
                                    nk_dots_recompute_nvfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_skylake_, nk_dots_pack_nvfp4_skylake_,
                                       nk_dots_tile_nvfp4_skylake_, nk_dots_sumsq_nvfp4_skylake_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_skylake_, nk_mxfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_haswell_, nk_partial_load_e2m1x64_to_i8x64_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_i8x64_haswell_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m1_skylake_, /*simd_width=*/32,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_skylake_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                  nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_mxfp4x128_skylake_,
                                  nk_load_scaled_mxfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_skylake_,
                                  nk_dot_reduce_scaled_mxfp4x128_skylake_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_skylake_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                   nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_mxfp4x128_skylake_,
                                   nk_load_scaled_mxfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_skylake_,
                                   nk_dot_reduce_scaled_mxfp4x128_skylake_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_skylake_, nk_dots_pack_mxfp4_skylake_,
                                    nk_dots_tile_mxfp4_skylake_, nk_dots_sumsq_mxfp4_skylake_,
                                    nk_dots_recompute_mxfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_skylake_, nk_dots_pack_mxfp4_skylake_,
                                       nk_dots_tile_mxfp4_skylake_, nk_dots_sumsq_mxfp4_skylake_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_skylake_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m3x64_to_i8x64_skylake_, nk_partial_load_e2m3x64_to_i8x64_skylake_,
                     nk_store_b512_skylake_, nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m3_skylake_, /*simd_width=*/64,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_skylake_, nk_i8_t, nk_dot_operand_scaled_e2m3x64_skylake_t,
                                  nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                  nk_load_scaled_mxfp6e2m3x64_skylake_, nk_dot_update_scaled_e2m3x64_skylake_,
                                  nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/64, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_skylake_, nk_i8_t, nk_dot_operand_scaled_e2m3x64_skylake_t,
                                   nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                   nk_load_scaled_mxfp6e2m3x64_skylake_, nk_dot_update_scaled_e2m3x64_skylake_,
                                   nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/64)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_skylake_, nk_dots_pack_mxfp6e2m3_skylake_,
                                    nk_dots_tile_mxfp6e2m3_skylake_, nk_dots_sumsq_mxfp6e2m3_skylake_,
                                    nk_dots_recompute_mxfp6e2m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_skylake_, nk_dots_pack_mxfp6e2m3_skylake_,
                                       nk_dots_tile_mxfp6e2m3_skylake_, nk_dots_sumsq_mxfp6e2m3_skylake_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_(nk_dots_pack_mxfp6e3m2_skylake_, nk_mxfp6e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e3m2x32_to_i16x32_skylake_, nk_partial_load_e3m2x32_to_i16x32_skylake_,
                     nk_store_b512_skylake_, nk_partial_store_b16x32_skylake_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e3m2_skylake_, /*simd_width=*/32,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e3m2_skylake_, nk_i16_t, nk_dot_operand_scaled_e3m2x32_skylake_t,
                                  nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                  nk_load_scaled_mxfp6e3m2x32_skylake_, nk_dot_update_scaled_e3m2x32_skylake_,
                                  nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e3m2_skylake_, nk_i16_t, nk_dot_operand_scaled_e3m2x32_skylake_t,
                                   nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                   nk_load_scaled_mxfp6e3m2x32_skylake_, nk_dot_update_scaled_e3m2x32_skylake_,
                                   nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e3m2_skylake_, nk_dots_pack_mxfp6e3m2_skylake_,
                                    nk_dots_tile_mxfp6e3m2_skylake_, nk_dots_sumsq_mxfp6e3m2_skylake_,
                                    nk_dots_recompute_mxfp6e3m2_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k,
                                    nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e3m2_skylake_, nk_dots_pack_mxfp6e3m2_skylake_,
                                       nk_dots_tile_mxfp6e3m2_skylake_, nk_dots_sumsq_mxfp6e3m2_skylake_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_skylake_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e4m3x16_to_f16x16_skylake_, nk_partial_load_e4m3x16_to_f16x16_skylake_,
                     nk_store_b256_haswell_, nk_partial_store_b16x16_skylake_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e4m3_skylake_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_skylake_, nk_f16_t, nk_dot_operand_scaled_f32x32_skylake_t,
                                  nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                  nk_load_scaled_f16x32_skylake_, nk_dot_update_scaled_f32x32_skylake_,
                                  nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_skylake_, nk_f16_t, nk_dot_operand_scaled_f32x32_skylake_t,
                                   nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                   nk_load_scaled_f16x32_skylake_, nk_dot_update_scaled_f32x32_skylake_,
                                   nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_skylake_, nk_dots_pack_mxfp8e4m3_skylake_,
                                    nk_dots_tile_mxfp8e4m3_skylake_, nk_dots_sumsq_mxfp8e4m3_skylake_,
                                    nk_dots_recompute_mxfp8e4m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k,
                                    nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_skylake_, nk_dots_pack_mxfp8e4m3_skylake_,
                                       nk_dots_tile_mxfp8e4m3_skylake_, nk_dots_sumsq_mxfp8e4m3_skylake_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_skylake_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e5m2x16_to_f16x16_skylake_, nk_partial_load_e5m2x16_to_f16x16_skylake_,
                     nk_store_b256_haswell_, nk_partial_store_b16x16_skylake_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e5m2_skylake_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_skylake_, nk_f16_t, nk_dot_operand_scaled_f32x32_skylake_t,
                                  nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                  nk_load_scaled_f16x32_skylake_, nk_dot_update_scaled_f32x32_skylake_,
                                  nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_skylake_, nk_f16_t, nk_dot_operand_scaled_f32x32_skylake_t,
                                   nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                   nk_load_scaled_f16x32_skylake_, nk_dot_update_scaled_f32x32_skylake_,
                                   nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_skylake_, nk_dots_pack_mxfp8e5m2_skylake_,
                                    nk_dots_tile_mxfp8e5m2_skylake_, nk_dots_sumsq_mxfp8e5m2_skylake_,
                                    nk_dots_recompute_mxfp8e5m2_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k,
                                    nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_skylake_, nk_dots_pack_mxfp8e5m2_skylake_,
                                       nk_dots_tile_mxfp8e5m2_skylake_, nk_dots_sumsq_mxfp8e5m2_skylake_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_(nk_dots_pack_e3m2_skylake_, nk_e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e3m2x32_to_i16x32_skylake_, nk_partial_load_e3m2x32_to_i16x32_skylake_,
                     nk_store_b512_skylake_, nk_partial_store_b16x32_skylake_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e3m2_skylake_, /*simd_width=*/32, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e3m2_skylake_, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_e3m2x32_skylake_t, nk_b128_vec_t, nk_dot_init_e3m2x32_skylake,
                     nk_load_e3m2x32_to_i16x32_skylake_, nk_partial_load_e3m2x32_to_i16x32_skylake_,
                     nk_load_b512_skylake_, nk_partial_load_b16x32_skylake_, nk_dot_update_e3m2x32_skylake,
                     nk_dot_finalize_e3m2x32_skylake, nk_store_b128_haswell_, /*depth_simd_dimensions=*/32,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e3m2_skylake_, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_e3m2x32_skylake_t, nk_b128_vec_t, nk_dot_init_e3m2x32_skylake,
                     nk_load_e3m2x32_to_i16x32_skylake_, nk_partial_load_e3m2x32_to_i16x32_skylake_,
                     nk_load_e3m2x32_to_i16x32_skylake_, nk_partial_load_e3m2x32_to_i16x32_skylake_,
                     nk_dot_update_e3m2x32_skylake, nk_dot_finalize_e3m2x32_skylake, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e3m2_skylake_, nk_dots_tile_e3m2_skylake_, nk_e3m2_t, nk_i16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e3m2_skylake_, nk_dots_tile_symmetric_e3m2_skylake_,
                          nk_dots_sums_none_serial_, nk_e3m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_SKYLAKE

#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F64
/* F64 GEMM: depth_simd_dimensions=8 (8 f64s = 64 bytes = 1 cache line) */
nk_define_dots_pack_entries_(f64, skylake, nk_f64_t, nk_f64_t, nk_dots_pack_f64_skylake_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f64, skylake, nk_f64_t, nk_dots_packed_f64_skylake_, nk_dots_symmetric_f64_skylake_)
#endif

#if NUMKONG_DTYPE_F32
/* F32 GEMM: depth_simd_dimensions=8 (8 f32s = 32 bytes = half cache line) */
nk_define_dots_pack_entries_(f32, skylake, nk_f32_t, nk_f64_t, nk_dots_pack_f32_skylake_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f32, skylake, nk_f64_t, nk_dots_packed_f32_skylake_, nk_dots_symmetric_f32_skylake_)
#endif

#if NUMKONG_DTYPE_BF16
/* BF16 GEMM: depth_simd_dimensions=16 (16 bf16s = 32 bytes = half cache line), F32 accumulator */
/* BF16 GEMM: depth_simd_dimensions=32, raw bf16 storage, unpack(zero, bf16) → f32 inline */
nk_define_dots_pack_entries_(bf16, skylake, nk_bf16_t, nk_f32_t, nk_dots_pack_bf16_skylake_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, bf16, skylake, nk_f32_t, nk_dots_packed_bf16_skylake_, nk_dots_symmetric_bf16_skylake_)
#endif

#if NUMKONG_DTYPE_F16
/* F16 GEMM: depth_simd_dimensions=16 (16 f16s = 32 bytes = half cache line), F32 accumulator */
nk_define_dots_pack_entries_(f16, skylake, nk_f32_t, nk_f32_t, nk_dots_pack_f16_skylake_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f16, skylake, nk_f32_t, nk_dots_packed_f16_skylake_, nk_dots_symmetric_f16_skylake_)
#endif

#if NUMKONG_DTYPE_E4M3
/*  E4M3 GEMM: F16-pack with asymmetric A and B representations at compute time. Packing converts
 *  E4M3 → F16 once, at ~10 ops per 16 elements and 2 bytes stored per element. The A stream uses
 *  the Giesen E4M3 → F32 cast, at the same cost as the F32-pack path. The B loader widens F16 → F32
 *  inline, with 1 vcvtph2ps per 16 lanes. Update takes both as F32 into a plain fmadd. This saves 2
 *  bytes per element against F32-pack, while the inner loop adds one cvtph2ps per B read. Symmetric
 *  uses E4M3 → F32 for both sides, with no pack involved. */
nk_define_dots_pack_entries_(e4m3, skylake, nk_f16_t, nk_f32_t, nk_dots_pack_e4m3_skylake_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e4m3, skylake, nk_f32_t, nk_dots_packed_e4m3_skylake_, nk_dots_symmetric_e4m3_skylake_)
#endif

#if NUMKONG_DTYPE_E5M2
/*  E5M2 GEMM: depth_simd_dimensions=16, as packing stores B as F16 and every load widens to F32 for
 *  a plain FMA, one VCVTPH2PS per B read. Symmetric stays byte-batched, with no pack involved. */
nk_define_dots_pack_entries_(e5m2, skylake, nk_f16_t, nk_f32_t, nk_dots_pack_e5m2_skylake_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e5m2, skylake, nk_f32_t, nk_dots_packed_e5m2_skylake_, nk_dots_symmetric_e5m2_skylake_)
#endif

#if NUMKONG_DTYPE_E2M3
/*  E2M3 GEMM via the integer LUT path: depth_simd_dimensions = 64, as 64 e2m3s span the 64 bytes of
 *  an AVX-512 register. */
nk_define_dots_pack_entries_(e2m3, skylake, nk_e2m3_t, nk_f32_t, nk_dots_pack_e2m3_skylake_,
                             /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m3, skylake, nk_f32_t, nk_dots_packed_e2m3_skylake_, nk_dots_symmetric_e2m3_skylake_)
#endif

#if NUMKONG_DTYPE_E2M1
/*  E2M1 GEMM via the integer LUT path: depth_simd_dimensions = 128, as 128 nibbles span the 64
 *  bytes of an AVX-512 register. */
nk_define_dots_pack_entries_(e2m1, skylake, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_e2m1_skylake_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m1, skylake, nk_f32_t, nk_dots_packed_e2m1_skylake_, nk_dots_symmetric_e2m1_skylake_)
#endif
#endif // NUMKONG_FAMILY_DOTS

#if NUMKONG_FAMILY_DOTS
/*  NVFP4 GEMM on the streaming kit over Haswell's packs: VPMADDUBSW and VPMADDWD block partials,
 *  one F32 flush per 128-element step, two rows per register tile */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_entries_(nvfp4, skylake, nk_u16_t, nk_f32_t, nk_dots_pack_nvfp4_skylake_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, nvfp4, skylake, nk_f32_t, nk_dots_packed_nvfp4_skylake_, nk_dots_symmetric_nvfp4_skylake_)
#endif

/*  MXFP4 GEMM on the NVFP4 kit over Haswell's packs, each block scale in two kit slots */
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_(mxfp4, skylake, nk_u16_t, nk_f32_t, nk_dots_pack_mxfp4_skylake_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp4, skylake, nk_f32_t, nk_dots_packed_mxfp4_skylake_, nk_dots_symmetric_mxfp4_skylake_)
#endif

/*  MXFP6 E2M3 GEMM: values times eight in signed bytes, VPMADDUBSW and VPMADDWD block partials */
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, skylake, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_skylake_,
                             /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, skylake, nk_f32_t, nk_dots_packed_mxfp6e2m3_skylake_,
                        nk_dots_symmetric_mxfp6e2m3_skylake_)
#endif

/*  MXFP6 E3M2 GEMM: values times sixteen in signed halfwords, VPMADDWD block partials */
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_entries_(mxfp6e3m2, skylake, nk_i16_t, nk_f32_t, nk_dots_pack_mxfp6e3m2_skylake_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e3m2, skylake, nk_f32_t, nk_dots_packed_mxfp6e3m2_skylake_,
                        nk_dots_symmetric_mxfp6e3m2_skylake_)
#endif

/*  MXFP8 E4M3 GEMM: values held as F16, F32 FMA within a block, one flush per block */
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_entries_(mxfp8e4m3, skylake, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_skylake_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e4m3, skylake, nk_f32_t, nk_dots_packed_mxfp8e4m3_skylake_,
                        nk_dots_symmetric_mxfp8e4m3_skylake_)
#endif

/*  MXFP8 E5M2 GEMM: values held as F16, F32 FMA within a block, one flush per block */
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_(mxfp8e5m2, skylake, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_skylake_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e5m2, skylake, nk_f32_t, nk_dots_packed_mxfp8e5m2_skylake_,
                        nk_dots_symmetric_mxfp8e5m2_skylake_)
#endif

/*  E3M2 GEMM via VPMADDWD: depth_simd_dimensions = 32. Packing stores B as the signed halfwords
 *  every A load decodes into, so B loads are plain. */
#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_entries_(e3m2, skylake, nk_i16_t, nk_f32_t, nk_dots_pack_e3m2_skylake_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e3m2, skylake, nk_f32_t, nk_dots_packed_e3m2_skylake_, nk_dots_symmetric_e3m2_skylake_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_skylake(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/8, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * values_stride);
    nk_dots_pack_transposed_b32_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u32_t *)packed,
                                         values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_sumsq_f32_skylake_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_skylake(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/16, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    // Each column lands as contiguous F16 at the start of its F32 row first, for the pack's norm.
    nk_dots_pack_transposed_b16_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u16_t *)packed,
                                         2 * values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++) {
        nk_f32_t *row = packed + column * values_stride;
        norms[column] = nk_dots_sumsq_f16_skylake_((nk_f16_t const *)row, depth, sizeof(nk_f16_t));
        nk_dots_widen_staged_row_f16_haswell_(row, depth);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_skylake(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                             nk_size_t b_stride, void *b_packed,
                                                             nk_size_t columns_begin, nk_size_t columns_end,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/32, sizeof(nk_bf16_t),
                                                              columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_pack_transposed_b16_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u16_t *)packed,
                                         values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_sumsq_bf16_skylake_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_bf16_skylake(nk_size_t rows, nk_size_t columns,
                                                                        nk_size_t depth, nk_workspace_t *workspace,
                                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_bf16_skylake(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                              nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                              nk_size_t depth, nk_size_t c_gradient_stride,
                                                              nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                              void *workspace, nk_size_t workspace_bytes,
                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_packed_gradients_bf16_skylake_(c_gradient, a, b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                                           b_gradient_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_f16_skylake(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_f16_skylake(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                             nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t c_gradient_stride,
                                                             nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_packed_gradients_f16_skylake_(c_gradient, a, b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                                          b_gradient_stride);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_SKYLAKE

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
#endif // NUMKONG_DOTS_SKYLAKE_H
