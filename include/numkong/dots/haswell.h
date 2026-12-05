/**
 *  @file include/numkong/dots/haswell.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SIMD-accelerated Batched Dot Products for Haswell.
 *
 *  @sa c/numkong/dots.h
 *
 *  @section haswell_dots_instructions Key AVX2/FMA GEMM Instructions
 *
 *  @verbatim
 *  Intrinsic           Instruction               Haswell    Genoa
 *  _mm256_fmadd_ps/pd  VFMADD (YMM, YMM, YMM)    5cy @ p01  4cy @ p01
 *  _mm256_mul_ps       VMULPS (YMM, YMM, YMM)    5cy @ p01  3cy @ p01
 *  _mm256_add_ps       VADDPS (YMM, YMM, YMM)    3cy @ p01  3cy @ p23
 *  _mm256_cvtph_ps     VCVTPH2PS (YMM, XMM)      5cy @ p01  4cy @ p12+p23
 *  _mm256_madd_epi16   VPMADDWD (YMM, YMM, YMM)  5cy @ p01  3cy @ p01
 *  @endverbatim
 *
 *  GEMM kernels use tiled dot products with 4-way parallel accumulation to hide FMA latency.
 *  Type-specific tile sizes: f32/f64 use depth_simd_dimensions=4, f16/bf16 use
 *  depth_simd_dimensions=8, i8/u8/fp8 use depth_simd_dimensions=16. Integer dot products use
 *  VPMADDWD for efficient i16 pair multiplication with i32 accumulation.
 */
#ifndef NUMKONG_DOTS_HASWELL_H
#define NUMKONG_DOTS_HASWELL_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/dot/haswell.h"
#include "numkong/cast/haswell.h"   // `nk_partial_load_b32x8_haswell_`
#include "numkong/reduce/haswell.h" // `nk_reduce_moments_chunked_f32_haswell_`
#include "numkong/dots/serial.h"    // `nk_define_cross_pack_size_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2")
#endif

#pragma region Norms

NUMKONG_INLINE nk_f64_t nk_dots_reduce_sumsq_f64_haswell_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f64_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f64_t nk_dots_reduce_sumsq_f32_haswell_(nk_f32_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_reduce_moments_chunked_f32_haswell_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_f16_haswell_(nk_f16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f16_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_bf16_haswell_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_bf16_haswell_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e4m3_haswell_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e4m3_haswell_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e5m2_haswell_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e5m2_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e2m3_haswell_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e2m3_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e2m1_haswell_(nk_e2m1x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_unused_(stride);
    // Quadrupled squares of the doubled magnitudes, indexed by the nibble without its sign bit.
    __m256i squares_lut_u8x32 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 4, 9, 16, 36, 64, (char)144, //
                                                                          0, 1, 4, 9, 16, 36, 64, (char)144));
    __m256i mask_0f_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i zero_u8x32 = _mm256_setzero_si256();
    __m256i squares_u64x4 = zero_u8x32;
    nk_size_t bytes = nk_size_divide_round_up_(count, 2);
    unsigned char const *ptr = (unsigned char const *)data;
    while (bytes > 0) {
        nk_b256_vec_t raw_vec;
        nk_size_t chunk = bytes < 32 ? bytes : 32;
        nk_partial_load_b8x32_haswell_(ptr, &raw_vec, chunk);
        __m256i low_u8x32 = _mm256_and_si256(raw_vec.ymm, mask_0f_u8x32);
        __m256i high_u8x32 = _mm256_and_si256(_mm256_srli_epi16(raw_vec.ymm, 4), mask_0f_u8x32);
        // An odd count leaves the last low nibble outside the row.
        if ((count & 1) && chunk == bytes) {
            nk_b256_vec_t keep_vec;
            keep_vec.ymm = mask_0f_u8x32;
            keep_vec.u8s[chunk - 1] = 0;
            low_u8x32 = _mm256_and_si256(low_u8x32, keep_vec.ymm);
        }
        squares_u64x4 = _mm256_add_epi64(
            squares_u64x4, _mm256_sad_epu8(_mm256_shuffle_epi8(squares_lut_u8x32, low_u8x32), zero_u8x32));
        squares_u64x4 = _mm256_add_epi64(
            squares_u64x4, _mm256_sad_epu8(_mm256_shuffle_epi8(squares_lut_u8x32, high_u8x32), zero_u8x32));
        ptr += chunk, bytes -= chunk;
    }
    return (nk_f32_t)(nk_u64_t)nk_reduce_add_i64x4_haswell_(squares_u64x4) * 0.25f;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e3m2_haswell_(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e3m2_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_i8_haswell_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i8_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_u8_haswell_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u8_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_i4_haswell_(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i4_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_u4_haswell_(nk_u4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u4_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sum_u1_haswell_(nk_u1x8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u1_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sum;
}

#pragma endregion Norms

#pragma region Transposed Packs and Gradients

/** Transposes the 8 × 8 block of 32-bit values in @p rows_f32x8, bit patterns unchanged. */
NUMKONG_INLINE void nk_dots_transpose_b32x8x8_haswell_(__m256 rows_f32x8[8]) {
    __m256 const low01_f32x8 = _mm256_unpacklo_ps(rows_f32x8[0], rows_f32x8[1]);
    __m256 const high01_f32x8 = _mm256_unpackhi_ps(rows_f32x8[0], rows_f32x8[1]);
    __m256 const low23_f32x8 = _mm256_unpacklo_ps(rows_f32x8[2], rows_f32x8[3]);
    __m256 const high23_f32x8 = _mm256_unpackhi_ps(rows_f32x8[2], rows_f32x8[3]);
    __m256 const low45_f32x8 = _mm256_unpacklo_ps(rows_f32x8[4], rows_f32x8[5]);
    __m256 const high45_f32x8 = _mm256_unpackhi_ps(rows_f32x8[4], rows_f32x8[5]);
    __m256 const low67_f32x8 = _mm256_unpacklo_ps(rows_f32x8[6], rows_f32x8[7]);
    __m256 const high67_f32x8 = _mm256_unpackhi_ps(rows_f32x8[6], rows_f32x8[7]);
    __m256 const quad0_f32x8 = _mm256_shuffle_ps(low01_f32x8, low23_f32x8, 0x44);
    __m256 const quad1_f32x8 = _mm256_shuffle_ps(low01_f32x8, low23_f32x8, 0xEE);
    __m256 const quad2_f32x8 = _mm256_shuffle_ps(high01_f32x8, high23_f32x8, 0x44);
    __m256 const quad3_f32x8 = _mm256_shuffle_ps(high01_f32x8, high23_f32x8, 0xEE);
    __m256 const quad4_f32x8 = _mm256_shuffle_ps(low45_f32x8, low67_f32x8, 0x44);
    __m256 const quad5_f32x8 = _mm256_shuffle_ps(low45_f32x8, low67_f32x8, 0xEE);
    __m256 const quad6_f32x8 = _mm256_shuffle_ps(high45_f32x8, high67_f32x8, 0x44);
    __m256 const quad7_f32x8 = _mm256_shuffle_ps(high45_f32x8, high67_f32x8, 0xEE);
    rows_f32x8[0] = _mm256_permute2f128_ps(quad0_f32x8, quad4_f32x8, 0x20);
    rows_f32x8[1] = _mm256_permute2f128_ps(quad1_f32x8, quad5_f32x8, 0x20);
    rows_f32x8[2] = _mm256_permute2f128_ps(quad2_f32x8, quad6_f32x8, 0x20);
    rows_f32x8[3] = _mm256_permute2f128_ps(quad3_f32x8, quad7_f32x8, 0x20);
    rows_f32x8[4] = _mm256_permute2f128_ps(quad0_f32x8, quad4_f32x8, 0x31);
    rows_f32x8[5] = _mm256_permute2f128_ps(quad1_f32x8, quad5_f32x8, 0x31);
    rows_f32x8[6] = _mm256_permute2f128_ps(quad2_f32x8, quad6_f32x8, 0x31);
    rows_f32x8[7] = _mm256_permute2f128_ps(quad3_f32x8, quad7_f32x8, 0x31);
}

/** Transposes the 8 × 8 block of 16-bit values in @p rows_i16x8 in place. */
NUMKONG_INLINE void nk_dots_transpose_b16x8x8_haswell_(__m128i rows_i16x8[8]) {
    __m128i const low01_i16x8 = _mm_unpacklo_epi16(rows_i16x8[0], rows_i16x8[1]);
    __m128i const low23_i16x8 = _mm_unpacklo_epi16(rows_i16x8[2], rows_i16x8[3]);
    __m128i const low45_i16x8 = _mm_unpacklo_epi16(rows_i16x8[4], rows_i16x8[5]);
    __m128i const low67_i16x8 = _mm_unpacklo_epi16(rows_i16x8[6], rows_i16x8[7]);
    __m128i const high01_i16x8 = _mm_unpackhi_epi16(rows_i16x8[0], rows_i16x8[1]);
    __m128i const high23_i16x8 = _mm_unpackhi_epi16(rows_i16x8[2], rows_i16x8[3]);
    __m128i const high45_i16x8 = _mm_unpackhi_epi16(rows_i16x8[4], rows_i16x8[5]);
    __m128i const high67_i16x8 = _mm_unpackhi_epi16(rows_i16x8[6], rows_i16x8[7]);
    __m128i const quad0_i16x8 = _mm_unpacklo_epi32(low01_i16x8, low23_i16x8);
    __m128i const quad1_i16x8 = _mm_unpackhi_epi32(low01_i16x8, low23_i16x8);
    __m128i const quad2_i16x8 = _mm_unpacklo_epi32(high01_i16x8, high23_i16x8);
    __m128i const quad3_i16x8 = _mm_unpackhi_epi32(high01_i16x8, high23_i16x8);
    __m128i const quad4_i16x8 = _mm_unpacklo_epi32(low45_i16x8, low67_i16x8);
    __m128i const quad5_i16x8 = _mm_unpackhi_epi32(low45_i16x8, low67_i16x8);
    __m128i const quad6_i16x8 = _mm_unpacklo_epi32(high45_i16x8, high67_i16x8);
    __m128i const quad7_i16x8 = _mm_unpackhi_epi32(high45_i16x8, high67_i16x8);
    rows_i16x8[0] = _mm_unpacklo_epi64(quad0_i16x8, quad4_i16x8);
    rows_i16x8[1] = _mm_unpackhi_epi64(quad0_i16x8, quad4_i16x8);
    rows_i16x8[2] = _mm_unpacklo_epi64(quad1_i16x8, quad5_i16x8);
    rows_i16x8[3] = _mm_unpackhi_epi64(quad1_i16x8, quad5_i16x8);
    rows_i16x8[4] = _mm_unpacklo_epi64(quad2_i16x8, quad6_i16x8);
    rows_i16x8[5] = _mm_unpackhi_epi64(quad2_i16x8, quad6_i16x8);
    rows_i16x8[6] = _mm_unpacklo_epi64(quad3_i16x8, quad7_i16x8);
    rows_i16x8[7] = _mm_unpackhi_epi64(quad3_i16x8, quad7_i16x8);
}

/** Transposes @p column_count columns, at most 8, of the @p depth rows @p source_stride bytes apart
 *  at @p source into rows of 32-bit values @p destination_stride values apart: column c of the
 *  source becomes the first @p depth values of destination row c. */
NUMKONG_INLINE void nk_dots_transpose_columns_b32_haswell_(void const *source, nk_size_t source_stride, nk_size_t depth,
                                                           nk_size_t column_count, nk_u32_t *destination,
                                                           nk_size_t destination_stride) {
    __m256i const lane_index_i32x8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i const columns_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)column_count), lane_index_i32x8);
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 8) {
        nk_size_t const live = depth - depth_first < 8 ? depth - depth_first : 8;
        __m256 rows_f32x8[8];
        for (nk_size_t row = 0; row < 8; row++)
            rows_f32x8[row] = row < live ? _mm256_maskload_ps((float const *)((nk_byte_t const *)source +
                                                                              (depth_first + row) * source_stride),
                                                              columns_i32x8)
                                         : _mm256_setzero_ps();
        nk_dots_transpose_b32x8x8_haswell_(rows_f32x8);
        __m256i const depth_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)live), lane_index_i32x8);
        for (nk_size_t column = 0; column < column_count; column++)
            _mm256_maskstore_ps((float *)(destination + column * destination_stride + depth_first), depth_i32x8,
                                rows_f32x8[column]);
    }
}

/** Transposes @p column_count columns, at most 8, of 16-bit values as
 *  @c nk_dots_transpose_columns_b32_haswell_ does for 32-bit ones. */
NUMKONG_INLINE void nk_dots_transpose_columns_b16_haswell_(void const *source, nk_size_t source_stride, nk_size_t depth,
                                                           nk_size_t column_count, nk_u16_t *destination,
                                                           nk_size_t destination_stride) {
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 8) {
        nk_size_t const live = depth - depth_first < 8 ? depth - depth_first : 8;
        __m128i rows_i16x8[8];
        for (nk_size_t row = 0; row < 8; row++) {
            nk_b128_vec_t row_vec;
            row_vec.xmm = _mm_setzero_si128();
            if (row < live)
                nk_partial_load_b16x8_haswell_((nk_byte_t const *)source + (depth_first + row) * source_stride,
                                               &row_vec, column_count);
            rows_i16x8[row] = row_vec.xmm;
        }
        nk_dots_transpose_b16x8x8_haswell_(rows_i16x8);
        for (nk_size_t column = 0; column < column_count; column++) {
            nk_b256_vec_t column_vec;
            column_vec.ymm = _mm256_castsi128_si256(rows_i16x8[column]);
            nk_partial_store_b16x16_haswell_(&column_vec, destination + column * destination_stride + depth_first,
                                             live);
        }
    }
}

/** Zeroes bytes @p first_byte to @p end_byte of @p row_count rows @p row_stride bytes apart. */
NUMKONG_INLINE void nk_dots_zero_row_spans_haswell_(void *rows, nk_size_t row_count, nk_size_t row_stride,
                                                    nk_size_t first_byte, nk_size_t end_byte) {
    nk_b256_vec_t zero_vec;
    zero_vec.ymm = _mm256_setzero_si256();
    for (nk_size_t row = 0; row < row_count; row++)
        for (nk_size_t byte = first_byte; byte < end_byte; byte += 32)
            nk_partial_store_b8x32_haswell_(&zero_vec, (nk_byte_t *)rows + row * row_stride + byte,
                                            end_byte - byte < 32 ? end_byte - byte : 32);
}

/** Packs columns @p columns_begin to @p columns_end of a 32-bit B read as @p depth rows of
 *  @p b_stride bytes into the cross-pack rows at @p packed, @p values_stride values each,
 *  zero past @p depth: eight columns at a time through 8 × 8 transposes. */
NUMKONG_INLINE void nk_dots_pack_transposed_b32_haswell_(void const *b, nk_size_t depth, nk_size_t b_stride,
                                                         nk_size_t columns_begin, nk_size_t columns_end,
                                                         nk_u32_t *packed, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 8) {
        nk_size_t const count = columns_end - column < 8 ? columns_end - column : 8;
        nk_dots_transpose_columns_b32_haswell_((nk_u32_t const *)b + column, b_stride, depth, count,
                                               packed + column * values_stride, values_stride);
        nk_dots_zero_row_spans_haswell_(packed + column * values_stride, count, values_stride * sizeof(nk_u32_t),
                                        depth * sizeof(nk_u32_t), values_stride * sizeof(nk_u32_t));
    }
}

/** Packs 16-bit columns as @c nk_dots_pack_transposed_b32_haswell_ packs 32-bit ones. */
NUMKONG_INLINE void nk_dots_pack_transposed_b16_haswell_(void const *b, nk_size_t depth, nk_size_t b_stride,
                                                         nk_size_t columns_begin, nk_size_t columns_end,
                                                         nk_u16_t *packed, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 8) {
        nk_size_t const count = columns_end - column < 8 ? columns_end - column : 8;
        nk_dots_transpose_columns_b16_haswell_((nk_u16_t const *)b + column, b_stride, depth, count,
                                               packed + column * values_stride, values_stride);
        nk_dots_zero_row_spans_haswell_(packed + column * values_stride, count, values_stride * sizeof(nk_u16_t),
                                        depth * sizeof(nk_u16_t), values_stride * sizeof(nk_u16_t));
    }
}

/** Widens a row of @p depth F16 values, staged at the start of its own F32 row, to F32 in place,
 *  from the last eight down so no value is overwritten before it is read. */
NUMKONG_INLINE void nk_dots_widen_staged_f16_row_haswell_(nk_f32_t *row, nk_size_t depth) {
    nk_f16_t const *staged = (nk_f16_t const *)row;
    nk_size_t const full = depth & ~(nk_size_t)7;
    if (full < depth) {
        nk_b256_vec_t widened_vec;
        nk_partial_load_f16x8_to_f32x8_haswell_(staged + full, &widened_vec, depth - full);
        nk_partial_store_b32x8_haswell_(&widened_vec, row + full, depth - full);
    }
    for (nk_size_t index = full; index > 0; index -= 8)
        _mm256_storeu_ps(row + index - 8, _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(staged + index - 8))));
}

/**
 *  @brief C += A · B over a dB tile of @p rows columns of B, up to 6, by @p depth_live values of
 *      depth, up to 16: 6 × 2 accumulators, one broadcast of dC and two widened loads of A per row.
 *
 *  Row i of the tile is column i of @p c_gradient, with rows @p c_gradient_stride bytes apart, and
 *  its B rows are the rows of @p a, @p a_stride bytes apart. The tile at @p b_gradient, rows
 *  @p b_gradient_stride bytes apart, starts from zero when @p reduction_first is 0, else from its
 *  stored values, so blocks of rows sum in their order.
 */
NUMKONG_INLINE void nk_dots_gradients_tile_6x16_bf16_haswell_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                              nk_bf16_t const *a, nk_size_t a_stride,
                                                              nk_size_t reduction, nk_f32_t *b_gradient,
                                                              nk_size_t b_gradient_stride, nk_size_t rows,
                                                              nk_size_t depth_live, nk_size_t reduction_first) {
    __m256i const lane_index_i32x8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i const low_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(depth_live < 8 ? depth_live : 8)),
                                                 lane_index_i32x8);
    __m256i const high_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(depth_live > 8 ? depth_live - 8 : 0)),
                                                  lane_index_i32x8);
    // An empty upper mask points at the row's start, so no address forms past a short row
    nk_size_t const high_offset = depth_live > 8 ? 8 : 0;
    __m256 c0_low_f32x8 = _mm256_setzero_ps(), c0_high_f32x8 = _mm256_setzero_ps();
    __m256 c1_low_f32x8 = _mm256_setzero_ps(), c1_high_f32x8 = _mm256_setzero_ps();
    __m256 c2_low_f32x8 = _mm256_setzero_ps(), c2_high_f32x8 = _mm256_setzero_ps();
    __m256 c3_low_f32x8 = _mm256_setzero_ps(), c3_high_f32x8 = _mm256_setzero_ps();
    __m256 c4_low_f32x8 = _mm256_setzero_ps(), c4_high_f32x8 = _mm256_setzero_ps();
    __m256 c5_low_f32x8 = _mm256_setzero_ps(), c5_high_f32x8 = _mm256_setzero_ps();
    if (reduction_first) {
        c0_low_f32x8 = depth_live == 16 ? _mm256_loadu_ps(b_gradient) : _mm256_maskload_ps(b_gradient, low_i32x8),
        c0_high_f32x8 = depth_live == 16 ? _mm256_loadu_ps(b_gradient + 8)
                                         : _mm256_maskload_ps(b_gradient + high_offset, high_i32x8);
        if (rows > 1)
            c1_low_f32x8 = depth_live == 16 ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride))
                                            : _mm256_maskload_ps(
                                                  (nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride), low_i32x8),
            c1_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 2)
            c2_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride),
                                                    low_i32x8),
            c2_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 3)
            c3_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride),
                                                    low_i32x8),
            c3_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 4)
            c4_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride),
                                                    low_i32x8),
            c4_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 5)
            c5_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride),
                                                    low_i32x8),
            c5_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride) + high_offset,
                                      high_i32x8);
    }
    for (nk_size_t step = 0; step < reduction; step++) {
        nk_bf16_t const *a_step = (nk_bf16_t const *)((nk_byte_t const *)a + step * a_stride);
        nk_byte_t const *c_gradient_step = (nk_byte_t const *)c_gradient + step * c_gradient_stride;
        nk_b256_vec_t a_vec;
        if (depth_live == 16) a_vec.ymm = _mm256_loadu_si256((__m256i const *)a_step);
        else nk_partial_load_b16x16_haswell_(a_step, &a_vec, depth_live);
        __m256 const b_low_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a_vec.xmms[0]), 16));
        __m256 const b_high_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a_vec.xmms[1]), 16));
        __m256 a_f32x8;
        a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step));
        c0_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c0_low_f32x8);
        c0_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c0_high_f32x8);
        if (rows > 1) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + sizeof(nk_f32_t)));
            c1_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c1_low_f32x8);
            c1_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c1_high_f32x8);
        }
        if (rows > 2) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 2 * sizeof(nk_f32_t)));
            c2_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c2_low_f32x8);
            c2_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c2_high_f32x8);
        }
        if (rows > 3) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 3 * sizeof(nk_f32_t)));
            c3_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c3_low_f32x8);
            c3_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c3_high_f32x8);
        }
        if (rows > 4) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 4 * sizeof(nk_f32_t)));
            c4_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c4_low_f32x8);
            c4_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c4_high_f32x8);
        }
        if (rows > 5) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 5 * sizeof(nk_f32_t)));
            c5_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c5_low_f32x8);
            c5_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c5_high_f32x8);
        }
    }
    if (depth_live == 16) _mm256_storeu_ps(b_gradient, c0_low_f32x8), _mm256_storeu_ps(b_gradient + 8, c0_high_f32x8);
    else
        _mm256_maskstore_ps(b_gradient, low_i32x8, c0_low_f32x8),
            _mm256_maskstore_ps(b_gradient + high_offset, high_i32x8, c0_high_f32x8);
    if (rows > 1) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride), c1_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride) + 8, c1_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride), low_i32x8, c1_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride) + high_offset, high_i32x8,
                                    c1_high_f32x8);
    }
    if (rows > 2) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride), c2_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride) + 8, c2_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride), low_i32x8, c2_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride) + high_offset,
                                    high_i32x8, c2_high_f32x8);
    }
    if (rows > 3) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride), c3_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride) + 8, c3_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride), low_i32x8, c3_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride) + high_offset,
                                    high_i32x8, c3_high_f32x8);
    }
    if (rows > 4) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride), c4_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride) + 8, c4_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride), low_i32x8, c4_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride) + high_offset,
                                    high_i32x8, c4_high_f32x8);
    }
    if (rows > 5) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride), c5_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride) + 8, c5_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride), low_i32x8, c5_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride) + high_offset,
                                    high_i32x8, c5_high_f32x8);
    }
}

/** The F16 twin of @c nk_dots_gradients_tile_6x16_bf16_haswell_, widening A with @c VCVTPH2PS. */
NUMKONG_INLINE void nk_dots_gradients_tile_6x16_f16_haswell_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                             nk_f16_t const *a, nk_size_t a_stride, nk_size_t reduction,
                                                             nk_f32_t *b_gradient, nk_size_t b_gradient_stride,
                                                             nk_size_t rows, nk_size_t depth_live,
                                                             nk_size_t reduction_first) {
    __m256i const lane_index_i32x8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i const low_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(depth_live < 8 ? depth_live : 8)),
                                                 lane_index_i32x8);
    __m256i const high_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(depth_live > 8 ? depth_live - 8 : 0)),
                                                  lane_index_i32x8);
    // An empty upper mask points at the row's start, so no address forms past a short row
    nk_size_t const high_offset = depth_live > 8 ? 8 : 0;
    __m256 c0_low_f32x8 = _mm256_setzero_ps(), c0_high_f32x8 = _mm256_setzero_ps();
    __m256 c1_low_f32x8 = _mm256_setzero_ps(), c1_high_f32x8 = _mm256_setzero_ps();
    __m256 c2_low_f32x8 = _mm256_setzero_ps(), c2_high_f32x8 = _mm256_setzero_ps();
    __m256 c3_low_f32x8 = _mm256_setzero_ps(), c3_high_f32x8 = _mm256_setzero_ps();
    __m256 c4_low_f32x8 = _mm256_setzero_ps(), c4_high_f32x8 = _mm256_setzero_ps();
    __m256 c5_low_f32x8 = _mm256_setzero_ps(), c5_high_f32x8 = _mm256_setzero_ps();
    if (reduction_first) {
        c0_low_f32x8 = depth_live == 16 ? _mm256_loadu_ps(b_gradient) : _mm256_maskload_ps(b_gradient, low_i32x8),
        c0_high_f32x8 = depth_live == 16 ? _mm256_loadu_ps(b_gradient + 8)
                                         : _mm256_maskload_ps(b_gradient + high_offset, high_i32x8);
        if (rows > 1)
            c1_low_f32x8 = depth_live == 16 ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride))
                                            : _mm256_maskload_ps(
                                                  (nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride), low_i32x8),
            c1_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 2)
            c2_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride),
                                                    low_i32x8),
            c2_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 3)
            c3_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride),
                                                    low_i32x8),
            c3_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 4)
            c4_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride),
                                                    low_i32x8),
            c4_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 5)
            c5_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride),
                                                    low_i32x8),
            c5_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride) + high_offset,
                                      high_i32x8);
    }
    for (nk_size_t step = 0; step < reduction; step++) {
        nk_f16_t const *a_step = (nk_f16_t const *)((nk_byte_t const *)a + step * a_stride);
        nk_byte_t const *c_gradient_step = (nk_byte_t const *)c_gradient + step * c_gradient_stride;
        nk_b256_vec_t a_vec;
        if (depth_live == 16) a_vec.ymm = _mm256_loadu_si256((__m256i const *)a_step);
        else nk_partial_load_b16x16_haswell_(a_step, &a_vec, depth_live);
        __m256 const b_low_f32x8 = _mm256_cvtph_ps(a_vec.xmms[0]);
        __m256 const b_high_f32x8 = _mm256_cvtph_ps(a_vec.xmms[1]);
        __m256 a_f32x8;
        a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step));
        c0_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c0_low_f32x8);
        c0_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c0_high_f32x8);
        if (rows > 1) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + sizeof(nk_f32_t)));
            c1_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c1_low_f32x8);
            c1_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c1_high_f32x8);
        }
        if (rows > 2) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 2 * sizeof(nk_f32_t)));
            c2_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c2_low_f32x8);
            c2_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c2_high_f32x8);
        }
        if (rows > 3) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 3 * sizeof(nk_f32_t)));
            c3_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c3_low_f32x8);
            c3_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c3_high_f32x8);
        }
        if (rows > 4) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 4 * sizeof(nk_f32_t)));
            c4_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c4_low_f32x8);
            c4_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c4_high_f32x8);
        }
        if (rows > 5) {
            a_f32x8 = _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_gradient_step + 5 * sizeof(nk_f32_t)));
            c5_low_f32x8 = _mm256_fmadd_ps(a_f32x8, b_low_f32x8, c5_low_f32x8);
            c5_high_f32x8 = _mm256_fmadd_ps(a_f32x8, b_high_f32x8, c5_high_f32x8);
        }
    }
    if (depth_live == 16) _mm256_storeu_ps(b_gradient, c0_low_f32x8), _mm256_storeu_ps(b_gradient + 8, c0_high_f32x8);
    else
        _mm256_maskstore_ps(b_gradient, low_i32x8, c0_low_f32x8),
            _mm256_maskstore_ps(b_gradient + high_offset, high_i32x8, c0_high_f32x8);
    if (rows > 1) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride), c1_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride) + 8, c1_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride), low_i32x8, c1_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + b_gradient_stride) + high_offset, high_i32x8,
                                    c1_high_f32x8);
    }
    if (rows > 2) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride), c2_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride) + 8, c2_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride), low_i32x8, c2_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 2 * b_gradient_stride) + high_offset,
                                    high_i32x8, c2_high_f32x8);
    }
    if (rows > 3) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride), c3_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride) + 8, c3_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride), low_i32x8, c3_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 3 * b_gradient_stride) + high_offset,
                                    high_i32x8, c3_high_f32x8);
    }
    if (rows > 4) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride), c4_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride) + 8, c4_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride), low_i32x8, c4_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 4 * b_gradient_stride) + high_offset,
                                    high_i32x8, c4_high_f32x8);
    }
    if (rows > 5) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride), c5_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride) + 8, c5_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride), low_i32x8, c5_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)((nk_byte_t *)b_gradient + 5 * b_gradient_stride) + high_offset,
                                    high_i32x8, c5_high_f32x8);
    }
}

/** Clamps the finite lanes of an F64 re-sum to F32's range and keeps its infinities and NaNs: only
 *  infinite or NaN inputs make such a sum non-finite, so a finite one saturates. */
NUMKONG_INLINE __m256d nk_dots_saturate_f64x4_haswell_(__m256d sums_f64x4) {
    __m256d const largest_f64x4 = _mm256_set1_pd(3.4028234663852886e+38);
    __m256d const finite_f64x4 = _mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.0), sums_f64x4),
                                               _mm256_set1_pd(1.7976931348623157e+308), _CMP_LE_OQ);
    __m256d const clamped_f64x4 = _mm256_min_pd(_mm256_max_pd(sums_f64x4, _mm256_set1_pd(-3.4028234663852886e+38)),
                                                largest_f64x4);
    return _mm256_blendv_pd(sums_f64x4, clamped_f64x4, finite_f64x4);
}

/** Sums again in F64, rows in order, each non-finite output of dB row @p b_gradient, from the
 *  column of dC at @p c_gradient and BF16 @p a: products are exact in F64, no partial sum
 *  overflows before the one rounding to F32, a finite sum past F32's range saturates, and
 *  infinities and NaNs in the inputs follow IEEE. Finite outputs stay. */
NUMKONG_INLINE void nk_dots_gradients_resum_bf16_haswell_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                          nk_bf16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                          nk_size_t depth, nk_f32_t *b_gradient) {
    __m128i const exponent_i32x4 = _mm_set1_epi32(0x7F800000);
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 4) {
        nk_size_t const live = depth - depth_index < 4 ? depth - depth_index : 4;
        nk_b128_vec_t plain_vec;
        plain_vec.xmm = _mm_setzero_si128();
        nk_copy_bytes_(&plain_vec, b_gradient + depth_index, live * sizeof(nk_f32_t));
        __m128i const special_i32x4 = _mm_cmpeq_epi32(_mm_and_si128(plain_vec.xmm, exponent_i32x4), exponent_i32x4);
        if (!_mm_movemask_epi8(special_i32x4)) continue;
        __m256d sum_f64x4 = _mm256_setzero_pd();
        for (nk_size_t row = 0; row < rows; ++row) {
            nk_b128_vec_t a_vec;
            a_vec.xmm = _mm_setzero_si128();
            nk_copy_bytes_(&a_vec, (nk_byte_t const *)a + row * a_stride + depth_index * sizeof(nk_bf16_t),
                           live * sizeof(nk_bf16_t));
            __m128 const a_f32x4 = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(a_vec.xmm), 16));
            nk_f64_t const gradient = nk_dots_gradients_load_f32_serial_((nk_byte_t const *)c_gradient +
                                                                         row * c_gradient_stride);
            sum_f64x4 = _mm256_fmadd_pd(_mm256_set1_pd(gradient), _mm256_cvtps_pd(a_f32x4), sum_f64x4);
        }
        plain_vec.xmm_ps = _mm_blendv_ps(plain_vec.xmm_ps, _mm256_cvtpd_ps(nk_dots_saturate_f64x4_haswell_(sum_f64x4)),
                                         _mm_castsi128_ps(special_i32x4));
        nk_copy_bytes_(b_gradient + depth_index, &plain_vec, live * sizeof(nk_f32_t));
    }
}

/** The F16 twin of @c nk_dots_gradients_resum_bf16_haswell_, widening A with @c VCVTPH2PS. */
NUMKONG_INLINE void nk_dots_gradients_resum_f16_haswell_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                         nk_f16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                         nk_size_t depth, nk_f32_t *b_gradient) {
    __m128i const exponent_i32x4 = _mm_set1_epi32(0x7F800000);
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 4) {
        nk_size_t const live = depth - depth_index < 4 ? depth - depth_index : 4;
        nk_b128_vec_t plain_vec;
        plain_vec.xmm = _mm_setzero_si128();
        nk_copy_bytes_(&plain_vec, b_gradient + depth_index, live * sizeof(nk_f32_t));
        __m128i const special_i32x4 = _mm_cmpeq_epi32(_mm_and_si128(plain_vec.xmm, exponent_i32x4), exponent_i32x4);
        if (!_mm_movemask_epi8(special_i32x4)) continue;
        __m256d sum_f64x4 = _mm256_setzero_pd();
        for (nk_size_t row = 0; row < rows; ++row) {
            nk_b128_vec_t a_vec;
            a_vec.xmm = _mm_setzero_si128();
            nk_copy_bytes_(&a_vec, (nk_byte_t const *)a + row * a_stride + depth_index * sizeof(nk_f16_t),
                           live * sizeof(nk_f16_t));
            nk_f64_t const gradient = nk_dots_gradients_load_f32_serial_((nk_byte_t const *)c_gradient +
                                                                         row * c_gradient_stride);
            sum_f64x4 = _mm256_fmadd_pd(_mm256_set1_pd(gradient), _mm256_cvtps_pd(_mm_cvtph_ps(a_vec.xmm)), sum_f64x4);
        }
        plain_vec.xmm_ps = _mm_blendv_ps(plain_vec.xmm_ps, _mm256_cvtpd_ps(nk_dots_saturate_f64x4_haswell_(sum_f64x4)),
                                         _mm_castsi128_ps(special_i32x4));
        nk_copy_bytes_(b_gradient + depth_index, &plain_vec, live * sizeof(nk_f32_t));
    }
}

/** One block of @c nk_dots_packed_gradients_bf16_haswell_: @p reduction rows of dC and A from
 *  @p row_first into the depth values @p depth_first to @p depth_end of every dB row, in tiles of 6
 *  columns by 16 depth values. */
NUMKONG_INLINE void nk_dots_gradients_block_bf16_haswell_(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                          nk_f32_t *b_gradient, nk_size_t columns, nk_size_t row_first,
                                                          nk_size_t reduction, nk_size_t depth_first,
                                                          nk_size_t depth_end, nk_size_t c_gradient_stride,
                                                          nk_size_t a_stride, nk_size_t b_gradient_stride) {
    for (nk_size_t column = 0; column < columns; column += 6) {
        nk_size_t const tile_rows = columns - column < 6 ? columns - column : 6;
        nk_f32_t const *c_gradient_tile =
            (nk_f32_t const *)((nk_byte_t const *)c_gradient + row_first * c_gradient_stride) + column;
        for (nk_size_t depth_index = depth_first; depth_index < depth_end; depth_index += 16) {
            nk_size_t const live = depth_end - depth_index < 16 ? depth_end - depth_index : 16;
            nk_bf16_t const *a_tile = (nk_bf16_t const *)((nk_byte_t const *)a + row_first * a_stride) + depth_index;
            nk_f32_t *b_gradient_tile = (nk_f32_t *)((nk_byte_t *)b_gradient + column * b_gradient_stride) +
                                        depth_index;
            if (tile_rows == 6 && live == 16)
                nk_dots_gradients_tile_6x16_bf16_haswell_(c_gradient_tile, c_gradient_stride, a_tile, a_stride,
                                                          reduction, b_gradient_tile, b_gradient_stride, 6, 16,
                                                          row_first);
            else
                nk_dots_gradients_tile_6x16_bf16_haswell_(c_gradient_tile, c_gradient_stride, a_tile, a_stride,
                                                          reduction, b_gradient_tile, b_gradient_stride, tile_rows,
                                                          live, row_first);
        }
    }
}

/** dB = dCᵀ · A over BF16 A, F32 throughout: depth blocks of 256 outside row blocks of 256, so
 *  every dB value sums its rows in order, starting from zero in the first row block. */
NUMKONG_INLINE void nk_dots_packed_gradients_bf16_haswell_(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                           nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t depth, nk_size_t c_gradient_stride,
                                                           nk_size_t a_stride, nk_size_t b_gradient_stride) {
    if (rows == 0) nk_dots_zero_row_spans_haswell_(b_gradient, columns, b_gradient_stride, 0, depth * sizeof(nk_f32_t));
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 256) {
        nk_size_t const depth_end = depth - depth_first < 256 ? depth : depth_first + 256;
        for (nk_size_t row_first = 0; row_first < rows; row_first += 256)
            nk_dots_gradients_block_bf16_haswell_(c_gradient, a, b_gradient, columns, row_first,
                                                  rows - row_first < 256 ? rows - row_first : 256, depth_first,
                                                  depth_end, c_gradient_stride, a_stride, b_gradient_stride);
    }
    // Outputs whose F32 sums left the range on the way sum again in F64, where products are exact
    for (nk_size_t column = 0; column < columns; ++column) {
        nk_f32_t *b_gradient_row = (nk_f32_t *)((nk_byte_t *)b_gradient + column * b_gradient_stride);
        if (!nk_dots_gradients_finite_serial_(b_gradient_row, depth))
            nk_dots_gradients_resum_bf16_haswell_(c_gradient + column, c_gradient_stride, a, a_stride, rows, depth,
                                                  b_gradient_row);
    }
}

/** One block of @c nk_dots_packed_gradients_f16_haswell_: @p reduction rows of dC and A from
 *  @p row_first into the depth values @p depth_first to @p depth_end of every dB row, in tiles of 6
 *  columns by 16 depth values. */
NUMKONG_INLINE void nk_dots_gradients_block_f16_haswell_(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                         nk_f32_t *b_gradient, nk_size_t columns, nk_size_t row_first,
                                                         nk_size_t reduction, nk_size_t depth_first,
                                                         nk_size_t depth_end, nk_size_t c_gradient_stride,
                                                         nk_size_t a_stride, nk_size_t b_gradient_stride) {
    for (nk_size_t column = 0; column < columns; column += 6) {
        nk_size_t const tile_rows = columns - column < 6 ? columns - column : 6;
        nk_f32_t const *c_gradient_tile =
            (nk_f32_t const *)((nk_byte_t const *)c_gradient + row_first * c_gradient_stride) + column;
        for (nk_size_t depth_index = depth_first; depth_index < depth_end; depth_index += 16) {
            nk_size_t const live = depth_end - depth_index < 16 ? depth_end - depth_index : 16;
            nk_f16_t const *a_tile = (nk_f16_t const *)((nk_byte_t const *)a + row_first * a_stride) + depth_index;
            nk_f32_t *b_gradient_tile = (nk_f32_t *)((nk_byte_t *)b_gradient + column * b_gradient_stride) +
                                        depth_index;
            if (tile_rows == 6 && live == 16)
                nk_dots_gradients_tile_6x16_f16_haswell_(c_gradient_tile, c_gradient_stride, a_tile, a_stride,
                                                         reduction, b_gradient_tile, b_gradient_stride, 6, 16,
                                                         row_first);
            else
                nk_dots_gradients_tile_6x16_f16_haswell_(c_gradient_tile, c_gradient_stride, a_tile, a_stride,
                                                         reduction, b_gradient_tile, b_gradient_stride, tile_rows, live,
                                                         row_first);
        }
    }
}

/** dB = dCᵀ · A over F16 A, F32 throughout: depth blocks of 256 outside row blocks of 256, so
 *  every dB value sums its rows in order, starting from zero in the first row block. */
NUMKONG_INLINE void nk_dots_packed_gradients_f16_haswell_(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                          nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t depth, nk_size_t c_gradient_stride,
                                                          nk_size_t a_stride, nk_size_t b_gradient_stride) {
    if (rows == 0) nk_dots_zero_row_spans_haswell_(b_gradient, columns, b_gradient_stride, 0, depth * sizeof(nk_f32_t));
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 256) {
        nk_size_t const depth_end = depth - depth_first < 256 ? depth : depth_first + 256;
        for (nk_size_t row_first = 0; row_first < rows; row_first += 256)
            nk_dots_gradients_block_f16_haswell_(c_gradient, a, b_gradient, columns, row_first,
                                                 rows - row_first < 256 ? rows - row_first : 256, depth_first,
                                                 depth_end, c_gradient_stride, a_stride, b_gradient_stride);
    }
    // Outputs whose F32 sums left the range on the way sum again in F64, where products are exact
    for (nk_size_t column = 0; column < columns; ++column) {
        nk_f32_t *b_gradient_row = (nk_f32_t *)((nk_byte_t *)b_gradient + column * b_gradient_stride);
        if (!nk_dots_gradients_finite_serial_(b_gradient_row, depth))
            nk_dots_gradients_resum_f16_haswell_(c_gradient + column, c_gradient_stride, a, a_stride, rows, depth,
                                                 b_gradient_row);
    }
}

#pragma endregion Transposed Packs and Gradients

#if NUMKONG_TARGET_HASWELL
#if NUMKONG_FAMILY_DOTS

#if NUMKONG_DTYPE_F32
/*  F32 GEMM: depth_simd_dimensions = 4, as 4 f32s span 16 bytes for f32 → f64 upcast
 *  accumulation. */
nk_define_cross_pack_size_(dots, f32, haswell, f32, f32, /*norm_value_type=*/f64, /*depth_simd_dimensions=*/4,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f32, haswell)
nk_define_cross_pack_(dots, f32, haswell, f32, f32, nk_b256_vec_t, nk_load_b256_haswell_,
                      nk_partial_load_b32x8_haswell_, nk_store_b256_haswell_, nk_partial_store_b32x8_haswell_,
                      /*simd_width=*/8, /*norm_value_type=*/f64, nk_dots_reduce_sumsq_f32_haswell_,
                      /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f32, haswell, f32, f64, nk_b128_vec_t, nk_dot_f32x4_state_haswell_t, nk_b256_vec_t,
                           nk_dot_f32x4_init_haswell, nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_,
                           nk_dot_f32x4_update_haswell, nk_dot_f32x4_finalize_haswell, nk_store_b256_haswell_,
                           nk_partial_store_b64x4_haswell_,
                           /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f32, haswell, f32, f32, f64, nk_b128_vec_t, nk_dot_f32x4_state_haswell_t, nk_b256_vec_t,
                        nk_dot_f32x4_init_haswell, nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_,
                        nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_dot_f32x4_update_haswell,
                        nk_dot_f32x4_finalize_haswell, nk_store_b256_haswell_, nk_partial_store_b64x4_haswell_,
                        /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_F64
/* F64 GEMM: depth_simd_dimensions=4 (4 f64s = 32 bytes = AVX2 register width) */
nk_define_cross_pack_size_(dots, f64, haswell, f64, f64, /*norm_value_type=*/f64, /*depth_simd_dimensions=*/4,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f64, haswell)
nk_define_cross_pack_(dots, f64, haswell, f64, f64, nk_b256_vec_t, nk_load_b256_haswell_,
                      nk_partial_load_b64x4_haswell_, nk_store_b256_haswell_, nk_partial_store_b64x4_haswell_,
                      /*simd_width=*/4, /*norm_value_type=*/f64, nk_dots_reduce_sumsq_f64_haswell_,
                      /*depth_simd_dimensions=*/4,
                      /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f64, haswell, f64, f64, nk_b256_vec_t, nk_dot_f64x4_state_haswell_t, nk_b256_vec_t,
                           nk_dot_f64x4_init_haswell, nk_load_b256_haswell_, nk_partial_load_b64x4_haswell_,
                           nk_dot_f64x4_update_haswell, nk_dot_f64x4_finalize_haswell, nk_store_b256_haswell_,
                           nk_partial_store_b64x4_haswell_,
                           /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f64, haswell, f64, f64, f64, nk_b256_vec_t, nk_dot_f64x4_state_haswell_t, nk_b256_vec_t,
                        nk_dot_f64x4_init_haswell, nk_load_b256_haswell_, nk_partial_load_b64x4_haswell_,
                        nk_load_b256_haswell_, nk_partial_load_b64x4_haswell_, nk_dot_f64x4_update_haswell,
                        nk_dot_f64x4_finalize_haswell, nk_store_b256_haswell_, nk_partial_store_b64x4_haswell_,
                        /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_F16
/*  F16 GEMM: depth_simd_dimensions = 8, as 8 f16s span a 16-byte, 128-bit input, upcast to 8 f32s
 *  in 256 bits. */
nk_define_cross_pack_size_(dots, f16, haswell, f16, f32, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f16, haswell)
nk_define_cross_pack_(dots, f16, haswell, f16, f32, nk_b256_vec_t, nk_load_f16x8_to_f32x8_haswell_,
                      nk_partial_load_f16x8_to_f32x8_haswell_, nk_store_b256_haswell_, nk_partial_store_b32x8_haswell_,
                      /*simd_width=*/8, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_f16_haswell_,
                      /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f16, haswell, f16, f32, nk_b256_vec_t, nk_dot_through_f32_state_haswell_t_,
                           nk_b128_vec_t, nk_dot_through_f32_init_haswell_, nk_load_f16x8_to_f32x8_haswell_,
                           nk_partial_load_f16x8_to_f32x8_haswell_, nk_dot_through_f32_update_haswell_,
                           nk_dot_through_f32_finalize_haswell_, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f16, haswell, f16, f32, f32, nk_b256_vec_t, nk_dot_through_f32_state_haswell_t_,
                        nk_b128_vec_t, nk_dot_through_f32_init_haswell_, nk_load_f16x8_to_f32x8_haswell_,
                        nk_partial_load_f16x8_to_f32x8_haswell_, nk_load_b256_haswell_, nk_partial_load_b32x8_haswell_,
                        nk_dot_through_f32_update_haswell_, nk_dot_through_f32_finalize_haswell_,
                        nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_BF16
/*  BF16 GEMM: depth_simd_dimensions = 8, as 8 bf16s span a 16-byte, 128-bit input, upcast to 8 f32s
 *  in 256 bits. */
/* BF16 GEMM: depth_simd_dimensions=16, raw bf16 storage, unpack(zero, bf16) → f32 inline */
nk_define_cross_pack_size_(dots, bf16, haswell, bf16, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, bf16, haswell)
nk_define_cross_pack_(dots, bf16, haswell, bf16, bf16, nk_b256_vec_t, nk_load_b256_haswell_,
                      nk_partial_load_b16x16_haswell_, nk_store_b256_haswell_, nk_partial_store_b16x16_haswell_,
                      /*simd_width=*/16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_bf16_haswell_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, bf16, haswell, bf16, f32, nk_b256_vec_t, nk_dot_bf16x16_state_haswell_t, nk_b128_vec_t,
                           nk_dot_bf16x16_init_haswell, nk_load_b256_haswell_, nk_partial_load_b16x16_haswell_,
                           nk_dot_bf16x16_update_haswell, nk_dot_bf16x16_finalize_haswell, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, bf16, haswell, bf16, bf16, f32, nk_b256_vec_t, nk_dot_bf16x16_state_haswell_t,
                        nk_b128_vec_t, nk_dot_bf16x16_init_haswell, nk_load_b256_haswell_,
                        nk_partial_load_b16x16_haswell_, nk_load_b256_haswell_, nk_partial_load_b16x16_haswell_,
                        nk_dot_bf16x16_update_haswell, nk_dot_bf16x16_finalize_haswell, nk_store_b128_haswell_,
                        nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E4M3
/* E4M3 GEMM: depth_simd_dimensions=32 (byte-level batch; widen inside the update helper) */
nk_define_cross_pack_size_(dots, e4m3, haswell, e4m3, f32, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e4m3, haswell)
nk_define_cross_pack_(dots, e4m3, haswell, e4m3, f32, nk_b256_vec_t, nk_load_b256_haswell_,
                      nk_partial_load_b8x32_haswell_, nk_store_b256_haswell_, nk_partial_store_b8x32_haswell_,
                      /*simd_width=*/32, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e4m3_haswell_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e4m3, haswell, e4m3, f32, nk_b256_vec_t, nk_dot_through_f32_state_haswell_t_,
                           nk_b128_vec_t, nk_dot_through_f32_init_haswell_, nk_load_b256_haswell_,
                           nk_partial_load_b8x32_haswell_, nk_dot_e4m3x32_update_haswell_,
                           nk_dot_through_f32_finalize_haswell_, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e4m3, haswell, e4m3, f32, f32, nk_b256_vec_t, nk_dot_through_f32_state_haswell_t_,
                        nk_b128_vec_t, nk_dot_through_f32_init_haswell_, nk_load_b256_haswell_,
                        nk_partial_load_b8x32_haswell_, nk_load_b256_haswell_, nk_partial_load_b8x32_haswell_,
                        nk_dot_e4m3x32_update_haswell_, nk_dot_through_f32_finalize_haswell_, nk_store_b128_haswell_,
                        nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E5M2
/*  E5M2 GEMM: depth_simd_dimensions=8. Packing stores B as F16, every load widens to F32 for a
 *  plain FMA, and symmetric stays byte-batched. */
nk_define_cross_pack_size_(dots, e5m2, haswell, e5m2, f16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e5m2, haswell)
nk_define_cross_pack_(dots, e5m2, haswell, e5m2, f16, nk_b128_vec_t, nk_load_e5m2x8_to_f16x8_haswell_,
                      nk_partial_load_e5m2x8_to_f16x8_haswell_, nk_store_b128_haswell_, nk_partial_store_b16x8_serial_,
                      /*simd_width=*/8, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e5m2_haswell_,
                      /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e5m2, haswell, e5m2, f32, nk_b256_vec_t, nk_dot_through_f32_state_haswell_t_,
                           nk_b128_vec_t, nk_dot_through_f32_init_haswell_, nk_load_b256_haswell_,
                           nk_partial_load_b8x32_haswell_, nk_dot_e5m2x32_update_haswell_,
                           nk_dot_through_f32_finalize_haswell_, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e5m2, haswell, e5m2, f16, f32, nk_b256_vec_t, nk_dot_through_f32_state_haswell_t_,
                        nk_b128_vec_t, nk_dot_through_f32_init_haswell_, nk_load_e5m2x8_to_f32x8_haswell_,
                        nk_partial_load_e5m2x8_to_f32x8_haswell_, nk_load_f16x8_to_f32x8_haswell_,
                        nk_partial_load_f16x8_to_f32x8_haswell_, nk_dot_through_f32_update_haswell_,
                        nk_dot_through_f32_finalize_haswell_, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E2M3
/*  E2M3 GEMM via the integer LUT path: depth_simd_dimensions = 32, as 32 e2m3s span the 32 bytes of
 *  an AVX2 register. */
nk_define_cross_pack_size_(dots, e2m3, haswell, e2m3, e2m3, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e2m3, haswell)
nk_define_cross_pack_(dots, e2m3, haswell, e2m3, e2m3, nk_b256_vec_t, nk_load_b256_haswell_,
                      nk_partial_load_b8x32_haswell_, nk_store_b256_haswell_, nk_partial_store_b8x32_haswell_,
                      /*simd_width=*/32, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m3_haswell_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e2m3, haswell, e2m3, f32, nk_b256_vec_t, nk_dot_e2m3x32_state_haswell_t, nk_b128_vec_t,
                           nk_dot_e2m3x32_init_haswell, nk_load_b256_haswell_, nk_partial_load_b8x32_haswell_,
                           nk_dot_e2m3x32_update_haswell, nk_dot_e2m3x32_finalize_haswell, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e2m3, haswell, e2m3, e2m3, f32, nk_b256_vec_t, nk_dot_e2m3x32_state_haswell_t,
                        nk_b128_vec_t, nk_dot_e2m3x32_init_haswell, nk_load_b256_haswell_,
                        nk_partial_load_b8x32_haswell_, nk_load_b256_haswell_, nk_partial_load_b8x32_haswell_,
                        nk_dot_e2m3x32_update_haswell, nk_dot_e2m3x32_finalize_haswell, nk_store_b128_haswell_,
                        nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E2M1
/*  E2M1 GEMM via the integer LUT path: depth_simd_dimensions = 64, as 64 nibbles span the 32 bytes
 *  of an AVX2 register. */
nk_define_cross_pack_size_(dots, e2m1, haswell, e2m1x2, e2m1x2, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/64,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e2m1, haswell)
nk_define_cross_pack_(dots, e2m1, haswell, e2m1x2, e2m1x2, nk_b256_vec_t, nk_load_b256_haswell_,
                      nk_partial_load_b8x32_haswell_, nk_store_b256_haswell_, nk_partial_store_b8x32_haswell_,
                      /*simd_width=*/32, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m1_haswell_,
                      /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e2m1, haswell, e2m1x2, f32, nk_b256_vec_t, nk_dot_e2m1x64_state_haswell_t,
                           nk_b128_vec_t, nk_dot_e2m1x64_init_haswell, nk_load_b256_haswell_,
                           nk_partial_load_b4x64_serial_, nk_dot_e2m1x64_update_haswell,
                           nk_dot_e2m1x64_finalize_haswell, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, e2m1, haswell, e2m1x2, e2m1x2, f32, nk_b256_vec_t, nk_dot_e2m1x64_state_haswell_t,
                        nk_b128_vec_t, nk_dot_e2m1x64_init_haswell, nk_load_b256_haswell_,
                        nk_partial_load_b4x64_serial_, nk_load_b256_haswell_, nk_partial_load_b4x64_serial_,
                        nk_dot_e2m1x64_update_haswell, nk_dot_e2m1x64_finalize_haswell, nk_store_b128_haswell_,
                        nk_partial_store_b32x4_haswell_, /*depth_simd_dimensions=*/64,
                        /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_E3M2
/*  E3M2 GEMM via the integer LUT path: depth_simd_dimensions = 32, as 32 e3m2s span the 32 bytes of
 *  an AVX2 register. Every load decodes them into 2 registers of signed halfwords. */
nk_define_cross_pack_size_(dots, e3m2, haswell, e3m2, e3m2, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e3m2, haswell)
nk_define_cross_pack_(dots, e3m2, haswell, e3m2, e3m2, nk_b256_vec_t, nk_load_b256_haswell_,
                      nk_partial_load_b8x32_haswell_, nk_store_b256_haswell_, nk_partial_store_b8x32_haswell_,
                      /*simd_width=*/32, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e3m2_haswell_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e3m2, haswell, e3m2, f32, nk_b512_vec_t, nk_dot_e3m2x32_state_haswell_t, nk_b128_vec_t,
                           nk_dot_e3m2x32_init_haswell, nk_load_e3m2x32_to_i16x32_haswell_,
                           nk_partial_load_e3m2x32_to_i16x32_haswell_, nk_dot_e3m2x32_update_haswell,
                           nk_dot_e3m2x32_finalize_haswell, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e3m2, haswell, e3m2, e3m2, f32, nk_b512_vec_t, nk_dot_e3m2x32_state_haswell_t,
                        nk_b128_vec_t, nk_dot_e3m2x32_init_haswell, nk_load_e3m2x32_to_i16x32_haswell_,
                        nk_partial_load_e3m2x32_to_i16x32_haswell_, nk_load_e3m2x32_to_i16x32_haswell_,
                        nk_partial_load_e3m2x32_to_i16x32_haswell_, nk_dot_e3m2x32_update_haswell,
                        nk_dot_e3m2x32_finalize_haswell, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=16 (16 i8s = 16 bytes = 128-bit input) */
nk_define_cross_pack_size_(dots, i8, haswell, i8, i8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, i8, haswell)
nk_define_cross_pack_(dots, i8, haswell, i8, i8, nk_b128_vec_t, nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_,
                      nk_store_b128_haswell_, nk_partial_store_b8x16_haswell_,
                      /*simd_width=*/16,
                      /*norm_value_type=*/u32, nk_dots_reduce_sumsq_i8_haswell_, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, i8, haswell, i8, i32, nk_b128_vec_t, nk_dot_i8x16_state_haswell_t, nk_b128_vec_t,
                           nk_dot_i8x16_init_haswell, nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_,
                           nk_dot_i8x16_update_haswell, nk_dot_i8x16_finalize_haswell, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, i8, haswell, i8, i8, i32, nk_b128_vec_t, nk_dot_i8x16_state_haswell_t, nk_b128_vec_t,
                        nk_dot_i8x16_init_haswell, nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_,
                        nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_dot_i8x16_update_haswell,
                        nk_dot_i8x16_finalize_haswell, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=16 (16 u8s = 16 bytes = 128-bit input) */
nk_define_cross_pack_size_(dots, u8, haswell, u8, u8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u8, haswell)
nk_define_cross_pack_(dots, u8, haswell, u8, u8, nk_b128_vec_t, nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_,
                      nk_store_b128_haswell_, nk_partial_store_b8x16_haswell_,
                      /*simd_width=*/16,
                      /*norm_value_type=*/u32, nk_dots_reduce_sumsq_u8_haswell_, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u8, haswell, u8, u32, nk_b128_vec_t, nk_dot_u8x16_state_haswell_t, nk_b128_vec_t,
                           nk_dot_u8x16_init_haswell, nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_,
                           nk_dot_u8x16_update_haswell, nk_dot_u8x16_finalize_haswell, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, u8, haswell, u8, u8, u32, nk_b128_vec_t, nk_dot_u8x16_state_haswell_t, nk_b128_vec_t,
                        nk_dot_u8x16_init_haswell, nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_,
                        nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_dot_u8x16_update_haswell,
                        nk_dot_u8x16_finalize_haswell, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_I4
/*  I4 GEMM: depth_simd_dimensions=32 (32 nibbles = 16 bytes = 128-bit input)
 *  Note: dimensions_per_value=2 because 2 nibbles (i4 values) are packed per byte */
nk_define_cross_pack_size_(dots, i4, haswell, i4x2, i4x2, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, i4, haswell)
nk_define_cross_pack_(dots, i4, haswell, i4x2, i4x2, nk_b128_vec_t, nk_load_b128_haswell_,
                      nk_partial_load_b8x16_haswell_, nk_store_b128_haswell_, nk_partial_store_b8x16_haswell_,
                      /*simd_width=*/16, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_i4_haswell_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, i4, haswell, i4x2, i32, nk_b128_vec_t, nk_dot_i4x32_state_haswell_t, nk_b128_vec_t,
                           nk_dot_i4x32_init_haswell, nk_load_b128_haswell_, nk_partial_load_b4x32_serial_,
                           nk_dot_i4x32_update_haswell, nk_dot_i4x32_finalize_haswell, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, i4, haswell, i4x2, i4x2, i32, nk_b128_vec_t, nk_dot_i4x32_state_haswell_t, nk_b128_vec_t,
                        nk_dot_i4x32_init_haswell, nk_load_b128_haswell_, nk_partial_load_b4x32_serial_,
                        nk_load_b128_haswell_, nk_partial_load_b4x32_serial_, nk_dot_i4x32_update_haswell,
                        nk_dot_i4x32_finalize_haswell, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_U4
/*  U4 GEMM: depth_simd_dimensions=32 (32 nibbles = 16 bytes = 128-bit input)
 *  Note: dimensions_per_value=2 because 2 nibbles (u4 values) are packed per byte */
nk_define_cross_pack_size_(dots, u4, haswell, u4x2, u4x2, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u4, haswell)
nk_define_cross_pack_(dots, u4, haswell, u4x2, u4x2, nk_b128_vec_t, nk_load_b128_haswell_,
                      nk_partial_load_b8x16_haswell_, nk_store_b128_haswell_, nk_partial_store_b8x16_haswell_,
                      /*simd_width=*/16, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_u4_haswell_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u4, haswell, u4x2, u32, nk_b128_vec_t, nk_dot_u4x32_state_haswell_t, nk_b128_vec_t,
                           nk_dot_u4x32_init_haswell, nk_load_b128_haswell_, nk_partial_load_b4x32_serial_,
                           nk_dot_u4x32_update_haswell, nk_dot_u4x32_finalize_haswell, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, u4, haswell, u4x2, u4x2, u32, nk_b128_vec_t, nk_dot_u4x32_state_haswell_t, nk_b128_vec_t,
                        nk_dot_u4x32_init_haswell, nk_load_b128_haswell_, nk_partial_load_b4x32_serial_,
                        nk_load_b128_haswell_, nk_partial_load_b4x32_serial_, nk_dot_u4x32_update_haswell,
                        nk_dot_u4x32_finalize_haswell, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_U1
/* U1 GEMM: depth_simd_dimensions=128 (128 bits = 16 bytes) */
nk_define_cross_pack_size_(dots, u1, haswell, u1x8, u1x8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/128,
                           /*dimensions_per_value=*/8, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u1, haswell)
nk_define_cross_pack_(dots, u1, haswell, u1x8, u1x8, nk_b128_vec_t, nk_load_b128_haswell_,
                      nk_partial_load_b8x16_haswell_, nk_store_b128_haswell_, nk_partial_store_b8x16_haswell_,
                      /*simd_width=*/16, /*norm_value_type=*/u32, nk_dots_reduce_sum_u1_haswell_,
                      /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u1, haswell, u1x8, u32, nk_b128_vec_t, nk_dot_u1x128_state_haswell_t, nk_b128_vec_t,
                           nk_dot_u1x128_init_haswell, nk_load_b128_haswell_, nk_partial_load_b1x128_serial_,
                           nk_dot_u1x128_update_haswell, nk_dot_u1x128_finalize_haswell, nk_store_b128_haswell_,
                           nk_partial_store_b32x4_haswell_,
                           /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
nk_define_cross_packed_(dots, u1, haswell, u1x8, u1x8, u32, nk_b128_vec_t, nk_dot_u1x128_state_haswell_t, nk_b128_vec_t,
                        nk_dot_u1x128_init_haswell, nk_load_b128_haswell_, nk_partial_load_b1x128_serial_,
                        nk_load_b128_haswell_, nk_partial_load_b1x128_serial_, nk_dot_u1x128_update_haswell,
                        nk_dot_u1x128_finalize_haswell, nk_store_b128_haswell_, nk_partial_store_b32x4_haswell_,
                        /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_haswell(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_haswell_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/4, sizeof(nk_f32_t),
                                                                 columns_begin);
    nk_f32_t *packed = (nk_f32_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * values_stride);
    nk_dots_pack_transposed_b32_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u32_t *)packed,
                                         values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_reduce_sumsq_f32_haswell_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_haswell(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_haswell_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/8, sizeof(nk_f32_t),
                                                                 columns_begin);
    nk_f32_t *packed = (nk_f32_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = packed + columns * values_stride;
    // Each column lands as contiguous F16 at the start of its F32 row first, for the pack's norm.
    nk_dots_pack_transposed_b16_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u16_t *)packed,
                                         2 * values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++) {
        nk_f32_t *row = packed + column * values_stride;
        norms[column] = nk_dots_reduce_sumsq_f16_haswell_((nk_f16_t const *)row, depth, sizeof(nk_f16_t));
        nk_dots_widen_staged_f16_row_haswell_(row, depth);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_haswell(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                             nk_size_t b_stride, void *b_packed,
                                                             nk_size_t columns_begin, nk_size_t columns_end,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_haswell_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/16, sizeof(nk_bf16_t),
                                                                 columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_pack_transposed_b16_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u16_t *)packed,
                                         values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_reduce_sumsq_bf16_haswell_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_bf16_haswell(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                              nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                              nk_size_t depth, nk_size_t c_gradient_stride,
                                                              nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_dots_packed_gradients_bf16_haswell_(c_gradient, a, b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                                           b_gradient_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_f16_haswell(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                             nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t c_gradient_stride,
                                                             nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_dots_packed_gradients_f16_haswell_(c_gradient, a, b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                                          b_gradient_stride);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_DOTS_HASWELL_H
