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

#include "numkong/dot/haswell.h"    // `nk_dot_state_nvfp4x128_haswell_t`
#include "numkong/cast/haswell.h"   // `nk_partial_load_b32x8_haswell_`
#include "numkong/reduce/haswell.h" // `nk_reduce_moments_chunked_f32_haswell_`
#include "numkong/dots/serial.h"    // `nk_define_dots_pack_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "popcnt")
#endif

#pragma region Norms

NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f64_haswell_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f64_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f32_haswell_(nk_f32_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_reduce_moments_chunked_f32_haswell_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_f16_haswell_(nk_f16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f16_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_bf16_haswell_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_bf16_haswell_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e4m3_haswell_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e4m3_haswell_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e5m2_haswell_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e5m2_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m3_haswell_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e2m3_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m1_haswell_(nk_e2m1x2_t const *data, nk_size_t count, nk_size_t stride) {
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
        nk_b256_vec_t data_e2m1_vec;
        nk_size_t chunk = bytes < 32 ? bytes : 32;
        nk_partial_load_b8x32_haswell_(ptr, &data_e2m1_vec, chunk);
        __m256i low_u8x32 = _mm256_and_si256(data_e2m1_vec.ymm, mask_0f_u8x32);
        __m256i high_u8x32 = _mm256_and_si256(_mm256_srli_epi16(data_e2m1_vec.ymm, 4), mask_0f_u8x32);
        // An odd count leaves the last high nibble outside the row.
        if ((count & 1) && chunk == bytes) {
            nk_b256_vec_t keep_vec;
            keep_vec.ymm = mask_0f_u8x32;
            keep_vec.u8s[chunk - 1] = 0;
            high_u8x32 = _mm256_and_si256(high_u8x32, keep_vec.ymm);
        }
        squares_u64x4 = _mm256_add_epi64(
            squares_u64x4, _mm256_sad_epu8(_mm256_shuffle_epi8(squares_lut_u8x32, low_u8x32), zero_u8x32));
        squares_u64x4 = _mm256_add_epi64(
            squares_u64x4, _mm256_sad_epu8(_mm256_shuffle_epi8(squares_lut_u8x32, high_u8x32), zero_u8x32));
        ptr += chunk, bytes -= chunk;
    }
    return (nk_f32_t)(nk_u64_t)nk_reduce_add_i64x4_haswell_(squares_u64x4) * 0.25f;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e3m2_haswell_(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e3m2_haswell_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i8_haswell_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i8_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u8_haswell_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u8_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i4_haswell_(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i4_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u4_haswell_(nk_u4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u4_haswell_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sum_u1_haswell_(nk_u1x8_t const *data, nk_size_t count, nk_size_t stride) {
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
            rows_f32x8[row] = row < live ? _mm256_maskload_ps((nk_f32_t const *)nk_advance_bytes_const_(
                                                                  source, (depth_first + row) * source_stride),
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
            nk_b128_vec_t column_vec;
            column_vec.xmm = rows_i16x8[column];
            nk_partial_store_b16x8_haswell_(&column_vec, destination + column * destination_stride + depth_first, live);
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
NUMKONG_INLINE void nk_dots_widen_staged_row_f16_haswell_(nk_f32_t *row, nk_size_t depth) {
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
            c1_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride),
                                                    low_i32x8),
            c1_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 2)
            c2_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride),
                                                    low_i32x8),
            c2_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 3)
            c3_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride),
                                                    low_i32x8),
            c3_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 4)
            c4_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride),
                                                    low_i32x8),
            c4_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 5)
            c5_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride),
                                                    low_i32x8),
            c5_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + high_offset,
                                      high_i32x8);
    }
    for (nk_size_t step = 0; step < reduction; step++) {
        nk_bf16_t const *a_step = (nk_bf16_t const *)nk_advance_bytes_const_(a, step * a_stride);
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
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride), c1_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + 8, c1_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride), low_i32x8, c1_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + high_offset,
                                    high_i32x8, c1_high_f32x8);
    }
    if (rows > 2) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride), c2_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + 8, c2_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride), low_i32x8,
                                c2_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + high_offset,
                                    high_i32x8, c2_high_f32x8);
    }
    if (rows > 3) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride), c3_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + 8, c3_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride), low_i32x8,
                                c3_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + high_offset,
                                    high_i32x8, c3_high_f32x8);
    }
    if (rows > 4) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride), c4_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + 8, c4_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride), low_i32x8,
                                c4_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + high_offset,
                                    high_i32x8, c4_high_f32x8);
    }
    if (rows > 5) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride), c5_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + 8, c5_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride), low_i32x8,
                                c5_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + high_offset,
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
            c1_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride),
                                                    low_i32x8),
            c1_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 2)
            c2_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride),
                                                    low_i32x8),
            c2_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 3)
            c3_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride),
                                                    low_i32x8),
            c3_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 4)
            c4_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride),
                                                    low_i32x8),
            c4_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + high_offset,
                                      high_i32x8);
        if (rows > 5)
            c5_low_f32x8 = depth_live == 16
                               ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride))
                               : _mm256_maskload_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride),
                                                    low_i32x8),
            c5_high_f32x8 = depth_live == 16
                                ? _mm256_loadu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + 8)
                                : _mm256_maskload_ps(
                                      (nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + high_offset,
                                      high_i32x8);
    }
    for (nk_size_t step = 0; step < reduction; step++) {
        nk_f16_t const *a_step = (nk_f16_t const *)nk_advance_bytes_const_(a, step * a_stride);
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
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride), c1_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + 8, c1_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride), low_i32x8, c1_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, b_gradient_stride) + high_offset,
                                    high_i32x8, c1_high_f32x8);
    }
    if (rows > 2) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride), c2_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + 8, c2_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride), low_i32x8,
                                c2_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 2 * b_gradient_stride) + high_offset,
                                    high_i32x8, c2_high_f32x8);
    }
    if (rows > 3) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride), c3_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + 8, c3_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride), low_i32x8,
                                c3_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 3 * b_gradient_stride) + high_offset,
                                    high_i32x8, c3_high_f32x8);
    }
    if (rows > 4) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride), c4_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + 8, c4_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride), low_i32x8,
                                c4_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 4 * b_gradient_stride) + high_offset,
                                    high_i32x8, c4_high_f32x8);
    }
    if (rows > 5) {
        if (depth_live == 16)
            _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride), c5_low_f32x8),
                _mm256_storeu_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + 8, c5_high_f32x8);
        else
            _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride), low_i32x8,
                                c5_low_f32x8),
                _mm256_maskstore_ps((nk_f32_t *)nk_advance_bytes_(b_gradient, 5 * b_gradient_stride) + high_offset,
                                    high_i32x8, c5_high_f32x8);
    }
}

/** Splits each finite nonzero lane of @p values_f32x8 as
 *  @c nk_dots_gradients_split_f32_serial_ does. */
NUMKONG_INLINE __m256 nk_dots_rebased_split_f32x8_haswell_(__m256 values_f32x8, __m256i *exponent_i32x8) {
    __m256i const subnormal_i32x8 = _mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_castps_si256(values_f32x8), _mm256_set1_epi32(0x7F800000)), _mm256_setzero_si256());
    __m256i const bits_i32x8 = _mm256_castps_si256(_mm256_blendv_ps(
        values_f32x8, _mm256_mul_ps(values_f32x8, _mm256_set1_ps(0x1p64f)), _mm256_castsi256_ps(subnormal_i32x8)));
    *exponent_i32x8 = _mm256_sub_epi32(
        _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(bits_i32x8, 23), _mm256_set1_epi32(0xFF)),
                         _mm256_set1_epi32(126)),
        _mm256_and_si256(subnormal_i32x8, _mm256_set1_epi32(64)));
    return _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(bits_i32x8, _mm256_set1_epi32((int)0x807FFFFF)),
                                               _mm256_set1_epi32(0x3F000000)));
}

/** @c nk_dots_gradients_rebased_scan_serial_ over eight lanes of terms @p first_f32x8 times
 *  @p second_f32x8. */
NUMKONG_INLINE void nk_dots_rebased_scan_f32x8_haswell_(__m256 first_f32x8, __m256 second_f32x8, __m256i *classes_i32x8,
                                                        __m256i *exponent_i32x8) {
    __m256i const infinity_i32x8 = _mm256_set1_epi32(0x7F800000), zero_i32x8 = _mm256_setzero_si256();
    __m256i const first_bits_i32x8 = _mm256_castps_si256(first_f32x8);
    __m256i const second_bits_i32x8 = _mm256_castps_si256(second_f32x8);
    __m256i const first_magnitude_i32x8 = _mm256_and_si256(first_bits_i32x8, _mm256_set1_epi32(0x7FFFFFFF));
    __m256i const second_magnitude_i32x8 = _mm256_and_si256(second_bits_i32x8, _mm256_set1_epi32(0x7FFFFFFF));
    __m256i const first_infinite_i32x8 = _mm256_cmpeq_epi32(first_magnitude_i32x8, infinity_i32x8);
    __m256i const second_infinite_i32x8 = _mm256_cmpeq_epi32(second_magnitude_i32x8, infinity_i32x8);
    __m256i const undefined_i32x8 = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpgt_epi32(first_magnitude_i32x8, infinity_i32x8),
                        _mm256_cmpgt_epi32(second_magnitude_i32x8, infinity_i32x8)),
        _mm256_or_si256(
            _mm256_and_si256(first_infinite_i32x8, _mm256_cmpeq_epi32(second_magnitude_i32x8, zero_i32x8)),
            _mm256_and_si256(second_infinite_i32x8, _mm256_cmpeq_epi32(first_magnitude_i32x8, zero_i32x8))));
    __m256i const negative_i32x8 = _mm256_srai_epi32(_mm256_xor_si256(first_bits_i32x8, second_bits_i32x8), 31);
    __m256i const infinite_class_i32x8 = _mm256_and_si256(
        _mm256_or_si256(first_infinite_i32x8, second_infinite_i32x8),
        _mm256_add_epi32(_mm256_set1_epi32(2), _mm256_and_si256(negative_i32x8, _mm256_set1_epi32(2))));
    *classes_i32x8 = _mm256_or_si256(
        *classes_i32x8, _mm256_or_si256(_mm256_and_si256(undefined_i32x8, _mm256_set1_epi32(1)), infinite_class_i32x8));
    __m256i const finite_i32x8 = _mm256_and_si256(
        _mm256_and_si256(_mm256_cmpgt_epi32(first_magnitude_i32x8, zero_i32x8),
                         _mm256_cmpgt_epi32(infinity_i32x8, first_magnitude_i32x8)),
        _mm256_and_si256(_mm256_cmpgt_epi32(second_magnitude_i32x8, zero_i32x8),
                         _mm256_cmpgt_epi32(infinity_i32x8, second_magnitude_i32x8)));
    __m256i first_exponent_i32x8, second_exponent_i32x8;
    nk_dots_rebased_split_f32x8_haswell_(first_f32x8, &first_exponent_i32x8);
    nk_dots_rebased_split_f32x8_haswell_(second_f32x8, &second_exponent_i32x8);
    __m256i const product_exponent_i32x8 = _mm256_add_epi32(first_exponent_i32x8, second_exponent_i32x8);
    *exponent_i32x8 = _mm256_blendv_epi8(*exponent_i32x8, _mm256_max_epi32(*exponent_i32x8, product_exponent_i32x8),
                                         finite_i32x8);
}

/** @c nk_dots_gradients_rebased_add_serial_ over eight lanes of terms @p first_f32x8 times
 *  @p second_f32x8. */
NUMKONG_INLINE __m256 nk_dots_rebased_add_f32x8_haswell_(__m256 first_f32x8, __m256 second_f32x8,
                                                         __m256i exponent_i32x8, __m256 sum_f32x8) {
    __m256i first_exponent_i32x8, second_exponent_i32x8;
    __m256 const first_mantissa_f32x8 = nk_dots_rebased_split_f32x8_haswell_(first_f32x8, &first_exponent_i32x8);
    __m256 const second_mantissa_f32x8 = nk_dots_rebased_split_f32x8_haswell_(second_f32x8, &second_exponent_i32x8);
    __m256i const product_exponent_i32x8 = _mm256_add_epi32(first_exponent_i32x8, second_exponent_i32x8);
    __m256i const shift_i32x8 = _mm256_sub_epi32(product_exponent_i32x8, exponent_i32x8);
    __m256i const lifted_i32x8 = _mm256_max_epi32(_mm256_add_epi32(shift_i32x8, _mm256_set1_epi32(126)),
                                                  _mm256_set1_epi32(-24));
    __m256 const rebased_first_f32x8 = _mm256_mul_ps(
        _mm256_castsi256_ps(
            _mm256_add_epi32(_mm256_castps_si256(first_mantissa_f32x8), _mm256_slli_epi32(lifted_i32x8, 23))),
        _mm256_set1_ps(0x1p-126f));
    __m256 const live_f32x8 = _mm256_and_ps(_mm256_cmp_ps(first_f32x8, _mm256_setzero_ps(), _CMP_NEQ_UQ),
                                            _mm256_cmp_ps(second_f32x8, _mm256_setzero_ps(), _CMP_NEQ_UQ));
    return _mm256_fmadd_ps(_mm256_and_ps(rebased_first_f32x8, live_f32x8), second_mantissa_f32x8, sum_f32x8);
}

/** Writes the rebased sum of @c nk_dots_gradients_rebased_f32_serial_ from each lane to the
 *  matching one of the first @p live outputs at @p b_gradient that is infinite or NaN. */
NUMKONG_INLINE void nk_dots_rebased_store_f32x8_haswell_(__m256 sum_f32x8, __m256i exponent_i32x8,
                                                         __m256i classes_i32x8, nk_f32_t *b_gradient, nk_size_t live) {
    nk_b256_vec_t sum_vec, exponent_vec, classes_vec;
    sum_vec.ymm_ps = sum_f32x8, exponent_vec.ymm = exponent_i32x8, classes_vec.ymm = classes_i32x8;
    for (nk_size_t lane = 0; lane != live; ++lane) {
        if (nk_dots_gradients_finite_serial_(b_gradient + lane, 1)) continue;
        nk_dots_gradients_rebased_serial_t const rebased = {sum_vec.f32s[lane], exponent_vec.i32s[lane],
                                                            classes_vec.u32s[lane]};
        b_gradient[lane] = nk_dots_gradients_rebased_f32_serial_(&rebased);
    }
}

/** Widens the first @p live of at most 8 BF16 values at @p source to F32, zero past them. */
NUMKONG_INLINE __m256 nk_dots_rebased_load_bf16x8_haswell_(void const *source, nk_size_t live) {
    nk_b128_vec_t values_vec;
    nk_partial_load_b16x8_haswell_(source, &values_vec, live);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(values_vec.xmm), 16));
}

/** Widens the first @p live of at most 8 F16 values at @p source to F32, zero past them. */
NUMKONG_INLINE __m256 nk_dots_rebased_load_f16x8_haswell_(void const *source, nk_size_t live) {
    nk_b128_vec_t values_vec;
    nk_partial_load_b16x8_haswell_(source, &values_vec, live);
    return _mm256_cvtph_ps(values_vec.xmm);
}

/** @c nk_dots_gradients_rebase_row_bf16_serial_ eight depth values at a time: each lane sums
 *  its rows in order with the same operations, so the outputs match it bit for bit. */
NUMKONG_INLINE void nk_dots_gradients_rebase_row_bf16_haswell_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                               nk_bf16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                               nk_size_t depth, nk_f32_t *b_gradient) {
    if (nk_dots_gradients_finite_serial_(b_gradient, depth)) return;
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 8) {
        nk_size_t const live = depth - depth_index < 8 ? depth - depth_index : 8;
        if (nk_dots_gradients_finite_serial_(b_gradient + depth_index, live)) continue;
        nk_byte_t const *a_column = (nk_byte_t const *)(a + depth_index), *c_column = (nk_byte_t const *)c_gradient;
        __m256i classes_i32x8 = _mm256_setzero_si256(), exponent_i32x8 = _mm256_set1_epi32(-(1 << 30));
        __m256 sum_f32x8 = _mm256_setzero_ps();
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_rebased_scan_f32x8_haswell_(
                _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_bf16x8_haswell_(a_column + row * a_stride, live), &classes_i32x8, &exponent_i32x8);
        for (nk_size_t row = 0; row < rows; ++row)
            sum_f32x8 = nk_dots_rebased_add_f32x8_haswell_(
                _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_bf16x8_haswell_(a_column + row * a_stride, live), exponent_i32x8, sum_f32x8);
        nk_dots_rebased_store_f32x8_haswell_(sum_f32x8, exponent_i32x8, classes_i32x8, b_gradient + depth_index, live);
    }
}

/** The F16 twin of @c nk_dots_gradients_rebase_row_bf16_haswell_. */
NUMKONG_INLINE void nk_dots_gradients_rebase_row_f16_haswell_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                              nk_f16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                              nk_size_t depth, nk_f32_t *b_gradient) {
    if (nk_dots_gradients_finite_serial_(b_gradient, depth)) return;
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 8) {
        nk_size_t const live = depth - depth_index < 8 ? depth - depth_index : 8;
        if (nk_dots_gradients_finite_serial_(b_gradient + depth_index, live)) continue;
        nk_byte_t const *a_column = (nk_byte_t const *)(a + depth_index), *c_column = (nk_byte_t const *)c_gradient;
        __m256i classes_i32x8 = _mm256_setzero_si256(), exponent_i32x8 = _mm256_set1_epi32(-(1 << 30));
        __m256 sum_f32x8 = _mm256_setzero_ps();
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_rebased_scan_f32x8_haswell_(
                _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_f16x8_haswell_(a_column + row * a_stride, live), &classes_i32x8, &exponent_i32x8);
        for (nk_size_t row = 0; row < rows; ++row)
            sum_f32x8 = nk_dots_rebased_add_f32x8_haswell_(
                _mm256_set1_ps(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_f16x8_haswell_(a_column + row * a_stride, live), exponent_i32x8, sum_f32x8);
        nk_dots_rebased_store_f32x8_haswell_(sum_f32x8, exponent_i32x8, classes_i32x8, b_gradient + depth_index, live);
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
            (nk_f32_t const *)nk_advance_bytes_const_(c_gradient, row_first * c_gradient_stride) + column;
        for (nk_size_t depth_index = depth_first; depth_index < depth_end; depth_index += 16) {
            nk_size_t const live = depth_end - depth_index < 16 ? depth_end - depth_index : 16;
            nk_bf16_t const *a_tile = (nk_bf16_t const *)nk_advance_bytes_const_(a, row_first * a_stride) + depth_index;
            nk_f32_t *b_gradient_tile = (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride) +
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
    for (nk_size_t column = 0; column < columns; ++column)
        nk_dots_gradients_rebase_row_bf16_haswell_(
            c_gradient + column, c_gradient_stride, a, a_stride, rows, depth,
            (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride));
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
            (nk_f32_t const *)nk_advance_bytes_const_(c_gradient, row_first * c_gradient_stride) + column;
        for (nk_size_t depth_index = depth_first; depth_index < depth_end; depth_index += 16) {
            nk_size_t const live = depth_end - depth_index < 16 ? depth_end - depth_index : 16;
            nk_f16_t const *a_tile = (nk_f16_t const *)nk_advance_bytes_const_(a, row_first * a_stride) + depth_index;
            nk_f32_t *b_gradient_tile = (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride) +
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
    for (nk_size_t column = 0; column < columns; ++column)
        nk_dots_gradients_rebase_row_f16_haswell_(
            c_gradient + column, c_gradient_stride, a, a_stride, rows, depth,
            (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride));
}

#pragma endregion Transposed Packs and Gradients

/*  NVFP4 and MXFP4 packs and panels hold codes as doubled signed bytes, every 64 dimensions as 32
 *  even elements then 32 odd ones, so plain loads fill the streaming kit's 128-value operand, and
 *  one scale byte per block, which the loader decodes; Sierra, Icelake, Skylake and Diamond read
 *  the same packs. */
#pragma region Block Scaled Floats

/** 32 code bytes, 64 elements, as doubled signed bytes: even elements in the first register and
 *  odd ones in the second. */
NUMKONG_INLINE void nk_load_e2m1x64_to_i8x64_haswell_(void const *codes, nk_b512_vec_t *destination) {
    __m256i const lut_i8x32 = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, //
                                               0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const codes_u8x32 = _mm256_loadu_si256((__m256i const *)codes);
    destination->ymms[0] = _mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(codes_u8x32, nibble_mask_u8x32));
    destination->ymms[1] = _mm256_shuffle_epi8(lut_i8x32,
                                               _mm256_and_si256(_mm256_srli_epi16(codes_u8x32, 4), nibble_mask_u8x32));
}

/** The first @p n code bytes of a 64-element step, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m1x64_to_i8x64_haswell_(void const *codes, nk_b512_vec_t *destination,
                                                              nk_size_t n) {
    nk_b256_vec_t codes_vec;
    nk_partial_load_b8x32_haswell_(codes, &codes_vec, n);
    nk_load_e2m1x64_to_i8x64_haswell_(&codes_vec, destination);
}

/** Loads 64 bytes into two YMM registers. */
NUMKONG_INLINE void nk_load_b512_haswell_(void const *source, nk_b512_vec_t *destination) {
    destination->ymms[0] = _mm256_loadu_si256((__m256i const *)source);
    destination->ymms[1] = _mm256_loadu_si256((__m256i const *)source + 1);
}

NUMKONG_INLINE void nk_store_b512_haswell_(nk_b512_vec_t const *source, void *destination) {
    _mm256_storeu_si256((__m256i *)destination, source->ymms[0]);
    _mm256_storeu_si256((__m256i *)destination + 1, source->ymms[1]);
}

/** Stores a tail step whole, even elements then odd ones: both halves hold lanes of every code
 *  byte, the rest the zeros missing codes decode to, and pack rows span whole steps. */
NUMKONG_INLINE void nk_partial_store_i8x64_haswell_(nk_b512_vec_t const *source, void *destination, nk_size_t n) {
    nk_unused_(n);
    nk_store_b512_haswell_(source, destination);
}

/** Loads 8 E4M3 codes as F16, which holds every E4M3 value exactly, for a pack to store. */
NUMKONG_INLINE void nk_load_e4m3x8_to_f16x8_haswell_(void const *source, nk_b128_vec_t *destination) {
    destination->xmm = _mm256_cvtps_ph(nk_e4m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)source)),
                                       _MM_FROUND_TO_NEAREST_INT);
}

NUMKONG_INLINE void nk_partial_load_e4m3x8_to_f16x8_haswell_(void const *source, nk_b128_vec_t *destination,
                                                             nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_haswell_(source, &codes_vec, n);
    destination->xmm = _mm256_cvtps_ph(nk_e4m3x8_to_f32x8_haswell_(codes_vec.xmm), _MM_FROUND_TO_NEAREST_INT);
}

/** Element @p index of an NVFP4 pack row in this layout, exactly, for the exact path. */
NUMKONG_INLINE nk_f32_t nk_e2m1_pack_load_f32_haswell_(nk_u8_t const *row, nk_size_t index) {
    nk_size_t const within = index % 64;
    nk_i8_t const *lanes = (nk_i8_t const *)row;
    return 0.5f * lanes[index - within + (within & 1) * 32 + within / 2];
}

nk_define_dots_recompute_block_scaled_(nk_dots_recompute_nvfp4_haswell_, nk_nvfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_pack_load_f32_haswell_, nk_ue4m3_split_serial_, /*block_size=*/16)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp4_haswell_, nk_mxfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_pack_load_f32_haswell_, nk_ue8m0_split_serial_, /*block_size=*/32)

/** One 128-element step of a pack or panel, @p offset in dims, into the kit's operand. */
NUMKONG_INLINE void nk_load_scaled_nvfp4x128_haswell_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                      nk_dot_operand_nvfp4x128_haswell_t *destination) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    destination->low_i8x32[0] = _mm256_loadu_si256((__m256i const *)source);
    destination->high_i8x32[0] = _mm256_loadu_si256((__m256i const *)(source + 32));
    destination->low_i8x32[1] = _mm256_loadu_si256((__m256i const *)(source + 64));
    destination->high_i8x32[1] = _mm256_loadu_si256((__m256i const *)(source + 96));
    // Staged scales sit right before the scale bytes, last block first
    __m256 const staged_f32x8 = _mm256_loadu_ps((nk_f32_t const *)(scales - sizeof(nk_f32_t) * (offset / 16 + 8)));
    destination->scales_f32x8 = _mm256_mul_ps(
        _mm256_permutevar8x32_ps(staged_f32x8, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)), _mm256_set1_ps(0x1p-8f));
}

/** Starts a sum at @p seed, the partial an earlier depth chunk stored, held at 2⁻¹⁴ as the kit
 *  holds its sums. */
NUMKONG_INLINE void nk_dot_init_scaled_nvfp4x128_haswell_(nk_dot_state_nvfp4x128_haswell_t *state, nk_f32_t seed) {
    state->sum_f32x8 = _mm256_setr_ps(seed * 0x1p-14f, 0, 0, 0, 0, 0, 0, 0);
}

NUMKONG_INLINE void nk_dot_update_scaled_nvfp4x128_haswell_(nk_dot_state_nvfp4x128_haswell_t *state,
                                                            nk_dot_operand_nvfp4x128_haswell_t a,
                                                            nk_dot_operand_nvfp4x128_haswell_t b) {
    nk_dot_update_nvfp4x128_haswell(state, a, b, 0, 128);
}

NUMKONG_INLINE void nk_dot_reduce_scaled_nvfp4x128_haswell_(                                          //
    nk_dot_state_nvfp4x128_haswell_t const *state_a, nk_dot_state_nvfp4x128_haswell_t const *state_b, //
    nk_dot_state_nvfp4x128_haswell_t const *state_c, nk_dot_state_nvfp4x128_haswell_t const *state_d, //
    nk_b128_vec_t *result) {
    nk_dot_finalize_nvfp4x128_haswell(state_a, state_b, state_c, state_d, 0, result);
}

/*  MX operands of one block of a pack or panel: E2M3 bytes times eight, E3M2 halfwords times
 *  sixteen, or FP8 values held as F16, each with its block's staged scale in every lane; updates
 *  sum a block exactly or in F32 and flush it once with the scale product. */

/** 32 E2M3 codes as their values times eight in signed bytes, for packs and panels to store. */
NUMKONG_INLINE void nk_load_e2m3x32_to_i8x32_haswell_(void const *source, nk_b256_vec_t *destination) {
    __m256i const codes_u8x32 = _mm256_loadu_si256((__m256i const *)source);
    __m256i const low_lut_i8x32 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, //
                                                   0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m256i const high_lut_i8x32 = _mm256_setr_epi8(16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, //
                                                    16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60);
    __m256i const index_u8x32 = _mm256_and_si256(codes_u8x32, _mm256_set1_epi8(0x0F));
    __m256i const high_bit_u8x32 = _mm256_set1_epi8(0x10), sign_bit_u8x32 = _mm256_set1_epi8(0x20);
    __m256i const magnitude_i8x32 = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(low_lut_i8x32, index_u8x32), _mm256_shuffle_epi8(high_lut_i8x32, index_u8x32),
        _mm256_cmpeq_epi8(_mm256_and_si256(codes_u8x32, high_bit_u8x32), high_bit_u8x32));
    destination->ymm = _mm256_blendv_epi8(
        magnitude_i8x32, _mm256_sub_epi8(_mm256_setzero_si256(), magnitude_i8x32),
        _mm256_cmpeq_epi8(_mm256_and_si256(codes_u8x32, sign_bit_u8x32), sign_bit_u8x32));
}

/** The first @p n of 32 E2M3 codes, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m3x32_to_i8x32_haswell_(void const *source, nk_b256_vec_t *destination,
                                                              nk_size_t n) {
    nk_b256_vec_t codes_vec;
    nk_partial_load_b8x32_haswell_(source, &codes_vec, n);
    nk_load_e2m3x32_to_i8x32_haswell_(&codes_vec, destination);
}

/** One MX block of 32 E2M3 values times eight as signed bytes. */
typedef struct nk_dot_operand_scaled_e2m3x32_haswell_t {
    __m256i values_i8x32;
    __m256 scales_f32x8;
} nk_dot_operand_scaled_e2m3x32_haswell_t;

/** One MX block of 32 E3M2 values times sixteen as signed halfwords. */
typedef struct nk_dot_operand_scaled_e3m2x32_haswell_t {
    __m256i values_i16x16[2];
    __m256 scales_f32x8;
} nk_dot_operand_scaled_e3m2x32_haswell_t;

/** One MX block of 32 FP8 values widened from F16 to F32. */
typedef struct nk_dot_operand_scaled_f32x32_haswell_t {
    __m256 values_f32x8[4];
    __m256 scales_f32x8;
} nk_dot_operand_scaled_f32x32_haswell_t;

NUMKONG_INLINE void nk_load_scaled_mxfp6e2m3x32_haswell_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                         nk_dot_operand_scaled_e2m3x32_haswell_t *destination) {
    destination->values_i8x32 = _mm256_loadu_si256((__m256i const *)((nk_i8_t const *)values + offset));
    destination->scales_f32x8 = _mm256_set1_ps(nk_f32_staged_scale_(scales, offset / 32));
}

NUMKONG_INLINE void nk_load_scaled_mxfp6e3m2x32_haswell_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                         nk_dot_operand_scaled_e3m2x32_haswell_t *destination) {
    nk_i16_t const *source = (nk_i16_t const *)values + offset;
    destination->values_i16x16[0] = _mm256_loadu_si256((__m256i const *)source);
    destination->values_i16x16[1] = _mm256_loadu_si256((__m256i const *)(source + 16));
    destination->scales_f32x8 = _mm256_set1_ps(nk_f32_staged_scale_(scales, offset / 32));
}

/** One MX block of an FP8 pack or panel held as F16, E4M3 and E5M2 alike. */
NUMKONG_INLINE void nk_load_scaled_f16x32_haswell_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                   nk_dot_operand_scaled_f32x32_haswell_t *destination) {
    nk_u16_t const *source = (nk_u16_t const *)values + offset;
    destination->values_f32x8[0] = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)source));
    destination->values_f32x8[1] = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(source + 8)));
    destination->values_f32x8[2] = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(source + 16)));
    destination->values_f32x8[3] = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(source + 24)));
    destination->scales_f32x8 = _mm256_set1_ps(nk_f32_staged_scale_(scales, offset / 32));
}

/** One 128-element step of an MXFP4 pack or panel, @p offset in dims, into the NVFP4 kit's operand:
 *  each block's staged scale, halved for the doubled codes, fills the two slots of its halves. */
NUMKONG_INLINE void nk_load_scaled_mxfp4x128_haswell_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                      nk_dot_operand_nvfp4x128_haswell_t *destination) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    destination->low_i8x32[0] = _mm256_loadu_si256((__m256i const *)source);
    destination->high_i8x32[0] = _mm256_loadu_si256((__m256i const *)(source + 32));
    destination->low_i8x32[1] = _mm256_loadu_si256((__m256i const *)(source + 64));
    destination->high_i8x32[1] = _mm256_loadu_si256((__m256i const *)(source + 96));
    // Staged scales sit right before the scale bytes, last block first
    __m128 const staged_f32x4 = _mm_loadu_ps((nk_f32_t const *)(scales - sizeof(nk_f32_t) * (offset / 32 + 4)));
    destination->scales_f32x8 = _mm256_mul_ps(
        _mm256_permutevar8x32_ps(_mm256_castps128_ps256(staged_f32x4), _mm256_setr_epi32(3, 3, 2, 2, 1, 1, 0, 0)),
        _mm256_set1_ps(0.5f));
}

/** Starts an F32 sum at @p seed, the raw partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_f32_haswell_(nk_dot_state_through_f32_haswell_t_ *state, nk_f32_t seed) {
    state->sum_f32x8 = _mm256_setr_ps(seed, 0, 0, 0, 0, 0, 0, 0);
}

/** Four F32 sums with their lanes added. */
NUMKONG_INLINE void nk_dot_reduce_scaled_f32_haswell_(                                                      //
    nk_dot_state_through_f32_haswell_t_ const *state_a, nk_dot_state_through_f32_haswell_t_ const *state_b, //
    nk_dot_state_through_f32_haswell_t_ const *state_c, nk_dot_state_through_f32_haswell_t_ const *state_d, //
    nk_b128_vec_t *result) {
    nk_dot_finalize_through_f32_haswell_(state_a, state_b, state_c, state_d, 0, result);
}

/** Starts an MXFP4 sum at @p seed, the partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_mxfp4x128_haswell_(nk_dot_state_nvfp4x128_haswell_t *state, nk_f32_t seed) {
    state->sum_f32x8 = _mm256_setr_ps(seed, 0, 0, 0, 0, 0, 0, 0);
}

/** Four MXFP4 sums with their lanes added; halved scales already took the doubled codes back. */
NUMKONG_INLINE void nk_dot_reduce_scaled_mxfp4x128_haswell_(                                          //
    nk_dot_state_nvfp4x128_haswell_t const *state_a, nk_dot_state_nvfp4x128_haswell_t const *state_b, //
    nk_dot_state_nvfp4x128_haswell_t const *state_c, nk_dot_state_nvfp4x128_haswell_t const *state_d, //
    nk_b128_vec_t *result) {
    __m256 const ab_f32x8 = _mm256_hadd_ps(state_a->sum_f32x8, state_b->sum_f32x8);
    __m256 const cd_f32x8 = _mm256_hadd_ps(state_c->sum_f32x8, state_d->sum_f32x8);
    __m256 const abcd_f32x8 = _mm256_hadd_ps(ab_f32x8, cd_f32x8);
    result->xmm_ps = _mm_add_ps(_mm256_castps256_ps128(abcd_f32x8), _mm256_extractf128_ps(abcd_f32x8, 1));
}

/** One E2M3 block: VPMADDUBSW pairs reach 7,200 and VPMADDWD gives lane j eight products, flushed
 *  with the scale product, the 64 the two lifts put in taken back after it. */
NUMKONG_INLINE void nk_dot_update_scaled_e2m3x32_haswell_(nk_dot_state_through_f32_haswell_t_ *state,
                                                          nk_dot_operand_scaled_e2m3x32_haswell_t a,
                                                          nk_dot_operand_scaled_e2m3x32_haswell_t b) {
    __m256i const pairs_i16x16 = _mm256_maddubs_epi16(_mm256_abs_epi8(a.values_i8x32),
                                                      _mm256_sign_epi8(b.values_i8x32, a.values_i8x32));
    __m256i const sums_i32x8 = _mm256_madd_epi16(pairs_i16x16, _mm256_set1_epi16(1));
    __m256 const scales_f32x8 = _mm256_mul_ps(_mm256_mul_ps(a.scales_f32x8, b.scales_f32x8), _mm256_set1_ps(0x1p-6f));
    state->sum_f32x8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums_i32x8), scales_f32x8, state->sum_f32x8);
}

/** One E3M2 block: VPMADDWD pairs reach 401,408, exact in F32, and the 256 the two lifts put in
 *  comes back out after the scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_e3m2x32_haswell_(nk_dot_state_through_f32_haswell_t_ *state,
                                                          nk_dot_operand_scaled_e3m2x32_haswell_t a,
                                                          nk_dot_operand_scaled_e3m2x32_haswell_t b) {
    __m256i const sums_i32x8 = _mm256_add_epi32(_mm256_madd_epi16(a.values_i16x16[0], b.values_i16x16[0]),
                                                _mm256_madd_epi16(a.values_i16x16[1], b.values_i16x16[1]));
    __m256 const scales_f32x8 = _mm256_mul_ps(_mm256_mul_ps(a.scales_f32x8, b.scales_f32x8), _mm256_set1_ps(0x1p-8f));
    state->sum_f32x8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums_i32x8), scales_f32x8, state->sum_f32x8);
}

/** One FP8 block summed in F32 and flushed once with its scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_f32x32_haswell_(nk_dot_state_through_f32_haswell_t_ *state,
                                                         nk_dot_operand_scaled_f32x32_haswell_t a,
                                                         nk_dot_operand_scaled_f32x32_haswell_t b) {
    __m256 block_f32x8 = _mm256_mul_ps(a.values_f32x8[0], b.values_f32x8[0]);
    block_f32x8 = _mm256_fmadd_ps(a.values_f32x8[1], b.values_f32x8[1], block_f32x8);
    block_f32x8 = _mm256_fmadd_ps(a.values_f32x8[2], b.values_f32x8[2], block_f32x8);
    block_f32x8 = _mm256_fmadd_ps(a.values_f32x8[3], b.values_f32x8[3], block_f32x8);
    state->sum_f32x8 = _mm256_fmadd_ps(block_f32x8, _mm256_mul_ps(a.scales_f32x8, b.scales_f32x8), state->sum_f32x8);
}

/*  Elements of MX pack rows, exactly, for the exact paths: E2M3 bytes times eight and E3M2
 *  halfwords times sixteen in element order, and FP8 values held as F16. */

NUMKONG_INLINE nk_f32_t nk_e2m3_pack_load_f32_haswell_(nk_u8_t const *row, nk_size_t index) {
    nk_i8_t const *values = (nk_i8_t const *)row;
    return 0.125f * values[index];
}

NUMKONG_INLINE nk_f32_t nk_e3m2_pack_load_f32_haswell_(nk_u8_t const *row, nk_size_t index) {
    return 0.0625f * (nk_i16_t)(*(nk_u16_unaligned_t const *)(row + index * sizeof(nk_i16_t)));
}

NUMKONG_INLINE nk_f32_t nk_f16_load_f32_haswell_(nk_u8_t const *row, nk_size_t index) {
    return _cvtsh_ss(*(nk_u16_unaligned_t const *)(row + index * sizeof(nk_f16_t)));
}

nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e2m3_haswell_, nk_mxfp6e2m3_k, nk_e2m3_load_f32_serial_,
                                       nk_e2m3_pack_load_f32_haswell_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e3m2_haswell_, nk_mxfp6e3m2_k, nk_e3m2_load_f32_serial_,
                                       nk_e3m2_pack_load_f32_haswell_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e4m3_haswell_, nk_mxfp8e4m3_k, nk_e4m3_load_f32_serial_,
                                       nk_f16_load_f32_haswell_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e5m2_haswell_, nk_mxfp8e5m2_k, nk_e5m2_load_f32_serial_,
                                       nk_f16_load_f32_haswell_, nk_ue8m0_split_serial_, /*block_size=*/32)

#pragma endregion Block Scaled Floats

/** @c nk_dot_update_bf16x16_haswell for tiles, whose sum goes through memory under Clang: with 16
 *  sums in 16 registers it otherwise interleaves the rows' two FMAs and spills each sum twice. */
NUMKONG_INLINE void nk_dots_tile_update_bf16x16_haswell_(nk_dot_state_bf16x16_haswell_t *state, nk_b256_vec_t a,
                                                         nk_b256_vec_t b, nk_size_t depth_offset,
                                                         nk_size_t active_dimensions) {
    nk_dot_update_bf16x16_haswell(state, a, b, depth_offset, active_dimensions);
#if defined(__clang__)
    __asm__ __volatile__("" : "+m"(*state));
#endif
}

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F32
nk_define_dots_pack_(nk_dots_pack_f32_haswell_, nk_f32_k, nk_f32_t, nk_f32_t, nk_f64_t, nk_b256_vec_t,
                     nk_load_b256_haswell_, nk_partial_load_b32x8_haswell_, nk_store_b256_haswell_,
                     nk_partial_store_b32x8_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f32_haswell_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f32_haswell_, nk_f32_t, nk_f32_t, nk_f64_t, nk_b128_vec_t,
                     nk_dot_state_f32x4_haswell_t, nk_b256_vec_t, nk_dot_init_f32x4_haswell, nk_load_b128_haswell_,
                     nk_partial_load_b32x4_haswell_, nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_,
                     nk_dot_update_f32x4_haswell, nk_dot_finalize_f32x4_haswell, nk_store_b256_haswell_,
                     /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f32_haswell_, nk_dots_tile_f32_haswell_, nk_f32_t, nk_f32_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f32_haswell_, nk_dots_tile_f32_haswell_, nk_dots_sums_none_serial_,
                          nk_f32_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F64
nk_define_dots_pack_(nk_dots_pack_f64_haswell_, nk_f64_k, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                     nk_load_b256_haswell_, nk_partial_load_b64x4_haswell_, nk_store_b256_haswell_,
                     nk_partial_store_b64x4_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f64_haswell_,
                     /*simd_width=*/4, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f64_haswell_, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                     nk_dot_state_f64x4_haswell_t, nk_b256_vec_t, nk_dot_init_f64x4_haswell, nk_load_b256_haswell_,
                     nk_partial_load_b64x4_haswell_, nk_load_b256_haswell_, nk_partial_load_b64x4_haswell_,
                     nk_dot_update_f64x4_haswell, nk_dot_finalize_f64x4_haswell, nk_store_b256_haswell_,
                     /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f64_haswell_, nk_dots_tile_f64_haswell_, nk_f64_t, nk_f64_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f64_haswell_, nk_dots_tile_f64_haswell_, nk_dots_sums_none_serial_,
                          nk_f64_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_pack_(nk_dots_pack_f16_haswell_, nk_f16_k, nk_f16_t, nk_f32_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_f16x8_to_f32x8_haswell_, nk_partial_load_f16x8_to_f32x8_haswell_, nk_store_b256_haswell_,
                     nk_partial_store_b32x8_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f16_haswell_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f16_haswell_, nk_f16_t, nk_f32_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f32_haswell_t_, nk_b128_vec_t, nk_dot_init_through_f32_haswell_,
                     nk_load_f16x8_to_f32x8_haswell_, nk_partial_load_f16x8_to_f32x8_haswell_, nk_load_b256_haswell_,
                     nk_partial_load_b32x8_haswell_, nk_dot_update_through_f32_haswell_,
                     nk_dot_finalize_through_f32_haswell_, nk_store_b128_haswell_, /*depth_simd_dimensions=*/8,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_f16_haswell_, nk_f16_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f32_haswell_t_, nk_b128_vec_t, nk_dot_init_through_f32_haswell_,
                     nk_load_f16x8_to_f32x8_haswell_, nk_partial_load_f16x8_to_f32x8_haswell_,
                     nk_load_f16x8_to_f32x8_haswell_, nk_partial_load_f16x8_to_f32x8_haswell_,
                     nk_dot_update_through_f32_haswell_, nk_dot_finalize_through_f32_haswell_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f16_haswell_, nk_dots_tile_f16_haswell_, nk_f16_t, nk_f32_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f16_haswell_, nk_dots_tile_symmetric_f16_haswell_,
                          nk_dots_sums_none_serial_, nk_f16_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_(nk_dots_pack_bf16_haswell_, nk_bf16_k, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_b256_haswell_, nk_partial_load_b16x16_haswell_, nk_store_b256_haswell_,
                     nk_partial_store_b16x16_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_bf16_haswell_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_bf16_haswell_, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_bf16x16_haswell_t, nk_b128_vec_t, nk_dot_init_bf16x16_haswell, nk_load_b256_haswell_,
                     nk_partial_load_b16x16_haswell_, nk_load_b256_haswell_, nk_partial_load_b16x16_haswell_,
                     nk_dots_tile_update_bf16x16_haswell_, nk_dot_finalize_bf16x16_haswell, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_bf16_haswell_, nk_dots_tile_bf16_haswell_, nk_bf16_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_bf16_haswell_, nk_dots_tile_bf16_haswell_, nk_dots_sums_none_serial_,
                          nk_bf16_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_(nk_dots_pack_e4m3_haswell_, nk_e4m3_k, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e4m3x8_to_f16x8_haswell_, nk_partial_load_e4m3x8_to_f16x8_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b16x8_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e4m3_haswell_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e4m3_haswell_, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f32_haswell_t_, nk_b128_vec_t, nk_dot_init_through_f32_haswell_,
                     nk_load_e4m3x8_to_f32x8_haswell_, nk_partial_load_e4m3x8_to_f32x8_haswell_,
                     nk_load_f16x8_to_f32x8_haswell_, nk_partial_load_f16x8_to_f32x8_haswell_,
                     nk_dot_update_through_f32_haswell_, nk_dot_finalize_through_f32_haswell_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e4m3_haswell_, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f32_haswell_t_, nk_b128_vec_t, nk_dot_init_through_f32_haswell_,
                     nk_load_b256_haswell_, nk_partial_load_b8x32_haswell_, nk_load_b256_haswell_,
                     nk_partial_load_b8x32_haswell_, nk_dot_update_e4m3x32_haswell_,
                     nk_dot_finalize_through_f32_haswell_, nk_store_b128_haswell_, /*depth_simd_dimensions=*/32,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e4m3_haswell_, nk_dots_tile_e4m3_haswell_, nk_e4m3_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e4m3_haswell_, nk_dots_tile_symmetric_e4m3_haswell_,
                          nk_dots_sums_none_serial_, nk_e4m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_(nk_dots_pack_e5m2_haswell_, nk_e5m2_k, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e5m2x8_to_f16x8_haswell_, nk_partial_load_e5m2x8_to_f16x8_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b16x8_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e5m2_haswell_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e5m2_haswell_, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f32_haswell_t_, nk_b128_vec_t, nk_dot_init_through_f32_haswell_,
                     nk_load_e5m2x8_to_f32x8_haswell_, nk_partial_load_e5m2x8_to_f32x8_haswell_,
                     nk_load_f16x8_to_f32x8_haswell_, nk_partial_load_f16x8_to_f32x8_haswell_,
                     nk_dot_update_through_f32_haswell_, nk_dot_finalize_through_f32_haswell_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e5m2_haswell_, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f32_haswell_t_, nk_b128_vec_t, nk_dot_init_through_f32_haswell_,
                     nk_load_b256_haswell_, nk_partial_load_b8x32_haswell_, nk_load_b256_haswell_,
                     nk_partial_load_b8x32_haswell_, nk_dot_update_e5m2x32_haswell_,
                     nk_dot_finalize_through_f32_haswell_, nk_store_b128_haswell_, /*depth_simd_dimensions=*/32,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e5m2_haswell_, nk_dots_tile_e5m2_haswell_, nk_e5m2_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e5m2_haswell_, nk_dots_tile_symmetric_e5m2_haswell_,
                          nk_dots_sums_none_serial_, nk_e5m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_(nk_dots_pack_e2m3_haswell_, nk_e2m3_k, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_b256_haswell_, nk_partial_load_b8x32_haswell_, nk_store_b256_haswell_,
                     nk_partial_store_b8x32_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m3_haswell_,
                     /*simd_width=*/32, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e2m3_haswell_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e2m3x32_haswell_t, nk_b128_vec_t, nk_dot_init_e2m3x32_haswell, nk_load_b256_haswell_,
                     nk_partial_load_b8x32_haswell_, nk_load_b256_haswell_, nk_partial_load_b8x32_haswell_,
                     nk_dot_update_e2m3x32_haswell, nk_dot_finalize_e2m3x32_haswell, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e2m3_haswell_, nk_dots_tile_e2m3_haswell_, nk_e2m3_t, nk_e2m3_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m3_haswell_, nk_dots_tile_e2m3_haswell_, nk_dots_sums_none_serial_,
                          nk_e2m3_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_(nk_dots_pack_e2m1_haswell_, nk_e2m1_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_b256_haswell_, nk_partial_load_b8x32_haswell_, nk_store_b256_haswell_,
                     nk_partial_store_b8x32_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_haswell_,
                     /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_e2m1_haswell_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e2m1x64_haswell_t, nk_b128_vec_t, nk_dot_init_e2m1x64_haswell, nk_load_b256_haswell_,
                     nk_partial_load_b4x64_haswell_, nk_load_b256_haswell_, nk_partial_load_b4x64_haswell_,
                     nk_dot_update_e2m1x64_haswell, nk_dot_finalize_e2m1x64_haswell, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_e2m1_haswell_, nk_dots_tile_e2m1_haswell_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m1_haswell_, nk_dots_tile_e2m1_haswell_, nk_dots_sums_none_serial_,
                          nk_e2m1x2_t, nk_f32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_haswell_, nk_nvfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_haswell_, nk_partial_load_e2m1x64_to_i8x64_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_i8x64_haswell_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e2m1_haswell_, /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_haswell_, nk_u16_t, nk_dot_operand_nvfp4x128_haswell_t,
                                  nk_dot_state_nvfp4x128_haswell_t, nk_dot_init_scaled_nvfp4x128_haswell_,
                                  nk_load_scaled_nvfp4x128_haswell_, nk_dot_update_scaled_nvfp4x128_haswell_,
                                  nk_dot_reduce_scaled_nvfp4x128_haswell_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_haswell_, nk_u16_t, nk_dot_operand_nvfp4x128_haswell_t,
                                   nk_dot_state_nvfp4x128_haswell_t, nk_dot_init_scaled_nvfp4x128_haswell_,
                                   nk_load_scaled_nvfp4x128_haswell_, nk_dot_update_scaled_nvfp4x128_haswell_,
                                   nk_dot_reduce_scaled_nvfp4x128_haswell_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_haswell_, nk_dots_pack_nvfp4_haswell_,
                                    nk_dots_tile_nvfp4_haswell_, nk_dots_sumsq_nvfp4_haswell_,
                                    nk_dots_recompute_nvfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_haswell_, nk_dot_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_haswell_, nk_dots_pack_nvfp4_haswell_,
                                       nk_dots_tile_nvfp4_haswell_, nk_dots_sumsq_nvfp4_haswell_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_haswell_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_haswell_, nk_mxfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_haswell_, nk_partial_load_e2m1x64_to_i8x64_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_i8x64_haswell_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m1_haswell_, /*simd_width=*/32,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_haswell_, nk_u16_t, nk_dot_operand_nvfp4x128_haswell_t,
                                  nk_dot_state_nvfp4x128_haswell_t, nk_dot_init_scaled_mxfp4x128_haswell_,
                                  nk_load_scaled_mxfp4x128_haswell_, nk_dot_update_scaled_nvfp4x128_haswell_,
                                  nk_dot_reduce_scaled_mxfp4x128_haswell_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_haswell_, nk_u16_t, nk_dot_operand_nvfp4x128_haswell_t,
                                   nk_dot_state_nvfp4x128_haswell_t, nk_dot_init_scaled_mxfp4x128_haswell_,
                                   nk_load_scaled_mxfp4x128_haswell_, nk_dot_update_scaled_nvfp4x128_haswell_,
                                   nk_dot_reduce_scaled_mxfp4x128_haswell_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_haswell_, nk_dots_pack_mxfp4_haswell_,
                                    nk_dots_tile_mxfp4_haswell_, nk_dots_sumsq_mxfp4_haswell_,
                                    nk_dots_recompute_mxfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_haswell_, nk_dot_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_haswell_, nk_dots_pack_mxfp4_haswell_,
                                       nk_dots_tile_mxfp4_haswell_, nk_dots_sumsq_mxfp4_haswell_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_haswell_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_haswell_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e2m3x32_to_i8x32_haswell_, nk_partial_load_e2m3x32_to_i8x32_haswell_,
                     nk_store_b256_haswell_, nk_partial_store_b8x32_haswell_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m3_haswell_, /*simd_width=*/32,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_haswell_, nk_i8_t, nk_dot_operand_scaled_e2m3x32_haswell_t,
                                  nk_dot_state_through_f32_haswell_t_, nk_dot_init_scaled_f32_haswell_,
                                  nk_load_scaled_mxfp6e2m3x32_haswell_, nk_dot_update_scaled_e2m3x32_haswell_,
                                  nk_dot_reduce_scaled_f32_haswell_, /*depth_simd_dimensions=*/32, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_haswell_, nk_i8_t, nk_dot_operand_scaled_e2m3x32_haswell_t,
                                   nk_dot_state_through_f32_haswell_t_, nk_dot_init_scaled_f32_haswell_,
                                   nk_load_scaled_mxfp6e2m3x32_haswell_, nk_dot_update_scaled_e2m3x32_haswell_,
                                   nk_dot_reduce_scaled_f32_haswell_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_haswell_, nk_dots_pack_mxfp6e2m3_haswell_,
                                    nk_dots_tile_mxfp6e2m3_haswell_, nk_dots_sumsq_mxfp6e2m3_haswell_,
                                    nk_dots_recompute_mxfp6e2m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_haswell_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_haswell_, nk_dots_pack_mxfp6e2m3_haswell_,
                                       nk_dots_tile_mxfp6e2m3_haswell_, nk_dots_sumsq_mxfp6e2m3_haswell_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_haswell_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_(nk_dots_pack_mxfp6e3m2_haswell_, nk_mxfp6e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e3m2x32_to_i16x32_haswell_, nk_partial_load_e3m2x32_to_i16x32_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_b16x32_haswell_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e3m2_haswell_, /*simd_width=*/32,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e3m2_haswell_, nk_i16_t, nk_dot_operand_scaled_e3m2x32_haswell_t,
                                  nk_dot_state_through_f32_haswell_t_, nk_dot_init_scaled_f32_haswell_,
                                  nk_load_scaled_mxfp6e3m2x32_haswell_, nk_dot_update_scaled_e3m2x32_haswell_,
                                  nk_dot_reduce_scaled_f32_haswell_, /*depth_simd_dimensions=*/32, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e3m2_haswell_, nk_i16_t, nk_dot_operand_scaled_e3m2x32_haswell_t,
                                   nk_dot_state_through_f32_haswell_t_, nk_dot_init_scaled_f32_haswell_,
                                   nk_load_scaled_mxfp6e3m2x32_haswell_, nk_dot_update_scaled_e3m2x32_haswell_,
                                   nk_dot_reduce_scaled_f32_haswell_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e3m2_haswell_, nk_dots_pack_mxfp6e3m2_haswell_,
                                    nk_dots_tile_mxfp6e3m2_haswell_, nk_dots_sumsq_mxfp6e3m2_haswell_,
                                    nk_dots_recompute_mxfp6e3m2_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_haswell_, nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k,
                                    nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e3m2_haswell_, nk_dots_pack_mxfp6e3m2_haswell_,
                                       nk_dots_tile_mxfp6e3m2_haswell_, nk_dots_sumsq_mxfp6e3m2_haswell_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_haswell_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_haswell_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e4m3x8_to_f16x8_haswell_, nk_partial_load_e4m3x8_to_f16x8_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b16x8_haswell_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e4m3_haswell_, /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_haswell_, nk_f16_t, nk_dot_operand_scaled_f32x32_haswell_t,
                                  nk_dot_state_through_f32_haswell_t_, nk_dot_init_scaled_f32_haswell_,
                                  nk_load_scaled_f16x32_haswell_, nk_dot_update_scaled_f32x32_haswell_,
                                  nk_dot_reduce_scaled_f32_haswell_, /*depth_simd_dimensions=*/32, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_haswell_, nk_f16_t, nk_dot_operand_scaled_f32x32_haswell_t,
                                   nk_dot_state_through_f32_haswell_t_, nk_dot_init_scaled_f32_haswell_,
                                   nk_load_scaled_f16x32_haswell_, nk_dot_update_scaled_f32x32_haswell_,
                                   nk_dot_reduce_scaled_f32_haswell_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_haswell_, nk_dots_pack_mxfp8e4m3_haswell_,
                                    nk_dots_tile_mxfp8e4m3_haswell_, nk_dots_sumsq_mxfp8e4m3_haswell_,
                                    nk_dots_recompute_mxfp8e4m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_haswell_, nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k,
                                    nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_haswell_, nk_dots_pack_mxfp8e4m3_haswell_,
                                       nk_dots_tile_mxfp8e4m3_haswell_, nk_dots_sumsq_mxfp8e4m3_haswell_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_haswell_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_haswell_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e5m2x8_to_f16x8_haswell_, nk_partial_load_e5m2x8_to_f16x8_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b16x8_haswell_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e5m2_haswell_, /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_haswell_, nk_f16_t, nk_dot_operand_scaled_f32x32_haswell_t,
                                  nk_dot_state_through_f32_haswell_t_, nk_dot_init_scaled_f32_haswell_,
                                  nk_load_scaled_f16x32_haswell_, nk_dot_update_scaled_f32x32_haswell_,
                                  nk_dot_reduce_scaled_f32_haswell_, /*depth_simd_dimensions=*/32, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_haswell_, nk_f16_t, nk_dot_operand_scaled_f32x32_haswell_t,
                                   nk_dot_state_through_f32_haswell_t_, nk_dot_init_scaled_f32_haswell_,
                                   nk_load_scaled_f16x32_haswell_, nk_dot_update_scaled_f32x32_haswell_,
                                   nk_dot_reduce_scaled_f32_haswell_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_haswell_, nk_dots_pack_mxfp8e5m2_haswell_,
                                    nk_dots_tile_mxfp8e5m2_haswell_, nk_dots_sumsq_mxfp8e5m2_haswell_,
                                    nk_dots_recompute_mxfp8e5m2_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_haswell_, nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k,
                                    nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_haswell_, nk_dots_pack_mxfp8e5m2_haswell_,
                                       nk_dots_tile_mxfp8e5m2_haswell_, nk_dots_sumsq_mxfp8e5m2_haswell_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_haswell_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_(nk_dots_pack_e3m2_haswell_, nk_e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e3m2x32_to_i16x32_haswell_, nk_partial_load_e3m2x32_to_i16x32_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_b16x32_haswell_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e3m2_haswell_, /*simd_width=*/32, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e3m2_haswell_, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_e3m2x32_haswell_t, nk_b128_vec_t, nk_dot_init_e3m2x32_haswell,
                     nk_load_e3m2x32_to_i16x32_haswell_, nk_partial_load_e3m2x32_to_i16x32_haswell_,
                     nk_load_b512_haswell_, nk_partial_load_b16x32_haswell_, nk_dot_update_e3m2x32_haswell,
                     nk_dot_finalize_e3m2x32_haswell, nk_store_b128_haswell_, /*depth_simd_dimensions=*/32,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e3m2_haswell_, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_e3m2x32_haswell_t, nk_b128_vec_t, nk_dot_init_e3m2x32_haswell,
                     nk_load_e3m2x32_to_i16x32_haswell_, nk_partial_load_e3m2x32_to_i16x32_haswell_,
                     nk_load_e3m2x32_to_i16x32_haswell_, nk_partial_load_e3m2x32_to_i16x32_haswell_,
                     nk_dot_update_e3m2x32_haswell, nk_dot_finalize_e3m2x32_haswell, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e3m2_haswell_, nk_dots_tile_e3m2_haswell_, nk_e3m2_t, nk_i16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e3m2_haswell_, nk_dots_tile_symmetric_e3m2_haswell_,
                          nk_dots_sums_none_serial_, nk_e3m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_I8
nk_define_dots_pack_(nk_dots_pack_i8_haswell_, nk_i8_k, nk_i8_t, nk_i8_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b8x16_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_i8_haswell_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_i8_haswell_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b128_vec_t, nk_dot_state_i8x16_haswell_t,
                     nk_b128_vec_t, nk_dot_init_i8x16_haswell, nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_,
                     nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_dot_update_i8x16_haswell,
                     nk_dot_finalize_i8x16_haswell, nk_store_b128_haswell_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_i8_haswell_, nk_dots_tile_i8_haswell_, nk_i8_t, nk_i8_t, nk_i32_t,
                       /*register_rows=*/3)
nk_define_dots_symmetric_(nk_dots_symmetric_i8_haswell_, nk_dots_tile_i8_haswell_, nk_dots_sums_none_serial_, nk_i8_t,
                          nk_i32_t, /*dimensions_per_value=*/1, /*register_rows=*/3)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_pack_(nk_dots_pack_u8_haswell_, nk_u8_k, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b8x16_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u8_haswell_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_u8_haswell_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t, nk_dot_state_u8x16_haswell_t,
                     nk_b128_vec_t, nk_dot_init_u8x16_haswell, nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_,
                     nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_dot_update_u8x16_haswell,
                     nk_dot_finalize_u8x16_haswell, nk_store_b128_haswell_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_u8_haswell_, nk_dots_tile_u8_haswell_, nk_u8_t, nk_u8_t, nk_u32_t,
                       /*register_rows=*/3)
nk_define_dots_symmetric_(nk_dots_symmetric_u8_haswell_, nk_dots_tile_u8_haswell_, nk_dots_sums_none_serial_, nk_u8_t,
                          nk_u32_t, /*dimensions_per_value=*/1, /*register_rows=*/3)
#endif

#if NUMKONG_DTYPE_I4
nk_define_dots_pack_(nk_dots_pack_i4_haswell_, nk_i4_k, nk_i4x2_t, nk_i4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b8x16_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_i4_haswell_,
                     /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_i4_haswell_, nk_i4x2_t, nk_i4x2_t, nk_i32_t, nk_b128_vec_t,
                     nk_dot_state_i4x32_haswell_t, nk_b128_vec_t, nk_dot_init_i4x32_haswell, nk_load_b128_haswell_,
                     nk_partial_load_b4x32_haswell_, nk_load_b128_haswell_, nk_partial_load_b4x32_haswell_,
                     nk_dot_update_i4x32_haswell, nk_dot_finalize_i4x32_haswell, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_i4_haswell_, nk_dots_tile_i4_haswell_, nk_i4x2_t, nk_i4x2_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i4_haswell_, nk_dots_tile_i4_haswell_, nk_dots_sums_none_serial_, nk_i4x2_t,
                          nk_i32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U4
nk_define_dots_pack_(nk_dots_pack_u4_haswell_, nk_u4_k, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b8x16_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u4_haswell_,
                     /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_u4_haswell_, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_dot_state_u4x32_haswell_t, nk_b128_vec_t, nk_dot_init_u4x32_haswell, nk_load_b128_haswell_,
                     nk_partial_load_b4x32_haswell_, nk_load_b128_haswell_, nk_partial_load_b4x32_haswell_,
                     nk_dot_update_u4x32_haswell, nk_dot_finalize_u4x32_haswell, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_u4_haswell_, nk_dots_tile_u4_haswell_, nk_u4x2_t, nk_u4x2_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u4_haswell_, nk_dots_tile_u4_haswell_, nk_dots_sums_none_serial_, nk_u4x2_t,
                          nk_u32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U1
nk_define_dots_pack_(nk_dots_pack_u1_haswell_, nk_u1_k, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_haswell_, nk_partial_load_b8x16_haswell_, nk_store_b128_haswell_,
                     nk_partial_store_b8x16_haswell_, nk_dots_pack_scales_bytes_serial_, nk_dots_sum_u1_haswell_,
                     /*simd_width=*/16, /*dimensions_per_value=*/8)

nk_define_dots_tile_(nk_dots_tile_u1_haswell_, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b128_vec_t,
                     nk_dot_state_u1x128_haswell_t, nk_b128_vec_t, nk_dot_init_u1x128_haswell, nk_load_b128_haswell_,
                     nk_partial_load_b1x128_haswell_, nk_load_b128_haswell_, nk_partial_load_b1x128_haswell_,
                     nk_dot_update_u1x128_haswell, nk_dot_finalize_u1x128_haswell, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
nk_define_dots_packed_(nk_dots_packed_u1_haswell_, nk_dots_tile_u1_haswell_, nk_u1x8_t, nk_u1x8_t, nk_u32_t,
                       /*register_rows=*/3)
nk_define_dots_symmetric_(nk_dots_symmetric_u1_haswell_, nk_dots_tile_u1_haswell_, nk_dots_sums_none_serial_, nk_u1x8_t,
                          nk_u32_t, /*dimensions_per_value=*/8, /*register_rows=*/3)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_HASWELL
#if NUMKONG_FAMILY_DOTS

#if NUMKONG_DTYPE_F32
/*  F32 GEMM: depth_simd_dimensions = 4, as 4 f32s span 16 bytes for f32 → f64 upcast
 *  accumulation. */
nk_define_dots_pack_entries_(f32, haswell, nk_f32_t, nk_f64_t, nk_dots_pack_f32_haswell_, /*depth_simd_dimensions=*/4,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f32, haswell, nk_f64_t, nk_dots_packed_f32_haswell_, nk_dots_symmetric_f32_haswell_)
#endif

#if NUMKONG_DTYPE_F64
/* F64 GEMM: depth_simd_dimensions=4 (4 f64s = 32 bytes = AVX2 register width) */
nk_define_dots_pack_entries_(f64, haswell, nk_f64_t, nk_f64_t, nk_dots_pack_f64_haswell_, /*depth_simd_dimensions=*/4,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f64, haswell, nk_f64_t, nk_dots_packed_f64_haswell_, nk_dots_symmetric_f64_haswell_)
#endif

#if NUMKONG_DTYPE_F16
/*  F16 GEMM: depth_simd_dimensions = 8, as 8 f16s span a 16-byte, 128-bit input, upcast to 8 f32s
 *  in 256 bits. */
nk_define_dots_pack_entries_(f16, haswell, nk_f32_t, nk_f32_t, nk_dots_pack_f16_haswell_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f16, haswell, nk_f32_t, nk_dots_packed_f16_haswell_, nk_dots_symmetric_f16_haswell_)
#endif

#if NUMKONG_DTYPE_BF16
/*  BF16 GEMM: depth_simd_dimensions = 8, as 8 bf16s span a 16-byte, 128-bit input, upcast to 8 f32s
 *  in 256 bits. */
/* BF16 GEMM: depth_simd_dimensions=16, raw bf16 storage, unpack(zero, bf16) → f32 inline */
nk_define_dots_pack_entries_(bf16, haswell, nk_bf16_t, nk_f32_t, nk_dots_pack_bf16_haswell_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, bf16, haswell, nk_f32_t, nk_dots_packed_bf16_haswell_, nk_dots_symmetric_bf16_haswell_)
#endif

/*  E4M3 GEMM: depth_simd_dimensions=8. Packing stores B as F16, which holds every E4M3 value, every
 *  load widens to F32 for a plain FMA, and symmetric stays byte-batched. */
#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_entries_(e4m3, haswell, nk_f16_t, nk_f32_t, nk_dots_pack_e4m3_haswell_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e4m3, haswell, nk_f32_t, nk_dots_packed_e4m3_haswell_, nk_dots_symmetric_e4m3_haswell_)
#endif

#if NUMKONG_DTYPE_E5M2
/*  E5M2 GEMM: depth_simd_dimensions=8. Packing stores B as F16, every load widens to F32 for a
 *  plain FMA, and symmetric stays byte-batched. */
nk_define_dots_pack_entries_(e5m2, haswell, nk_f16_t, nk_f32_t, nk_dots_pack_e5m2_haswell_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e5m2, haswell, nk_f32_t, nk_dots_packed_e5m2_haswell_, nk_dots_symmetric_e5m2_haswell_)
#endif

#if NUMKONG_DTYPE_E2M3
/*  E2M3 GEMM via the integer LUT path: depth_simd_dimensions = 32, as 32 e2m3s span the 32 bytes of
 *  an AVX2 register. */
nk_define_dots_pack_entries_(e2m3, haswell, nk_e2m3_t, nk_f32_t, nk_dots_pack_e2m3_haswell_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m3, haswell, nk_f32_t, nk_dots_packed_e2m3_haswell_, nk_dots_symmetric_e2m3_haswell_)
#endif

#if NUMKONG_DTYPE_E2M1
/*  E2M1 GEMM via the integer LUT path: depth_simd_dimensions = 64, as 64 nibbles span the 32 bytes
 *  of an AVX2 register. */
nk_define_dots_pack_entries_(e2m1, haswell, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_e2m1_haswell_,
                             /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m1, haswell, nk_f32_t, nk_dots_packed_e2m1_haswell_, nk_dots_symmetric_e2m1_haswell_)
#endif

/*  NVFP4 GEMM on the streaming kit: integer block partials, one F32 flush per 128-element step, and
 *  one row per register tile, as two rows would spill the 16 YMM registers */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_entries_(nvfp4, haswell, nk_u16_t, nk_f32_t, nk_dots_pack_nvfp4_haswell_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, nvfp4, haswell, nk_f32_t, nk_dots_packed_nvfp4_haswell_, nk_dots_symmetric_nvfp4_haswell_)
#endif

/*  MX GEMMs: one rebased scale byte per block, staged per call, block partials exact in integers
 *  or summed in F32, one flush per block, one row per register tile */
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_(mxfp4, haswell, nk_u16_t, nk_f32_t, nk_dots_pack_mxfp4_haswell_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp4, haswell, nk_f32_t, nk_dots_packed_mxfp4_haswell_, nk_dots_symmetric_mxfp4_haswell_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, haswell, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_haswell_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, haswell, nk_f32_t, nk_dots_packed_mxfp6e2m3_haswell_,
                        nk_dots_symmetric_mxfp6e2m3_haswell_)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_entries_(mxfp6e3m2, haswell, nk_i16_t, nk_f32_t, nk_dots_pack_mxfp6e3m2_haswell_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e3m2, haswell, nk_f32_t, nk_dots_packed_mxfp6e3m2_haswell_,
                        nk_dots_symmetric_mxfp6e3m2_haswell_)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_entries_(mxfp8e4m3, haswell, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_haswell_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e4m3, haswell, nk_f32_t, nk_dots_packed_mxfp8e4m3_haswell_,
                        nk_dots_symmetric_mxfp8e4m3_haswell_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_(mxfp8e5m2, haswell, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_haswell_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e5m2, haswell, nk_f32_t, nk_dots_packed_mxfp8e5m2_haswell_,
                        nk_dots_symmetric_mxfp8e5m2_haswell_)
#endif

/*  E3M2 GEMM via VPMADDWD: depth_simd_dimensions = 32. Packing stores B as the signed halfwords
 *  every A load decodes into, so B loads are plain. */
#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_entries_(e3m2, haswell, nk_i16_t, nk_f32_t, nk_dots_pack_e3m2_haswell_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e3m2, haswell, nk_f32_t, nk_dots_packed_e3m2_haswell_, nk_dots_symmetric_e3m2_haswell_)
#endif

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=16 (16 i8s = 16 bytes = 128-bit input) */
nk_define_dots_pack_entries_(i8, haswell, nk_i8_t, nk_u32_t, nk_dots_pack_i8_haswell_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, i8, haswell, nk_i32_t, nk_dots_packed_i8_haswell_, nk_dots_symmetric_i8_haswell_)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=16 (16 u8s = 16 bytes = 128-bit input) */
nk_define_dots_pack_entries_(u8, haswell, nk_u8_t, nk_u32_t, nk_dots_pack_u8_haswell_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u8, haswell, nk_u32_t, nk_dots_packed_u8_haswell_, nk_dots_symmetric_u8_haswell_)
#endif

#if NUMKONG_DTYPE_I4
/*  I4 GEMM: depth_simd_dimensions=32 (32 nibbles = 16 bytes = 128-bit input)
 *  Note: dimensions_per_value=2 because 2 nibbles (i4 values) are packed per byte */
nk_define_dots_pack_entries_(i4, haswell, nk_i4x2_t, nk_u32_t, nk_dots_pack_i4_haswell_, /*depth_simd_dimensions=*/32,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, i4, haswell, nk_i32_t, nk_dots_packed_i4_haswell_, nk_dots_symmetric_i4_haswell_)
#endif

#if NUMKONG_DTYPE_U4
/*  U4 GEMM: depth_simd_dimensions=32 (32 nibbles = 16 bytes = 128-bit input)
 *  Note: dimensions_per_value=2 because 2 nibbles (u4 values) are packed per byte */
nk_define_dots_pack_entries_(u4, haswell, nk_u4x2_t, nk_u32_t, nk_dots_pack_u4_haswell_, /*depth_simd_dimensions=*/32,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u4, haswell, nk_u32_t, nk_dots_packed_u4_haswell_, nk_dots_symmetric_u4_haswell_)
#endif

#if NUMKONG_DTYPE_U1
/* U1 GEMM: depth_simd_dimensions=128 (128 bits = 16 bytes) */
nk_define_dots_pack_entries_(u1, haswell, nk_u1x8_t, nk_u32_t, nk_dots_pack_u1_haswell_, /*depth_simd_dimensions=*/128,
                             /*dimensions_per_value=*/8, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u1, haswell, nk_u32_t, nk_dots_packed_u1_haswell_, nk_dots_symmetric_u1_haswell_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_haswell(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/4, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * values_stride);
    nk_dots_pack_transposed_b32_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u32_t *)packed,
                                         values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_sumsq_f32_haswell_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_haswell(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/8, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = packed + columns * values_stride;
    // Each column lands as contiguous F16 at the start of its F32 row first, for the pack's norm.
    nk_dots_pack_transposed_b16_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u16_t *)packed,
                                         2 * values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++) {
        nk_f32_t *row = packed + column * values_stride;
        norms[column] = nk_dots_sumsq_f16_haswell_((nk_f16_t const *)row, depth, sizeof(nk_f16_t));
        nk_dots_widen_staged_row_f16_haswell_(row, depth);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_haswell(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                             nk_size_t b_stride, void *b_packed,
                                                             nk_size_t columns_begin, nk_size_t columns_end,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/16, sizeof(nk_bf16_t),
                                                              columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_pack_transposed_b16_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u16_t *)packed,
                                         values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_sumsq_bf16_haswell_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_bf16_haswell(nk_size_t rows, nk_size_t columns,
                                                                        nk_size_t depth, nk_workspace_t *workspace,
                                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_bf16_haswell(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                              nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                              nk_size_t depth, nk_size_t c_gradient_stride,
                                                              nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                              void *workspace, nk_size_t workspace_bytes,
                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_packed_gradients_bf16_haswell_(c_gradient, a, b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                                           b_gradient_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_f16_haswell(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_f16_haswell(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                             nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t c_gradient_stride,
                                                             nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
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
