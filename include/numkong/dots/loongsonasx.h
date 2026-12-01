/**
 *  @file include/numkong/dots/loongsonasx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated Batched Dot Products for LoongArch ASX.
 *
 *  @sa c/numkong/dots.h
 *
 *  GEMM kernels use tiled dot products with 4-way parallel accumulation to hide FMA latency. LASX
 *  is 256-bit, matching AVX2 in register width. Type-specific tile sizes: f32/f64 use
 *  depth_simd_dimensions=4, i8/u8 use depth_simd_dimensions=16.
 */
#ifndef NUMKONG_DOTS_LOONGSONASX_H
#define NUMKONG_DOTS_LOONGSONASX_H

#if NUMKONG_ARCH_LOONGARCH64_
#if NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_

#include "numkong/dot/loongsonasx.h"
#include "numkong/cast/loongsonasx.h"
#include "numkong/dots/serial.h"

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_LOONGSONASX // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

/** Transposes the 8 × 8 block of 16-bit values in each 128-bit lane of @p rows_u16x16 in place. */
NUMKONG_INLINE void nk_dots_transpose_b16x8x8_lanes_loongsonasx_(__m256i *rows_u16x16) {
    __m256i low_pairs_u32x8[4], high_pairs_u32x8[4], quads_u64x4[2][4];
    for (nk_size_t pair = 0; pair != 4; ++pair) {
        low_pairs_u32x8[pair] = __lasx_xvilvl_h(rows_u16x16[2 * pair + 1], rows_u16x16[2 * pair]);
        high_pairs_u32x8[pair] = __lasx_xvilvh_h(rows_u16x16[2 * pair + 1], rows_u16x16[2 * pair]);
    }
    for (nk_size_t half = 0; half != 2; ++half) {
        quads_u64x4[half][0] = __lasx_xvilvl_w(low_pairs_u32x8[2 * half + 1], low_pairs_u32x8[2 * half]);
        quads_u64x4[half][1] = __lasx_xvilvh_w(low_pairs_u32x8[2 * half + 1], low_pairs_u32x8[2 * half]);
        quads_u64x4[half][2] = __lasx_xvilvl_w(high_pairs_u32x8[2 * half + 1], high_pairs_u32x8[2 * half]);
        quads_u64x4[half][3] = __lasx_xvilvh_w(high_pairs_u32x8[2 * half + 1], high_pairs_u32x8[2 * half]);
    }
    for (nk_size_t quad = 0; quad != 4; ++quad) {
        rows_u16x16[2 * quad] = __lasx_xvilvl_d(quads_u64x4[1][quad], quads_u64x4[0][quad]);
        rows_u16x16[2 * quad + 1] = __lasx_xvilvh_d(quads_u64x4[1][quad], quads_u64x4[0][quad]);
    }
}

/** Transposes the 4 × 4 block of 32-bit values in each 128-bit lane of @p rows_u32x8 in place. */
NUMKONG_INLINE void nk_dots_transpose_b32x4x4_lanes_loongsonasx_(__m256i *rows_u32x8) {
    __m256i const low_first_u64x4 = __lasx_xvilvl_w(rows_u32x8[1], rows_u32x8[0]);
    __m256i const high_first_u64x4 = __lasx_xvilvh_w(rows_u32x8[1], rows_u32x8[0]);
    __m256i const low_second_u64x4 = __lasx_xvilvl_w(rows_u32x8[3], rows_u32x8[2]);
    __m256i const high_second_u64x4 = __lasx_xvilvh_w(rows_u32x8[3], rows_u32x8[2]);
    rows_u32x8[0] = __lasx_xvilvl_d(low_second_u64x4, low_first_u64x4);
    rows_u32x8[1] = __lasx_xvilvh_d(low_second_u64x4, low_first_u64x4);
    rows_u32x8[2] = __lasx_xvilvl_d(high_second_u64x4, high_first_u64x4);
    rows_u32x8[3] = __lasx_xvilvh_d(high_second_u64x4, high_first_u64x4);
}

/** Joins the lane-wise transposes of the upper rows in @p upper_b64x4 and the lower rows in
 *  @p lower_b64x4 into @p columns_b64x4: column @c k takes the low lanes of both registers @c k,
 *  and column @c k + @p count takes their high lanes. */
NUMKONG_INLINE void nk_dots_join_lanes_loongsonasx_(__m256i const *upper_b64x4, __m256i const *lower_b64x4,
                                                    nk_size_t count, __m256i *columns_b64x4) {
    for (nk_size_t column = 0; column != count; ++column) {
        columns_b64x4[column] = __lasx_xvpermi_q(lower_b64x4[column], upper_b64x4[column], 0x20);
        columns_b64x4[column + count] = __lasx_xvpermi_q(lower_b64x4[column], upper_b64x4[column], 0x31);
    }
}

/** Loads @p count of at most 16 16-bit values, zeroing the rest. */
NUMKONG_INLINE __m256i nk_dots_load_b16x16_loongsonasx_(nk_byte_t const *source, nk_size_t count) {
    if (count >= 16) return __lasx_xvld(source, 0);
    nk_b256_vec_t partial_vec;
    nk_partial_load_b16x16_serial_(source, &partial_vec, count);
    return partial_vec.ymm;
}

/** Loads @p count of at most 8 32-bit values, zeroing the rest. */
NUMKONG_INLINE __m256i nk_dots_load_b32x8_loongsonasx_(nk_byte_t const *source, nk_size_t count) {
    if (count >= 8) return __lasx_xvld(source, 0);
    nk_b256_vec_t partial_vec;
    nk_partial_load_b32x8_serial_(source, &partial_vec, count);
    return partial_vec.ymm;
}

/** Loads @p count of at most 8 F16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE __m256i nk_dots_load_f16x8_to_f32x8_loongsonasx_(nk_byte_t const *source, nk_size_t count) {
    nk_b256_vec_t values_vec;
    if (count >= 8) nk_load_f16x8_to_f32x8_loongsonasx_(source, &values_vec);
    else nk_partial_load_f16x8_to_f32x8_loongsonasx_(source, &values_vec, count);
    return values_vec.ymm;
}

/** Stores the first @p count of at most 16 16-bit values. */
NUMKONG_INLINE void nk_dots_store_b16x16_loongsonasx_(nk_u16_t *target, __m256i values_u16x16, nk_size_t count) {
    nk_b256_vec_t partial_vec;
    if (count >= 16) {
        __lasx_xvst(values_u16x16, target, 0);
        return;
    }
    partial_vec.ymm = values_u16x16;
    nk_partial_store_b16x16_serial_(&partial_vec, target, count);
}

/** Stores the first @p count of at most 8 32-bit values. */
NUMKONG_INLINE void nk_dots_store_b32x8_loongsonasx_(nk_u32_t *target, __m256i values_u32x8, nk_size_t count) {
    nk_b256_vec_t partial_vec;
    if (count >= 8) {
        __lasx_xvst(values_u32x8, target, 0);
        return;
    }
    partial_vec.ymm = values_u32x8;
    nk_partial_store_b32x8_serial_(&partial_vec, target, count);
}

/** Writes columns @p columns_begin to @p columns_end of a matrix of @p depth rows of 16-bit values
 *  as rows of @p values_stride values each, zero past @p depth, through 16 × 16 transposes. */
NUMKONG_INLINE void nk_dots_transpose_rows_b16_loongsonasx_(nk_u16_t const *source, nk_size_t source_stride,
                                                            nk_size_t columns_begin, nk_size_t columns_end,
                                                            nk_size_t depth, nk_u16_t *rows, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 16) {
        nk_size_t const block_columns = columns_end - column < 16 ? columns_end - column : 16;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 16) {
            nk_size_t const block_depth = depth - depth_first < 16 ? depth - depth_first : 16;
            __m256i block_u16x16[16], columns_u16x16[16];
            for (nk_size_t offset = 0; offset != 16; ++offset)
                block_u16x16[offset] = nk_dots_load_b16x16_loongsonasx_(
                    (nk_byte_t const *)source + (depth_first + (offset < block_depth ? offset : 0)) * source_stride +
                        column * sizeof(nk_u16_t),
                    offset < block_depth ? block_columns : 0);
            nk_dots_transpose_b16x8x8_lanes_loongsonasx_(block_u16x16);
            nk_dots_transpose_b16x8x8_lanes_loongsonasx_(block_u16x16 + 8);
            nk_dots_join_lanes_loongsonasx_(block_u16x16, block_u16x16 + 8, 8, columns_u16x16);
            for (nk_size_t offset = 0; offset != block_columns; ++offset)
                nk_dots_store_b16x16_loongsonasx_(
                    rows + (column - columns_begin + offset) * values_stride + depth_first, columns_u16x16[offset],
                    block_depth);
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

/** Writes columns of 32-bit values as @c nk_dots_transpose_rows_b16_loongsonasx_ writes 16-bit
 *  ones, through 8 × 8 transposes. */
NUMKONG_INLINE void nk_dots_transpose_rows_b32_loongsonasx_(nk_u32_t const *source, nk_size_t source_stride,
                                                            nk_size_t columns_begin, nk_size_t columns_end,
                                                            nk_size_t depth, nk_u32_t *rows, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 8) {
        nk_size_t const block_columns = columns_end - column < 8 ? columns_end - column : 8;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 8) {
            nk_size_t const block_depth = depth - depth_first < 8 ? depth - depth_first : 8;
            __m256i block_u32x8[8], columns_u32x8[8];
            for (nk_size_t offset = 0; offset != 8; ++offset)
                block_u32x8[offset] = nk_dots_load_b32x8_loongsonasx_(
                    (nk_byte_t const *)source + (depth_first + (offset < block_depth ? offset : 0)) * source_stride +
                        column * sizeof(nk_u32_t),
                    offset < block_depth ? block_columns : 0);
            nk_dots_transpose_b32x4x4_lanes_loongsonasx_(block_u32x8);
            nk_dots_transpose_b32x4x4_lanes_loongsonasx_(block_u32x8 + 4);
            nk_dots_join_lanes_loongsonasx_(block_u32x8, block_u32x8 + 4, 4, columns_u32x8);
            for (nk_size_t offset = 0; offset != block_columns; ++offset)
                nk_dots_store_b32x8_loongsonasx_(rows + (column - columns_begin + offset) * values_stride + depth_first,
                                                 columns_u32x8[offset], block_depth);
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

/** Writes columns of F16 values as @c nk_dots_transpose_rows_b32_loongsonasx_ writes 32-bit ones,
 *  widening each row of a block to F32 as it loads it. */
NUMKONG_INLINE void nk_dots_transpose_rows_f16_to_f32_loongsonasx_(nk_f16_t const *source, nk_size_t source_stride,
                                                                   nk_size_t columns_begin, nk_size_t columns_end,
                                                                   nk_size_t depth, nk_f32_t *rows,
                                                                   nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 8) {
        nk_size_t const block_columns = columns_end - column < 8 ? columns_end - column : 8;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 8) {
            nk_size_t const block_depth = depth - depth_first < 8 ? depth - depth_first : 8;
            __m256i block_f32x8[8], columns_f32x8[8];
            for (nk_size_t offset = 0; offset != 8; ++offset)
                block_f32x8[offset] = nk_dots_load_f16x8_to_f32x8_loongsonasx_(
                    (nk_byte_t const *)source + (depth_first + (offset < block_depth ? offset : 0)) * source_stride +
                        column * sizeof(nk_f16_t),
                    offset < block_depth ? block_columns : 0);
            nk_dots_transpose_b32x4x4_lanes_loongsonasx_(block_f32x8);
            nk_dots_transpose_b32x4x4_lanes_loongsonasx_(block_f32x8 + 4);
            nk_dots_join_lanes_loongsonasx_(block_f32x8, block_f32x8 + 4, 4, columns_f32x8);
            for (nk_size_t offset = 0; offset != block_columns; ++offset)
                nk_dots_store_b32x8_loongsonasx_(
                    (nk_u32_t *)(rows + (column - columns_begin + offset) * values_stride + depth_first),
                    columns_f32x8[offset], block_depth);
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F32
/*  F32 GEMM: depth_simd_dimensions = 8, as 8 f32s span a 256-bit input, accumulated in f64 through
 *  low and high widening. */
nk_define_cross_pack_size_(dots, f32, loongsonasx, f32, f32, /*norm_value_type=*/f64, /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f32, loongsonasx)
nk_define_cross_pack_(dots, f32, loongsonasx, f32, f32, nk_b256_vec_t, nk_load_b256_loongsonasx_,
                      nk_partial_load_b32x8_serial_, nk_store_b256_loongsonasx_, nk_partial_store_b32x8_serial_,
                      /*simd_width=*/8, /*norm_value_type=*/f64, nk_dots_reduce_sumsq_f32_serial_,
                      /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f32, loongsonasx, f32, f64, nk_b256_vec_t, nk_dot_f32x8_state_loongsonasx_t,
                           nk_b256_vec_t, nk_dot_f32x8_init_loongsonasx, nk_load_b256_loongsonasx_,
                           nk_partial_load_b32x8_serial_, nk_dot_f32x8_update_loongsonasx,
                           nk_dot_f32x8_finalize_loongsonasx, nk_store_b256_loongsonasx_,
                           nk_partial_store_b64x4_serial_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f32, loongsonasx, f32, f32, f64, nk_b256_vec_t, nk_dot_f32x8_state_loongsonasx_t,
                        nk_b256_vec_t, nk_dot_f32x8_init_loongsonasx, nk_load_b256_loongsonasx_,
                        nk_partial_load_b32x8_serial_, nk_load_b256_loongsonasx_, nk_partial_load_b32x8_serial_,
                        nk_dot_f32x8_update_loongsonasx, nk_dot_f32x8_finalize_loongsonasx, nk_store_b256_loongsonasx_,
                        nk_partial_store_b64x4_serial_,
                        /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_loongsonasx(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                                nk_size_t b_stride, void *b_packed,
                                                                nk_size_t columns_begin, nk_size_t columns_end,
                                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_loongsonasx_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/2, sizeof(nk_f32_t),
                                                                 columns_begin);
    nk_f32_t *packed = (nk_f32_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b32_loongsonasx_((nk_u32_t const *)b, b_stride, columns_begin, columns_end, depth,
                                            (nk_u32_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_reduce_sumsq_f32_serial_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F64
/* F64 GEMM: depth_simd_dimensions=4 (4 f64s = 256-bit = full LASX register) */
nk_define_cross_pack_size_(dots, f64, loongsonasx, f64, f64, /*norm_value_type=*/f64, /*depth_simd_dimensions=*/4,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f64, loongsonasx)
nk_define_cross_pack_(dots, f64, loongsonasx, f64, f64, nk_b256_vec_t, nk_load_b256_loongsonasx_,
                      nk_partial_load_b64x4_serial_, nk_store_b256_loongsonasx_, nk_partial_store_b64x4_serial_,
                      /*simd_width=*/4, /*norm_value_type=*/f64, nk_dots_reduce_sumsq_f64_serial_,
                      /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f64, loongsonasx, f64, f64, nk_b256_vec_t, nk_dot_f64x4_state_loongsonasx_t,
                           nk_b256_vec_t, nk_dot_f64x4_init_loongsonasx, nk_load_b256_loongsonasx_,
                           nk_partial_load_b64x4_serial_, nk_dot_f64x4_update_loongsonasx,
                           nk_dot_f64x4_finalize_loongsonasx, nk_store_b256_loongsonasx_,
                           nk_partial_store_b64x4_serial_,
                           /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f64, loongsonasx, f64, f64, f64, nk_b256_vec_t, nk_dot_f64x4_state_loongsonasx_t,
                        nk_b256_vec_t, nk_dot_f64x4_init_loongsonasx, nk_load_b256_loongsonasx_,
                        nk_partial_load_b64x4_serial_, nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_,
                        nk_dot_f64x4_update_loongsonasx, nk_dot_f64x4_finalize_loongsonasx, nk_store_b256_loongsonasx_,
                        nk_partial_store_b64x4_serial_,
                        /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=32 (32 i8s = 256-bit input → i32 accumulation) */
nk_define_cross_pack_size_(dots, i8, loongsonasx, i8, i8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, i8, loongsonasx)
nk_define_cross_pack_(dots, i8, loongsonasx, i8, i8, nk_b256_vec_t, nk_load_b256_loongsonasx_,
                      nk_partial_load_b8x32_serial_, nk_store_b256_loongsonasx_, nk_partial_store_b8x32_serial_,
                      /*simd_width=*/32, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_i8_serial_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, i8, loongsonasx, i8, i32, nk_b256_vec_t, nk_dot_i8x32_state_loongsonasx_t,
                           nk_b128_vec_t, nk_dot_i8x32_init_loongsonasx, nk_load_b256_loongsonasx_,
                           nk_partial_load_b8x32_serial_, nk_dot_i8x32_update_loongsonasx,
                           nk_dot_i8x32_finalize_loongsonasx, nk_store_b128_loongsonasx_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, i8, loongsonasx, i8, i8, i32, nk_b256_vec_t, nk_dot_i8x32_state_loongsonasx_t,
                        nk_b128_vec_t, nk_dot_i8x32_init_loongsonasx, nk_load_b256_loongsonasx_,
                        nk_partial_load_b8x32_serial_, nk_load_b256_loongsonasx_, nk_partial_load_b8x32_serial_,
                        nk_dot_i8x32_update_loongsonasx, nk_dot_i8x32_finalize_loongsonasx, nk_store_b128_loongsonasx_,
                        nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=32 (32 u8s = 256-bit input → u32 accumulation) */
nk_define_cross_pack_size_(dots, u8, loongsonasx, u8, u8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u8, loongsonasx)
nk_define_cross_pack_(dots, u8, loongsonasx, u8, u8, nk_b256_vec_t, nk_load_b256_loongsonasx_,
                      nk_partial_load_b8x32_serial_, nk_store_b256_loongsonasx_, nk_partial_store_b8x32_serial_,
                      /*simd_width=*/32, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_u8_serial_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u8, loongsonasx, u8, u32, nk_b256_vec_t, nk_dot_u8x32_state_loongsonasx_t,
                           nk_b128_vec_t, nk_dot_u8x32_init_loongsonasx, nk_load_b256_loongsonasx_,
                           nk_partial_load_b8x32_serial_, nk_dot_u8x32_update_loongsonasx,
                           nk_dot_u8x32_finalize_loongsonasx, nk_store_b128_loongsonasx_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, u8, loongsonasx, u8, u8, u32, nk_b256_vec_t, nk_dot_u8x32_state_loongsonasx_t,
                        nk_b128_vec_t, nk_dot_u8x32_init_loongsonasx, nk_load_b256_loongsonasx_,
                        nk_partial_load_b8x32_serial_, nk_load_b256_loongsonasx_, nk_partial_load_b8x32_serial_,
                        nk_dot_u8x32_update_loongsonasx, nk_dot_u8x32_finalize_loongsonasx, nk_store_b128_loongsonasx_,
                        nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U1
/* U1 GEMM: depth_simd_dimensions=256 (256 bits = 32 bytes per tile → u32 popcount via XVPCNT.W) */
nk_define_cross_pack_size_(dots, u1, loongsonasx, u1x8, u1x8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/256,
                           /*dimensions_per_value=*/8, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u1, loongsonasx)
nk_define_cross_pack_(dots, u1, loongsonasx, u1x8, u1x8, nk_b256_vec_t, nk_load_b256_loongsonasx_,
                      nk_partial_load_b8x32_serial_, nk_store_b256_loongsonasx_, nk_partial_store_b8x32_serial_,
                      /*simd_width=*/32, /*norm_value_type=*/u32, nk_dots_reduce_sum_u1_serial_,
                      /*depth_simd_dimensions=*/256, /*dimensions_per_value=*/8, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u1, loongsonasx, u1x8, u32, nk_b256_vec_t, nk_dot_u1x256_state_loongsonasx_t,
                           nk_b128_vec_t, nk_dot_u1x256_init_loongsonasx, nk_load_b256_loongsonasx_,
                           nk_partial_load_b1x256_serial_, nk_dot_u1x256_update_loongsonasx,
                           nk_dot_u1x256_finalize_loongsonasx, nk_store_b128_loongsonasx_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/256, /*dimensions_per_value=*/8)
nk_define_cross_packed_(dots, u1, loongsonasx, u1x8, u1x8, u32, nk_b256_vec_t, nk_dot_u1x256_state_loongsonasx_t,
                        nk_b128_vec_t, nk_dot_u1x256_init_loongsonasx, nk_load_b256_loongsonasx_,
                        nk_partial_load_b1x256_serial_, nk_load_b256_loongsonasx_, nk_partial_load_b1x256_serial_,
                        nk_dot_u1x256_update_loongsonasx, nk_dot_u1x256_finalize_loongsonasx,
                        nk_store_b128_loongsonasx_, nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/256, /*dimensions_per_value=*/8)
#endif

#if NUMKONG_DTYPE_BF16
/* BF16 GEMM: depth_simd_dimensions=16, packed stores raw bf16 (conversion is just an interleave).
 *  Both symmetric and packed use the bf16x16 update which converts inline. */
nk_define_cross_pack_size_(dots, bf16, loongsonasx, bf16, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, bf16, loongsonasx)
nk_define_cross_pack_(dots, bf16, loongsonasx, bf16, bf16, nk_b256_vec_t, nk_load_b256_loongsonasx_,
                      nk_partial_load_b16x16_serial_, nk_store_b256_loongsonasx_, nk_partial_store_b16x16_serial_,
                      /*simd_width=*/16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_bf16_serial_,
                      /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, bf16, loongsonasx, bf16, f32, nk_b256_vec_t, nk_dot_bf16x16_state_loongsonasx_t,
                           nk_b128_vec_t, nk_dot_bf16x16_init_loongsonasx, nk_load_b256_loongsonasx_,
                           nk_partial_load_b16x16_serial_, nk_dot_bf16x16_update_loongsonasx,
                           nk_dot_bf16x16_finalize_loongsonasx, nk_store_b128_loongsonasx_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, bf16, loongsonasx, bf16, bf16, f32, nk_b256_vec_t, nk_dot_bf16x16_state_loongsonasx_t,
                        nk_b128_vec_t, nk_dot_bf16x16_init_loongsonasx, nk_load_b256_loongsonasx_,
                        nk_partial_load_b16x16_serial_, nk_load_b256_loongsonasx_, nk_partial_load_b16x16_serial_,
                        nk_dot_bf16x16_update_loongsonasx, nk_dot_bf16x16_finalize_loongsonasx,
                        nk_store_b128_loongsonasx_, nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_loongsonasx(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                                 nk_size_t b_stride, void *b_packed,
                                                                 nk_size_t columns_begin, nk_size_t columns_end,
                                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_loongsonasx_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/8, sizeof(nk_bf16_t),
                                                                 columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_loongsonasx_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                            (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_reduce_sumsq_bf16_serial_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F16
/*  F16 GEMM: symmetric uses 256-bit raw f16 tiles, depth_simd_dimensions = 16, with hardware
 *  xvfcvtl and xvfcvth, while packed pre-converts to f32 during packing, depth_simd_dimensions = 8,
 *  since conversion is expensive. */
nk_define_cross_pack_size_(dots, f16, loongsonasx, f16, f32, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f16, loongsonasx)
nk_define_cross_pack_(dots, f16, loongsonasx, f16, f32, nk_b256_vec_t, nk_load_f16x8_to_f32x8_loongsonasx_,
                      nk_partial_load_f16x8_to_f32x8_loongsonasx_, nk_store_b256_loongsonasx_,
                      nk_partial_store_b32x8_serial_, /*simd_width=*/8, /*norm_value_type=*/f32,
                      nk_dots_reduce_sumsq_f16_serial_, /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1,
                      nk_cross_pack_scales_bytes_serial_, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f16, loongsonasx, f16, f32, nk_b256_vec_t, nk_dot_f16x16_state_loongsonasx_t,
                           nk_b128_vec_t, nk_dot_f16x16_init_loongsonasx, nk_load_b256_loongsonasx_,
                           nk_partial_load_b16x16_serial_, nk_dot_f16x16_update_loongsonasx,
                           nk_dot_f16x16_finalize_loongsonasx, nk_store_b128_loongsonasx_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f16, loongsonasx, f16, f32, f32, nk_b256_vec_t, nk_dot_through_f32_state_loongsonasx_t_,
                        nk_b128_vec_t, nk_dot_through_f32_init_loongsonasx_, nk_load_f16x8_to_f32x8_loongsonasx_,
                        nk_partial_load_f16x8_to_f32x8_loongsonasx_, nk_load_b256_loongsonasx_,
                        nk_partial_load_b32x8_serial_, nk_dot_through_f32_update_loongsonasx_,
                        nk_dot_through_f32_finalize_loongsonasx_, nk_store_b128_loongsonasx_,
                        nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_loongsonasx(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                                nk_size_t b_stride, void *b_packed,
                                                                nk_size_t columns_begin, nk_size_t columns_end,
                                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_loongsonasx_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/8, sizeof(nk_f32_t),
                                                                 columns_begin);
    nk_f32_t *packed = (nk_f32_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_f16_to_f32_loongsonasx_(b, b_stride, columns_begin, columns_end, depth,
                                                   packed + columns_begin * values_stride, values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_reduce_sumsq_f16_serial_(b + column, depth, b_stride);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOTS

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_LOONGSONASX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_
#endif // NUMKONG_ARCH_LOONGARCH64_
#endif // NUMKONG_DOTS_LOONGSONASX_H
