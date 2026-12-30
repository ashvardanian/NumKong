/**
 *  @file include/numkong/dots/neonbfdot.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SIMD-accelerated Batched Dot Products for NEON BF16.
 *
 *  @sa c/numkong/dots.h
 */
#ifndef NUMKONG_DOTS_NEONBFDOT_H
#define NUMKONG_DOTS_NEONBFDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONBFDOT_

#include "numkong/dots/serial.h" // `nk_dots_packed_buffer_header_t`
#include "numkong/dots/neon.h" // `nk_dots_transpose_rows_b16_neon_`, `nk_dots_rebased_scan_f32x4_neon_`
#include "numkong/dot/neonbfdot.h"    // `nk_dot_state_bf16x8_neonbfdot_t`
#include "numkong/reduce/neonbfdot.h" // `nk_reduce_moments_chunked_bf16_neonbfdot_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+bf16")
#endif

#pragma region Norms

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_bf16_neonbfdot_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_bf16_neonbfdot_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

#pragma endregion Norms

#pragma region Packed Tiles

/** Loads the first @p count of at most 8 BF16 values at @p source, zero past them. */
NUMKONG_INLINE bfloat16x8_t nk_dots_packed_load_bf16x8_neonbfdot_(nk_bf16_t const *source, nk_size_t count) {
    nk_b128_vec_t values_vec;
    if (count == 8) nk_load_b128_neon_(source, &values_vec);
    else nk_partial_load_b16x8_neon_(source, &values_vec, count);
    return vreinterpretq_bf16_u16(values_vec.u16x8);
}

/** Widens the first @p live of at most 8 depth values from @p depth_index of BF16 row @p a_row
 *  into @p a_f32s, and of the four packed columns in @p b_columns into @p b_f32x4, one vector of
 *  the four columns per depth value. */
NUMKONG_INLINE void nk_dots_packed_rebase_load_bf16_neonbfdot_(nk_bf16_t const *a_row,
                                                               nk_bf16_t const *const *b_columns, nk_size_t depth_index,
                                                               nk_size_t live, nk_f32_t *a_f32s, float32x4_t *b_f32x4) {
    uint16x8_t const a_u16x8 = vreinterpretq_u16_bf16(nk_dots_packed_load_bf16x8_neonbfdot_(a_row + depth_index, live));
    vst1q_f32(a_f32s, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a_u16x8), 16)));
    vst1q_f32(a_f32s + 4, vreinterpretq_f32_u32(vshll_high_n_u16(a_u16x8, 16)));
    uint16x8_t b_u16x8[4];
    for (nk_size_t column = 0; column != 4; ++column)
        b_u16x8[column] = vreinterpretq_u16_bf16(
            nk_dots_packed_load_bf16x8_neonbfdot_(b_columns[column] + depth_index, 8));
    uint32x4_t const low01_u32x4 = vreinterpretq_u32_u16(vzip1q_u16(b_u16x8[0], b_u16x8[1]));
    uint32x4_t const low23_u32x4 = vreinterpretq_u32_u16(vzip1q_u16(b_u16x8[2], b_u16x8[3]));
    uint32x4_t const high01_u32x4 = vreinterpretq_u32_u16(vzip2q_u16(b_u16x8[0], b_u16x8[1]));
    uint32x4_t const high23_u32x4 = vreinterpretq_u32_u16(vzip2q_u16(b_u16x8[2], b_u16x8[3]));
    uint16x8_t const pairs_u16x8[4] = {vreinterpretq_u16_u32(vzip1q_u32(low01_u32x4, low23_u32x4)),
                                       vreinterpretq_u16_u32(vzip2q_u32(low01_u32x4, low23_u32x4)),
                                       vreinterpretq_u16_u32(vzip1q_u32(high01_u32x4, high23_u32x4)),
                                       vreinterpretq_u16_u32(vzip2q_u32(high01_u32x4, high23_u32x4))};
    for (nk_size_t pair = 0; pair != 4; ++pair) {
        b_f32x4[pair * 2] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(pairs_u16x8[pair]), 16));
        b_f32x4[pair * 2 + 1] = vreinterpretq_f32_u32(vshll_high_n_u16(pairs_u16x8[pair], 16));
    }
}

/** Recomputes each output of @p result that came out infinite or NaN, from BF16 row @p a_row and
 *  its packed column in @p b_columns over @p depth values, as the rebased F32 sum of
 *  @c nk_dots_gradients_rebased_f32_serial_: a lane per column sums its depth in order with the
 *  same operations, so the outputs match it bit for bit. It runs rarely, so stays out of line. */
NUMKONG_OUTLINED void nk_dots_packed_rebase_bf16_neonbfdot_(nk_bf16_t const *a_row, nk_bf16_t const *const *b_columns,
                                                            nk_size_t depth, nk_b128_vec_t *result) {
    uint32x4_t classes_u32x4 = vdupq_n_u32(0);
    int32x4_t exponent_i32x4 = vdupq_n_s32(-(1 << 30));
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
    nk_f32_t a_f32s[8];
    float32x4_t b_f32x4[8];
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 8) {
        nk_size_t const live = depth - depth_index < 8 ? depth - depth_index : 8;
        nk_dots_packed_rebase_load_bf16_neonbfdot_(a_row, b_columns, depth_index, live, a_f32s, b_f32x4);
        for (nk_size_t step = 0; step != live; ++step)
            nk_dots_rebased_scan_f32x4_neon_(vdupq_n_f32(a_f32s[step]), b_f32x4[step], &classes_u32x4, &exponent_i32x4);
    }
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 8) {
        nk_size_t const live = depth - depth_index < 8 ? depth - depth_index : 8;
        nk_dots_packed_rebase_load_bf16_neonbfdot_(a_row, b_columns, depth_index, live, a_f32s, b_f32x4);
        for (nk_size_t step = 0; step != live; ++step)
            sum_f32x4 = nk_dots_rebased_add_f32x4_neon_(vdupq_n_f32(a_f32s[step]), b_f32x4[step], exponent_i32x4,
                                                        sum_f32x4);
    }
    nk_dots_rebased_store_f32x4_neon_(sum_f32x4, exponent_i32x4, classes_u32x4, result->f32s, 4);
}

/** Reduces four BFDOT states of row @p a_row to four F32 outputs, summing again through
 *  @c nk_dots_packed_rebase_bf16_neonbfdot_ any that came out infinite or NaN, as lanes and partial
 *  sums can overflow on the way to a finite dot. */
NUMKONG_INLINE void nk_dots_packed_finalize_bf16_neonbfdot_(nk_dot_state_bf16x8_neonbfdot_t const *states,
                                                            nk_bf16_t const *a_row, nk_bf16_t const *const *b_columns,
                                                            nk_size_t depth, nk_b128_vec_t *result) {
    nk_dot_finalize_bf16x8_neonbfdot(states, states + 1, states + 2, states + 3, depth, result);
    uint32x4_t const exponent_u32x4 = vdupq_n_u32(0x7F800000u);
    if (vmaxvq_u32(vceqq_u32(vandq_u32(result->u32x4, exponent_u32x4), exponent_u32x4)))
        nk_dots_packed_rebase_bf16_neonbfdot_(a_row, b_columns, depth, result);
}

/** Adds depth values @p depth_begin to @p depth_end of four rows of @p a, @p a_stride bytes
 *  apart, times four packed B columns into @p states, then their next @p tail_dimensions. */
NUMKONG_INLINE void nk_dots_packed_rows4_bf16_neonbfdot_(nk_bf16_t const *a, nk_size_t a_stride,
                                                         nk_bf16_t const *const *b_columns, nk_size_t depth_begin,
                                                         nk_size_t depth_end, nk_size_t tail_dimensions,
                                                         nk_dot_state_bf16x8_neonbfdot_t *states) {
    nk_bf16_t const *a_rows[4];
    float32x4_t sums_f32x4[4][4];
    for (nk_size_t row = 0; row != 4; ++row) {
        a_rows[row] = (nk_bf16_t const *)nk_advance_bytes_const_(a, row * a_stride);
        for (nk_size_t column = 0; column != 4; ++column) sums_f32x4[row][column] = states[row * 4 + column].sum_f32x4;
    }
    bfloat16x8_t a_bf16x8[4], b_bf16x8[4];
    for (nk_size_t depth_index = depth_begin; depth_index < depth_end; depth_index += 8) {
        for (nk_size_t row = 0; row != 4; ++row)
            a_bf16x8[row] = nk_dots_packed_load_bf16x8_neonbfdot_(a_rows[row] + depth_index, 8);
        for (nk_size_t column = 0; column != 4; ++column)
            b_bf16x8[column] = nk_dots_packed_load_bf16x8_neonbfdot_(b_columns[column] + depth_index, 8);
        for (nk_size_t row = 0; row != 4; ++row)
            for (nk_size_t column = 0; column != 4; ++column)
                sums_f32x4[row][column] = vbfdotq_f32(sums_f32x4[row][column], a_bf16x8[row], b_bf16x8[column]);
    }
    if (tail_dimensions) {
        for (nk_size_t row = 0; row != 4; ++row)
            a_bf16x8[row] = nk_dots_packed_load_bf16x8_neonbfdot_(a_rows[row] + depth_end, tail_dimensions);
        for (nk_size_t column = 0; column != 4; ++column)
            b_bf16x8[column] = nk_dots_packed_load_bf16x8_neonbfdot_(b_columns[column] + depth_end, 8);
        for (nk_size_t row = 0; row != 4; ++row)
            for (nk_size_t column = 0; column != 4; ++column)
                sums_f32x4[row][column] = vbfdotq_f32(sums_f32x4[row][column], a_bf16x8[row], b_bf16x8[column]);
    }
    for (nk_size_t row = 0; row != 4; ++row)
        for (nk_size_t column = 0; column != 4; ++column) states[row * 4 + column].sum_f32x4 = sums_f32x4[row][column];
}

/** Adds depth values @p depth_begin to @p depth_end of one row of @p a times four packed B columns
 *  into @p states, then their next @p tail_dimensions. */
NUMKONG_INLINE void nk_dots_packed_row_bf16_neonbfdot_(nk_bf16_t const *a, nk_bf16_t const *const *b_columns,
                                                       nk_size_t depth_begin, nk_size_t depth_end,
                                                       nk_size_t tail_dimensions,
                                                       nk_dot_state_bf16x8_neonbfdot_t *states) {
    float32x4_t sums_f32x4[4];
    for (nk_size_t column = 0; column != 4; ++column) sums_f32x4[column] = states[column].sum_f32x4;
    for (nk_size_t depth_index = depth_begin; depth_index < depth_end; depth_index += 8) {
        bfloat16x8_t const a_bf16x8 = nk_dots_packed_load_bf16x8_neonbfdot_(a + depth_index, 8);
        for (nk_size_t column = 0; column != 4; ++column)
            sums_f32x4[column] = vbfdotq_f32(sums_f32x4[column], a_bf16x8,
                                             nk_dots_packed_load_bf16x8_neonbfdot_(b_columns[column] + depth_index, 8));
    }
    if (tail_dimensions) {
        bfloat16x8_t const a_bf16x8 = nk_dots_packed_load_bf16x8_neonbfdot_(a + depth_end, tail_dimensions);
        for (nk_size_t column = 0; column != 4; ++column)
            sums_f32x4[column] = vbfdotq_f32(sums_f32x4[column], a_bf16x8,
                                             nk_dots_packed_load_bf16x8_neonbfdot_(b_columns[column] + depth_end, 8));
    }
    for (nk_size_t column = 0; column != 4; ++column) states[column].sum_f32x4 = sums_f32x4[column];
}

/** Writes 8 columns of C for @p row_count of at most 3 rows of @p a over the whole depth, loading
 *  each step of the 8 packed columns at @p b_column, @p depth_padded values apart, once for every
 *  row: the shape of a matrix-vector product, where too few rows share a depth panel. */
NUMKONG_INLINE void nk_dots_packed_rows_columns8_bf16_neonbfdot_(nk_bf16_t const *a, nk_size_t a_stride,
                                                                 nk_size_t row_count, nk_bf16_t const *b_column,
                                                                 nk_size_t depth_padded, nk_size_t depth, nk_f32_t *c,
                                                                 nk_size_t c_stride) {
    nk_size_t const aligned_depth = depth / 8 * 8, tail_dimensions = depth - aligned_depth;
    nk_bf16_t const *a_rows[3], *b_columns[8];
    nk_dot_state_bf16x8_neonbfdot_t states[3][8];
    for (nk_size_t row = 0; row != row_count; ++row) {
        a_rows[row] = (nk_bf16_t const *)nk_advance_bytes_const_(a, row * a_stride);
        for (nk_size_t column = 0; column != 8; ++column) nk_dot_init_bf16x8_neonbfdot(&states[row][column]);
    }
    bfloat16x8_t a_bf16x8[3];
    for (nk_size_t depth_index = 0; depth_index < aligned_depth; depth_index += 8) {
        for (nk_size_t row = 0; row != row_count; ++row)
            a_bf16x8[row] = nk_dots_packed_load_bf16x8_neonbfdot_(a_rows[row] + depth_index, 8);
        for (nk_size_t column = 0; column != 8; ++column) {
            bfloat16x8_t const b_bf16x8 = nk_dots_packed_load_bf16x8_neonbfdot_(
                b_column + column * depth_padded + depth_index, 8);
            for (nk_size_t row = 0; row != row_count; ++row)
                states[row][column].sum_f32x4 = vbfdotq_f32(states[row][column].sum_f32x4, a_bf16x8[row], b_bf16x8);
        }
    }
    if (tail_dimensions) {
        for (nk_size_t row = 0; row != row_count; ++row)
            a_bf16x8[row] = nk_dots_packed_load_bf16x8_neonbfdot_(a_rows[row] + aligned_depth, tail_dimensions);
        for (nk_size_t column = 0; column != 8; ++column) {
            bfloat16x8_t const b_bf16x8 = nk_dots_packed_load_bf16x8_neonbfdot_(
                b_column + column * depth_padded + aligned_depth, 8);
            for (nk_size_t row = 0; row != row_count; ++row)
                states[row][column].sum_f32x4 = vbfdotq_f32(states[row][column].sum_f32x4, a_bf16x8[row], b_bf16x8);
        }
    }
    for (nk_size_t column = 0; column != 8; ++column) b_columns[column] = b_column + column * depth_padded;
    for (nk_size_t row = 0; row != row_count; ++row) {
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c, row * c_stride);
        nk_b128_vec_t result_vec;
        nk_dots_packed_finalize_bf16_neonbfdot_(states[row], a_rows[row], b_columns, depth, &result_vec);
        nk_store_b128_neon_(&result_vec, c_row);
        nk_dots_packed_finalize_bf16_neonbfdot_(states[row] + 4, a_rows[row], b_columns + 4, depth, &result_vec);
        nk_store_b128_neon_(&result_vec, c_row + 4);
    }
}

/** Writes @p tile_columns of at most 4 columns of C for @p block_count rows of @p a, walking depth
 *  in panels and carrying each output's accumulator in @p states from one panel to the next. */
NUMKONG_INLINE void nk_dots_packed_columns4_bf16_neonbfdot_(nk_bf16_t const *a, nk_size_t a_stride,
                                                            nk_bf16_t const *const *b_columns, nk_size_t tile_columns,
                                                            nk_size_t block_count, nk_size_t depth, nk_f32_t *c,
                                                            nk_size_t c_stride,
                                                            nk_dot_state_bf16x8_neonbfdot_t *states) {
    // Four 2048-deep B panels take 16 KiB, leaving L1 room for A's rows and the accumulators
    nk_size_t const panel_depth = 2048;
    nk_size_t const aligned_depth = depth / 8 * 8, tail_dimensions = depth - aligned_depth;

    for (nk_size_t state = 0; state != block_count * 4; ++state) nk_dot_init_bf16x8_neonbfdot(&states[state]);
    nk_size_t depth_begin = 0;
    do {
        nk_size_t const depth_end = aligned_depth - depth_begin > panel_depth ? depth_begin + panel_depth
                                                                              : aligned_depth;
        nk_size_t const panel_tail = depth_end == aligned_depth ? tail_dimensions : 0;
        nk_size_t row = 0;
        for (; row + 4 <= block_count; row += 4)
            nk_dots_packed_rows4_bf16_neonbfdot_((nk_bf16_t const *)nk_advance_bytes_const_(a, row * a_stride),
                                                 a_stride, b_columns, depth_begin, depth_end, panel_tail,
                                                 &states[row * 4]);
        for (; row != block_count; ++row)
            nk_dots_packed_row_bf16_neonbfdot_((nk_bf16_t const *)nk_advance_bytes_const_(a, row * a_stride), b_columns,
                                               depth_begin, depth_end, panel_tail, &states[row * 4]);
        depth_begin = depth_end;
    } while (depth_begin != aligned_depth);

    for (nk_size_t row = 0; row != block_count; ++row) {
        nk_b128_vec_t result_vec;
        nk_dots_packed_finalize_bf16_neonbfdot_(&states[row * 4],
                                                (nk_bf16_t const *)nk_advance_bytes_const_(a, row * a_stride),
                                                b_columns, depth, &result_vec);
        nk_byte_t *c_row = (nk_byte_t *)c + row * c_stride;
        if (tile_columns == 4) nk_store_b128_neon_(&result_vec, c_row);
        else nk_partial_store_b32x4_neon_(&result_vec, c_row, tile_columns);
    }
}

NUMKONG_INLINE void nk_dots_packed_bf16_neonbfdot_(nk_bf16_t const *a, void const *b_packed, nk_size_t a_stride,
                                                   nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                   nk_size_t first_column, nk_size_t columns, nk_f32_t *tile,
                                                   nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_bf16_t const *packed = (nk_bf16_t const *)nk_advance_bytes_const_(b_packed,
                                                                         sizeof(nk_dots_packed_buffer_header_t));
    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // 64 rows of 4 accumulators take 4 KiB of stack, and their 2048-deep A panel 256 KiB of L2
    nk_dot_state_bf16x8_neonbfdot_t states[64 * 4];
    nk_size_t const block_rows = sizeof(states) / sizeof(states[0]) / 4;
    for (nk_size_t block_first = first_row; block_first < row_end; block_first += block_rows) {
        nk_size_t const block_count = row_end - block_first < block_rows ? row_end - block_first : block_rows;
        nk_bf16_t const *a_block = (nk_bf16_t const *)nk_advance_bytes_const_(a, block_first * a_stride);
        nk_f32_t *c_block = (nk_f32_t *)nk_advance_bytes_(tile, (block_first - first_row) * tile_stride);
        nk_size_t column_first = first_column;
        // Fewer than 4 rows share no depth panel, so 8 columns at a time reuse each load of A
        for (; block_count < 4 && column_first + 8 <= column_end; column_first += 8) {
            nk_bf16_t const *b_column = packed + column_first * depth_padded;
            nk_f32_t *c_columns = c_block + (column_first - first_column);
            // Constant row counts keep each variant's accumulators in registers
            if (block_count == 1)
                nk_dots_packed_rows_columns8_bf16_neonbfdot_(a_block, a_stride, 1, b_column, depth_padded, depth,
                                                             c_columns, tile_stride);
            else if (block_count == 2)
                nk_dots_packed_rows_columns8_bf16_neonbfdot_(a_block, a_stride, 2, b_column, depth_padded, depth,
                                                             c_columns, tile_stride);
            else
                nk_dots_packed_rows_columns8_bf16_neonbfdot_(a_block, a_stride, 3, b_column, depth_padded, depth,
                                                             c_columns, tile_stride);
        }
        for (; column_first < column_end; column_first += 4) {
            nk_size_t const tile_columns = column_end - column_first < 4 ? column_end - column_first : 4;
            nk_bf16_t const *b_columns[4];
            for (nk_size_t column = 0; column != 4; ++column)
                b_columns[column] = packed + (column_first + (column < tile_columns ? column : 0)) * depth_padded;
            nk_dots_packed_columns4_bf16_neonbfdot_(a_block, a_stride, b_columns, tile_columns, block_count, depth,
                                                    c_block + (column_first - first_column), tile_stride, states);
        }
    }
}

#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_(nk_dots_pack_bf16_neonbfdot_, nk_bf16_k, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b16x8_neon_, nk_store_b128_neon_, nk_partial_store_b16x8_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_bf16_neonbfdot_, /*simd_width=*/8,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_bf16_neonbfdot_, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_bf16x8_neonbfdot_t, nk_b128_vec_t, nk_dot_init_bf16x8_neonbfdot, nk_load_b128_neon_,
                     nk_partial_load_b16x8_neon_, nk_load_b128_neon_, nk_partial_load_b16x8_neon_,
                     nk_dot_update_bf16x8_neonbfdot, nk_dot_finalize_bf16x8_neonbfdot, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_symmetric_(nk_dots_symmetric_bf16_neonbfdot_, nk_dots_tile_bf16_neonbfdot_, nk_dots_sums_none_serial_,
                          nk_bf16_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS

#pragma endregion Packed Tiles

/* BF16 GEMM: depth_simd_dimensions=8 (8 bf16s = 16 bytes = NEON register width) */
#if NUMKONG_TARGET_NEONBFDOT
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_entries_(bf16, neonbfdot, nk_bf16_t, nk_f32_t, nk_dots_pack_bf16_neonbfdot_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
NUMKONG_API nk_status_t nk_dots_symmetric_workspace_bf16_neonbfdot(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_bf16_neonbfdot(nk_bf16_t const *vectors, nk_size_t vector_count,
                                                         nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                         nk_size_t result_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
                                                         nk_stream_t stream) {
    nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_bf16_neonbfdot_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end,
                                      workspace);
    return nk_success_k;
}
#endif
NUMKONG_API nk_status_t nk_dots_packed_workspace_bf16_neonbfdot(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_bf16_neonbfdot(nk_bf16_t const *a, void const *b_packed, nk_f32_t *c,
                                                      nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                      nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                      nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_dots_packed_validate_(b_packed, columns, depth);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_bf16_neonbfdot_(a, b_packed, a_stride, depth, 0, rows, 0, columns, c, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_neonbfdot(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                               nk_size_t b_stride, void *b_packed,
                                                               nk_size_t columns_begin, nk_size_t columns_end,
                                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/8, sizeof(nk_bf16_t),
                                                              columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_neon_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                     (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_bf16_neonbfdot_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_NEONBFDOT

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONBFDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOTS_NEONBFDOT_H
