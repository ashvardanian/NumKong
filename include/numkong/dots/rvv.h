/**
 *  @file include/numkong/dots/rvv.h
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief SIMD-accelerated Batched Dot Products for RISC-V.
 *
 *  @sa c/numkong/dots.h
 *
 *  Custom RVV-native register-tiled GEMM implementation, analogous to how AMX in dots/sapphireamx.h
 *  and SME in dots/sme.h each have their own unique implementations independent of the
 *  cross-product macros.
 *
 *  RVV's variable-length vectors and widening multiply-accumulate, @c vfwmacc, make it
 *  fundamentally different from fixed-width SIMD. Key design choices:
 *
 *  - f32 GEMM: uses @c vfwmacc_vv_f64m4 for f64 accumulation, a vector-vector widened FMA,
 *    processing 4 rows per tile via rows_per_tile=4. Narrowed to f32 on store.
 *  - f64 GEMM: every output is a Dot2 product from @c nk_dot_f64_rvv, TwoProd via @c vfmsac and
 *    TwoSum per lane, with the compensation kept through the horizontal reduction.
 *  - B packing: column-panel layout with cache-line padding. Each depth step loads a chunk with
 *    @c vle, converts it in registers and stores it contiguously.
 *  - Edge handling: RVV's @c vsetvl returns actual VL for partial vectors — no separate edge kernel
 *    needed.
 *  - Vectorization axis: depth, the k dimension. Each inner loop iteration loads a chunk of both A
 *    and B along depth, computing element-wise widened FMA.
 *
 *  e2m3 GEMM uses integer arithmetic via a LUT, mapping a 5-bit magnitude to an i8 value times 16.
 *  B is pre-packed as signed i8, and A is converted on-the-fly via a @c vluxei8 gather. @c vwmul
 *  widens i8 to i16, then @c vwadd_wv accumulates i32+=i16 for K-vectorized accumulation, with the
 *  final result scaled by 1/256. It processes 4 rows per tile via rows_per_tile=4.
 *
 *  e3m2 GEMM uses integer arithmetic via a LUT, mapping a 5-bit magnitude to an i16 value times 16.
 *  B is pre-packed as signed i16, and A is converted on-the-fly via a @c vluxei16 gather. @c vwmacc
 *  performs a widening i16 × i16 → i32 K-vectorized MAC, with the final result scaled by 1/256. It
 *  processes 2 rows per tile via rows_per_tile=2, a wider accumulator element.
 *
 *  e4m3 GEMM gathers from an f32 LUT, mapping a 7-bit magnitude to an f32 bit pattern across 128
 *  entries. B is pre-packed as f32, and A is converted on-the-fly via a @c vluxei32 gather with
 *  sign injection, bit 7 to bit 31. It accumulates in f32 via @c vfmacc_vv_f32m2 and processes 2
 *  rows per tile via rows_per_tile=2, as the u32m2 gather indices are register-heavy.
 *
 *  e5m2 GEMM reuses e4m3's f32 LUT gather with different contents; its 5 exponent bits trade range
 *  for precision versus e4m3, at 2 rows/tile via rows_per_tile=2.
 */
#ifndef NUMKONG_DOTS_RVV_H
#define NUMKONG_DOTS_RVV_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVV_

#include "numkong/types.h"       // `nk_workspace_t`
#include "numkong/dots/serial.h" // `nk_cross_packed_buffer_header_t`
#include "numkong/cast/rvv.h"   // `nk_bf16m1_to_f32m2_rvv_`
#include "numkong/dot/rvv.h"    // `nk_dot2_f64_rvv_`
#include "numkong/reduce/rvv.h" // `nk_reduce_moments_contiguous_f32_rvv_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

/** E2M3 magnitude LUT: 5-bit magnitude → unsigned value × 16 (u8). Shared across the pack,
 *  packed, and symmetric kernels. */
static nk_u8_t const nk_e2m3_magnitude_lut_rvv_[32] = {0,  2,  4,  6,  8,  10, 12, 14,  16,  18, 20,
                                                       22, 24, 26, 28, 30, 32, 36, 40,  44,  48, 52,
                                                       56, 60, 64, 72, 80, 88, 96, 104, 112, 120};

/** E2M1 LUT: 4-bit code → signed value × 2 (i8), sign included. Shared across the pack, packed, and
 *  symmetric kernels. */
static nk_i8_t const nk_e2m1_doubled_lut_rvv_[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/** E3M2 magnitude LUT: 5-bit magnitude → unsigned value × 16 (u16). Shared across the pack,
 *  packed, and symmetric kernels. */
static nk_u16_t const nk_e3m2_magnitude_lut_rvv_[32] = {0,  1,   2,   3,   4,   5,   6,   7,   8,   10, 12,
                                                        14, 16,  20,  24,  28,  32,  40,  48,  56,  64, 80,
                                                        96, 112, 128, 160, 192, 224, 256, 320, 384, 448};

/*  Norm helpers shared by every RVV pack and finalizer, each the sum of squares of a contiguous
 *  row, so the packed and A-side norms come from the same kernel. */
NUMKONG_INLINE nk_f64_t nk_dots_reduce_sumsq_f64_rvv_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f64_rvv_(data, count, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f64_t nk_dots_reduce_sumsq_f32_rvv_(nk_f32_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f32_rvv_(data, count, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_bf16_rvv_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_bf16_rvv_(data, count, &sum, &sumsq);
    nk_reduce_moments_rescan_bf16_serial_(data, count, sizeof(nk_bf16_t), &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_f16_rvv_(nk_f16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f16_rvv_(data, count, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e5m2_rvv_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e5m2_rvv_(data, count, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e4m3_rvv_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e4m3_rvv_(data, count, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e3m2_rvv_(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e3m2_rvv_(data, count, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e2m3_rvv_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e2m3_rvv_(data, count, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_i8_rvv_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i8_rvv_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}
NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_u8_rvv_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u8_rvv_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e2m1_rvv_(nk_e2m1x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_unused_(stride);
    nk_u8_t const *bytes = (nk_u8_t const *)data;
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e8m1();
    vuint32m4_t quadrupled_sumsq_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);
    for (nk_size_t pass = 0; pass < 2; ++pass) {
        nk_size_t remaining = pass == 0 ? nk_size_divide_round_up_(count, 2) : count / 2;
        nk_u8_t const *cursor = bytes;
        for (nk_size_t vector_length; remaining > 0; remaining -= vector_length, cursor += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t raw_u8m1 = __riscv_vle8_v_u8m1(cursor, vector_length);
            vuint8m1_t nibble_u8m1 = pass == 0 ? __riscv_vand_vx_u8m1(raw_u8m1, 0x0F, vector_length)
                                               : __riscv_vsrl_vx_u8m1(raw_u8m1, 4, vector_length);
            vint8m1_t doubled_i8m1 = __riscv_vluxei8_v_i8m1(nk_e2m1_doubled_lut_rvv_, nibble_u8m1, vector_length);
            vuint16m2_t squares_u16m2 = __riscv_vreinterpret_v_i16m2_u16m2(
                __riscv_vwmul_vv_i16m2(doubled_i8m1, doubled_i8m1, vector_length));
            quadrupled_sumsq_u32m4 = __riscv_vwaddu_wv_u32m4_tu(quadrupled_sumsq_u32m4, quadrupled_sumsq_u32m4,
                                                                squares_u16m2, vector_length);
        }
    }
    nk_u32_t quadrupled_sumsq = __riscv_vmv_x_s_u32m1_u32(
        __riscv_vredsum_vs_u32m4_u32m1(quadrupled_sumsq_u32m4, __riscv_vmv_v_x_u32m1(0, 1), max_vector_length));
    return (nk_f32_t)quadrupled_sumsq * 0.25f;
}

#pragma region F32 Floats

/**
 *  @brief f32 packed GEMM kernel: C += A * B_packed^T with f64 widened accumulation.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    acc_f64 = sum_k  f64(a[row][k]) * f64(b_packed[column][k])
 *  using @c vfwmacc_vv_f64m4 which widens both operands from f32m2 to f64m4.
 *
 *  Register tile: process 4 rows per iteration (rows_per_tile=4).
 *  Each row loads its own A vector; B vector is shared across rows per depth chunk.
 */
NUMKONG_INLINE void nk_dots_packed_tile_f32_rvv_(nk_f32_t const *a_matrix, void const *b_packed_buffer,
                                                 nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                 nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                 nk_f64_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_f32_t const *packed_data = (nk_f32_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                            sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=4 register tile over rows
    nk_size_t row = first_row;
    for (; row + 4 <= row_end; row += 4) {
        nk_f32_t const *a_row_0 = (nk_f32_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_f32_t const *a_row_1 = (nk_f32_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_f32_t const *a_row_2 = (nk_f32_t const *)nk_advance_bytes_const_(a_matrix, (row + 2) * a_stride);
        nk_f32_t const *a_row_3 = (nk_f32_t const *)nk_advance_bytes_const_(a_matrix, (row + 3) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_f64_t *c_row_0 = (nk_f64_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_f64_t *c_row_1 = (nk_f64_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);
        nk_f64_t *c_row_2 = (nk_f64_t *)(tile_bytes + (row + 2 - first_row) * tile_stride);
        nk_f64_t *c_row_3 = (nk_f64_t *)(tile_bytes + (row + 3 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_f32_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat64m4_t accumulator_0_f64m4 = __riscv_vfmv_v_f_f64m4(0.0, max_vector_length);
            vfloat64m4_t accumulator_1_f64m4 = __riscv_vfmv_v_f_f64m4(0.0, max_vector_length);
            vfloat64m4_t accumulator_2_f64m4 = __riscv_vfmv_v_f_f64m4(0.0, max_vector_length);
            vfloat64m4_t accumulator_3_f64m4 = __riscv_vfmv_v_f_f64m4(0.0, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t b_vector_f32m2 = __riscv_vle32_v_f32m2(b_column + k, vector_length);
                vfloat32m2_t a_vector_0_f32m2 = __riscv_vle32_v_f32m2(a_row_0 + k, vector_length);
                vfloat32m2_t a_vector_1_f32m2 = __riscv_vle32_v_f32m2(a_row_1 + k, vector_length);
                vfloat32m2_t a_vector_2_f32m2 = __riscv_vle32_v_f32m2(a_row_2 + k, vector_length);
                vfloat32m2_t a_vector_3_f32m2 = __riscv_vle32_v_f32m2(a_row_3 + k, vector_length);
                accumulator_0_f64m4 = __riscv_vfwmacc_vv_f64m4_tu(accumulator_0_f64m4, a_vector_0_f32m2, b_vector_f32m2,
                                                                  vector_length);
                accumulator_1_f64m4 = __riscv_vfwmacc_vv_f64m4_tu(accumulator_1_f64m4, a_vector_1_f32m2, b_vector_f32m2,
                                                                  vector_length);
                accumulator_2_f64m4 = __riscv_vfwmacc_vv_f64m4_tu(accumulator_2_f64m4, a_vector_2_f32m2, b_vector_f32m2,
                                                                  vector_length);
                accumulator_3_f64m4 = __riscv_vfwmacc_vv_f64m4_tu(accumulator_3_f64m4, a_vector_3_f32m2, b_vector_f32m2,
                                                                  vector_length);
            }

            // Horizontal reduce directly to f64
            vfloat64m1_t zero_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
            c_row_0[column - first_column] = __riscv_vfmv_f_s_f64m1_f64(
                __riscv_vfredusum_vs_f64m4_f64m1(accumulator_0_f64m4, zero_f64m1, max_vector_length));
            c_row_1[column - first_column] = __riscv_vfmv_f_s_f64m1_f64(
                __riscv_vfredusum_vs_f64m4_f64m1(accumulator_1_f64m4, zero_f64m1, max_vector_length));
            c_row_2[column - first_column] = __riscv_vfmv_f_s_f64m1_f64(
                __riscv_vfredusum_vs_f64m4_f64m1(accumulator_2_f64m4, zero_f64m1, max_vector_length));
            c_row_3[column - first_column] = __riscv_vfmv_f_s_f64m1_f64(
                __riscv_vfredusum_vs_f64m4_f64m1(accumulator_3_f64m4, zero_f64m1, max_vector_length));
        }
    }
    // Remainder rows (mr < 4)
    for (; row < row_end; ++row) {
        nk_f32_t const *a_row = (nk_f32_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_f64_t *c_row = (nk_f64_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_f32_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat64m4_t accumulator_f64m4 = __riscv_vfmv_v_f_f64m4(0.0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t b_vector_f32m2 = __riscv_vle32_v_f32m2(b_column + k, vector_length);
                vfloat32m2_t a_vector_f32m2 = __riscv_vle32_v_f32m2(a_row + k, vector_length);
                accumulator_f64m4 = __riscv_vfwmacc_vv_f64m4_tu(accumulator_f64m4, a_vector_f32m2, b_vector_f32m2,
                                                                vector_length);
            }
            vfloat64m1_t zero_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
            c_row[column - first_column] = __riscv_vfmv_f_s_f64m1_f64(
                __riscv_vfredusum_vs_f64m4_f64m1(accumulator_f64m4, zero_f64m1, max_vector_length));
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_f32_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_f32_rvv_(nk_f32_t const *a_matrix, void const *b_packed_buffer,
                                                    nk_f64_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                    nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_f64_t *c_row = (nk_f64_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_f32_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                 c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_f32_rvv_(nk_f32_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                     nk_size_t stride, nk_f64_t *result, nk_size_t result_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    nk_size_t const stride_elements = stride / sizeof(nk_f32_t);
    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f64_t *result_row = (nk_f64_t *)nk_advance_bytes_(result, i * result_stride);
        nk_f32_t const *a_i = vectors + i * stride_elements;
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_f32_t const *a_j = vectors + j * stride_elements;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat64m4_t accumulator_f64m4 = __riscv_vfmv_v_f_f64m4(0.0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t a_vector_f32m2 = __riscv_vle32_v_f32m2(a_i + k, vector_length);
                vfloat32m2_t b_vector_f32m2 = __riscv_vle32_v_f32m2(a_j + k, vector_length);
                accumulator_f64m4 = __riscv_vfwmacc_vv_f64m4_tu(accumulator_f64m4, a_vector_f32m2, b_vector_f32m2,
                                                                vector_length);
            }
            vfloat64m1_t zero_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
            nk_f64_t dot = __riscv_vfmv_f_s_f64m1_f64(
                __riscv_vfredusum_vs_f64m4_f64m1(accumulator_f64m4, zero_f64m1, max_vector_length));
            result_row[j] = dot;
        }
    }
}

#pragma endregion F32 Floats

#pragma region F64 Floats

/** f64 packed GEMM: every output is a Dot2-compensated dot of an A row and a packed B column. */
NUMKONG_INLINE void nk_dots_packed_tile_f64_rvv_(nk_f64_t const *a, void const *b_packed, nk_size_t a_stride,
                                                 nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                 nk_size_t first_column, nk_size_t columns, nk_f64_t *tile,
                                                 nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_f64_t const *packed_data = (nk_f64_t const *)nk_advance_bytes_const_(b_packed,
                                                                            sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    for (nk_size_t row = first_row; row < row_end; ++row) {
        nk_f64_t const *a_row = (nk_f64_t const *)nk_advance_bytes_const_(a, row * a_stride);
        nk_f64_t *c_row = (nk_f64_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column)
            c_row[column - first_column] = nk_dot2_f64_rvv_(a_row, packed_data + column * depth_padded, depth);
    }
}

/** Fills all of C through @c nk_dots_packed_tile_f64_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_f64_rvv_(nk_f64_t const *a, void const *b_packed, nk_f64_t *c,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                    nk_size_t a_stride, nk_size_t c_stride) {
    nk_dots_packed_tile_f64_rvv_(a, b_packed, a_stride, depth, 0, rows, 0, columns, c, c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_f64_rvv_(nk_f64_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                     nk_size_t stride, nk_f64_t *result, nk_size_t result_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    nk_size_t const stride_elements = stride / sizeof(nk_f64_t);
    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f64_t *result_row = (nk_f64_t *)nk_advance_bytes_(result, i * result_stride);
        nk_f64_t const *a_i = vectors + i * stride_elements;
        for (nk_size_t j = i; j < vector_count; ++j) {
            result_row[j] = nk_dot2_f64_rvv_(a_i, vectors + j * stride_elements, depth);
        }
    }
}

#pragma endregion F64 Floats

#pragma region E2M3 Floats

/**
 *  @brief e2m3 packed GEMM kernel: C += A * B_packed^T with integer i8 LUT arithmetic.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    - Load raw e2m3 bytes from A, extract magnitude via @c vluxei8 gather LUT
 *    - Apply sign from bit 5 via masked negate to produce signed i8 A values
 *    - Load pre-packed signed i8 values from B
 *    - Widening multiply i8 × i8 → i16, then widen-accumulate i32 += i16
 *    - Final result = i32_sum / 256.0f
 *
 *  Register tile: process 4 rows per iteration (rows_per_tile=4).
 *  The LUT gather on A magnitudes uses @c vluxei8_v_u8m1 (byte-indexed byte gather).
 */
NUMKONG_INLINE void nk_dots_packed_tile_e2m3_rvv_(nk_e2m3_t const *a_matrix, void const *b_packed_buffer,
                                                  nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                  nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                  nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_f32_t const lut_scale_reciprocal = 1.0f / 256.0f;

    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_i8_t const *packed_data = (nk_i8_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                          sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=4 register tile over rows
    nk_size_t row = first_row;
    for (; row + 4 <= row_end; row += 4) {
        nk_u8_t const *a_row_0 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_u8_t const *a_row_1 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_u8_t const *a_row_2 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 2) * a_stride);
        nk_u8_t const *a_row_3 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 3) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_f32_t *c_row_0 = (nk_f32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_f32_t *c_row_1 = (nk_f32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);
        nk_f32_t *c_row_2 = (nk_f32_t *)(tile_bytes + (row + 2 - first_row) * tile_stride);
        nk_f32_t *c_row_3 = (nk_f32_t *)(tile_bytes + (row + 3 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_i8_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_0_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_1_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_2_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_3_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);

                // Load pre-packed i8 B values
                vint8m1_t b_vector_i8m1 = __riscv_vle8_v_i8m1(b_column + k, vector_length);

                // Load raw e2m3 bytes from each A row and convert via LUT
                vuint8m1_t raw0_u8m1 = __riscv_vle8_v_u8m1(a_row_0 + k, vector_length);
                vuint8m1_t raw1_u8m1 = __riscv_vle8_v_u8m1(a_row_1 + k, vector_length);
                vuint8m1_t raw2_u8m1 = __riscv_vle8_v_u8m1(a_row_2 + k, vector_length);
                vuint8m1_t raw3_u8m1 = __riscv_vle8_v_u8m1(a_row_3 + k, vector_length);

                // Extract magnitudes and gather from LUT
                vuint8m1_t mag0_u8m1 = __riscv_vand_vx_u8m1(raw0_u8m1, 0x1F, vector_length);
                vuint8m1_t mag1_u8m1 = __riscv_vand_vx_u8m1(raw1_u8m1, 0x1F, vector_length);
                vuint8m1_t mag2_u8m1 = __riscv_vand_vx_u8m1(raw2_u8m1, 0x1F, vector_length);
                vuint8m1_t mag3_u8m1 = __riscv_vand_vx_u8m1(raw3_u8m1, 0x1F, vector_length);
                vuint8m1_t uvalue0_u8m1 = __riscv_vluxei8_v_u8m1(nk_e2m3_magnitude_lut_rvv_, mag0_u8m1, vector_length);
                vuint8m1_t uvalue1_u8m1 = __riscv_vluxei8_v_u8m1(nk_e2m3_magnitude_lut_rvv_, mag1_u8m1, vector_length);
                vuint8m1_t uvalue2_u8m1 = __riscv_vluxei8_v_u8m1(nk_e2m3_magnitude_lut_rvv_, mag2_u8m1, vector_length);
                vuint8m1_t uvalue3_u8m1 = __riscv_vluxei8_v_u8m1(nk_e2m3_magnitude_lut_rvv_, mag3_u8m1, vector_length);

                // Apply sign to A: negate where bit 5 is set.
                // B is already signed from packing, so A sign completes the product sign.
                vint8m1_t a_vector_0_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(uvalue0_u8m1);
                vbool8_t negated_0_b8 = __riscv_vmsne_vx_u8m1_b8(__riscv_vand_vx_u8m1(raw0_u8m1, 0x20, vector_length),
                                                                 0, vector_length);
                a_vector_0_i8m1 = __riscv_vneg_v_i8m1_mu(negated_0_b8, a_vector_0_i8m1, a_vector_0_i8m1, vector_length);

                vint8m1_t a_vector_1_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(uvalue1_u8m1);
                vbool8_t negated_1_b8 = __riscv_vmsne_vx_u8m1_b8(__riscv_vand_vx_u8m1(raw1_u8m1, 0x20, vector_length),
                                                                 0, vector_length);
                a_vector_1_i8m1 = __riscv_vneg_v_i8m1_mu(negated_1_b8, a_vector_1_i8m1, a_vector_1_i8m1, vector_length);

                vint8m1_t a_vector_2_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(uvalue2_u8m1);
                vbool8_t negated_2_b8 = __riscv_vmsne_vx_u8m1_b8(__riscv_vand_vx_u8m1(raw2_u8m1, 0x20, vector_length),
                                                                 0, vector_length);
                a_vector_2_i8m1 = __riscv_vneg_v_i8m1_mu(negated_2_b8, a_vector_2_i8m1, a_vector_2_i8m1, vector_length);

                vint8m1_t a_vector_3_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(uvalue3_u8m1);
                vbool8_t negated_3_b8 = __riscv_vmsne_vx_u8m1_b8(__riscv_vand_vx_u8m1(raw3_u8m1, 0x20, vector_length),
                                                                 0, vector_length);
                a_vector_3_i8m1 = __riscv_vneg_v_i8m1_mu(negated_3_b8, a_vector_3_i8m1, a_vector_3_i8m1, vector_length);

                // Widening multiply: i8 × i8 → i16, then accumulate: i32 += i16
                vint16m2_t product_0_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_0_i8m1, b_vector_i8m1, vector_length);
                vint16m2_t product_1_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_1_i8m1, b_vector_i8m1, vector_length);
                vint16m2_t product_2_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_2_i8m1, b_vector_i8m1, vector_length);
                vint16m2_t product_3_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_3_i8m1, b_vector_i8m1, vector_length);
                accumulator_0_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_0_i32m4, accumulator_0_i32m4,
                                                                product_0_i16m2, vector_length);
                accumulator_1_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_1_i32m4, accumulator_1_i32m4,
                                                                product_1_i16m2, vector_length);
                accumulator_2_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_2_i32m4, accumulator_2_i32m4,
                                                                product_2_i16m2, vector_length);
                accumulator_3_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_3_i32m4, accumulator_3_i32m4,
                                                                product_3_i16m2, vector_length);
            }

            // Horizontal reduce and convert to f32 with scaling
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            c_row_0[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_0_i32m4, zero_i32m1, max_vector_length)) *
                                             lut_scale_reciprocal;
            c_row_1[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_1_i32m4, zero_i32m1, max_vector_length)) *
                                             lut_scale_reciprocal;
            c_row_2[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_2_i32m4, zero_i32m1, max_vector_length)) *
                                             lut_scale_reciprocal;
            c_row_3[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_3_i32m4, zero_i32m1, max_vector_length)) *
                                             lut_scale_reciprocal;
        }
    }
    // Remainder rows (mr < 4)
    for (; row < row_end; ++row) {
        nk_u8_t const *a_row = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_i8_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);
                vint8m1_t b_vector_i8m1 = __riscv_vle8_v_i8m1(b_column + k, vector_length);
                vuint8m1_t raw_a_u8m1 = __riscv_vle8_v_u8m1(a_row + k, vector_length);
                vuint8m1_t mag_a_u8m1 = __riscv_vand_vx_u8m1(raw_a_u8m1, 0x1F, vector_length);
                vuint8m1_t uvalue_a_u8m1 = __riscv_vluxei8_v_u8m1(nk_e2m3_magnitude_lut_rvv_, mag_a_u8m1,
                                                                  vector_length);
                vint8m1_t a_vector_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(uvalue_a_u8m1);
                vbool8_t negated_a_b8 = __riscv_vmsne_vx_u8m1_b8(__riscv_vand_vx_u8m1(raw_a_u8m1, 0x20, vector_length),
                                                                 0, vector_length);
                a_vector_i8m1 = __riscv_vneg_v_i8m1_mu(negated_a_b8, a_vector_i8m1, a_vector_i8m1, vector_length);
                vint16m2_t product_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_i8m1, b_vector_i8m1, vector_length);
                accumulator_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_i32m4, accumulator_i32m4, product_i16m2,
                                                              vector_length);
            }
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            c_row[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                               accumulator_i32m4, zero_i32m1, max_vector_length)) *
                                           lut_scale_reciprocal;
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_e2m3_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_e2m3_rvv_(nk_e2m3_t const *a_matrix, void const *b_packed_buffer,
                                                     nk_f32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                     nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_e2m3_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                  c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_e2m3_rvv_(nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                      nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    nk_f32_t const lut_scale_reciprocal = 1.0f / 256.0f;

    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_u8_t const *a_i = (nk_u8_t const *)vectors + i * stride;
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_u8_t const *a_j = (nk_u8_t const *)vectors + j * stride;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t raw_i_u8m1 = __riscv_vle8_v_u8m1(a_i + k, vector_length);
                vuint8m1_t raw_j_u8m1 = __riscv_vle8_v_u8m1(a_j + k, vector_length);

                // Extract magnitudes and gather from LUT
                vuint8m1_t mag_i_u8m1 = __riscv_vand_vx_u8m1(raw_i_u8m1, 0x1F, vector_length);
                vuint8m1_t mag_j_u8m1 = __riscv_vand_vx_u8m1(raw_j_u8m1, 0x1F, vector_length);
                vuint8m1_t uvalue_i_u8m1 = __riscv_vluxei8_v_u8m1(nk_e2m3_magnitude_lut_rvv_, mag_i_u8m1,
                                                                  vector_length);
                vuint8m1_t uvalue_j_u8m1 = __riscv_vluxei8_v_u8m1(nk_e2m3_magnitude_lut_rvv_, mag_j_u8m1,
                                                                  vector_length);

                // Combined sign: XOR sign bits → conditional negate on B side
                vuint8m1_t sign_xor_u8m1 = __riscv_vand_vx_u8m1(
                    __riscv_vxor_vv_u8m1(raw_i_u8m1, raw_j_u8m1, vector_length), 0x20, vector_length);
                vbool8_t negate_b8 = __riscv_vmsne_vx_u8m1_b8(sign_xor_u8m1, 0, vector_length);
                vint8m1_t value_i_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(uvalue_i_u8m1);
                vint8m1_t value_j_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(uvalue_j_u8m1);
                value_j_i8m1 = __riscv_vneg_v_i8m1_mu(negate_b8, value_j_i8m1, value_j_i8m1, vector_length);

                // Widening multiply: i8 × i8 → i16, then accumulate: i32 += i16
                vint16m2_t product_i16m2 = __riscv_vwmul_vv_i16m2(value_i_i8m1, value_j_i8m1, vector_length);
                accumulator_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_i32m4, accumulator_i32m4, product_i16m2,
                                                              vector_length);
            }
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            nk_f32_t dot = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(
                               __riscv_vredsum_vs_i32m4_i32m1(accumulator_i32m4, zero_i32m1, max_vector_length)) *
                           lut_scale_reciprocal;
            result_row[j] = dot;
        }
    }
}

#pragma endregion E2M3 Floats

/*  B packs every column as two i8 halves of `depth_padded_values / 2` bytes each: the values of the
 *  high nibbles, then those of the low nibbles. A decodes both halves of each byte on the fly, so
 *  byte @c k of A meets entry @c k of each half. */
#pragma region E2M1 Floats

/**
 *  @brief e2m1 packed GEMM kernel: C = A * B_packed^T with integer i8 LUT arithmetic.
 *
 *  Vectorizes over the bytes of A. Each byte's nibbles gather their signed values via @c vluxei8,
 *  meet the matching entries of the two packed B halves in @c vwmul and @c vwmacc, whose paired
 *  products stay within 288 in i16, and widen-accumulate into i32, with the final result scaled
 *  by 1/4.
 *  Register tile: 4 rows per iteration.
 */
NUMKONG_INLINE void nk_dots_packed_tile_e2m1_rvv_(nk_e2m1x2_t const *a_matrix, void const *b_packed_buffer,
                                                  nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                  nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                  nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_size_t const half_padded = depth_padded / 2;
    nk_size_t const depth_bytes = depth / NUMKONG_NIBBLES_PER_BYTE;
    nk_i8_t const *packed_data = (nk_i8_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                          sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    nk_size_t row = first_row;
    for (; row + 4 <= row_end; row += 4) {
        nk_u8_t const *a_row_0 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_u8_t const *a_row_1 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_u8_t const *a_row_2 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 2) * a_stride);
        nk_u8_t const *a_row_3 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 3) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_f32_t *c_row_0 = (nk_f32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_f32_t *c_row_1 = (nk_f32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);
        nk_f32_t *c_row_2 = (nk_f32_t *)(tile_bytes + (row + 2 - first_row) * tile_stride);
        nk_f32_t *c_row_3 = (nk_f32_t *)(tile_bytes + (row + 3 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_i8_t const *b_high = packed_data + column * depth_padded;
            nk_i8_t const *b_low = b_high + half_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_0_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_1_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_2_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_3_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);

            for (nk_size_t vector_length, k = 0; k < depth_bytes; k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(depth_bytes - k);
                vint8m1_t b_high_i8m1 = __riscv_vle8_v_i8m1(b_high + k, vector_length);
                vint8m1_t b_low_i8m1 = __riscv_vle8_v_i8m1(b_low + k, vector_length);

                vuint8m1_t raw_0_u8m1 = __riscv_vle8_v_u8m1(a_row_0 + k, vector_length);
                vuint8m1_t raw_1_u8m1 = __riscv_vle8_v_u8m1(a_row_1 + k, vector_length);
                vuint8m1_t raw_2_u8m1 = __riscv_vle8_v_u8m1(a_row_2 + k, vector_length);
                vuint8m1_t raw_3_u8m1 = __riscv_vle8_v_u8m1(a_row_3 + k, vector_length);

                vint8m1_t a_high_0_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vsrl_vx_u8m1(raw_0_u8m1, 4, vector_length), vector_length);
                vint8m1_t a_high_1_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vsrl_vx_u8m1(raw_1_u8m1, 4, vector_length), vector_length);
                vint8m1_t a_high_2_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vsrl_vx_u8m1(raw_2_u8m1, 4, vector_length), vector_length);
                vint8m1_t a_high_3_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vsrl_vx_u8m1(raw_3_u8m1, 4, vector_length), vector_length);
                vint8m1_t a_low_0_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vand_vx_u8m1(raw_0_u8m1, 0x0F, vector_length), vector_length);
                vint8m1_t a_low_1_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vand_vx_u8m1(raw_1_u8m1, 0x0F, vector_length), vector_length);
                vint8m1_t a_low_2_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vand_vx_u8m1(raw_2_u8m1, 0x0F, vector_length), vector_length);
                vint8m1_t a_low_3_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vand_vx_u8m1(raw_3_u8m1, 0x0F, vector_length), vector_length);

                vint16m2_t product_0_i16m2 = __riscv_vwmacc_vv_i16m2(
                    __riscv_vwmul_vv_i16m2(a_high_0_i8m1, b_high_i8m1, vector_length), a_low_0_i8m1, b_low_i8m1,
                    vector_length);
                vint16m2_t product_1_i16m2 = __riscv_vwmacc_vv_i16m2(
                    __riscv_vwmul_vv_i16m2(a_high_1_i8m1, b_high_i8m1, vector_length), a_low_1_i8m1, b_low_i8m1,
                    vector_length);
                vint16m2_t product_2_i16m2 = __riscv_vwmacc_vv_i16m2(
                    __riscv_vwmul_vv_i16m2(a_high_2_i8m1, b_high_i8m1, vector_length), a_low_2_i8m1, b_low_i8m1,
                    vector_length);
                vint16m2_t product_3_i16m2 = __riscv_vwmacc_vv_i16m2(
                    __riscv_vwmul_vv_i16m2(a_high_3_i8m1, b_high_i8m1, vector_length), a_low_3_i8m1, b_low_i8m1,
                    vector_length);
                accumulator_0_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_0_i32m4, accumulator_0_i32m4,
                                                                product_0_i16m2, vector_length);
                accumulator_1_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_1_i32m4, accumulator_1_i32m4,
                                                                product_1_i16m2, vector_length);
                accumulator_2_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_2_i32m4, accumulator_2_i32m4,
                                                                product_2_i16m2, vector_length);
                accumulator_3_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_3_i32m4, accumulator_3_i32m4,
                                                                product_3_i16m2, vector_length);
            }

            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            c_row_0[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_0_i32m4, zero_i32m1, max_vector_length)) *
                                             0.25f;
            c_row_1[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_1_i32m4, zero_i32m1, max_vector_length)) *
                                             0.25f;
            c_row_2[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_2_i32m4, zero_i32m1, max_vector_length)) *
                                             0.25f;
            c_row_3[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_3_i32m4, zero_i32m1, max_vector_length)) *
                                             0.25f;
        }
    }
    // Remainder rows (mr < 4)
    for (; row < row_end; ++row) {
        nk_u8_t const *a_row = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_i8_t const *b_high = packed_data + column * depth_padded;
            nk_i8_t const *b_low = b_high + half_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            for (nk_size_t vector_length, k = 0; k < depth_bytes; k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(depth_bytes - k);
                vint8m1_t b_high_i8m1 = __riscv_vle8_v_i8m1(b_high + k, vector_length);
                vint8m1_t b_low_i8m1 = __riscv_vle8_v_i8m1(b_low + k, vector_length);
                vuint8m1_t raw_a_u8m1 = __riscv_vle8_v_u8m1(a_row + k, vector_length);
                vint8m1_t a_high_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vsrl_vx_u8m1(raw_a_u8m1, 4, vector_length), vector_length);
                vint8m1_t a_low_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vand_vx_u8m1(raw_a_u8m1, 0x0F, vector_length), vector_length);
                vint16m2_t product_i16m2 = __riscv_vwmacc_vv_i16m2(
                    __riscv_vwmul_vv_i16m2(a_high_i8m1, b_high_i8m1, vector_length), a_low_i8m1, b_low_i8m1,
                    vector_length);
                accumulator_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_i32m4, accumulator_i32m4, product_i16m2,
                                                              vector_length);
            }
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            c_row[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                               accumulator_i32m4, zero_i32m1, max_vector_length)) *
                                           0.25f;
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_e2m1_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_e2m1_rvv_(nk_e2m1x2_t const *a_matrix, void const *b_packed_buffer,
                                                     nk_f32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                     nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    nk_dots_packed_tile_e2m1_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                  c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_e2m1_rvv_(nk_e2m1x2_t const *vectors, nk_size_t vector_count,
                                                      nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                      nk_size_t result_stride, nk_size_t rows_begin,
                                                      nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= nk_size_divide_round_up_(depth, 2) * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const full_bytes = depth / NUMKONG_NIBBLES_PER_BYTE;

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_u8_t const *a_i = (nk_u8_t const *)vectors + i * stride;
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_u8_t const *a_j = (nk_u8_t const *)vectors + j * stride;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            for (nk_size_t vector_length, k = 0; k < full_bytes; k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(full_bytes - k);
                vuint8m1_t raw_i_u8m1 = __riscv_vle8_v_u8m1(a_i + k, vector_length);
                vuint8m1_t raw_j_u8m1 = __riscv_vle8_v_u8m1(a_j + k, vector_length);
                vint8m1_t high_i_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vsrl_vx_u8m1(raw_i_u8m1, 4, vector_length), vector_length);
                vint8m1_t high_j_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vsrl_vx_u8m1(raw_j_u8m1, 4, vector_length), vector_length);
                vint8m1_t low_i_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vand_vx_u8m1(raw_i_u8m1, 0x0F, vector_length), vector_length);
                vint8m1_t low_j_i8m1 = __riscv_vluxei8_v_i8m1(
                    nk_e2m1_doubled_lut_rvv_, __riscv_vand_vx_u8m1(raw_j_u8m1, 0x0F, vector_length), vector_length);
                vint16m2_t product_i16m2 = __riscv_vwmacc_vv_i16m2(
                    __riscv_vwmul_vv_i16m2(high_i_i8m1, high_j_i8m1, vector_length), low_i_i8m1, low_j_i8m1,
                    vector_length);
                accumulator_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_i32m4, accumulator_i32m4, product_i16m2,
                                                              vector_length);
            }
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            nk_i32_t sum = __riscv_vmv_x_s_i32m1_i32(
                __riscv_vredsum_vs_i32m4_i32m1(accumulator_i32m4, zero_i32m1, max_vector_length));
            result_row[j] = (nk_f32_t)sum * 0.25f;
        }
    }
}

#pragma endregion E2M1 Floats

#pragma region E3M2 Floats

/**
 *  @brief e3m2 packed GEMM kernel: C += A * B_packed^T with integer i16 LUT arithmetic.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    - Load raw e3m2 bytes from A, convert to signed i16 via @c vluxei16 gather LUT
 *    - Load pre-packed i16 values from B
 *    - Widening multiply-accumulate: i16 × i16 → i32 via @c vwmacc
 *    - Final result = i32_sum / 256.0f
 *
 *  Register tile: process 2 rows per iteration (rows_per_tile=2, wider i16/i32 elements reduce VL).
 *  The LUT gather on A magnitudes uses @c vluxei16_v_u16m2 (16-bit indexed 16-bit gather).
 */
NUMKONG_INLINE void nk_dots_packed_tile_e3m2_rvv_(nk_e3m2_t const *a_matrix, void const *b_packed_buffer,
                                                  nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                  nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                  nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_f32_t const lut_scale_reciprocal = 1.0f / 256.0f;

    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_i16_t const *packed_data = (nk_i16_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                            sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=2 register tile (i16 at LMUL=2 and i32 at LMUL=4 leaves fewer spare registers)
    nk_size_t row = first_row;
    for (; row + 2 <= row_end; row += 2) {
        nk_u8_t const *a_row_0 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_u8_t const *a_row_1 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_f32_t *c_row_0 = (nk_f32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_f32_t *c_row_1 = (nk_f32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_i16_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_0_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_1_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e16m2(remaining);

                // Load pre-packed i16 B values
                vint16m2_t b_vector_i16m2 = __riscv_vle16_v_i16m2(b_column + k, vector_length);

                // Load raw e3m2 bytes from each A row
                vuint8m1_t raw0_u8m1 = __riscv_vle8_v_u8m1(a_row_0 + k, vector_length);
                vuint8m1_t raw1_u8m1 = __riscv_vle8_v_u8m1(a_row_1 + k, vector_length);

                // Extract magnitudes, zero-extend to u16, compute byte offsets for i16 LUT gather
                vuint8m1_t mag0_u8m1 = __riscv_vand_vx_u8m1(raw0_u8m1, 0x1F, vector_length);
                vuint8m1_t mag1_u8m1 = __riscv_vand_vx_u8m1(raw1_u8m1, 0x1F, vector_length);
                vuint16m2_t index0_u16m2 = __riscv_vzext_vf2_u16m2(mag0_u8m1, vector_length);
                vuint16m2_t index1_u16m2 = __riscv_vzext_vf2_u16m2(mag1_u8m1, vector_length);
                vuint16m2_t off0_u16m2 = __riscv_vsll_vx_u16m2(index0_u16m2, 1,
                                                               vector_length); // byte offsets = index × 2
                vuint16m2_t off1_u16m2 = __riscv_vsll_vx_u16m2(index1_u16m2, 1, vector_length);

                // Gather unsigned magnitudes from i16 LUT
                vuint16m2_t uvalue0_u16m2 = __riscv_vluxei16_v_u16m2(nk_e3m2_magnitude_lut_rvv_, off0_u16m2,
                                                                     vector_length);
                vuint16m2_t uvalue1_u16m2 = __riscv_vluxei16_v_u16m2(nk_e3m2_magnitude_lut_rvv_, off1_u16m2,
                                                                     vector_length);

                // Apply sign: negate where bit 5 is set
                vuint8m1_t sign0_u8m1 = __riscv_vand_vx_u8m1(raw0_u8m1, 0x20, vector_length);
                vuint8m1_t sign1_u8m1 = __riscv_vand_vx_u8m1(raw1_u8m1, 0x20, vector_length);
                vbool8_t negated_0_b8 = __riscv_vmsne_vx_u8m1_b8(sign0_u8m1, 0, vector_length);
                vbool8_t negated_1_b8 = __riscv_vmsne_vx_u8m1_b8(sign1_u8m1, 0, vector_length);

                vint16m2_t a_vector_0_i16m2 = __riscv_vreinterpret_v_u16m2_i16m2(uvalue0_u16m2);
                a_vector_0_i16m2 = __riscv_vneg_v_i16m2_mu(negated_0_b8, a_vector_0_i16m2, a_vector_0_i16m2,
                                                           vector_length);
                vint16m2_t a_vector_1_i16m2 = __riscv_vreinterpret_v_u16m2_i16m2(uvalue1_u16m2);
                a_vector_1_i16m2 = __riscv_vneg_v_i16m2_mu(negated_1_b8, a_vector_1_i16m2, a_vector_1_i16m2,
                                                           vector_length);

                // Widening multiply-accumulate: i16 × i16 → i32
                accumulator_0_i32m4 = __riscv_vwmacc_vv_i32m4_tu(accumulator_0_i32m4, a_vector_0_i16m2, b_vector_i16m2,
                                                                 vector_length);
                accumulator_1_i32m4 = __riscv_vwmacc_vv_i32m4_tu(accumulator_1_i32m4, a_vector_1_i16m2, b_vector_i16m2,
                                                                 vector_length);
            }

            // Horizontal reduce and convert to f32 with scaling
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            c_row_0[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_0_i32m4, zero_i32m1, max_vector_length)) *
                                             lut_scale_reciprocal;
            c_row_1[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                                 accumulator_1_i32m4, zero_i32m1, max_vector_length)) *
                                             lut_scale_reciprocal;
        }
    }
    // Remainder rows
    for (; row < row_end; ++row) {
        nk_u8_t const *a_row = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_i16_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e16m2(remaining);
                vint16m2_t b_vector_i16m2 = __riscv_vle16_v_i16m2(b_column + k, vector_length);
                vuint8m1_t raw_a_u8m1 = __riscv_vle8_v_u8m1(a_row + k, vector_length);
                vuint8m1_t mag_a_u8m1 = __riscv_vand_vx_u8m1(raw_a_u8m1, 0x1F, vector_length);
                vuint16m2_t index_a_u16m2 = __riscv_vzext_vf2_u16m2(mag_a_u8m1, vector_length);
                vuint16m2_t off_a_u16m2 = __riscv_vsll_vx_u16m2(index_a_u16m2, 1, vector_length);
                vuint16m2_t uvalue_a_u16m2 = __riscv_vluxei16_v_u16m2(nk_e3m2_magnitude_lut_rvv_, off_a_u16m2,
                                                                      vector_length);
                vint16m2_t a_vector_i16m2 = __riscv_vreinterpret_v_u16m2_i16m2(uvalue_a_u16m2);
                vbool8_t negated_a_b8 = __riscv_vmsne_vx_u8m1_b8(__riscv_vand_vx_u8m1(raw_a_u8m1, 0x20, vector_length),
                                                                 0, vector_length);
                a_vector_i16m2 = __riscv_vneg_v_i16m2_mu(negated_a_b8, a_vector_i16m2, a_vector_i16m2, vector_length);
                accumulator_i32m4 = __riscv_vwmacc_vv_i32m4_tu(accumulator_i32m4, a_vector_i16m2, b_vector_i16m2,
                                                               vector_length);
            }
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            c_row[column - first_column] = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(
                                               accumulator_i32m4, zero_i32m1, max_vector_length)) *
                                           lut_scale_reciprocal;
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_e3m2_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_e3m2_rvv_(nk_e3m2_t const *a_matrix, void const *b_packed_buffer,
                                                     nk_f32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                     nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_e3m2_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                  c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_e3m2_rvv_(nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                      nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    nk_f32_t const lut_scale_reciprocal = 1.0f / 256.0f;

    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_u8_t const *a_i = (nk_u8_t const *)vectors + i * stride;
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_u8_t const *a_j = (nk_u8_t const *)vectors + j * stride;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e16m2(remaining);
                vuint8m1_t raw_i_u8m1 = __riscv_vle8_v_u8m1(a_i + k, vector_length);
                vuint8m1_t raw_j_u8m1 = __riscv_vle8_v_u8m1(a_j + k, vector_length);

                // Extract magnitudes, zero-extend to u16, compute byte offsets
                vuint8m1_t mag_i_u8m1 = __riscv_vand_vx_u8m1(raw_i_u8m1, 0x1F, vector_length);
                vuint8m1_t mag_j_u8m1 = __riscv_vand_vx_u8m1(raw_j_u8m1, 0x1F, vector_length);
                vuint16m2_t index_i_u16m2 = __riscv_vzext_vf2_u16m2(mag_i_u8m1, vector_length);
                vuint16m2_t index_j_u16m2 = __riscv_vzext_vf2_u16m2(mag_j_u8m1, vector_length);
                vuint16m2_t off_i_u16m2 = __riscv_vsll_vx_u16m2(index_i_u16m2, 1, vector_length);
                vuint16m2_t off_j_u16m2 = __riscv_vsll_vx_u16m2(index_j_u16m2, 1, vector_length);

                // Gather unsigned magnitudes
                vuint16m2_t uvalue_i_u16m2 = __riscv_vluxei16_v_u16m2(nk_e3m2_magnitude_lut_rvv_, off_i_u16m2,
                                                                      vector_length);
                vuint16m2_t uvalue_j_u16m2 = __riscv_vluxei16_v_u16m2(nk_e3m2_magnitude_lut_rvv_, off_j_u16m2,
                                                                      vector_length);

                // Apply individual signs
                vuint8m1_t sign_i_u8m1 = __riscv_vand_vx_u8m1(raw_i_u8m1, 0x20, vector_length);
                vuint8m1_t sign_j_u8m1 = __riscv_vand_vx_u8m1(raw_j_u8m1, 0x20, vector_length);
                vbool8_t negated_i_b8 = __riscv_vmsne_vx_u8m1_b8(sign_i_u8m1, 0, vector_length);
                vbool8_t negated_j_b8 = __riscv_vmsne_vx_u8m1_b8(sign_j_u8m1, 0, vector_length);

                vint16m2_t value_i_i16m2 = __riscv_vreinterpret_v_u16m2_i16m2(uvalue_i_u16m2);
                value_i_i16m2 = __riscv_vneg_v_i16m2_mu(negated_i_b8, value_i_i16m2, value_i_i16m2, vector_length);
                vint16m2_t value_j_i16m2 = __riscv_vreinterpret_v_u16m2_i16m2(uvalue_j_u16m2);
                value_j_i16m2 = __riscv_vneg_v_i16m2_mu(negated_j_b8, value_j_i16m2, value_j_i16m2, vector_length);

                // Widening multiply-accumulate: i16 × i16 → i32
                accumulator_i32m4 = __riscv_vwmacc_vv_i32m4_tu(accumulator_i32m4, value_i_i16m2, value_j_i16m2,
                                                               vector_length);
            }
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            nk_f32_t dot = (nk_f32_t)__riscv_vmv_x_s_i32m1_i32(
                               __riscv_vredsum_vs_i32m4_i32m1(accumulator_i32m4, zero_i32m1, max_vector_length)) *
                           lut_scale_reciprocal;
            result_row[j] = dot;
        }
    }
}

#pragma endregion E3M2 Floats

#pragma region BF16 Floats

/**
 *  @brief bf16 packed GEMM kernel: C += A * B_packed^T with f32 accumulation.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    - Load A as u16m1 and convert to f32m2 via @c nk_bf16m1_to_f32m2_rvv_
 *    - Load B as f32m2 directly (pre-packed)
 *    - Accumulate in f32 via @c vfmacc_vv_f32m2
 *    - Horizontal reduce and narrow to f32 on store
 *
 *  Register tile: process 4 rows per iteration (rows_per_tile=4).
 */
NUMKONG_INLINE void nk_dots_packed_tile_bf16_rvv_(nk_bf16_t const *a_matrix, void const *b_packed_buffer,
                                                  nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                  nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                  nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_f32_t const *packed_data = (nk_f32_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                            sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=4 register tile over rows
    nk_size_t row = first_row;
    for (; row + 4 <= row_end; row += 4) {
        nk_u16_t const *a_row_0 = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_u16_t const *a_row_1 = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_u16_t const *a_row_2 = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, (row + 2) * a_stride);
        nk_u16_t const *a_row_3 = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, (row + 3) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_f32_t *c_row_0 = (nk_f32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_f32_t *c_row_1 = (nk_f32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);
        nk_f32_t *c_row_2 = (nk_f32_t *)(tile_bytes + (row + 2 - first_row) * tile_stride);
        nk_f32_t *c_row_3 = (nk_f32_t *)(tile_bytes + (row + 3 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_f32_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_0_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            vfloat32m2_t accumulator_1_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            vfloat32m2_t accumulator_2_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            vfloat32m2_t accumulator_3_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t b_vector_f32m2 = __riscv_vle32_v_f32m2(b_column + k, vector_length);
                // Load A as u16m1 and convert to f32m2
                vuint16m1_t a_raw_0_u16m1 = __riscv_vle16_v_u16m1(a_row_0 + k, vector_length);
                vfloat32m2_t a_vector_0_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_raw_0_u16m1, vector_length);
                vuint16m1_t a_raw_1_u16m1 = __riscv_vle16_v_u16m1(a_row_1 + k, vector_length);
                vfloat32m2_t a_vector_1_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_raw_1_u16m1, vector_length);
                vuint16m1_t a_raw_2_u16m1 = __riscv_vle16_v_u16m1(a_row_2 + k, vector_length);
                vfloat32m2_t a_vector_2_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_raw_2_u16m1, vector_length);
                vuint16m1_t a_raw_3_u16m1 = __riscv_vle16_v_u16m1(a_row_3 + k, vector_length);
                vfloat32m2_t a_vector_3_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_raw_3_u16m1, vector_length);
                accumulator_0_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_0_f32m2, a_vector_0_f32m2, b_vector_f32m2,
                                                                 vector_length);
                accumulator_1_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_1_f32m2, a_vector_1_f32m2, b_vector_f32m2,
                                                                 vector_length);
                accumulator_2_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_2_f32m2, a_vector_2_f32m2, b_vector_f32m2,
                                                                 vector_length);
                accumulator_3_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_3_f32m2, a_vector_3_f32m2, b_vector_f32m2,
                                                                 vector_length);
            }

            // Horizontal reduce and narrow to f32
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            c_row_0[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_0_f32m2, zero_f32m1, max_vector_length));
            c_row_1[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_1_f32m2, zero_f32m1, max_vector_length));
            c_row_2[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_2_f32m2, zero_f32m1, max_vector_length));
            c_row_3[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_3_f32m2, zero_f32m1, max_vector_length));
        }
    }
    // Remainder rows (mr < 4)
    for (; row < row_end; ++row) {
        nk_u16_t const *a_row = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_f32_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t b_vector_f32m2 = __riscv_vle32_v_f32m2(b_column + k, vector_length);
                vuint16m1_t a_raw_u16m1 = __riscv_vle16_v_u16m1(a_row + k, vector_length);
                vfloat32m2_t a_vector_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_raw_u16m1, vector_length);
                accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_f32m2, a_vector_f32m2, b_vector_f32m2,
                                                               vector_length);
            }
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            c_row[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, zero_f32m1, max_vector_length));
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_bf16_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_bf16_rvv_(nk_bf16_t const *a_matrix, void const *b_packed_buffer,
                                                     nk_f32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                     nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_bf16_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                  c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_bf16_rvv_(nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                      nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_u16_t const *a_i = (nk_u16_t const *)nk_advance_bytes_const_(vectors, i * stride);
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_u16_t const *a_j = (nk_u16_t const *)nk_advance_bytes_const_(vectors, j * stride);
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vuint16m1_t a_raw_u16m1 = __riscv_vle16_v_u16m1(a_i + k, vector_length);
                vfloat32m2_t a_vector_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_raw_u16m1, vector_length);
                vuint16m1_t b_raw_u16m1 = __riscv_vle16_v_u16m1(a_j + k, vector_length);
                vfloat32m2_t b_vector_f32m2 = nk_bf16m1_to_f32m2_rvv_(b_raw_u16m1, vector_length);
                accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_f32m2, a_vector_f32m2, b_vector_f32m2,
                                                               vector_length);
            }
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            nk_f32_t dot = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, zero_f32m1, max_vector_length));
            result_row[j] = dot;
        }
    }
}

#pragma endregion BF16 Floats

#pragma region F16 Floats

/**
 *  @brief f16 packed GEMM kernel: C += A * B_packed^T with f32 accumulation.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    - Load A as u16m1 and convert to f32m2 via @c nk_f16m1_to_f32m2_rvv_
 *    - Load B as f32m2 directly (pre-packed)
 *    - Accumulate in f32 via @c vfmacc_vv_f32m2
 *    - Horizontal reduce and narrow to f32 on store
 *
 *  Register tile: process 4 rows per iteration (rows_per_tile=4).
 */
NUMKONG_INLINE void nk_dots_packed_tile_f16_rvv_(nk_f16_t const *a_matrix, void const *b_packed_buffer,
                                                 nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                 nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                 nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_f32_t const *packed_data = (nk_f32_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                            sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=4 register tile over rows
    nk_size_t row = first_row;
    for (; row + 4 <= row_end; row += 4) {
        nk_u16_t const *a_row_0 = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_u16_t const *a_row_1 = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_u16_t const *a_row_2 = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, (row + 2) * a_stride);
        nk_u16_t const *a_row_3 = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, (row + 3) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_f32_t *c_row_0 = (nk_f32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_f32_t *c_row_1 = (nk_f32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);
        nk_f32_t *c_row_2 = (nk_f32_t *)(tile_bytes + (row + 2 - first_row) * tile_stride);
        nk_f32_t *c_row_3 = (nk_f32_t *)(tile_bytes + (row + 3 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_f32_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_0_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            vfloat32m2_t accumulator_1_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            vfloat32m2_t accumulator_2_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            vfloat32m2_t accumulator_3_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t b_vector_f32m2 = __riscv_vle32_v_f32m2(b_column + k, vector_length);
                // Load A as u16m1 and convert to f32m2
                vuint16m1_t a_raw_0_u16m1 = __riscv_vle16_v_u16m1(a_row_0 + k, vector_length);
                vfloat32m2_t a_vector_0_f32m2 = nk_f16m1_to_f32m2_rvv_(a_raw_0_u16m1, vector_length);
                vuint16m1_t a_raw_1_u16m1 = __riscv_vle16_v_u16m1(a_row_1 + k, vector_length);
                vfloat32m2_t a_vector_1_f32m2 = nk_f16m1_to_f32m2_rvv_(a_raw_1_u16m1, vector_length);
                vuint16m1_t a_raw_2_u16m1 = __riscv_vle16_v_u16m1(a_row_2 + k, vector_length);
                vfloat32m2_t a_vector_2_f32m2 = nk_f16m1_to_f32m2_rvv_(a_raw_2_u16m1, vector_length);
                vuint16m1_t a_raw_3_u16m1 = __riscv_vle16_v_u16m1(a_row_3 + k, vector_length);
                vfloat32m2_t a_vector_3_f32m2 = nk_f16m1_to_f32m2_rvv_(a_raw_3_u16m1, vector_length);
                accumulator_0_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_0_f32m2, a_vector_0_f32m2, b_vector_f32m2,
                                                                 vector_length);
                accumulator_1_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_1_f32m2, a_vector_1_f32m2, b_vector_f32m2,
                                                                 vector_length);
                accumulator_2_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_2_f32m2, a_vector_2_f32m2, b_vector_f32m2,
                                                                 vector_length);
                accumulator_3_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_3_f32m2, a_vector_3_f32m2, b_vector_f32m2,
                                                                 vector_length);
            }

            // Horizontal reduce and narrow to f32
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            c_row_0[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_0_f32m2, zero_f32m1, max_vector_length));
            c_row_1[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_1_f32m2, zero_f32m1, max_vector_length));
            c_row_2[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_2_f32m2, zero_f32m1, max_vector_length));
            c_row_3[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_3_f32m2, zero_f32m1, max_vector_length));
        }
    }
    // Remainder rows (mr < 4)
    for (; row < row_end; ++row) {
        nk_u16_t const *a_row = (nk_u16_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_f32_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t b_vector_f32m2 = __riscv_vle32_v_f32m2(b_column + k, vector_length);
                vuint16m1_t a_raw_u16m1 = __riscv_vle16_v_u16m1(a_row + k, vector_length);
                vfloat32m2_t a_vector_f32m2 = nk_f16m1_to_f32m2_rvv_(a_raw_u16m1, vector_length);
                accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_f32m2, a_vector_f32m2, b_vector_f32m2,
                                                               vector_length);
            }
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            c_row[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, zero_f32m1, max_vector_length));
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_f16_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_f16_rvv_(nk_f16_t const *a_matrix, void const *b_packed_buffer,
                                                    nk_f32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                    nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_f16_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                 c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_f16_rvv_(nk_f16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                     nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_u16_t const *a_i = (nk_u16_t const *)nk_advance_bytes_const_(vectors, i * stride);
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_u16_t const *a_j = (nk_u16_t const *)nk_advance_bytes_const_(vectors, j * stride);
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vuint16m1_t a_raw_u16m1 = __riscv_vle16_v_u16m1(a_i + k, vector_length);
                vfloat32m2_t a_vector_f32m2 = nk_f16m1_to_f32m2_rvv_(a_raw_u16m1, vector_length);
                vuint16m1_t b_raw_u16m1 = __riscv_vle16_v_u16m1(a_j + k, vector_length);
                vfloat32m2_t b_vector_f32m2 = nk_f16m1_to_f32m2_rvv_(b_raw_u16m1, vector_length);
                accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_f32m2, a_vector_f32m2, b_vector_f32m2,
                                                               vector_length);
            }
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            nk_f32_t dot = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, zero_f32m1, max_vector_length));
            result_row[j] = dot;
        }
    }
}

#pragma endregion F16 Floats

#pragma region I8 Integers

/**
 *  @brief i8 packed GEMM kernel: C += A * B_packed^T with i32 accumulation.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    - Load i8 values from A and pre-packed i8 values from B
 *    - Widening multiply: i8 × i8 → i16 via @c vwmul
 *    - Widen-accumulate: i32 += i16 via @c vwadd_wv
 *    - Horizontal reduce via @c vredsum
 *
 *  Register tile: process 4 rows per iteration (rows_per_tile=4).
 *  Output is nk_i32_t (integer result, no scaling).
 */
NUMKONG_INLINE void nk_dots_packed_tile_i8_rvv_(nk_i8_t const *a_matrix, void const *b_packed_buffer,
                                                nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                nk_i32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_i8_t const *packed_data = (nk_i8_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                          sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=4 register tile over rows
    nk_size_t row = first_row;
    for (; row + 4 <= row_end; row += 4) {
        nk_i8_t const *a_row_0 = (nk_i8_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_i8_t const *a_row_1 = (nk_i8_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_i8_t const *a_row_2 = (nk_i8_t const *)nk_advance_bytes_const_(a_matrix, (row + 2) * a_stride);
        nk_i8_t const *a_row_3 = (nk_i8_t const *)nk_advance_bytes_const_(a_matrix, (row + 3) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_i32_t *c_row_0 = (nk_i32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_i32_t *c_row_1 = (nk_i32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);
        nk_i32_t *c_row_2 = (nk_i32_t *)(tile_bytes + (row + 2 - first_row) * tile_stride);
        nk_i32_t *c_row_3 = (nk_i32_t *)(tile_bytes + (row + 3 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_i8_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_0_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_1_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_2_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            vint32m4_t accumulator_3_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);
                vint8m1_t b_vector_i8m1 = __riscv_vle8_v_i8m1(b_column + k, vector_length);
                vint8m1_t a_vector_0_i8m1 = __riscv_vle8_v_i8m1(a_row_0 + k, vector_length);
                vint8m1_t a_vector_1_i8m1 = __riscv_vle8_v_i8m1(a_row_1 + k, vector_length);
                vint8m1_t a_vector_2_i8m1 = __riscv_vle8_v_i8m1(a_row_2 + k, vector_length);
                vint8m1_t a_vector_3_i8m1 = __riscv_vle8_v_i8m1(a_row_3 + k, vector_length);
                vint16m2_t product_0_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_0_i8m1, b_vector_i8m1, vector_length);
                vint16m2_t product_1_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_1_i8m1, b_vector_i8m1, vector_length);
                vint16m2_t product_2_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_2_i8m1, b_vector_i8m1, vector_length);
                vint16m2_t product_3_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_3_i8m1, b_vector_i8m1, vector_length);
                accumulator_0_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_0_i32m4, accumulator_0_i32m4,
                                                                product_0_i16m2, vector_length);
                accumulator_1_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_1_i32m4, accumulator_1_i32m4,
                                                                product_1_i16m2, vector_length);
                accumulator_2_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_2_i32m4, accumulator_2_i32m4,
                                                                product_2_i16m2, vector_length);
                accumulator_3_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_3_i32m4, accumulator_3_i32m4,
                                                                product_3_i16m2, vector_length);
            }

            // Horizontal reduce
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            c_row_0[column - first_column] = (nk_i32_t)__riscv_vmv_x_s_i32m1_i32(
                __riscv_vredsum_vs_i32m4_i32m1(accumulator_0_i32m4, zero_i32m1, max_vector_length));
            c_row_1[column - first_column] = (nk_i32_t)__riscv_vmv_x_s_i32m1_i32(
                __riscv_vredsum_vs_i32m4_i32m1(accumulator_1_i32m4, zero_i32m1, max_vector_length));
            c_row_2[column - first_column] = (nk_i32_t)__riscv_vmv_x_s_i32m1_i32(
                __riscv_vredsum_vs_i32m4_i32m1(accumulator_2_i32m4, zero_i32m1, max_vector_length));
            c_row_3[column - first_column] = (nk_i32_t)__riscv_vmv_x_s_i32m1_i32(
                __riscv_vredsum_vs_i32m4_i32m1(accumulator_3_i32m4, zero_i32m1, max_vector_length));
        }
    }
    // Remainder rows (mr < 4)
    for (; row < row_end; ++row) {
        nk_i8_t const *a_row = (nk_i8_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_i32_t *c_row = (nk_i32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_i8_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);
                vint8m1_t b_vector_i8m1 = __riscv_vle8_v_i8m1(b_column + k, vector_length);
                vint8m1_t a_vector_i8m1 = __riscv_vle8_v_i8m1(a_row + k, vector_length);
                vint16m2_t product_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_i8m1, b_vector_i8m1, vector_length);
                accumulator_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_i32m4, accumulator_i32m4, product_i16m2,
                                                              vector_length);
            }
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            c_row[column - first_column] = (nk_i32_t)__riscv_vmv_x_s_i32m1_i32(
                __riscv_vredsum_vs_i32m4_i32m1(accumulator_i32m4, zero_i32m1, max_vector_length));
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_i8_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_i8_rvv_(nk_i8_t const *a_matrix, void const *b_packed_buffer,
                                                   nk_i32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                   nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_i32_t *c_row = (nk_i32_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_i8_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_i8_rvv_(nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                    nk_size_t stride, nk_i32_t *result, nk_size_t result_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_i32_t *result_row = (nk_i32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_i8_t const *a_i = (nk_i8_t const *)nk_advance_bytes_const_(vectors, i * stride);
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_i8_t const *a_j = (nk_i8_t const *)nk_advance_bytes_const_(vectors, j * stride);
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);
                vint8m1_t a_vector_i8m1 = __riscv_vle8_v_i8m1(a_i + k, vector_length);
                vint8m1_t b_vector_i8m1 = __riscv_vle8_v_i8m1(a_j + k, vector_length);
                vint16m2_t product_i16m2 = __riscv_vwmul_vv_i16m2(a_vector_i8m1, b_vector_i8m1, vector_length);
                accumulator_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_i32m4, accumulator_i32m4, product_i16m2,
                                                              vector_length);
            }
            vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, 1);
            nk_i32_t dot = (nk_i32_t)__riscv_vmv_x_s_i32m1_i32(
                __riscv_vredsum_vs_i32m4_i32m1(accumulator_i32m4, zero_i32m1, max_vector_length));
            result_row[j] = dot;
        }
    }
}

#pragma endregion I8 Integers

#pragma region U8 Integers

/**
 *  @brief u8 packed GEMM kernel: C += A * B_packed^T with u32 accumulation.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    - Load u8 values from A and pre-packed u8 values from B
 *    - Widening multiply: u8 × u8 → u16 via @c vwmulu
 *    - Widen-accumulate: u32 += u16 via @c vwaddu_wv
 *    - Horizontal reduce via @c vredsum
 *
 *  Register tile: process 4 rows per iteration (rows_per_tile=4).
 *  Output is nk_u32_t (unsigned integer result, no scaling).
 */
NUMKONG_INLINE void nk_dots_packed_tile_u8_rvv_(nk_u8_t const *a_matrix, void const *b_packed_buffer,
                                                nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                nk_u32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_u8_t const *packed_data = (nk_u8_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                          sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=4 register tile over rows
    nk_size_t row = first_row;
    for (; row + 4 <= row_end; row += 4) {
        nk_u8_t const *a_row_0 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_u8_t const *a_row_1 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_u8_t const *a_row_2 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 2) * a_stride);
        nk_u8_t const *a_row_3 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 3) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_u32_t *c_row_0 = (nk_u32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_u32_t *c_row_1 = (nk_u32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);
        nk_u32_t *c_row_2 = (nk_u32_t *)(tile_bytes + (row + 2 - first_row) * tile_stride);
        nk_u32_t *c_row_3 = (nk_u32_t *)(tile_bytes + (row + 3 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_u8_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vuint32m4_t accumulator_0_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);
            vuint32m4_t accumulator_1_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);
            vuint32m4_t accumulator_2_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);
            vuint32m4_t accumulator_3_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t b_vector_u8m1 = __riscv_vle8_v_u8m1(b_column + k, vector_length);
                vuint8m1_t a_vector_0_u8m1 = __riscv_vle8_v_u8m1(a_row_0 + k, vector_length);
                vuint8m1_t a_vector_1_u8m1 = __riscv_vle8_v_u8m1(a_row_1 + k, vector_length);
                vuint8m1_t a_vector_2_u8m1 = __riscv_vle8_v_u8m1(a_row_2 + k, vector_length);
                vuint8m1_t a_vector_3_u8m1 = __riscv_vle8_v_u8m1(a_row_3 + k, vector_length);
                vuint16m2_t product_0_u16m2 = __riscv_vwmulu_vv_u16m2(a_vector_0_u8m1, b_vector_u8m1, vector_length);
                vuint16m2_t product_1_u16m2 = __riscv_vwmulu_vv_u16m2(a_vector_1_u8m1, b_vector_u8m1, vector_length);
                vuint16m2_t product_2_u16m2 = __riscv_vwmulu_vv_u16m2(a_vector_2_u8m1, b_vector_u8m1, vector_length);
                vuint16m2_t product_3_u16m2 = __riscv_vwmulu_vv_u16m2(a_vector_3_u8m1, b_vector_u8m1, vector_length);
                accumulator_0_u32m4 = __riscv_vwaddu_wv_u32m4_tu(accumulator_0_u32m4, accumulator_0_u32m4,
                                                                 product_0_u16m2, vector_length);
                accumulator_1_u32m4 = __riscv_vwaddu_wv_u32m4_tu(accumulator_1_u32m4, accumulator_1_u32m4,
                                                                 product_1_u16m2, vector_length);
                accumulator_2_u32m4 = __riscv_vwaddu_wv_u32m4_tu(accumulator_2_u32m4, accumulator_2_u32m4,
                                                                 product_2_u16m2, vector_length);
                accumulator_3_u32m4 = __riscv_vwaddu_wv_u32m4_tu(accumulator_3_u32m4, accumulator_3_u32m4,
                                                                 product_3_u16m2, vector_length);
            }

            // Horizontal reduce
            vuint32m1_t zero_u32m1 = __riscv_vmv_v_x_u32m1(0, 1);
            c_row_0[column - first_column] = (nk_u32_t)__riscv_vmv_x_s_u32m1_u32(
                __riscv_vredsum_vs_u32m4_u32m1(accumulator_0_u32m4, zero_u32m1, max_vector_length));
            c_row_1[column - first_column] = (nk_u32_t)__riscv_vmv_x_s_u32m1_u32(
                __riscv_vredsum_vs_u32m4_u32m1(accumulator_1_u32m4, zero_u32m1, max_vector_length));
            c_row_2[column - first_column] = (nk_u32_t)__riscv_vmv_x_s_u32m1_u32(
                __riscv_vredsum_vs_u32m4_u32m1(accumulator_2_u32m4, zero_u32m1, max_vector_length));
            c_row_3[column - first_column] = (nk_u32_t)__riscv_vmv_x_s_u32m1_u32(
                __riscv_vredsum_vs_u32m4_u32m1(accumulator_3_u32m4, zero_u32m1, max_vector_length));
        }
    }
    // Remainder rows (mr < 4)
    for (; row < row_end; ++row) {
        nk_u8_t const *a_row = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_u32_t *c_row = (nk_u32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_u8_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vuint32m4_t accumulator_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t b_vector_u8m1 = __riscv_vle8_v_u8m1(b_column + k, vector_length);
                vuint8m1_t a_vector_u8m1 = __riscv_vle8_v_u8m1(a_row + k, vector_length);
                vuint16m2_t product_u16m2 = __riscv_vwmulu_vv_u16m2(a_vector_u8m1, b_vector_u8m1, vector_length);
                accumulator_u32m4 = __riscv_vwaddu_wv_u32m4_tu(accumulator_u32m4, accumulator_u32m4, product_u16m2,
                                                               vector_length);
            }
            vuint32m1_t zero_u32m1 = __riscv_vmv_v_x_u32m1(0, 1);
            c_row[column - first_column] = (nk_u32_t)__riscv_vmv_x_s_u32m1_u32(
                __riscv_vredsum_vs_u32m4_u32m1(accumulator_u32m4, zero_u32m1, max_vector_length));
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_u8_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_u8_rvv_(nk_u8_t const *a_matrix, void const *b_packed_buffer,
                                                   nk_u32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                   nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_u32_t *c_row = (nk_u32_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_u8_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_u8_rvv_(nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                    nk_size_t stride, nk_u32_t *result, nk_size_t result_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_u32_t *result_row = (nk_u32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_u8_t const *a_i = (nk_u8_t const *)nk_advance_bytes_const_(vectors, i * stride);
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_u8_t const *a_j = (nk_u8_t const *)nk_advance_bytes_const_(vectors, j * stride);
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
            vuint32m4_t accumulator_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t a_vector_u8m1 = __riscv_vle8_v_u8m1(a_i + k, vector_length);
                vuint8m1_t b_vector_u8m1 = __riscv_vle8_v_u8m1(a_j + k, vector_length);
                vuint16m2_t product_u16m2 = __riscv_vwmulu_vv_u16m2(a_vector_u8m1, b_vector_u8m1, vector_length);
                accumulator_u32m4 = __riscv_vwaddu_wv_u32m4_tu(accumulator_u32m4, accumulator_u32m4, product_u16m2,
                                                               vector_length);
            }
            vuint32m1_t zero_u32m1 = __riscv_vmv_v_x_u32m1(0, 1);
            nk_u32_t dot = (nk_u32_t)__riscv_vmv_x_s_u32m1_u32(
                __riscv_vredsum_vs_u32m4_u32m1(accumulator_u32m4, zero_u32m1, max_vector_length));
            result_row[j] = dot;
        }
    }
}

#pragma endregion U8 Integers

#pragma region E4M3 Floats

/** E4M3 magnitude LUT: 7-bit magnitude → f32 bit pattern (u32). nk_e4m3_magnitude_lut_rvv_[i] =
 *  float_to_bits(e4m3_to_f32(i)) for i=0..127. E4M3FN: 4 exponent bits (bias=7), 3 mantissa bits,
 *  no infinity, NaN = magnitude 0x7F only. */
static nk_u32_t const nk_e4m3_magnitude_lut_rvv_[128] = {
    0x00000000u, 0x3B000000u, 0x3B800000u, 0x3BC00000u,
    0x3C000000u, 0x3C200000u, 0x3C400000u, 0x3C600000u, /* [  0..  7] */
    0x3C800000u, 0x3C900000u, 0x3CA00000u, 0x3CB00000u,
    0x3CC00000u, 0x3CD00000u, 0x3CE00000u, 0x3CF00000u, /* [  8.. 15] */
    0x3D000000u, 0x3D100000u, 0x3D200000u, 0x3D300000u,
    0x3D400000u, 0x3D500000u, 0x3D600000u, 0x3D700000u, /* [ 16.. 23] */
    0x3D800000u, 0x3D900000u, 0x3DA00000u, 0x3DB00000u,
    0x3DC00000u, 0x3DD00000u, 0x3DE00000u, 0x3DF00000u, /* [ 24.. 31] */
    0x3E000000u, 0x3E100000u, 0x3E200000u, 0x3E300000u,
    0x3E400000u, 0x3E500000u, 0x3E600000u, 0x3E700000u, /* [ 32.. 39] */
    0x3E800000u, 0x3E900000u, 0x3EA00000u, 0x3EB00000u,
    0x3EC00000u, 0x3ED00000u, 0x3EE00000u, 0x3EF00000u, /* [ 40.. 47] */
    0x3F000000u, 0x3F100000u, 0x3F200000u, 0x3F300000u,
    0x3F400000u, 0x3F500000u, 0x3F600000u, 0x3F700000u, /* [ 48.. 55] */
    0x3F800000u, 0x3F900000u, 0x3FA00000u, 0x3FB00000u,
    0x3FC00000u, 0x3FD00000u, 0x3FE00000u, 0x3FF00000u, /* [ 56.. 63] */
    0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u,
    0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u, /* [ 64.. 71] */
    0x40800000u, 0x40900000u, 0x40A00000u, 0x40B00000u,
    0x40C00000u, 0x40D00000u, 0x40E00000u, 0x40F00000u, /* [ 72.. 79] */
    0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u,
    0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u, /* [ 80.. 87] */
    0x41800000u, 0x41900000u, 0x41A00000u, 0x41B00000u,
    0x41C00000u, 0x41D00000u, 0x41E00000u, 0x41F00000u, /* [ 88.. 95] */
    0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u,
    0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u, /* [ 96..103] */
    0x42800000u, 0x42900000u, 0x42A00000u, 0x42B00000u,
    0x42C00000u, 0x42D00000u, 0x42E00000u, 0x42F00000u, /* [104..111] */
    0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u,
    0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u, /* [112..119] */
    0x43800000u, 0x43900000u, 0x43A00000u, 0x43B00000u,
    0x43C00000u, 0x43D00000u, 0x43E00000u, 0x7FC00000u /* [120..127] */
};

/**
 *  @brief e4m3 packed GEMM kernel: C += A * B_packed^T with f32 accumulation.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    - Load packed BF16 values from B, widened to F32 by a shift
 *    - Load raw e4m3 bytes from A, convert on-the-fly via 128-entry f32 LUT gather: extract
 *      7-bit magnitude, zero-extend to u32, compute byte offsets (x4), gather f32 bit patterns,
 *      inject sign bit from bit 7 (<<24), reinterpret as f32
 *    - FMA in f32 via @c vfmacc_vv_f32m2
 *
 *  Register tile: rows_per_tile = 2 rows a step, as the u32m2 gather indices are register-heavy.
 */
NUMKONG_INLINE void nk_dots_packed_tile_e4m3_rvv_(nk_e4m3_t const *a_matrix, void const *b_packed_buffer,
                                                  nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                  nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                  nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_u16_t const *packed_data = (nk_u16_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                            sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=2 register tile over rows
    nk_size_t row = first_row;
    for (; row + 2 <= row_end; row += 2) {
        nk_u8_t const *a_row_0 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_u8_t const *a_row_1 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_f32_t *c_row_0 = (nk_f32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_f32_t *c_row_1 = (nk_f32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_u16_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_0_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            vfloat32m2_t accumulator_1_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);

                // Packed BF16 B values widen to F32 by a shift
                vfloat32m2_t b_vector_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vsll_vx_u32m2(
                    __riscv_vzext_vf2_u32m2(__riscv_vle16_v_u16m1(b_column + k, vector_length), vector_length), 16,
                    vector_length));

                // Load raw e4m3 bytes from each A row
                vuint8mf2_t raw0_u8mf2 = __riscv_vle8_v_u8mf2(a_row_0 + k, vector_length);
                vuint8mf2_t raw1_u8mf2 = __riscv_vle8_v_u8mf2(a_row_1 + k, vector_length);

                // Extract 7-bit magnitudes, zero-extend to u32, compute byte offsets for f32 LUT
                vuint8mf2_t mag0_u8mf2 = __riscv_vand_vx_u8mf2(raw0_u8mf2, 0x7F, vector_length);
                vuint8mf2_t mag1_u8mf2 = __riscv_vand_vx_u8mf2(raw1_u8mf2, 0x7F, vector_length);
                vuint32m2_t index0_u32m2 = __riscv_vzext_vf4_u32m2(mag0_u8mf2, vector_length);
                vuint32m2_t index1_u32m2 = __riscv_vzext_vf4_u32m2(mag1_u8mf2, vector_length);
                vuint32m2_t off0_u32m2 = __riscv_vsll_vx_u32m2(index0_u32m2, 2,
                                                               vector_length); // byte offsets = index * 4
                vuint32m2_t off1_u32m2 = __riscv_vsll_vx_u32m2(index1_u32m2, 2, vector_length);

                // Gather f32 bit patterns from magnitude LUT
                vuint32m2_t bits0_u32m2 = __riscv_vluxei32_v_u32m2(nk_e4m3_magnitude_lut_rvv_, off0_u32m2,
                                                                   vector_length);
                vuint32m2_t bits1_u32m2 = __riscv_vluxei32_v_u32m2(nk_e4m3_magnitude_lut_rvv_, off1_u32m2,
                                                                   vector_length);

                // Extract sign bit 7, shift to f32 sign position (bit 31)
                vuint8mf2_t sign0_u8mf2 = __riscv_vand_vx_u8mf2(raw0_u8mf2, 0x80, vector_length);
                vuint8mf2_t sign1_u8mf2 = __riscv_vand_vx_u8mf2(raw1_u8mf2, 0x80, vector_length);
                vuint32m2_t sign0_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign0_u8mf2, vector_length), 24,
                                                                vector_length);
                vuint32m2_t sign1_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign1_u8mf2, vector_length), 24,
                                                                vector_length);

                // Apply sign and reinterpret as f32
                vfloat32m2_t a_vector_0_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits0_u32m2, sign0_u32m2, vector_length));
                vfloat32m2_t a_vector_1_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits1_u32m2, sign1_u32m2, vector_length));

                accumulator_0_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_0_f32m2, a_vector_0_f32m2, b_vector_f32m2,
                                                                 vector_length);
                accumulator_1_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_1_f32m2, a_vector_1_f32m2, b_vector_f32m2,
                                                                 vector_length);
            }

            // Horizontal reduce and narrow to f32
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            c_row_0[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_0_f32m2, zero_f32m1, max_vector_length));
            c_row_1[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_1_f32m2, zero_f32m1, max_vector_length));
        }
    }
    // Remainder rows
    for (; row < row_end; ++row) {
        nk_u8_t const *a_row = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_u16_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t b_vector_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vsll_vx_u32m2(
                    __riscv_vzext_vf2_u32m2(__riscv_vle16_v_u16m1(b_column + k, vector_length), vector_length), 16,
                    vector_length));
                vuint8mf2_t raw_a_u8mf2 = __riscv_vle8_v_u8mf2(a_row + k, vector_length);
                vuint8mf2_t mag_a_u8mf2 = __riscv_vand_vx_u8mf2(raw_a_u8mf2, 0x7F, vector_length);
                vuint32m2_t index_a_u32m2 = __riscv_vzext_vf4_u32m2(mag_a_u8mf2, vector_length);
                vuint32m2_t off_a_u32m2 = __riscv_vsll_vx_u32m2(index_a_u32m2, 2, vector_length);
                vuint32m2_t bits_a_u32m2 = __riscv_vluxei32_v_u32m2(nk_e4m3_magnitude_lut_rvv_, off_a_u32m2,
                                                                    vector_length);
                vuint8mf2_t sign_a_u8mf2 = __riscv_vand_vx_u8mf2(raw_a_u8mf2, 0x80, vector_length);
                vuint32m2_t sign_a_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign_a_u8mf2, vector_length),
                                                                 24, vector_length);
                vfloat32m2_t a_vector_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits_a_u32m2, sign_a_u32m2, vector_length));
                accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_f32m2, a_vector_f32m2, b_vector_f32m2,
                                                               vector_length);
            }
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            c_row[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, zero_f32m1, max_vector_length));
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_e4m3_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_e4m3_rvv_(nk_e4m3_t const *a_matrix, void const *b_packed_buffer,
                                                     nk_f32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                     nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_e4m3_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                  c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_e4m3_rvv_(nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                      nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_u8_t const *a_i = (nk_u8_t const *)vectors + i * stride;
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_u8_t const *a_j = (nk_u8_t const *)vectors + j * stride;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vuint8mf2_t raw_i_u8mf2 = __riscv_vle8_v_u8mf2(a_i + k, vector_length);
                vuint8mf2_t raw_j_u8mf2 = __riscv_vle8_v_u8mf2(a_j + k, vector_length);

                // Convert i-vector via LUT gather
                vuint8mf2_t mag_i_u8mf2 = __riscv_vand_vx_u8mf2(raw_i_u8mf2, 0x7F, vector_length);
                vuint32m2_t index_i_u32m2 = __riscv_vzext_vf4_u32m2(mag_i_u8mf2, vector_length);
                vuint32m2_t off_i_u32m2 = __riscv_vsll_vx_u32m2(index_i_u32m2, 2, vector_length);
                vuint32m2_t bits_i_u32m2 = __riscv_vluxei32_v_u32m2(nk_e4m3_magnitude_lut_rvv_, off_i_u32m2,
                                                                    vector_length);
                vuint8mf2_t sign_i_u8mf2 = __riscv_vand_vx_u8mf2(raw_i_u8mf2, 0x80, vector_length);
                vuint32m2_t sign_i_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign_i_u8mf2, vector_length),
                                                                 24, vector_length);
                vfloat32m2_t value_i_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits_i_u32m2, sign_i_u32m2, vector_length));

                // Convert j-vector via LUT gather
                vuint8mf2_t mag_j_u8mf2 = __riscv_vand_vx_u8mf2(raw_j_u8mf2, 0x7F, vector_length);
                vuint32m2_t index_j_u32m2 = __riscv_vzext_vf4_u32m2(mag_j_u8mf2, vector_length);
                vuint32m2_t off_j_u32m2 = __riscv_vsll_vx_u32m2(index_j_u32m2, 2, vector_length);
                vuint32m2_t bits_j_u32m2 = __riscv_vluxei32_v_u32m2(nk_e4m3_magnitude_lut_rvv_, off_j_u32m2,
                                                                    vector_length);
                vuint8mf2_t sign_j_u8mf2 = __riscv_vand_vx_u8mf2(raw_j_u8mf2, 0x80, vector_length);
                vuint32m2_t sign_j_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign_j_u8mf2, vector_length),
                                                                 24, vector_length);
                vfloat32m2_t value_j_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits_j_u32m2, sign_j_u32m2, vector_length));

                accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_f32m2, value_i_f32m2, value_j_f32m2,
                                                               vector_length);
            }
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            nk_f32_t dot = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, zero_f32m1, max_vector_length));
            result_row[j] = dot;
        }
    }
}

#pragma endregion E4M3 Floats

#pragma region E5M2 Floats

/** E5M2 magnitude LUT: 7-bit magnitude → f32 bit pattern (u32). nk_e5m2_magnitude_lut_rvv_[i] =
 *  float_to_bits(e5m2_to_f32(i)) for i=0..127. E5M2: 5 exponent bits (bias=15), 2 mantissa bits,
 *  has infinity (0x7C) and NaN (magnitudes 0x7D..0x7F). */
static nk_u32_t const nk_e5m2_magnitude_lut_rvv_[128] = {
    0x00000000u, 0x37800000u, 0x38000000u, 0x38400000u,
    0x38800000u, 0x38A00000u, 0x38C00000u, 0x38E00000u, /* [  0..  7] */
    0x39000000u, 0x39200000u, 0x39400000u, 0x39600000u,
    0x39800000u, 0x39A00000u, 0x39C00000u, 0x39E00000u, /* [  8.. 15] */
    0x3A000000u, 0x3A200000u, 0x3A400000u, 0x3A600000u,
    0x3A800000u, 0x3AA00000u, 0x3AC00000u, 0x3AE00000u, /* [ 16.. 23] */
    0x3B000000u, 0x3B200000u, 0x3B400000u, 0x3B600000u,
    0x3B800000u, 0x3BA00000u, 0x3BC00000u, 0x3BE00000u, /* [ 24.. 31] */
    0x3C000000u, 0x3C200000u, 0x3C400000u, 0x3C600000u,
    0x3C800000u, 0x3CA00000u, 0x3CC00000u, 0x3CE00000u, /* [ 32.. 39] */
    0x3D000000u, 0x3D200000u, 0x3D400000u, 0x3D600000u,
    0x3D800000u, 0x3DA00000u, 0x3DC00000u, 0x3DE00000u, /* [ 40.. 47] */
    0x3E000000u, 0x3E200000u, 0x3E400000u, 0x3E600000u,
    0x3E800000u, 0x3EA00000u, 0x3EC00000u, 0x3EE00000u, /* [ 48.. 55] */
    0x3F000000u, 0x3F200000u, 0x3F400000u, 0x3F600000u,
    0x3F800000u, 0x3FA00000u, 0x3FC00000u, 0x3FE00000u, /* [ 56.. 63] */
    0x40000000u, 0x40200000u, 0x40400000u, 0x40600000u,
    0x40800000u, 0x40A00000u, 0x40C00000u, 0x40E00000u, /* [ 64.. 71] */
    0x41000000u, 0x41200000u, 0x41400000u, 0x41600000u,
    0x41800000u, 0x41A00000u, 0x41C00000u, 0x41E00000u, /* [ 72.. 79] */
    0x42000000u, 0x42200000u, 0x42400000u, 0x42600000u,
    0x42800000u, 0x42A00000u, 0x42C00000u, 0x42E00000u, /* [ 80.. 87] */
    0x43000000u, 0x43200000u, 0x43400000u, 0x43600000u,
    0x43800000u, 0x43A00000u, 0x43C00000u, 0x43E00000u, /* [ 88.. 95] */
    0x44000000u, 0x44200000u, 0x44400000u, 0x44600000u,
    0x44800000u, 0x44A00000u, 0x44C00000u, 0x44E00000u, /* [ 96..103] */
    0x45000000u, 0x45200000u, 0x45400000u, 0x45600000u,
    0x45800000u, 0x45A00000u, 0x45C00000u, 0x45E00000u, /* [104..111] */
    0x46000000u, 0x46200000u, 0x46400000u, 0x46600000u,
    0x46800000u, 0x46A00000u, 0x46C00000u, 0x46E00000u, /* [112..119] */
    0x47000000u, 0x47200000u, 0x47400000u, 0x47600000u,
    0x7F800000u, 0x7FC00000u, 0x7FC00000u, 0x7FC00000u /* [120..127] */
};

/**
 *  @brief e5m2 packed GEMM kernel: C += A * B_packed^T with f32 accumulation.
 *
 *  Vectorizes over the depth dimension (k). For each (row, column) pair:
 *    - Load packed BF16 values from B, widened to F32 by a shift
 *    - Load raw e5m2 bytes from A, convert on-the-fly via 128-entry f32 LUT gather: extract
 *      7-bit magnitude, zero-extend to u32, compute byte offsets (x4), gather f32 bit patterns,
 *      inject sign bit from bit 7 (<<24), reinterpret as f32
 *    - FMA in f32 via @c vfmacc_vv_f32m2
 *
 *  Register tile: rows_per_tile = 2 rows a step, as the u32m2 gather indices are register-heavy.
 */
NUMKONG_INLINE void nk_dots_packed_tile_e5m2_rvv_(nk_e5m2_t const *a_matrix, void const *b_packed_buffer,
                                                  nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                  nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                  nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;
    nk_size_t const depth_padded = header->depth_padded_values;
    nk_u16_t const *packed_data = (nk_u16_t const *)nk_advance_bytes_const_(b_packed_buffer,
                                                                            sizeof(nk_cross_packed_buffer_header_t));

    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    // mr=2 register tile over rows
    nk_size_t row = first_row;
    for (; row + 2 <= row_end; row += 2) {
        nk_u8_t const *a_row_0 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 0) * a_stride);
        nk_u8_t const *a_row_1 = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, (row + 1) * a_stride);
        nk_byte_t *tile_bytes = (nk_byte_t *)tile;
        nk_f32_t *c_row_0 = (nk_f32_t *)(tile_bytes + (row + 0 - first_row) * tile_stride);
        nk_f32_t *c_row_1 = (nk_f32_t *)(tile_bytes + (row + 1 - first_row) * tile_stride);

        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_u16_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_0_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            vfloat32m2_t accumulator_1_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);

            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);

                // Packed BF16 B values widen to F32 by a shift
                vfloat32m2_t b_vector_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vsll_vx_u32m2(
                    __riscv_vzext_vf2_u32m2(__riscv_vle16_v_u16m1(b_column + k, vector_length), vector_length), 16,
                    vector_length));

                // Load raw e5m2 bytes from each A row
                vuint8mf2_t raw0_u8mf2 = __riscv_vle8_v_u8mf2(a_row_0 + k, vector_length);
                vuint8mf2_t raw1_u8mf2 = __riscv_vle8_v_u8mf2(a_row_1 + k, vector_length);

                // Extract 7-bit magnitudes, zero-extend to u32, compute byte offsets for f32 LUT
                vuint8mf2_t mag0_u8mf2 = __riscv_vand_vx_u8mf2(raw0_u8mf2, 0x7F, vector_length);
                vuint8mf2_t mag1_u8mf2 = __riscv_vand_vx_u8mf2(raw1_u8mf2, 0x7F, vector_length);
                vuint32m2_t index0_u32m2 = __riscv_vzext_vf4_u32m2(mag0_u8mf2, vector_length);
                vuint32m2_t index1_u32m2 = __riscv_vzext_vf4_u32m2(mag1_u8mf2, vector_length);
                vuint32m2_t off0_u32m2 = __riscv_vsll_vx_u32m2(index0_u32m2, 2,
                                                               vector_length); // byte offsets = index * 4
                vuint32m2_t off1_u32m2 = __riscv_vsll_vx_u32m2(index1_u32m2, 2, vector_length);

                // Gather f32 bit patterns from magnitude LUT
                vuint32m2_t bits0_u32m2 = __riscv_vluxei32_v_u32m2(nk_e5m2_magnitude_lut_rvv_, off0_u32m2,
                                                                   vector_length);
                vuint32m2_t bits1_u32m2 = __riscv_vluxei32_v_u32m2(nk_e5m2_magnitude_lut_rvv_, off1_u32m2,
                                                                   vector_length);

                // Extract sign bit 7, shift to f32 sign position (bit 31)
                vuint8mf2_t sign0_u8mf2 = __riscv_vand_vx_u8mf2(raw0_u8mf2, 0x80, vector_length);
                vuint8mf2_t sign1_u8mf2 = __riscv_vand_vx_u8mf2(raw1_u8mf2, 0x80, vector_length);
                vuint32m2_t sign0_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign0_u8mf2, vector_length), 24,
                                                                vector_length);
                vuint32m2_t sign1_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign1_u8mf2, vector_length), 24,
                                                                vector_length);

                // Apply sign and reinterpret as f32
                vfloat32m2_t a_vector_0_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits0_u32m2, sign0_u32m2, vector_length));
                vfloat32m2_t a_vector_1_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits1_u32m2, sign1_u32m2, vector_length));

                accumulator_0_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_0_f32m2, a_vector_0_f32m2, b_vector_f32m2,
                                                                 vector_length);
                accumulator_1_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_1_f32m2, a_vector_1_f32m2, b_vector_f32m2,
                                                                 vector_length);
            }

            // Horizontal reduce and narrow to f32
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            c_row_0[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_0_f32m2, zero_f32m1, max_vector_length));
            c_row_1[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_1_f32m2, zero_f32m1, max_vector_length));
        }
    }
    // Remainder rows
    for (; row < row_end; ++row) {
        nk_u8_t const *a_row = (nk_u8_t const *)nk_advance_bytes_const_(a_matrix, row * a_stride);
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column) {
            nk_u16_t const *b_column = packed_data + column * depth_padded;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vfloat32m2_t b_vector_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vsll_vx_u32m2(
                    __riscv_vzext_vf2_u32m2(__riscv_vle16_v_u16m1(b_column + k, vector_length), vector_length), 16,
                    vector_length));
                vuint8mf2_t raw_a_u8mf2 = __riscv_vle8_v_u8mf2(a_row + k, vector_length);
                vuint8mf2_t mag_a_u8mf2 = __riscv_vand_vx_u8mf2(raw_a_u8mf2, 0x7F, vector_length);
                vuint32m2_t index_a_u32m2 = __riscv_vzext_vf4_u32m2(mag_a_u8mf2, vector_length);
                vuint32m2_t off_a_u32m2 = __riscv_vsll_vx_u32m2(index_a_u32m2, 2, vector_length);
                vuint32m2_t bits_a_u32m2 = __riscv_vluxei32_v_u32m2(nk_e5m2_magnitude_lut_rvv_, off_a_u32m2,
                                                                    vector_length);
                vuint8mf2_t sign_a_u8mf2 = __riscv_vand_vx_u8mf2(raw_a_u8mf2, 0x80, vector_length);
                vuint32m2_t sign_a_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign_a_u8mf2, vector_length),
                                                                 24, vector_length);
                vfloat32m2_t a_vector_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits_a_u32m2, sign_a_u32m2, vector_length));
                accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_f32m2, a_vector_f32m2, b_vector_f32m2,
                                                               vector_length);
            }
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            c_row[column - first_column] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, zero_f32m1, max_vector_length));
        }
    }
}

/** Fills all of C through @c nk_dots_packed_tile_e5m2_rvv_. */
NUMKONG_INLINE void nk_dots_packed_aligned_e5m2_rvv_(nk_e5m2_t const *a_matrix, void const *b_packed_buffer,
                                                     nk_f32_t *c_matrix, nk_size_t rows, nk_size_t column_count,
                                                     nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride) {
    // Zero output matrix
    for (nk_size_t i = 0; i < rows; ++i) {
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c_matrix, i * c_stride);
        for (nk_size_t j = 0; j < column_count; ++j) c_row[j] = 0;
    }
    nk_dots_packed_tile_e5m2_rvv_(a_matrix, b_packed_buffer, a_stride, depth, 0, rows, 0, column_count, c_matrix,
                                  c_stride);
}

/** Dots of the rows from @p rows_begin up to @p rows_end against themselves and every later row. */
NUMKONG_INLINE void nk_dots_symmetric_upper_e5m2_rvv_(nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                      nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);

    for (nk_size_t i = rows_begin; i < rows_end; ++i) {
        nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, i * result_stride);
        nk_u8_t const *a_i = (nk_u8_t const *)vectors + i * stride;
        for (nk_size_t j = i; j < vector_count; ++j) {
            nk_u8_t const *a_j = (nk_u8_t const *)vectors + j * stride;
            nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
            vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
            nk_size_t remaining = depth;
            nk_size_t k = 0;
            for (nk_size_t vector_length = 0; remaining > 0; remaining -= vector_length, k += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(remaining);
                vuint8mf2_t raw_i_u8mf2 = __riscv_vle8_v_u8mf2(a_i + k, vector_length);
                vuint8mf2_t raw_j_u8mf2 = __riscv_vle8_v_u8mf2(a_j + k, vector_length);

                // Convert i-vector via LUT gather
                vuint8mf2_t mag_i_u8mf2 = __riscv_vand_vx_u8mf2(raw_i_u8mf2, 0x7F, vector_length);
                vuint32m2_t index_i_u32m2 = __riscv_vzext_vf4_u32m2(mag_i_u8mf2, vector_length);
                vuint32m2_t off_i_u32m2 = __riscv_vsll_vx_u32m2(index_i_u32m2, 2, vector_length);
                vuint32m2_t bits_i_u32m2 = __riscv_vluxei32_v_u32m2(nk_e5m2_magnitude_lut_rvv_, off_i_u32m2,
                                                                    vector_length);
                vuint8mf2_t sign_i_u8mf2 = __riscv_vand_vx_u8mf2(raw_i_u8mf2, 0x80, vector_length);
                vuint32m2_t sign_i_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign_i_u8mf2, vector_length),
                                                                 24, vector_length);
                vfloat32m2_t value_i_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits_i_u32m2, sign_i_u32m2, vector_length));

                // Convert j-vector via LUT gather
                vuint8mf2_t mag_j_u8mf2 = __riscv_vand_vx_u8mf2(raw_j_u8mf2, 0x7F, vector_length);
                vuint32m2_t index_j_u32m2 = __riscv_vzext_vf4_u32m2(mag_j_u8mf2, vector_length);
                vuint32m2_t off_j_u32m2 = __riscv_vsll_vx_u32m2(index_j_u32m2, 2, vector_length);
                vuint32m2_t bits_j_u32m2 = __riscv_vluxei32_v_u32m2(nk_e5m2_magnitude_lut_rvv_, off_j_u32m2,
                                                                    vector_length);
                vuint8mf2_t sign_j_u8mf2 = __riscv_vand_vx_u8mf2(raw_j_u8mf2, 0x80, vector_length);
                vuint32m2_t sign_j_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(sign_j_u8mf2, vector_length),
                                                                 24, vector_length);
                vfloat32m2_t value_j_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
                    __riscv_vor_vv_u32m2(bits_j_u32m2, sign_j_u32m2, vector_length));

                accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(accumulator_f32m2, value_i_f32m2, value_j_f32m2,
                                                               vector_length);
            }
            vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            nk_f32_t dot = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, zero_f32m1, max_vector_length));
            result_row[j] = dot;
        }
    }
}

#pragma endregion E5M2 Floats

/** Lays out an RVV pack of @p column_count columns of @p depth values held as 32-bit ones: writes
 *  its header from the window that starts at column 0, zeroes the rows of columns @p columns_begin
 *  to @p columns_end, and returns their padded length in values. */
NUMKONG_INLINE nk_size_t nk_dots_pack_layout_b32_rvv_(void *b_packed, nk_size_t column_count, nk_size_t depth,
                                                      nk_size_t columns_begin, nk_size_t columns_end) {
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e32m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t const stride = depth_padded * sizeof(nk_f32_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;
    if (columns_begin == 0) {
        __riscv_vse8_v_u8m4((nk_u8_t *)header, __riscv_vmv_v_x_u8m4(0, sizeof(*header)), sizeof(*header));
        header->tensor_scale = 1;
        header->column_count = (nk_u32_t)column_count;
        header->depth_dimensions = (nk_u32_t)depth;
        header->depth_padded_values = (nk_u32_t)depth_padded;
        header->capability = nk_cap_rvv_k;
    }
    nk_u8_t *rows = (nk_u8_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                    columns_begin * depth_padded * sizeof(nk_f32_t);
    nk_size_t const rows_bytes = (columns_end - columns_begin) * depth_padded * sizeof(nk_f32_t);
    for (nk_size_t offset = 0, vector_length; offset < rows_bytes; offset += vector_length) {
        vector_length = __riscv_vsetvl_e8m8(rows_bytes - offset);
        __riscv_vse8_v_u8m8(rows + offset, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
    }
    return depth_padded;
}

/** Lays out an RVV pack of @p column_count columns of @p depth values held as 16-bit ones, as
 *  @c nk_dots_pack_layout_b32_rvv_ does for 32-bit ones, padding rows to whole F32 vectors. */
NUMKONG_INLINE nk_size_t nk_dots_pack_layout_b16_rvv_(void *b_packed, nk_size_t column_count, nk_size_t depth,
                                                      nk_size_t columns_begin, nk_size_t columns_end) {
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e32m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t const stride = depth_padded * sizeof(nk_u16_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;
    if (columns_begin == 0) {
        __riscv_vse8_v_u8m4((nk_u8_t *)header, __riscv_vmv_v_x_u8m4(0, sizeof(*header)), sizeof(*header));
        header->tensor_scale = 1;
        header->column_count = (nk_u32_t)column_count;
        header->depth_dimensions = (nk_u32_t)depth;
        header->depth_padded_values = (nk_u32_t)depth_padded;
        header->capability = nk_cap_rvv_k;
    }
    nk_u8_t *rows = (nk_u8_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                    columns_begin * depth_padded * sizeof(nk_u16_t);
    nk_size_t const rows_bytes = (columns_end - columns_begin) * depth_padded * sizeof(nk_u16_t);
    for (nk_size_t offset = 0, vector_length; offset < rows_bytes; offset += vector_length) {
        vector_length = __riscv_vsetvl_e8m8(rows_bytes - offset);
        __riscv_vse8_v_u8m8(rows + offset, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
    }
    return depth_padded;
}

/** The BF16 values of packed column @p column, read as the upper halves of the F32 rows the pack
 *  widens them into, which hold them exactly. */
NUMKONG_INLINE nk_bf16_strided_t nk_cross_packed_column_bf16_rvv_(void const *b_packed, nk_size_t column) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_bf16_strided_t const column_values = {(nk_byte_t const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                 column * header->depth_padded_values * sizeof(nk_f32_t) +
                                                 sizeof(nk_bf16_t),
                                             2 * sizeof(nk_f32_t), sizeof(nk_f32_t)};
    return column_values;
}

#pragma region Packed Tiles

#if NUMKONG_DTYPE_NVFP4

/** The dot of two NVFP4 rows of @p blocks blocks relative to their tensor scales, one lane per
 *  block: strided loads put byte k of every block in one register, i16 block partials of doubled
 *  codes stay exact, and each flushes once into F32 with its exact scale product. */
NUMKONG_INLINE nk_f32_t nk_dot_nvfp4_blocks_rvv_(nk_u8_t const *a_codes, nk_u8_t const *a_scales,
                                                 nk_u8_t const *b_codes, nk_u8_t const *b_scales, nk_size_t blocks) {
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vint8m1_t const lut_i8m1 = __riscv_vle8_v_i8m1(lut_data, 16);
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t sum_f32m4 = __riscv_vfmv_v_f_f32m4(0, max_vector_length);
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vint8m1_t a_low_i8m1, a_high_i8m1, b_low_i8m1, b_high_i8m1;
        vint16m2_t partials_i16m2 = __riscv_vmv_v_x_i16m2(0, count);
        for (nk_size_t byte = 0; byte != 8; ++byte) {
            nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + byte, 8, count), lut_i8m1, &a_low_i8m1,
                                     &a_high_i8m1, count);
            nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8 + byte, 8, count), lut_i8m1, &b_low_i8m1,
                                     &b_high_i8m1, count);
            partials_i16m2 = __riscv_vwmacc_vv_i16m2(partials_i16m2, a_low_i8m1, b_low_i8m1, count);
            partials_i16m2 = __riscv_vwmacc_vv_i16m2(partials_i16m2, a_high_i8m1, b_high_i8m1, count);
        }
        vfloat32m4_t const a_scales_f32m4 = nk_ue4m3m1_to_f32m4_shifted_rvv_(a_scales + block, 1, count);
        vfloat32m4_t const b_scales_f32m4 = nk_ue4m3m1_to_f32m4_shifted_rvv_(b_scales + block, 1, count);
        sum_f32m4 = __riscv_vfmacc_vv_f32m4_tu(sum_f32m4, __riscv_vfwcvt_f_x_v_f32m4(partials_i16m2, count),
                                               __riscv_vfmul_vv_f32m4(a_scales_f32m4, b_scales_f32m4, count), count);
    }
    vfloat32m1_t const zero_f32m1 = __riscv_vfmv_v_f_f32m1(0, 1);
    // Doubled codes give 4, and scales held at 2⁻⁸ give 2⁻¹⁶: 2¹⁶ / 4
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum_f32m4, zero_f32m1, max_vector_length)) *
           16384.0f;
}

NUMKONG_INLINE void nk_dots_packed_tile_nvfp4_rvv_(nk_nvfp4_cref_t const *a, void const *b_packed, nk_size_t a_stride,
                                                   nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                   nk_size_t first_column, nk_size_t columns, nk_f32_t *tile,
                                                   nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_u8_t const *b_codes = (nk_u8_t const *)b_packed + sizeof(nk_cross_packed_buffer_header_t);
    nk_u8_t const *b_scales = b_codes + (nk_size_t)header->column_count * header->depth_padded_values;
    nk_size_t const blocks = depth / 16, a_scales_stride = a_stride / 8;
    nk_size_t const row_end = first_row + rows, column_end = first_column + columns;
    for (nk_size_t row = first_row; row < row_end; ++row) {
        nk_u8_t const *a_codes = (nk_u8_t const *)a->elements + row * a_stride;
        nk_u8_t const *a_scales = (nk_u8_t const *)a->scales + row * a_scales_stride;
        nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(tile, (row - first_row) * tile_stride);
        for (nk_size_t column = first_column; column < column_end; ++column)
            c_row[column - first_column] = nk_f32_tensor_scaled_serial_(
                nk_dot_nvfp4_blocks_rvv_(a_codes, a_scales, b_codes + column * header->depth_padded_values,
                                         b_scales + column * header->scales_stride, blocks),
                a->tensor_scale, &header->tensor_scale);
    }
}

#endif

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
NUMKONG_INLINE void nk_partial_load_b8x16_rvv_(void const *source, nk_b128_vec_t *destination, nk_size_t n) {
    vuint8m1_t const bytes_u8m1 = __riscv_vle8_v_u8m1_tu(__riscv_vmv_v_x_u8m1(0, 16), (nk_u8_t const *)source, n);
    __riscv_vse8_v_u8m1(destination->u8s, bytes_u8m1, 16);
}

NUMKONG_INLINE void nk_load_b8x16_rvv_(void const *source, nk_b128_vec_t *destination) {
    nk_partial_load_b8x16_rvv_(source, destination, 16);
}

NUMKONG_INLINE void nk_partial_store_b8x16_rvv_(nk_b128_vec_t const *source, void *destination, nk_size_t n) {
    __riscv_vse8_v_u8m1((nk_u8_t *)destination, __riscv_vle8_v_u8m1(source->u8s, n), n);
}

NUMKONG_INLINE void nk_store_b8x16_rvv_(nk_b128_vec_t const *source, void *destination) {
    nk_partial_store_b8x16_rvv_(source, destination, 16);
}

/** 32 FP4 codes doubled into signed bytes, element order, the low nibble first. */
NUMKONG_INLINE void nk_partial_load_e2m1x32_to_i8x32_rvv_(void const *source, nk_b256_vec_t *destination, nk_size_t n) {
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vint8m1_t const lut_i8m1 = __riscv_vle8_v_i8m1(lut_data, 16);
    vuint8m1_t const codes_u8m1 = __riscv_vle8_v_u8m1_tu(__riscv_vmv_v_x_u8m1(0, 16), (nk_u8_t const *)source, n);
    vint8m1_t low_i8m1, high_i8m1;
    nk_e2m1m1_to_i8m1x2_rvv_(codes_u8m1, lut_i8m1, &low_i8m1, &high_i8m1, 16);
    vuint16m2_t const pairs_u16m2 = __riscv_vor_vv_u16m2(
        __riscv_vzext_vf2_u16m2(__riscv_vreinterpret_v_i8m1_u8m1(low_i8m1), 16),
        __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(__riscv_vreinterpret_v_i8m1_u8m1(high_i8m1), 16), 8, 16), 16);
    __riscv_vse16_v_u16m2(destination->u16s, pairs_u16m2, 16);
}

NUMKONG_INLINE void nk_load_e2m1x32_to_i8x32_rvv_(void const *source, nk_b256_vec_t *destination) {
    nk_partial_load_e2m1x32_to_i8x32_rvv_(source, destination, 16);
}

/** 16 E2M3 codes as their values times eight in signed bytes. */
NUMKONG_INLINE void nk_partial_load_e2m3x16_to_i8x16_rvv_(void const *source, nk_b128_vec_t *destination, nk_size_t n) {
    vuint8m1_t const codes_u8m1 = __riscv_vle8_v_u8m1_tu(__riscv_vmv_v_x_u8m1(0, 16), (nk_u8_t const *)source, n);
    vfloat32m4_t const values_f32m4 = __riscv_vfmul_vf_f32m4(nk_e2m3m1_to_f32m4_rvv_(codes_u8m1, 16), 8.0f, 16);
    __riscv_vse8_v_i8m1(destination->i8s, __riscv_vncvt_x_x_w_i8m1(__riscv_vfncvt_x_f_w_i16m2(values_f32m4, 16), 16),
                        16);
}

NUMKONG_INLINE void nk_load_e2m3x16_to_i8x16_rvv_(void const *source, nk_b128_vec_t *destination) {
    nk_partial_load_e2m3x16_to_i8x16_rvv_(source, destination, 16);
}

/** 16 E3M2 codes as their values times sixteen in signed halfwords. */
NUMKONG_INLINE void nk_partial_load_e3m2x16_to_i16x16_rvv_(void const *source, nk_b256_vec_t *destination,
                                                           nk_size_t n) {
    vuint8m1_t const codes_u8m1 = __riscv_vle8_v_u8m1_tu(__riscv_vmv_v_x_u8m1(0, 16), (nk_u8_t const *)source, n);
    vfloat32m4_t const values_f32m4 = __riscv_vfmul_vf_f32m4(nk_e3m2m1_to_f32m4_rvv_(codes_u8m1, 16), 16.0f, 16);
    __riscv_vse16_v_i16m2(destination->i16s, __riscv_vfncvt_x_f_w_i16m2(values_f32m4, 16), 16);
}

NUMKONG_INLINE void nk_load_e3m2x16_to_i16x16_rvv_(void const *source, nk_b256_vec_t *destination) {
    nk_partial_load_e3m2x16_to_i16x16_rvv_(source, destination, 16);
}

/** 16 FP8 codes as BF16, which holds every E4M3 and E5M2 value. */
NUMKONG_INLINE void nk_partial_load_e4m3x16_to_bf16x16_rvv_(void const *source, nk_b256_vec_t *destination,
                                                            nk_size_t n) {
    vuint8m1_t const codes_u8m1 = __riscv_vle8_v_u8m1_tu(__riscv_vmv_v_x_u8m1(0, 16), (nk_u8_t const *)source, n);
    __riscv_vse16_v_u16m2(destination->u16s, nk_e4m3m1_to_bf16m2_rvv_(codes_u8m1, 16), 16);
}

NUMKONG_INLINE void nk_load_e4m3x16_to_bf16x16_rvv_(void const *source, nk_b256_vec_t *destination) {
    nk_partial_load_e4m3x16_to_bf16x16_rvv_(source, destination, 16);
}

NUMKONG_INLINE void nk_partial_load_e5m2x16_to_bf16x16_rvv_(void const *source, nk_b256_vec_t *destination,
                                                            nk_size_t n) {
    vuint8m1_t const codes_u8m1 = __riscv_vle8_v_u8m1_tu(__riscv_vmv_v_x_u8m1(0, 16), (nk_u8_t const *)source, n);
    __riscv_vse16_v_u16m2(destination->u16s, nk_e5m2m1_to_bf16m2_rvv_(codes_u8m1, 16), 16);
}

NUMKONG_INLINE void nk_load_e5m2x16_to_bf16x16_rvv_(void const *source, nk_b256_vec_t *destination) {
    nk_partial_load_e5m2x16_to_bf16x16_rvv_(source, destination, 16);
}

NUMKONG_INLINE void nk_partial_store_b16x16_rvv_(nk_b256_vec_t const *source, void *destination, nk_size_t n) {
    __riscv_vse16_v_u16m2((nk_u16_t *)destination, __riscv_vle16_v_u16m2(source->u16s, n), n);
}

NUMKONG_INLINE void nk_store_b16x16_rvv_(nk_b256_vec_t const *source, void *destination) {
    nk_partial_store_b16x16_rvv_(source, destination, 16);
}

/** One MXFP4 block of a pack or panel, 32 doubled codes in signed bytes, and its scale. */
typedef struct nk_dot_scaled_e2m1x32_operand_rvv_t {
    nk_i8_t const *values;
    nk_f32_t scale;
} nk_dot_scaled_e2m1x32_operand_rvv_t;

/** One MXFP6 E2M3 block of a pack or panel, 32 values times 8 in signed bytes, and its scale. */
typedef struct nk_dot_scaled_e2m3x32_operand_rvv_t {
    nk_i8_t const *values;
    nk_f32_t scale;
} nk_dot_scaled_e2m3x32_operand_rvv_t;

/** One MXFP6 E3M2 block of a pack or panel, 32 values times 16 as halfwords, and its scale. */
typedef struct nk_dot_scaled_e3m2x32_operand_rvv_t {
    nk_i16_t const *values;
    nk_f32_t scale;
} nk_dot_scaled_e3m2x32_operand_rvv_t;

/** One MXFP8 E4M3 block of a pack or panel, 32 values held as BF16, and its scale. */
typedef struct nk_dot_scaled_e4m3x32_operand_rvv_t {
    nk_u16_t const *values;
    nk_f32_t scale;
} nk_dot_scaled_e4m3x32_operand_rvv_t;

/** One MXFP8 E5M2 block of a pack or panel, 32 values held as BF16, and its scale. */
typedef struct nk_dot_scaled_e5m2x32_operand_rvv_t {
    nk_u16_t const *values;
    nk_f32_t scale;
} nk_dot_scaled_e5m2x32_operand_rvv_t;

/** Block partials times their scale products. */
typedef struct nk_dot_scaled_f32_state_rvv_t {
    nk_f32_t sum;
} nk_dot_scaled_f32_state_rvv_t;

NUMKONG_INLINE void nk_load_scaled_e2m1x32_rvv_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                nk_dot_scaled_e2m1x32_operand_rvv_t *destination) {
    destination->values = (nk_i8_t const *)values + offset;
    destination->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_e2m3x32_rvv_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                nk_dot_scaled_e2m3x32_operand_rvv_t *destination) {
    destination->values = (nk_i8_t const *)values + offset;
    destination->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_e3m2x32_rvv_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                nk_dot_scaled_e3m2x32_operand_rvv_t *destination) {
    destination->values = (nk_i16_t const *)values + offset;
    destination->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_e4m3x32_rvv_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                nk_dot_scaled_e4m3x32_operand_rvv_t *destination) {
    destination->values = (nk_u16_t const *)values + offset;
    destination->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_e5m2x32_rvv_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                nk_dot_scaled_e5m2x32_operand_rvv_t *destination) {
    destination->values = (nk_u16_t const *)values + offset;
    destination->scale = nk_f32_staged_scale_(scales, offset / 32);
}

/** Starts a sum at @p seed, the raw partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_scaled_f32_init_rvv_(nk_dot_scaled_f32_state_rvv_t *state, nk_f32_t seed) {
    state->sum = seed;
}

NUMKONG_INLINE void nk_dot_scaled_f32_reduce_rvv_(                                              //
    nk_dot_scaled_f32_state_rvv_t const *state_a, nk_dot_scaled_f32_state_rvv_t const *state_b, //
    nk_dot_scaled_f32_state_rvv_t const *state_c, nk_dot_scaled_f32_state_rvv_t const *state_d, //
    nk_b128_vec_t *result) {
    result->f32s[0] = state_a->sum, result->f32s[1] = state_b->sum;
    result->f32s[2] = state_c->sum, result->f32s[3] = state_d->sum;
}

/** The exact sum of one block's 32 byte products, each at most 3,600 in magnitude. */
NUMKONG_INLINE nk_i32_t nk_dot_i8x32_block_rvv_(nk_i8_t const *a, nk_i8_t const *b) {
    nk_size_t const count = __riscv_vsetvl_e8m2(32);
    vint16m4_t const products_i16m4 = __riscv_vwmul_vv_i16m4(__riscv_vle8_v_i8m2(a, count),
                                                             __riscv_vle8_v_i8m2(b, count), count);
    return __riscv_vmv_x_s_i32m1_i32(
        __riscv_vwredsum_vs_i16m4_i32m1(products_i16m4, __riscv_vmv_v_x_i32m1(0, 1), count));
}

/** One MXFP4 block of doubled codes: the 4 the two doublings put in comes back out after the
 *  scale product. */
NUMKONG_INLINE void nk_dot_scaled_e2m1x32_update_rvv_(nk_dot_scaled_f32_state_rvv_t *state,
                                                      nk_dot_scaled_e2m1x32_operand_rvv_t a,
                                                      nk_dot_scaled_e2m1x32_operand_rvv_t b) {
    nk_i32_t const block = nk_dot_i8x32_block_rvv_(a.values, b.values);
    state->sum += (nk_f32_t)block * ((a.scale * b.scale) * 0.25f);
}

/** One E2M3 block of values times eight: the 64 the two lifts put in comes back out after the
 *  scale product. */
NUMKONG_INLINE void nk_dot_scaled_e2m3x32_update_rvv_(nk_dot_scaled_f32_state_rvv_t *state,
                                                      nk_dot_scaled_e2m3x32_operand_rvv_t a,
                                                      nk_dot_scaled_e2m3x32_operand_rvv_t b) {
    nk_i32_t const block = nk_dot_i8x32_block_rvv_(a.values, b.values);
    state->sum += (nk_f32_t)block * ((a.scale * b.scale) * 0x1p-6f);
}

/** One E3M2 block of values times sixteen: products reach 200,704 and the block sum stays exact
 *  in F32; the 256 the two lifts put in comes back out after the scale product. */
NUMKONG_INLINE void nk_dot_scaled_e3m2x32_update_rvv_(nk_dot_scaled_f32_state_rvv_t *state,
                                                      nk_dot_scaled_e3m2x32_operand_rvv_t a,
                                                      nk_dot_scaled_e3m2x32_operand_rvv_t b) {
    nk_size_t const count = __riscv_vsetvl_e16m4(32);
    vint32m8_t const products_i32m8 = __riscv_vwmul_vv_i32m8(__riscv_vle16_v_i16m4(a.values, count),
                                                             __riscv_vle16_v_i16m4(b.values, count), count);
    nk_i32_t const block = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m8_i32m1(products_i32m8, __riscv_vmv_v_x_i32m1(0, 1), count));
    state->sum += (nk_f32_t)block * ((a.scale * b.scale) * 0x1p-8f);
}

/** The F32 sum of one block's 32 BF16 products, each widened by a shift. */
NUMKONG_INLINE nk_f32_t nk_dot_bf16x32_block_rvv_(nk_u16_t const *a, nk_u16_t const *b) {
    nk_size_t const count = __riscv_vsetvl_e32m8(32);
    vfloat32m8_t const a_f32m8 = __riscv_vreinterpret_v_u32m8_f32m8(
        __riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4(a, count), count), 16, count));
    vfloat32m8_t const b_f32m8 = __riscv_vreinterpret_v_u32m8_f32m8(
        __riscv_vsll_vx_u32m8(__riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4(b, count), count), 16, count));
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(a_f32m8, b_f32m8, count),
                                                                       __riscv_vfmv_v_f_f32m1(0, 1), count));
}

/** One E4M3 block held as BF16, summed in F32 and flushed once. */
NUMKONG_INLINE void nk_dot_scaled_e4m3x32_update_rvv_(nk_dot_scaled_f32_state_rvv_t *state,
                                                      nk_dot_scaled_e4m3x32_operand_rvv_t a,
                                                      nk_dot_scaled_e4m3x32_operand_rvv_t b) {
    state->sum += nk_dot_bf16x32_block_rvv_(a.values, b.values) * (a.scale * b.scale);
}

/** @copydoc nk_dot_scaled_e4m3x32_update_rvv_ */
NUMKONG_INLINE void nk_dot_scaled_e5m2x32_update_rvv_(nk_dot_scaled_f32_state_rvv_t *state,
                                                      nk_dot_scaled_e5m2x32_operand_rvv_t a,
                                                      nk_dot_scaled_e5m2x32_operand_rvv_t b) {
    state->sum += nk_dot_bf16x32_block_rvv_(a.values, b.values) * (a.scale * b.scale);
}

/** Lanes of two to the power of @p exponents_i32m1, each in [−126, 127]. */
NUMKONG_INLINE vfloat32m1_t nk_f32m1_powers_of_two_rvv_(vint32m1_t exponents_i32m1) {
    return __riscv_vreinterpret_v_i32m1_f32m1(
        __riscv_vsll_vx_i32m1(__riscv_vadd_vx_i32m1(exponents_i32m1, 127, 4), 23, 4));
}

/** Clamps @p exponents_i32m1 to [−126, 127]. */
NUMKONG_INLINE vint32m1_t nk_i32m1_exponent_part_rvv_(vint32m1_t exponents_i32m1) {
    return __riscv_vmax_vx_i32m1(__riscv_vmin_vx_i32m1(exponents_i32m1, 127, 4), -126, 4);
}

/** Squared norms as mantissas times four to the power of @p halves_i32m1, clamped to [−63, 63]. */
NUMKONG_INLINE vfloat32m1_t nk_f32m1_split_squares_rvv_(vfloat32m1_t squares_f32m1, vint32m1_t *halves_i32m1) {
    vint32m1_t const biased_i32m1 = __riscv_vand_vx_i32m1(
        __riscv_vsra_vx_i32m1(__riscv_vreinterpret_v_f32m1_i32m1(squares_f32m1), 23, 4), 0xFF, 4);
    vint32m1_t const exponents_i32m1 = __riscv_vsra_vx_i32m1(__riscv_vsub_vx_i32m1(biased_i32m1, 127, 4), 1, 4);
    *halves_i32m1 = __riscv_vmax_vx_i32m1(__riscv_vmin_vx_i32m1(exponents_i32m1, 63, 4), -63, 4);
    return __riscv_vfmul_vv_f32m1(
        squares_f32m1, nk_f32m1_powers_of_two_rvv_(__riscv_vneg_v_i32m1(__riscv_vsll_vx_i32m1(*halves_i32m1, 1, 4), 4)),
        4);
}

NUMKONG_INLINE void nk_dot_f32x4_from_relative_rvv_(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t row_exponent,
                                                    nk_i32_t const *column_exponents, nk_f32_t row_norm,
                                                    nk_f32_t const *column_norms) {
    nk_unused_(row_norm), nk_unused_(column_norms);
    vint32m1_t exponents_i32m1 = __riscv_vadd_vx_i32m1(__riscv_vle32_v_i32m1(column_exponents, 4), row_exponent, 4);
    exponents_i32m1 = __riscv_vmax_vx_i32m1(__riscv_vmin_vx_i32m1(exponents_i32m1, 381, 4), -378, 4);
    vfloat32m1_t values_f32m1 = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(values->f32s, 4), mantissa, 4);
    vint32m1_t part_i32m1 = nk_i32m1_exponent_part_rvv_(exponents_i32m1);
    values_f32m1 = __riscv_vfmul_vv_f32m1(values_f32m1, nk_f32m1_powers_of_two_rvv_(part_i32m1), 4);
    exponents_i32m1 = __riscv_vsub_vv_i32m1(exponents_i32m1, part_i32m1, 4);
    part_i32m1 = nk_i32m1_exponent_part_rvv_(exponents_i32m1);
    values_f32m1 = __riscv_vfmul_vv_f32m1(values_f32m1, nk_f32m1_powers_of_two_rvv_(part_i32m1), 4);
    exponents_i32m1 = __riscv_vsub_vv_i32m1(exponents_i32m1, part_i32m1, 4);
    part_i32m1 = nk_i32m1_exponent_part_rvv_(exponents_i32m1);
    values_f32m1 = __riscv_vfmul_vv_f32m1(values_f32m1, nk_f32m1_powers_of_two_rvv_(part_i32m1), 4);
    __riscv_vse32_v_f32m1(values->f32s, values_f32m1, 4);
}

/** Angular distances from relative dots and prepared lines, the inverse square roots of their
 *  squared norms, whose exponents cancel: 0 for two zero vectors, 1 for a zero dot, else one fused
 *  step per cell, clamped at zero; NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_prepared_rvv_(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t row_exponent,
                                                        nk_i32_t const *column_exponents, nk_f32_t row_inverse,
                                                        nk_f32_t const *column_inverses) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    vfloat32m1_t const dots_f32m1 = __riscv_vle32_v_f32m1(values->f32s, 4);
    vfloat32m1_t const column_inverses_f32m1 = __riscv_vle32_v_f32m1(column_inverses, 4);
    vfloat32m1_t const angular_f32m1 = __riscv_vfnmsac_vv_f32m1(
        __riscv_vfmv_v_f_f32m1(1, 4), __riscv_vfmul_vf_f32m1(dots_f32m1, mantissa * row_inverse, 4),
        column_inverses_f32m1, 4);
    // Unordered lanes compare false, so NaNs skip the clamp at zero
    vfloat32m1_t const clamped_f32m1 = __riscv_vfmerge_vfm_f32m1(angular_f32m1, 0,
                                                                 __riscv_vmflt_vf_f32m1_b32(angular_f32m1, 0, 4), 4);
    vfloat32m1_t const zero_dots_f32m1 = __riscv_vfmerge_vfm_f32m1(
        __riscv_vfmv_v_f_f32m1(1, 4), row_inverse == NUMKONG_F32_INF ? 0 : 1,
        __riscv_vmfeq_vf_f32m1_b32(column_inverses_f32m1, NUMKONG_F32_INF, 4), 4);
    __riscv_vse32_v_f32m1(
        values->f32s,
        __riscv_vmerge_vvm_f32m1(clamped_f32m1, zero_dots_f32m1, __riscv_vmfeq_vf_f32m1_b32(dots_f32m1, 0, 4), 4), 4);
}

/** Euclidean distances from dots over the leading squared norm's even power of two, clamped at
 *  zero, with the root scaled back by half that power and rounded once; NaNs propagate. */
NUMKONG_INLINE void nk_euclidean_f32x4_from_relative_rvv_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                          nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                          nk_f32_t row_norm, nk_f32_t const *column_norms) {
    vfloat32m1_t const row_norms_f32m1 = __riscv_vfmv_v_f_f32m1(row_norm, 4);
    vfloat32m1_t const column_norms_f32m1 = __riscv_vle32_v_f32m1(column_norms, 4);
    vint32m1_t row_halves_i32m1, column_halves_i32m1;
    vfloat32m1_t const row_mantissas_f32m1 = nk_f32m1_split_squares_rvv_(row_norms_f32m1, &row_halves_i32m1);
    vfloat32m1_t const column_mantissas_f32m1 = nk_f32m1_split_squares_rvv_(column_norms_f32m1, &column_halves_i32m1);
    // Squared norms are their mantissas times 2^powers, even powers, and zero norms never lead
    vint32m1_t const row_powers_i32m1 = __riscv_vmerge_vxm_i32m1(
        __riscv_vsll_vx_i32m1(__riscv_vadd_vx_i32m1(row_halves_i32m1, row_exponent, 4), 1, 4), -(1 << 20),
        __riscv_vmfeq_vf_f32m1_b32(row_norms_f32m1, 0, 4), 4);
    vint32m1_t const column_powers_i32m1 = __riscv_vmerge_vxm_i32m1(
        __riscv_vsll_vx_i32m1(__riscv_vadd_vv_i32m1(__riscv_vle32_v_i32m1(column_exponents, 4), column_halves_i32m1, 4),
                              1, 4),
        -(1 << 20), __riscv_vmfeq_vf_f32m1_b32(column_norms_f32m1, 0, 4), 4);
    vint32m1_t const top_i32m1 = __riscv_vmax_vv_i32m1(row_powers_i32m1, column_powers_i32m1, 4);
    // Each term over 2^top is at most 8, so shifts clamped at 2^-126 only drop negligible bits
    vfloat32m1_t const row_terms_f32m1 = __riscv_vfmul_vv_f32m1(
        row_mantissas_f32m1,
        nk_f32m1_powers_of_two_rvv_(
            __riscv_vmax_vx_i32m1(__riscv_vsub_vv_i32m1(row_powers_i32m1, top_i32m1, 4), -126, 4)),
        4);
    vfloat32m1_t const column_terms_f32m1 = __riscv_vfmul_vv_f32m1(
        column_mantissas_f32m1,
        nk_f32m1_powers_of_two_rvv_(
            __riscv_vmax_vx_i32m1(__riscv_vsub_vv_i32m1(column_powers_i32m1, top_i32m1, 4), -126, 4)),
        4);
    vint32m1_t const mean_powers_i32m1 = __riscv_vsra_vx_i32m1(
        __riscv_vadd_vv_i32m1(row_powers_i32m1, column_powers_i32m1, 4), 1, 4);
    vfloat32m1_t dot_terms_f32m1 = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(values->f32s, 4), 2 * mantissa, 4);
    dot_terms_f32m1 = __riscv_vfmul_vv_f32m1(dot_terms_f32m1,
                                             nk_f32m1_powers_of_two_rvv_(__riscv_vneg_v_i32m1(
                                                 __riscv_vadd_vv_i32m1(row_halves_i32m1, column_halves_i32m1, 4), 4)),
                                             4);
    dot_terms_f32m1 = __riscv_vfmul_vv_f32m1(dot_terms_f32m1,
                                             nk_f32m1_powers_of_two_rvv_(__riscv_vmax_vx_i32m1(
                                                 __riscv_vsub_vv_i32m1(mean_powers_i32m1, top_i32m1, 4), -126, 4)),
                                             4);
    vfloat32m1_t const differences_f32m1 = __riscv_vfsub_vv_f32m1(
        __riscv_vfadd_vv_f32m1(row_terms_f32m1, column_terms_f32m1, 4), dot_terms_f32m1, 4);
    // Unordered lanes compare false, so NaNs skip the clamp at zero
    vfloat32m1_t const squares_f32m1 = __riscv_vfmerge_vfm_f32m1(
        differences_f32m1, 0, __riscv_vmflt_vf_f32m1_b32(differences_f32m1, 0, 4), 4);
    // Nonzero roots lie in 2^-75 … 4, so two powers of two reach every finite result
    vint32m1_t const halves_i32m1 = __riscv_vmax_vx_i32m1(
        __riscv_vmin_vx_i32m1(__riscv_vsra_vx_i32m1(top_i32m1, 1, 4), 254, 4), -252, 4);
    vint32m1_t const first_i32m1 = nk_i32m1_exponent_part_rvv_(halves_i32m1);
    vfloat32m1_t const roots_f32m1 = __riscv_vfmul_vv_f32m1(__riscv_vfsqrt_v_f32m1(squares_f32m1, 4),
                                                            nk_f32m1_powers_of_two_rvv_(first_i32m1), 4);
    __riscv_vse32_v_f32m1(
        values->f32s,
        __riscv_vfmul_vv_f32m1(roots_f32m1,
                               nk_f32m1_powers_of_two_rvv_(__riscv_vsub_vv_i32m1(halves_i32m1, first_i32m1, 4)), 4),
        4);
}

NUMKONG_INLINE nk_f32_t nk_e2m1_doubled_load_f32_rvv_(nk_u8_t const *row, nk_size_t index) {
    nk_i8_t const *values = (nk_i8_t const *)row;
    return 0.5f * values[index];
}

NUMKONG_INLINE nk_f32_t nk_e2m3_lifted_load_f32_rvv_(nk_u8_t const *row, nk_size_t index) {
    nk_i8_t const *values = (nk_i8_t const *)row;
    return 0.125f * values[index];
}

NUMKONG_INLINE nk_f32_t nk_e3m2_lifted_load_f32_rvv_(nk_u8_t const *row, nk_size_t index) {
    return 0.0625f * (nk_i16_t) * (nk_u16_unaligned_t const *)(row + index * 2);
}

NUMKONG_INLINE nk_f32_t nk_bf16_load_f32_rvv_(nk_u8_t const *row, nk_size_t index) {
    nk_fui32_t widened;
    widened.u = (nk_u32_t) * (nk_u16_unaligned_t const *)(row + index * 2) << 16;
    return widened.f;
}

nk_define_cross_scaled_exact_(mxfp4, rvv, nk_e2m1_load_f32_serial_, nk_e2m1_doubled_load_f32_rvv_,
                              nk_ue8m0_split_serial_, /*block_size=*/32)

nk_define_cross_scaled_exact_(mxfp6e2m3, rvv, nk_e2m3_load_f32_serial_, nk_e2m3_lifted_load_f32_rvv_,
                              nk_ue8m0_split_serial_, /*block_size=*/32)

nk_define_cross_scaled_exact_(mxfp6e3m2, rvv, nk_e3m2_load_f32_serial_, nk_e3m2_lifted_load_f32_rvv_,
                              nk_ue8m0_split_serial_, /*block_size=*/32)

nk_define_cross_scaled_exact_(mxfp8e4m3, rvv, nk_e4m3_load_f32_serial_, nk_bf16_load_f32_rvv_, nk_ue8m0_split_serial_,
                              /*block_size=*/32)

nk_define_cross_scaled_exact_(mxfp8e5m2, rvv, nk_e5m2_load_f32_serial_, nk_bf16_load_f32_rvv_, nk_ue8m0_split_serial_,
                              /*block_size=*/32)

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_rows_(dots, nvfp4, rvv, e2m1x2, e2m1x2, nk_b128_vec_t, nk_load_b8x16_rvv_,
                           nk_partial_load_b8x16_rvv_, nk_store_b8x16_rvv_, nk_partial_store_b8x16_rvv_,
                           /*simd_width=*/16, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_rows_(dots, mxfp4, rvv, e2m1x2, u16, nk_b256_vec_t, nk_load_e2m1x32_to_i8x32_rvv_,
                           nk_partial_load_e2m1x32_to_i8x32_rvv_, nk_store_b16x16_rvv_, nk_partial_store_b16x16_rvv_,
                           /*simd_width=*/16, /*dimensions_per_value=*/2, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp4, rvv, u16, nk_dot_scaled_e2m1x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e2m1x32_rvv_, nk_dot_scaled_e2m1x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_dot_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp4_rvv_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/0,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_rows_(dots, mxfp6e2m3, rvv, e2m3, i8, nk_b128_vec_t, nk_load_e2m3x16_to_i8x16_rvv_,
                           nk_partial_load_e2m3x16_to_i8x16_rvv_, nk_store_b8x16_rvv_, nk_partial_store_b8x16_rvv_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp6e2m3, rvv, i8, nk_dot_scaled_e2m3x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e2m3x32_rvv_, nk_dot_scaled_e2m3x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_dot_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_rvv_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/0,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_rows_(dots, mxfp6e3m2, rvv, e3m2, i16, nk_b256_vec_t, nk_load_e3m2x16_to_i16x16_rvv_,
                           nk_partial_load_e3m2x16_to_i16x16_rvv_, nk_store_b16x16_rvv_, nk_partial_store_b16x16_rvv_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp6e3m2, rvv, i16, nk_dot_scaled_e3m2x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e3m2x32_rvv_, nk_dot_scaled_e3m2x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_dot_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_rvv_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/0,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_rows_(dots, mxfp8e4m3, rvv, e4m3, bf16, nk_b256_vec_t, nk_load_e4m3x16_to_bf16x16_rvv_,
                           nk_partial_load_e4m3x16_to_bf16x16_rvv_, nk_store_b16x16_rvv_, nk_partial_store_b16x16_rvv_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp8e4m3, rvv, bf16, nk_dot_scaled_e4m3x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e4m3x32_rvv_, nk_dot_scaled_e4m3x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_dot_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_rvv_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/0,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_rows_(dots, mxfp8e5m2, rvv, e5m2, bf16, nk_b256_vec_t, nk_load_e5m2x16_to_bf16x16_rvv_,
                           nk_partial_load_e5m2x16_to_bf16x16_rvv_, nk_store_b16x16_rvv_, nk_partial_store_b16x16_rvv_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp8e5m2, rvv, bf16, nk_dot_scaled_e5m2x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e5m2x32_rvv_, nk_dot_scaled_e5m2x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_dot_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_rvv_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/0,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_RVV
#if NUMKONG_FAMILY_DOTS

#pragma region F32 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_f32_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F32) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    // Break power-of-2 strides for cache associativity
    nk_size_t stride = depth_padded * sizeof(nk_f32_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_f32_t) +
            column_count * sizeof(nk_f64_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_f32_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_f32_rvv(nk_f32_t const *b, nk_size_t column_count, nk_size_t depth,
                                             nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                             nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_padded = nk_dots_pack_layout_b32_rvv_(b_packed, column_count, depth, columns_begin,
                                                                columns_end);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_f32_t const *src = (nk_f32_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_f32_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e32m8(depth - k);
            __riscv_vse32_v_f32m8(dst + k, __riscv_vle32_v_f32m8(src + k, vector_length), vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_f64_t *norms = (nk_f64_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_f32_t const *src = (nk_f32_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_f32_rvv_(src, depth, sizeof(nk_f32_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_rvv(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                        nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                        nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_padded = nk_dots_pack_layout_b32_rvv_(b_packed, columns, depth, columns_begin, columns_end);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * depth_padded);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_byte_t const *source = (nk_byte_t const *)(b + column);
        nk_f32_t *row = packed + column * depth_padded;
        for (nk_size_t depth_index = 0, vector_length; depth_index < depth; depth_index += vector_length) {
            vector_length = __riscv_vsetvl_e32m8(depth - depth_index);
            __riscv_vse32_v_f32m8(row + depth_index,
                                  __riscv_vlse32_v_f32m8((nk_f32_t const *)(source + depth_index * b_stride),
                                                         (nk_ssize_t)b_stride, vector_length),
                                  vector_length);
        }
        norms[column] = nk_dots_reduce_sumsq_f32_rvv_(row, depth, sizeof(nk_f32_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_f32_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_f32_rvv(nk_f32_t const *a, void const *b_packed, nk_f64_t *c, nk_size_t rows,
                                               nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                               nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f32_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_f32_rvv(nk_size_t vector_count, nk_size_t depth,
                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                            nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_f32_rvv(nk_f32_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                  nk_size_t stride, nk_f64_t *result, nk_size_t result_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_f32_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion F32 Floats

#pragma region F64 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_f64_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F64) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m4();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_f64_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_f64_t) +
            column_count * sizeof(nk_f64_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_f64_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_f64_rvv(nk_f64_t const *b, nk_size_t column_count, nk_size_t depth,
                                             nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                             nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m4();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_f64_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;

    nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;
    if (columns_begin == 0) {
        __riscv_vse8_v_u8m4((nk_u8_t *)header, __riscv_vmv_v_x_u8m4(0, sizeof(*header)), sizeof(*header));
        header->tensor_scale = 1;
        header->column_count = (nk_u32_t)column_count;
        header->depth_dimensions = (nk_u32_t)depth;
        header->depth_padded_values = (nk_u32_t)depth_padded;
        header->capability = nk_cap_rvv_k;
    }

    nk_f64_t *packed = (nk_f64_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;
    {
        nk_u8_t *zero_ptr = (nk_u8_t *)(packed + columns_begin * depth_padded);
        nk_size_t total_bytes = (columns_end - columns_begin) * depth_padded * sizeof(nk_f64_t);
        for (nk_size_t i = 0; i < total_bytes;) {
            nk_size_t vector_length = __riscv_vsetvl_e8m8(total_bytes - i);
            __riscv_vse8_v_u8m8(zero_ptr + i, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
            i += vector_length;
        }
    }

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_f64_t const *src = (nk_f64_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_f64_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e64m8(depth - k);
            __riscv_vse64_v_f64m8(dst + k, __riscv_vle64_v_f64m8(src + k, vector_length), vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_f64_t *norms = (nk_f64_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_f64_t const *src = (nk_f64_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_f64_rvv_(src, depth, sizeof(nk_f64_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_f64_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_f64_rvv(nk_f64_t const *a, void const *b_packed, nk_f64_t *c, nk_size_t rows,
                                               nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                               nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f64_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_f64_rvv(nk_size_t vector_count, nk_size_t depth,
                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                            nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_f64_rvv(nk_f64_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                  nk_size_t stride, nk_f64_t *result, nk_size_t result_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_f64_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion F64 Floats

#pragma region E2M3 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_e2m3_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E2M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e8m1();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_i8_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_i8_t) +
            column_count * sizeof(nk_f32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e2m3_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e2m3_rvv(nk_e2m3_t const *b, nk_size_t column_count, nk_size_t depth,
                                              nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                              nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e8m1();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_i8_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;

    nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;
    if (columns_begin == 0) {
        __riscv_vse8_v_u8m4((nk_u8_t *)header, __riscv_vmv_v_x_u8m4(0, sizeof(*header)), sizeof(*header));
        header->tensor_scale = 1;
        header->column_count = (nk_u32_t)column_count;
        header->depth_dimensions = (nk_u32_t)depth;
        header->depth_padded_values = (nk_u32_t)depth_padded;
        header->capability = nk_cap_rvv_k;
    }

    nk_i8_t *packed = (nk_i8_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;
    {
        nk_u8_t *zero_ptr = (nk_u8_t *)(packed + columns_begin * depth_padded);
        nk_size_t total_bytes = (columns_end - columns_begin) * depth_padded * sizeof(nk_i8_t);
        for (nk_size_t i = 0; i < total_bytes;) {
            nk_size_t vector_length = __riscv_vsetvl_e8m8(total_bytes - i);
            __riscv_vse8_v_u8m8(zero_ptr + i, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
            i += vector_length;
        }
    }

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u8_t const *src = (nk_u8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_i8_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e8m4(depth - k);
            vuint8m4_t raw_u8m4 = __riscv_vle8_v_u8m4(src + k, vector_length);
            vuint8m4_t magnitude_u8m4 = __riscv_vand_vx_u8m4(raw_u8m4, 0x1F, vector_length);
            vint8m4_t value_i8m4 = __riscv_vreinterpret_v_u8m4_i8m4(
                __riscv_vluxei8_v_u8m4(nk_e2m3_magnitude_lut_rvv_, magnitude_u8m4, vector_length));
            vbool2_t negative_b2 = __riscv_vmsne_vx_u8m4_b2(__riscv_vand_vx_u8m4(raw_u8m4, 0x20, vector_length), 0,
                                                            vector_length);
            value_i8m4 = __riscv_vneg_v_i8m4_mu(negative_b2, value_i8m4, value_i8m4, vector_length);
            __riscv_vse8_v_i8m4(dst + k, value_i8m4, vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_f32_t *norms = (nk_f32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_e2m3_t const *src = (nk_e2m3_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_e2m3_rvv_(src, depth, sizeof(nk_e2m3_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e2m3_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e2m3_rvv(nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e2m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e2m3_rvv(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e2m3_rvv(nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_e2m3_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    return nk_success_k;
}

#pragma endregion E2M3 Floats

#pragma region E2M1 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_e2m1_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E2M1) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e8m1();
    nk_size_t half_padded = nk_size_round_up_to_multiple_(depth / NUMKONG_NIBBLES_PER_BYTE, max_vector_length);
    nk_size_t stride = 2 * half_padded * sizeof(nk_i8_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) half_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * 2 * half_padded * sizeof(nk_i8_t) +
            column_count * sizeof(nk_f32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e2m1_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e2m1_rvv(nk_e2m1x2_t const *b, nk_size_t column_count, nk_size_t depth,
                                              nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                              nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e8m1();
    nk_size_t half_padded = nk_size_round_up_to_multiple_(depth / NUMKONG_NIBBLES_PER_BYTE, max_vector_length);
    nk_size_t stride = 2 * half_padded * sizeof(nk_i8_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) half_padded += max_vector_length;
    nk_size_t const depth_padded = 2 * half_padded;

    nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;
    if (columns_begin == 0) {
        __riscv_vse8_v_u8m4((nk_u8_t *)header, __riscv_vmv_v_x_u8m4(0, sizeof(*header)), sizeof(*header));
        header->tensor_scale = 1;
        header->column_count = (nk_u32_t)column_count;
        header->depth_dimensions = (nk_u32_t)depth;
        header->depth_padded_values = (nk_u32_t)depth_padded;
        header->capability = nk_cap_rvv_k;
    }

    nk_i8_t *packed = (nk_i8_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;
    {
        nk_u8_t *zero_ptr = (nk_u8_t *)(packed + columns_begin * depth_padded);
        nk_size_t total_bytes = (columns_end - columns_begin) * depth_padded * sizeof(nk_i8_t);
        for (nk_size_t i = 0; i < total_bytes;) {
            nk_size_t vector_length = __riscv_vsetvl_e8m8(total_bytes - i);
            __riscv_vse8_v_u8m8(zero_ptr + i, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
            i += vector_length;
        }
    }

    nk_size_t const depth_bytes = depth / NUMKONG_NIBBLES_PER_BYTE;
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u8_t const *src = (nk_u8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_i8_t *high_values = packed + column * depth_padded;
        nk_i8_t *low_values = high_values + half_padded;
        for (nk_size_t k = 0, vector_length; k < depth_bytes; k += vector_length) {
            vector_length = __riscv_vsetvl_e8m4(depth_bytes - k);
            vuint8m4_t raw_u8m4 = __riscv_vle8_v_u8m4(src + k, vector_length);
            vuint8m4_t high_u8m4 = __riscv_vsrl_vx_u8m4(raw_u8m4, 4, vector_length);
            vuint8m4_t low_u8m4 = __riscv_vand_vx_u8m4(raw_u8m4, 0x0F, vector_length);
            __riscv_vse8_v_i8m4(high_values + k,
                                __riscv_vluxei8_v_i8m4(nk_e2m1_doubled_lut_rvv_, high_u8m4, vector_length),
                                vector_length);
            __riscv_vse8_v_i8m4(low_values + k,
                                __riscv_vluxei8_v_i8m4(nk_e2m1_doubled_lut_rvv_, low_u8m4, vector_length),
                                vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_f32_t *norms = (nk_f32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_e2m1x2_t const *src = (nk_e2m1x2_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_e2m1_rvv_(src, depth, sizeof(nk_e2m1x2_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e2m1_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e2m1_rvv(nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e2m1_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e2m1_rvv(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e2m1_rvv(nk_e2m1x2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_e2m1_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    return nk_success_k;
}

#pragma endregion E2M1 Floats

/*  NVFP4 packs keep B's raw codes and raw scale bytes, one block per 16 dimensions, copied by
 *  vector-length-controlled loads and stores of 16 bytes */
#pragma region Block Scaled Floats

#if NUMKONG_DTYPE_NVFP4

nk_define_cross_pack_size_(dots, nvfp4, rvv, e2m1x2, e2m1x2, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, nvfp4, rvv)
nk_define_cross_pack_(dots, nvfp4, rvv, e2m1x2, e2m1x2, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m1_rvv_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*scale_bytes=*/1)

NUMKONG_API nk_status_t nk_dots_packed_workspace_nvfp4_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_nvfp4_rvv(nk_nvfp4_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                 nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                 nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_status_t const packed_status = nk_cross_packed_validate_(header, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_tile_nvfp4_rvv_(a, b_packed, a_stride, depth, 0, rows, 0, columns, c, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_nvfp4_rvv(nk_size_t vector_count, nk_size_t depth,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_nvfp4_rvv(nk_nvfp4_cref_t const *vectors, nk_size_t vector_count,
                                                    nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                    nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end,
                                                    void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const blocks = depth / 16, scales_stride = stride / 8;
    nk_u8_t const *codes = (nk_u8_t const *)vectors->elements, *scales = (nk_u8_t const *)vectors->scales;
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row = rows_begin; row < rows_end; ++row) {
        nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, row * result_stride);
        for (nk_size_t column = row; column < vector_count; ++column)
            result_row[column] = nk_f32_tensor_scaled_serial_(
                nk_dot_nvfp4_blocks_rvv_(codes + row * stride, scales + row * scales_stride, codes + column * stride,
                                         scales + column * scales_stride, blocks),
                vectors->tensor_scale, vectors->tensor_scale);
    }
    return nk_success_k;
}
#endif

/*  MX packs hold one value per element in element order, FP4 doubled and E2M3 times eight in signed
 *  bytes, E3M2 times sixteen in signed halfwords and FP8 as BF16, with one rebased scale byte per
 *  block. Operands point at one block of a pack or panel with its staged scale, and updates sum the
 *  block exactly in integers or in F32 and flush it once with the scale product. */

/*  Finishers of four relative sums, as on Haswell: lane i's dot is values[i] · mantissa ·
 *  2^(row_exponent + column_exponents[i]), and its squared norms are row_norm · 4^row_exponent and
 *  column_norms[i] · 4^column_exponents[i]. */

/*  Elements of MX pack rows, exactly, for the exact paths. */

/*  MX GEMMs: one rebased scale byte per block, staged per call, block partials exact in integers
 *  or summed in F32, one flush per block, one row per register tile */
#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_size_(dots, mxfp4, rvv, e2m1x2, u16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp4, rvv)
nk_define_cross_pack_(dots, mxfp4, rvv, e2m1x2, u16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m1_rvv_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp4, rvv, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp4, rvv, u16, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_size_(dots, mxfp6e2m3, rvv, e2m3, i8, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp6e2m3, rvv)
nk_define_cross_pack_(dots, mxfp6e2m3, rvv, e2m3, i8, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m3_rvv_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp6e2m3, rvv, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp6e2m3, rvv, i8, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_size_(dots, mxfp6e3m2, rvv, e3m2, i16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp6e3m2, rvv)
nk_define_cross_pack_(dots, mxfp6e3m2, rvv, e3m2, i16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e3m2_rvv_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp6e3m2, rvv, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp6e3m2, rvv, i16, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_size_(dots, mxfp8e4m3, rvv, e4m3, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp8e4m3, rvv)
nk_define_cross_pack_(dots, mxfp8e4m3, rvv, e4m3, bf16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e4m3_rvv_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp8e4m3, rvv, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp8e4m3, rvv, bf16, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_size_(dots, mxfp8e5m2, rvv, e5m2, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp8e5m2, rvv)
nk_define_cross_pack_(dots, mxfp8e5m2, rvv, e5m2, bf16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e5m2_rvv_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp8e5m2, rvv, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp8e5m2, rvv, bf16, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#pragma endregion Block Scaled Floats

#pragma region E3M2 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_e3m2_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E3M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e16m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_i16_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_i16_t) +
            column_count * sizeof(nk_f32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e3m2_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e3m2_rvv(nk_e3m2_t const *b, nk_size_t column_count, nk_size_t depth,
                                              nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                              nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e16m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_i16_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;

    nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;
    if (columns_begin == 0) {
        __riscv_vse8_v_u8m4((nk_u8_t *)header, __riscv_vmv_v_x_u8m4(0, sizeof(*header)), sizeof(*header));
        header->tensor_scale = 1;
        header->column_count = (nk_u32_t)column_count;
        header->depth_dimensions = (nk_u32_t)depth;
        header->depth_padded_values = (nk_u32_t)depth_padded;
        header->capability = nk_cap_rvv_k;
    }

    nk_i16_t *packed = (nk_i16_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;
    {
        nk_u8_t *zero_ptr = (nk_u8_t *)(packed + columns_begin * depth_padded);
        nk_size_t total_bytes = (columns_end - columns_begin) * depth_padded * sizeof(nk_i16_t);
        for (nk_size_t i = 0; i < total_bytes;) {
            nk_size_t vector_length = __riscv_vsetvl_e8m8(total_bytes - i);
            __riscv_vse8_v_u8m8(zero_ptr + i, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
            i += vector_length;
        }
    }

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u8_t const *src = (nk_u8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_i16_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e16m4(depth - k);
            vuint8m2_t raw_u8m2 = __riscv_vle8_v_u8m2(src + k, vector_length);
            vuint16m4_t offset_u16m4 = __riscv_vsll_vx_u16m4(
                __riscv_vzext_vf2_u16m4(__riscv_vand_vx_u8m2(raw_u8m2, 0x1F, vector_length), vector_length), 1,
                vector_length);
            vint16m4_t value_i16m4 = __riscv_vreinterpret_v_u16m4_i16m4(
                __riscv_vluxei16_v_u16m4(nk_e3m2_magnitude_lut_rvv_, offset_u16m4, vector_length));
            vbool4_t negative_b4 = __riscv_vmsne_vx_u8m2_b4(__riscv_vand_vx_u8m2(raw_u8m2, 0x20, vector_length), 0,
                                                            vector_length);
            value_i16m4 = __riscv_vneg_v_i16m4_mu(negative_b4, value_i16m4, value_i16m4, vector_length);
            __riscv_vse16_v_i16m4(dst + k, value_i16m4, vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_f32_t *norms = (nk_f32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_e3m2_t const *src = (nk_e3m2_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_e3m2_rvv_(src, depth, sizeof(nk_e3m2_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e3m2_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e3m2_rvv(nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e3m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e3m2_rvv(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e3m2_rvv(nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_e3m2_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    return nk_success_k;
}

#pragma endregion E3M2 Floats

#pragma region BF16 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_bf16_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    // Break power-of-2 strides for cache associativity
    nk_size_t stride = depth_padded * sizeof(nk_f32_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_f32_t) +
            column_count * sizeof(nk_f32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_bf16_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_bf16_rvv(nk_bf16_t const *b, nk_size_t column_count, nk_size_t depth,
                                              nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                              nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_padded = nk_dots_pack_layout_b32_rvv_(b_packed, column_count, depth, columns_begin,
                                                                columns_end);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u16_t const *src = (nk_u16_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_f32_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e16m1(depth - k);
            vuint16m1_t raw_u16m1 = __riscv_vle16_v_u16m1(src + k, vector_length);
            __riscv_vse32_v_f32m2(dst + k, nk_bf16m1_to_f32m2_rvv_(raw_u16m1, vector_length), vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_f32_t *norms = (nk_f32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_bf16_t const *src = (nk_bf16_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_bf16_rvv_(src, depth, sizeof(nk_bf16_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_rvv(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                         nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_padded = nk_dots_pack_layout_b32_rvv_(b_packed, columns, depth, columns_begin, columns_end);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * depth_padded);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_byte_t const *source = (nk_byte_t const *)(b + column);
        nk_f32_t *row = packed + column * depth_padded;
        for (nk_size_t depth_index = 0, vector_length; depth_index < depth; depth_index += vector_length) {
            vector_length = __riscv_vsetvl_e16m1(depth - depth_index);
            vuint16m1_t raw_u16m1 = __riscv_vlse16_v_u16m1((nk_u16_t const *)(source + depth_index * b_stride),
                                                           (nk_ssize_t)b_stride, vector_length);
            __riscv_vse32_v_f32m2(row + depth_index, nk_bf16m1_to_f32m2_rvv_(raw_u16m1, vector_length), vector_length);
        }
        nk_f32_t sum, sumsq;
        nk_reduce_moments_strided_bf16_rvv_((nk_bf16_t const *)source, depth, b_stride, &sum, &sumsq);
        nk_reduce_moments_rescan_bf16_serial_((nk_bf16_t const *)source, depth, b_stride, &sum, &sumsq);
        norms[column] = sumsq;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_bf16_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_bf16_rvv(nk_bf16_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_bf16_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_bf16_rvv(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_bf16_rvv(nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_bf16_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    return nk_success_k;
}

#pragma endregion BF16 Floats

#pragma region F16 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_f16_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    // Break power-of-2 strides for cache associativity
    nk_size_t stride = depth_padded * sizeof(nk_f32_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_f32_t) +
            column_count * sizeof(nk_f32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_f16_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_f16_rvv(nk_f16_t const *b, nk_size_t column_count, nk_size_t depth,
                                             nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                             nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_padded = nk_dots_pack_layout_b32_rvv_(b_packed, column_count, depth, columns_begin,
                                                                columns_end);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u16_t const *src = (nk_u16_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_f32_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e16m1(depth - k);
            vuint16m1_t raw_u16m1 = __riscv_vle16_v_u16m1(src + k, vector_length);
            __riscv_vse32_v_f32m2(dst + k, nk_f16m1_to_f32m2_rvv_(raw_u16m1, vector_length), vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_f32_t *norms = (nk_f32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_f16_t const *src = (nk_f16_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_f16_rvv_(src, depth, sizeof(nk_f16_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_rvv(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                        nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                        nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_padded = nk_dots_pack_layout_b32_rvv_(b_packed, columns, depth, columns_begin, columns_end);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * depth_padded);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_byte_t const *source = (nk_byte_t const *)(b + column);
        nk_f32_t *row = packed + column * depth_padded;
        for (nk_size_t depth_index = 0, vector_length; depth_index < depth; depth_index += vector_length) {
            vector_length = __riscv_vsetvl_e16m1(depth - depth_index);
            vuint16m1_t raw_u16m1 = __riscv_vlse16_v_u16m1((nk_u16_t const *)(source + depth_index * b_stride),
                                                           (nk_ssize_t)b_stride, vector_length);
            __riscv_vse32_v_f32m2(row + depth_index, nk_f16m1_to_f32m2_rvv_(raw_u16m1, vector_length), vector_length);
        }
        nk_f32_t sum, sumsq;
        nk_reduce_moments_strided_f16_rvv_((nk_f16_t const *)source, depth, b_stride, &sum, &sumsq);
        norms[column] = sumsq;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_f16_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_f16_rvv(nk_f16_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                               nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                               nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f16_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_f16_rvv(nk_size_t vector_count, nk_size_t depth,
                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                            nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_f16_rvv(nk_f16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                  nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_f16_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion F16 Floats

#pragma region I8 Integers

NUMKONG_API nk_status_t nk_dots_pack_size_i8_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_I8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e8m1();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    // Break power-of-2 strides for cache associativity
    nk_size_t stride = depth_padded * sizeof(nk_i8_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_i8_t) +
            column_count * sizeof(nk_u32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_i8_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_i8_rvv(nk_i8_t const *b, nk_size_t column_count, nk_size_t depth,
                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e8m1();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_i8_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;

    nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;
    if (columns_begin == 0) {
        __riscv_vse8_v_u8m4((nk_u8_t *)header, __riscv_vmv_v_x_u8m4(0, sizeof(*header)), sizeof(*header));
        header->tensor_scale = 1;
        header->column_count = (nk_u32_t)column_count;
        header->depth_dimensions = (nk_u32_t)depth;
        header->depth_padded_values = (nk_u32_t)depth_padded;
        header->capability = nk_cap_rvv_k;
    }

    nk_i8_t *packed = (nk_i8_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;
    {
        nk_u8_t *zero_ptr = (nk_u8_t *)(packed + columns_begin * depth_padded);
        nk_size_t total_bytes = (columns_end - columns_begin) * depth_padded * sizeof(nk_i8_t);
        for (nk_size_t i = 0; i < total_bytes;) {
            nk_size_t vector_length = __riscv_vsetvl_e8m8(total_bytes - i);
            __riscv_vse8_v_u8m8(zero_ptr + i, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
            i += vector_length;
        }
    }

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u8_t const *src = (nk_u8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_u8_t *dst = (nk_u8_t *)(packed + column * depth_padded);
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e8m8(depth - k);
            __riscv_vse8_v_u8m8(dst + k, __riscv_vle8_v_u8m8(src + k, vector_length), vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_u32_t *norms = (nk_u32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_i8_t const *src = (nk_i8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_i8_rvv_(src, depth, sizeof(nk_i8_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_i8_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_i8_rvv(nk_i8_t const *a, void const *b_packed, nk_i32_t *c, nk_size_t rows,
                                              nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                              nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_i8_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_i8_rvv(nk_size_t vector_count, nk_size_t depth,
                                                           nk_size_t rows_begin, nk_size_t rows_end,
                                                           nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_i8_rvv(nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                 nk_size_t stride, nk_i32_t *result, nk_size_t result_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                 nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_i8_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion I8 Integers

#pragma region U8 Integers

NUMKONG_API nk_status_t nk_dots_pack_size_u8_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_U8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e8m1();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    // Break power-of-2 strides for cache associativity
    nk_size_t stride = depth_padded * sizeof(nk_u8_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_u8_t) +
            column_count * sizeof(nk_u32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_u8_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_u8_rvv(nk_u8_t const *b, nk_size_t column_count, nk_size_t depth,
                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e8m1();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_u8_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;

    nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;
    if (columns_begin == 0) {
        __riscv_vse8_v_u8m4((nk_u8_t *)header, __riscv_vmv_v_x_u8m4(0, sizeof(*header)), sizeof(*header));
        header->tensor_scale = 1;
        header->column_count = (nk_u32_t)column_count;
        header->depth_dimensions = (nk_u32_t)depth;
        header->depth_padded_values = (nk_u32_t)depth_padded;
        header->capability = nk_cap_rvv_k;
    }

    nk_u8_t *packed = (nk_u8_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;
    {
        nk_u8_t *zero_ptr = (nk_u8_t *)(packed + columns_begin * depth_padded);
        nk_size_t total_bytes = (columns_end - columns_begin) * depth_padded * sizeof(nk_u8_t);
        for (nk_size_t i = 0; i < total_bytes;) {
            nk_size_t vector_length = __riscv_vsetvl_e8m8(total_bytes - i);
            __riscv_vse8_v_u8m8(zero_ptr + i, __riscv_vmv_v_x_u8m8(0, vector_length), vector_length);
            i += vector_length;
        }
    }

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u8_t const *src = (nk_u8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_u8_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e8m8(depth - k);
            __riscv_vse8_v_u8m8(dst + k, __riscv_vle8_v_u8m8(src + k, vector_length), vector_length);
        }
    }

    // Append per-column norms after packed data
    nk_u32_t *norms = (nk_u32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u8_t const *src = (nk_u8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_u8_rvv_(src, depth, sizeof(nk_u8_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_u8_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_u8_rvv(nk_u8_t const *a, void const *b_packed, nk_u32_t *c, nk_size_t rows,
                                              nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                              nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_u8_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_u8_rvv(nk_size_t vector_count, nk_size_t depth,
                                                           nk_size_t rows_begin, nk_size_t rows_end,
                                                           nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_u8_rvv(nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                 nk_size_t stride, nk_u32_t *result, nk_size_t result_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                 nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_u8_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion U8 Integers

#pragma region E4M3 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_e4m3_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_bf16_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_bf16_t) +
            column_count * sizeof(nk_f32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e4m3_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e4m3_rvv(nk_e4m3_t const *b, nk_size_t column_count, nk_size_t depth,
                                              nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                              nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_padded = nk_dots_pack_layout_b16_rvv_(b_packed, column_count, depth, columns_begin,
                                                                columns_end);
    nk_u16_t *packed = (nk_u16_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u8_t const *src = (nk_u8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_u16_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(depth - k);
            vuint8m1_t raw_u8m1 = __riscv_vle8_v_u8m1(src + k, vector_length);
            __riscv_vse16_v_u16m2(dst + k, nk_e4m3m1_to_bf16m2_rvv_(raw_u8m1, vector_length), vector_length);
        }
    }

    // Append per-column norms after packed data, 4-byte aligned as rows span whole F32 vectors
    nk_f32_t *norms = (nk_f32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_e4m3_t const *src = (nk_e4m3_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_e4m3_rvv_(src, depth, sizeof(nk_e4m3_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e4m3_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e4m3_rvv(nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e4m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e4m3_rvv(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e4m3_rvv(nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_e4m3_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    return nk_success_k;
}

#pragma endregion E4M3 Floats

#pragma region E5M2 Floats

NUMKONG_API nk_status_t nk_dots_pack_size_e5m2_rvv(nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E5M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    nk_size_t depth_padded = nk_size_round_up_to_multiple_(depth, max_vector_length);
    nk_size_t stride = depth_padded * sizeof(nk_bf16_t);
    if (stride > 0 && (stride & (stride - 1)) == 0) depth_padded += max_vector_length;
    bytes = sizeof(nk_cross_packed_buffer_header_t) + column_count * depth_padded * sizeof(nk_bf16_t) +
            column_count * sizeof(nk_f32_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k); // per-column norms
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e5m2_rvv(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_cross_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e5m2_rvv(nk_e5m2_t const *b, nk_size_t column_count, nk_size_t depth,
                                              nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                              nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_padded = nk_dots_pack_layout_b16_rvv_(b_packed, column_count, depth, columns_begin,
                                                                columns_end);
    nk_u16_t *packed = (nk_u16_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_size_t total = column_count * depth_padded;

    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_u8_t const *src = (nk_u8_t const *)nk_advance_bytes_const_(b, column * b_stride);
        nk_u16_t *dst = packed + column * depth_padded;
        for (nk_size_t k = 0, vector_length; k < depth; k += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(depth - k);
            vuint8m1_t raw_u8m1 = __riscv_vle8_v_u8m1(src + k, vector_length);
            __riscv_vse16_v_u16m2(dst + k, nk_e5m2m1_to_bf16m2_rvv_(raw_u8m1, vector_length), vector_length);
        }
    }

    // Append per-column norms after packed data, 4-byte aligned as rows span whole F32 vectors
    nk_f32_t *norms = (nk_f32_t *)(packed + total);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_e5m2_t const *src = (nk_e5m2_t const *)nk_advance_bytes_const_(b, column * b_stride);
        norms[column] = nk_dots_reduce_sumsq_e5m2_rvv_(src, depth, sizeof(nk_e5m2_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e5m2_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e5m2_rvv(nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e5m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e5m2_rvv(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e5m2_rvv(nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_symmetric_upper_e5m2_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    return nk_success_k;
}

#pragma endregion E5M2 Floats
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_RVV

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVV_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_DOTS_RVV_H
