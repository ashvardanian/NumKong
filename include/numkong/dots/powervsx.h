/**
 *  @file include/numkong/dots/powervsx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated Batched Dot Products for Power ISA VSX.
 *
 *  @sa c/numkong/dots.h
 *
 *  @section powervsx_dots_instructions Key Power9 VSX GEMM Instructions
 *
 *  @verbatim
 *  Intrinsic      Instruction            P9
 *  vec_madd       xvmaddXsp/dp           6cy @ 2p    fused multiply-add
 *  vec_mul        xvmulXsp/dp            6cy @ 2p
 *  vec_add        xvaddXsp/dp            6cy @ 2p
 *  vec_doublee    xvcvspdp               6cy @ 1p    f32 even lanes → f64
 *  vec_xl         lxv                    5cy @ 1p    aligned vector load
 *  vec_xl_len     lxvll                  6cy @ 1p    partial vector load
 *  @endverbatim
 *
 *  GEMM kernels use tiled dot products with 4-way parallel accumulation to hide FMA latency.
 *  Type-specific tile sizes: f32 uses depth_simd_dimensions=4, f64 uses depth_simd_dimensions=2,
 *  bf16/f16 use depth_simd_dimensions=8, u1 uses depth_simd_dimensions=128.
 */
#ifndef NUMKONG_DOTS_POWERVSX_H
#define NUMKONG_DOTS_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/cast/powervsx.h" // `nk_load_b128_powervsx_`, `nk_partial_load_b32x4_powervsx_`
#include "numkong/dot/powervsx.h"
#include "numkong/dots/serial.h"

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_POWERVSX // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

/** Transposes the 8 × 8 block of 16-bit values in @p rows_u16x8 in place. */
NUMKONG_INLINE void nk_dots_transpose_b16x8x8_powervsx_(nk_vu16x8_t *rows_u16x8) {
    nk_vu32x4_t low_pairs_u32x4[4], high_pairs_u32x4[4];
    nk_vu64x2_t quads_u64x2[2][4];
    for (nk_size_t pair = 0; pair != 4; ++pair) {
        low_pairs_u32x4[pair] = (nk_vu32x4_t)vec_mergeh(rows_u16x8[2 * pair], rows_u16x8[2 * pair + 1]);
        high_pairs_u32x4[pair] = (nk_vu32x4_t)vec_mergel(rows_u16x8[2 * pair], rows_u16x8[2 * pair + 1]);
    }
    for (nk_size_t half = 0; half != 2; ++half) {
        quads_u64x2[half][0] = (nk_vu64x2_t)vec_mergeh(low_pairs_u32x4[2 * half], low_pairs_u32x4[2 * half + 1]);
        quads_u64x2[half][1] = (nk_vu64x2_t)vec_mergel(low_pairs_u32x4[2 * half], low_pairs_u32x4[2 * half + 1]);
        quads_u64x2[half][2] = (nk_vu64x2_t)vec_mergeh(high_pairs_u32x4[2 * half], high_pairs_u32x4[2 * half + 1]);
        quads_u64x2[half][3] = (nk_vu64x2_t)vec_mergel(high_pairs_u32x4[2 * half], high_pairs_u32x4[2 * half + 1]);
    }
    for (nk_size_t quad = 0; quad != 4; ++quad) {
        rows_u16x8[2 * quad] = (nk_vu16x8_t)vec_mergeh(quads_u64x2[0][quad], quads_u64x2[1][quad]);
        rows_u16x8[2 * quad + 1] = (nk_vu16x8_t)vec_mergel(quads_u64x2[0][quad], quads_u64x2[1][quad]);
    }
}

/** Transposes the 4 × 4 block of 32-bit values in @p rows_u32x4 in place. */
NUMKONG_INLINE void nk_dots_transpose_b32x4x4_powervsx_(nk_vu32x4_t *rows_u32x4) {
    nk_vu64x2_t const low_first_u64x2 = (nk_vu64x2_t)vec_mergeh(rows_u32x4[0], rows_u32x4[1]);
    nk_vu64x2_t const high_first_u64x2 = (nk_vu64x2_t)vec_mergel(rows_u32x4[0], rows_u32x4[1]);
    nk_vu64x2_t const low_second_u64x2 = (nk_vu64x2_t)vec_mergeh(rows_u32x4[2], rows_u32x4[3]);
    nk_vu64x2_t const high_second_u64x2 = (nk_vu64x2_t)vec_mergel(rows_u32x4[2], rows_u32x4[3]);
    rows_u32x4[0] = (nk_vu32x4_t)vec_mergeh(low_first_u64x2, low_second_u64x2);
    rows_u32x4[1] = (nk_vu32x4_t)vec_mergel(low_first_u64x2, low_second_u64x2);
    rows_u32x4[2] = (nk_vu32x4_t)vec_mergeh(high_first_u64x2, high_second_u64x2);
    rows_u32x4[3] = (nk_vu32x4_t)vec_mergel(high_first_u64x2, high_second_u64x2);
}

/** Writes columns @p columns_begin to @p columns_end of a matrix of @p depth rows of 16-bit values
 *  as rows of @p values_stride values each, zero past @p depth, through 8 × 8 transposes over
 *  @c lxvl and @c stxvl. */
NUMKONG_INLINE void nk_dots_transpose_rows_b16_powervsx_(nk_u16_t const *source, nk_size_t source_stride,
                                                         nk_size_t columns_begin, nk_size_t columns_end,
                                                         nk_size_t depth, nk_u16_t *rows, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 8) {
        nk_size_t const block_columns = columns_end - column < 8 ? columns_end - column : 8;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 8) {
            nk_size_t const block_depth = depth - depth_first < 8 ? depth - depth_first : 8;
            nk_vu16x8_t block_u16x8[8];
            for (nk_size_t offset = 0; offset != 8; ++offset)
                block_u16x8[offset] = (nk_vu16x8_t)vec_xl_len(
                    (nk_byte_t *)source + (depth_first + (offset < block_depth ? offset : 0)) * source_stride +
                        column * sizeof(nk_u16_t),
                    offset < block_depth ? block_columns * sizeof(nk_u16_t) : 0);
            nk_dots_transpose_b16x8x8_powervsx_(block_u16x8);
            for (nk_size_t offset = 0; offset != block_columns; ++offset) {
                nk_b128_vec_t column_vec;
                column_vec.vu16x8 = block_u16x8[offset];
                nk_partial_store_b16x8_powervsx_(
                    &column_vec, rows + (column - columns_begin + offset) * values_stride + depth_first, block_depth);
            }
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

/** Writes columns of 32-bit values as @c nk_dots_transpose_rows_b16_powervsx_ writes 16-bit ones,
 *  through 4 × 4 transposes. */
NUMKONG_INLINE void nk_dots_transpose_rows_b32_powervsx_(nk_u32_t const *source, nk_size_t source_stride,
                                                         nk_size_t columns_begin, nk_size_t columns_end,
                                                         nk_size_t depth, nk_u32_t *rows, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 4) {
        nk_size_t const block_columns = columns_end - column < 4 ? columns_end - column : 4;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 4) {
            nk_size_t const block_depth = depth - depth_first < 4 ? depth - depth_first : 4;
            nk_vu32x4_t block_u32x4[4];
            for (nk_size_t offset = 0; offset != 4; ++offset)
                block_u32x4[offset] = (nk_vu32x4_t)vec_xl_len(
                    (nk_byte_t *)source + (depth_first + (offset < block_depth ? offset : 0)) * source_stride +
                        column * sizeof(nk_u32_t),
                    offset < block_depth ? block_columns * sizeof(nk_u32_t) : 0);
            nk_dots_transpose_b32x4x4_powervsx_(block_u32x4);
            for (nk_size_t offset = 0; offset != block_columns; ++offset) {
                nk_b128_vec_t column_vec;
                column_vec.vu32x4 = block_u32x4[offset];
                nk_partial_store_b32x4_powervsx_(
                    &column_vec, rows + (column - columns_begin + offset) * values_stride + depth_first, block_depth);
            }
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F32
/* F32 GEMM: depth_simd_dimensions=4 (4 f32s = 16 bytes = VSX register width, f64 accumulation) */
nk_define_cross_pack_size_(dots, f32, powervsx, f32, f32, /*norm_value_type=*/f64, /*depth_simd_dimensions=*/2,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f32, powervsx)
nk_define_cross_pack_(dots, f32, powervsx, f32, f32, nk_b128_vec_t, nk_load_b128_powervsx_,
                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_, nk_partial_store_b32x4_powervsx_,
                      /*simd_width=*/4, /*norm_value_type=*/f64, nk_dots_reduce_sumsq_f32_serial_,
                      /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f32, powervsx, f32, f64, nk_b64_vec_t, nk_dot_f32x2_state_powervsx_t, nk_b256_vec_t,
                           nk_dot_f32x2_init_powervsx, nk_load_b64_powervsx_, nk_partial_load_b32x2_powervsx_,
                           nk_dot_f32x2_update_powervsx, nk_dot_f32x2_finalize_powervsx, nk_store_b256_powervsx_,
                           nk_partial_store_b64x4_powervsx_,
                           /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f32, powervsx, f32, f32, f64, nk_b64_vec_t, nk_dot_f32x2_state_powervsx_t, nk_b256_vec_t,
                        nk_dot_f32x2_init_powervsx, nk_load_b64_powervsx_, nk_partial_load_b32x2_powervsx_,
                        nk_load_b64_powervsx_, nk_partial_load_b32x2_powervsx_, nk_dot_f32x2_update_powervsx,
                        nk_dot_f32x2_finalize_powervsx, nk_store_b256_powervsx_, nk_partial_store_b64x4_powervsx_,
                        /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_powervsx(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                             nk_size_t b_stride, void *b_packed,
                                                             nk_size_t columns_begin, nk_size_t columns_end,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_powervsx_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/2, sizeof(nk_f32_t),
                                                                 columns_begin);
    nk_f32_t *packed = (nk_f32_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b32_powervsx_((nk_u32_t const *)b, b_stride, columns_begin, columns_end, depth,
                                         (nk_u32_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_reduce_sumsq_f32_serial_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_U1
/* U1 GEMM: depth_simd_dimensions=128 (128 bits = 16 bytes = VSX register width) */
nk_define_cross_pack_size_(dots, u1, powervsx, u1x8, u1x8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/128,
                           /*dimensions_per_value=*/8, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u1, powervsx)
nk_define_cross_pack_(dots, u1, powervsx, u1x8, u1x8, nk_b128_vec_t, nk_load_b128_powervsx_,
                      nk_partial_load_b8x16_powervsx_, nk_store_b128_powervsx_, nk_partial_store_b8x16_powervsx_,
                      /*simd_width=*/16, /*norm_value_type=*/u32, nk_dots_reduce_sum_u1_serial_,
                      /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u1, powervsx, u1x8, u32, nk_b128_vec_t, nk_dot_u1x128_state_powervsx_t, nk_b128_vec_t,
                           nk_dot_u1x128_init_powervsx, nk_load_b128_powervsx_, nk_partial_load_b1x128_powervsx_,
                           nk_dot_u1x128_update_powervsx, nk_dot_u1x128_finalize_powervsx, nk_store_b128_powervsx_,
                           nk_partial_store_b32x4_powervsx_,
                           /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
nk_define_cross_packed_(dots, u1, powervsx, u1x8, u1x8, u32, nk_b128_vec_t, nk_dot_u1x128_state_powervsx_t,
                        nk_b128_vec_t, nk_dot_u1x128_init_powervsx, nk_load_b128_powervsx_,
                        nk_partial_load_b1x128_powervsx_, nk_load_b128_powervsx_, nk_partial_load_b1x128_powervsx_,
                        nk_dot_u1x128_update_powervsx, nk_dot_u1x128_finalize_powervsx, nk_store_b128_powervsx_,
                        nk_partial_store_b32x4_powervsx_,
                        /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
#endif

#if NUMKONG_DTYPE_BF16
/* BF16 GEMM: depth_simd_dimensions=8 (8 bf16s = 16 bytes = VSX register width) */
nk_define_cross_pack_size_(dots, bf16, powervsx, bf16, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, bf16, powervsx)
nk_define_cross_pack_(dots, bf16, powervsx, bf16, bf16, nk_b128_vec_t, nk_load_b128_powervsx_,
                      nk_partial_load_b16x8_powervsx_, nk_store_b128_powervsx_, nk_partial_store_b16x8_powervsx_,
                      /*simd_width=*/8, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_bf16_serial_,
                      /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, bf16, powervsx, bf16, f32, nk_b128_vec_t, nk_dot_bf16x8_state_powervsx_t,
                           nk_b128_vec_t, nk_dot_bf16x8_init_powervsx, nk_load_b128_powervsx_,
                           nk_partial_load_b16x8_powervsx_, nk_dot_bf16x8_update_powervsx,
                           nk_dot_bf16x8_finalize_powervsx, nk_store_b128_powervsx_, nk_partial_store_b32x4_powervsx_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, bf16, powervsx, bf16, bf16, f32, nk_b128_vec_t, nk_dot_bf16x8_state_powervsx_t,
                        nk_b128_vec_t, nk_dot_bf16x8_init_powervsx, nk_load_b128_powervsx_,
                        nk_partial_load_b16x8_powervsx_, nk_load_b128_powervsx_, nk_partial_load_b16x8_powervsx_,
                        nk_dot_bf16x8_update_powervsx, nk_dot_bf16x8_finalize_powervsx, nk_store_b128_powervsx_,
                        nk_partial_store_b32x4_powervsx_,
                        /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_powervsx(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                              nk_size_t b_stride, void *b_packed,
                                                              nk_size_t columns_begin, nk_size_t columns_end,
                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_powervsx_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/8, sizeof(nk_bf16_t),
                                                                 columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_powervsx_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                         (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_reduce_sumsq_bf16_serial_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F16
/* F16 GEMM: depth_simd_dimensions=8 (8 f16s = 16 bytes = VSX register width) */
nk_define_cross_pack_size_(dots, f16, powervsx, f16, f16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f16, powervsx)
nk_define_cross_pack_(dots, f16, powervsx, f16, f16, nk_b128_vec_t, nk_load_b128_powervsx_,
                      nk_partial_load_b16x8_powervsx_, nk_store_b128_powervsx_, nk_partial_store_b16x8_powervsx_,
                      /*simd_width=*/8, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_f16_serial_,
                      /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f16, powervsx, f16, f32, nk_b128_vec_t, nk_dot_f16x8_state_powervsx_t, nk_b128_vec_t,
                           nk_dot_f16x8_init_powervsx, nk_load_b128_powervsx_, nk_partial_load_b16x8_powervsx_,
                           nk_dot_f16x8_update_powervsx, nk_dot_f16x8_finalize_powervsx, nk_store_b128_powervsx_,
                           nk_partial_store_b32x4_powervsx_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f16, powervsx, f16, f16, f32, nk_b128_vec_t, nk_dot_f16x8_state_powervsx_t, nk_b128_vec_t,
                        nk_dot_f16x8_init_powervsx, nk_load_b128_powervsx_, nk_partial_load_b16x8_powervsx_,
                        nk_load_b128_powervsx_, nk_partial_load_b16x8_powervsx_, nk_dot_f16x8_update_powervsx,
                        nk_dot_f16x8_finalize_powervsx, nk_store_b128_powervsx_, nk_partial_store_b32x4_powervsx_,
                        /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_powervsx(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                             nk_size_t b_stride, void *b_packed,
                                                             nk_size_t columns_begin, nk_size_t columns_end,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_powervsx_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/8, sizeof(nk_f16_t),
                                                                 columns_begin);
    nk_f16_t *packed = (nk_f16_t *)((nk_byte_t *)b_packed + sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_powervsx_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                         (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_reduce_sumsq_f16_serial_(packed + column * values_stride, depth, sizeof(nk_f16_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=16, compensated (algebraic bias, column sums precomputed) */
nk_define_cross_packed_shape_(dots, i8, powervsx)
nk_define_cross_compensated_pack_size_(dots, i8, powervsx, i8, i8,
                                       /*sum_value_type=*/i32, /*norm_value_type=*/u32,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_compensated_pack_(dots, i8, powervsx, i8, i8, nk_b128_vec_t, nk_load_b128_powervsx_,
                                  nk_partial_load_b8x16_powervsx_, nk_store_b128_powervsx_,
                                  nk_partial_store_b8x16_powervsx_, /*simd_width=*/16, /*sum_value_type=*/i32,
                                  /*norm_value_type=*/u32, nk_dots_reduce_moments_i8_serial_,
                                  /*depth_simd_dimensions=*/16,
                                  /*dimensions_per_value=*/1)
nk_define_cross_compensated_symmetric_(dots, i8, powervsx, i8, i32,
                                       /*sum_value_type=*/i32, /*norm_value_type=*/u32, nk_b128_vec_t,
                                       nk_dot_i8x16_state_powervsx_t, nk_b128_vec_t, nk_dot_i8x16_init_powervsx,
                                       nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_,
                                       nk_dot_i8x16_update_powervsx, nk_dot_i8x16_finalize_powervsx,
                                       nk_store_b128_powervsx_, nk_partial_store_b32x4_powervsx_,
                                       nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_,
                                       nk_sum_i8x16_state_powervsx_t, nk_sum_i8x16_init_powervsx,
                                       nk_sum_i8x16_update_powervsx, nk_sum_i8x16_finalize_powervsx,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_compensated_packed_(dots, i8, powervsx, i8, i8, i32,
                                    /*sum_value_type=*/i32, /*norm_value_type=*/u32, nk_b128_vec_t,
                                    nk_dot_i8x16_state_powervsx_t, nk_b128_vec_t, nk_dot_i8x16_init_powervsx,
                                    nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_, nk_load_b128_powervsx_,
                                    nk_partial_load_b8x16_powervsx_, nk_dot_i8x16_update_powervsx,
                                    nk_dot_i8x16_finalize_powervsx, nk_store_b128_powervsx_,
                                    nk_partial_store_b32x4_powervsx_, nk_load_b128_powervsx_,
                                    nk_partial_load_b32x4_powervsx_, nk_dots_reduce_sum_stub_i8_serial_,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=16 (16 u8s = 16 bytes = VSX register width) */
nk_define_cross_pack_size_(dots, u8, powervsx, u8, u8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u8, powervsx)
nk_define_cross_pack_(dots, u8, powervsx, u8, u8, nk_b128_vec_t, nk_load_b128_powervsx_,
                      nk_partial_load_b8x16_powervsx_, nk_store_b128_powervsx_, nk_partial_store_b8x16_powervsx_,
                      /*simd_width=*/16, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_u8_serial_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u8, powervsx, u8, u32, nk_b128_vec_t, nk_dot_u8x16_state_powervsx_t, nk_b128_vec_t,
                           nk_dot_u8x16_init_powervsx, nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_,
                           nk_dot_u8x16_update_powervsx, nk_dot_u8x16_finalize_powervsx, nk_store_b128_powervsx_,
                           nk_partial_store_b32x4_powervsx_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, u8, powervsx, u8, u8, u32, nk_b128_vec_t, nk_dot_u8x16_state_powervsx_t, nk_b128_vec_t,
                        nk_dot_u8x16_init_powervsx, nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_,
                        nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_, nk_dot_u8x16_update_powervsx,
                        nk_dot_u8x16_finalize_powervsx, nk_store_b128_powervsx_, nk_partial_store_b32x4_powervsx_,
                        /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_F64
/* F64 GEMM: depth_simd_dimensions=2 (2 f64s = 16 bytes = VSX register width) */
nk_define_cross_pack_size_(dots, f64, powervsx, f64, f64, /*norm_value_type=*/f64, /*depth_simd_dimensions=*/2,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f64, powervsx)
nk_define_cross_pack_(dots, f64, powervsx, f64, f64, nk_b128_vec_t, nk_load_b128_powervsx_,
                      nk_partial_load_b64x2_powervsx_, nk_store_b128_powervsx_, nk_partial_store_b64x2_powervsx_,
                      /*simd_width=*/2, /*norm_value_type=*/f64, nk_dots_reduce_sumsq_f64_serial_,
                      /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f64, powervsx, f64, f64, nk_b128_vec_t, nk_dot_f64x2_state_powervsx_t, nk_b256_vec_t,
                           nk_dot_f64x2_init_powervsx, nk_load_b128_powervsx_, nk_partial_load_b64x2_powervsx_,
                           nk_dot_f64x2_update_powervsx, nk_dot_f64x2_finalize_powervsx, nk_store_b256_powervsx_,
                           nk_partial_store_b64x4_powervsx_,
                           /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f64, powervsx, f64, f64, f64, nk_b128_vec_t, nk_dot_f64x2_state_powervsx_t, nk_b256_vec_t,
                        nk_dot_f64x2_init_powervsx, nk_load_b128_powervsx_, nk_partial_load_b64x2_powervsx_,
                        nk_load_b128_powervsx_, nk_partial_load_b64x2_powervsx_, nk_dot_f64x2_update_powervsx,
                        nk_dot_f64x2_finalize_powervsx, nk_store_b256_powervsx_, nk_partial_store_b64x4_powervsx_,
                        /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
#endif
#endif // NUMKONG_FAMILY_DOTS

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_POWERVSX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERVSX_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_DOTS_POWERVSX_H
