/**
 *  @file include/numkong/dots/v128.h
 *  @author Ash Vardanian
 *  @date September 12, 2026
 *  @brief SIMD-accelerated Batched Dot Products for WASM.
 *
 *  @sa c/numkong/dots.h
 *
 *  Widens i8 and u8 to 16-bit lanes and multiplies adjacent pairs with <tt>i32x4.dot_i16x8_s</tt>, so
 *  every integer GEMM is exact without a correction pass; bf16 shifts even and odd halves straight
 *  into f32 lanes.
 */
#ifndef NUMKONG_DOTS_V128_H
#define NUMKONG_DOTS_V128_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128_

#include "numkong/dot/v128.h"    // `nk_dot_bf16x8_state_v128_t`
#include "numkong/reduce/v128.h" // `nk_reduce_moments_recursive_i8_v128_`
#include "numkong/dots/serial.h" // `nk_cross_packed_buffer_header_t`, `nk_cross_pack_scales_bytes_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif

/** Sum of squares of @p count I8 values, shared by every WASM pack and finalizer. */
NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_i8_v128_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_reduce_moments_recursive_i8_v128_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

/** Sum of squares of @p count U8 values, shared by every WASM pack and finalizer. */
NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_u8_v128_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_reduce_moments_recursive_u8_v128_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

/** Sum and sum of squares of @p count U8 values, for compensated packs. */
NUMKONG_INLINE void nk_dots_reduce_moments_u8_v128_(nk_u8_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_u32_t *sum, nk_u32_t *norm) {
    nk_u64_t sum_u64, sumsq_u64;
    nk_reduce_moments_recursive_u8_v128_(data, count, stride, &sum_u64, &sumsq_u64);
    *sum = (nk_u32_t)sum_u64;
    *norm = (nk_u32_t)sumsq_u64;
}

/** Transposes the 8 × 8 block of 16-bit values in @p rows_u16x8 in place. */
NUMKONG_INLINE void nk_dots_transpose_b16x8x8_v128_(v128_t *rows_u16x8) {
    v128_t low_pairs_u16x8[4], high_pairs_u16x8[4], quads_u32x4[2][4];
    for (nk_size_t pair = 0; pair != 4; ++pair) {
        v128_t const first_u16x8 = rows_u16x8[2 * pair], second_u16x8 = rows_u16x8[2 * pair + 1];
        low_pairs_u16x8[pair] = wasm_i16x8_shuffle(first_u16x8, second_u16x8, 0, 8, 1, 9, 2, 10, 3, 11);
        high_pairs_u16x8[pair] = wasm_i16x8_shuffle(first_u16x8, second_u16x8, 4, 12, 5, 13, 6, 14, 7, 15);
    }
    for (nk_size_t half = 0; half != 2; ++half) {
        v128_t const low_first_u32x4 = low_pairs_u16x8[2 * half], low_second_u32x4 = low_pairs_u16x8[2 * half + 1];
        v128_t const high_first_u32x4 = high_pairs_u16x8[2 * half], high_second_u32x4 = high_pairs_u16x8[2 * half + 1];
        quads_u32x4[half][0] = wasm_i32x4_shuffle(low_first_u32x4, low_second_u32x4, 0, 4, 1, 5);
        quads_u32x4[half][1] = wasm_i32x4_shuffle(low_first_u32x4, low_second_u32x4, 2, 6, 3, 7);
        quads_u32x4[half][2] = wasm_i32x4_shuffle(high_first_u32x4, high_second_u32x4, 0, 4, 1, 5);
        quads_u32x4[half][3] = wasm_i32x4_shuffle(high_first_u32x4, high_second_u32x4, 2, 6, 3, 7);
    }
    for (nk_size_t quad = 0; quad != 4; ++quad) {
        rows_u16x8[2 * quad] = wasm_i64x2_shuffle(quads_u32x4[0][quad], quads_u32x4[1][quad], 0, 2);
        rows_u16x8[2 * quad + 1] = wasm_i64x2_shuffle(quads_u32x4[0][quad], quads_u32x4[1][quad], 1, 3);
    }
}

/** Loads @p count of at most 8 16-bit values, zeroing the rest. */
NUMKONG_INLINE v128_t nk_dots_load_b16x8_v128_(nk_byte_t const *source, nk_size_t count) {
    if (count >= 8) return wasm_v128_load(source);
    nk_b128_vec_t partial_vec;
    nk_partial_load_b16x8_serial_(source, &partial_vec, count);
    return partial_vec.v128;
}

/** Stores the first @p count of at most 8 16-bit values. */
NUMKONG_INLINE void nk_dots_store_b16x8_v128_(nk_u16_t *target, v128_t values_u16x8, nk_size_t count) {
    if (count >= 8) {
        wasm_v128_store(target, values_u16x8);
        return;
    }
    nk_b128_vec_t partial_vec;
    partial_vec.v128 = values_u16x8;
    nk_partial_store_b16x8_serial_(&partial_vec, target, count);
}

/** Writes columns @p columns_begin to @p columns_end of a matrix of @p depth rows of 16-bit values
 *  as rows of @p values_stride values each, zero past @p depth, through 8 × 8 transposes. */
NUMKONG_INLINE void nk_dots_transpose_rows_b16_v128_(nk_u16_t const *source, nk_size_t source_stride,
                                                     nk_size_t columns_begin, nk_size_t columns_end, nk_size_t depth,
                                                     nk_u16_t *rows, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 8) {
        nk_size_t const block_columns = columns_end - column < 8 ? columns_end - column : 8;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 8) {
            nk_size_t const block_depth = depth - depth_first < 8 ? depth - depth_first : 8;
            v128_t block_u16x8[8];
            for (nk_size_t offset = 0; offset != 8; ++offset)
                block_u16x8[offset] = nk_dots_load_b16x8_v128_(
                    (nk_byte_t const *)source + (depth_first + (offset < block_depth ? offset : 0)) * source_stride +
                        column * sizeof(nk_u16_t),
                    offset < block_depth ? block_columns : 0);
            nk_dots_transpose_b16x8x8_v128_(block_u16x8);
            for (nk_size_t offset = 0; offset != block_columns; ++offset)
                nk_dots_store_b16x8_v128_(rows + (column - columns_begin + offset) * values_stride + depth_first,
                                          block_u16x8[offset], block_depth);
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_BF16
nk_define_cross_pack_rows_(dots, bf16, v128, bf16, bf16, nk_b128_vec_t, nk_load_b128_v128_,
                           nk_partial_load_b16x8_serial_, nk_store_b128_v128_, nk_partial_store_b16x8_serial_,
                           /*simd_width=*/8, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, bf16, v128, bf16, bf16, f32, nk_b128_vec_t, nk_dot_bf16x8_state_v128_t,
                             nk_b128_vec_t, nk_dot_bf16x8_init_v128, nk_load_b128_v128_, nk_partial_load_b16x8_serial_,
                             nk_load_b128_v128_, nk_partial_load_b16x8_serial_, nk_dot_bf16x8_update_v128,
                             nk_dot_bf16x8_finalize_v128, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_I8
nk_define_cross_pack_rows_(dots, i8, v128, i8, i8, nk_b128_vec_t, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                           nk_store_b128_v128_, nk_partial_store_b8x16_serial_, /*simd_width=*/16,
                           /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, i8, v128, i8, i8, i32, nk_b128_vec_t, nk_dot_i8x16_state_v128_t, nk_b128_vec_t,
                             nk_dot_i8x16_init_v128, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                             nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_dot_i8x16_update_v128,
                             nk_dot_i8x16_finalize_v128, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_pack_rows_(dots, u8, v128, u8, u8, nk_b128_vec_t, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                           nk_store_b128_v128_, nk_partial_store_b8x16_serial_, /*simd_width=*/16,
                           /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, u8, v128, u8, u8, u32, nk_b128_vec_t, nk_dot_u8x16_state_v128_t, nk_b128_vec_t,
                             nk_dot_u8x16_init_v128, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                             nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_dot_u8x16_update_v128,
                             nk_dot_u8x16_finalize_v128, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U1
nk_define_cross_pack_rows_(dots, u1, v128, u1x8, u1x8, nk_b128_vec_t, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                           nk_store_b128_v128_, nk_partial_store_b8x16_serial_, /*simd_width=*/16,
                           /*dimensions_per_value=*/8, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, u1, v128, u1x8, u1x8, u32, nk_b128_vec_t, nk_dot_u1x128_state_v128_t, nk_b128_vec_t,
                             nk_dot_u1x128_init_v128, nk_load_b128_v128_, nk_partial_load_b1x128_serial_,
                             nk_load_b128_v128_, nk_partial_load_b1x128_serial_, nk_dot_u1x128_update_v128,
                             nk_dot_u1x128_finalize_v128, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
#endif
#endif // NUMKONG_FAMILY_DOTS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_V128
#if NUMKONG_FAMILY_DOTS

#if NUMKONG_DTYPE_BF16
/* BF16 GEMM: depth_simd_dimensions=8, raw bf16 storage, shift+mask even/odd → f32 inline */
nk_define_cross_pack_size_(dots, bf16, v128, bf16, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, bf16, v128)
nk_define_cross_pack_(dots, bf16, v128, bf16, bf16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_bf16_serial_,
                      /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, bf16, v128, bf16, f32, nk_b128_vec_t, nk_dot_bf16x8_state_v128_t, nk_b128_vec_t,
                           nk_dot_bf16x8_init_v128, nk_load_b128_v128_, nk_partial_load_b16x8_serial_,
                           nk_dot_bf16x8_update_v128, nk_dot_bf16x8_finalize_v128, nk_store_b128_v128_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, bf16, v128, bf16, f32, /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_v128(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                          nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_v128_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/8, sizeof(nk_bf16_t),
                                                                 columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_v128_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                     (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_reduce_sumsq_bf16_serial_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=16, widened pairwise dots, exact in i32 */
nk_define_cross_pack_size_(dots, i8, v128, i8, i8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, i8, v128)
nk_define_cross_pack_(dots, i8, v128, i8, i8, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_i8_v128_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, i8, v128, i8, i32, nk_b128_vec_t, nk_dot_i8x16_state_v128_t, nk_b128_vec_t,
                           nk_dot_i8x16_init_v128, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                           nk_dot_i8x16_update_v128, nk_dot_i8x16_finalize_v128, nk_store_b128_v128_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, i8, v128, i8, i32, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=16, u16 lanes fit the signed pairwise dot, exact in u32 */
nk_define_cross_pack_size_(dots, u8, v128, u8, u8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u8, v128)
nk_define_cross_pack_(dots, u8, v128, u8, u8, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_u8_v128_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u8, v128, u8, u32, nk_b128_vec_t, nk_dot_u8x16_state_v128_t, nk_b128_vec_t,
                           nk_dot_u8x16_init_v128, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                           nk_dot_u8x16_update_v128, nk_dot_u8x16_finalize_v128, nk_store_b128_v128_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, u8, v128, u8, u32, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U1
/* U1 GEMM: depth_simd_dimensions=128, one v128 register of bits per step */
nk_define_cross_pack_size_(dots, u1, v128, u1x8, u1x8, /*norm_value_type=*/u32,
                           /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u1, v128)
nk_define_cross_pack_(dots, u1, v128, u1x8, u1x8, /*norm_value_type=*/u32, nk_dots_reduce_sum_u1_serial_,
                      /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u1, v128, u1x8, u32, nk_b128_vec_t, nk_dot_u1x128_state_v128_t, nk_b128_vec_t,
                           nk_dot_u1x128_init_v128, nk_load_b128_v128_, nk_partial_load_b1x128_serial_,
                           nk_dot_u1x128_update_v128, nk_dot_u1x128_finalize_v128, nk_store_b128_v128_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
nk_define_cross_packed_(dots, u1, v128, u1x8, u32, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
#endif
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_V128

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_DOTS_V128_H
