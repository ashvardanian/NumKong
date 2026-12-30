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

#include "numkong/dot/loongsonasx.h"  // `nk_dot_state_bf16x16_loongsonasx_t`
#include "numkong/cast/loongsonasx.h" // `nk_load_b256_loongsonasx_`
#include "numkong/dots/serial.h"      // `nk_dots_packed_buffer_header_t`, `nk_dots_pack_scales_bytes_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

/** Transposes the 8 × 8 block of 16-bit values in each 128-bit lane of @p rows_u16x16 in place. */
NUMKONG_INLINE void nk_dots_transpose_lanes_b16x8x8_loongsonasx_(__m256i *rows_u16x16) {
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
NUMKONG_INLINE void nk_dots_transpose_lanes_b32x4x4_loongsonasx_(__m256i *rows_u32x8) {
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
    nk_b256_vec_t partial_vec;
    nk_partial_load_b16x16_loongsonasx_(source, &partial_vec, count);
    return partial_vec.ymm;
}

/** Loads @p count of at most 8 32-bit values, zeroing the rest. */
NUMKONG_INLINE __m256i nk_dots_load_b32x8_loongsonasx_(nk_byte_t const *source, nk_size_t count) {
    nk_b256_vec_t partial_vec;
    nk_partial_load_b32x8_loongsonasx_(source, &partial_vec, count);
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
    partial_vec.ymm = values_u16x16;
    nk_partial_store_b16x16_loongsonasx_(&partial_vec, target, count);
}

/** Stores the first @p count of at most 8 32-bit values. */
NUMKONG_INLINE void nk_dots_store_b32x8_loongsonasx_(nk_u32_t *target, __m256i values_u32x8, nk_size_t count) {
    nk_b256_vec_t partial_vec;
    partial_vec.ymm = values_u32x8;
    nk_partial_store_b32x8_loongsonasx_(&partial_vec, target, count);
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
            nk_dots_transpose_lanes_b16x8x8_loongsonasx_(block_u16x16);
            nk_dots_transpose_lanes_b16x8x8_loongsonasx_(block_u16x16 + 8);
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
            nk_dots_transpose_lanes_b32x4x4_loongsonasx_(block_u32x8);
            nk_dots_transpose_lanes_b32x4x4_loongsonasx_(block_u32x8 + 4);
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
            nk_dots_transpose_lanes_b32x4x4_loongsonasx_(block_f32x8);
            nk_dots_transpose_lanes_b32x4x4_loongsonasx_(block_f32x8 + 4);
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

/*  Narrow floats run on integer and BF16 products of the widened codes from cast/loongsonasx.h.
 *  Packs store the widened operands, E2M1 keeps its nibbles, and A widens as it loads. */

/** Scales the four F32 dots of @p result by @p scale, a power of two. */
NUMKONG_INLINE void nk_dot_scale_f32x4_loongsonasx_(nk_b128_vec_t *result, nk_f32_t scale) {
    nk_fui32_t scale_bits;
    scale_bits.f = scale;
    result->xmm = (__m128i)__lsx_vfmul_s((__m128)result->xmm, (__m128)__lsx_vreplgr2vr_w((int)scale_bits.u));
}

/** Running E2M3 dot state: I32 sums of the byte products of values times 8. */
typedef struct nk_dot_state_through_i32_loongsonasx_t_ nk_dot_state_e2m3x32_loongsonasx_t;

NUMKONG_INLINE void nk_dot_init_e2m3x32_loongsonasx(nk_dot_state_e2m3x32_loongsonasx_t *state) {
    nk_dot_init_through_i32_loongsonasx_(state);
}

NUMKONG_INLINE void nk_dot_update_e2m3x32_loongsonasx(nk_dot_state_e2m3x32_loongsonasx_t *state, nk_b256_vec_t a,
                                                      nk_b256_vec_t b, nk_size_t depth_offset,
                                                      nk_size_t active_dimensions) {
    nk_dot_update_i8x32_loongsonasx(state, a, b, depth_offset, active_dimensions);
}

NUMKONG_INLINE void nk_dot_finalize_e2m3x32_loongsonasx(                                                  //
    nk_dot_state_e2m3x32_loongsonasx_t const *state_a, nk_dot_state_e2m3x32_loongsonasx_t const *state_b, //
    nk_dot_state_e2m3x32_loongsonasx_t const *state_c, nk_dot_state_e2m3x32_loongsonasx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_i32_loongsonasx_(state_a, state_b, state_c, state_d, total_dimensions, result);
    result->xmm = (__m128i)__lsx_vffint_s_w(result->xmm);
    nk_dot_scale_f32x4_loongsonasx_(result, 0x1p-6f);
}

/** Running E2M1 dot state: I32 sums of the byte products of values times 2, from raw nibbles. */
typedef struct nk_dot_state_through_i32_loongsonasx_t_ nk_dot_state_e2m1x64_loongsonasx_t;

NUMKONG_INLINE void nk_dot_init_e2m1x64_loongsonasx(nk_dot_state_e2m1x64_loongsonasx_t *state) {
    nk_dot_init_through_i32_loongsonasx_(state);
}

/** 64 E2M1 nibbles as two vectors of signed bytes times 2; A and B widen alike, so the order the
 *  interleaves leave them in pairs every product. */
NUMKONG_INLINE void nk_e2m1x64_to_i8x64_loongsonasx_(__m256i codes_u8x32, nk_b256_vec_t *values_vec) {
    __m256i const lut_i8x32 = (__m256i)(v32i8) {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    __m256i const low_u8x32 = __lasx_xvshuf_b(lut_i8x32, lut_i8x32, __lasx_xvandi_b(codes_u8x32, 0x0F));
    __m256i const high_u8x32 = __lasx_xvshuf_b(lut_i8x32, lut_i8x32, __lasx_xvsrli_b(codes_u8x32, 4));
    values_vec[0].ymm = __lasx_xvilvl_b(high_u8x32, low_u8x32);
    values_vec[1].ymm = __lasx_xvilvh_b(high_u8x32, low_u8x32);
}

NUMKONG_INLINE void nk_dot_update_e2m1x64_loongsonasx(nk_dot_state_e2m1x64_loongsonasx_t *state, nk_b256_vec_t a,
                                                      nk_b256_vec_t b, nk_size_t depth_offset,
                                                      nk_size_t active_dimensions) {
    nk_b256_vec_t a_vec[2], b_vec[2];
    nk_e2m1x64_to_i8x64_loongsonasx_(a.ymm, a_vec);
    nk_e2m1x64_to_i8x64_loongsonasx_(b.ymm, b_vec);
    nk_dot_update_i8x32_loongsonasx(state, a_vec[0], b_vec[0], depth_offset, active_dimensions);
    nk_dot_update_i8x32_loongsonasx(state, a_vec[1], b_vec[1], depth_offset, active_dimensions);
}

NUMKONG_INLINE void nk_dot_finalize_e2m1x64_loongsonasx(                                                  //
    nk_dot_state_e2m1x64_loongsonasx_t const *state_a, nk_dot_state_e2m1x64_loongsonasx_t const *state_b, //
    nk_dot_state_e2m1x64_loongsonasx_t const *state_c, nk_dot_state_e2m1x64_loongsonasx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_i32_loongsonasx_(state_a, state_b, state_c, state_d, total_dimensions, result);
    result->xmm = (__m128i)__lsx_vffint_s_w(result->xmm);
    nk_dot_scale_f32x4_loongsonasx_(result, 0x1p-2f);
}

/** Running E3M2 dot state: F32 sums of each step's exact I32 products of values times 16. */
typedef struct nk_dot_state_through_f32_loongsonasx_t_ nk_dot_state_e3m2x16_loongsonasx_t;

NUMKONG_INLINE void nk_dot_init_e3m2x16_loongsonasx(nk_dot_state_e3m2x16_loongsonasx_t *state) {
    nk_dot_init_through_f32_loongsonasx_(state);
}

NUMKONG_INLINE void nk_dot_update_e3m2x16_loongsonasx(nk_dot_state_e3m2x16_loongsonasx_t *state, nk_b256_vec_t a,
                                                      nk_b256_vec_t b, nk_size_t depth_offset,
                                                      nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    // Two products of at most 448² stay exact in I32 and in F32 before the running sum rounds
    __m256i const pairs_i32x8 = __lasx_xvadd_w(__lasx_xvmulwev_w_h(a.ymm, b.ymm), __lasx_xvmulwod_w_h(a.ymm, b.ymm));
    state->sum_f32x8 = (__m256i)__lasx_xvfadd_s((__m256)state->sum_f32x8, __lasx_xvffint_s_w(pairs_i32x8));
}

NUMKONG_INLINE void nk_dot_finalize_e3m2x16_loongsonasx(                                                  //
    nk_dot_state_e3m2x16_loongsonasx_t const *state_a, nk_dot_state_e3m2x16_loongsonasx_t const *state_b, //
    nk_dot_state_e3m2x16_loongsonasx_t const *state_c, nk_dot_state_e3m2x16_loongsonasx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_dot_finalize_through_f32_loongsonasx_(state_a, state_b, state_c, state_d, total_dimensions, result);
    nk_dot_scale_f32x4_loongsonasx_(result, 0x1p-8f);
}

/*  MX operands of one block of a pack or panel: E2M3 bytes times 8, E3M2 halfwords times 16, or FP8
 *  values held as BF16, each with its block's staged scale; updates sum a block exactly in integers
 *  or in F32 and flush it once with the scale product. */

/** One MX block of 32 E2M3 values times 8 as signed bytes. */
typedef struct nk_dot_operand_scaled_e2m3x32_loongsonasx_t {
    __m256i values_i8x32;
    nk_f32_t scale;
} nk_dot_operand_scaled_e2m3x32_loongsonasx_t;

/** One MX block of 32 E3M2 values times 16 as signed halfwords. */
typedef struct nk_dot_operand_scaled_e3m2x32_loongsonasx_t {
    __m256i values_i16x16[2];
    nk_f32_t scale;
} nk_dot_operand_scaled_e3m2x32_loongsonasx_t;

/** One MX block of 32 FP8 values held as BF16. */
typedef struct nk_dot_operand_scaled_bf16x32_loongsonasx_t {
    __m256i values_bf16x16[2];
    nk_f32_t scale;
} nk_dot_operand_scaled_bf16x32_loongsonasx_t;

/** Block partials times their scale products, in F32 lanes. */
typedef struct nk_dot_state_through_f32_loongsonasx_t_ nk_dot_state_scaled_f32_loongsonasx_t;

NUMKONG_INLINE void nk_load_scaled_mxfp6e2m3x32_loongsonasx_(void const *values, nk_u8_t const *scales,
                                                             nk_size_t offset,
                                                             nk_dot_operand_scaled_e2m3x32_loongsonasx_t *destination) {
    destination->values_i8x32 = __lasx_xvld((nk_i8_t const *)values + offset, 0);
    destination->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_mxfp6e3m2x32_loongsonasx_(void const *values, nk_u8_t const *scales,
                                                             nk_size_t offset,
                                                             nk_dot_operand_scaled_e3m2x32_loongsonasx_t *destination) {
    nk_i16_t const *source = (nk_i16_t const *)values + offset;
    destination->values_i16x16[0] = __lasx_xvld(source, 0), destination->values_i16x16[1] = __lasx_xvld(source, 32);
    destination->scale = nk_f32_staged_scale_(scales, offset / 32);
}

/** One MX block of an FP8 pack or panel held as BF16, E4M3 and E5M2 alike. */
NUMKONG_INLINE void nk_load_scaled_bf16x32_loongsonasx_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                        nk_dot_operand_scaled_bf16x32_loongsonasx_t *destination) {
    nk_u16_t const *source = (nk_u16_t const *)values + offset;
    destination->values_bf16x16[0] = __lasx_xvld(source, 0), destination->values_bf16x16[1] = __lasx_xvld(source, 32);
    destination->scale = nk_f32_staged_scale_(scales, offset / 32);
}

/** Starts an F32 sum at @p seed, the raw partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_f32_loongsonasx_(nk_dot_state_scaled_f32_loongsonasx_t *state, nk_f32_t seed) {
    nk_fui32_t seed_bits;
    seed_bits.f = seed;
    state->sum_f32x8 = __lasx_xvinsgr2vr_w(__lasx_xvreplgr2vr_w(0), (int)seed_bits.u, 0);
}

/** Four F32 sums with their lanes added. */
NUMKONG_INLINE void nk_dot_reduce_scaled_f32_loongsonasx_(                                                      //
    nk_dot_state_scaled_f32_loongsonasx_t const *state_a, nk_dot_state_scaled_f32_loongsonasx_t const *state_b, //
    nk_dot_state_scaled_f32_loongsonasx_t const *state_c, nk_dot_state_scaled_f32_loongsonasx_t const *state_d, //
    nk_b128_vec_t *result) {
    nk_dot_finalize_through_f32_loongsonasx_(state_a, state_b, state_c, state_d, 0, result);
}

/** Adds the eight I32 block sums of @p sums_i32x8 times @p scale to @p state. */
NUMKONG_INLINE void nk_dot_scaled_flush_i32x8_loongsonasx_(nk_dot_state_scaled_f32_loongsonasx_t *state,
                                                           __m256i sums_i32x8, nk_f32_t scale) {
    nk_fui32_t scale_bits;
    scale_bits.f = scale;
    state->sum_f32x8 = (__m256i)__lasx_xvfmadd_s(
        __lasx_xvffint_s_w(sums_i32x8), (__m256)__lasx_xvreplgr2vr_w((int)scale_bits.u), (__m256)state->sum_f32x8);
}

/** One E2M3 block: byte products of at most 3,600 sum exactly in I32; the 64 the two lifts put in
 *  comes back out with the scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_e2m3x32_loongsonasx_(nk_dot_state_scaled_f32_loongsonasx_t *state,
                                                              nk_dot_operand_scaled_e2m3x32_loongsonasx_t a,
                                                              nk_dot_operand_scaled_e2m3x32_loongsonasx_t b) {
    __m256i const even_i16x16 = __lasx_xvmulwev_h_b(a.values_i8x32, b.values_i8x32);
    __m256i const odd_i16x16 = __lasx_xvmulwod_h_b(a.values_i8x32, b.values_i8x32);
    __m256i const sums_i32x8 = __lasx_xvadd_w(__lasx_xvaddwev_w_h(even_i16x16, odd_i16x16),
                                              __lasx_xvaddwod_w_h(even_i16x16, odd_i16x16));
    nk_dot_scaled_flush_i32x8_loongsonasx_(state, sums_i32x8, a.scale * b.scale * 0x1p-6f);
}

/** One E3M2 block: halfword products reach 200,704 and each lane's four stay exact in I32 and F32;
 *  the 256 the two lifts put in comes back out with the scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_e3m2x32_loongsonasx_(nk_dot_state_scaled_f32_loongsonasx_t *state,
                                                              nk_dot_operand_scaled_e3m2x32_loongsonasx_t a,
                                                              nk_dot_operand_scaled_e3m2x32_loongsonasx_t b) {
    __m256i const first_i32x8 = __lasx_xvadd_w(__lasx_xvmulwev_w_h(a.values_i16x16[0], b.values_i16x16[0]),
                                               __lasx_xvmulwod_w_h(a.values_i16x16[0], b.values_i16x16[0]));
    __m256i const second_i32x8 = __lasx_xvadd_w(__lasx_xvmulwev_w_h(a.values_i16x16[1], b.values_i16x16[1]),
                                                __lasx_xvmulwod_w_h(a.values_i16x16[1], b.values_i16x16[1]));
    nk_dot_scaled_flush_i32x8_loongsonasx_(state, __lasx_xvadd_w(first_i32x8, second_i32x8),
                                           a.scale * b.scale * 0x1p-8f);
}

/** One FP8 block summed in F32 from its BF16 halves and flushed once with its scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_bf16x32_loongsonasx_(nk_dot_state_scaled_f32_loongsonasx_t *state,
                                                              nk_dot_operand_scaled_bf16x32_loongsonasx_t a,
                                                              nk_dot_operand_scaled_bf16x32_loongsonasx_t b) {
    __m256i const high_u32x8 = __lasx_xvreplgr2vr_w((int)0xFFFF0000);
    __m256 even_f32x8 = __lasx_xvfmul_s((__m256)__lasx_xvslli_w(a.values_bf16x16[0], 16),
                                        (__m256)__lasx_xvslli_w(b.values_bf16x16[0], 16));
    __m256 odd_f32x8 = __lasx_xvfmul_s((__m256)__lasx_xvand_v(a.values_bf16x16[0], high_u32x8),
                                       (__m256)__lasx_xvand_v(b.values_bf16x16[0], high_u32x8));
    even_f32x8 = __lasx_xvfmadd_s((__m256)__lasx_xvslli_w(a.values_bf16x16[1], 16),
                                  (__m256)__lasx_xvslli_w(b.values_bf16x16[1], 16), even_f32x8);
    odd_f32x8 = __lasx_xvfmadd_s((__m256)__lasx_xvand_v(a.values_bf16x16[1], high_u32x8),
                                 (__m256)__lasx_xvand_v(b.values_bf16x16[1], high_u32x8), odd_f32x8);
    nk_fui32_t scale_bits;
    scale_bits.f = a.scale * b.scale;
    state->sum_f32x8 = (__m256i)__lasx_xvfmadd_s(__lasx_xvfadd_s(even_f32x8, odd_f32x8),
                                                 (__m256)__lasx_xvreplgr2vr_w((int)scale_bits.u),
                                                 (__m256)state->sum_f32x8);
}

/*  Elements of MX pack rows, exactly, for the exact paths: E2M3 bytes times 8, E3M2 halfwords times
 *  16, and FP8 values held as BF16. */

NUMKONG_INLINE nk_f32_t nk_e2m3_lifted_load_f32_loongsonasx_(nk_u8_t const *row, nk_size_t index) {
    nk_i8_t const *values = (nk_i8_t const *)row;
    return 0.125f * values[index];
}

NUMKONG_INLINE nk_f32_t nk_e3m2_lifted_load_f32_loongsonasx_(nk_u8_t const *row, nk_size_t index) {
    nk_u16_unaligned_t const *values = (nk_u16_unaligned_t const *)row;
    return 0.0625f * (nk_i16_t)values[index];
}

NUMKONG_INLINE nk_f32_t nk_bf16_load_f32_loongsonasx_(nk_u8_t const *row, nk_size_t index) {
    nk_fui32_t value;
    nk_u16_unaligned_t const *bits = (nk_u16_unaligned_t const *)row;
    value.u = (nk_u32_t)bits[index] << 16;
    return value.f;
}

nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e2m3_loongsonasx_, nk_mxfp6e2m3_k,
                                       nk_e2m3_load_f32_serial_, nk_e2m3_lifted_load_f32_loongsonasx_,
                                       nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e3m2_loongsonasx_, nk_mxfp6e3m2_k,
                                       nk_e3m2_load_f32_serial_, nk_e3m2_lifted_load_f32_loongsonasx_,
                                       nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e4m3_loongsonasx_, nk_mxfp8e4m3_k,
                                       nk_e4m3_load_f32_serial_, nk_bf16_load_f32_loongsonasx_, nk_ue8m0_split_serial_,
                                       /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e5m2_loongsonasx_, nk_mxfp8e5m2_k,
                                       nk_e5m2_load_f32_serial_, nk_bf16_load_f32_loongsonasx_, nk_ue8m0_split_serial_,
                                       /*block_size=*/32)

/** Lane i is two to the power of lane i of @p exponents_i32x4, each in [−126, 127]. */
NUMKONG_INLINE __m128 nk_f32x4_powers_of_two_loongsonasx_(__m128i exponents_i32x4) {
    return (__m128)__lsx_vslli_w(__lsx_vadd_w(exponents_i32x4, __lsx_vreplgr2vr_w(127)), 23);
}

/** Lanes of @p values_i32x4 clamped from @p lowest to @p highest. */
NUMKONG_INLINE __m128i nk_i32x4_clamp_loongsonasx_(__m128i values_i32x4, nk_i32_t lowest, nk_i32_t highest) {
    return __lsx_vmax_w(__lsx_vmin_w(values_i32x4, __lsx_vreplgr2vr_w(highest)), __lsx_vreplgr2vr_w(lowest));
}

/** Squared norms as mantissas times four to the power of @p halves_i32x4, clamped to [−63, 63]:
 *  normal norms take mantissas in [1, 4), and zeros, NaNs and infinities stay themselves. */
NUMKONG_INLINE __m128 nk_f32x4_split_squares_loongsonasx_(__m128 squares_f32x4, __m128i *halves_i32x4) {
    __m128i const biased_i32x4 = __lsx_vand_v(__lsx_vsrli_w((__m128i)squares_f32x4, 23), __lsx_vreplgr2vr_w(0xFF));
    __m128i const exponents_i32x4 = __lsx_vsrai_w(__lsx_vsub_w(biased_i32x4, __lsx_vreplgr2vr_w(127)), 1);
    *halves_i32x4 = nk_i32x4_clamp_loongsonasx_(exponents_i32x4, -63, 63);
    return __lsx_vfmul_s(squares_f32x4, nk_f32x4_powers_of_two_loongsonasx_(__lsx_vsub_w(
                                            __lsx_vreplgr2vr_w(0), __lsx_vadd_w(*halves_i32x4, *halves_i32x4))));
}

/*  Finishers of four relative sums: lane i's dot is values[i] · mantissa · 2^(row_exponent +
 *  column_exponents[i]), and its squared norms are row_norm · 4^row_exponent and column_norms[i] ·
 *  4^column_exponents[i]. */

/** Dot products in three power-of-two steps, so only subnormal results round twice; the norms go
 *  unused. */
NUMKONG_INLINE void nk_dot_f32x4_from_relative_loongsonasx_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                            nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                            nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_unused_(row_norm), nk_unused_(column_norms);
    nk_fui32_t mantissa_bits;
    mantissa_bits.f = mantissa;
    __m128i exponents_i32x4 = __lsx_vadd_w(__lsx_vld(column_exponents, 0), __lsx_vreplgr2vr_w(row_exponent));
    exponents_i32x4 = nk_i32x4_clamp_loongsonasx_(exponents_i32x4, -378, 381);
    __m128 values_f32x4 = __lsx_vfmul_s((__m128)values->xmm, (__m128)__lsx_vreplgr2vr_w((int)mantissa_bits.u));
    __m128i part_i32x4 = nk_i32x4_clamp_loongsonasx_(exponents_i32x4, -126, 127);
    values_f32x4 = __lsx_vfmul_s(values_f32x4, nk_f32x4_powers_of_two_loongsonasx_(part_i32x4));
    exponents_i32x4 = __lsx_vsub_w(exponents_i32x4, part_i32x4);
    part_i32x4 = nk_i32x4_clamp_loongsonasx_(exponents_i32x4, -126, 127);
    values_f32x4 = __lsx_vfmul_s(values_f32x4, nk_f32x4_powers_of_two_loongsonasx_(part_i32x4));
    exponents_i32x4 = __lsx_vsub_w(exponents_i32x4, part_i32x4);
    part_i32x4 = nk_i32x4_clamp_loongsonasx_(exponents_i32x4, -126, 127);
    values->xmm = (__m128i)__lsx_vfmul_s(values_f32x4, nk_f32x4_powers_of_two_loongsonasx_(part_i32x4));
}

/** Angular distances from relative dots and prepared lines, the inverse square roots of their
 *  squared norms, whose exponents cancel: 0 for two zero vectors, 1 for a zero dot, else one fused
 *  step per cell, clamped at zero; NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_prepared_loongsonasx_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                                nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                                nk_f32_t row_inverse, nk_f32_t const *column_inverses) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    nk_fui32_t factor_bits, row_bits;
    factor_bits.f = mantissa * row_inverse, row_bits.f = row_inverse;
    __m128 const zeros_f32x4 = (__m128)__lsx_vreplgr2vr_w(0), ones_f32x4 = (__m128)__lsx_vreplgr2vr_w(0x3F800000);
    __m128 const infinities_f32x4 = (__m128)__lsx_vreplgr2vr_w(0x7F800000);
    __m128 const column_inverses_f32x4 = (__m128)__lsx_vld(column_inverses, 0), dots_f32x4 = (__m128)values->xmm;
    __m128 const angular_f32x4 = __lsx_vfnmsub_s(
        __lsx_vfmul_s(dots_f32x4, (__m128)__lsx_vreplgr2vr_w((int)factor_bits.u)), column_inverses_f32x4, ones_f32x4);
    // NaNs fail every comparison, so they pass the clamp
    __m128i const clamped_f32x4 = __lsx_vbitsel_v((__m128i)angular_f32x4, (__m128i)zeros_f32x4,
                                                  __lsx_vfcmp_clt_s(angular_f32x4, zeros_f32x4));
    __m128i const both_zero_i32x4 = __lsx_vand_v(
        __lsx_vfcmp_ceq_s((__m128)__lsx_vreplgr2vr_w((int)row_bits.u), infinities_f32x4),
        __lsx_vfcmp_ceq_s(column_inverses_f32x4, infinities_f32x4));
    __m128i const zero_dots_f32x4 = __lsx_vbitsel_v((__m128i)ones_f32x4, (__m128i)zeros_f32x4, both_zero_i32x4);
    values->xmm = __lsx_vbitsel_v(clamped_f32x4, zero_dots_f32x4, __lsx_vfcmp_ceq_s(dots_f32x4, zeros_f32x4));
}

/** Euclidean distances from dots over the leading squared norm's even power of two, clamped at
 *  zero, with the root scaled back by half that power and rounded once. A NaN operand gives NaN. */
NUMKONG_INLINE void nk_euclidean_f32x4_from_relative_loongsonasx_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                                  nk_i32_t row_exponent,
                                                                  nk_i32_t const *column_exponents, nk_f32_t row_norm,
                                                                  nk_f32_t const *column_norms) {
    nk_fui32_t row_bits, doubled_bits;
    row_bits.f = row_norm, doubled_bits.f = 2 * mantissa;
    __m128 const zeros_f32x4 = (__m128)__lsx_vreplgr2vr_w(0);
    __m128 const row_norms_f32x4 = (__m128)__lsx_vreplgr2vr_w((int)row_bits.u);
    __m128 const column_norms_f32x4 = (__m128)__lsx_vld(column_norms, 0);
    __m128i row_halves_i32x4, column_halves_i32x4;
    __m128 const row_mantissas_f32x4 = nk_f32x4_split_squares_loongsonasx_(row_norms_f32x4, &row_halves_i32x4);
    __m128 const column_mantissas_f32x4 = nk_f32x4_split_squares_loongsonasx_(column_norms_f32x4, &column_halves_i32x4);
    // Squared norms are their mantissas times 2^powers, even powers, and zero norms never lead
    __m128i const lowest_i32x4 = __lsx_vreplgr2vr_w(-126), floor_i32x4 = __lsx_vreplgr2vr_w(-(1 << 20));
    __m128i const row_sums_i32x4 = __lsx_vadd_w(__lsx_vreplgr2vr_w(row_exponent), row_halves_i32x4);
    __m128i const column_sums_i32x4 = __lsx_vadd_w(__lsx_vld(column_exponents, 0), column_halves_i32x4);
    __m128i const row_powers_i32x4 = __lsx_vbitsel_v(__lsx_vadd_w(row_sums_i32x4, row_sums_i32x4), floor_i32x4,
                                                     __lsx_vfcmp_ceq_s(row_norms_f32x4, zeros_f32x4));
    __m128i const column_powers_i32x4 = __lsx_vbitsel_v(__lsx_vadd_w(column_sums_i32x4, column_sums_i32x4), floor_i32x4,
                                                        __lsx_vfcmp_ceq_s(column_norms_f32x4, zeros_f32x4));
    __m128i const top_i32x4 = __lsx_vmax_w(row_powers_i32x4, column_powers_i32x4);
    // Each term over 2^top is at most 8, so shifts clamped at 2^-126 only drop negligible bits
    __m128 const row_terms_f32x4 = __lsx_vfmul_s(
        row_mantissas_f32x4,
        nk_f32x4_powers_of_two_loongsonasx_(__lsx_vmax_w(__lsx_vsub_w(row_powers_i32x4, top_i32x4), lowest_i32x4)));
    __m128 const column_terms_f32x4 = __lsx_vfmul_s(
        column_mantissas_f32x4,
        nk_f32x4_powers_of_two_loongsonasx_(__lsx_vmax_w(__lsx_vsub_w(column_powers_i32x4, top_i32x4), lowest_i32x4)));
    __m128i const mean_powers_i32x4 = __lsx_vsrai_w(__lsx_vadd_w(row_powers_i32x4, column_powers_i32x4), 1);
    __m128 dot_terms_f32x4 = __lsx_vfmul_s((__m128)values->xmm, (__m128)__lsx_vreplgr2vr_w((int)doubled_bits.u));
    dot_terms_f32x4 = __lsx_vfmul_s(
        dot_terms_f32x4, nk_f32x4_powers_of_two_loongsonasx_(
                             __lsx_vsub_w(__lsx_vreplgr2vr_w(0), __lsx_vadd_w(row_halves_i32x4, column_halves_i32x4))));
    dot_terms_f32x4 = __lsx_vfmul_s(dot_terms_f32x4, nk_f32x4_powers_of_two_loongsonasx_(__lsx_vmax_w(
                                                         __lsx_vsub_w(mean_powers_i32x4, top_i32x4), lowest_i32x4)));
    __m128 const differences_f32x4 = __lsx_vfsub_s(__lsx_vfadd_s(row_terms_f32x4, column_terms_f32x4), dot_terms_f32x4);
    // NaNs fail every comparison, so they pass the clamp
    __m128 const squares_f32x4 = (__m128)__lsx_vbitsel_v((__m128i)differences_f32x4, (__m128i)zeros_f32x4,
                                                         __lsx_vfcmp_clt_s(differences_f32x4, zeros_f32x4));
    // Nonzero roots lie in 2^-75 … 4, so two powers of two reach every finite result
    __m128i const halves_i32x4 = nk_i32x4_clamp_loongsonasx_(__lsx_vsrai_w(top_i32x4, 1), -252, 254);
    __m128i const first_i32x4 = nk_i32x4_clamp_loongsonasx_(halves_i32x4, -126, 127);
    __m128 const roots_f32x4 = __lsx_vfmul_s(__lsx_vfsqrt_s(squares_f32x4),
                                             nk_f32x4_powers_of_two_loongsonasx_(first_i32x4));
    values->xmm = (__m128i)__lsx_vfmul_s(roots_f32x4,
                                         nk_f32x4_powers_of_two_loongsonasx_(__lsx_vsub_w(halves_i32x4, first_i32x4)));
}

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F32
nk_define_dots_pack_(nk_dots_pack_f32_loongsonasx_, nk_f32_k, nk_f32_t, nk_f32_t, nk_f64_t, nk_b256_vec_t,
                     nk_load_b256_loongsonasx_, nk_partial_load_b32x8_serial_, nk_store_b256_loongsonasx_,
                     nk_partial_store_b32x8_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f32_serial_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f32_loongsonasx_, nk_f32_t, nk_f32_t, nk_f64_t, nk_b256_vec_t,
                     nk_dot_state_f32x8_loongsonasx_t, nk_b256_vec_t, nk_dot_init_f32x8_loongsonasx,
                     nk_load_b256_loongsonasx_, nk_partial_load_b32x8_serial_, nk_load_b256_loongsonasx_,
                     nk_partial_load_b32x8_serial_, nk_dot_update_f32x8_loongsonasx, nk_dot_finalize_f32x8_loongsonasx,
                     nk_store_b256_loongsonasx_, /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f32_loongsonasx_, nk_dots_tile_f32_loongsonasx_, nk_f32_t, nk_f32_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f32_loongsonasx_, nk_dots_tile_f32_loongsonasx_, nk_dots_sums_none_serial_,
                          nk_f32_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F64
nk_define_dots_pack_(nk_dots_pack_f64_loongsonasx_, nk_f64_k, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                     nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_, nk_store_b256_loongsonasx_,
                     nk_partial_store_b64x4_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f64_serial_,
                     /*simd_width=*/4, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f64_loongsonasx_, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                     nk_dot_state_f64x4_loongsonasx_t, nk_b256_vec_t, nk_dot_init_f64x4_loongsonasx,
                     nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_, nk_load_b256_loongsonasx_,
                     nk_partial_load_b64x4_serial_, nk_dot_update_f64x4_loongsonasx, nk_dot_finalize_f64x4_loongsonasx,
                     nk_store_b256_loongsonasx_, /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f64_loongsonasx_, nk_dots_tile_f64_loongsonasx_, nk_f64_t, nk_f64_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f64_loongsonasx_, nk_dots_tile_f64_loongsonasx_, nk_dots_sums_none_serial_,
                          nk_f64_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_I8
nk_define_dots_pack_(nk_dots_pack_i8_loongsonasx_, nk_i8_k, nk_i8_t, nk_i8_t, nk_u32_t, nk_b256_vec_t,
                     nk_load_b256_loongsonasx_, nk_partial_load_b8x32_serial_, nk_store_b256_loongsonasx_,
                     nk_partial_store_b8x32_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_i8_serial_,
                     /*simd_width=*/32, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_i8_loongsonasx_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b256_vec_t,
                     nk_dot_state_i8x32_loongsonasx_t, nk_b128_vec_t, nk_dot_init_i8x32_loongsonasx,
                     nk_load_b256_loongsonasx_, nk_partial_load_b8x32_serial_, nk_load_b256_loongsonasx_,
                     nk_partial_load_b8x32_serial_, nk_dot_update_i8x32_loongsonasx, nk_dot_finalize_i8x32_loongsonasx,
                     nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_i8_loongsonasx_, nk_dots_tile_i8_loongsonasx_, nk_i8_t, nk_i8_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i8_loongsonasx_, nk_dots_tile_i8_loongsonasx_, nk_dots_sums_none_serial_,
                          nk_i8_t, nk_i32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_pack_(nk_dots_pack_u8_loongsonasx_, nk_u8_k, nk_u8_t, nk_u8_t, nk_u32_t, nk_b256_vec_t,
                     nk_load_b256_loongsonasx_, nk_partial_load_b8x32_serial_, nk_store_b256_loongsonasx_,
                     nk_partial_store_b8x32_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u8_serial_,
                     /*simd_width=*/32, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_u8_loongsonasx_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b256_vec_t,
                     nk_dot_state_u8x32_loongsonasx_t, nk_b128_vec_t, nk_dot_init_u8x32_loongsonasx,
                     nk_load_b256_loongsonasx_, nk_partial_load_b8x32_serial_, nk_load_b256_loongsonasx_,
                     nk_partial_load_b8x32_serial_, nk_dot_update_u8x32_loongsonasx, nk_dot_finalize_u8x32_loongsonasx,
                     nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_u8_loongsonasx_, nk_dots_tile_u8_loongsonasx_, nk_u8_t, nk_u8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u8_loongsonasx_, nk_dots_tile_u8_loongsonasx_, nk_dots_sums_none_serial_,
                          nk_u8_t, nk_u32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U1
nk_define_dots_pack_(nk_dots_pack_u1_loongsonasx_, nk_u1_k, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b256_vec_t,
                     nk_load_b256_loongsonasx_, nk_partial_load_b8x32_serial_, nk_store_b256_loongsonasx_,
                     nk_partial_store_b8x32_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sum_u1_serial_,
                     /*simd_width=*/32, /*dimensions_per_value=*/8)

nk_define_dots_tile_(nk_dots_tile_u1_loongsonasx_, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b256_vec_t,
                     nk_dot_state_u1x256_loongsonasx_t, nk_b128_vec_t, nk_dot_init_u1x256_loongsonasx,
                     nk_load_b256_loongsonasx_, nk_partial_load_b1x256_serial_, nk_load_b256_loongsonasx_,
                     nk_partial_load_b1x256_serial_, nk_dot_update_u1x256_loongsonasx,
                     nk_dot_finalize_u1x256_loongsonasx, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/256,
                     /*dimensions_per_value=*/8)
nk_define_dots_packed_(nk_dots_packed_u1_loongsonasx_, nk_dots_tile_u1_loongsonasx_, nk_u1x8_t, nk_u1x8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u1_loongsonasx_, nk_dots_tile_u1_loongsonasx_, nk_dots_sums_none_serial_,
                          nk_u1x8_t, nk_u32_t, /*dimensions_per_value=*/8, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_(nk_dots_pack_bf16_loongsonasx_, nk_bf16_k, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_b256_loongsonasx_, nk_partial_load_b16x16_serial_, nk_store_b256_loongsonasx_,
                     nk_partial_store_b16x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_bf16_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_bf16_loongsonasx_, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_bf16x16_loongsonasx_t, nk_b128_vec_t, nk_dot_init_bf16x16_loongsonasx,
                     nk_load_b256_loongsonasx_, nk_partial_load_b16x16_serial_, nk_load_b256_loongsonasx_,
                     nk_partial_load_b16x16_serial_, nk_dot_update_bf16x16_loongsonasx,
                     nk_dot_finalize_bf16x16_loongsonasx, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_bf16_loongsonasx_, nk_dots_tile_bf16_loongsonasx_, nk_bf16_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_bf16_loongsonasx_, nk_dots_tile_bf16_loongsonasx_,
                          nk_dots_sums_none_serial_, nk_bf16_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_pack_(nk_dots_pack_f16_loongsonasx_, nk_f16_k, nk_f16_t, nk_f32_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_f16x8_to_f32x8_loongsonasx_, nk_partial_load_f16x8_to_f32x8_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b32x8_serial_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_f16_serial_, /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f16_loongsonasx_, nk_f16_t, nk_f32_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f32_loongsonasx_t_, nk_b128_vec_t, nk_dot_init_through_f32_loongsonasx_,
                     nk_load_f16x8_to_f32x8_loongsonasx_, nk_partial_load_f16x8_to_f32x8_loongsonasx_,
                     nk_load_b256_loongsonasx_, nk_partial_load_b32x8_serial_, nk_dot_update_through_f32_loongsonasx_,
                     nk_dot_finalize_through_f32_loongsonasx_, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/8,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_f16_loongsonasx_, nk_f16_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_f16x16_loongsonasx_t, nk_b128_vec_t, nk_dot_init_f16x16_loongsonasx,
                     nk_load_b256_loongsonasx_, nk_partial_load_b16x16_serial_, nk_load_b256_loongsonasx_,
                     nk_partial_load_b16x16_serial_, nk_dot_update_f16x16_loongsonasx,
                     nk_dot_finalize_f16x16_loongsonasx, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f16_loongsonasx_, nk_dots_tile_f16_loongsonasx_, nk_f16_t, nk_f32_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f16_loongsonasx_, nk_dots_tile_symmetric_f16_loongsonasx_,
                          nk_dots_sums_none_serial_, nk_f16_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_(nk_dots_pack_e2m1_loongsonasx_, nk_e2m1_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_b256_loongsonasx_, nk_partial_load_b8x32_loongsonasx_, nk_store_b256_loongsonasx_,
                     nk_partial_store_b8x32_loongsonasx_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_,
                     /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_e2m1_loongsonasx_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e2m1x64_loongsonasx_t, nk_b128_vec_t, nk_dot_init_e2m1x64_loongsonasx,
                     nk_load_b256_loongsonasx_, nk_partial_load_e2m1x64_loongsonasx_, nk_load_b256_loongsonasx_,
                     nk_partial_load_e2m1x64_loongsonasx_, nk_dot_update_e2m1x64_loongsonasx,
                     nk_dot_finalize_e2m1x64_loongsonasx, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/64,
                     /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_e2m1_loongsonasx_, nk_dots_tile_e2m1_loongsonasx_, nk_e2m1x2_t, nk_e2m1x2_t,
                       nk_f32_t, /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m1_loongsonasx_, nk_dots_tile_e2m1_loongsonasx_,
                          nk_dots_sums_none_serial_, nk_e2m1x2_t, nk_f32_t, /*dimensions_per_value=*/2,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_(nk_dots_pack_e2m3_loongsonasx_, nk_e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e2m3x32_to_i8x32_loongsonasx_, nk_partial_load_e2m3x32_to_i8x32_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b8x32_loongsonasx_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e2m3_serial_, /*simd_width=*/32,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e2m3_loongsonasx_, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e2m3x32_loongsonasx_t, nk_b128_vec_t, nk_dot_init_e2m3x32_loongsonasx,
                     nk_load_e2m3x32_to_i8x32_loongsonasx_, nk_partial_load_e2m3x32_to_i8x32_loongsonasx_,
                     nk_load_b256_loongsonasx_, nk_partial_load_b8x32_loongsonasx_, nk_dot_update_e2m3x32_loongsonasx,
                     nk_dot_finalize_e2m3x32_loongsonasx, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/32,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e2m3_loongsonasx_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e2m3x32_loongsonasx_t, nk_b128_vec_t, nk_dot_init_e2m3x32_loongsonasx,
                     nk_load_e2m3x32_to_i8x32_loongsonasx_, nk_partial_load_e2m3x32_to_i8x32_loongsonasx_,
                     nk_load_e2m3x32_to_i8x32_loongsonasx_, nk_partial_load_e2m3x32_to_i8x32_loongsonasx_,
                     nk_dot_update_e2m3x32_loongsonasx, nk_dot_finalize_e2m3x32_loongsonasx, nk_store_b128_loongsonasx_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e2m3_loongsonasx_, nk_dots_tile_e2m3_loongsonasx_, nk_e2m3_t, nk_i8_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m3_loongsonasx_, nk_dots_tile_symmetric_e2m3_loongsonasx_,
                          nk_dots_sums_none_serial_, nk_e2m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_(nk_dots_pack_e3m2_loongsonasx_, nk_e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e3m2x16_to_i16x16_loongsonasx_, nk_partial_load_e3m2x16_to_i16x16_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b16x16_loongsonasx_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e3m2_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e3m2_loongsonasx_, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e3m2x16_loongsonasx_t, nk_b128_vec_t, nk_dot_init_e3m2x16_loongsonasx,
                     nk_load_e3m2x16_to_i16x16_loongsonasx_, nk_partial_load_e3m2x16_to_i16x16_loongsonasx_,
                     nk_load_b256_loongsonasx_, nk_partial_load_b16x16_loongsonasx_, nk_dot_update_e3m2x16_loongsonasx,
                     nk_dot_finalize_e3m2x16_loongsonasx, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e3m2_loongsonasx_, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e3m2x16_loongsonasx_t, nk_b128_vec_t, nk_dot_init_e3m2x16_loongsonasx,
                     nk_load_e3m2x16_to_i16x16_loongsonasx_, nk_partial_load_e3m2x16_to_i16x16_loongsonasx_,
                     nk_load_e3m2x16_to_i16x16_loongsonasx_, nk_partial_load_e3m2x16_to_i16x16_loongsonasx_,
                     nk_dot_update_e3m2x16_loongsonasx, nk_dot_finalize_e3m2x16_loongsonasx, nk_store_b128_loongsonasx_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e3m2_loongsonasx_, nk_dots_tile_e3m2_loongsonasx_, nk_e3m2_t, nk_i16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e3m2_loongsonasx_, nk_dots_tile_symmetric_e3m2_loongsonasx_,
                          nk_dots_sums_none_serial_, nk_e3m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_(nk_dots_pack_e4m3_loongsonasx_, nk_e4m3_k, nk_e4m3_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e4m3x16_to_bf16x16_loongsonasx_, nk_partial_load_e4m3x16_to_bf16x16_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b16x16_loongsonasx_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e4m3_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e4m3_loongsonasx_, nk_e4m3_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_bf16x16_loongsonasx_t, nk_b128_vec_t, nk_dot_init_bf16x16_loongsonasx,
                     nk_load_e4m3x16_to_bf16x16_loongsonasx_, nk_partial_load_e4m3x16_to_bf16x16_loongsonasx_,
                     nk_load_b256_loongsonasx_, nk_partial_load_b16x16_loongsonasx_, nk_dot_update_bf16x16_loongsonasx,
                     nk_dot_finalize_bf16x16_loongsonasx, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e4m3_loongsonasx_, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_bf16x16_loongsonasx_t, nk_b128_vec_t, nk_dot_init_bf16x16_loongsonasx,
                     nk_load_e4m3x16_to_bf16x16_loongsonasx_, nk_partial_load_e4m3x16_to_bf16x16_loongsonasx_,
                     nk_load_e4m3x16_to_bf16x16_loongsonasx_, nk_partial_load_e4m3x16_to_bf16x16_loongsonasx_,
                     nk_dot_update_bf16x16_loongsonasx, nk_dot_finalize_bf16x16_loongsonasx, nk_store_b128_loongsonasx_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e4m3_loongsonasx_, nk_dots_tile_e4m3_loongsonasx_, nk_e4m3_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e4m3_loongsonasx_, nk_dots_tile_symmetric_e4m3_loongsonasx_,
                          nk_dots_sums_none_serial_, nk_e4m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_(nk_dots_pack_e5m2_loongsonasx_, nk_e5m2_k, nk_e5m2_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e5m2x16_to_bf16x16_loongsonasx_, nk_partial_load_e5m2x16_to_bf16x16_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b16x16_loongsonasx_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e5m2_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e5m2_loongsonasx_, nk_e5m2_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_bf16x16_loongsonasx_t, nk_b128_vec_t, nk_dot_init_bf16x16_loongsonasx,
                     nk_load_e5m2x16_to_bf16x16_loongsonasx_, nk_partial_load_e5m2x16_to_bf16x16_loongsonasx_,
                     nk_load_b256_loongsonasx_, nk_partial_load_b16x16_loongsonasx_, nk_dot_update_bf16x16_loongsonasx,
                     nk_dot_finalize_bf16x16_loongsonasx, nk_store_b128_loongsonasx_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e5m2_loongsonasx_, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_bf16x16_loongsonasx_t, nk_b128_vec_t, nk_dot_init_bf16x16_loongsonasx,
                     nk_load_e5m2x16_to_bf16x16_loongsonasx_, nk_partial_load_e5m2x16_to_bf16x16_loongsonasx_,
                     nk_load_e5m2x16_to_bf16x16_loongsonasx_, nk_partial_load_e5m2x16_to_bf16x16_loongsonasx_,
                     nk_dot_update_bf16x16_loongsonasx, nk_dot_finalize_bf16x16_loongsonasx, nk_store_b128_loongsonasx_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e5m2_loongsonasx_, nk_dots_tile_e5m2_loongsonasx_, nk_e5m2_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e5m2_loongsonasx_, nk_dots_tile_symmetric_e5m2_loongsonasx_,
                          nk_dots_sums_none_serial_, nk_e5m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_loongsonasx_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e2m3x32_to_i8x32_loongsonasx_, nk_partial_load_e2m3x32_to_i8x32_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b8x32_loongsonasx_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e2m3_serial_, /*simd_width=*/32,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_loongsonasx_, nk_i8_t,
                                  nk_dot_operand_scaled_e2m3x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                  nk_dot_init_scaled_f32_loongsonasx_, nk_load_scaled_mxfp6e2m3x32_loongsonasx_,
                                  nk_dot_update_scaled_e2m3x32_loongsonasx_, nk_dot_reduce_scaled_f32_loongsonasx_,
                                  /*depth_simd_dimensions=*/32, /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_loongsonasx_, nk_i8_t,
                                   nk_dot_operand_scaled_e2m3x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                   nk_dot_init_scaled_f32_loongsonasx_, nk_load_scaled_mxfp6e2m3x32_loongsonasx_,
                                   nk_dot_update_scaled_e2m3x32_loongsonasx_, nk_dot_reduce_scaled_f32_loongsonasx_,
                                   /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_loongsonasx_, nk_dots_pack_mxfp6e2m3_loongsonasx_,
                                    nk_dots_tile_mxfp6e2m3_loongsonasx_, nk_dots_sumsq_mxfp6e2m3_loongsonasx_,
                                    nk_dots_recompute_mxfp6e2m3_loongsonasx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_loongsonasx_, nk_dot_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_loongsonasx_, nk_dots_pack_mxfp6e2m3_loongsonasx_,
                                       nk_dots_tile_mxfp6e2m3_loongsonasx_, nk_dots_sumsq_mxfp6e2m3_loongsonasx_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_loongsonasx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_(nk_dots_pack_mxfp6e3m2_loongsonasx_, nk_mxfp6e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e3m2x16_to_i16x16_loongsonasx_, nk_partial_load_e3m2x16_to_i16x16_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b16x16_loongsonasx_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e3m2_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e3m2_loongsonasx_, nk_i16_t,
                                  nk_dot_operand_scaled_e3m2x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                  nk_dot_init_scaled_f32_loongsonasx_, nk_load_scaled_mxfp6e3m2x32_loongsonasx_,
                                  nk_dot_update_scaled_e3m2x32_loongsonasx_, nk_dot_reduce_scaled_f32_loongsonasx_,
                                  /*depth_simd_dimensions=*/32, /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e3m2_loongsonasx_, nk_i16_t,
                                   nk_dot_operand_scaled_e3m2x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                   nk_dot_init_scaled_f32_loongsonasx_, nk_load_scaled_mxfp6e3m2x32_loongsonasx_,
                                   nk_dot_update_scaled_e3m2x32_loongsonasx_, nk_dot_reduce_scaled_f32_loongsonasx_,
                                   /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e3m2_loongsonasx_, nk_dots_pack_mxfp6e3m2_loongsonasx_,
                                    nk_dots_tile_mxfp6e3m2_loongsonasx_, nk_dots_sumsq_mxfp6e3m2_loongsonasx_,
                                    nk_dots_recompute_mxfp6e3m2_loongsonasx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_loongsonasx_, nk_dot_from_wide_f32_serial_,
                                    nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/0,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e3m2_loongsonasx_, nk_dots_pack_mxfp6e3m2_loongsonasx_,
                                       nk_dots_tile_mxfp6e3m2_loongsonasx_, nk_dots_sumsq_mxfp6e3m2_loongsonasx_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_loongsonasx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_loongsonasx_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e4m3x16_to_bf16x16_loongsonasx_, nk_partial_load_e4m3x16_to_bf16x16_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b16x16_loongsonasx_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e4m3_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_loongsonasx_, nk_bf16_t,
                                  nk_dot_operand_scaled_bf16x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                  nk_dot_init_scaled_f32_loongsonasx_, nk_load_scaled_bf16x32_loongsonasx_,
                                  nk_dot_update_scaled_bf16x32_loongsonasx_, nk_dot_reduce_scaled_f32_loongsonasx_,
                                  /*depth_simd_dimensions=*/32, /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_loongsonasx_, nk_bf16_t,
                                   nk_dot_operand_scaled_bf16x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                   nk_dot_init_scaled_f32_loongsonasx_, nk_load_scaled_bf16x32_loongsonasx_,
                                   nk_dot_update_scaled_bf16x32_loongsonasx_, nk_dot_reduce_scaled_f32_loongsonasx_,
                                   /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_loongsonasx_, nk_dots_pack_mxfp8e4m3_loongsonasx_,
                                    nk_dots_tile_mxfp8e4m3_loongsonasx_, nk_dots_sumsq_mxfp8e4m3_loongsonasx_,
                                    nk_dots_recompute_mxfp8e4m3_loongsonasx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_loongsonasx_, nk_dot_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_bf16_t, /*normalized=*/0,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_loongsonasx_, nk_dots_pack_mxfp8e4m3_loongsonasx_,
                                       nk_dots_tile_mxfp8e4m3_loongsonasx_, nk_dots_sumsq_mxfp8e4m3_loongsonasx_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_loongsonasx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_bf16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_loongsonasx_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e5m2x16_to_bf16x16_loongsonasx_, nk_partial_load_e5m2x16_to_bf16x16_loongsonasx_,
                     nk_store_b256_loongsonasx_, nk_partial_store_b16x16_loongsonasx_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e5m2_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_loongsonasx_, nk_bf16_t,
                                  nk_dot_operand_scaled_bf16x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                  nk_dot_init_scaled_f32_loongsonasx_, nk_load_scaled_bf16x32_loongsonasx_,
                                  nk_dot_update_scaled_bf16x32_loongsonasx_, nk_dot_reduce_scaled_f32_loongsonasx_,
                                  /*depth_simd_dimensions=*/32, /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_loongsonasx_, nk_bf16_t,
                                   nk_dot_operand_scaled_bf16x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                   nk_dot_init_scaled_f32_loongsonasx_, nk_load_scaled_bf16x32_loongsonasx_,
                                   nk_dot_update_scaled_bf16x32_loongsonasx_, nk_dot_reduce_scaled_f32_loongsonasx_,
                                   /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_loongsonasx_, nk_dots_pack_mxfp8e5m2_loongsonasx_,
                                    nk_dots_tile_mxfp8e5m2_loongsonasx_, nk_dots_sumsq_mxfp8e5m2_loongsonasx_,
                                    nk_dots_recompute_mxfp8e5m2_loongsonasx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_loongsonasx_, nk_dot_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_bf16_t, /*normalized=*/0,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_loongsonasx_, nk_dots_pack_mxfp8e5m2_loongsonasx_,
                                       nk_dots_tile_mxfp8e5m2_loongsonasx_, nk_dots_sumsq_mxfp8e5m2_loongsonasx_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_loongsonasx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_bf16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_LOONGSONASX

#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F32
/*  F32 GEMM: depth_simd_dimensions = 8, as 8 f32s span a 256-bit input, accumulated in f64 through
 *  low and high widening. */
nk_define_dots_pack_entries_(f32, loongsonasx, nk_f32_t, nk_f64_t, nk_dots_pack_f32_loongsonasx_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f32, loongsonasx, nk_f64_t, nk_dots_packed_f32_loongsonasx_,
                        nk_dots_symmetric_f32_loongsonasx_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_loongsonasx(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                                nk_size_t b_stride, void *b_packed,
                                                                nk_size_t columns_begin, nk_size_t columns_end,
                                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/2, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b32_loongsonasx_((nk_u32_t const *)b, b_stride, columns_begin, columns_end, depth,
                                            (nk_u32_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_f32_serial_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F64
/* F64 GEMM: depth_simd_dimensions=4 (4 f64s = 256-bit = full LASX register) */
nk_define_dots_pack_entries_(f64, loongsonasx, nk_f64_t, nk_f64_t, nk_dots_pack_f64_loongsonasx_,
                             /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f64, loongsonasx, nk_f64_t, nk_dots_packed_f64_loongsonasx_,
                        nk_dots_symmetric_f64_loongsonasx_)
#endif

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=32 (32 i8s = 256-bit input → i32 accumulation) */
nk_define_dots_pack_entries_(i8, loongsonasx, nk_i8_t, nk_u32_t, nk_dots_pack_i8_loongsonasx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, i8, loongsonasx, nk_i32_t, nk_dots_packed_i8_loongsonasx_,
                        nk_dots_symmetric_i8_loongsonasx_)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=32 (32 u8s = 256-bit input → u32 accumulation) */
nk_define_dots_pack_entries_(u8, loongsonasx, nk_u8_t, nk_u32_t, nk_dots_pack_u8_loongsonasx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u8, loongsonasx, nk_u32_t, nk_dots_packed_u8_loongsonasx_,
                        nk_dots_symmetric_u8_loongsonasx_)
#endif

#if NUMKONG_DTYPE_U1
/* U1 GEMM: depth_simd_dimensions=256 (256 bits = 32 bytes per tile → u32 popcount via XVPCNT.W) */
nk_define_dots_pack_entries_(u1, loongsonasx, nk_u1x8_t, nk_u32_t, nk_dots_pack_u1_loongsonasx_,
                             /*depth_simd_dimensions=*/256, /*dimensions_per_value=*/8, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u1, loongsonasx, nk_u32_t, nk_dots_packed_u1_loongsonasx_,
                        nk_dots_symmetric_u1_loongsonasx_)
#endif

#if NUMKONG_DTYPE_BF16
/* BF16 GEMM: depth_simd_dimensions=16, packed stores raw bf16 (conversion is just an interleave).
 *  Both symmetric and packed use the bf16x16 update which converts inline. */
nk_define_dots_pack_entries_(bf16, loongsonasx, nk_bf16_t, nk_f32_t, nk_dots_pack_bf16_loongsonasx_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, bf16, loongsonasx, nk_f32_t, nk_dots_packed_bf16_loongsonasx_,
                        nk_dots_symmetric_bf16_loongsonasx_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_loongsonasx(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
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
    nk_dots_transpose_rows_b16_loongsonasx_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                            (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_bf16_serial_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F16
/*  F16 GEMM: symmetric uses 256-bit raw f16 tiles, depth_simd_dimensions = 16, with hardware
 *  xvfcvtl and xvfcvth, while packed pre-converts to f32 during packing, depth_simd_dimensions = 8,
 *  since conversion is expensive. */
nk_define_dots_pack_entries_(f16, loongsonasx, nk_f32_t, nk_f32_t, nk_dots_pack_f16_loongsonasx_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f16, loongsonasx, nk_f32_t, nk_dots_packed_f16_loongsonasx_,
                        nk_dots_symmetric_f16_loongsonasx_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_loongsonasx(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                                nk_size_t b_stride, void *b_packed,
                                                                nk_size_t columns_begin, nk_size_t columns_end,
                                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/8, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_f16_to_f32_loongsonasx_(b, b_stride, columns_begin, columns_end, depth,
                                                   packed + columns_begin * values_stride, values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_f16_serial_(b + column, depth, b_stride);
    return nk_success_k;
}
#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_entries_(e2m1, loongsonasx, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_e2m1_loongsonasx_,
                             /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m1, loongsonasx, nk_f32_t, nk_dots_packed_e2m1_loongsonasx_,
                        nk_dots_symmetric_e2m1_loongsonasx_)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_entries_(e2m3, loongsonasx, nk_i8_t, nk_f32_t, nk_dots_pack_e2m3_loongsonasx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m3, loongsonasx, nk_f32_t, nk_dots_packed_e2m3_loongsonasx_,
                        nk_dots_symmetric_e2m3_loongsonasx_)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_entries_(e3m2, loongsonasx, nk_i16_t, nk_f32_t, nk_dots_pack_e3m2_loongsonasx_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e3m2, loongsonasx, nk_f32_t, nk_dots_packed_e3m2_loongsonasx_,
                        nk_dots_symmetric_e3m2_loongsonasx_)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_entries_(e4m3, loongsonasx, nk_bf16_t, nk_f32_t, nk_dots_pack_e4m3_loongsonasx_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e4m3, loongsonasx, nk_f32_t, nk_dots_packed_e4m3_loongsonasx_,
                        nk_dots_symmetric_e4m3_loongsonasx_)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_entries_(e5m2, loongsonasx, nk_bf16_t, nk_f32_t, nk_dots_pack_e5m2_loongsonasx_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e5m2, loongsonasx, nk_f32_t, nk_dots_packed_e5m2_loongsonasx_,
                        nk_dots_symmetric_e5m2_loongsonasx_)
#endif

/*  MX GEMMs: one rebased scale byte per block, staged per call, block partials exact in integers or
 *  summed in F32, one flush per block, one row per register tile */
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, loongsonasx, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_loongsonasx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, loongsonasx, nk_f32_t, nk_dots_packed_mxfp6e2m3_loongsonasx_,
                        nk_dots_symmetric_mxfp6e2m3_loongsonasx_)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_entries_(mxfp6e3m2, loongsonasx, nk_i16_t, nk_f32_t, nk_dots_pack_mxfp6e3m2_loongsonasx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e3m2, loongsonasx, nk_f32_t, nk_dots_packed_mxfp6e3m2_loongsonasx_,
                        nk_dots_symmetric_mxfp6e3m2_loongsonasx_)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_entries_(mxfp8e4m3, loongsonasx, nk_bf16_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_loongsonasx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e4m3, loongsonasx, nk_f32_t, nk_dots_packed_mxfp8e4m3_loongsonasx_,
                        nk_dots_symmetric_mxfp8e4m3_loongsonasx_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_(mxfp8e5m2, loongsonasx, nk_bf16_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_loongsonasx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e5m2, loongsonasx, nk_f32_t, nk_dots_packed_mxfp8e5m2_loongsonasx_,
                        nk_dots_symmetric_mxfp8e5m2_loongsonasx_)
#endif

#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_LOONGSONASX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_
#endif // NUMKONG_ARCH_LOONGARCH64_
#endif // NUMKONG_DOTS_LOONGSONASX_H
