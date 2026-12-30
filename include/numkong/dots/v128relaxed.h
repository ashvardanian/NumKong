/**
 *  @file include/numkong/dots/v128relaxed.h
 *  @author Ash Vardanian
 *  @date March 5, 2026
 *  @brief SIMD-accelerated Batched Dot Products for WASM Relaxed SIMD.
 *
 *  @sa c/numkong/dots.h
 *
 *  Uses relaxed SIMD dot products for integer GEMM. I8 uses 2 × relaxed_dot with bit-split,
 *  b_low + (-128) · b_high. U8 uses 2 × relaxed_dot with signed reinterpretation and b_sums
 *  compensation. E2M3 uses standard single-register state, no correction.
 */
#ifndef NUMKONG_DOTS_V128RELAXED_H
#define NUMKONG_DOTS_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/dot/v128relaxed.h"    // `nk_dot_state_nvfp4x128_v128relaxed_t`
#include "numkong/dots/v128.h"          // `nk_dots_sumsq_i8_v128_`
#include "numkong/dots/serial.h"        // `nk_dots_packed_buffer_header_t`, `nk_define_dots_pack_`
#include "numkong/reduce/v128relaxed.h" // `nk_reduce_moments_contiguous_f32_v128relaxed_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

/** Transposes the 4 × 4 block of 32-bit values in @p rows_u32x4 in place. */
NUMKONG_INLINE void nk_dots_transpose_b32x4x4_v128relaxed_(v128_t *rows_u32x4) {
    v128_t const low_first_u32x4 = wasm_i32x4_shuffle(rows_u32x4[0], rows_u32x4[1], 0, 4, 1, 5);
    v128_t const high_first_u32x4 = wasm_i32x4_shuffle(rows_u32x4[0], rows_u32x4[1], 2, 6, 3, 7);
    v128_t const low_second_u32x4 = wasm_i32x4_shuffle(rows_u32x4[2], rows_u32x4[3], 0, 4, 1, 5);
    v128_t const high_second_u32x4 = wasm_i32x4_shuffle(rows_u32x4[2], rows_u32x4[3], 2, 6, 3, 7);
    rows_u32x4[0] = wasm_i64x2_shuffle(low_first_u32x4, low_second_u32x4, 0, 2);
    rows_u32x4[1] = wasm_i64x2_shuffle(low_first_u32x4, low_second_u32x4, 1, 3);
    rows_u32x4[2] = wasm_i64x2_shuffle(high_first_u32x4, high_second_u32x4, 0, 2);
    rows_u32x4[3] = wasm_i64x2_shuffle(high_first_u32x4, high_second_u32x4, 1, 3);
}

/** Loads @p count of at most 4 32-bit values, zeroing the rest. */
NUMKONG_INLINE v128_t nk_dots_load_b32x4_v128relaxed_(nk_byte_t const *source, nk_size_t count) {
    if (count >= 4) return wasm_v128_load(source);
    if (count == 3) return wasm_v128_load32_lane(source + 8, wasm_v128_load64_zero(source), 2);
    if (count == 2) return wasm_v128_load64_zero(source);
    return count ? wasm_v128_load32_zero(source) : wasm_i32x4_splat(0);
}

/** Loads @p count of at most 4 F16 values widened to F32, zeroing the rest. */
NUMKONG_INLINE v128_t nk_dots_load_f16x4_to_f32x4_v128relaxed_(nk_byte_t const *source, nk_size_t count) {
    nk_b128_vec_t values_vec;
    if (count >= 4) nk_load_f16x4_to_f32x4_v128relaxed_(source, &values_vec);
    else nk_partial_load_f16x4_to_f32x4_v128relaxed_(source, &values_vec, count);
    return values_vec.v128;
}

/** Stores the first @p count of at most 4 32-bit values. */
NUMKONG_INLINE void nk_dots_store_b32x4_v128relaxed_(nk_u32_t *target, v128_t values_u32x4, nk_size_t count) {
    if (count >= 4) wasm_v128_store(target, values_u32x4);
    else if (count == 3)
        wasm_v128_store64_lane(target, values_u32x4, 0), wasm_v128_store32_lane(target + 2, values_u32x4, 2);
    else if (count == 2) wasm_v128_store64_lane(target, values_u32x4, 0);
    else if (count == 1) wasm_v128_store32_lane(target, values_u32x4, 0);
}

/** Writes columns @p columns_begin to @p columns_end of a matrix of @p depth rows of 32-bit values
 *  as rows of @p values_stride values each, zero past @p depth, through 4 × 4 transposes. */
NUMKONG_INLINE void nk_dots_transpose_rows_b32_v128relaxed_(nk_u32_t const *source, nk_size_t source_stride,
                                                            nk_size_t columns_begin, nk_size_t columns_end,
                                                            nk_size_t depth, nk_u32_t *rows, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 4) {
        nk_size_t const block_columns = columns_end - column < 4 ? columns_end - column : 4;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 4) {
            nk_size_t const block_depth = depth - depth_first < 4 ? depth - depth_first : 4;
            v128_t block_u32x4[4];
            for (nk_size_t offset = 0; offset != 4; ++offset)
                block_u32x4[offset] = nk_dots_load_b32x4_v128relaxed_(
                    (nk_byte_t const *)source + (depth_first + (offset < block_depth ? offset : 0)) * source_stride +
                        column * sizeof(nk_u32_t),
                    offset < block_depth ? block_columns : 0);
            nk_dots_transpose_b32x4x4_v128relaxed_(block_u32x4);
            for (nk_size_t offset = 0; offset != block_columns; ++offset)
                nk_dots_store_b32x4_v128relaxed_(rows + (column - columns_begin + offset) * values_stride + depth_first,
                                                 block_u32x4[offset], block_depth);
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

/** Writes columns @p columns_begin to @p columns_end of a matrix of @p depth rows of F16 values as
 *  rows of @p values_stride F32 values each, zero past @p depth, widening each 4 × 4 block as it
 *  loads it before the transpose. */
NUMKONG_INLINE void nk_dots_transpose_rows_f16_to_f32_v128relaxed_(nk_f16_t const *source, nk_size_t source_stride,
                                                                   nk_size_t columns_begin, nk_size_t columns_end,
                                                                   nk_size_t depth, nk_f32_t *rows,
                                                                   nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 4) {
        nk_size_t const block_columns = columns_end - column < 4 ? columns_end - column : 4;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 4) {
            nk_size_t const block_depth = depth - depth_first < 4 ? depth - depth_first : 4;
            v128_t block_f32x4[4];
            for (nk_size_t offset = 0; offset != 4; ++offset)
                block_f32x4[offset] = nk_dots_load_f16x4_to_f32x4_v128relaxed_(
                    (nk_byte_t const *)source + (depth_first + (offset < block_depth ? offset : 0)) * source_stride +
                        column * sizeof(nk_f16_t),
                    offset < block_depth ? block_columns : 0);
            nk_dots_transpose_b32x4x4_v128relaxed_(block_f32x4);
            for (nk_size_t offset = 0; offset != block_columns; ++offset)
                nk_dots_store_b32x4_v128relaxed_(
                    (nk_u32_t *)(rows + (column - columns_begin + offset) * values_stride + depth_first),
                    block_f32x4[offset], block_depth);
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

/*  NVFP4 packs and panels hold codes as doubled signed bytes, every 64 dimensions as 16 even
 *  elements, their 16 odd ones, and the same for the next 16 code bytes, so plain loads fill the
 *  streaming kit's 128-value operand, and one raw UE4M3 byte per block, which the loader decodes.
 *  A panels share the layout. */
#pragma region Block Scaled Floats

/** 32 code bytes, 64 elements, as doubled signed bytes in the kit's register order. */
NUMKONG_INLINE void nk_load_e2m1x64_to_i8x64_v128relaxed_(void const *codes, nk_b512_vec_t *destination) {
    v128_t const lut_i8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    v128_t const nibble_mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t const first_u8x16 = wasm_v128_load(codes);
    v128_t const second_u8x16 = wasm_v128_load((nk_u8_t const *)codes + 16);
    wasm_v128_store(destination->u8s,
                    wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_v128_and(first_u8x16, nibble_mask_u8x16)));
    wasm_v128_store(destination->u8s + 16, wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_u8x16_shr(first_u8x16, 4)));
    wasm_v128_store(destination->u8s + 32,
                    wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_v128_and(second_u8x16, nibble_mask_u8x16)));
    wasm_v128_store(destination->u8s + 48, wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_u8x16_shr(second_u8x16, 4)));
}

/** The first @p n code bytes of a 64-element step, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m1x64_to_i8x64_v128relaxed_(void const *codes, nk_b512_vec_t *destination,
                                                                  nk_size_t n) {
    nk_b128_vec_t codes_vec[2];
    nk_partial_load_b8x16_v128_(codes, &codes_vec[0], n < 16 ? n : 16);
    nk_partial_load_b8x16_v128_((nk_u8_t const *)codes + 16, &codes_vec[1], n > 16 ? n - 16 : 0);
    nk_load_e2m1x64_to_i8x64_v128relaxed_(codes_vec, destination);
}

NUMKONG_INLINE void nk_store_i8x64_v128relaxed_(nk_b512_vec_t const *source, void *destination) {
    nk_u8_t *bytes = (nk_u8_t *)destination;
    wasm_v128_store(bytes, wasm_v128_load(source->u8s));
    wasm_v128_store(bytes + 16, wasm_v128_load(source->u8s + 16));
    wasm_v128_store(bytes + 32, wasm_v128_load(source->u8s + 32));
    wasm_v128_store(bytes + 48, wasm_v128_load(source->u8s + 48));
}

/** Stores the quarters holding lanes of the first @p n code bytes, low nibbles of each 16 bytes
 *  then high ones, each whole: its lanes past @p n hold the zeros missing codes decode to. */
NUMKONG_INLINE void nk_partial_store_i8x64_v128relaxed_(nk_b512_vec_t const *source, void *destination, nk_size_t n) {
    nk_u8_t *bytes = (nk_u8_t *)destination;
    wasm_v128_store(bytes, wasm_v128_load(source->u8s));
    wasm_v128_store(bytes + 16, wasm_v128_load(source->u8s + 16));
    if (n <= 16) return;
    wasm_v128_store(bytes + 32, wasm_v128_load(source->u8s + 32));
    wasm_v128_store(bytes + 48, wasm_v128_load(source->u8s + 48));
}

/** Element @p index of an NVFP4 pack row in this layout, exactly, for the exact path. */
NUMKONG_INLINE nk_f32_t nk_e2m1_pack_load_f32_v128relaxed_(nk_u8_t const *row, nk_size_t index) {
    nk_size_t const within = index % 64, code = within / 2;
    nk_i8_t const *lanes = (nk_i8_t const *)row;
    return 0.5f * lanes[index - within + code / 16 * 32 + (within & 1) * 16 + code % 16];
}

nk_define_dots_recompute_block_scaled_(nk_dots_recompute_nvfp4_v128relaxed_, nk_nvfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_pack_load_f32_v128relaxed_, nk_ue4m3_split_serial_, /*block_size=*/16)

/** One 128-element step of a pack or panel, @p offset in dims, into the kit's operand. */
NUMKONG_INLINE void nk_load_scaled_nvfp4x128_v128relaxed_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                          nk_dot_operand_nvfp4x128_v128relaxed_t *destination) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    destination->low_i8x16[0] = wasm_v128_load(source), destination->high_i8x16[0] = wasm_v128_load(source + 16);
    destination->low_i8x16[1] = wasm_v128_load(source + 32), destination->high_i8x16[1] = wasm_v128_load(source + 48);
    destination->low_i8x16[2] = wasm_v128_load(source + 64), destination->high_i8x16[2] = wasm_v128_load(source + 80);
    destination->low_i8x16[3] = wasm_v128_load(source + 96), destination->high_i8x16[3] = wasm_v128_load(source + 112);
    // Staged scales sit right before the scale bytes, last block first
    nk_f32_t const *staged = (nk_f32_t const *)(scales - sizeof(nk_f32_t) * (offset / 16 + 8));
    v128_t const lift_f32x4 = wasm_f32x4_splat(0x1p-8f);
    v128_t const later_f32x4 = wasm_v128_load(staged), earlier_f32x4 = wasm_v128_load(staged + 4);
    destination->scales_f32x4[0] = wasm_f32x4_mul(wasm_i32x4_shuffle(earlier_f32x4, earlier_f32x4, 3, 2, 1, 0),
                                                  lift_f32x4);
    destination->scales_f32x4[1] = wasm_f32x4_mul(wasm_i32x4_shuffle(later_f32x4, later_f32x4, 3, 2, 1, 0), lift_f32x4);
}

/** Starts a sum at @p seed, the partial an earlier depth chunk stored, held at 2⁻¹⁴ as the kit
 *  holds its sums. */
NUMKONG_INLINE void nk_dot_init_scaled_nvfp4x128_v128relaxed_(nk_dot_state_nvfp4x128_v128relaxed_t *state,
                                                              nk_f32_t seed) {
    state->sum_f32x4 = wasm_f32x4_make(seed * 0x1p-14f, 0, 0, 0);
}

NUMKONG_INLINE void nk_dot_update_scaled_nvfp4x128_v128relaxed_(nk_dot_state_nvfp4x128_v128relaxed_t *state,
                                                                nk_dot_operand_nvfp4x128_v128relaxed_t a,
                                                                nk_dot_operand_nvfp4x128_v128relaxed_t b) {
    nk_dot_update_nvfp4x128_v128relaxed(state, a, b, 0, 128);
}

NUMKONG_INLINE void nk_dot_reduce_scaled_nvfp4x128_v128relaxed_(                                              //
    nk_dot_state_nvfp4x128_v128relaxed_t const *state_a, nk_dot_state_nvfp4x128_v128relaxed_t const *state_b, //
    nk_dot_state_nvfp4x128_v128relaxed_t const *state_c, nk_dot_state_nvfp4x128_v128relaxed_t const *state_d, //
    nk_b128_vec_t *result) {
    nk_dot_finalize_nvfp4x128_v128relaxed(state_a, state_b, state_c, state_d, 0, result);
}

/*  MX operands of one block of a pack or panel: E2M3 bytes times eight, E3M2 halfwords times
 *  sixteen, or FP8 values held as BF16, each with its block's staged scale in every lane; updates
 *  sum a block exactly or in F32 and flush it once with the scale product. */

/** 16 E2M3 codes as their values times eight in signed bytes, for packs and panels to store. */
NUMKONG_INLINE void nk_load_e2m3x16_to_i8x16_v128relaxed_(void const *source, nk_b128_vec_t *destination) {
    v128_t const codes_u8x16 = wasm_v128_load(source);
    v128_t const low_lut_i8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    v128_t const high_lut_i8x16 = wasm_i8x16_const(16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60);
    v128_t const index_u8x16 = wasm_v128_and(codes_u8x16, wasm_u8x16_splat(0x0F));
    v128_t const magnitude_i8x16 = wasm_v128_bitselect(
        wasm_i8x16_relaxed_swizzle(high_lut_i8x16, index_u8x16), wasm_i8x16_relaxed_swizzle(low_lut_i8x16, index_u8x16),
        wasm_i8x16_ne(wasm_v128_and(codes_u8x16, wasm_u8x16_splat(0x10)), wasm_i8x16_splat(0)));
    destination->v128 = wasm_v128_bitselect(
        wasm_i8x16_neg(magnitude_i8x16), magnitude_i8x16,
        wasm_i8x16_ne(wasm_v128_and(codes_u8x16, wasm_u8x16_splat(0x20)), wasm_i8x16_splat(0)));
}

/** The first @p n of 16 E2M3 codes, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m3x16_to_i8x16_v128relaxed_(void const *source, nk_b128_vec_t *destination,
                                                                  nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_v128_(source, &codes_vec, n);
    nk_load_e2m3x16_to_i8x16_v128relaxed_(&codes_vec, destination);
}

/** One MX block of 32 E2M3 values times eight as signed bytes. */
typedef struct nk_dot_operand_scaled_e2m3x32_v128relaxed_t {
    v128_t values_i8x16[2];
    v128_t scales_f32x4;
} nk_dot_operand_scaled_e2m3x32_v128relaxed_t;

/** One MX block of 32 E3M2 values times sixteen as signed halfwords. */
typedef struct nk_dot_operand_scaled_e3m2x32_v128relaxed_t {
    v128_t values_i16x8[4];
    v128_t scales_f32x4;
} nk_dot_operand_scaled_e3m2x32_v128relaxed_t;

/** One MX block of 32 FP8 values widened from BF16 to F32. */
typedef struct nk_dot_operand_scaled_f32x32_v128relaxed_t {
    v128_t values_f32x4[8];
    v128_t scales_f32x4;
} nk_dot_operand_scaled_f32x32_v128relaxed_t;

/** Block partials times their scale products, in F32 lanes. */
typedef struct nk_dot_state_scaled_f32_v128relaxed_t {
    v128_t sum_f32x4;
} nk_dot_state_scaled_f32_v128relaxed_t;

NUMKONG_INLINE void nk_load_scaled_mxfp6e2m3x32_v128relaxed_(void const *values, nk_u8_t const *scales,
                                                             nk_size_t offset,
                                                             nk_dot_operand_scaled_e2m3x32_v128relaxed_t *destination) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    destination->values_i8x16[0] = wasm_v128_load(source), destination->values_i8x16[1] = wasm_v128_load(source + 16);
    destination->scales_f32x4 = wasm_f32x4_splat(nk_f32_staged_scale_(scales, offset / 32));
}

NUMKONG_INLINE void nk_load_scaled_mxfp6e3m2x32_v128relaxed_(void const *values, nk_u8_t const *scales,
                                                             nk_size_t offset,
                                                             nk_dot_operand_scaled_e3m2x32_v128relaxed_t *destination) {
    nk_i16_t const *source = (nk_i16_t const *)values + offset;
    destination->values_i16x8[0] = wasm_v128_load(source), destination->values_i16x8[1] = wasm_v128_load(source + 8);
    destination->values_i16x8[2] = wasm_v128_load(source + 16),
    destination->values_i16x8[3] = wasm_v128_load(source + 24);
    destination->scales_f32x4 = wasm_f32x4_splat(nk_f32_staged_scale_(scales, offset / 32));
}

/** One MX block of an FP8 pack or panel held as BF16, E4M3 and E5M2 alike, widened by a shift. */
NUMKONG_INLINE void nk_load_scaled_bf16x32_v128relaxed_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                        nk_dot_operand_scaled_f32x32_v128relaxed_t *destination) {
    nk_u16_t const *source = (nk_u16_t const *)values + offset;
    v128_t const first_u16x8 = wasm_v128_load(source), second_u16x8 = wasm_v128_load(source + 8);
    v128_t const third_u16x8 = wasm_v128_load(source + 16), fourth_u16x8 = wasm_v128_load(source + 24);
    destination->values_f32x4[0] = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(first_u16x8), 16);
    destination->values_f32x4[1] = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(first_u16x8), 16);
    destination->values_f32x4[2] = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(second_u16x8), 16);
    destination->values_f32x4[3] = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(second_u16x8), 16);
    destination->values_f32x4[4] = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(third_u16x8), 16);
    destination->values_f32x4[5] = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(third_u16x8), 16);
    destination->values_f32x4[6] = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(fourth_u16x8), 16);
    destination->values_f32x4[7] = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(fourth_u16x8), 16);
    destination->scales_f32x4 = wasm_f32x4_splat(nk_f32_staged_scale_(scales, offset / 32));
}

/** One 128-element step of an MXFP4 pack or panel, @p offset in dims, into the NVFP4 kit's operand:
 *  each block's staged scale, halved for the doubled codes, fills the two slots of its halves. */
NUMKONG_INLINE void nk_load_scaled_mxfp4x128_v128relaxed_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                          nk_dot_operand_nvfp4x128_v128relaxed_t *destination) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    // Staged scales sit right before the scale bytes, last block first
    v128_t const staged_f32x4 = wasm_v128_load(scales - sizeof(nk_f32_t) * (offset / 32 + 4));
    v128_t const half_f32x4 = wasm_f32x4_splat(0.5f);
    destination->low_i8x16[0] = wasm_v128_load(source), destination->high_i8x16[0] = wasm_v128_load(source + 16);
    destination->low_i8x16[1] = wasm_v128_load(source + 32), destination->high_i8x16[1] = wasm_v128_load(source + 48);
    destination->low_i8x16[2] = wasm_v128_load(source + 64), destination->high_i8x16[2] = wasm_v128_load(source + 80);
    destination->low_i8x16[3] = wasm_v128_load(source + 96), destination->high_i8x16[3] = wasm_v128_load(source + 112);
    destination->scales_f32x4[0] = wasm_f32x4_mul(wasm_i32x4_shuffle(staged_f32x4, staged_f32x4, 3, 3, 2, 2),
                                                  half_f32x4);
    destination->scales_f32x4[1] = wasm_f32x4_mul(wasm_i32x4_shuffle(staged_f32x4, staged_f32x4, 1, 1, 0, 0),
                                                  half_f32x4);
}

/** Starts an MXFP4 sum at @p seed, the partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_mxfp4x128_v128relaxed_(nk_dot_state_nvfp4x128_v128relaxed_t *state,
                                                              nk_f32_t seed) {
    state->sum_f32x4 = wasm_f32x4_make(seed, 0, 0, 0);
}

/** Four MXFP4 sums with their lanes added; halved scales already took the doubled codes back. */
NUMKONG_INLINE void nk_dot_reduce_scaled_mxfp4x128_v128relaxed_(                                              //
    nk_dot_state_nvfp4x128_v128relaxed_t const *state_a, nk_dot_state_nvfp4x128_v128relaxed_t const *state_b, //
    nk_dot_state_nvfp4x128_v128relaxed_t const *state_c, nk_dot_state_nvfp4x128_v128relaxed_t const *state_d, //
    nk_b128_vec_t *result) {
    result->f32s[0] = nk_reduce_add_f32x4_v128_(state_a->sum_f32x4);
    result->f32s[1] = nk_reduce_add_f32x4_v128_(state_b->sum_f32x4);
    result->f32s[2] = nk_reduce_add_f32x4_v128_(state_c->sum_f32x4);
    result->f32s[3] = nk_reduce_add_f32x4_v128_(state_d->sum_f32x4);
}

/** Starts an F32 sum at @p seed, the raw partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_f32_v128relaxed_(nk_dot_state_scaled_f32_v128relaxed_t *state, nk_f32_t seed) {
    state->sum_f32x4 = wasm_f32x4_make(seed, 0, 0, 0);
}

/** Four F32 sums with their lanes added. */
NUMKONG_INLINE void nk_dot_reduce_scaled_f32_v128relaxed_(                                                      //
    nk_dot_state_scaled_f32_v128relaxed_t const *state_a, nk_dot_state_scaled_f32_v128relaxed_t const *state_b, //
    nk_dot_state_scaled_f32_v128relaxed_t const *state_c, nk_dot_state_scaled_f32_v128relaxed_t const *state_d, //
    nk_b128_vec_t *result) {
    result->f32s[0] = nk_reduce_add_f32x4_v128_(state_a->sum_f32x4);
    result->f32s[1] = nk_reduce_add_f32x4_v128_(state_b->sum_f32x4);
    result->f32s[2] = nk_reduce_add_f32x4_v128_(state_c->sum_f32x4);
    result->f32s[3] = nk_reduce_add_f32x4_v128_(state_d->sum_f32x4);
}

/** One E2M3 block: the relaxed dot takes 7-bit magnitudes on its right, so B's signs move onto A;
 *  the 64 the two lifts put in comes back out after the scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_e2m3x32_v128relaxed_(nk_dot_state_scaled_f32_v128relaxed_t *state,
                                                              nk_dot_operand_scaled_e2m3x32_v128relaxed_t a,
                                                              nk_dot_operand_scaled_e2m3x32_v128relaxed_t b) {
    v128_t const zero_i8x16 = wasm_i8x16_splat(0);
    v128_t const first_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_bitselect(wasm_i8x16_neg(a.values_i8x16[0]), a.values_i8x16[0],
                            wasm_i8x16_lt(b.values_i8x16[0], zero_i8x16)),
        wasm_i8x16_abs(b.values_i8x16[0]), wasm_i32x4_splat(0));
    v128_t const sums_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_bitselect(wasm_i8x16_neg(a.values_i8x16[1]), a.values_i8x16[1],
                            wasm_i8x16_lt(b.values_i8x16[1], zero_i8x16)),
        wasm_i8x16_abs(b.values_i8x16[1]), first_i32x4);
    v128_t const scales_f32x4 = wasm_f32x4_mul(wasm_f32x4_mul(a.scales_f32x4, b.scales_f32x4),
                                               wasm_f32x4_splat(0x1p-6f));
    state->sum_f32x4 = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(sums_i32x4), scales_f32x4, state->sum_f32x4);
}

/** One E3M2 block: halfword dot pairs reach 401,408 and each lane's four pairs stay exact in F32;
 *  the 256 the two lifts put in comes back out after the scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_e3m2x32_v128relaxed_(nk_dot_state_scaled_f32_v128relaxed_t *state,
                                                              nk_dot_operand_scaled_e3m2x32_v128relaxed_t a,
                                                              nk_dot_operand_scaled_e3m2x32_v128relaxed_t b) {
    v128_t const first_i32x4 = wasm_i32x4_add(wasm_i32x4_dot_i16x8(a.values_i16x8[0], b.values_i16x8[0]),
                                              wasm_i32x4_dot_i16x8(a.values_i16x8[1], b.values_i16x8[1]));
    v128_t const second_i32x4 = wasm_i32x4_add(wasm_i32x4_dot_i16x8(a.values_i16x8[2], b.values_i16x8[2]),
                                               wasm_i32x4_dot_i16x8(a.values_i16x8[3], b.values_i16x8[3]));
    v128_t const scales_f32x4 = wasm_f32x4_mul(wasm_f32x4_mul(a.scales_f32x4, b.scales_f32x4),
                                               wasm_f32x4_splat(0x1p-8f));
    state->sum_f32x4 = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(wasm_i32x4_add(first_i32x4, second_i32x4)),
                                               scales_f32x4, state->sum_f32x4);
}

/** One FP8 block summed in F32 and flushed once with its scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_f32x32_v128relaxed_(nk_dot_state_scaled_f32_v128relaxed_t *state,
                                                             nk_dot_operand_scaled_f32x32_v128relaxed_t a,
                                                             nk_dot_operand_scaled_f32x32_v128relaxed_t b) {
    v128_t first_f32x4 = wasm_f32x4_mul(a.values_f32x4[0], b.values_f32x4[0]);
    v128_t second_f32x4 = wasm_f32x4_mul(a.values_f32x4[1], b.values_f32x4[1]);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[2], b.values_f32x4[2], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[3], b.values_f32x4[3], second_f32x4);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[4], b.values_f32x4[4], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[5], b.values_f32x4[5], second_f32x4);
    first_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[6], b.values_f32x4[6], first_f32x4);
    second_f32x4 = wasm_f32x4_relaxed_madd(a.values_f32x4[7], b.values_f32x4[7], second_f32x4);
    state->sum_f32x4 = wasm_f32x4_relaxed_madd(wasm_f32x4_add(first_f32x4, second_f32x4),
                                               wasm_f32x4_mul(a.scales_f32x4, b.scales_f32x4), state->sum_f32x4);
}

/*  Elements of MX pack rows, exactly, for the exact paths: E2M3 bytes times eight and E3M2
 *  halfwords times sixteen in element order, and FP8 values held as BF16. */

NUMKONG_INLINE nk_f32_t nk_e2m3_pack_load_f32_v128relaxed_(nk_u8_t const *row, nk_size_t index) {
    nk_i8_t const *values = (nk_i8_t const *)row;
    return 0.125f * values[index];
}

NUMKONG_INLINE nk_f32_t nk_e3m2_pack_load_f32_v128relaxed_(nk_u8_t const *row, nk_size_t index) {
    return 0.0625f * (nk_i16_t)(*(nk_u16_unaligned_t const *)(row + index * sizeof(nk_i16_t)));
}

NUMKONG_INLINE nk_f32_t nk_bf16_load_f32_v128relaxed_(nk_u8_t const *row, nk_size_t index) {
    nk_fui32_t widened;
    widened.u = (nk_u32_t) * (nk_u16_unaligned_t const *)(row + index * sizeof(nk_bf16_t)) << 16;
    return widened.f;
}

nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp4_v128relaxed_, nk_mxfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_pack_load_f32_v128relaxed_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e2m3_v128relaxed_, nk_mxfp6e2m3_k,
                                       nk_e2m3_load_f32_serial_, nk_e2m3_pack_load_f32_v128relaxed_,
                                       nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e3m2_v128relaxed_, nk_mxfp6e3m2_k,
                                       nk_e3m2_load_f32_serial_, nk_e3m2_pack_load_f32_v128relaxed_,
                                       nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e4m3_v128relaxed_, nk_mxfp8e4m3_k,
                                       nk_e4m3_load_f32_serial_, nk_bf16_load_f32_v128relaxed_, nk_ue8m0_split_serial_,
                                       /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e5m2_v128relaxed_, nk_mxfp8e5m2_k,
                                       nk_e5m2_load_f32_serial_, nk_bf16_load_f32_v128relaxed_, nk_ue8m0_split_serial_,
                                       /*block_size=*/32)

#pragma endregion Block Scaled Floats

#pragma region Norms

NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f64_v128relaxed_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f64_v128_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f32_v128relaxed_(nk_f32_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f32_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_f16_v128relaxed_(nk_f16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f16_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_bf16_v128relaxed_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_bf16_v128_(data, count, &sum, &sumsq);
    nk_reduce_moments_recompute_bf16_serial_(data, count, sizeof(nk_bf16_t), &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e4m3_v128relaxed_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e4m3_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e5m2_v128relaxed_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e5m2_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m3_v128relaxed_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e2m3_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e3m2_v128relaxed_(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e3m2_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

/** Sum of squares of @p count F16 values already widened in @p widened, summed in the order
 *  @c nk_reduce_moments_contiguous_f16_v128relaxed_ sums the F16 values themselves. */
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_widened_f16_v128relaxed_(nk_f32_t const *widened, nk_size_t count) {
    v128_t sumsq_f32x4 = wasm_f32x4_splat(0);
    nk_size_t index = 0;
    for (; index + 4 <= count; index += 4) {
        v128_t const values_f32x4 = wasm_v128_load(widened + index);
        sumsq_f32x4 = wasm_f32x4_relaxed_madd(values_f32x4, values_f32x4, sumsq_f32x4);
    }
    nk_f32_t sumsq = nk_reduce_add_f32x4_v128_(sumsq_f32x4);
    for (; index < count; ++index) sumsq += widened[index] * widened[index];
    return sumsq;
}

#pragma endregion Norms

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_I8
nk_define_dots_pack_(nk_dots_pack_i8_v128relaxed_, nk_i8_k, nk_i8_t, nk_i8_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_store_b128_v128_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_i8_v128_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_i8_v128relaxed_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b128_vec_t,
                     nk_dot_state_i8x16_v128relaxed_t, nk_b128_vec_t, nk_dot_init_i8x16_v128relaxed, nk_load_b128_v128_,
                     nk_partial_load_b8x16_serial_, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                     nk_dot_update_i8x16_v128relaxed, nk_dot_finalize_i8x16_v128relaxed, nk_store_b128_v128_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_i8_v128relaxed_, nk_dots_tile_i8_v128relaxed_, nk_i8_t, nk_i8_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i8_v128relaxed_, nk_dots_tile_i8_v128relaxed_, nk_dots_sums_none_serial_,
                          nk_i8_t, nk_i32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_pack_compensated_(nk_dots_pack_u8_v128relaxed_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t,
                                 nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_store_b128_v128_,
                                 nk_partial_store_b8x16_serial_, nk_dots_moments_u8_v128_, /*simd_width=*/16,
                                 /*dimensions_per_value=*/1)
nk_define_dots_tile_compensated_(nk_dots_tile_u8_v128relaxed_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t,
                                 nk_dot_state_u8x16_v128relaxed_t, nk_b128_vec_t, nk_dot_init_u8x16_v128relaxed,
                                 nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_load_b128_v128_,
                                 nk_partial_load_b8x16_serial_, nk_dot_update_u8x16_v128relaxed,
                                 nk_dot_finalize_u8x16_v128relaxed, nk_store_b128_v128_, nk_partial_load_b32x4_serial_,
                                 /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_u8_v128relaxed_, nk_dots_tile_u8_v128relaxed_, nk_u8_t, nk_u8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u8_v128relaxed_, nk_dots_tile_u8_v128relaxed_, nk_dots_moments_u8_v128_,
                          nk_u8_t, nk_u32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_(nk_dots_pack_e2m3_v128relaxed_, nk_e2m3_k, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_store_b128_v128_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m3_v128relaxed_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e2m3_v128relaxed_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e2m3x16_v128relaxed_t, nk_b128_vec_t, nk_dot_init_e2m3x16_v128relaxed,
                     nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_load_b128_v128_,
                     nk_partial_load_b8x16_serial_, nk_dot_update_e2m3x16_v128relaxed,
                     nk_dot_finalize_e2m3x16_v128relaxed, nk_store_b128_v128_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e2m3_v128relaxed_, nk_dots_tile_e2m3_v128relaxed_, nk_e2m3_t, nk_e2m3_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m3_v128relaxed_, nk_dots_tile_e2m3_v128relaxed_,
                          nk_dots_sums_none_serial_, nk_e2m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_(nk_dots_pack_e2m1_v128relaxed_, nk_e2m1_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_store_b128_v128_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_e2m1_v128relaxed_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e2m1x32_v128relaxed_t, nk_b128_vec_t, nk_dot_init_e2m1x32_v128relaxed,
                     nk_load_b128_v128_, nk_partial_load_b4x32_serial_, nk_load_b128_v128_,
                     nk_partial_load_b4x32_serial_, nk_dot_update_e2m1x32_v128relaxed,
                     nk_dot_finalize_e2m1x32_v128relaxed, nk_store_b128_v128_, /*depth_simd_dimensions=*/32,
                     /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_e2m1_v128relaxed_, nk_dots_tile_e2m1_v128relaxed_, nk_e2m1x2_t, nk_e2m1x2_t,
                       nk_f32_t, /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m1_v128relaxed_, nk_dots_tile_e2m1_v128relaxed_,
                          nk_dots_sums_none_serial_, nk_e2m1x2_t, nk_f32_t, /*dimensions_per_value=*/2,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_(nk_dots_pack_e3m2_v128relaxed_, nk_e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e3m2x16_to_i16x16_v128relaxed_, nk_partial_load_e3m2x16_to_i16x16_v128relaxed_,
                     nk_store_b256_v128_, nk_partial_store_b16x16_serial_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e3m2_v128relaxed_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e3m2_v128relaxed_, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e3m2x16_v128relaxed_t, nk_b128_vec_t, nk_dot_init_e3m2x16_v128relaxed,
                     nk_load_e3m2x16_to_i16x16_v128relaxed_, nk_partial_load_e3m2x16_to_i16x16_v128relaxed_,
                     nk_load_b256_v128_, nk_partial_load_b16x16_serial_, nk_dot_update_e3m2x16_v128relaxed,
                     nk_dot_finalize_e3m2x16_v128relaxed, nk_store_b128_v128_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e3m2_v128relaxed_, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e3m2x16_v128relaxed_t, nk_b128_vec_t, nk_dot_init_e3m2x16_v128relaxed,
                     nk_load_e3m2x16_to_i16x16_v128relaxed_, nk_partial_load_e3m2x16_to_i16x16_v128relaxed_,
                     nk_load_e3m2x16_to_i16x16_v128relaxed_, nk_partial_load_e3m2x16_to_i16x16_v128relaxed_,
                     nk_dot_update_e3m2x16_v128relaxed, nk_dot_finalize_e3m2x16_v128relaxed, nk_store_b128_v128_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e3m2_v128relaxed_, nk_dots_tile_e3m2_v128relaxed_, nk_e3m2_t, nk_i16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e3m2_v128relaxed_, nk_dots_tile_symmetric_e3m2_v128relaxed_,
                          nk_dots_sums_none_serial_, nk_e3m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_(nk_dots_pack_bf16_v128relaxed_, nk_bf16_k, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_v128_, nk_partial_load_b16x8_serial_, nk_store_b128_v128_,
                     nk_partial_store_b16x8_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_bf16_v128relaxed_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_bf16_v128relaxed_, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_bf16x8_v128relaxed_t, nk_b128_vec_t, nk_dot_init_bf16x8_v128relaxed,
                     nk_load_b128_v128_, nk_partial_load_b16x8_serial_, nk_load_b128_v128_,
                     nk_partial_load_b16x8_serial_, nk_dot_update_bf16x8_v128relaxed,
                     nk_dot_finalize_bf16x8_v128relaxed, nk_store_b128_v128_, /*depth_simd_dimensions=*/8,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_bf16_v128relaxed_, nk_dots_tile_bf16_v128relaxed_, nk_bf16_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_bf16_v128relaxed_, nk_dots_tile_bf16_v128relaxed_,
                          nk_dots_sums_none_serial_, nk_bf16_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_pack_(nk_dots_pack_f16_v128relaxed_, nk_f16_k, nk_f16_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_f16x4_to_f32x4_v128relaxed_, nk_partial_load_f16x4_to_f32x4_v128relaxed_,
                     nk_store_b128_v128_, nk_partial_store_b32x4_serial_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_f16_v128relaxed_, /*simd_width=*/4, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f16_v128relaxed_, nk_f16_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_through_f32x4_v128relaxed_t_, nk_b128_vec_t, nk_dot_init_through_f32x4_v128relaxed_,
                     nk_load_f16x4_to_f32x4_v128relaxed_, nk_partial_load_f16x4_to_f32x4_v128relaxed_,
                     nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_dot_update_through_f32x4_v128relaxed_,
                     nk_dot_finalize_through_f32x4_v128relaxed_, nk_store_b128_v128_, /*depth_simd_dimensions=*/4,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_f16_v128relaxed_, nk_f16_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_through_f32x4_v128relaxed_t_, nk_b128_vec_t, nk_dot_init_through_f32x4_v128relaxed_,
                     nk_load_f16x4_to_f32x4_v128relaxed_, nk_partial_load_f16x4_to_f32x4_v128relaxed_,
                     nk_load_f16x4_to_f32x4_v128relaxed_, nk_partial_load_f16x4_to_f32x4_v128relaxed_,
                     nk_dot_update_through_f32x4_v128relaxed_, nk_dot_finalize_through_f32x4_v128relaxed_,
                     nk_store_b128_v128_, /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f16_v128relaxed_, nk_dots_tile_f16_v128relaxed_, nk_f16_t, nk_f32_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f16_v128relaxed_, nk_dots_tile_symmetric_f16_v128relaxed_,
                          nk_dots_sums_none_serial_, nk_f16_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F32
nk_define_dots_pack_(nk_dots_pack_f32_v128relaxed_, nk_f32_k, nk_f32_t, nk_f32_t, nk_f64_t, nk_b128_vec_t,
                     nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                     nk_partial_store_b32x4_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f32_v128relaxed_,
                     /*simd_width=*/4, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f32_v128relaxed_, nk_f32_t, nk_f32_t, nk_f64_t, nk_b64_vec_t,
                     nk_dot_state_f32x2_v128relaxed_t, nk_b256_vec_t, nk_dot_init_f32x2_v128relaxed,
                     nk_load_b64_serial_, nk_partial_load_b32x2_serial_, nk_load_b64_serial_,
                     nk_partial_load_b32x2_serial_, nk_dot_update_f32x2_v128relaxed, nk_dot_finalize_f32x2_v128relaxed,
                     nk_store_b256_v128_, /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f32_v128relaxed_, nk_dots_tile_f32_v128relaxed_, nk_f32_t, nk_f32_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f32_v128relaxed_, nk_dots_tile_f32_v128relaxed_, nk_dots_sums_none_serial_,
                          nk_f32_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F64
nk_define_dots_pack_(nk_dots_pack_f64_v128relaxed_, nk_f64_k, nk_f64_t, nk_f64_t, nk_f64_t, nk_b128_vec_t,
                     nk_load_b128_v128_, nk_partial_load_b64x2_serial_, nk_store_b128_v128_,
                     nk_partial_store_b64x2_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f64_v128relaxed_,
                     /*simd_width=*/2, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f64_v128relaxed_, nk_f64_t, nk_f64_t, nk_f64_t, nk_b128_vec_t,
                     nk_dot_state_f64x2_v128relaxed_t, nk_b256_vec_t, nk_dot_init_f64x2_v128relaxed, nk_load_b128_v128_,
                     nk_partial_load_b64x2_serial_, nk_load_b128_v128_, nk_partial_load_b64x2_serial_,
                     nk_dot_update_f64x2_v128relaxed, nk_dot_finalize_f64x2_v128relaxed, nk_store_b256_v128_,
                     /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f64_v128relaxed_, nk_dots_tile_f64_v128relaxed_, nk_f64_t, nk_f64_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f64_v128relaxed_, nk_dots_tile_f64_v128relaxed_, nk_dots_sums_none_serial_,
                          nk_f64_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_(nk_dots_pack_e4m3_v128relaxed_, nk_e4m3_k, nk_e4m3_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e4m3x8_to_bf16x8_v128relaxed_, nk_partial_load_e4m3x8_to_bf16x8_v128relaxed_,
                     nk_store_b128_v128_, nk_partial_store_b16x8_serial_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e4m3_v128relaxed_, /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e4m3_v128relaxed_, nk_e4m3_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e4m3x4_v128relaxed_t, nk_b128_vec_t, nk_dot_init_through_f32x4_v128relaxed_,
                     nk_load_e4m3x8_to_f32x8_v128relaxed_, nk_partial_load_e4m3x8_to_f32x8_v128relaxed_,
                     nk_load_bf16x8_to_f32x8_v128relaxed_, nk_partial_load_bf16x8_to_f32x8_v128relaxed_,
                     nk_dot_update_through_f32x8_v128relaxed_, nk_dot_finalize_through_f32x4_v128relaxed_,
                     nk_store_b128_v128_, /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e4m3_v128relaxed_, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e4m3x4_v128relaxed_t, nk_b128_vec_t, nk_dot_init_through_f32x4_v128relaxed_,
                     nk_load_e4m3x4_to_f32x4_v128relaxed_, nk_partial_load_e4m3x4_to_f32x4_v128relaxed_,
                     nk_load_e4m3x4_to_f32x4_v128relaxed_, nk_partial_load_e4m3x4_to_f32x4_v128relaxed_,
                     nk_dot_update_through_f32x4_v128relaxed_, nk_dot_finalize_through_f32x4_v128relaxed_,
                     nk_store_b128_v128_, /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e4m3_v128relaxed_, nk_dots_tile_e4m3_v128relaxed_, nk_e4m3_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e4m3_v128relaxed_, nk_dots_tile_symmetric_e4m3_v128relaxed_,
                          nk_dots_sums_none_serial_, nk_e4m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_(nk_dots_pack_e5m2_v128relaxed_, nk_e5m2_k, nk_e5m2_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e5m2x8_to_bf16x8_v128relaxed_, nk_partial_load_e5m2x8_to_bf16x8_v128relaxed_,
                     nk_store_b128_v128_, nk_partial_store_b16x8_serial_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e5m2_v128relaxed_, /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e5m2_v128relaxed_, nk_e5m2_t, nk_bf16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e5m2x4_v128relaxed_t, nk_b128_vec_t, nk_dot_init_through_f32x4_v128relaxed_,
                     nk_load_e5m2x8_to_f32x8_v128relaxed_, nk_partial_load_e5m2x8_to_f32x8_v128relaxed_,
                     nk_load_bf16x8_to_f32x8_v128relaxed_, nk_partial_load_bf16x8_to_f32x8_v128relaxed_,
                     nk_dot_update_through_f32x8_v128relaxed_, nk_dot_finalize_through_f32x4_v128relaxed_,
                     nk_store_b128_v128_, /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e5m2_v128relaxed_, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e5m2x4_v128relaxed_t, nk_b128_vec_t, nk_dot_init_through_f32x4_v128relaxed_,
                     nk_load_e5m2x4_to_f32x4_v128_, nk_partial_load_e5m2x4_to_f32x4_v128_,
                     nk_load_e5m2x4_to_f32x4_v128_, nk_partial_load_e5m2x4_to_f32x4_v128_,
                     nk_dot_update_through_f32x4_v128relaxed_, nk_dot_finalize_through_f32x4_v128relaxed_,
                     nk_store_b128_v128_, /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e5m2_v128relaxed_, nk_dots_tile_e5m2_v128relaxed_, nk_e5m2_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e5m2_v128relaxed_, nk_dots_tile_symmetric_e5m2_v128relaxed_,
                          nk_dots_sums_none_serial_, nk_e5m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U4
nk_define_dots_pack_(nk_dots_pack_u4_v128relaxed_, nk_u4_k, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_store_b128_v128_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u4_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_u4_v128relaxed_, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_dot_state_u4x32_v128relaxed_t, nk_b128_vec_t, nk_dot_init_u4x32_v128relaxed, nk_load_b128_v128_,
                     nk_partial_load_b4x32_serial_, nk_load_b128_v128_, nk_partial_load_b4x32_serial_,
                     nk_dot_update_u4x32_v128relaxed, nk_dot_finalize_u4x32_v128relaxed, nk_store_b128_v128_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_u4_v128relaxed_, nk_dots_tile_u4_v128relaxed_, nk_u4x2_t, nk_u4x2_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u4_v128relaxed_, nk_dots_tile_u4_v128relaxed_, nk_dots_sums_none_serial_,
                          nk_u4x2_t, nk_u32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_I4
nk_define_dots_pack_compensated_(nk_dots_pack_i4_v128relaxed_, nk_i4x2_t, nk_i4x2_t, nk_i32_t, nk_b128_vec_t,
                                 nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_store_b128_v128_,
                                 nk_partial_store_b8x16_serial_, nk_dots_moments_i4_serial_, /*simd_width=*/16,
                                 /*dimensions_per_value=*/2)
nk_define_dots_tile_compensated_(nk_dots_tile_i4_v128relaxed_, nk_i4x2_t, nk_i4x2_t, nk_i32_t, nk_b128_vec_t,
                                 nk_dot_state_i4x32_v128relaxed_t, nk_b128_vec_t, nk_dot_init_i4x32_v128relaxed,
                                 nk_load_b128_v128_, nk_partial_load_b4x32_serial_, nk_load_b128_v128_,
                                 nk_partial_load_b4x32_serial_, nk_dot_update_i4x32_v128relaxed,
                                 nk_dot_finalize_i4x32_v128relaxed, nk_store_b128_v128_, nk_partial_load_b32x4_serial_,
                                 /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_i4_v128relaxed_, nk_dots_tile_i4_v128relaxed_, nk_i4x2_t, nk_i4x2_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i4_v128relaxed_, nk_dots_tile_i4_v128relaxed_, nk_dots_moments_i4_serial_,
                          nk_i4x2_t, nk_i32_t, /*dimensions_per_value=*/2,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_v128relaxed_, nk_nvfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_v128relaxed_, nk_partial_load_e2m1x64_to_i8x64_v128relaxed_,
                     nk_store_i8x64_v128relaxed_, nk_partial_store_i8x64_v128relaxed_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_, /*simd_width=*/32,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_v128relaxed_, nk_u16_t, nk_dot_operand_nvfp4x128_v128relaxed_t,
                                  nk_dot_state_nvfp4x128_v128relaxed_t, nk_dot_init_scaled_nvfp4x128_v128relaxed_,
                                  nk_load_scaled_nvfp4x128_v128relaxed_, nk_dot_update_scaled_nvfp4x128_v128relaxed_,
                                  nk_dot_reduce_scaled_nvfp4x128_v128relaxed_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_v128relaxed_, nk_u16_t, nk_dot_operand_nvfp4x128_v128relaxed_t,
                                   nk_dot_state_nvfp4x128_v128relaxed_t, nk_dot_init_scaled_nvfp4x128_v128relaxed_,
                                   nk_load_scaled_nvfp4x128_v128relaxed_, nk_dot_update_scaled_nvfp4x128_v128relaxed_,
                                   nk_dot_reduce_scaled_nvfp4x128_v128relaxed_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_v128relaxed_, nk_dots_pack_nvfp4_v128relaxed_,
                                    nk_dots_tile_nvfp4_v128relaxed_, nk_dots_sumsq_nvfp4_v128relaxed_,
                                    nk_dots_recompute_nvfp4_v128relaxed_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_v128relaxed_, nk_dot_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_v128relaxed_, nk_dots_pack_nvfp4_v128relaxed_,
                                       nk_dots_tile_nvfp4_v128relaxed_, nk_dots_sumsq_nvfp4_v128relaxed_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_v128relaxed_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_v128relaxed_, nk_mxfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_v128relaxed_, nk_partial_load_e2m1x64_to_i8x64_v128relaxed_,
                     nk_store_i8x64_v128relaxed_, nk_partial_store_i8x64_v128relaxed_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e2m1_serial_, /*simd_width=*/32,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_v128relaxed_, nk_u16_t, nk_dot_operand_nvfp4x128_v128relaxed_t,
                                  nk_dot_state_nvfp4x128_v128relaxed_t, nk_dot_init_scaled_mxfp4x128_v128relaxed_,
                                  nk_load_scaled_mxfp4x128_v128relaxed_, nk_dot_update_scaled_nvfp4x128_v128relaxed_,
                                  nk_dot_reduce_scaled_mxfp4x128_v128relaxed_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_v128relaxed_, nk_u16_t, nk_dot_operand_nvfp4x128_v128relaxed_t,
                                   nk_dot_state_nvfp4x128_v128relaxed_t, nk_dot_init_scaled_mxfp4x128_v128relaxed_,
                                   nk_load_scaled_mxfp4x128_v128relaxed_, nk_dot_update_scaled_nvfp4x128_v128relaxed_,
                                   nk_dot_reduce_scaled_mxfp4x128_v128relaxed_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_v128relaxed_, nk_dots_pack_mxfp4_v128relaxed_,
                                    nk_dots_tile_mxfp4_v128relaxed_, nk_dots_sumsq_mxfp4_v128relaxed_,
                                    nk_dots_recompute_mxfp4_v128relaxed_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_v128relaxed_, nk_dot_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_v128relaxed_, nk_dots_pack_mxfp4_v128relaxed_,
                                       nk_dots_tile_mxfp4_v128relaxed_, nk_dots_sumsq_mxfp4_v128relaxed_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_v128relaxed_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_v128relaxed_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e2m3x16_to_i8x16_v128relaxed_, nk_partial_load_e2m3x16_to_i8x16_v128relaxed_,
                     nk_store_b128_v128_, nk_partial_store_b8x16_v128_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m3_v128relaxed_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_v128relaxed_, nk_i8_t,
                                  nk_dot_operand_scaled_e2m3x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                  nk_dot_init_scaled_f32_v128relaxed_, nk_load_scaled_mxfp6e2m3x32_v128relaxed_,
                                  nk_dot_update_scaled_e2m3x32_v128relaxed_, nk_dot_reduce_scaled_f32_v128relaxed_,
                                  /*depth_simd_dimensions=*/32, /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_v128relaxed_, nk_i8_t,
                                   nk_dot_operand_scaled_e2m3x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                   nk_dot_init_scaled_f32_v128relaxed_, nk_load_scaled_mxfp6e2m3x32_v128relaxed_,
                                   nk_dot_update_scaled_e2m3x32_v128relaxed_, nk_dot_reduce_scaled_f32_v128relaxed_,
                                   /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_v128relaxed_, nk_dots_pack_mxfp6e2m3_v128relaxed_,
                                    nk_dots_tile_mxfp6e2m3_v128relaxed_, nk_dots_sumsq_mxfp6e2m3_v128relaxed_,
                                    nk_dots_recompute_mxfp6e2m3_v128relaxed_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_v128relaxed_, nk_dot_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_v128relaxed_, nk_dots_pack_mxfp6e2m3_v128relaxed_,
                                       nk_dots_tile_mxfp6e2m3_v128relaxed_, nk_dots_sumsq_mxfp6e2m3_v128relaxed_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_v128relaxed_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_(nk_dots_pack_mxfp6e3m2_v128relaxed_, nk_mxfp6e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e3m2x16_to_i16x16_v128relaxed_, nk_partial_load_e3m2x16_to_i16x16_v128relaxed_,
                     nk_store_b256_v128_, nk_partial_store_b16x16_v128_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e3m2_v128relaxed_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e3m2_v128relaxed_, nk_i16_t,
                                  nk_dot_operand_scaled_e3m2x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                  nk_dot_init_scaled_f32_v128relaxed_, nk_load_scaled_mxfp6e3m2x32_v128relaxed_,
                                  nk_dot_update_scaled_e3m2x32_v128relaxed_, nk_dot_reduce_scaled_f32_v128relaxed_,
                                  /*depth_simd_dimensions=*/32, /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e3m2_v128relaxed_, nk_i16_t,
                                   nk_dot_operand_scaled_e3m2x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                   nk_dot_init_scaled_f32_v128relaxed_, nk_load_scaled_mxfp6e3m2x32_v128relaxed_,
                                   nk_dot_update_scaled_e3m2x32_v128relaxed_, nk_dot_reduce_scaled_f32_v128relaxed_,
                                   /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e3m2_v128relaxed_, nk_dots_pack_mxfp6e3m2_v128relaxed_,
                                    nk_dots_tile_mxfp6e3m2_v128relaxed_, nk_dots_sumsq_mxfp6e3m2_v128relaxed_,
                                    nk_dots_recompute_mxfp6e3m2_v128relaxed_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_v128relaxed_, nk_dot_from_wide_f32_serial_,
                                    nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/0,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e3m2_v128relaxed_, nk_dots_pack_mxfp6e3m2_v128relaxed_,
                                       nk_dots_tile_mxfp6e3m2_v128relaxed_, nk_dots_sumsq_mxfp6e3m2_v128relaxed_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_v128relaxed_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_v128relaxed_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e4m3x8_to_bf16x8_v128relaxed_, nk_partial_load_e4m3x8_to_bf16x8_v128relaxed_,
                     nk_store_b128_v128_, nk_partial_store_b16x8_v128_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e4m3_v128relaxed_, /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_v128relaxed_, nk_bf16_t,
                                  nk_dot_operand_scaled_f32x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                  nk_dot_init_scaled_f32_v128relaxed_, nk_load_scaled_bf16x32_v128relaxed_,
                                  nk_dot_update_scaled_f32x32_v128relaxed_, nk_dot_reduce_scaled_f32_v128relaxed_,
                                  /*depth_simd_dimensions=*/32, /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_v128relaxed_, nk_bf16_t,
                                   nk_dot_operand_scaled_f32x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                   nk_dot_init_scaled_f32_v128relaxed_, nk_load_scaled_bf16x32_v128relaxed_,
                                   nk_dot_update_scaled_f32x32_v128relaxed_, nk_dot_reduce_scaled_f32_v128relaxed_,
                                   /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_v128relaxed_, nk_dots_pack_mxfp8e4m3_v128relaxed_,
                                    nk_dots_tile_mxfp8e4m3_v128relaxed_, nk_dots_sumsq_mxfp8e4m3_v128relaxed_,
                                    nk_dots_recompute_mxfp8e4m3_v128relaxed_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_v128relaxed_, nk_dot_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_bf16_t, /*normalized=*/0,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_v128relaxed_, nk_dots_pack_mxfp8e4m3_v128relaxed_,
                                       nk_dots_tile_mxfp8e4m3_v128relaxed_, nk_dots_sumsq_mxfp8e4m3_v128relaxed_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_v128relaxed_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_bf16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_v128relaxed_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e5m2x8_to_bf16x8_v128relaxed_, nk_partial_load_e5m2x8_to_bf16x8_v128relaxed_,
                     nk_store_b128_v128_, nk_partial_store_b16x8_v128_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e5m2_v128relaxed_, /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_v128relaxed_, nk_bf16_t,
                                  nk_dot_operand_scaled_f32x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                  nk_dot_init_scaled_f32_v128relaxed_, nk_load_scaled_bf16x32_v128relaxed_,
                                  nk_dot_update_scaled_f32x32_v128relaxed_, nk_dot_reduce_scaled_f32_v128relaxed_,
                                  /*depth_simd_dimensions=*/32, /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_v128relaxed_, nk_bf16_t,
                                   nk_dot_operand_scaled_f32x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                   nk_dot_init_scaled_f32_v128relaxed_, nk_load_scaled_bf16x32_v128relaxed_,
                                   nk_dot_update_scaled_f32x32_v128relaxed_, nk_dot_reduce_scaled_f32_v128relaxed_,
                                   /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_v128relaxed_, nk_dots_pack_mxfp8e5m2_v128relaxed_,
                                    nk_dots_tile_mxfp8e5m2_v128relaxed_, nk_dots_sumsq_mxfp8e5m2_v128relaxed_,
                                    nk_dots_recompute_mxfp8e5m2_v128relaxed_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_v128relaxed_, nk_dot_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_bf16_t, /*normalized=*/0,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_v128relaxed_, nk_dots_pack_mxfp8e5m2_v128relaxed_,
                                       nk_dots_tile_mxfp8e5m2_v128relaxed_, nk_dots_sumsq_mxfp8e5m2_v128relaxed_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_v128relaxed_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_bf16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/8)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_V128RELAXED
#if NUMKONG_FAMILY_DOTS

#if NUMKONG_DTYPE_I8

/* I8 GEMM: depth_simd_dimensions=16 — standard (correction depends on both A and B) */

nk_define_dots_pack_entries_(i8, v128relaxed, nk_i8_t, nk_u32_t, nk_dots_pack_i8_v128relaxed_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, i8, v128relaxed, nk_i32_t, nk_dots_packed_i8_v128relaxed_,
                        nk_dots_symmetric_i8_v128relaxed_)

#endif

#if NUMKONG_DTYPE_U8

/*  U8 GEMM: depth_simd_dimensions = 16, compensated by 2 relaxed_dot calls with a bit split and a
 *  b_sums correction. */

nk_define_dots_pack_entries_(u8, v128relaxed, nk_u8_t, nk_u32_t, nk_dots_pack_u8_v128relaxed_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/4)

nk_define_dots_entries_(dots, u8, v128relaxed, nk_u32_t, nk_dots_packed_u8_v128relaxed_,
                        nk_dots_symmetric_u8_v128relaxed_)

#endif

#if NUMKONG_DTYPE_E2M3

/* E2M3 GEMM: depth_simd_dimensions=16 — standard (magnitudes fit u7, no correction) */

nk_define_dots_pack_entries_(e2m3, v128relaxed, nk_e2m3_t, nk_f32_t, nk_dots_pack_e2m3_v128relaxed_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, e2m3, v128relaxed, nk_f32_t, nk_dots_packed_e2m3_v128relaxed_,
                        nk_dots_symmetric_e2m3_v128relaxed_)

#endif

#if NUMKONG_DTYPE_E2M1

/*  E2M1 GEMM: depth_simd_dimensions = 32, as 32 nibbles span 16 bytes, with B magnitudes and signed
 *  A for relaxed_dot. */

nk_define_dots_pack_entries_(e2m1, v128relaxed, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_e2m1_v128relaxed_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, e2m1, v128relaxed, nk_f32_t, nk_dots_packed_e2m1_v128relaxed_,
                        nk_dots_symmetric_e2m1_v128relaxed_)

#endif

#if NUMKONG_DTYPE_E3M2

/* E3M2 GEMM: depth_simd_dimensions=16, B packed as exact signed halfwords times sixteen */

nk_define_dots_pack_entries_(e3m2, v128relaxed, nk_i16_t, nk_f32_t, nk_dots_pack_e3m2_v128relaxed_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, e3m2, v128relaxed, nk_f32_t, nk_dots_packed_e3m2_v128relaxed_,
                        nk_dots_symmetric_e3m2_v128relaxed_)

#endif

#if NUMKONG_DTYPE_BF16

/* BF16 GEMM: depth_simd_dimensions=8, raw bf16 storage, shift+mask even/odd → f32 inline */

nk_define_dots_pack_entries_(bf16, v128relaxed, nk_bf16_t, nk_f32_t, nk_dots_pack_bf16_v128relaxed_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, bf16, v128relaxed, nk_f32_t, nk_dots_packed_bf16_v128relaxed_,
                        nk_dots_symmetric_bf16_v128relaxed_)

#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_v128relaxed(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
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
    nk_dots_transpose_rows_b16_v128_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                     (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_bf16_v128relaxed_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F16

/* F16 GEMM: depth_simd_dimensions=4 — upcast to f32x4 via nk_f16x4_to_f32x4_v128relaxed_ */

nk_define_dots_pack_entries_(f16, v128relaxed, nk_f32_t, nk_f32_t, nk_dots_pack_f16_v128relaxed_,
                             /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, f16, v128relaxed, nk_f32_t, nk_dots_packed_f16_v128relaxed_,
                        nk_dots_symmetric_f16_v128relaxed_)

#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_v128relaxed(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                                nk_size_t b_stride, void *b_packed,
                                                                nk_size_t columns_begin, nk_size_t columns_end,
                                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/4, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_f16_to_f32_v128relaxed_(b, b_stride, columns_begin, columns_end, depth,
                                                   packed + columns_begin * values_stride, values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_widened_f16_v128relaxed_(packed + column * values_stride, depth);
    return nk_success_k;
}

#if NUMKONG_DTYPE_F32
nk_define_dots_pack_entries_(f32, v128relaxed, nk_f32_t, nk_f64_t, nk_dots_pack_f32_v128relaxed_,
                             /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, f32, v128relaxed, nk_f64_t, nk_dots_packed_f32_v128relaxed_,
                        nk_dots_symmetric_f32_v128relaxed_)

#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_v128relaxed(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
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
    nk_dots_transpose_rows_b32_v128relaxed_((nk_u32_t const *)b, b_stride, columns_begin, columns_end, depth,
                                            (nk_u32_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_f32_v128relaxed_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F64
nk_define_dots_pack_entries_(f64, v128relaxed, nk_f64_t, nk_f64_t, nk_dots_pack_f64_v128relaxed_,
                             /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, f64, v128relaxed, nk_f64_t, nk_dots_packed_f64_v128relaxed_,
                        nk_dots_symmetric_f64_v128relaxed_)

#endif

#if NUMKONG_DTYPE_E4M3

/* E4M3 GEMM: packed as BF16 at 2 bytes per value, which holds every E4M3 value exactly and
 * widens to F32 by a shift against A decoded to F32; symmetric dots decode both sides to F32 */

nk_define_dots_pack_entries_(e4m3, v128relaxed, nk_bf16_t, nk_f32_t, nk_dots_pack_e4m3_v128relaxed_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, e4m3, v128relaxed, nk_f32_t, nk_dots_packed_e4m3_v128relaxed_,
                        nk_dots_symmetric_e4m3_v128relaxed_)

#endif

#if NUMKONG_DTYPE_E5M2

/* E5M2 GEMM: packed as BF16 at 2 bytes per value, which holds every E5M2 value exactly and
 * widens to F32 by a shift against A decoded to F32; symmetric dots decode both sides to F32 */

nk_define_dots_pack_entries_(e5m2, v128relaxed, nk_bf16_t, nk_f32_t, nk_dots_pack_e5m2_v128relaxed_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, e5m2, v128relaxed, nk_f32_t, nk_dots_packed_e5m2_v128relaxed_,
                        nk_dots_symmetric_e5m2_v128relaxed_)

#endif

#if NUMKONG_DTYPE_U4

/* U4 GEMM: depth_simd_dimensions=32 — nibble extraction + relaxed_dot */

nk_define_dots_pack_entries_(u4, v128relaxed, nk_u4x2_t, nk_u32_t, nk_dots_pack_u4_v128relaxed_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, u4, v128relaxed, nk_u32_t, nk_dots_packed_u4_v128relaxed_,
                        nk_dots_symmetric_u4_v128relaxed_)

#endif

#if NUMKONG_DTYPE_I4

/* I4 GEMM: depth_simd_dimensions=32, compensated (B sums precomputed in pack) */

nk_define_dots_pack_entries_(i4, v128relaxed, nk_i4x2_t, nk_u32_t, nk_dots_pack_i4_v128relaxed_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*sum_bytes=*/4)

nk_define_dots_entries_(dots, i4, v128relaxed, nk_i32_t, nk_dots_packed_i4_v128relaxed_,
                        nk_dots_symmetric_i4_v128relaxed_)

#endif

#if NUMKONG_DTYPE_NVFP4

/*  NVFP4 GEMM on the streaming kit: integer block partials, one F32 flush per 128-element step, and
 *  a 4 × 8 register tile, so each B load's scale decode serves four rows */

nk_define_dots_pack_entries_(nvfp4, v128relaxed, nk_u16_t, nk_f32_t, nk_dots_pack_nvfp4_v128relaxed_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, nvfp4, v128relaxed, nk_f32_t, nk_dots_packed_nvfp4_v128relaxed_,
                        nk_dots_symmetric_nvfp4_v128relaxed_)

#endif

/*  MX GEMMs: one rebased scale byte per block, staged per call, block partials exact in integers
 *  or summed in F32, one flush per block, 4 × 8 register tiles */
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_(mxfp4, v128relaxed, nk_u16_t, nk_f32_t, nk_dots_pack_mxfp4_v128relaxed_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp4, v128relaxed, nk_f32_t, nk_dots_packed_mxfp4_v128relaxed_,
                        nk_dots_symmetric_mxfp4_v128relaxed_)

#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, v128relaxed, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_v128relaxed_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp6e2m3, v128relaxed, nk_f32_t, nk_dots_packed_mxfp6e2m3_v128relaxed_,
                        nk_dots_symmetric_mxfp6e2m3_v128relaxed_)

#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_entries_(mxfp6e3m2, v128relaxed, nk_i16_t, nk_f32_t, nk_dots_pack_mxfp6e3m2_v128relaxed_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp6e3m2, v128relaxed, nk_f32_t, nk_dots_packed_mxfp6e3m2_v128relaxed_,
                        nk_dots_symmetric_mxfp6e3m2_v128relaxed_)

#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_entries_(mxfp8e4m3, v128relaxed, nk_bf16_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_v128relaxed_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp8e4m3, v128relaxed, nk_f32_t, nk_dots_packed_mxfp8e4m3_v128relaxed_,
                        nk_dots_symmetric_mxfp8e4m3_v128relaxed_)

#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_(mxfp8e5m2, v128relaxed, nk_bf16_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_v128relaxed_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp8e5m2, v128relaxed, nk_f32_t, nk_dots_packed_mxfp8e5m2_v128relaxed_,
                        nk_dots_symmetric_mxfp8e5m2_v128relaxed_)

#endif

#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_DOTS_V128RELAXED_H
