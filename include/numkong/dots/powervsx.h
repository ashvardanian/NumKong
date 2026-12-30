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
#include "numkong/dot/powervsx.h"  // `nk_dot_state_nvfp4x128_powervsx_t`
#include "numkong/dots/serial.h"   // `nk_dots_packed_buffer_header_t`

#if defined(__cplusplus)
extern "C" {
#endif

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

/*  NVFP4 packs and panels hold codes as doubled signed bytes, every 64 dimensions as 16 even
 *  elements, their 16 odd ones, and the same for the next 16 code bytes, so plain loads fill the
 *  streaming kit's 128-value operand, and one raw UE4M3 byte per block, which the loader decodes
 *  in the order the kit's word merges leave block sums in. A panels share the layout. */
#pragma region Block Scaled Floats

/** 32 code bytes, 64 elements, as doubled signed bytes in the kit's register order. */
NUMKONG_INLINE void nk_e2m1x64_to_i8x64_powervsx_(void const *codes, nk_b512_vec_t *destination) {
    nk_vi8x16_t const lut_i8x16 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    nk_vu8x16_t const nibble_mask_u8x16 = vec_splats((nk_u8_t)0x0F), four_u8x16 = vec_splats((nk_u8_t)4);
    nk_vu8x16_t const first_u8x16 = vec_xl(0, (nk_u8_t *)codes), second_u8x16 = vec_xl(16, (nk_u8_t *)codes);
    vec_xst(vec_perm(lut_i8x16, lut_i8x16, vec_and(first_u8x16, nibble_mask_u8x16)), 0, destination->i8s);
    vec_xst(vec_perm(lut_i8x16, lut_i8x16, vec_sr(first_u8x16, four_u8x16)), 16, destination->i8s);
    vec_xst(vec_perm(lut_i8x16, lut_i8x16, vec_and(second_u8x16, nibble_mask_u8x16)), 32, destination->i8s);
    vec_xst(vec_perm(lut_i8x16, lut_i8x16, vec_sr(second_u8x16, four_u8x16)), 48, destination->i8s);
}

/** The first @p n code bytes of a 64-element step, zero-padded. */
NUMKONG_INLINE void nk_partial_e2m1x64_to_i8x64_powervsx_(void const *codes, nk_b512_vec_t *destination, nk_size_t n) {
    nk_b256_vec_t codes_vec;
    codes_vec.vu8x16s[0] = vec_xl_len((nk_u8_t *)codes, n < 16 ? n : 16);
    codes_vec.vu8x16s[1] = vec_xl_len((nk_u8_t *)codes + 16, n > 16 ? n - 16 : 0);
    nk_e2m1x64_to_i8x64_powervsx_(&codes_vec, destination);
}

NUMKONG_INLINE void nk_store_i8x64_powervsx_(nk_b512_vec_t const *source, void *destination) {
    nk_i8_t *bytes = (nk_i8_t *)destination;
    vec_xst(vec_xl(0, (nk_i8_t *)source->i8s), 0, bytes), vec_xst(vec_xl(16, (nk_i8_t *)source->i8s), 16, bytes);
    vec_xst(vec_xl(32, (nk_i8_t *)source->i8s), 32, bytes), vec_xst(vec_xl(48, (nk_i8_t *)source->i8s), 48, bytes);
}

/** The values of the first @p n code bytes: low and high nibbles of 16 codes sit 16 bytes apart. */
NUMKONG_INLINE void nk_partial_store_i8x64_powervsx_(nk_b512_vec_t const *source, void *destination, nk_size_t n) {
    nk_size_t const leading = n < 16 ? n : 16, trailing = n > 16 ? n - 16 : 0;
    for (nk_size_t quarter = 0; quarter != 4; ++quarter) {
        nk_b128_vec_t quarter_vec;
        quarter_vec.vi8x16 = vec_xl(quarter * 16, (nk_i8_t *)source->i8s);
        nk_partial_store_b8x16_powervsx_(&quarter_vec, (nk_i8_t *)destination + quarter * 16,
                                         quarter < 2 ? leading : trailing);
    }
}

/** Element @p index of an NVFP4 pack row in this layout, exactly, for the exact path. */
NUMKONG_INLINE nk_f32_t nk_e2m1_lanes_load_f32_powervsx_(nk_u8_t const *row, nk_size_t index) {
    nk_size_t const within = index % 64, code = within / 2;
    nk_i8_t const *lanes = (nk_i8_t const *)row;
    return 0.5f * lanes[index - within + code / 16 * 32 + (within & 1) * 16 + code % 16];
}

nk_define_dots_recompute_block_scaled_(nk_dots_recompute_nvfp4_powervsx_, nk_nvfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_lanes_load_f32_powervsx_, nk_ue4m3_split_serial_, /*block_size=*/16)

/** One 128-element step of a pack or panel, @p offset in dims, into the kit's operand. */
NUMKONG_INLINE void nk_load_scaled_nvfp4x128_powervsx_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                       nk_dot_operand_nvfp4x128_powervsx_t *destination) {
    nk_i8_t *source = (nk_i8_t *)values + offset;
    destination->low_i8x16[0] = vec_xl(0, source), destination->high_i8x16[0] = vec_xl(16, source);
    destination->low_i8x16[1] = vec_xl(32, source), destination->high_i8x16[1] = vec_xl(48, source);
    destination->low_i8x16[2] = vec_xl(64, source), destination->high_i8x16[2] = vec_xl(80, source);
    destination->low_i8x16[3] = vec_xl(96, source), destination->high_i8x16[3] = vec_xl(112, source);
    // Staged scales precede the scale bytes, last block first; the kit merges blocks 0, 2, 1, 3
    nk_f32_t *staged = (nk_f32_t *)(scales - sizeof(nk_f32_t) * (offset / 16 + 8));
    nk_vu8x16_t const merged_order_u8x16 = {12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3};
    nk_vf32x4_t const lift_f32x4 = vec_splats(0x1p-8f);
    nk_vf32x4_t const later_f32x4 = vec_xl(0, staged), earlier_f32x4 = vec_xl(16, staged);
    destination->scales_f32x4[0] = vec_mul(vec_perm(earlier_f32x4, earlier_f32x4, merged_order_u8x16), lift_f32x4);
    destination->scales_f32x4[1] = vec_mul(vec_perm(later_f32x4, later_f32x4, merged_order_u8x16), lift_f32x4);
}

/** Starts a sum at @p seed, the partial an earlier depth chunk stored, held at 2⁻¹⁴ as the kit
 *  holds its sums. */
NUMKONG_INLINE void nk_dot_init_scaled_nvfp4x128_powervsx_(nk_dot_state_nvfp4x128_powervsx_t *state, nk_f32_t seed) {
    nk_vf32x4_t const seed_f32x4 = {seed * 0x1p-14f, 0, 0, 0};
    state->sum_f32x4 = seed_f32x4;
}

NUMKONG_INLINE void nk_dot_update_scaled_nvfp4x128_powervsx_(nk_dot_state_nvfp4x128_powervsx_t *state,
                                                             nk_dot_operand_nvfp4x128_powervsx_t a,
                                                             nk_dot_operand_nvfp4x128_powervsx_t b) {
    nk_dot_update_nvfp4x128_powervsx(state, a, b, 0, 128);
}

NUMKONG_INLINE void nk_dot_reduce_scaled_nvfp4x128_powervsx_(                                           //
    nk_dot_state_nvfp4x128_powervsx_t const *state_a, nk_dot_state_nvfp4x128_powervsx_t const *state_b, //
    nk_dot_state_nvfp4x128_powervsx_t const *state_c, nk_dot_state_nvfp4x128_powervsx_t const *state_d, //
    nk_b128_vec_t *result) {
    nk_dot_finalize_nvfp4x128_powervsx(state_a, state_b, state_c, state_d, 0, result);
}

/*  MX operands of one block of a pack or panel: E2M3 bytes times eight, E3M2 halfwords times
 *  sixteen, or FP8 values held as F16, each with its block's staged scale in every lane; packs
 *  decode through the F32 converters once, and updates sum each block exactly or in F32, then
 *  flush it once. */

/** 16 E2M3 codes as their values times eight in signed bytes, for packs and panels to store. */
NUMKONG_INLINE void nk_load_e2m3x16_to_i8x16_powervsx_(void const *source, nk_b128_vec_t *destination) {
    destination->vi8x16 = nk_e2m3x16_to_i8x16_powervsx_(vec_xl(0, (nk_u8_t *)source));
}

/** The first @p n of 16 E2M3 codes, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m3x16_to_i8x16_powervsx_(void const *source, nk_b128_vec_t *destination,
                                                               nk_size_t n) {
    destination->vi8x16 = nk_e2m3x16_to_i8x16_powervsx_(vec_xl_len((nk_u8_t *)source, n));
}

/** 16 E3M2 codes as their values times sixteen in signed halfwords, for packs and panels. */
NUMKONG_INLINE void nk_load_e3m2x16_to_i16x16_powervsx_(void const *source, nk_b256_vec_t *destination) {
    nk_vu32x4_t words_u32x4[4];
    nk_vf32x4_t const sixteen_f32x4 = vec_splats(16.0f);
    nk_u8x16_to_u32x4x4_powervsx_(vec_xl(0, (nk_u8_t *)source), words_u32x4);
    nk_vi32x4_t const first_i32x4 = vec_cts(vec_mul(nk_e3m2x4_to_f32x4_powervsx_(words_u32x4[0]), sixteen_f32x4), 0);
    nk_vi32x4_t const second_i32x4 = vec_cts(vec_mul(nk_e3m2x4_to_f32x4_powervsx_(words_u32x4[1]), sixteen_f32x4), 0);
    nk_vi32x4_t const third_i32x4 = vec_cts(vec_mul(nk_e3m2x4_to_f32x4_powervsx_(words_u32x4[2]), sixteen_f32x4), 0);
    nk_vi32x4_t const fourth_i32x4 = vec_cts(vec_mul(nk_e3m2x4_to_f32x4_powervsx_(words_u32x4[3]), sixteen_f32x4), 0);
    vec_xst(vec_pack(first_i32x4, second_i32x4), 0, destination->i16s);
    vec_xst(vec_pack(third_i32x4, fourth_i32x4), 16, destination->i16s);
}

/** The first @p n of 16 E3M2 codes, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e3m2x16_to_i16x16_powervsx_(void const *source, nk_b256_vec_t *destination,
                                                                nk_size_t n) {
    nk_b128_vec_t codes_vec;
    codes_vec.vu8x16 = vec_xl_len((nk_u8_t *)source, n);
    nk_load_e3m2x16_to_i16x16_powervsx_(&codes_vec, destination);
}

/** 8 FP8 codes as F16, which holds every E4M3 and E5M2 value, for packs and panels to store. */
NUMKONG_INLINE void nk_load_e4m3x8_to_f16x8_powervsx_(void const *source, nk_b128_vec_t *destination) {
    nk_vu32x4_t words_u32x4[4];
    nk_u8x16_to_u32x4x4_powervsx_(vec_xl_len((nk_u8_t *)source, 8), words_u32x4);
    destination->vu16x8 = vec_pack_to_short_fp32(nk_e4m3x4_to_f32x4_powervsx_(words_u32x4[0]),
                                                 nk_e4m3x4_to_f32x4_powervsx_(words_u32x4[1]));
}

NUMKONG_INLINE void nk_partial_load_e4m3x8_to_f16x8_powervsx_(void const *source, nk_b128_vec_t *destination,
                                                              nk_size_t n) {
    nk_vu32x4_t words_u32x4[4];
    nk_u8x16_to_u32x4x4_powervsx_(vec_xl_len((nk_u8_t *)source, n), words_u32x4);
    destination->vu16x8 = vec_pack_to_short_fp32(nk_e4m3x4_to_f32x4_powervsx_(words_u32x4[0]),
                                                 nk_e4m3x4_to_f32x4_powervsx_(words_u32x4[1]));
}

NUMKONG_INLINE void nk_load_e5m2x8_to_f16x8_powervsx_(void const *source, nk_b128_vec_t *destination) {
    nk_vu32x4_t words_u32x4[4];
    nk_u8x16_to_u32x4x4_powervsx_(vec_xl_len((nk_u8_t *)source, 8), words_u32x4);
    destination->vu16x8 = vec_pack_to_short_fp32(nk_e5m2x4_to_f32x4_powervsx_(words_u32x4[0]),
                                                 nk_e5m2x4_to_f32x4_powervsx_(words_u32x4[1]));
}

NUMKONG_INLINE void nk_partial_load_e5m2x8_to_f16x8_powervsx_(void const *source, nk_b128_vec_t *destination,
                                                              nk_size_t n) {
    nk_vu32x4_t words_u32x4[4];
    nk_u8x16_to_u32x4x4_powervsx_(vec_xl_len((nk_u8_t *)source, n), words_u32x4);
    destination->vu16x8 = vec_pack_to_short_fp32(nk_e5m2x4_to_f32x4_powervsx_(words_u32x4[0]),
                                                 nk_e5m2x4_to_f32x4_powervsx_(words_u32x4[1]));
}

/** One MX block of 32 E2M3 values times eight as signed bytes. */
typedef struct nk_dot_operand_scaled_i8x32_powervsx_t {
    nk_vi8x16_t values_i8x16[2];
    nk_vf32x4_t scales_f32x4;
} nk_dot_operand_scaled_i8x32_powervsx_t;

/** One MX block of 32 E3M2 values times sixteen as signed halfwords. */
typedef struct nk_dot_operand_scaled_i16x32_powervsx_t {
    nk_vi16x8_t values_i16x8[4];
    nk_vf32x4_t scales_f32x4;
} nk_dot_operand_scaled_i16x32_powervsx_t;

/** One MX block of 32 FP8 values widened from F16 to F32. */
typedef struct nk_dot_operand_scaled_f32x32_powervsx_t {
    nk_vf32x4_t values_f32x4[8];
    nk_vf32x4_t scales_f32x4;
} nk_dot_operand_scaled_f32x32_powervsx_t;

/** Block partials times their scale products, in F32 lanes. */
typedef struct nk_dot_state_scaled_f32_powervsx_t {
    nk_vf32x4_t sum_f32x4;
} nk_dot_state_scaled_f32_powervsx_t;

NUMKONG_INLINE void nk_load_scaled_mxfp6e2m3x32_powervsx_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                          nk_dot_operand_scaled_i8x32_powervsx_t *destination) {
    nk_i8_t *source = (nk_i8_t *)values + offset;
    destination->values_i8x16[0] = vec_xl(0, source), destination->values_i8x16[1] = vec_xl(16, source);
    destination->scales_f32x4 = vec_splats(nk_f32_staged_scale_(scales, offset / 32));
}

NUMKONG_INLINE void nk_load_scaled_mxfp6e3m2x32_powervsx_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                          nk_dot_operand_scaled_i16x32_powervsx_t *destination) {
    nk_i16_t *source = (nk_i16_t *)values + offset;
    destination->values_i16x8[0] = vec_xl(0, source), destination->values_i16x8[1] = vec_xl(16, source);
    destination->values_i16x8[2] = vec_xl(32, source), destination->values_i16x8[3] = vec_xl(48, source);
    destination->scales_f32x4 = vec_splats(nk_f32_staged_scale_(scales, offset / 32));
}

/** One MX block of an FP8 pack or panel held as F16, E4M3 and E5M2 alike. */
NUMKONG_INLINE void nk_load_scaled_f16x32_powervsx_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                    nk_dot_operand_scaled_f32x32_powervsx_t *destination) {
    nk_u16_t *source = (nk_u16_t *)values + offset;
    nk_vu16x8_t const first_u16x8 = vec_xl(0, source), second_u16x8 = vec_xl(16, source);
    nk_vu16x8_t const third_u16x8 = vec_xl(32, source), fourth_u16x8 = vec_xl(48, source);
    destination->values_f32x4[0] = vec_extract_fp32_from_shorth(first_u16x8);
    destination->values_f32x4[1] = vec_extract_fp32_from_shortl(first_u16x8);
    destination->values_f32x4[2] = vec_extract_fp32_from_shorth(second_u16x8);
    destination->values_f32x4[3] = vec_extract_fp32_from_shortl(second_u16x8);
    destination->values_f32x4[4] = vec_extract_fp32_from_shorth(third_u16x8);
    destination->values_f32x4[5] = vec_extract_fp32_from_shortl(third_u16x8);
    destination->values_f32x4[6] = vec_extract_fp32_from_shorth(fourth_u16x8);
    destination->values_f32x4[7] = vec_extract_fp32_from_shortl(fourth_u16x8);
    destination->scales_f32x4 = vec_splats(nk_f32_staged_scale_(scales, offset / 32));
}

/** One 128-element step of an MXFP4 pack or panel, @p offset in dims, into the NVFP4 kit's operand:
 *  each block's staged scale, halved for the doubled codes, fills the slots of its halves in the
 *  kit's merged order 0, 2, 1, 3. */
NUMKONG_INLINE void nk_load_scaled_mxfp4x128_powervsx_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                       nk_dot_operand_nvfp4x128_powervsx_t *destination) {
    nk_i8_t *source = (nk_i8_t *)values + offset;
    // Staged scales precede the scale bytes, last block first
    nk_vf32x4_t const staged_f32x4 = vec_xl(0, (nk_f32_t *)(scales - sizeof(nk_f32_t) * (offset / 32 + 4)));
    nk_vu8x16_t const leading_order_u8x16 = {12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11};
    nk_vu8x16_t const trailing_order_u8x16 = {4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3};
    nk_vf32x4_t const half_f32x4 = vec_splats(0.5f);
    destination->low_i8x16[0] = vec_xl(0, source), destination->high_i8x16[0] = vec_xl(16, source);
    destination->low_i8x16[1] = vec_xl(32, source), destination->high_i8x16[1] = vec_xl(48, source);
    destination->low_i8x16[2] = vec_xl(64, source), destination->high_i8x16[2] = vec_xl(80, source);
    destination->low_i8x16[3] = vec_xl(96, source), destination->high_i8x16[3] = vec_xl(112, source);
    destination->scales_f32x4[0] = vec_mul(vec_perm(staged_f32x4, staged_f32x4, leading_order_u8x16), half_f32x4);
    destination->scales_f32x4[1] = vec_mul(vec_perm(staged_f32x4, staged_f32x4, trailing_order_u8x16), half_f32x4);
}

/** Starts an MXFP4 sum at @p seed, the partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_mxfp4x128_powervsx_(nk_dot_state_nvfp4x128_powervsx_t *state, nk_f32_t seed) {
    nk_vf32x4_t const seed_f32x4 = {seed, 0, 0, 0};
    state->sum_f32x4 = seed_f32x4;
}

/** Four MXFP4 sums with their lanes added; halved scales already took the doubled codes back. */
NUMKONG_INLINE void nk_dot_reduce_scaled_mxfp4x128_powervsx_(                                           //
    nk_dot_state_nvfp4x128_powervsx_t const *state_a, nk_dot_state_nvfp4x128_powervsx_t const *state_b, //
    nk_dot_state_nvfp4x128_powervsx_t const *state_c, nk_dot_state_nvfp4x128_powervsx_t const *state_d, //
    nk_b128_vec_t *result) {
    result->f32s[0] = nk_hsum_f32x4_powervsx_(state_a->sum_f32x4);
    result->f32s[1] = nk_hsum_f32x4_powervsx_(state_b->sum_f32x4);
    result->f32s[2] = nk_hsum_f32x4_powervsx_(state_c->sum_f32x4);
    result->f32s[3] = nk_hsum_f32x4_powervsx_(state_d->sum_f32x4);
}

/** Starts an F32 sum at @p seed, the raw partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_f32_powervsx_(nk_dot_state_scaled_f32_powervsx_t *state, nk_f32_t seed) {
    nk_vf32x4_t const seed_f32x4 = {seed, 0, 0, 0};
    state->sum_f32x4 = seed_f32x4;
}

/** Four F32 sums with their lanes added. */
NUMKONG_INLINE void nk_dot_reduce_scaled_f32_powervsx_(                                                   //
    nk_dot_state_scaled_f32_powervsx_t const *state_a, nk_dot_state_scaled_f32_powervsx_t const *state_b, //
    nk_dot_state_scaled_f32_powervsx_t const *state_c, nk_dot_state_scaled_f32_powervsx_t const *state_d, //
    nk_b128_vec_t *result) {
    result->f32s[0] = nk_hsum_f32x4_powervsx_(state_a->sum_f32x4);
    result->f32s[1] = nk_hsum_f32x4_powervsx_(state_b->sum_f32x4);
    result->f32s[2] = nk_hsum_f32x4_powervsx_(state_c->sum_f32x4);
    result->f32s[3] = nk_hsum_f32x4_powervsx_(state_d->sum_f32x4);
}

/** One E2M3 block: VMSUMMBM takes unsigned magnitudes on its right, so B's signs move onto A; the
 *  64 the two lifts put in comes back out after the scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_i8x32_powervsx_(nk_dot_state_scaled_f32_powervsx_t *state,
                                                         nk_dot_operand_scaled_i8x32_powervsx_t a,
                                                         nk_dot_operand_scaled_i8x32_powervsx_t b) {
    nk_vi8x16_t const zero_i8x16 = vec_splats((nk_i8_t)0);
    nk_vi32x4_t const first_i32x4 = vec_msum(
        vec_sel(a.values_i8x16[0], vec_neg(a.values_i8x16[0]), vec_cmplt(b.values_i8x16[0], zero_i8x16)),
        (nk_vu8x16_t)vec_abs(b.values_i8x16[0]), vec_splats((nk_i32_t)0));
    nk_vi32x4_t const sums_i32x4 = vec_msum(
        vec_sel(a.values_i8x16[1], vec_neg(a.values_i8x16[1]), vec_cmplt(b.values_i8x16[1], zero_i8x16)),
        (nk_vu8x16_t)vec_abs(b.values_i8x16[1]), first_i32x4);
    nk_vf32x4_t const scales_f32x4 = vec_mul(vec_mul(a.scales_f32x4, b.scales_f32x4), vec_splats(0x1p-6f));
    state->sum_f32x4 = vec_madd(vec_ctf(sums_i32x4, 0), scales_f32x4, state->sum_f32x4);
}

/** One E3M2 block: halfword pairs reach 401,408 and each lane's four pairs stay exact in F32; the
 *  256 the two lifts put in comes back out after the scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_i16x32_powervsx_(nk_dot_state_scaled_f32_powervsx_t *state,
                                                          nk_dot_operand_scaled_i16x32_powervsx_t a,
                                                          nk_dot_operand_scaled_i16x32_powervsx_t b) {
    nk_vi32x4_t sums_i32x4 = vec_msum(a.values_i16x8[0], b.values_i16x8[0], vec_splats((nk_i32_t)0));
    sums_i32x4 = vec_msum(a.values_i16x8[1], b.values_i16x8[1], sums_i32x4);
    sums_i32x4 = vec_msum(a.values_i16x8[2], b.values_i16x8[2], sums_i32x4);
    sums_i32x4 = vec_msum(a.values_i16x8[3], b.values_i16x8[3], sums_i32x4);
    nk_vf32x4_t const scales_f32x4 = vec_mul(vec_mul(a.scales_f32x4, b.scales_f32x4), vec_splats(0x1p-8f));
    state->sum_f32x4 = vec_madd(vec_ctf(sums_i32x4, 0), scales_f32x4, state->sum_f32x4);
}

/** One FP8 block summed in F32 and flushed once with its scale product. */
NUMKONG_INLINE void nk_dot_update_scaled_f32x32_powervsx_(nk_dot_state_scaled_f32_powervsx_t *state,
                                                          nk_dot_operand_scaled_f32x32_powervsx_t a,
                                                          nk_dot_operand_scaled_f32x32_powervsx_t b) {
    nk_vf32x4_t first_f32x4 = vec_mul(a.values_f32x4[0], b.values_f32x4[0]);
    nk_vf32x4_t second_f32x4 = vec_mul(a.values_f32x4[1], b.values_f32x4[1]);
    first_f32x4 = vec_madd(a.values_f32x4[2], b.values_f32x4[2], first_f32x4);
    second_f32x4 = vec_madd(a.values_f32x4[3], b.values_f32x4[3], second_f32x4);
    first_f32x4 = vec_madd(a.values_f32x4[4], b.values_f32x4[4], first_f32x4);
    second_f32x4 = vec_madd(a.values_f32x4[5], b.values_f32x4[5], second_f32x4);
    first_f32x4 = vec_madd(a.values_f32x4[6], b.values_f32x4[6], first_f32x4);
    second_f32x4 = vec_madd(a.values_f32x4[7], b.values_f32x4[7], second_f32x4);
    state->sum_f32x4 = vec_madd(vec_add(first_f32x4, second_f32x4), vec_mul(a.scales_f32x4, b.scales_f32x4),
                                state->sum_f32x4);
}

/*  Elements of MX pack rows, exactly, for the exact paths: E2M3 bytes times eight and E3M2
 *  halfwords times sixteen in element order, and FP8 values held as F16. */

NUMKONG_INLINE nk_f32_t nk_e2m3_lifted_load_f32_powervsx_(nk_u8_t const *row, nk_size_t index) {
    nk_i8_t const *values = (nk_i8_t const *)row;
    return 0.125f * values[index];
}

NUMKONG_INLINE nk_f32_t nk_e3m2_lifted_load_f32_powervsx_(nk_u8_t const *row, nk_size_t index) {
    return 0.0625f * (nk_i16_t) * (nk_u16_unaligned_t const *)(row + index * sizeof(nk_i16_t));
}

NUMKONG_INLINE nk_f32_t nk_f16_load_f32_powervsx_(nk_u8_t const *row, nk_size_t index) {
    nk_u16_t const bits = *(nk_u16_unaligned_t const *)(row + index * sizeof(nk_u16_t));
    return vec_extract(vec_extract_fp32_from_shorth(vec_splats(bits)), 0);
}

nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp4_powervsx_, nk_mxfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_lanes_load_f32_powervsx_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e2m3_powervsx_, nk_mxfp6e2m3_k, nk_e2m3_load_f32_serial_,
                                       nk_e2m3_lifted_load_f32_powervsx_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e3m2_powervsx_, nk_mxfp6e3m2_k, nk_e3m2_load_f32_serial_,
                                       nk_e3m2_lifted_load_f32_powervsx_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e4m3_powervsx_, nk_mxfp8e4m3_k, nk_e4m3_load_f32_serial_,
                                       nk_f16_load_f32_powervsx_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e5m2_powervsx_, nk_mxfp8e5m2_k, nk_e5m2_load_f32_serial_,
                                       nk_f16_load_f32_powervsx_, nk_ue8m0_split_serial_, /*block_size=*/32)

#pragma endregion Block Scaled Floats

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F32
nk_define_dots_pack_(nk_dots_pack_f32_powervsx_, nk_f32_k, nk_f32_t, nk_f32_t, nk_f64_t, nk_b128_vec_t,
                     nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                     nk_partial_store_b32x4_powervsx_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f32_serial_,
                     /*simd_width=*/4, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f32_powervsx_, nk_f32_t, nk_f32_t, nk_f64_t, nk_b64_vec_t,
                     nk_dot_state_f32x2_powervsx_t, nk_b256_vec_t, nk_dot_init_f32x2_powervsx, nk_load_b64_powervsx_,
                     nk_partial_load_b32x2_powervsx_, nk_load_b64_powervsx_, nk_partial_load_b32x2_powervsx_,
                     nk_dot_update_f32x2_powervsx, nk_dot_finalize_f32x2_powervsx, nk_store_b256_powervsx_,
                     /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f32_powervsx_, nk_dots_tile_f32_powervsx_, nk_f32_t, nk_f32_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f32_powervsx_, nk_dots_tile_f32_powervsx_, nk_dots_sums_none_serial_,
                          nk_f32_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U1
nk_define_dots_pack_(nk_dots_pack_u1_powervsx_, nk_u1_k, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_, nk_store_b128_powervsx_,
                     nk_partial_store_b8x16_powervsx_, nk_dots_pack_scales_bytes_serial_, nk_dots_sum_u1_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/8)

nk_define_dots_tile_(nk_dots_tile_u1_powervsx_, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b128_vec_t,
                     nk_dot_state_u1x128_powervsx_t, nk_b128_vec_t, nk_dot_init_u1x128_powervsx, nk_load_b128_powervsx_,
                     nk_partial_load_b1x128_powervsx_, nk_load_b128_powervsx_, nk_partial_load_b1x128_powervsx_,
                     nk_dot_update_u1x128_powervsx, nk_dot_finalize_u1x128_powervsx, nk_store_b128_powervsx_,
                     /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
nk_define_dots_packed_(nk_dots_packed_u1_powervsx_, nk_dots_tile_u1_powervsx_, nk_u1x8_t, nk_u1x8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u1_powervsx_, nk_dots_tile_u1_powervsx_, nk_dots_sums_none_serial_,
                          nk_u1x8_t, nk_u32_t, /*dimensions_per_value=*/8, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_(nk_dots_pack_bf16_powervsx_, nk_bf16_k, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_powervsx_, nk_partial_load_b16x8_powervsx_, nk_store_b128_powervsx_,
                     nk_partial_store_b16x8_powervsx_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_bf16_serial_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_bf16_powervsx_, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_bf16x8_powervsx_t, nk_b128_vec_t, nk_dot_init_bf16x8_powervsx, nk_load_b128_powervsx_,
                     nk_partial_load_b16x8_powervsx_, nk_load_b128_powervsx_, nk_partial_load_b16x8_powervsx_,
                     nk_dot_update_bf16x8_powervsx, nk_dot_finalize_bf16x8_powervsx, nk_store_b128_powervsx_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_bf16_powervsx_, nk_dots_tile_bf16_powervsx_, nk_bf16_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_bf16_powervsx_, nk_dots_tile_bf16_powervsx_, nk_dots_sums_none_serial_,
                          nk_bf16_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_pack_(nk_dots_pack_f16_powervsx_, nk_f16_k, nk_f16_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_powervsx_, nk_partial_load_b16x8_powervsx_, nk_store_b128_powervsx_,
                     nk_partial_store_b16x8_powervsx_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f16_serial_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f16_powervsx_, nk_f16_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_f16x8_powervsx_t, nk_b128_vec_t, nk_dot_init_f16x8_powervsx, nk_load_b128_powervsx_,
                     nk_partial_load_b16x8_powervsx_, nk_load_b128_powervsx_, nk_partial_load_b16x8_powervsx_,
                     nk_dot_update_f16x8_powervsx, nk_dot_finalize_f16x8_powervsx, nk_store_b128_powervsx_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f16_powervsx_, nk_dots_tile_f16_powervsx_, nk_f16_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f16_powervsx_, nk_dots_tile_f16_powervsx_, nk_dots_sums_none_serial_,
                          nk_f16_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_I8
nk_define_dots_pack_compensated_(nk_dots_pack_i8_powervsx_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b128_vec_t,
                                 nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_, nk_store_b128_powervsx_,
                                 nk_partial_store_b8x16_powervsx_, nk_dots_moments_i8_serial_, /*simd_width=*/16,
                                 /*dimensions_per_value=*/1)
nk_define_dots_tile_compensated_(nk_dots_tile_i8_powervsx_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b128_vec_t,
                                 nk_dot_state_i8x16_powervsx_t, nk_b128_vec_t, nk_dot_init_i8x16_powervsx,
                                 nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_, nk_load_b128_powervsx_,
                                 nk_partial_load_b8x16_powervsx_, nk_dot_update_i8x16_powervsx,
                                 nk_dot_finalize_i8x16_powervsx, nk_store_b128_powervsx_,
                                 nk_partial_load_b32x4_powervsx_, /*depth_simd_dimensions=*/16,
                                 /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_i8_powervsx_, nk_dots_tile_i8_powervsx_, nk_i8_t, nk_i8_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i8_powervsx_, nk_dots_tile_i8_powervsx_, nk_dots_moments_i8_serial_,
                          nk_i8_t, nk_i32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_pack_(nk_dots_pack_u8_powervsx_, nk_u8_k, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_, nk_store_b128_powervsx_,
                     nk_partial_store_b8x16_powervsx_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u8_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_u8_powervsx_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t,
                     nk_dot_state_u8x16_powervsx_t, nk_b128_vec_t, nk_dot_init_u8x16_powervsx, nk_load_b128_powervsx_,
                     nk_partial_load_b8x16_powervsx_, nk_load_b128_powervsx_, nk_partial_load_b8x16_powervsx_,
                     nk_dot_update_u8x16_powervsx, nk_dot_finalize_u8x16_powervsx, nk_store_b128_powervsx_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_u8_powervsx_, nk_dots_tile_u8_powervsx_, nk_u8_t, nk_u8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u8_powervsx_, nk_dots_tile_u8_powervsx_, nk_dots_sums_none_serial_, nk_u8_t,
                          nk_u32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F64
nk_define_dots_pack_(nk_dots_pack_f64_powervsx_, nk_f64_k, nk_f64_t, nk_f64_t, nk_f64_t, nk_b128_vec_t,
                     nk_load_b128_powervsx_, nk_partial_load_b64x2_powervsx_, nk_store_b128_powervsx_,
                     nk_partial_store_b64x2_powervsx_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f64_serial_,
                     /*simd_width=*/2, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f64_powervsx_, nk_f64_t, nk_f64_t, nk_f64_t, nk_b128_vec_t,
                     nk_dot_state_f64x2_powervsx_t, nk_b256_vec_t, nk_dot_init_f64x2_powervsx, nk_load_b128_powervsx_,
                     nk_partial_load_b64x2_powervsx_, nk_load_b128_powervsx_, nk_partial_load_b64x2_powervsx_,
                     nk_dot_update_f64x2_powervsx, nk_dot_finalize_f64x2_powervsx, nk_store_b256_powervsx_,
                     /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f64_powervsx_, nk_dots_tile_f64_powervsx_, nk_f64_t, nk_f64_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f64_powervsx_, nk_dots_tile_f64_powervsx_, nk_dots_sums_none_serial_,
                          nk_f64_t, nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_powervsx_, nk_nvfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_e2m1x64_to_i8x64_powervsx_, nk_partial_e2m1x64_to_i8x64_powervsx_, nk_store_i8x64_powervsx_,
                     nk_partial_store_i8x64_powervsx_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_,
                     /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_powervsx_, nk_u16_t, nk_dot_operand_nvfp4x128_powervsx_t,
                                  nk_dot_state_nvfp4x128_powervsx_t, nk_dot_init_scaled_nvfp4x128_powervsx_,
                                  nk_load_scaled_nvfp4x128_powervsx_, nk_dot_update_scaled_nvfp4x128_powervsx_,
                                  nk_dot_reduce_scaled_nvfp4x128_powervsx_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_powervsx_, nk_u16_t, nk_dot_operand_nvfp4x128_powervsx_t,
                                   nk_dot_state_nvfp4x128_powervsx_t, nk_dot_init_scaled_nvfp4x128_powervsx_,
                                   nk_load_scaled_nvfp4x128_powervsx_, nk_dot_update_scaled_nvfp4x128_powervsx_,
                                   nk_dot_reduce_scaled_nvfp4x128_powervsx_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_powervsx_, nk_dots_pack_nvfp4_powervsx_,
                                    nk_dots_tile_nvfp4_powervsx_, nk_dots_sumsq_nvfp4_powervsx_,
                                    nk_dots_recompute_nvfp4_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_powervsx_, nk_dot_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_powervsx_, nk_dots_pack_nvfp4_powervsx_,
                                       nk_dots_tile_nvfp4_powervsx_, nk_dots_sumsq_nvfp4_powervsx_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_powervsx_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_powervsx_, nk_mxfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_e2m1x64_to_i8x64_powervsx_, nk_partial_e2m1x64_to_i8x64_powervsx_, nk_store_i8x64_powervsx_,
                     nk_partial_store_i8x64_powervsx_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m1_serial_, /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_powervsx_, nk_u16_t, nk_dot_operand_nvfp4x128_powervsx_t,
                                  nk_dot_state_nvfp4x128_powervsx_t, nk_dot_init_scaled_mxfp4x128_powervsx_,
                                  nk_load_scaled_mxfp4x128_powervsx_, nk_dot_update_scaled_nvfp4x128_powervsx_,
                                  nk_dot_reduce_scaled_mxfp4x128_powervsx_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_powervsx_, nk_u16_t, nk_dot_operand_nvfp4x128_powervsx_t,
                                   nk_dot_state_nvfp4x128_powervsx_t, nk_dot_init_scaled_mxfp4x128_powervsx_,
                                   nk_load_scaled_mxfp4x128_powervsx_, nk_dot_update_scaled_nvfp4x128_powervsx_,
                                   nk_dot_reduce_scaled_mxfp4x128_powervsx_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_powervsx_, nk_dots_pack_mxfp4_powervsx_,
                                    nk_dots_tile_mxfp4_powervsx_, nk_dots_sumsq_mxfp4_powervsx_,
                                    nk_dots_recompute_mxfp4_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_powervsx_, nk_dot_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_powervsx_, nk_dots_pack_mxfp4_powervsx_,
                                       nk_dots_tile_mxfp4_powervsx_, nk_dots_sumsq_mxfp4_powervsx_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_powervsx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_powervsx_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e2m3x16_to_i8x16_powervsx_, nk_partial_load_e2m3x16_to_i8x16_powervsx_,
                     nk_store_b128_powervsx_, nk_partial_store_b8x16_powervsx_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e2m3_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_powervsx_, nk_i8_t, nk_dot_operand_scaled_i8x32_powervsx_t,
                                  nk_dot_state_scaled_f32_powervsx_t, nk_dot_init_scaled_f32_powervsx_,
                                  nk_load_scaled_mxfp6e2m3x32_powervsx_, nk_dot_update_scaled_i8x32_powervsx_,
                                  nk_dot_reduce_scaled_f32_powervsx_, /*depth_simd_dimensions=*/32, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_powervsx_, nk_i8_t, nk_dot_operand_scaled_i8x32_powervsx_t,
                                   nk_dot_state_scaled_f32_powervsx_t, nk_dot_init_scaled_f32_powervsx_,
                                   nk_load_scaled_mxfp6e2m3x32_powervsx_, nk_dot_update_scaled_i8x32_powervsx_,
                                   nk_dot_reduce_scaled_f32_powervsx_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_powervsx_, nk_dots_pack_mxfp6e2m3_powervsx_,
                                    nk_dots_tile_mxfp6e2m3_powervsx_, nk_dots_sumsq_mxfp6e2m3_powervsx_,
                                    nk_dots_recompute_mxfp6e2m3_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_powervsx_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_powervsx_, nk_dots_pack_mxfp6e2m3_powervsx_,
                                       nk_dots_tile_mxfp6e2m3_powervsx_, nk_dots_sumsq_mxfp6e2m3_powervsx_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_powervsx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_(nk_dots_pack_mxfp6e3m2_powervsx_, nk_mxfp6e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e3m2x16_to_i16x16_powervsx_, nk_partial_load_e3m2x16_to_i16x16_powervsx_,
                     nk_store_b256_powervsx_, nk_partial_store_b16x16_powervsx_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e3m2_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e3m2_powervsx_, nk_i16_t, nk_dot_operand_scaled_i16x32_powervsx_t,
                                  nk_dot_state_scaled_f32_powervsx_t, nk_dot_init_scaled_f32_powervsx_,
                                  nk_load_scaled_mxfp6e3m2x32_powervsx_, nk_dot_update_scaled_i16x32_powervsx_,
                                  nk_dot_reduce_scaled_f32_powervsx_, /*depth_simd_dimensions=*/32, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e3m2_powervsx_, nk_i16_t, nk_dot_operand_scaled_i16x32_powervsx_t,
                                   nk_dot_state_scaled_f32_powervsx_t, nk_dot_init_scaled_f32_powervsx_,
                                   nk_load_scaled_mxfp6e3m2x32_powervsx_, nk_dot_update_scaled_i16x32_powervsx_,
                                   nk_dot_reduce_scaled_f32_powervsx_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e3m2_powervsx_, nk_dots_pack_mxfp6e3m2_powervsx_,
                                    nk_dots_tile_mxfp6e3m2_powervsx_, nk_dots_sumsq_mxfp6e3m2_powervsx_,
                                    nk_dots_recompute_mxfp6e3m2_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_powervsx_, nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k,
                                    nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e3m2_powervsx_, nk_dots_pack_mxfp6e3m2_powervsx_,
                                       nk_dots_tile_mxfp6e3m2_powervsx_, nk_dots_sumsq_mxfp6e3m2_powervsx_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_powervsx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_powervsx_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e4m3x8_to_f16x8_powervsx_, nk_partial_load_e4m3x8_to_f16x8_powervsx_,
                     nk_store_b128_powervsx_, nk_partial_store_b16x8_powervsx_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e4m3_serial_, /*simd_width=*/8,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_powervsx_, nk_f16_t, nk_dot_operand_scaled_f32x32_powervsx_t,
                                  nk_dot_state_scaled_f32_powervsx_t, nk_dot_init_scaled_f32_powervsx_,
                                  nk_load_scaled_f16x32_powervsx_, nk_dot_update_scaled_f32x32_powervsx_,
                                  nk_dot_reduce_scaled_f32_powervsx_, /*depth_simd_dimensions=*/32, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_powervsx_, nk_f16_t, nk_dot_operand_scaled_f32x32_powervsx_t,
                                   nk_dot_state_scaled_f32_powervsx_t, nk_dot_init_scaled_f32_powervsx_,
                                   nk_load_scaled_f16x32_powervsx_, nk_dot_update_scaled_f32x32_powervsx_,
                                   nk_dot_reduce_scaled_f32_powervsx_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_powervsx_, nk_dots_pack_mxfp8e4m3_powervsx_,
                                    nk_dots_tile_mxfp8e4m3_powervsx_, nk_dots_sumsq_mxfp8e4m3_powervsx_,
                                    nk_dots_recompute_mxfp8e4m3_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_powervsx_, nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k,
                                    nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_powervsx_, nk_dots_pack_mxfp8e4m3_powervsx_,
                                       nk_dots_tile_mxfp8e4m3_powervsx_, nk_dots_sumsq_mxfp8e4m3_powervsx_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_powervsx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_powervsx_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e5m2x8_to_f16x8_powervsx_, nk_partial_load_e5m2x8_to_f16x8_powervsx_,
                     nk_store_b128_powervsx_, nk_partial_store_b16x8_powervsx_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e5m2_serial_, /*simd_width=*/8,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_powervsx_, nk_f16_t, nk_dot_operand_scaled_f32x32_powervsx_t,
                                  nk_dot_state_scaled_f32_powervsx_t, nk_dot_init_scaled_f32_powervsx_,
                                  nk_load_scaled_f16x32_powervsx_, nk_dot_update_scaled_f32x32_powervsx_,
                                  nk_dot_reduce_scaled_f32_powervsx_, /*depth_simd_dimensions=*/32, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_powervsx_, nk_f16_t, nk_dot_operand_scaled_f32x32_powervsx_t,
                                   nk_dot_state_scaled_f32_powervsx_t, nk_dot_init_scaled_f32_powervsx_,
                                   nk_load_scaled_f16x32_powervsx_, nk_dot_update_scaled_f32x32_powervsx_,
                                   nk_dot_reduce_scaled_f32_powervsx_, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_powervsx_, nk_dots_pack_mxfp8e5m2_powervsx_,
                                    nk_dots_tile_mxfp8e5m2_powervsx_, nk_dots_sumsq_mxfp8e5m2_powervsx_,
                                    nk_dots_recompute_mxfp8e5m2_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_powervsx_, nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k,
                                    nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_powervsx_, nk_dots_pack_mxfp8e5m2_powervsx_,
                                       nk_dots_tile_mxfp8e5m2_powervsx_, nk_dots_sumsq_mxfp8e5m2_powervsx_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_powervsx_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_POWERVSX

#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F32
/* F32 GEMM: depth_simd_dimensions=4 (4 f32s = 16 bytes = VSX register width, f64 accumulation) */
nk_define_dots_pack_entries_(f32, powervsx, nk_f32_t, nk_f64_t, nk_dots_pack_f32_powervsx_, /*depth_simd_dimensions=*/2,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f32, powervsx, nk_f64_t, nk_dots_packed_f32_powervsx_, nk_dots_symmetric_f32_powervsx_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_powervsx(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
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
    nk_dots_transpose_rows_b32_powervsx_((nk_u32_t const *)b, b_stride, columns_begin, columns_end, depth,
                                         (nk_u32_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_f32_serial_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_U1
/* U1 GEMM: depth_simd_dimensions=128 (128 bits = 16 bytes = VSX register width) */
nk_define_dots_pack_entries_(u1, powervsx, nk_u1x8_t, nk_u32_t, nk_dots_pack_u1_powervsx_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u1, powervsx, nk_u32_t, nk_dots_packed_u1_powervsx_, nk_dots_symmetric_u1_powervsx_)
#endif

#if NUMKONG_DTYPE_BF16
/* BF16 GEMM: depth_simd_dimensions=8 (8 bf16s = 16 bytes = VSX register width) */
nk_define_dots_pack_entries_(bf16, powervsx, nk_bf16_t, nk_f32_t, nk_dots_pack_bf16_powervsx_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, bf16, powervsx, nk_f32_t, nk_dots_packed_bf16_powervsx_, nk_dots_symmetric_bf16_powervsx_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_powervsx(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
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
    nk_dots_transpose_rows_b16_powervsx_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                         (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_bf16_serial_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F16
/* F16 GEMM: depth_simd_dimensions=8 (8 f16s = 16 bytes = VSX register width) */
nk_define_dots_pack_entries_(f16, powervsx, nk_f16_t, nk_f32_t, nk_dots_pack_f16_powervsx_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f16, powervsx, nk_f32_t, nk_dots_packed_f16_powervsx_, nk_dots_symmetric_f16_powervsx_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_powervsx(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                             nk_size_t b_stride, void *b_packed,
                                                             nk_size_t columns_begin, nk_size_t columns_end,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/8, sizeof(nk_f16_t),
                                                              columns_begin);
    nk_f16_t *packed = (nk_f16_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_powervsx_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                         (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_f16_serial_(packed + column * values_stride, depth, sizeof(nk_f16_t));
    return nk_success_k;
}

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=16, compensated (algebraic bias, column sums precomputed) */
nk_define_dots_pack_entries_(i8, powervsx, nk_i8_t, nk_u32_t, nk_dots_pack_i8_powervsx_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/4)
nk_define_dots_entries_(dots, i8, powervsx, nk_i32_t, nk_dots_packed_i8_powervsx_, nk_dots_symmetric_i8_powervsx_)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=16 (16 u8s = 16 bytes = VSX register width) */
nk_define_dots_pack_entries_(u8, powervsx, nk_u8_t, nk_u32_t, nk_dots_pack_u8_powervsx_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u8, powervsx, nk_u32_t, nk_dots_packed_u8_powervsx_, nk_dots_symmetric_u8_powervsx_)
#endif

#if NUMKONG_DTYPE_F64
/* F64 GEMM: depth_simd_dimensions=2 (2 f64s = 16 bytes = VSX register width) */
nk_define_dots_pack_entries_(f64, powervsx, nk_f64_t, nk_f64_t, nk_dots_pack_f64_powervsx_, /*depth_simd_dimensions=*/2,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f64, powervsx, nk_f64_t, nk_dots_packed_f64_powervsx_, nk_dots_symmetric_f64_powervsx_)
#endif

/*  NVFP4 GEMM on the streaming kit: integer block partials, one F32 flush per 128-element step, and
 *  one row per register tile */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_entries_(nvfp4, powervsx, nk_u16_t, nk_f32_t, nk_dots_pack_nvfp4_powervsx_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, nvfp4, powervsx, nk_f32_t, nk_dots_packed_nvfp4_powervsx_,
                        nk_dots_symmetric_nvfp4_powervsx_)
#endif

/*  MX GEMMs: one rebased scale byte per block, staged per call, block partials exact in integers
 *  or summed in F32, one flush per block, one row per register tile */
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_(mxfp4, powervsx, nk_u16_t, nk_f32_t, nk_dots_pack_mxfp4_powervsx_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp4, powervsx, nk_f32_t, nk_dots_packed_mxfp4_powervsx_,
                        nk_dots_symmetric_mxfp4_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, powervsx, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_powervsx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, powervsx, nk_f32_t, nk_dots_packed_mxfp6e2m3_powervsx_,
                        nk_dots_symmetric_mxfp6e2m3_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_entries_(mxfp6e3m2, powervsx, nk_i16_t, nk_f32_t, nk_dots_pack_mxfp6e3m2_powervsx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e3m2, powervsx, nk_f32_t, nk_dots_packed_mxfp6e3m2_powervsx_,
                        nk_dots_symmetric_mxfp6e3m2_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_entries_(mxfp8e4m3, powervsx, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_powervsx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e4m3, powervsx, nk_f32_t, nk_dots_packed_mxfp8e4m3_powervsx_,
                        nk_dots_symmetric_mxfp8e4m3_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_(mxfp8e5m2, powervsx, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_powervsx_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e5m2, powervsx, nk_f32_t, nk_dots_packed_mxfp8e5m2_powervsx_,
                        nk_dots_symmetric_mxfp8e5m2_powervsx_)
#endif
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_POWERVSX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERVSX_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_DOTS_POWERVSX_H
