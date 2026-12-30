/**
 *  @file include/numkong/dots/neon.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SIMD-accelerated Batched Dot Products for NEON.
 *
 *  @sa c/numkong/dots.h
 *
 *  Block-scaled packs here and in @c neonsdot decode the codes into the integer or F16 values their
 *  updates read and the scales into F32 or F64, so no row tile decodes B again.
 */
#ifndef NUMKONG_DOTS_NEON_H
#define NUMKONG_DOTS_NEON_H

/*  Block-scaled packs hold B lifted to integers or widened to F16, in the layout the A panels
 *  share, and scale rows of F32 scales, rebased per column and times the lift, followed by the raw
 *  codes. The writers and exact-path readers serve every Arm tier that shares these packs. */

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEON_

#include "numkong/dots/serial.h" // `nk_dots_packed_buffer_header_t`
#include "numkong/dot/neon.h"    // `nk_dot_state_scaled_f32_neon_t`
#include "numkong/reduce/neon.h" // `nk_reduce_moments_chunked_f32_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

/** Element @p index of an E2M1 pack row, read back from where @c nk_e2m1x64_to_i8x64_neon_ puts it:
 *  even elements in the first two registers, odd ones in the last two. */
NUMKONG_INLINE nk_f32_t nk_e2m1_lanes_load_f32_neon_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_size_t const within = index % 64, byte = within % 32 / 2, word = byte / 4;
    nk_size_t const lane_register = (within & 1 ? 2 : 0) + (word & 1), slot = within / 32 * 2 + word / 2;
    nk_i8_t const *lanes = (nk_i8_t const *)row;
    return 0.5f * lanes[index / 64 * 64 + lane_register * 16 + slot * 4 + byte % 4];
}

/** Element @p index of an MXFP4 pack row, read back from where @c nk_e2m1x128_to_i8x128_neon_ puts
 *  it. */
NUMKONG_INLINE nk_f32_t nk_e2m1x128_lanes_load_f32_neon_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_size_t const within = index % 128, element = within % 32;
    nk_i8_t const *lanes = (nk_i8_t const *)row;
    return 0.5f * lanes[index / 128 * 128 + (element & 1) * 64 + element / 8 * 16 + within / 32 * 4 + element / 2 % 4];
}

/** Element @p index of an MXFP6 E2M3 pack row, read back from where @c nk_e2m3x128_to_i8x128_neon_
 *  puts it. */
NUMKONG_INLINE nk_f32_t nk_e2m3x128_lanes_load_f32_neon_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_size_t const within = index % 128, element = within % 32;
    nk_i8_t const *lanes = (nk_i8_t const *)row;
    return 0.125f * lanes[index / 128 * 128 + element / 4 * 16 + within / 32 * 4 + element % 4];
}

/** Element @p index of an E3M2 pack row, lifted by sixteen to I16 in element order. */
NUMKONG_INLINE nk_f32_t nk_e3m2_lifted_load_f32_neon_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_i16_t const *lifted = (nk_i16_t const *)row;
    return 0.0625f * lifted[index];
}

/** Element @p index of an FP8 pack row, widened to F16 in element order. */
NUMKONG_INLINE nk_f32_t nk_f16_load_f32_neon_(nk_u8_t const *row, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_f32_t value;
    nk_f16_to_f32_serial_((nk_f16_t const *)row + index, &value);
    return value;
}

/*  The exact paths over these packs, which every Arm tier sharing them passes to its kernels */
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_nvfp4_neon_, nk_nvfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_lanes_load_f32_neon_, nk_ue4m3_split_serial_, /*block_size=*/16)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp4_neon_, nk_mxfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1x128_lanes_load_f32_neon_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e2m3_neon_, nk_mxfp6e2m3_k, nk_e2m3_load_f32_serial_,
                                       nk_e2m3x128_lanes_load_f32_neon_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e3m2_neon_, nk_mxfp6e3m2_k, nk_e3m2_load_f32_serial_,
                                       nk_e3m2_lifted_load_f32_neon_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e4m3_neon_, nk_mxfp8e4m3_k, nk_e4m3_load_f32_serial_,
                                       nk_f16_load_f32_neon_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e5m2_neon_, nk_mxfp8e5m2_k, nk_e5m2_load_f32_serial_,
                                       nk_f16_load_f32_neon_, nk_ue8m0_split_serial_, /*block_size=*/32)

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif

/** Decodes @p count one-byte scales at @p codes, a multiple of 16, into the F32 slots ending at
 *  @p end in lane order: groups of four blocks run last group first, each in block order, so one
 *  load gives a four-block step its scales. UE8M0 codes are rebased by @p base first, 0x00 and 0xFF
 *  kept; values match @c nk_dots_scales_to_f32_serial_ bit for bit. */
NUMKONG_INLINE void nk_dots_scales_to_f32_neon_(nk_block_scaled_format_t format, nk_u8_t const *codes, nk_size_t count,
                                                nk_i32_t base, nk_u8_t *end) {
    int const ue4m3 = format.scale_dtype == nk_ue4m3_k;
    for (nk_size_t block = 0; block != count; block += 16) {
        uint8x16_t codes_u8x16 = vld1q_u8(codes + block);
        if (ue4m3) codes_u8x16 = vandq_u8(codes_u8x16, vdupq_n_u8(0x7F));
        else {
            uint8x16_t const kept_u8x16 = vorrq_u8(vceqzq_u8(codes_u8x16), vceqq_u8(codes_u8x16, vdupq_n_u8(0xFF)));
            codes_u8x16 = vbslq_u8(kept_u8x16, codes_u8x16, vsubq_u8(codes_u8x16, vdupq_n_u8((nk_u8_t)base)));
        }
        uint16x8_t const low_u16x8 = vmovl_u8(vget_low_u8(codes_u8x16)), high_u16x8 = vmovl_high_u8(codes_u8x16);
        uint32x4_t codes_u32x4[4] = {vmovl_u16(vget_low_u16(low_u16x8)), vmovl_high_u16(low_u16x8),
                                     vmovl_u16(vget_low_u16(high_u16x8)), vmovl_high_u16(high_u16x8)};
        float32x4x4_t groups_f32x4x4;
        for (nk_size_t group = 0; group != 4; ++group) {
            uint32x4_t const code_u32x4 = codes_u32x4[group];
            uint32x4_t bits_u32x4;
            if (ue4m3) {
                // Normals rebias the exponent by 120, and subnormals are the mantissa times 2⁻⁹
                uint32x4_t const normal_u32x4 = vaddq_u32(vshlq_n_u32(code_u32x4, 20), vdupq_n_u32(0x3C000000));
                uint32x4_t const subnormal_u32x4 = vreinterpretq_u32_f32(vcvtq_n_f32_u32(code_u32x4, 9));
                bits_u32x4 = vbslq_u32(vcltq_u32(code_u32x4, vdupq_n_u32(8)), subnormal_u32x4, normal_u32x4);
                bits_u32x4 = vbslq_u32(vceqq_u32(code_u32x4, vdupq_n_u32(0x7F)), vdupq_n_u32(0x7FC00000), bits_u32x4);
            }
            else
                bits_u32x4 = vorrq_u32(vshlq_n_u32(code_u32x4, 23),
                                       vandq_u32(vceqq_u32(code_u32x4, vdupq_n_u32(0xFF)), vdupq_n_u32(0x00400000)));
            groups_f32x4x4.val[3 - group] = vreinterpretq_f32_u32(bits_u32x4);
        }
        vst1q_f32_x4((nk_f32_t *)(end - 4 * block - 64), groups_f32x4x4);
    }
}

/** Stages scale rows as @c nk_dots_scales_stage_serial_ does, but with their F32 decodes in the
 *  order that @c nk_dots_scales_to_f32_neon_ gives them. */
NUMKONG_INLINE nk_u8_t const *nk_dots_scales_stage_neon_(nk_block_scaled_format_t format, nk_u8_t const *codes,
                                                         nk_size_t codes_stride, nk_size_t blocks, nk_size_t rows,
                                                         nk_u8_t *staged, nk_size_t *staged_stride) {
    nk_size_t const stride = nk_size_round_up_to_multiple_(blocks * 5, 4);
    *staged_stride = stride;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_u8_t *bytes = staged + row * stride + blocks * 4;
        nk_dots_scales_to_f32_neon_(format, codes + row * codes_stride, blocks, 0, bytes);
        for (nk_size_t block = 0; block != blocks; block += 16)
            vst1q_u8(bytes + block, vld1q_u8(codes + row * codes_stride + block));
    }
    return staged + blocks * 4;
}

/** Decodes whole vectors' scales as @c nk_dots_scales_table_serial_ does, in the order of
 *  @c nk_dots_scales_to_f32_neon_, whose last 16 blocks need a zero-padded copy. */
NUMKONG_INLINE void nk_dots_scales_table_neon_(nk_block_scaled_format_t format, nk_u8_t const *codes, nk_size_t stride,
                                               nk_size_t blocks, nk_size_t rows, nk_size_t table_blocks,
                                               nk_f32_t *table) {
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_u8_t const *row_codes = codes + row * stride;
        nk_u8_t *row_end = (nk_u8_t *)(table + (row + 1) * table_blocks);
        nk_u8_t tail[32] = {0};
        nk_i32_t spread;
        nk_i32_t const base = format.scale_dtype == nk_ue8m0_k ? nk_dots_scales_base_serial_(row_codes, blocks, &spread)
                                                               : 0;
        nk_size_t const whole = blocks - blocks % 16;
        for (nk_size_t block = whole; block != blocks; ++block) tail[block - whole] = row_codes[block];
        nk_dots_scales_to_f32_neon_(format, row_codes, whole, base, row_end);
        nk_dots_scales_to_f32_neon_(format, tail, table_blocks - whole, base, row_end - 4 * whole);
    }
}

#pragma region Norms

NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f64_neon_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_reduce_moments_chunked_f64_neon_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f32_neon_(nk_f32_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_reduce_moments_chunked_f32_neon_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_f16_neon_(nk_f16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_f16_neon_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e4m3_neon_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e4m3_neon_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e5m2_neon_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e5m2_neon_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m3_neon_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e2m3_neon_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e3m2_neon_(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e3m2_neon_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sum_u1_neon_(nk_u1x8_t const *data, nk_size_t count_bits, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u1_neon_(data, count_bits, &sum, &sumsq);
    return (nk_u32_t)sum;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_bf16_neon_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_bf16_neon_(data, count, &sum, &sumsq);
    nk_reduce_moments_recompute_bf16_serial_(data, count, sizeof(nk_bf16_t), &sum, &sumsq);
    return sumsq;
}

#pragma endregion Norms

/** Transposes the 8 × 8 block of 16-bit values in @p rows_u16x8 in place. */
NUMKONG_INLINE void nk_dots_transpose_b16x8x8_neon_(uint16x8_t *rows_u16x8) {
    uint16x8x2_t const pair01_u16x8x2 = vtrnq_u16(rows_u16x8[0], rows_u16x8[1]);
    uint16x8x2_t const pair23_u16x8x2 = vtrnq_u16(rows_u16x8[2], rows_u16x8[3]);
    uint16x8x2_t const pair45_u16x8x2 = vtrnq_u16(rows_u16x8[4], rows_u16x8[5]);
    uint16x8x2_t const pair67_u16x8x2 = vtrnq_u16(rows_u16x8[6], rows_u16x8[7]);
    uint32x4x2_t const even0123_u32x4x2 = vtrnq_u32(vreinterpretq_u32_u16(pair01_u16x8x2.val[0]),
                                                    vreinterpretq_u32_u16(pair23_u16x8x2.val[0]));
    uint32x4x2_t const odd0123_u32x4x2 = vtrnq_u32(vreinterpretq_u32_u16(pair01_u16x8x2.val[1]),
                                                   vreinterpretq_u32_u16(pair23_u16x8x2.val[1]));
    uint32x4x2_t const even4567_u32x4x2 = vtrnq_u32(vreinterpretq_u32_u16(pair45_u16x8x2.val[0]),
                                                    vreinterpretq_u32_u16(pair67_u16x8x2.val[0]));
    uint32x4x2_t const odd4567_u32x4x2 = vtrnq_u32(vreinterpretq_u32_u16(pair45_u16x8x2.val[1]),
                                                   vreinterpretq_u32_u16(pair67_u16x8x2.val[1]));
    uint32x4_t const halves_u32x4[4][2] = {{even0123_u32x4x2.val[0], even4567_u32x4x2.val[0]},
                                           {odd0123_u32x4x2.val[0], odd4567_u32x4x2.val[0]},
                                           {even0123_u32x4x2.val[1], even4567_u32x4x2.val[1]},
                                           {odd0123_u32x4x2.val[1], odd4567_u32x4x2.val[1]}};
    for (nk_size_t column = 0; column != 4; ++column) {
        uint64x2_t const top_u64x2 = vreinterpretq_u64_u32(halves_u32x4[column][0]);
        uint64x2_t const bottom_u64x2 = vreinterpretq_u64_u32(halves_u32x4[column][1]);
        rows_u16x8[column] = vreinterpretq_u16_u64(vzip1q_u64(top_u64x2, bottom_u64x2));
        rows_u16x8[column + 4] = vreinterpretq_u16_u64(vzip2q_u64(top_u64x2, bottom_u64x2));
    }
}

/** Transposes the 4 × 4 block of 32-bit values in @p rows_u32x4 in place. */
NUMKONG_INLINE void nk_dots_transpose_b32x4x4_neon_(uint32x4_t *rows_u32x4) {
    uint32x4x2_t const pair01_u32x4x2 = vtrnq_u32(rows_u32x4[0], rows_u32x4[1]);
    uint32x4x2_t const pair23_u32x4x2 = vtrnq_u32(rows_u32x4[2], rows_u32x4[3]);
    for (nk_size_t column = 0; column != 2; ++column) {
        uint64x2_t const top_u64x2 = vreinterpretq_u64_u32(pair01_u32x4x2.val[column]);
        uint64x2_t const bottom_u64x2 = vreinterpretq_u64_u32(pair23_u32x4x2.val[column]);
        rows_u32x4[column] = vreinterpretq_u32_u64(vzip1q_u64(top_u64x2, bottom_u64x2));
        rows_u32x4[column + 2] = vreinterpretq_u32_u64(vzip2q_u64(top_u64x2, bottom_u64x2));
    }
}

/** Loads @p count of at most 8 16-bit values, zeroing the rest. */
NUMKONG_INLINE uint16x8_t nk_dots_load_b16x8_neon_(nk_u16_t const *source, nk_size_t count) {
    if (count >= 8) return vld1q_u16(source);
    nk_b128_vec_t partial_vec;
    nk_partial_load_b16x8_neon_(source, &partial_vec, count);
    return partial_vec.u16x8;
}

/** Stores the first @p count of at most 8 16-bit values. */
NUMKONG_INLINE void nk_dots_store_b16x8_neon_(nk_u16_t *target, uint16x8_t values_u16x8, nk_size_t count) {
    if (count >= 8) {
        vst1q_u16(target, values_u16x8);
        return;
    }
    nk_b128_vec_t partial_vec;
    partial_vec.u16x8 = values_u16x8;
    nk_partial_store_b16x8_neon_(&partial_vec, target, count);
}

/** Writes columns @p columns_begin to @p columns_end of a matrix of @p depth rows of 16-bit values
 *  as rows of @p values_stride values each, zero past @p depth, through 8 × 8 transposes. */
NUMKONG_INLINE void nk_dots_transpose_rows_b16_neon_(nk_u16_t const *source, nk_size_t source_stride,
                                                     nk_size_t columns_begin, nk_size_t columns_end, nk_size_t depth,
                                                     nk_u16_t *rows, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 8) {
        nk_size_t const block_columns = columns_end - column < 8 ? columns_end - column : 8;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 8) {
            nk_size_t const block_depth = depth - depth_first < 8 ? depth - depth_first : 8;
            uint16x8_t block_u16x8[8];
            for (nk_size_t offset = 0; offset != 8; ++offset)
                block_u16x8[offset] = offset < block_depth ? nk_dots_load_b16x8_neon_(
                                                                 (nk_u16_t const *)nk_advance_bytes_const_(
                                                                     source, (depth_first + offset) * source_stride) +
                                                                     column,
                                                                 block_columns)
                                                           : vdupq_n_u16(0);
            nk_dots_transpose_b16x8x8_neon_(block_u16x8);
            for (nk_size_t offset = 0; offset != block_columns; ++offset)
                nk_dots_store_b16x8_neon_(rows + (column - columns_begin + offset) * values_stride + depth_first,
                                          block_u16x8[offset], block_depth);
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

/** Loads @p count of at most 4 32-bit values, zeroing the rest. */
NUMKONG_INLINE uint32x4_t nk_dots_load_b32x4_neon_(nk_u32_t const *source, nk_size_t count) {
    if (count >= 4) return vld1q_u32(source);
    nk_b128_vec_t partial_vec;
    nk_partial_load_b32x4_neon_(source, &partial_vec, count);
    return partial_vec.u32x4;
}

/** Stores the first @p count of at most 4 32-bit values. */
NUMKONG_INLINE void nk_dots_store_b32x4_neon_(nk_u32_t *target, uint32x4_t values_u32x4, nk_size_t count) {
    if (count >= 4) {
        vst1q_u32(target, values_u32x4);
        return;
    }
    nk_b128_vec_t partial_vec;
    partial_vec.u32x4 = values_u32x4;
    nk_partial_store_b32x4_neon_(&partial_vec, target, count);
}

/** Writes columns @p columns_begin to @p columns_end of a matrix of @p depth rows of 32-bit values
 *  as rows of @p values_stride values each, zero past @p depth, through 4 × 4 transposes. */
NUMKONG_INLINE void nk_dots_transpose_rows_b32_neon_(nk_u32_t const *source, nk_size_t source_stride,
                                                     nk_size_t columns_begin, nk_size_t columns_end, nk_size_t depth,
                                                     nk_u32_t *rows, nk_size_t values_stride) {
    for (nk_size_t column = columns_begin; column < columns_end; column += 4) {
        nk_size_t const block_columns = columns_end - column < 4 ? columns_end - column : 4;
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 4) {
            nk_size_t const block_depth = depth - depth_first < 4 ? depth - depth_first : 4;
            uint32x4_t block_u32x4[4];
            for (nk_size_t offset = 0; offset != 4; ++offset)
                block_u32x4[offset] = offset < block_depth ? nk_dots_load_b32x4_neon_(
                                                                 (nk_u32_t const *)nk_advance_bytes_const_(
                                                                     source, (depth_first + offset) * source_stride) +
                                                                     column,
                                                                 block_columns)
                                                           : vdupq_n_u32(0);
            nk_dots_transpose_b32x4x4_neon_(block_u32x4);
            for (nk_size_t offset = 0; offset != block_columns; ++offset)
                nk_dots_store_b32x4_neon_(rows + (column - columns_begin + offset) * values_stride + depth_first,
                                          block_u32x4[offset], block_depth);
        }
        for (nk_size_t offset = 0; offset != block_columns; ++offset)
            for (nk_size_t pad = depth; pad < values_stride; ++pad)
                rows[(column - columns_begin + offset) * values_stride + pad] = 0;
    }
}

/** Loads @p count of at most 4 F32 values, zeroing the rest. */
NUMKONG_INLINE float32x4_t nk_dots_load_f32x4_neon_(nk_f32_t const *source, nk_size_t count) {
    if (count >= 4) return vld1q_f32(source);
    nk_b128_vec_t partial_vec;
    nk_partial_load_b32x4_neon_(source, &partial_vec, count);
    return partial_vec.f32x4;
}

/** Stores the first @p count of at most 4 F32 values. */
NUMKONG_INLINE void nk_dots_store_f32x4_neon_(nk_f32_t *target, float32x4_t values_f32x4, nk_size_t count) {
    if (count >= 4) {
        vst1q_f32(target, values_f32x4);
        return;
    }
    nk_b128_vec_t partial_vec;
    partial_vec.f32x4 = values_f32x4;
    nk_partial_store_b32x4_neon_(&partial_vec, target, count);
}

/** Copies up to 8 of the output gradient's columns over @p rows rows into a contiguous sliver of
 *  8 values per row, zero past @p sliver_columns. */
NUMKONG_INLINE void nk_dots_gradients_sliver_neon_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                   nk_size_t rows, nk_size_t sliver_columns, nk_f32_t *sliver) {
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gradients = (nk_f32_t const *)nk_advance_bytes_const_(c_gradient, row * c_gradient_stride);
        vst1q_f32(sliver + row * 8, nk_dots_load_f32x4_neon_(gradients, sliver_columns));
        vst1q_f32(sliver + row * 8 + 4,
                  sliver_columns > 4 ? nk_dots_load_f32x4_neon_(gradients + 4, sliver_columns - 4) : vdupq_n_f32(0));
    }
}

/** Adds one row's 8 output gradients times one panel row's 12 values into @p accumulators_f32x4,
 *  copying the gradients to @p sliver_row unless it is null. */
NUMKONG_INLINE void nk_dots_gradients_row_f32_neon_(nk_f32_t const *gradients_row, nk_f32_t const *panel_row,
                                                    nk_f32_t *sliver_row, float32x4_t accumulators_f32x4[8][3]) {
    float32x4_t const gradients_low_f32x4 = vld1q_f32(gradients_row),
                      gradients_high_f32x4 = vld1q_f32(gradients_row + 4);
    if (sliver_row) vst1q_f32(sliver_row, gradients_low_f32x4), vst1q_f32(sliver_row + 4, gradients_high_f32x4);
    float32x4_t const values_f32x4[3] = {vld1q_f32(panel_row), vld1q_f32(panel_row + 4), vld1q_f32(panel_row + 8)};
    accumulators_f32x4[0][0] = vfmaq_laneq_f32(accumulators_f32x4[0][0], values_f32x4[0], gradients_low_f32x4, 0);
    accumulators_f32x4[0][1] = vfmaq_laneq_f32(accumulators_f32x4[0][1], values_f32x4[1], gradients_low_f32x4, 0);
    accumulators_f32x4[0][2] = vfmaq_laneq_f32(accumulators_f32x4[0][2], values_f32x4[2], gradients_low_f32x4, 0);
    accumulators_f32x4[1][0] = vfmaq_laneq_f32(accumulators_f32x4[1][0], values_f32x4[0], gradients_low_f32x4, 1);
    accumulators_f32x4[1][1] = vfmaq_laneq_f32(accumulators_f32x4[1][1], values_f32x4[1], gradients_low_f32x4, 1);
    accumulators_f32x4[1][2] = vfmaq_laneq_f32(accumulators_f32x4[1][2], values_f32x4[2], gradients_low_f32x4, 1);
    accumulators_f32x4[2][0] = vfmaq_laneq_f32(accumulators_f32x4[2][0], values_f32x4[0], gradients_low_f32x4, 2);
    accumulators_f32x4[2][1] = vfmaq_laneq_f32(accumulators_f32x4[2][1], values_f32x4[1], gradients_low_f32x4, 2);
    accumulators_f32x4[2][2] = vfmaq_laneq_f32(accumulators_f32x4[2][2], values_f32x4[2], gradients_low_f32x4, 2);
    accumulators_f32x4[3][0] = vfmaq_laneq_f32(accumulators_f32x4[3][0], values_f32x4[0], gradients_low_f32x4, 3);
    accumulators_f32x4[3][1] = vfmaq_laneq_f32(accumulators_f32x4[3][1], values_f32x4[1], gradients_low_f32x4, 3);
    accumulators_f32x4[3][2] = vfmaq_laneq_f32(accumulators_f32x4[3][2], values_f32x4[2], gradients_low_f32x4, 3);
    accumulators_f32x4[4][0] = vfmaq_laneq_f32(accumulators_f32x4[4][0], values_f32x4[0], gradients_high_f32x4, 0);
    accumulators_f32x4[4][1] = vfmaq_laneq_f32(accumulators_f32x4[4][1], values_f32x4[1], gradients_high_f32x4, 0);
    accumulators_f32x4[4][2] = vfmaq_laneq_f32(accumulators_f32x4[4][2], values_f32x4[2], gradients_high_f32x4, 0);
    accumulators_f32x4[5][0] = vfmaq_laneq_f32(accumulators_f32x4[5][0], values_f32x4[0], gradients_high_f32x4, 1);
    accumulators_f32x4[5][1] = vfmaq_laneq_f32(accumulators_f32x4[5][1], values_f32x4[1], gradients_high_f32x4, 1);
    accumulators_f32x4[5][2] = vfmaq_laneq_f32(accumulators_f32x4[5][2], values_f32x4[2], gradients_high_f32x4, 1);
    accumulators_f32x4[6][0] = vfmaq_laneq_f32(accumulators_f32x4[6][0], values_f32x4[0], gradients_high_f32x4, 2);
    accumulators_f32x4[6][1] = vfmaq_laneq_f32(accumulators_f32x4[6][1], values_f32x4[1], gradients_high_f32x4, 2);
    accumulators_f32x4[6][2] = vfmaq_laneq_f32(accumulators_f32x4[6][2], values_f32x4[2], gradients_high_f32x4, 2);
    accumulators_f32x4[7][0] = vfmaq_laneq_f32(accumulators_f32x4[7][0], values_f32x4[0], gradients_high_f32x4, 3);
    accumulators_f32x4[7][1] = vfmaq_laneq_f32(accumulators_f32x4[7][1], values_f32x4[1], gradients_high_f32x4, 3);
    accumulators_f32x4[7][2] = vfmaq_laneq_f32(accumulators_f32x4[7][2], values_f32x4[2], gradients_high_f32x4, 3);
}

/** Loads the live @p tile_columns by @p tile_depth values of a summed dB tile into the 8 by 12
 *  @p staging tile, zero past them, forming addresses only inside the live rows. */
NUMKONG_INLINE void nk_dots_gradients_stage_f32_neon_(nk_f32_t const *b_gradient, nk_size_t b_gradient_stride,
                                                      nk_size_t tile_columns, nk_size_t tile_depth, nk_f32_t *staging) {
    for (nk_size_t offset = 0; offset != 8 * 12; offset += 4) vst1q_f32(staging + offset, vdupq_n_f32(0));
    for (nk_size_t column = 0; column != tile_columns; ++column) {
        nk_f32_t const *b_gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(b_gradient,
                                                                                   column * b_gradient_stride);
        for (nk_size_t offset = 0; offset < tile_depth; offset += 4)
            vst1q_f32(staging + column * 12 + offset,
                      nk_dots_load_f32x4_neon_(b_gradient_row + offset, tile_depth - offset));
    }
}

/** Adds gradients[r][j] × panel[r][l] over @p rows rows, @p gradients_stride bytes apart, into up
 *  to 8 rows j by 12 columns l of @p b_gradient, from zero when @p summed_rows is zero, copying
 *  the gradients to @p sliver unless it is null. Ragged tiles go through an 8 by 12 staging tile,
 *  so the accumulators stay in registers. */
NUMKONG_INLINE void nk_dots_gradients_tile_f32_neon_(nk_f32_t const *gradients, nk_size_t gradients_stride,
                                                     nk_f32_t *sliver, nk_f32_t const *panel, nk_size_t rows,
                                                     nk_size_t tile_columns, nk_size_t tile_depth,
                                                     nk_size_t summed_rows, nk_f32_t *b_gradient,
                                                     nk_size_t b_gradient_stride) {
    nk_align_(64) nk_f32_t staging[8 * 12];
    nk_byte_t *target = (nk_byte_t *)b_gradient;
    nk_size_t target_stride = b_gradient_stride;
    nk_size_t const ragged = tile_columns != 8 || tile_depth != 12;
    if (ragged) {
        if (summed_rows)
            nk_dots_gradients_stage_f32_neon_(b_gradient, b_gradient_stride, tile_columns, tile_depth, staging);
        target = (nk_byte_t *)staging, target_stride = 12 * sizeof(nk_f32_t);
    }
    float32x4_t accumulators_f32x4[8][3];
    for (nk_size_t column = 0; column != 8; ++column)
        for (nk_size_t part = 0; part != 3; ++part)
            accumulators_f32x4[column][part] = summed_rows
                                                   ? vld1q_f32((nk_f32_t *)(target + column * target_stride) + part * 4)
                                                   : vdupq_n_f32(0);
    nk_byte_t const *gradients_rows = (nk_byte_t const *)gradients;
    nk_size_t row = 0;
    for (; row + 2 <= rows; row += 2) {
        nk_dots_gradients_row_f32_neon_((nk_f32_t const *)(gradients_rows + row * gradients_stride), panel + row * 12,
                                        sliver ? sliver + row * 8 : sliver, accumulators_f32x4);
        nk_dots_gradients_row_f32_neon_((nk_f32_t const *)(gradients_rows + (row + 1) * gradients_stride),
                                        panel + row * 12 + 12, sliver ? sliver + row * 8 + 8 : sliver,
                                        accumulators_f32x4);
    }
    if (row != rows)
        nk_dots_gradients_row_f32_neon_((nk_f32_t const *)(gradients_rows + row * gradients_stride), panel + row * 12,
                                        sliver ? sliver + row * 8 : sliver, accumulators_f32x4);
    for (nk_size_t column = 0; column != 8; ++column)
        for (nk_size_t part = 0; part != 3; ++part)
            vst1q_f32((nk_f32_t *)(target + column * target_stride) + part * 4, accumulators_f32x4[column][part]);
    if (!ragged) return;
    for (nk_size_t column = 0; column != tile_columns; ++column) {
        nk_f32_t *b_gradient_row = (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride);
        for (nk_size_t offset = 0; offset < tile_depth; offset += 4)
            nk_dots_store_f32x4_neon_(b_gradient_row + offset, vld1q_f32(staging + column * 12 + offset),
                                      tile_depth - offset);
    }
}

/** Adds the products of C's gradient over a block's rows with every 12-value panel of the block
 *  into every column of @p b_gradient, 8 columns by 12 depth values a tile. The first panel of 8
 *  whole columns reads C's gradient in place and copies it to a sliver the other panels reuse, so
 *  power-of-two strides never thrash an L1 set; ragged columns copy a zero-padded sliver first. */
NUMKONG_INLINE void nk_dots_gradients_columns_f32_neon_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                        nk_f32_t const *panels, nk_size_t rows, nk_size_t columns,
                                                        nk_size_t depth, nk_size_t summed_rows, nk_f32_t *b_gradient,
                                                        nk_size_t b_gradient_stride) {
    nk_align_(64) nk_f32_t sliver[128 * 8];
    for (nk_size_t column = 0; column < columns; column += 8) {
        nk_size_t const tile_columns = columns - column < 8 ? columns - column : 8;
        nk_f32_t *b_gradient_rows = (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride);
        nk_size_t depth_first = 0;
        if (tile_columns == 8) {
            nk_dots_gradients_tile_f32_neon_(c_gradient + column, c_gradient_stride, sliver, panels, rows, 8,
                                             depth < 12 ? depth : 12, summed_rows, b_gradient_rows, b_gradient_stride);
            depth_first = 12;
        }
        else nk_dots_gradients_sliver_neon_(c_gradient + column, c_gradient_stride, rows, tile_columns, sliver);
        for (; depth_first < depth; depth_first += 12)
            nk_dots_gradients_tile_f32_neon_(sliver, 8 * sizeof(nk_f32_t), NUMKONG_NULL, panels + depth_first * rows,
                                             rows, tile_columns, depth - depth_first < 12 ? depth - depth_first : 12,
                                             summed_rows, b_gradient_rows + depth_first, b_gradient_stride);
    }
}

/** Splits each finite nonzero lane of @p values_f32x4 as
 *  @c nk_dots_gradients_split_f32_serial_ does. */
NUMKONG_INLINE float32x4_t nk_dots_rebased_split_f32x4_neon_(float32x4_t values_f32x4, int32x4_t *exponent_i32x4) {
    uint32x4_t const subnormal_u32x4 = vceqzq_u32(
        vandq_u32(vreinterpretq_u32_f32(values_f32x4), vdupq_n_u32(0x7F800000u)));
    uint32x4_t const bits_u32x4 = vreinterpretq_u32_f32(
        vbslq_f32(subnormal_u32x4, vmulq_n_f32(values_f32x4, 0x1p64f), values_f32x4));
    *exponent_i32x4 = vsubq_s32(
        vsubq_s32(vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(bits_u32x4, 23), vdupq_n_u32(0xFFu))), vdupq_n_s32(126)),
        vreinterpretq_s32_u32(vandq_u32(subnormal_u32x4, vdupq_n_u32(64))));
    return vreinterpretq_f32_u32(vorrq_u32(vandq_u32(bits_u32x4, vdupq_n_u32(0x807FFFFFu)), vdupq_n_u32(0x3F000000u)));
}

/** @c nk_dots_gradients_rebased_scan_serial_ over four lanes of terms @p first_f32x4 times
 *  @p second_f32x4. */
NUMKONG_INLINE void nk_dots_rebased_scan_f32x4_neon_(float32x4_t first_f32x4, float32x4_t second_f32x4,
                                                     uint32x4_t *classes_u32x4, int32x4_t *exponent_i32x4) {
    uint32x4_t const infinity_u32x4 = vdupq_n_u32(0x7F800000u), largest_u32x4 = vdupq_n_u32(0x7F7FFFFFu);
    uint32x4_t const first_bits_u32x4 = vreinterpretq_u32_f32(first_f32x4);
    uint32x4_t const second_bits_u32x4 = vreinterpretq_u32_f32(second_f32x4);
    uint32x4_t const first_magnitude_u32x4 = vandq_u32(first_bits_u32x4, vdupq_n_u32(0x7FFFFFFFu));
    uint32x4_t const second_magnitude_u32x4 = vandq_u32(second_bits_u32x4, vdupq_n_u32(0x7FFFFFFFu));
    uint32x4_t const first_infinite_u32x4 = vceqq_u32(first_magnitude_u32x4, infinity_u32x4);
    uint32x4_t const second_infinite_u32x4 = vceqq_u32(second_magnitude_u32x4, infinity_u32x4);
    uint32x4_t const undefined_u32x4 = vorrq_u32(
        vorrq_u32(vcgtq_u32(first_magnitude_u32x4, infinity_u32x4), vcgtq_u32(second_magnitude_u32x4, infinity_u32x4)),
        vorrq_u32(vandq_u32(first_infinite_u32x4, vceqzq_u32(second_magnitude_u32x4)),
                  vandq_u32(second_infinite_u32x4, vceqzq_u32(first_magnitude_u32x4))));
    uint32x4_t const negative_u32x4 = vreinterpretq_u32_s32(
        vshrq_n_s32(vreinterpretq_s32_u32(veorq_u32(first_bits_u32x4, second_bits_u32x4)), 31));
    uint32x4_t const infinite_class_u32x4 = vandq_u32(vorrq_u32(first_infinite_u32x4, second_infinite_u32x4),
                                                      vbslq_u32(negative_u32x4, vdupq_n_u32(4), vdupq_n_u32(2)));
    *classes_u32x4 = vorrq_u32(*classes_u32x4,
                               vorrq_u32(vandq_u32(undefined_u32x4, vdupq_n_u32(1)), infinite_class_u32x4));
    uint32x4_t const finite_u32x4 = vandq_u32(
        vcltq_u32(vsubq_u32(first_magnitude_u32x4, vdupq_n_u32(1)), largest_u32x4),
        vcltq_u32(vsubq_u32(second_magnitude_u32x4, vdupq_n_u32(1)), largest_u32x4));
    int32x4_t first_exponent_i32x4, second_exponent_i32x4;
    nk_dots_rebased_split_f32x4_neon_(first_f32x4, &first_exponent_i32x4);
    nk_dots_rebased_split_f32x4_neon_(second_f32x4, &second_exponent_i32x4);
    *exponent_i32x4 = vbslq_s32(finite_u32x4,
                                vmaxq_s32(*exponent_i32x4, vaddq_s32(first_exponent_i32x4, second_exponent_i32x4)),
                                *exponent_i32x4);
}

/** @c nk_dots_gradients_rebased_add_serial_ over four lanes of terms @p first_f32x4 times
 *  @p second_f32x4. */
NUMKONG_INLINE float32x4_t nk_dots_rebased_add_f32x4_neon_(float32x4_t first_f32x4, float32x4_t second_f32x4,
                                                           int32x4_t exponent_i32x4, float32x4_t sum_f32x4) {
    int32x4_t first_exponent_i32x4, second_exponent_i32x4;
    float32x4_t const first_mantissa_f32x4 = nk_dots_rebased_split_f32x4_neon_(first_f32x4, &first_exponent_i32x4);
    float32x4_t const second_mantissa_f32x4 = nk_dots_rebased_split_f32x4_neon_(second_f32x4, &second_exponent_i32x4);
    int32x4_t const product_exponent_i32x4 = vaddq_s32(first_exponent_i32x4, second_exponent_i32x4);
    int32x4_t const shift_i32x4 = vsubq_s32(product_exponent_i32x4, exponent_i32x4);
    int32x4_t const lifted_i32x4 = vmaxq_s32(vaddq_s32(shift_i32x4, vdupq_n_s32(126)), vdupq_n_s32(-24));
    float32x4_t const rebased_first_f32x4 = vmulq_n_f32(
        vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(first_mantissa_f32x4), vshlq_n_s32(lifted_i32x4, 23))),
        0x1p-126f);
    uint32x4_t const live_u32x4 = vmvnq_u32(vorrq_u32(vceqzq_f32(first_f32x4), vceqzq_f32(second_f32x4)));
    return vfmaq_f32(sum_f32x4,
                     vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(rebased_first_f32x4), live_u32x4)),
                     second_mantissa_f32x4);
}

/** Writes the rebased sum of @c nk_dots_gradients_rebased_f32_serial_ from each lane to the
 *  matching one of the first @p live outputs at @p outputs that is infinite or NaN. */
NUMKONG_INLINE void nk_dots_rebased_store_f32x4_neon_(float32x4_t sum_f32x4, int32x4_t exponent_i32x4,
                                                      uint32x4_t classes_u32x4, nk_f32_t *outputs, nk_size_t live) {
    nk_b128_vec_t sum_vec, exponent_vec, classes_vec;
    sum_vec.f32x4 = sum_f32x4, exponent_vec.i32x4 = exponent_i32x4, classes_vec.u32x4 = classes_u32x4;
    for (nk_size_t lane = 0; lane != live; ++lane) {
        if (nk_dots_gradients_finite_serial_(outputs + lane, 1)) continue;
        nk_dots_gradients_rebased_serial_t const rebased = {sum_vec.f32s[lane], exponent_vec.i32s[lane],
                                                            classes_vec.u32s[lane]};
        outputs[lane] = nk_dots_gradients_rebased_f32_serial_(&rebased);
    }
}

/** Widens the first @p live of at most 4 BF16 values at @p source to F32, zero past them. */
NUMKONG_INLINE float32x4_t nk_dots_rebased_load_bf16x4_neon_(void const *source, nk_size_t live) {
    nk_b64_vec_t values_vec;
    nk_partial_load_b16x4_neon_(source, &values_vec, live);
    return vreinterpretq_f32_u32(vshll_n_u16(values_vec.u16x4, 16));
}

/** Widens the first @p live of at most 4 F16 values at @p source to F32, zero past them. */
NUMKONG_INLINE float32x4_t nk_dots_rebased_load_f16x4_neon_(void const *source, nk_size_t live) {
    nk_b64_vec_t values_vec;
    nk_partial_load_b16x4_neon_(source, &values_vec, live);
    return vcvt_f32_f16(vreinterpret_f16_u16(values_vec.u16x4));
}

/** @c nk_dots_gradients_rebase_row_bf16_serial_ four depth values at a time: each lane sums
 *  its rows in order with the same operations, so the outputs match it bit for bit. */
NUMKONG_INLINE void nk_dots_gradients_rebase_row_bf16_neon_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                            nk_bf16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                            nk_size_t depth, nk_f32_t *b_gradient) {
    if (nk_dots_gradients_finite_serial_(b_gradient, depth)) return;
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 4) {
        nk_size_t const live = depth - depth_index < 4 ? depth - depth_index : 4;
        if (nk_dots_gradients_finite_serial_(b_gradient + depth_index, live)) continue;
        nk_byte_t const *a_column = (nk_byte_t const *)(a + depth_index), *c_column = (nk_byte_t const *)c_gradient;
        uint32x4_t classes_u32x4 = vdupq_n_u32(0);
        int32x4_t exponent_i32x4 = vdupq_n_s32(-(1 << 30));
        float32x4_t sum_f32x4 = vdupq_n_f32(0);
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_rebased_scan_f32x4_neon_(
                vdupq_n_f32(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_bf16x4_neon_(a_column + row * a_stride, live), &classes_u32x4, &exponent_i32x4);
        for (nk_size_t row = 0; row < rows; ++row)
            sum_f32x4 = nk_dots_rebased_add_f32x4_neon_(
                vdupq_n_f32(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_bf16x4_neon_(a_column + row * a_stride, live), exponent_i32x4, sum_f32x4);
        nk_dots_rebased_store_f32x4_neon_(sum_f32x4, exponent_i32x4, classes_u32x4, b_gradient + depth_index, live);
    }
}

/** The F16 twin of @c nk_dots_gradients_rebase_row_bf16_neon_. */
NUMKONG_INLINE void nk_dots_gradients_rebase_row_f16_neon_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                           nk_f16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                           nk_size_t depth, nk_f32_t *b_gradient) {
    if (nk_dots_gradients_finite_serial_(b_gradient, depth)) return;
    for (nk_size_t depth_index = 0; depth_index < depth; depth_index += 4) {
        nk_size_t const live = depth - depth_index < 4 ? depth - depth_index : 4;
        if (nk_dots_gradients_finite_serial_(b_gradient + depth_index, live)) continue;
        nk_byte_t const *a_column = (nk_byte_t const *)(a + depth_index), *c_column = (nk_byte_t const *)c_gradient;
        uint32x4_t classes_u32x4 = vdupq_n_u32(0);
        int32x4_t exponent_i32x4 = vdupq_n_s32(-(1 << 30));
        float32x4_t sum_f32x4 = vdupq_n_f32(0);
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_rebased_scan_f32x4_neon_(
                vdupq_n_f32(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_f16x4_neon_(a_column + row * a_stride, live), &classes_u32x4, &exponent_i32x4);
        for (nk_size_t row = 0; row < rows; ++row)
            sum_f32x4 = nk_dots_rebased_add_f32x4_neon_(
                vdupq_n_f32(nk_dots_gradients_load_f32_serial_(c_column + row * c_gradient_stride)),
                nk_dots_rebased_load_f16x4_neon_(a_column + row * a_stride, live), exponent_i32x4, sum_f32x4);
        nk_dots_rebased_store_f32x4_neon_(sum_f32x4, exponent_i32x4, classes_u32x4, b_gradient + depth_index, live);
    }
}

/** Zeroes @p depth values in each of @p columns rows of @p b_gradient, the gradient of a sum over
 *  no rows. */
NUMKONG_INLINE void nk_dots_gradients_zero_f32_neon_(nk_f32_t *b_gradient, nk_size_t columns, nk_size_t depth,
                                                     nk_size_t b_gradient_stride) {
    for (nk_size_t column = 0; column != columns; ++column) {
        nk_f32_t *b_gradient_row = (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride);
        for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 4)
            nk_dots_store_f32x4_neon_(b_gradient_row + depth_first, vdupq_n_f32(0), depth - depth_first);
    }
}

/** Widens a block of up to 128 rows and 96 depth values of BF16 @p a into F32 panels of 12 depth
 *  values each, panel after panel, every row of a panel contiguous and zero past @p depth. */
NUMKONG_INLINE void nk_dots_gradients_panels_bf16_neon_(nk_bf16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                        nk_size_t depth, nk_f32_t *panels) {
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 12) {
        nk_size_t const panel_depth = depth - depth_first < 12 ? depth - depth_first : 12;
        nk_f32_t *panel = panels + depth_first * rows;
        for (nk_size_t row = 0; row != rows; ++row) {
            nk_bf16_t const *source = (nk_bf16_t const *)nk_advance_bytes_const_(a, row * a_stride) + depth_first;
            nk_b128_vec_t low_vec;
            nk_b64_vec_t high_vec;
            low_vec.u16x8 = nk_dots_load_b16x8_neon_((nk_u16_t const *)source, panel_depth);
            high_vec.u16x4 = panel_depth == 12 ? vld1_u16((nk_u16_t const *)source + 8)
                             : panel_depth > 8
                                 ? vget_low_u16(nk_dots_load_b16x8_neon_((nk_u16_t const *)source + 8, panel_depth - 8))
                                 : vdup_n_u16(0);
            uint16x8_t const low_u16x8 = low_vec.u16x8;
            uint16x4_t const high_u16x4 = high_vec.u16x4;
            float32x4_t values_f32x4[3];
            values_f32x4[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(low_u16x8), 16));
            values_f32x4[1] = vreinterpretq_f32_u32(vshll_high_n_u16(low_u16x8, 16));
            values_f32x4[2] = vreinterpretq_f32_u32(vshll_n_u16(high_u16x4, 16));
            for (nk_size_t part = 0; part != 3; ++part) vst1q_f32(panel + row * 12 + part * 4, values_f32x4[part]);
        }
    }
}

/** Adds the transposed products of up to 128 rows and 96 depth values of BF16 @p a with C's
 *  gradient into every column of @p b_gradient, from F32 panels and gradient slivers. */
NUMKONG_INLINE void nk_dots_gradients_block_bf16_neon_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                       nk_bf16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                       nk_size_t columns, nk_size_t depth, nk_size_t summed_rows,
                                                       nk_f32_t *b_gradient, nk_size_t b_gradient_stride) {
    nk_align_(64) nk_f32_t panels[128 * 96];
    nk_dots_gradients_panels_bf16_neon_(a, a_stride, rows, depth, panels);
    nk_dots_gradients_columns_f32_neon_(c_gradient, c_gradient_stride, panels, rows, columns, depth, summed_rows,
                                        b_gradient, b_gradient_stride);
}

/** Widens a block of up to 128 rows and 96 depth values of F16 @p a into F32 panels of 12 depth
 *  values each, panel after panel, every row of a panel contiguous and zero past @p depth. */
NUMKONG_INLINE void nk_dots_gradients_panels_f16_neon_(nk_f16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                       nk_size_t depth, nk_f32_t *panels) {
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 12) {
        nk_size_t const panel_depth = depth - depth_first < 12 ? depth - depth_first : 12;
        nk_f32_t *panel = panels + depth_first * rows;
        for (nk_size_t row = 0; row != rows; ++row) {
            nk_f16_t const *source = (nk_f16_t const *)nk_advance_bytes_const_(a, row * a_stride) + depth_first;
            nk_b128_vec_t low_vec;
            nk_b64_vec_t high_vec;
            low_vec.u16x8 = nk_dots_load_b16x8_neon_((nk_u16_t const *)source, panel_depth);
            high_vec.u16x4 = panel_depth == 12 ? vld1_u16((nk_u16_t const *)source + 8)
                             : panel_depth > 8
                                 ? vget_low_u16(nk_dots_load_b16x8_neon_((nk_u16_t const *)source + 8, panel_depth - 8))
                                 : vdup_n_u16(0);
            uint16x8_t const low_u16x8 = low_vec.u16x8;
            uint16x4_t const high_u16x4 = high_vec.u16x4;
            float32x4_t values_f32x4[3];
            values_f32x4[0] = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(low_u16x8)));
            values_f32x4[1] = vcvt_high_f32_f16(vreinterpretq_f16_u16(low_u16x8));
            values_f32x4[2] = vcvt_f32_f16(vreinterpret_f16_u16(high_u16x4));
            for (nk_size_t part = 0; part != 3; ++part) vst1q_f32(panel + row * 12 + part * 4, values_f32x4[part]);
        }
    }
}

/** Adds the transposed products of up to 128 rows and 96 depth values of F16 @p a with C's
 *  gradient into every column of @p b_gradient, from F32 panels and gradient slivers. */
NUMKONG_INLINE void nk_dots_gradients_block_f16_neon_(nk_f32_t const *c_gradient, nk_size_t c_gradient_stride,
                                                      nk_f16_t const *a, nk_size_t a_stride, nk_size_t rows,
                                                      nk_size_t columns, nk_size_t depth, nk_size_t summed_rows,
                                                      nk_f32_t *b_gradient, nk_size_t b_gradient_stride) {
    nk_align_(64) nk_f32_t panels[128 * 96];
    nk_dots_gradients_panels_f16_neon_(a, a_stride, rows, depth, panels);
    nk_dots_gradients_columns_f32_neon_(c_gradient, c_gradient_stride, panels, rows, columns, depth, summed_rows,
                                        b_gradient, b_gradient_stride);
}

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F32
nk_define_dots_pack_(nk_dots_pack_f32_neon_, nk_f32_k, nk_f32_t, nk_f32_t, nk_f64_t, nk_b128_vec_t, nk_load_b128_neon_,
                     nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f32_neon_, /*simd_width=*/4,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f32_neon_, nk_f32_t, nk_f32_t, nk_f64_t, nk_b64_vec_t, nk_dot_state_f32x2_neon_t,
                     nk_b256_vec_t, nk_dot_init_f32x2_neon, nk_load_b64_neon_, nk_partial_load_b32x2_neon_,
                     nk_load_b64_neon_, nk_partial_load_b32x2_neon_, nk_dot_update_f32x2_neon,
                     nk_dot_finalize_f32x2_neon, nk_store_b256_neon_, /*depth_simd_dimensions=*/2,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f32_neon_, nk_dots_tile_f32_neon_, nk_f32_t, nk_f32_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f32_neon_, nk_dots_tile_f32_neon_, nk_dots_sums_none_serial_, nk_f32_t,
                          nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U1
nk_define_dots_pack_(nk_dots_pack_u1_neon_, nk_u1_k, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b128_vec_t, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sum_u1_neon_, /*simd_width=*/16,
                     /*dimensions_per_value=*/8)

nk_define_dots_tile_(nk_dots_tile_u1_neon_, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b128_vec_t, nk_dot_state_u1x128_neon_t,
                     nk_b128_vec_t, nk_dot_init_u1x128_neon, nk_load_b128_neon_, nk_partial_load_b1x128_neon_,
                     nk_load_b128_neon_, nk_partial_load_b1x128_neon_, nk_dot_update_u1x128_neon,
                     nk_dot_finalize_u1x128_neon, nk_store_b128_neon_, /*depth_simd_dimensions=*/128,
                     /*dimensions_per_value=*/8)
nk_define_dots_packed_(nk_dots_packed_u1_neon_, nk_dots_tile_u1_neon_, nk_u1x8_t, nk_u1x8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u1_neon_, nk_dots_tile_u1_neon_, nk_dots_sums_none_serial_, nk_u1x8_t,
                          nk_u32_t, /*dimensions_per_value=*/8, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_(nk_dots_pack_bf16_neon_, nk_bf16_k, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b16x8_neon_, nk_store_b128_neon_, nk_partial_store_b16x8_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_bf16_neon_, /*simd_width=*/8,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_bf16_neon_, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t, nk_dot_state_bf16x8_neon_t,
                     nk_b128_vec_t, nk_dot_init_bf16x8_neon, nk_load_b128_neon_, nk_partial_load_b16x8_neon_,
                     nk_load_b128_neon_, nk_partial_load_b16x8_neon_, nk_dot_update_bf16x8_neon,
                     nk_dot_finalize_bf16x8_neon, nk_store_b128_neon_, /*depth_simd_dimensions=*/8,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_bf16_neon_, nk_dots_tile_bf16_neon_, nk_bf16_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_bf16_neon_, nk_dots_tile_bf16_neon_, nk_dots_sums_none_serial_, nk_bf16_t,
                          nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_pack_(nk_dots_pack_f16_neon_, nk_f16_k, nk_f16_t, nk_f16_t, nk_f32_t, nk_b128_vec_t, nk_load_b128_neon_,
                     nk_partial_load_b16x8_neon_, nk_store_b128_neon_, nk_partial_store_b16x8_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f16_neon_, /*simd_width=*/8,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f16_neon_, nk_f16_t, nk_f16_t, nk_f32_t, nk_b128_vec_t, nk_dot_state_f16x8_neon_t,
                     nk_b128_vec_t, nk_dot_init_f16x8_neon, nk_load_b128_neon_, nk_partial_load_b16x8_neon_,
                     nk_load_b128_neon_, nk_partial_load_b16x8_neon_, nk_dot_update_f16x8_neon,
                     nk_dot_finalize_f16x8_neon, nk_store_b128_neon_, /*depth_simd_dimensions=*/8,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f16_neon_, nk_dots_tile_f16_neon_, nk_f16_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f16_neon_, nk_dots_tile_f16_neon_, nk_dots_sums_none_serial_, nk_f16_t,
                          nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_F64
nk_define_dots_pack_(nk_dots_pack_f64_neon_, nk_f64_k, nk_f64_t, nk_f64_t, nk_f64_t, nk_b128_vec_t, nk_load_b128_neon_,
                     nk_partial_load_b64x2_neon_, nk_store_b128_neon_, nk_partial_store_b64x2_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f64_neon_, /*simd_width=*/2,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f64_neon_, nk_f64_t, nk_f64_t, nk_f64_t, nk_b128_vec_t, nk_dot_state_f64x2_neon_t,
                     nk_b256_vec_t, nk_dot_init_f64x2_neon, nk_load_b128_neon_, nk_partial_load_b64x2_neon_,
                     nk_load_b128_neon_, nk_partial_load_b64x2_neon_, nk_dot_update_f64x2_neon,
                     nk_dot_finalize_f64x2_neon, nk_store_b256_neon_, /*depth_simd_dimensions=*/2,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f64_neon_, nk_dots_tile_f64_neon_, nk_f64_t, nk_f64_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f64_neon_, nk_dots_tile_f64_neon_, nk_dots_sums_none_serial_, nk_f64_t,
                          nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_neon_, nk_nvfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_e2m1x64_to_i8x64_neon_, nk_partial_load_e2m1x64_to_i8x64_neon_, nk_store_b512_neon_,
                     nk_partial_store_i8x64_neon_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_,
                     /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_neon_, nk_u16_t, nk_dot_operand_scaled_i8x64_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_nvfp4x64_neon_, nk_dot_update_scaled_nvfp4x64_neon,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/64, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_neon_, nk_u16_t, nk_dot_operand_scaled_i8x64_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_nvfp4x64_neon_, nk_dot_update_scaled_nvfp4x64_neon,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/64)
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_neon_, nk_dots_pack_nvfp4_neon_, nk_dots_tile_nvfp4_neon_,
                                    nk_dots_sumsq_nvfp4_neon_, nk_dots_recompute_nvfp4_neon_,
                                    nk_dots_scales_stage_neon_, nk_dot_f32x4_from_relative_neon_,
                                    nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                    /*normalized=*/0, /*prepare_norms=*/0, /*depth_simd_dimensions=*/64,
                                    /*dimensions_per_value=*/2, /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_neon_, nk_dots_pack_nvfp4_neon_,
                                       nk_dots_tile_nvfp4_neon_, nk_dots_sumsq_nvfp4_neon_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_neon_, nk_mxfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b1024_vec_t,
                     nk_e2m1x128_to_i8x128_neon_, nk_partial_load_e2m1x128_to_i8x128_neon_, nk_store_i8x128_neon_,
                     nk_partial_store_i8x128_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m1_serial_, /*simd_width=*/64, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_neon_, nk_u16_t, nk_dot_operand_scaled_i8x128_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e2m1x128_neon_, nk_dot_update_scaled_i8x128_neon,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/128, /*register_rows=*/4,
                                  /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_neon_, nk_u16_t, nk_dot_operand_scaled_i8x128_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e2m1x128_neon_, nk_dot_update_scaled_i8x128_neon,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_neon_, nk_dots_pack_mxfp4_neon_, nk_dots_tile_mxfp4_neon_,
                                    nk_dots_sumsq_mxfp4_neon_, nk_dots_recompute_mxfp4_neon_,
                                    nk_dots_scales_stage_neon_, nk_dot_f32x4_from_relative_neon_,
                                    nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                    /*normalized=*/0, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_neon_, nk_dots_pack_mxfp4_neon_,
                                       nk_dots_tile_mxfp4_neon_, nk_dots_sumsq_mxfp4_neon_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_neon_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b1024_vec_t,
                     nk_e2m3x128_to_i8x128_neon_, nk_partial_load_e2m3x128_to_i8x128_neon_, nk_store_i8x128_neon_,
                     nk_partial_store_i8x128_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e2m3_neon_,
                     /*simd_width=*/128, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_neon_, nk_i8_t, nk_dot_operand_scaled_i8x128_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e2m3x128_neon_, nk_dot_update_scaled_i8x128_neon,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/128, /*register_rows=*/4,
                                  /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_neon_, nk_i8_t, nk_dot_operand_scaled_i8x128_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e2m3x128_neon_, nk_dot_update_scaled_i8x128_neon,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_neon_, nk_dots_pack_mxfp6e2m3_neon_,
                                    nk_dots_tile_mxfp6e2m3_neon_, nk_dots_sumsq_mxfp6e2m3_neon_,
                                    nk_dots_recompute_mxfp6e2m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_neon_, nk_dots_pack_mxfp6e2m3_neon_,
                                       nk_dots_tile_mxfp6e2m3_neon_, nk_dots_sumsq_mxfp6e2m3_neon_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                       /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_(nk_dots_pack_mxfp6e3m2_neon_, nk_mxfp6e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e3m2x16_to_i16x16_neon_, nk_partial_load_e3m2x16_to_i16x16_neon_, nk_store_b256_neon_,
                     nk_partial_store_b16x16_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e3m2_neon_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e3m2_neon_, nk_i16_t, nk_dot_operand_scaled_e3m2x32_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e3m2x32_neon_, nk_dot_update_scaled_e3m2x32_neon,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e3m2_neon_, nk_i16_t, nk_dot_operand_scaled_e3m2x32_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e3m2x32_neon_, nk_dot_update_scaled_e3m2x32_neon,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e3m2_neon_, nk_dots_pack_mxfp6e3m2_neon_,
                                    nk_dots_tile_mxfp6e3m2_neon_, nk_dots_sumsq_mxfp6e3m2_neon_,
                                    nk_dots_recompute_mxfp6e3m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k,
                                    nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e3m2_neon_, nk_dots_pack_mxfp6e3m2_neon_,
                                       nk_dots_tile_mxfp6e3m2_neon_, nk_dots_sumsq_mxfp6e3m2_neon_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_neon_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e4m3x16_to_f16x16_neon_, nk_partial_load_e4m3x16_to_f16x16_neon_, nk_store_b256_neon_,
                     nk_partial_store_b16x16_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e4m3_neon_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_neon_, nk_f16_t, nk_dot_operand_scaled_f16x32_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_f16x32_neon_, nk_dot_update_scaled_f16x32_neon,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_neon_, nk_f16_t, nk_dot_operand_scaled_f16x32_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_f16x32_neon_, nk_dot_update_scaled_f16x32_neon,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_neon_, nk_dots_pack_mxfp8e4m3_neon_,
                                    nk_dots_tile_mxfp8e4m3_neon_, nk_dots_sumsq_mxfp8e4m3_neon_,
                                    nk_dots_recompute_mxfp8e4m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k,
                                    nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_neon_, nk_dots_pack_mxfp8e4m3_neon_,
                                       nk_dots_tile_mxfp8e4m3_neon_, nk_dots_sumsq_mxfp8e4m3_neon_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_neon_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e5m2x16_to_f16x16_neon_, nk_partial_load_e5m2x16_to_f16x16_neon_, nk_store_b256_neon_,
                     nk_partial_store_b16x16_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e5m2_neon_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_neon_, nk_f16_t, nk_dot_operand_scaled_f16x32_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_f16x32_neon_, nk_dot_update_scaled_f16x32_neon,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_neon_, nk_f16_t, nk_dot_operand_scaled_f16x32_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_f16x32_neon_, nk_dot_update_scaled_f16x32_neon,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_neon_, nk_dots_pack_mxfp8e5m2_neon_,
                                    nk_dots_tile_mxfp8e5m2_neon_, nk_dots_sumsq_mxfp8e5m2_neon_,
                                    nk_dots_recompute_mxfp8e5m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k,
                                    nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_neon_, nk_dots_pack_mxfp8e5m2_neon_,
                                       nk_dots_tile_mxfp8e5m2_neon_, nk_dots_sumsq_mxfp8e5m2_neon_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_NEON
#if NUMKONG_FAMILY_DOTS

#if NUMKONG_DTYPE_F32

/*  F32 GEMM: depth_simd_dimensions = 2, as 2 f32s span an 8-byte, 64-bit input for f64 upcast
 *  accumulation. */

nk_define_dots_pack_entries_(f32, neon, nk_f32_t, nk_f64_t, nk_dots_pack_f32_neon_, /*depth_simd_dimensions=*/2,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, f32, neon, nk_f64_t, nk_dots_packed_f32_neon_, nk_dots_symmetric_f32_neon_)

#endif

#if NUMKONG_DTYPE_U1

/* U1 GEMM: depth_simd_dimensions=128 (128 bits = 16 bytes = NEON register width) */

nk_define_dots_pack_entries_(u1, neon, nk_u1x8_t, nk_u32_t, nk_dots_pack_u1_neon_, /*depth_simd_dimensions=*/128,
                             /*dimensions_per_value=*/8, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, u1, neon, nk_u32_t, nk_dots_packed_u1_neon_, nk_dots_symmetric_u1_neon_)

#endif

#if NUMKONG_DTYPE_BF16

/* BF16 GEMM: depth_simd_dimensions=8 (8 bf16s = 16 bytes = NEON register width) */

nk_define_dots_pack_entries_(bf16, neon, nk_bf16_t, nk_f32_t, nk_dots_pack_bf16_neon_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, bf16, neon, nk_f32_t, nk_dots_packed_bf16_neon_, nk_dots_symmetric_bf16_neon_)

#endif

#if NUMKONG_DTYPE_F16

/* F16 GEMM: depth_simd_dimensions=8 (8 f16s = 16 bytes = NEON register width) */

nk_define_dots_pack_entries_(f16, neon, nk_f16_t, nk_f32_t, nk_dots_pack_f16_neon_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, f16, neon, nk_f32_t, nk_dots_packed_f16_neon_, nk_dots_symmetric_f16_neon_)

#endif

#if NUMKONG_DTYPE_F64

/* F64 GEMM: depth_simd_dimensions=2 (2 f64s = 16 bytes = NEON register width) */

nk_define_dots_pack_entries_(f64, neon, nk_f64_t, nk_f64_t, nk_dots_pack_f64_neon_, /*depth_simd_dimensions=*/2,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, f64, neon, nk_f64_t, nk_dots_packed_f64_neon_, nk_dots_symmetric_f64_neon_)

#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_entries_(nvfp4, neon, nk_u16_t, nk_f32_t, nk_dots_pack_nvfp4_neon_, /*depth_simd_dimensions=*/128,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, nvfp4, neon, nk_f32_t, nk_dots_packed_nvfp4_neon_, nk_dots_symmetric_nvfp4_neon_)

#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_(mxfp4, neon, nk_u16_t, nk_f32_t, nk_dots_pack_mxfp4_neon_, /*depth_simd_dimensions=*/128,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp4, neon, nk_f32_t, nk_dots_packed_mxfp4_neon_, nk_dots_symmetric_mxfp4_neon_)

#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, neon, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_neon_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp6e2m3, neon, nk_f32_t, nk_dots_packed_mxfp6e2m3_neon_,
                        nk_dots_symmetric_mxfp6e2m3_neon_)

#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_entries_(mxfp6e3m2, neon, nk_i16_t, nk_f32_t, nk_dots_pack_mxfp6e3m2_neon_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp6e3m2, neon, nk_f32_t, nk_dots_packed_mxfp6e3m2_neon_,
                        nk_dots_symmetric_mxfp6e3m2_neon_)

#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_entries_(mxfp8e4m3, neon, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_neon_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp8e4m3, neon, nk_f32_t, nk_dots_packed_mxfp8e4m3_neon_,
                        nk_dots_symmetric_mxfp8e4m3_neon_)

#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_(mxfp8e5m2, neon, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_neon_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, mxfp8e5m2, neon, nk_f32_t, nk_dots_packed_mxfp8e5m2_neon_,
                        nk_dots_symmetric_mxfp8e5m2_neon_)

#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_neon(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                          nk_size_t columns_end, nk_stream_t stream) {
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
        norms[column] = nk_dots_sumsq_bf16_neon_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_neon(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                         nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/8, sizeof(nk_f16_t),
                                                              columns_begin);
    nk_f16_t *packed = (nk_f16_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_neon_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                     (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_f16_neon_(packed + column * values_stride, depth, sizeof(nk_f16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_neon(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                         nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/2, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b32_neon_((nk_u32_t const *)b, b_stride, columns_begin, columns_end, depth,
                                     (nk_u32_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_f32_neon_(packed + column * values_stride, depth, sizeof(nk_f32_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_bf16_neon(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_bf16_neon(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                           nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t depth, nk_size_t c_gradient_stride,
                                                           nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                           void *workspace, nk_size_t workspace_bytes,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    if (rows == 0) nk_dots_gradients_zero_f32_neon_(b_gradient, columns, depth, b_gradient_stride);
    // Blocks of 128 rows by 96 depth values widen A into a 48 KB panel that stays in L1
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 96)
        for (nk_size_t row = 0; row < rows; row += 128)
            nk_dots_gradients_block_bf16_neon_(
                (nk_f32_t const *)nk_advance_bytes_const_(c_gradient, row * c_gradient_stride), c_gradient_stride,
                (nk_bf16_t const *)nk_advance_bytes_const_(a, row * a_stride) + depth_first, a_stride,
                rows - row < 128 ? rows - row : 128, columns, depth - depth_first < 96 ? depth - depth_first : 96, row,
                (nk_f32_t *)b_gradient + depth_first, b_gradient_stride);
    for (nk_size_t column = 0; column < columns; ++column)
        nk_dots_gradients_rebase_row_bf16_neon_(c_gradient + column, c_gradient_stride, a, a_stride, rows, depth,
                                                (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_f16_neon(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                    nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_f16_neon(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                          nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t depth, nk_size_t c_gradient_stride,
                                                          nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                          void *workspace, nk_size_t workspace_bytes,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    if (rows == 0) nk_dots_gradients_zero_f32_neon_(b_gradient, columns, depth, b_gradient_stride);
    // Blocks of 128 rows by 96 depth values widen A into a 48 KB panel that stays in L1
    for (nk_size_t depth_first = 0; depth_first < depth; depth_first += 96)
        for (nk_size_t row = 0; row < rows; row += 128)
            nk_dots_gradients_block_f16_neon_(
                (nk_f32_t const *)nk_advance_bytes_const_(c_gradient, row * c_gradient_stride), c_gradient_stride,
                (nk_f16_t const *)nk_advance_bytes_const_(a, row * a_stride) + depth_first, a_stride,
                rows - row < 128 ? rows - row : 128, columns, depth - depth_first < 96 ? depth - depth_first : 96, row,
                (nk_f32_t *)b_gradient + depth_first, b_gradient_stride);
    for (nk_size_t column = 0; column < columns; ++column)
        nk_dots_gradients_rebase_row_f16_neon_(c_gradient + column, c_gradient_stride, a, a_stride, rows, depth,
                                               (nk_f32_t *)nk_advance_bytes_(b_gradient, column * b_gradient_stride));
    return nk_success_k;
}

#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_NEON

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEON_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOTS_NEON_H
