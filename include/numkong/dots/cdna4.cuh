/**
 *  @file include/numkong/dots/cdna4.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief SIMD-accelerated Batched Dot Products for AMD Instinct MI350, gfx950.
 *
 *  @sa c/numkong/dots.h
 *  @sa include/numkong/dots/rocm.cuh
 *
 *  The CDNA3 tile, its staging and its epilogue, with the dtypes differing only in how a lane's 32
 *  bytes of fragment are multiplied: BF16, F16 and I8 take two 16 × 16 MFMAs per slab, and the
 *  Float8, Float6 and Float4 codes go to @c v_mfma_scale_f32_16x16x128_f8f6f4 as they are, with
 *  every block scale at 2⁰. Float6 codes are packed from their bytes into the dense 6-bit stream
 *  the MFMA reads. U8 is offset into I8 and restored from the row and column byte sums, and I4 and
 *  U4 widen into I8. Packs keep rows as they are, as on the @c rocm capability. The Float norms
 *  serve the CDNA5 tile too.
 */
#ifndef NUMKONG_DOTS_CDNA4_CUH
#define NUMKONG_DOTS_CDNA4_CUH

#if NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_ROCM_CDNA4_

#include "numkong/dots/cdna3.cuh" // `nk_cross_shared_cdna3_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Instructions

typedef int nk_i32x8_cdna4_t __attribute__((vector_size(32)));
typedef __bf16 nk_bf16x8_cdna4_t __attribute__((vector_size(16)));
typedef _Float16 nk_f16x8_cdna4_t __attribute__((vector_size(16)));

/** Every E8M0 block scale at 127, 2⁰, whichever byte the MFMA selects. */
enum { nk_unit_scales_cdna4_k = 0x7F7F7F7F };

enum { nk_cross_blocks_cdna4_k = nk_cross_blocks_cdna3_k };

NUMKONG_DEVICE nk_i32x4_cdna3_t nk_i32x4_load_cdna4_(nk_u32_t const words[4]) {
    nk_i32x4_cdna3_t const vector = {(int)words[0], (int)words[1], (int)words[2], (int)words[3]};
    return vector;
}

/** Up to 8 words of Float8, Float6 or Float4 codes; the MFMA reads as many as the format needs. */
NUMKONG_DEVICE nk_i32x8_cdna4_t nk_i32x8_load_cdna4_(nk_u32_t const *words, unsigned count) {
    nk_i32x8_cdna4_t vector = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 8
    for (unsigned index = 0; index != 8; ++index)
        if (index < count) vector[index] = (int)words[index];
    return vector;
}

NUMKONG_DEVICE void nk_mfma_bf16_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t const b[4]) {
    nk_f32x4_store_cdna3_(accumulator, __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                                           __builtin_bit_cast(nk_bf16x8_cdna4_t, nk_i32x4_load_cdna4_(a)),
                                           __builtin_bit_cast(nk_bf16x8_cdna4_t, nk_i32x4_load_cdna4_(b)),
                                           nk_f32x4_load_cdna3_(accumulator), 0, 0, 0));
}

NUMKONG_DEVICE void nk_mfma_f16_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t const b[4]) {
    nk_f32x4_store_cdna3_(accumulator, __builtin_amdgcn_mfma_f32_16x16x32_f16(
                                           __builtin_bit_cast(nk_f16x8_cdna4_t, nk_i32x4_load_cdna4_(a)),
                                           __builtin_bit_cast(nk_f16x8_cdna4_t, nk_i32x4_load_cdna4_(b)),
                                           nk_f32x4_load_cdna3_(accumulator), 0, 0, 0));
}

NUMKONG_DEVICE void nk_mfma_i8_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t const b[4]) {
    nk_i32x4_cdna3_t const sum = {accumulator[0].i, accumulator[1].i, accumulator[2].i, accumulator[3].i};
    nk_i32x4_cdna3_t const result = __builtin_amdgcn_mfma_i32_16x16x64_i8(nk_i32x4_load_cdna4_(a),
                                                                          nk_i32x4_load_cdna4_(b), sum, 0, 0, 0);
    accumulator[0].i = result[0], accumulator[1].i = result[1], accumulator[2].i = result[2];
    accumulator[3].i = result[3];
}

/*  One 16 × 16 × 128 step per format: @c cbsz and @c blgp select E4M3 as 0, E5M2 as 1, E2M3 as 2,
 *  E3M2 as 3 and E2M1 as 4, for 8, 8, 6, 6 and 4 words a lane. The low bytes of @p a_scales and
 *  @p b_scales are the E8M0 scales of the 32 values this lane holds of A and of B. */

NUMKONG_DEVICE void nk_mfma_scaled_e4m3_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[8], nk_u32_t const b[8],
                                               nk_u32_t a_scales, nk_u32_t b_scales) {
    nk_f32x4_store_cdna3_(accumulator, __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                                           nk_i32x8_load_cdna4_(a, 8), nk_i32x8_load_cdna4_(b, 8),
                                           nk_f32x4_load_cdna3_(accumulator), 0, 0, 0, a_scales, 0, b_scales));
}

NUMKONG_DEVICE void nk_mfma_e4m3_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[8], nk_u32_t const b[8]) {
    nk_mfma_scaled_e4m3_cdna4_(accumulator, a, b, nk_unit_scales_cdna4_k, nk_unit_scales_cdna4_k);
}

NUMKONG_DEVICE void nk_mfma_scaled_e5m2_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[8], nk_u32_t const b[8],
                                               nk_u32_t a_scales, nk_u32_t b_scales) {
    nk_f32x4_store_cdna3_(accumulator, __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                                           nk_i32x8_load_cdna4_(a, 8), nk_i32x8_load_cdna4_(b, 8),
                                           nk_f32x4_load_cdna3_(accumulator), 1, 1, 0, a_scales, 0, b_scales));
}

NUMKONG_DEVICE void nk_mfma_e5m2_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[8], nk_u32_t const b[8]) {
    nk_mfma_scaled_e5m2_cdna4_(accumulator, a, b, nk_unit_scales_cdna4_k, nk_unit_scales_cdna4_k);
}

NUMKONG_DEVICE void nk_mfma_scaled_e2m3_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[6], nk_u32_t const b[6],
                                               nk_u32_t a_scales, nk_u32_t b_scales) {
    nk_f32x4_store_cdna3_(accumulator, __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                                           nk_i32x8_load_cdna4_(a, 6), nk_i32x8_load_cdna4_(b, 6),
                                           nk_f32x4_load_cdna3_(accumulator), 2, 2, 0, a_scales, 0, b_scales));
}

NUMKONG_DEVICE void nk_mfma_e2m3_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[6], nk_u32_t const b[6]) {
    nk_mfma_scaled_e2m3_cdna4_(accumulator, a, b, nk_unit_scales_cdna4_k, nk_unit_scales_cdna4_k);
}

NUMKONG_DEVICE void nk_mfma_scaled_e3m2_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[6], nk_u32_t const b[6],
                                               nk_u32_t a_scales, nk_u32_t b_scales) {
    nk_f32x4_store_cdna3_(accumulator, __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                                           nk_i32x8_load_cdna4_(a, 6), nk_i32x8_load_cdna4_(b, 6),
                                           nk_f32x4_load_cdna3_(accumulator), 3, 3, 0, a_scales, 0, b_scales));
}

NUMKONG_DEVICE void nk_mfma_e3m2_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[6], nk_u32_t const b[6]) {
    nk_mfma_scaled_e3m2_cdna4_(accumulator, a, b, nk_unit_scales_cdna4_k, nk_unit_scales_cdna4_k);
}

NUMKONG_DEVICE void nk_mfma_scaled_e2m1_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t const b[4],
                                               nk_u32_t a_scales, nk_u32_t b_scales) {
    nk_f32x4_store_cdna3_(accumulator, __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                                           nk_i32x8_load_cdna4_(a, 4), nk_i32x8_load_cdna4_(b, 4),
                                           nk_f32x4_load_cdna3_(accumulator), 4, 4, 0, a_scales, 0, b_scales));
}

NUMKONG_DEVICE void nk_mfma_e2m1_cdna4_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t const b[4]) {
    nk_mfma_scaled_e2m1_cdna4_(accumulator, a, b, nk_unit_scales_cdna4_k, nk_unit_scales_cdna4_k);
}

#pragma endregion Instructions

#pragma region Conversions

/** Four E2M3 codes, one in the low bits of each byte, as 24 dense bits, code @c i at bit 6 × i. */
NUMKONG_DEVICE nk_u32_t nk_e2m3x4_to_packed_cdna4_(nk_u32_t codes) {
    return (codes & 0x3Fu) | ((codes >> 2) & 0xFC0u) | ((codes >> 4) & 0x3F000u) | ((codes >> 6) & 0xFC0000u);
}

/** Thirty-two E2M3 codes, one per byte, as the 192-bit stream an FP6 MFMA operand holds. */
NUMKONG_DEVICE void nk_e2m3x32_to_packed_cdna4_(nk_u32_t const codes[8], nk_u32_t packed[6]) {
    nk_u32_t dense[8];
#pragma unroll 8
    for (unsigned word = 0; word != 8; ++word) dense[word] = nk_e2m3x4_to_packed_cdna4_(codes[word]);
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        nk_u32_t const *quad = dense + half * 4;
        packed[half * 3 + 0] = quad[0] | (quad[1] << 24);
        packed[half * 3 + 1] = (quad[1] >> 8) | (quad[2] << 16);
        packed[half * 3 + 2] = (quad[2] >> 16) | (quad[3] << 8);
    }
}

/**
 *  @copydoc nk_e2m3x32_to_packed_cdna4_
 *  @note E3M2 codes pack bit for bit as E2M3 ones.
 */
NUMKONG_DEVICE void nk_e3m2x32_to_packed_cdna4_(nk_u32_t const codes[8], nk_u32_t packed[6]) {
    nk_e2m3x32_to_packed_cdna4_(codes, packed);
}

/** Eight E2M1 codes of @p codes as four F16 pairs in element order, one
 *  @c v_cvt_scalef32_pk_f16_fp4 at scale one per byte, the byte picked by the instruction. */
NUMKONG_DEVICE void nk_e2m1x8_to_f16x8_cdna4_(nk_u32_t codes, nk_u32_t pairs[4]) {
    pairs[0] = __builtin_bit_cast(nk_u32_t, __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(codes, 1.0f, 0));
    pairs[1] = __builtin_bit_cast(nk_u32_t, __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(codes, 1.0f, 1));
    pairs[2] = __builtin_bit_cast(nk_u32_t, __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(codes, 1.0f, 2));
    pairs[3] = __builtin_bit_cast(nk_u32_t, __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(codes, 1.0f, 3));
}

#pragma endregion Conversions

/*  Each adds the squares of one 16-byte chunk of a staged row. Float8 and E3M2 square their scaled
 *  F16 widenings, and E2M3 and E2M1 their scaled integer ones, so the tile scales them back. */
#pragma region Norms

NUMKONG_DEVICE void nk_e5m2_norm_update_cdna4_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
#pragma unroll 16
    for (unsigned byte = 0; byte != 16; ++byte) {
        nk_e5m2_t const code = (nk_e5m2_t)(words[byte / 4] >> (byte % 4 * 8));
        nk_f32_t value;
        nk_e5m2_to_f32_simt_(&code, &value);
        *real_sum = __fmaf_rn(value, value, *real_sum);
    }
}

NUMKONG_DEVICE void nk_e4m3_norm_update_cdna4_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
#pragma unroll 16
    for (unsigned byte = 0; byte != 16; ++byte) {
        nk_u32_t const code = (words[byte / 4] >> (byte % 4 * 8)) & 0xFFu;
        // S.1111.111 is E4M3's NaN, which the F16 widening would read as 480.
        nk_f32_t const value = (code & 0x7Fu) == 0x7Fu ? __int_as_float(0x7FC00000) : nk_e4m3_to_scaled_f32_simt_(code);
        *real_sum = __fmaf_rn(value, value, *real_sum);
    }
}

NUMKONG_DEVICE void nk_e3m2_norm_update_cdna4_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
#pragma unroll 16
    for (unsigned byte = 0; byte != 16; ++byte) {
        nk_f32_t const value = nk_e3m2_to_scaled_f32_simt_((words[byte / 4] >> (byte % 4 * 8)) & 0xFFu);
        *real_sum = __fmaf_rn(value, value, *real_sum);
    }
}

NUMKONG_DEVICE void nk_e2m3_norm_update_cdna4_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word) {
        nk_u32_t const magnitudes = nk_e2m3x4_to_u8x4_magnitudes_simt_(words[word]);
        *integer_sum = nk_dot_u8x4_rocm_(magnitudes, magnitudes, *integer_sum);
    }
}

NUMKONG_DEVICE void nk_e2m1_norm_update_cdna4_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
    // Squares of twice each magnitude, {0, 1, 4, 9, 16, 36, 64, 144}, 4 nibbles a lookup.
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word) {
        nk_u32_t const low = nk_byte_permute_rocm_(0x90402410u, 0x09040100u, words[word] & 0x07070707u);
        nk_u32_t const high = nk_byte_permute_rocm_(0x90402410u, 0x09040100u, (words[word] >> 4) & 0x07070707u);
        *integer_sum = nk_dot_u8x4_rocm_(low, 0x01010101u, *integer_sum);
        *integer_sum = nk_dot_u8x4_rocm_(high, 0x01010101u, *integer_sum);
    }
}

/** Adds the running squares of the staged chunks of each operand, for the dtype in the name. */
NUMKONG_DEVICE void nk_cross_stage_norms_e5m2_cdna4_(int row_squares, int column_squares,
                                                     uint4 const chunks[2][nk_cross_loads_cdna3_k],
                                                     nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k],
                                                     nk_f32_t real_norms[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            if (!(operand ? column_squares : row_squares)) continue;
            uint4 const chunk = chunks[operand][step];
            nk_u32_t const words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
            nk_e5m2_norm_update_cdna4_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_e4m3_cdna4_(int row_squares, int column_squares,
                                                     uint4 const chunks[2][nk_cross_loads_cdna3_k],
                                                     nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k],
                                                     nk_f32_t real_norms[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            if (!(operand ? column_squares : row_squares)) continue;
            uint4 const chunk = chunks[operand][step];
            nk_u32_t const words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
            nk_e4m3_norm_update_cdna4_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_e3m2_cdna4_(int row_squares, int column_squares,
                                                     uint4 const chunks[2][nk_cross_loads_cdna3_k],
                                                     nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k],
                                                     nk_f32_t real_norms[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            if (!(operand ? column_squares : row_squares)) continue;
            uint4 const chunk = chunks[operand][step];
            nk_u32_t const words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
            nk_e3m2_norm_update_cdna4_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_e2m3_cdna4_(int row_squares, int column_squares,
                                                     uint4 const chunks[2][nk_cross_loads_cdna3_k],
                                                     nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k],
                                                     nk_f32_t real_norms[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            if (!(operand ? column_squares : row_squares)) continue;
            uint4 const chunk = chunks[operand][step];
            nk_u32_t const words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
            nk_e2m3_norm_update_cdna4_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_e2m1_cdna4_(int row_squares, int column_squares,
                                                     uint4 const chunks[2][nk_cross_loads_cdna3_k],
                                                     nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k],
                                                     nk_f32_t real_norms[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            if (!(operand ? column_squares : row_squares)) continue;
            uint4 const chunk = chunks[operand][step];
            nk_u32_t const words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
            nk_e2m1_norm_update_cdna4_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

#pragma endregion Norms

/*  Each folds one 128-byte slab. Two MFMAs that read words 0-3 and 4-7 of every fragment cover
 *  the slab once, since A and B share each lane's depth mapping; the outer loop over those halves
 *  keeps dependent MFMAs 16 apart. */
#pragma region Multiplies

NUMKONG_DEVICE void nk_dots_bf16_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                 nk_u32_t const b[4][8]) {
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half)
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_bf16_cdna4_(accumulators[row_tile][column_tile], a[row_tile] + half * 4,
                                    b[column_tile] + half * 4);
}

NUMKONG_DEVICE void nk_dots_f16_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                nk_u32_t const b[4][8]) {
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half)
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_f16_cdna4_(accumulators[row_tile][column_tile], a[row_tile] + half * 4,
                                   b[column_tile] + half * 4);
}

NUMKONG_DEVICE void nk_dots_e5m2_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                 nk_u32_t const b[4][8]) {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
            nk_mfma_e5m2_cdna4_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile]);
}

NUMKONG_DEVICE void nk_dots_e4m3_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                 nk_u32_t const b[4][8]) {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
            nk_mfma_e4m3_cdna4_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile]);
}

NUMKONG_DEVICE void nk_dots_e3m2_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                 nk_u32_t const b[4][8]) {
    nk_u32_t a_packed[4][6], b_packed[4][6];
#pragma unroll 4
    for (unsigned tile = 0; tile != 4; ++tile)
        nk_e3m2x32_to_packed_cdna4_(a[tile], a_packed[tile]), nk_e3m2x32_to_packed_cdna4_(b[tile], b_packed[tile]);
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
            nk_mfma_e3m2_cdna4_(accumulators[row_tile][column_tile], a_packed[row_tile], b_packed[column_tile]);
}

NUMKONG_DEVICE void nk_dots_e2m3_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                 nk_u32_t const b[4][8]) {
    nk_u32_t a_packed[4][6], b_packed[4][6];
#pragma unroll 4
    for (unsigned tile = 0; tile != 4; ++tile)
        nk_e2m3x32_to_packed_cdna4_(a[tile], a_packed[tile]), nk_e2m3x32_to_packed_cdna4_(b[tile], b_packed[tile]);
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
            nk_mfma_e2m3_cdna4_(accumulators[row_tile][column_tile], a_packed[row_tile], b_packed[column_tile]);
}

NUMKONG_DEVICE void nk_dots_e2m1_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                 nk_u32_t const b[4][8]) {
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half)
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_e2m1_cdna4_(accumulators[row_tile][column_tile], a[row_tile] + half * 4,
                                    b[column_tile] + half * 4);
}

NUMKONG_DEVICE void nk_dots_i8_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                               nk_u32_t const b[4][8]) {
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half)
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_i8_cdna4_(accumulators[row_tile][column_tile], a[row_tile] + half * 4,
                                  b[column_tile] + half * 4);
}

/** U8 codes offset by −128 into I8 by flipping each byte's top bit, which the epilogue undoes. */
NUMKONG_DEVICE void nk_dots_u8_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                               nk_u32_t const b[4][8]) {
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        nk_u32_t a_offset[4][4], b_offset[4][4];
#pragma unroll 4
        for (unsigned tile = 0; tile != 4; ++tile)
#pragma unroll 4
            for (unsigned word = 0; word != 4; ++word)
                a_offset[tile][word] = a[tile][half * 4 + word] ^ 0x80808080u,
                b_offset[tile][word] = b[tile][half * 4 + word] ^ 0x80808080u;
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_i8_cdna4_(accumulators[row_tile][column_tile], a_offset[row_tile], b_offset[column_tile]);
    }
}

/** Widens nibble fragments into I8, 2 words of nibbles becoming the 4 words of one MFMA. */
NUMKONG_DEVICE void nk_dots_i4_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                               nk_u32_t const b[4][8]) {
#pragma unroll 4
    for (unsigned step = 0; step != 4; ++step) {
        nk_u32_t a_widened[4][4], b_widened[4][4];
#pragma unroll 4
        for (unsigned tile = 0; tile != 4; ++tile) {
            nk_i4x8_to_i8x8_simt_(a[tile][step * 2], &a_widened[tile][0], &a_widened[tile][1]);
            nk_i4x8_to_i8x8_simt_(a[tile][step * 2 + 1], &a_widened[tile][2], &a_widened[tile][3]);
            nk_i4x8_to_i8x8_simt_(b[tile][step * 2], &b_widened[tile][0], &b_widened[tile][1]);
            nk_i4x8_to_i8x8_simt_(b[tile][step * 2 + 1], &b_widened[tile][2], &b_widened[tile][3]);
        }
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_i8_cdna4_(accumulators[row_tile][column_tile], a_widened[row_tile], b_widened[column_tile]);
    }
}

/** Widens nibble fragments into I8, 2 words of nibbles becoming the 4 words of one MFMA. */
NUMKONG_DEVICE void nk_dots_u4_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                               nk_u32_t const b[4][8]) {
#pragma unroll 4
    for (unsigned step = 0; step != 4; ++step) {
        nk_u32_t a_widened[4][4], b_widened[4][4];
#pragma unroll 4
        for (unsigned tile = 0; tile != 4; ++tile) {
            nk_u4x8_to_u8x8_simt_(a[tile][step * 2], &a_widened[tile][0], &a_widened[tile][1]);
            nk_u4x8_to_u8x8_simt_(a[tile][step * 2 + 1], &a_widened[tile][2], &a_widened[tile][3]);
            nk_u4x8_to_u8x8_simt_(b[tile][step * 2], &b_widened[tile][0], &b_widened[tile][1]);
            nk_u4x8_to_u8x8_simt_(b[tile][step * 2 + 1], &b_widened[tile][2], &b_widened[tile][3]);
        }
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_i8_cdna4_(accumulators[row_tile][column_tile], a_widened[row_tile], b_widened[column_tile]);
    }
}

#pragma endregion Multiplies

#pragma region Tiles

/** Walks @p piece of a BF16 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_bf16_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_cdna3_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_bf16_cdna3_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                         accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_bf16_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of BF16 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_bf16_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_bf16_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        if (!slot)
            nk_cross_rescan_norms_bf16_cdna3_(row_squares, column_squares, arguments, first_row, first_column,
                                              accumulators.real_norms);
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_f32_k, position.output_scale, nk_cross_norm_f32_k, 1.0f, metric,
                                    band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
        if (!slot && metric != nk_cross_metric_dot_k)
            nk_cross_rescan_cells_bf16_cdna3_(band, metric, arguments, &shared, first_row, first_column);
    }
}

/** Walks @p piece of a F16 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_f16_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                     nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments, nk_cross_piece_t piece,
                                                     nk_cross_accumulators_cdna3_t *accumulators,
                                                     nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_f16_cdna3_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                        accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_f16_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of F16 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_f16_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_f16_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_f32_k, position.output_scale, nk_cross_norm_f32_k, 1.0f, metric,
                                    band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a E5M2 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e5m2_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_cdna3_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_e5m2_cdna4_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                         accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_e5m2_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of E5M2 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_e5m2_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e5m2_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_f32_k, position.output_scale, nk_cross_norm_f32_k, 1.0f, metric,
                                    band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a E4M3 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e4m3_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_cdna3_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_e4m3_cdna4_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                         accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_e4m3_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of E4M3 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_e4m3_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e4m3_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_f32_k, position.output_scale, nk_cross_norm_f32_k, 65536.0f,
                                    metric, band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a E3M2 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e3m2_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_cdna3_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_e3m2_cdna4_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                         accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_e3m2_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of E3M2 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_e3m2_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e3m2_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_f32_k, position.output_scale, nk_cross_norm_f32_k, 16777216.0f,
                                    metric, band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a E2M3 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e2m3_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_cdna3_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_e2m3_cdna4_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                         accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_e2m3_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of E2M3 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_e2m3_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e2m3_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_f32_k, position.output_scale, nk_cross_norm_f32_k, 0.015625f,
                                    metric, band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a E2M1 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e2m1_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_cdna3_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_e2m1_cdna4_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                         accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_e2m1_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of E2M1 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_e2m1_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e2m1_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_f32_k, position.output_scale, nk_cross_norm_f32_k, 0.25f, metric,
                                    band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a I8 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_i8_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                    nk_diagonal_band_t band, nk_cross_tile_arguments_t const *arguments,
                                                    nk_cross_piece_t piece, nk_cross_accumulators_cdna3_t *accumulators,
                                                    nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_i8_cdna3_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                       accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_i8_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of I8 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_i8_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_i8_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_i32_k, position.output_scale, nk_cross_norm_i32_k, 1.0f, metric,
                                    band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a I4 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_i4_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                    nk_diagonal_band_t band, nk_cross_tile_arguments_t const *arguments,
                                                    nk_cross_piece_t piece, nk_cross_accumulators_cdna3_t *accumulators,
                                                    nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_i4_cdna3_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                       accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_i4_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of I4 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_i4_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_i4_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_i32_k, position.output_scale, nk_cross_norm_i32_k, 1.0f, metric,
                                    band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a U8 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_u8_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                    nk_diagonal_band_t band, nk_cross_tile_arguments_t const *arguments,
                                                    nk_cross_piece_t piece, nk_cross_accumulators_cdna3_t *accumulators,
                                                    nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_u8_cdna3_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                       accumulators->real_norms);
        nk_cross_stage_byte_sums_cdna3_(chunks, accumulators->byte_sums);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_u8_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of U8 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_u8_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_u8_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_offset_u32_k, position.output_scale, nk_cross_norm_u32_k, 1.0f,
                                    metric, band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Walks @p piece of a U4 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_u4_cdna4_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
                                                    nk_diagonal_band_t band, nk_cross_tile_arguments_t const *arguments,
                                                    nk_cross_piece_t piece, nk_cross_accumulators_cdna3_t *accumulators,
                                                    nk_cross_tile_position_t *position) {
    int const row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_cdna3_(accumulators->sums);
        nk_cross_line_sums_clear_cdna3_(accumulators->integer_norms, accumulators->real_norms, accumulators->byte_sums);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_cross_stage_norms_u4_cdna3_(row_squares, column_squares, chunks, accumulators->integer_norms,
                                       accumulators->real_norms);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_u4_multiply_cdna4_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of U4 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_u4_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_u4_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_u32_t)));
        nk_cross_finish_tile_cdna3_(nk_cross_epilogue_i32_k, position.output_scale, nk_cross_norm_u32_k, 1.0f, metric,
                                    band, arguments, &shared, first_row, first_column,
                                    piece.end_slab - piece.first_slab, slot, accumulators.sums,
                                    accumulators.integer_norms, accumulators.real_norms, accumulators.byte_sums);
    }
}

/** Stages one slab of E2M1 codes of A and B as F16 pairs through @c nk_e2m1x8_to_f16x8_cdna4_ ,
 *  one byte a cell, zeros past the rows and past @p words . */
NUMKONG_DEVICE void nk_cross_stage_slab_e2m1_f16x2_cdna4_(
    nk_cross_tile_arguments_t const *arguments, nk_size_t first_row, nk_size_t first_column, nk_size_t slab,
    nk_size_t words, nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_cross_cell_simt_t const cell = nk_cross_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t a_pairs[4] = {0, 0, 0, 0}, b_pairs[4] = {0, 0, 0, 0};
        if (cell.a_row) nk_e2m1x8_to_f16x8_cdna4_(cell.a_row[cell.word], a_pairs);
        if (cell.b_row) nk_e2m1x8_to_f16x8_cdna4_(cell.b_row[cell.word], b_pairs);
        a_slab[cell.offset][cell.tile_row] = a_pairs[0], b_slab[cell.offset][cell.tile_row] = b_pairs[0];
    }
}

/** Walks @p piece of a NVFP4 tile into the totals of @p accumulators and the first row and column
 *  of @p position , clearing the totals and rebasing the tile's rows and columns in @p shared when
 *  the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_nvfp4_cdna4_(nk_cross_scaled_shared_rocm_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece,
                                                       nk_cross_scaled_accumulators_rocm_t *accumulators,
                                                       nk_cross_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    nk_size_t const blocks = arguments->depth / 16;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_e2m1x2_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_rebase_tile_nvfp4_rocm_(metric, arguments, first_row, first_column, shared->bases, shared->spreads,
                                         shared->norms);
        nk_cross_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_cross_stage_slab_e2m1_f16x2_cdna4_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                              shared->b_slab);
        unsigned const slab_blocks = nk_cross_stage_scales_nvfp4_rocm_(
            arguments, first_row, first_column, slab / 8, blocks, shared->bases, shared->a_scales, shared->b_scales);
        __syncthreads();
        for (unsigned block = 0; block != slab_blocks; ++block)
            nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, block, shared->a_scales[block],
                                             shared->b_scales[block], accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** @c nk_cross_tile_nvfp4_cdna3_ widening codes through CDNA4's @c v_cvt_scalef32_pk_f16_fp4 . */
NUMKONG_DEVICE void nk_cross_tile_nvfp4_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_scaled_shared_rocm_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);
    nk_cross_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_nvfp4_cdna4_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_cross_wide_sum_t)));
        if (slot) {
            nk_cross_store_slot_rebased_simt_(slot, !piece.first_slab, arguments, first_row, first_column,
                                              accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_cross_store_tile_rebased_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                          accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

#pragma endregion Tiles

/*  MX through the scaled MFMA: each lane's E8M0 operand scale covers the 32 values it holds, so
 *  every block's scale is its rebased code, @c code − base, and the accumulators hold the rebased
 *  sums of the @c cuda tiles. OCP reads a 0x00 scale as 2⁻¹²⁷ where NumKong reads zero, so a lane
 *  whose block scale is zero masks its codes: finite to zero, NaN and infinity to NaN. A line
 *  spreading past 157 binades has codes under E8M0's 2⁻¹²⁷ and takes the exact path. */
#pragma region MX Tiles

/** Shared memory of an MX tile: the stages, then each line's base, spread and rebased norm. */
typedef struct {
    nk_cross_shared_cdna3_t tile;
    nk_f32_t norms[2][nk_cross_tile_cdna3_k];
    nk_i32_t bases[2][nk_cross_tile_cdna3_k], spreads[2][nk_cross_tile_cdna3_k];
} nk_cross_scaled_shared_cdna4_t;

/** The rebased E8M0 byte of block @p block of each of this lane's 4 A row tiles and 4 B column
 *  tiles, 0 where the block's scale is zero or past the depth, so its codes are masked. */
NUMKONG_DEVICE void nk_cross_scaled_lane_scales_cdna4_(nk_cross_scaled_shared_cdna4_t const *shared,
                                                       nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                       nk_size_t first_column, nk_size_t block, nk_u32_t a_scales[4],
                                                       nk_u32_t b_scales[4]) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64, lane_row = lane & 15;
    nk_size_t const blocks = arguments->depth / 32;
#pragma unroll 2
    for (unsigned side = 0; side != 2; ++side) {
        nk_u8_t const *scales = side ? arguments->b_scales : arguments->a_scales;
        nk_size_t const stride = side ? arguments->b_scales_stride : arguments->a_scales_stride;
        nk_size_t const first = side ? first_column : first_row;
        nk_size_t const end = side ? arguments->column_count : arguments->rows_end;
        unsigned const offset = side ? wave_column : wave_row;
        nk_u32_t *bytes = side ? b_scales : a_scales;
#pragma unroll 4
        for (unsigned line_tile = 0; line_tile != 4; ++line_tile) {
            unsigned const tile_line = offset + line_tile * 16 + lane_row;
            nk_size_t const line = first + tile_line;
            nk_i32_t const code = line < end && block < blocks ? scales[line * stride + block] : 0;
            // Lines past 157 binades clamp to the smallest code and take the exact path
            bytes[line_tile] = nk_ue8m0_rebased_simt_((unsigned)code, shared->bases[side][tile_line]);
        }
    }
}

/** @copydoc nk_e4m3x4_zero_scaled_simt_ */
NUMKONG_DEVICE void nk_e4m3x32_mask_cdna4_(nk_u32_t codes[8]) {
#pragma unroll 8
    for (unsigned word = 0; word != 8; ++word) codes[word] = nk_e4m3x4_zero_scaled_simt_(codes[word]);
}

/** @copydoc nk_e5m2x4_zero_scaled_simt_ */
NUMKONG_DEVICE void nk_e5m2x32_mask_cdna4_(nk_u32_t codes[8]) {
#pragma unroll 8
    for (unsigned word = 0; word != 8; ++word) codes[word] = nk_e5m2x4_zero_scaled_simt_(codes[word]);
}

/** Zeros @p count words of codes, as Float6 and Float4 encode neither NaN nor infinity. */
NUMKONG_DEVICE void nk_b32_mask_cdna4_(nk_u32_t *codes, unsigned count) {
#pragma unroll 8
    for (unsigned word = 0; word != 8; ++word)
        if (word < count) codes[word] = 0;
}

/** Writes this thread's wide partials of 4 rows from @p tile_row at column @p tile_column , their
 *  @p sums and @p exponents , into the rows of @p slot , 4 columns a lane once each quad of lanes
 *  transposes its block. Every lane must reach it. */
NUMKONG_DEVICE void nk_cross_scaled_store_slot_cdna4_(nk_byte_t *slot, nk_fui32_t sums[4], nk_fui32_t exponents[4],
                                                      unsigned tile_row, unsigned tile_column) {
    unsigned const place = threadIdx.x & 3;
    nk_cross_transpose_quad_cdna3_(sums);
    nk_cross_transpose_quad_cdna3_(exponents);
    uint4 *partials = (uint4 *)(slot + ((tile_row + place) * nk_cross_tile_cdna3_k + tile_column - place) *
                                           sizeof(nk_cross_wide_sum_t));
    partials[0] = make_uint4(sums[0].u, exponents[0].u, sums[1].u, exponents[1].u);
    partials[1] = make_uint4(sums[2].u, exponents[2].u, sums[3].u, exponents[3].u);
}

/** Rebases this thread's A row, from the first 128 threads, or B column over the UE8M0 scales of
 *  @p piece , @p slab_blocks to a slab, so a cut piece reads only its own scales. */
NUMKONG_DEVICE nk_i32_t nk_cross_scaled_rebase_line_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_size_t first_row, nk_size_t first_column,
                                                           nk_cross_piece_t const *piece, nk_size_t slab_blocks,
                                                           nk_size_t *line) {
    unsigned const side = threadIdx.x >> 7, slot = threadIdx.x & 127;
    nk_u8_t const *scales = side ? arguments->b_scales : arguments->a_scales;
    nk_size_t const stride = side ? arguments->b_scales_stride : arguments->a_scales_stride;
    nk_size_t const end = side ? arguments->column_count : arguments->rows_end;
    *line = (side ? first_column : first_row) + slot;
    nk_size_t const blocks = arguments->depth / 32, first_block = piece->first_slab * slab_blocks;
    nk_size_t const end_block = piece->end_slab * slab_blocks < blocks ? piece->end_slab * slab_blocks : blocks;
    nk_i32_t spread = 0;
    nk_i32_t const base = *line < end ? nk_cross_scaled_base_ue8m0_simt_(scales + *line * stride + first_block,
                                                                         end_block - first_block, &spread)
                                      : 0;
    shared->bases[side][slot] = base, shared->spreads[side][slot] = spread, shared->norms[side][slot] = 0;
    return base;
}

/** Rebases every line of a mxfp4 tile and, for a @p normalized metric, its norm relative to its
 *  base, packed columns reading theirs from the pack. */
NUMKONG_DEVICE void nk_cross_scaled_rebase_mxfp4_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                        nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_cross_piece_t const *piece,
                                                        nk_size_t slab_blocks, int normalized) {
    unsigned const side = threadIdx.x >> 7, slot = threadIdx.x & 127;
    nk_size_t line;
    nk_i32_t const base = nk_cross_scaled_rebase_line_cdna4_(shared, arguments, first_row, first_column, piece,
                                                             slab_blocks, &line);
    nk_size_t const end = side ? arguments->column_count : arguments->rows_end;
    nk_cross_wide_sum_t const *packed_norms = side ? (nk_cross_wide_sum_t const *)arguments->b_norms : NUMKONG_NULL;
    if (!normalized || line >= end) return;
    if (packed_norms) shared->norms[side][slot] = packed_norms[line].sum;
    else if (side)
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp4_rocm_(
            arguments->b + line * arguments->b_stride, arguments->b_scales + line * arguments->b_scales_stride,
            arguments->depth, base);
    else
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp4_rocm_(
            arguments->a + line * arguments->a_stride, arguments->a_scales + line * arguments->a_scales_stride,
            arguments->depth, base);
}

/** Writes this thread's outputs of one mxfp4 tile from its rebased F32 @p accumulators, with bases
 *  and tensor factors applied once, and exact sums past the window or E8M0's range. A cut piece's
 *  wide partials go to its @p slot instead, with exact sums over its own blocks from
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_store_mxfp4_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_scaled_shared_cdna4_t const *shared,
                                                       nk_cross_scaled_factors_simt_t const *factors,
                                                       nk_size_t first_row, nk_size_t first_column,
                                                       nk_fui32_t const accumulators[4][4][4], nk_byte_t *slot,
                                                       nk_size_t first_block, nk_size_t end_block) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64;
    unsigned const lane_row = lane & 15, quarter = lane >> 4;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
#pragma unroll 16
    for (unsigned block = 0; block != 16; ++block) {
        unsigned const row_tile = block / 4, column_tile = block % 4;
        unsigned const tile_column = wave_column + column_tile * 16 + lane_row;
        nk_size_t const column = first_column + tile_column;
        nk_fui32_t sums[4], exponents[4];
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            unsigned const tile_row = wave_row + row_tile * 16 + quarter * 4 + element;
            nk_size_t const row = first_row + tile_row;
            sums[element].u = 0, exponents[element].u = 0;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            if (column < column_begin || column >= column_end) continue;
            nk_byte_t *output = (nk_byte_t *)arguments->c + row * arguments->c_stride;
            if (!packed && normalized && column == row) {
                nk_f32_t *results = (nk_f32_t *)output;
                results[column] = 0;
                continue;
            }
            nk_i32_t const row_spread = shared->spreads[0][tile_row], column_spread = shared->spreads[1][tile_column];
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[row_tile][column_tile][element].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], shared->norms[0][tile_row],
                                       shared->norms[1][tile_column], factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(row_spread, column_spread, normalized);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp4_rocm_(
                    arguments->a + row * arguments->a_stride + first_block * 16,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 16,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_rocm_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            sums[element].f = dot.sum, exponents[element].i = dot.exponent;
            if (!slot) nk_cross_store_scaled_rocm_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
        if (slot)
            nk_cross_scaled_store_slot_cdna4_(slot, sums, exponents, wave_row + row_tile * 16 + quarter * 4,
                                              tile_column);
    }
}

/** One slab of mxfp4: a lane's 64 codes of a line are two blocks, one 16 × 16 × 128 step each. */
NUMKONG_DEVICE void nk_dots_mxfp4_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t a[4][8], nk_u32_t b[4][8],
                                                  nk_u32_t const a_scales[2][4], nk_u32_t const b_scales[2][4]) {
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
#pragma unroll 4
        for (unsigned tile = 0; tile != 4; ++tile) {
            if (a_scales[half][tile] == 0) nk_b32_mask_cdna4_(a[tile] + half * 4, 4);
            if (b_scales[half][tile] == 0) nk_b32_mask_cdna4_(b[tile] + half * 4, 4);
        }
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_scaled_e2m1_cdna4_(accumulators[row_tile][column_tile], a[row_tile] + half * 4,
                                           b[column_tile] + half * 4, a_scales[half][row_tile],
                                           b_scales[half][column_tile]);
    }
}

/** Walks @p piece of a MXFP4 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp4_cdna4_(nk_cross_scaled_shared_cdna4_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece, nk_fui32_t accumulators[4][4][4],
                                                       nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_scaled_rebase_mxfp4_cdna4_(shared, arguments, first_row, first_column, &piece, 8,
                                            metric != nk_cross_metric_dot_k);
        __syncthreads();
        nk_cross_accumulators_clear_cdna3_(accumulators);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->tile.stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_size_t const quarter = (threadIdx.x & 63) >> 4;
        nk_u32_t a_scales[2][4], b_scales[2][4];
        nk_cross_scaled_lane_scales_cdna4_(shared, arguments, first_row, first_column, slab * 8 + quarter * 2,
                                           a_scales[0], b_scales[0]);
        nk_cross_scaled_lane_scales_cdna4_(shared, arguments, first_row, first_column, slab * 8 + quarter * 2 + 1,
                                           a_scales[1], b_scales[1]);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_mxfp4_multiply_cdna4_(accumulators, a_fragments, b_fragments, a_scales, b_scales);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of mxfp4 through the scaled MFMA on 64-lane
 *  wavefronts, staging 128-byte slabs as the plain tiles do. */
NUMKONG_DEVICE void nk_cross_tile_mxfp4_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_scaled_shared_cdna4_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    nk_fui32_t accumulators[4][4][4];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the bases and stages this run rewrites.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp4_cdna4_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 8;
        nk_size_t const end_block = piece.end_slab * 8 < depth_blocks ? piece.end_slab * 8 : depth_blocks;
        nk_cross_scaled_store_mxfp4_cdna4_(metric, band, arguments, &shared, &factors, first_row, first_column,
                                           accumulators, slot, first_block, end_block);
    }
}

/** Rebases every line of a mxfp6e2m3 tile and, for a @p normalized metric, its norm relative to its
 *  base, packed columns reading theirs from the pack. */
NUMKONG_DEVICE void nk_cross_scaled_rebase_mxfp6e2m3_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                            nk_cross_tile_arguments_t const *arguments,
                                                            nk_size_t first_row, nk_size_t first_column,
                                                            nk_cross_piece_t const *piece, nk_size_t slab_blocks,
                                                            int normalized) {
    unsigned const side = threadIdx.x >> 7, slot = threadIdx.x & 127;
    nk_size_t line;
    nk_i32_t const base = nk_cross_scaled_rebase_line_cdna4_(shared, arguments, first_row, first_column, piece,
                                                             slab_blocks, &line);
    nk_size_t const end = side ? arguments->column_count : arguments->rows_end;
    nk_cross_wide_sum_t const *packed_norms = side ? (nk_cross_wide_sum_t const *)arguments->b_norms : NUMKONG_NULL;
    if (!normalized || line >= end) return;
    if (packed_norms) shared->norms[side][slot] = packed_norms[line].sum;
    else if (side)
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp6e2m3_rocm_(
            arguments->b + line * arguments->b_stride, arguments->b_scales + line * arguments->b_scales_stride,
            arguments->depth, base);
    else
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp6e2m3_rocm_(
            arguments->a + line * arguments->a_stride, arguments->a_scales + line * arguments->a_scales_stride,
            arguments->depth, base);
}

/** Writes this thread's outputs of one mxfp6e2m3 tile from its rebased F32 @p accumulators, with
 *  bases and tensor factors applied once, and exact sums past the window or E8M0's range. A cut
 *  piece's wide partials go to its @p slot instead, with exact sums over its own blocks from
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_store_mxfp6e2m3_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_scaled_shared_cdna4_t const *shared,
                                                           nk_cross_scaled_factors_simt_t const *factors,
                                                           nk_size_t first_row, nk_size_t first_column,
                                                           nk_fui32_t const accumulators[4][4][4], nk_byte_t *slot,
                                                           nk_size_t first_block, nk_size_t end_block) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64;
    unsigned const lane_row = lane & 15, quarter = lane >> 4;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
#pragma unroll 16
    for (unsigned block = 0; block != 16; ++block) {
        unsigned const row_tile = block / 4, column_tile = block % 4;
        unsigned const tile_column = wave_column + column_tile * 16 + lane_row;
        nk_size_t const column = first_column + tile_column;
        nk_fui32_t sums[4], exponents[4];
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            unsigned const tile_row = wave_row + row_tile * 16 + quarter * 4 + element;
            nk_size_t const row = first_row + tile_row;
            sums[element].u = 0, exponents[element].u = 0;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            if (column < column_begin || column >= column_end) continue;
            nk_byte_t *output = (nk_byte_t *)arguments->c + row * arguments->c_stride;
            if (!packed && normalized && column == row) {
                nk_f32_t *results = (nk_f32_t *)output;
                results[column] = 0;
                continue;
            }
            nk_i32_t const row_spread = shared->spreads[0][tile_row], column_spread = shared->spreads[1][tile_column];
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[row_tile][column_tile][element].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], shared->norms[0][tile_row],
                                       shared->norms[1][tile_column], factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(row_spread, column_spread, normalized);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp6e2m3_rocm_(
                    arguments->a + row * arguments->a_stride + first_block * 32,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 32,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_rocm_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            sums[element].f = dot.sum, exponents[element].i = dot.exponent;
            if (!slot) nk_cross_store_scaled_rocm_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
        if (slot)
            nk_cross_scaled_store_slot_cdna4_(slot, sums, exponents, wave_row + row_tile * 16 + quarter * 4,
                                              tile_column);
    }
}

/** One slab of mxfp6e2m3: each lane's 32 codes of a line are one block, packed to 6 bits for one
 *  16 × 16 × 128 step. */
NUMKONG_DEVICE void nk_dots_mxfp6e2m3_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t a[4][8],
                                                      nk_u32_t b[4][8], nk_u32_t const a_scales[2][4],
                                                      nk_u32_t const b_scales[2][4]) {
    nk_u32_t a_packed[4][6], b_packed[4][6];
#pragma unroll 4
    for (unsigned tile = 0; tile != 4; ++tile) {
        if (a_scales[0][tile] == 0) nk_b32_mask_cdna4_(a[tile], 8);
        if (b_scales[0][tile] == 0) nk_b32_mask_cdna4_(b[tile], 8);
        nk_e2m3x32_to_packed_cdna4_(a[tile], a_packed[tile]), nk_e2m3x32_to_packed_cdna4_(b[tile], b_packed[tile]);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
            nk_mfma_scaled_e2m3_cdna4_(accumulators[row_tile][column_tile], a_packed[row_tile], b_packed[column_tile],
                                       a_scales[0][row_tile], b_scales[0][column_tile]);
}

/** Walks @p piece of a MXFP6E2M3 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp6e2m3_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                           nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_piece_t piece, nk_fui32_t accumulators[4][4][4],
                                                           nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_scaled_rebase_mxfp6e2m3_cdna4_(shared, arguments, first_row, first_column, &piece, 4,
                                                metric != nk_cross_metric_dot_k);
        __syncthreads();
        nk_cross_accumulators_clear_cdna3_(accumulators);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->tile.stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_size_t const quarter = (threadIdx.x & 63) >> 4;
        nk_u32_t a_scales[2][4], b_scales[2][4];
        nk_cross_scaled_lane_scales_cdna4_(shared, arguments, first_row, first_column, slab * 4 + quarter, a_scales[0],
                                           b_scales[0]);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_mxfp6e2m3_multiply_cdna4_(accumulators, a_fragments, b_fragments, a_scales, b_scales);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of mxfp6e2m3 through the scaled MFMA on 64-lane
 *  wavefronts, staging 128-byte slabs as the plain tiles do. */
NUMKONG_DEVICE void nk_cross_tile_mxfp6e2m3_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                   nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_scaled_shared_cdna4_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    nk_fui32_t accumulators[4][4][4];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the bases and stages this run rewrites.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp6e2m3_cdna4_(&shared, metric, band, arguments, piece, accumulators,
                                                     &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 4;
        nk_size_t const end_block = piece.end_slab * 4 < depth_blocks ? piece.end_slab * 4 : depth_blocks;
        nk_cross_scaled_store_mxfp6e2m3_cdna4_(metric, band, arguments, &shared, &factors, first_row, first_column,
                                               accumulators, slot, first_block, end_block);
    }
}

/** Rebases every line of a mxfp6e3m2 tile and, for a @p normalized metric, its norm relative to its
 *  base, packed columns reading theirs from the pack. */
NUMKONG_DEVICE void nk_cross_scaled_rebase_mxfp6e3m2_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                            nk_cross_tile_arguments_t const *arguments,
                                                            nk_size_t first_row, nk_size_t first_column,
                                                            nk_cross_piece_t const *piece, nk_size_t slab_blocks,
                                                            int normalized) {
    unsigned const side = threadIdx.x >> 7, slot = threadIdx.x & 127;
    nk_size_t line;
    nk_i32_t const base = nk_cross_scaled_rebase_line_cdna4_(shared, arguments, first_row, first_column, piece,
                                                             slab_blocks, &line);
    nk_size_t const end = side ? arguments->column_count : arguments->rows_end;
    nk_cross_wide_sum_t const *packed_norms = side ? (nk_cross_wide_sum_t const *)arguments->b_norms : NUMKONG_NULL;
    if (!normalized || line >= end) return;
    if (packed_norms) shared->norms[side][slot] = packed_norms[line].sum;
    else if (side)
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp6e3m2_rocm_(
            arguments->b + line * arguments->b_stride, arguments->b_scales + line * arguments->b_scales_stride,
            arguments->depth, base);
    else
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp6e3m2_rocm_(
            arguments->a + line * arguments->a_stride, arguments->a_scales + line * arguments->a_scales_stride,
            arguments->depth, base);
}

/** Writes this thread's outputs of one mxfp6e3m2 tile from its rebased F32 @p accumulators, with
 *  bases and tensor factors applied once, and exact sums past the window or E8M0's range. A cut
 *  piece's wide partials go to its @p slot instead, with exact sums over its own blocks from
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_store_mxfp6e3m2_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_scaled_shared_cdna4_t const *shared,
                                                           nk_cross_scaled_factors_simt_t const *factors,
                                                           nk_size_t first_row, nk_size_t first_column,
                                                           nk_fui32_t const accumulators[4][4][4], nk_byte_t *slot,
                                                           nk_size_t first_block, nk_size_t end_block) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64;
    unsigned const lane_row = lane & 15, quarter = lane >> 4;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
#pragma unroll 16
    for (unsigned block = 0; block != 16; ++block) {
        unsigned const row_tile = block / 4, column_tile = block % 4;
        unsigned const tile_column = wave_column + column_tile * 16 + lane_row;
        nk_size_t const column = first_column + tile_column;
        nk_fui32_t sums[4], exponents[4];
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            unsigned const tile_row = wave_row + row_tile * 16 + quarter * 4 + element;
            nk_size_t const row = first_row + tile_row;
            sums[element].u = 0, exponents[element].u = 0;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            if (column < column_begin || column >= column_end) continue;
            nk_byte_t *output = (nk_byte_t *)arguments->c + row * arguments->c_stride;
            if (!packed && normalized && column == row) {
                nk_f32_t *results = (nk_f32_t *)output;
                results[column] = 0;
                continue;
            }
            nk_i32_t const row_spread = shared->spreads[0][tile_row], column_spread = shared->spreads[1][tile_column];
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[row_tile][column_tile][element].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], shared->norms[0][tile_row],
                                       shared->norms[1][tile_column], factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(row_spread, column_spread, normalized);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp6e3m2_rocm_(
                    arguments->a + row * arguments->a_stride + first_block * 32,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 32,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_rocm_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            sums[element].f = dot.sum, exponents[element].i = dot.exponent;
            if (!slot) nk_cross_store_scaled_rocm_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
        if (slot)
            nk_cross_scaled_store_slot_cdna4_(slot, sums, exponents, wave_row + row_tile * 16 + quarter * 4,
                                              tile_column);
    }
}

/** One slab of mxfp6e3m2: each lane's 32 codes of a line are one block, packed to 6 bits for one
 *  16 × 16 × 128 step. */
NUMKONG_DEVICE void nk_dots_mxfp6e3m2_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t a[4][8],
                                                      nk_u32_t b[4][8], nk_u32_t const a_scales[2][4],
                                                      nk_u32_t const b_scales[2][4]) {
    nk_u32_t a_packed[4][6], b_packed[4][6];
#pragma unroll 4
    for (unsigned tile = 0; tile != 4; ++tile) {
        if (a_scales[0][tile] == 0) nk_b32_mask_cdna4_(a[tile], 8);
        if (b_scales[0][tile] == 0) nk_b32_mask_cdna4_(b[tile], 8);
        nk_e3m2x32_to_packed_cdna4_(a[tile], a_packed[tile]), nk_e3m2x32_to_packed_cdna4_(b[tile], b_packed[tile]);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
            nk_mfma_scaled_e3m2_cdna4_(accumulators[row_tile][column_tile], a_packed[row_tile], b_packed[column_tile],
                                       a_scales[0][row_tile], b_scales[0][column_tile]);
}

/** Walks @p piece of a MXFP6E3M2 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp6e3m2_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                           nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_piece_t piece, nk_fui32_t accumulators[4][4][4],
                                                           nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_scaled_rebase_mxfp6e3m2_cdna4_(shared, arguments, first_row, first_column, &piece, 4,
                                                metric != nk_cross_metric_dot_k);
        __syncthreads();
        nk_cross_accumulators_clear_cdna3_(accumulators);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->tile.stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_size_t const quarter = (threadIdx.x & 63) >> 4;
        nk_u32_t a_scales[2][4], b_scales[2][4];
        nk_cross_scaled_lane_scales_cdna4_(shared, arguments, first_row, first_column, slab * 4 + quarter, a_scales[0],
                                           b_scales[0]);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_mxfp6e3m2_multiply_cdna4_(accumulators, a_fragments, b_fragments, a_scales, b_scales);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of mxfp6e3m2 through the scaled MFMA on 64-lane
 *  wavefronts, staging 128-byte slabs as the plain tiles do. */
NUMKONG_DEVICE void nk_cross_tile_mxfp6e3m2_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                   nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_scaled_shared_cdna4_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    nk_fui32_t accumulators[4][4][4];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the bases and stages this run rewrites.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp6e3m2_cdna4_(&shared, metric, band, arguments, piece, accumulators,
                                                     &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 4;
        nk_size_t const end_block = piece.end_slab * 4 < depth_blocks ? piece.end_slab * 4 : depth_blocks;
        nk_cross_scaled_store_mxfp6e3m2_cdna4_(metric, band, arguments, &shared, &factors, first_row, first_column,
                                               accumulators, slot, first_block, end_block);
    }
}

/** Rebases every line of a mxfp8e4m3 tile and, for a @p normalized metric, its norm relative to its
 *  base, packed columns reading theirs from the pack. */
NUMKONG_DEVICE void nk_cross_scaled_rebase_mxfp8e4m3_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                            nk_cross_tile_arguments_t const *arguments,
                                                            nk_size_t first_row, nk_size_t first_column,
                                                            nk_cross_piece_t const *piece, nk_size_t slab_blocks,
                                                            int normalized) {
    unsigned const side = threadIdx.x >> 7, slot = threadIdx.x & 127;
    nk_size_t line;
    nk_i32_t const base = nk_cross_scaled_rebase_line_cdna4_(shared, arguments, first_row, first_column, piece,
                                                             slab_blocks, &line);
    nk_size_t const end = side ? arguments->column_count : arguments->rows_end;
    nk_cross_wide_sum_t const *packed_norms = side ? (nk_cross_wide_sum_t const *)arguments->b_norms : NUMKONG_NULL;
    if (!normalized || line >= end) return;
    if (packed_norms) shared->norms[side][slot] = packed_norms[line].sum;
    else if (side)
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp8e4m3_rocm_(
            arguments->b + line * arguments->b_stride, arguments->b_scales + line * arguments->b_scales_stride,
            arguments->depth, base);
    else
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp8e4m3_rocm_(
            arguments->a + line * arguments->a_stride, arguments->a_scales + line * arguments->a_scales_stride,
            arguments->depth, base);
}

/** Writes this thread's outputs of one mxfp8e4m3 tile from its rebased F32 @p accumulators, with
 *  bases and tensor factors applied once, and exact sums past the window or E8M0's range. A cut
 *  piece's wide partials go to its @p slot instead, with exact sums over its own blocks from
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_store_mxfp8e4m3_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_scaled_shared_cdna4_t const *shared,
                                                           nk_cross_scaled_factors_simt_t const *factors,
                                                           nk_size_t first_row, nk_size_t first_column,
                                                           nk_fui32_t const accumulators[4][4][4], nk_byte_t *slot,
                                                           nk_size_t first_block, nk_size_t end_block) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64;
    unsigned const lane_row = lane & 15, quarter = lane >> 4;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
#pragma unroll 16
    for (unsigned block = 0; block != 16; ++block) {
        unsigned const row_tile = block / 4, column_tile = block % 4;
        unsigned const tile_column = wave_column + column_tile * 16 + lane_row;
        nk_size_t const column = first_column + tile_column;
        nk_fui32_t sums[4], exponents[4];
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            unsigned const tile_row = wave_row + row_tile * 16 + quarter * 4 + element;
            nk_size_t const row = first_row + tile_row;
            sums[element].u = 0, exponents[element].u = 0;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            if (column < column_begin || column >= column_end) continue;
            nk_byte_t *output = (nk_byte_t *)arguments->c + row * arguments->c_stride;
            if (!packed && normalized && column == row) {
                nk_f32_t *results = (nk_f32_t *)output;
                results[column] = 0;
                continue;
            }
            nk_i32_t const row_spread = shared->spreads[0][tile_row], column_spread = shared->spreads[1][tile_column];
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[row_tile][column_tile][element].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], shared->norms[0][tile_row],
                                       shared->norms[1][tile_column], factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(row_spread, column_spread, normalized);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp8e4m3_rocm_(
                    arguments->a + row * arguments->a_stride + first_block * 32,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 32,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_rocm_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            sums[element].f = dot.sum, exponents[element].i = dot.exponent;
            if (!slot) nk_cross_store_scaled_rocm_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
        if (slot)
            nk_cross_scaled_store_slot_cdna4_(slot, sums, exponents, wave_row + row_tile * 16 + quarter * 4,
                                              tile_column);
    }
}

/** One slab of mxfp8e4m3: each lane's 32 codes of a line are one block, one 16 × 16 × 128 step. */
NUMKONG_DEVICE void nk_dots_mxfp8e4m3_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t a[4][8],
                                                      nk_u32_t b[4][8], nk_u32_t const a_scales[2][4],
                                                      nk_u32_t const b_scales[2][4]) {
#pragma unroll 4
    for (unsigned tile = 0; tile != 4; ++tile) {
        if (a_scales[0][tile] == 0) nk_e4m3x32_mask_cdna4_(a[tile]);
        if (b_scales[0][tile] == 0) nk_e4m3x32_mask_cdna4_(b[tile]);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
            nk_mfma_scaled_e4m3_cdna4_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile],
                                       a_scales[0][row_tile], b_scales[0][column_tile]);
}

/** Walks @p piece of a MXFP8E4M3 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp8e4m3_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                           nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_piece_t piece, nk_fui32_t accumulators[4][4][4],
                                                           nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_scaled_rebase_mxfp8e4m3_cdna4_(shared, arguments, first_row, first_column, &piece, 4,
                                                metric != nk_cross_metric_dot_k);
        __syncthreads();
        nk_cross_accumulators_clear_cdna3_(accumulators);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->tile.stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_size_t const quarter = (threadIdx.x & 63) >> 4;
        nk_u32_t a_scales[2][4], b_scales[2][4];
        nk_cross_scaled_lane_scales_cdna4_(shared, arguments, first_row, first_column, slab * 4 + quarter, a_scales[0],
                                           b_scales[0]);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_mxfp8e4m3_multiply_cdna4_(accumulators, a_fragments, b_fragments, a_scales, b_scales);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of mxfp8e4m3 through the scaled MFMA on 64-lane
 *  wavefronts, staging 128-byte slabs as the plain tiles do. */
NUMKONG_DEVICE void nk_cross_tile_mxfp8e4m3_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                   nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_scaled_shared_cdna4_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    nk_fui32_t accumulators[4][4][4];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the bases and stages this run rewrites.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp8e4m3_cdna4_(&shared, metric, band, arguments, piece, accumulators,
                                                     &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 4;
        nk_size_t const end_block = piece.end_slab * 4 < depth_blocks ? piece.end_slab * 4 : depth_blocks;
        nk_cross_scaled_store_mxfp8e4m3_cdna4_(metric, band, arguments, &shared, &factors, first_row, first_column,
                                               accumulators, slot, first_block, end_block);
    }
}

/** Rebases every line of a mxfp8e5m2 tile and, for a @p normalized metric, its norm relative to its
 *  base, packed columns reading theirs from the pack. */
NUMKONG_DEVICE void nk_cross_scaled_rebase_mxfp8e5m2_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                            nk_cross_tile_arguments_t const *arguments,
                                                            nk_size_t first_row, nk_size_t first_column,
                                                            nk_cross_piece_t const *piece, nk_size_t slab_blocks,
                                                            int normalized) {
    unsigned const side = threadIdx.x >> 7, slot = threadIdx.x & 127;
    nk_size_t line;
    nk_i32_t const base = nk_cross_scaled_rebase_line_cdna4_(shared, arguments, first_row, first_column, piece,
                                                             slab_blocks, &line);
    nk_size_t const end = side ? arguments->column_count : arguments->rows_end;
    nk_cross_wide_sum_t const *packed_norms = side ? (nk_cross_wide_sum_t const *)arguments->b_norms : NUMKONG_NULL;
    if (!normalized || line >= end) return;
    if (packed_norms) shared->norms[side][slot] = packed_norms[line].sum;
    else if (side)
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp8e5m2_rocm_(
            arguments->b + line * arguments->b_stride, arguments->b_scales + line * arguments->b_scales_stride,
            arguments->depth, base);
    else
        shared->norms[side][slot] = nk_cross_scaled_norm_mxfp8e5m2_rocm_(
            arguments->a + line * arguments->a_stride, arguments->a_scales + line * arguments->a_scales_stride,
            arguments->depth, base);
}

/** Writes this thread's outputs of one mxfp8e5m2 tile from its rebased F32 @p accumulators, with
 *  bases and tensor factors applied once, and exact sums past the window or E8M0's range. A cut
 *  piece's wide partials go to its @p slot instead, with exact sums over its own blocks from
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_store_mxfp8e5m2_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_scaled_shared_cdna4_t const *shared,
                                                           nk_cross_scaled_factors_simt_t const *factors,
                                                           nk_size_t first_row, nk_size_t first_column,
                                                           nk_fui32_t const accumulators[4][4][4], nk_byte_t *slot,
                                                           nk_size_t first_block, nk_size_t end_block) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64;
    unsigned const lane_row = lane & 15, quarter = lane >> 4;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
#pragma unroll 16
    for (unsigned block = 0; block != 16; ++block) {
        unsigned const row_tile = block / 4, column_tile = block % 4;
        unsigned const tile_column = wave_column + column_tile * 16 + lane_row;
        nk_size_t const column = first_column + tile_column;
        nk_fui32_t sums[4], exponents[4];
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            unsigned const tile_row = wave_row + row_tile * 16 + quarter * 4 + element;
            nk_size_t const row = first_row + tile_row;
            sums[element].u = 0, exponents[element].u = 0;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            if (column < column_begin || column >= column_end) continue;
            nk_byte_t *output = (nk_byte_t *)arguments->c + row * arguments->c_stride;
            if (!packed && normalized && column == row) {
                nk_f32_t *results = (nk_f32_t *)output;
                results[column] = 0;
                continue;
            }
            nk_i32_t const row_spread = shared->spreads[0][tile_row], column_spread = shared->spreads[1][tile_column];
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[row_tile][column_tile][element].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], shared->norms[0][tile_row],
                                       shared->norms[1][tile_column], factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(row_spread, column_spread, normalized);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp8e5m2_rocm_(
                    arguments->a + row * arguments->a_stride + first_block * 32,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 32,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_rocm_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            sums[element].f = dot.sum, exponents[element].i = dot.exponent;
            if (!slot) nk_cross_store_scaled_rocm_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
        if (slot)
            nk_cross_scaled_store_slot_cdna4_(slot, sums, exponents, wave_row + row_tile * 16 + quarter * 4,
                                              tile_column);
    }
}

/** One slab of mxfp8e5m2: each lane's 32 codes of a line are one block, one 16 × 16 × 128 step. */
NUMKONG_DEVICE void nk_dots_mxfp8e5m2_multiply_cdna4_(nk_fui32_t accumulators[4][4][4], nk_u32_t a[4][8],
                                                      nk_u32_t b[4][8], nk_u32_t const a_scales[2][4],
                                                      nk_u32_t const b_scales[2][4]) {
#pragma unroll 4
    for (unsigned tile = 0; tile != 4; ++tile) {
        if (a_scales[0][tile] == 0) nk_e5m2x32_mask_cdna4_(a[tile]);
        if (b_scales[0][tile] == 0) nk_e5m2x32_mask_cdna4_(b[tile]);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
            nk_mfma_scaled_e5m2_cdna4_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile],
                                       a_scales[0][row_tile], b_scales[0][column_tile]);
}

/** Walks @p piece of a MXFP8E5M2 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp8e5m2_cdna4_(nk_cross_scaled_shared_cdna4_t *shared,
                                                           nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_piece_t piece, nk_fui32_t accumulators[4][4][4],
                                                           nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_scaled_rebase_mxfp8e5m2_cdna4_(shared, arguments, first_row, first_column, &piece, 4,
                                                metric != nk_cross_metric_dot_k);
        __syncthreads();
        nk_cross_accumulators_clear_cdna3_(accumulators);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    uint4 chunks[2][nk_cross_loads_cdna3_k];
    nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, first_slab);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k] = shared->tile.stages[slab & 1];
        nk_cross_store_slab_cdna3_(stage, chunks);
        nk_size_t const quarter = (threadIdx.x & 63) >> 4;
        nk_u32_t a_scales[2][4], b_scales[2][4];
        nk_cross_scaled_lane_scales_cdna4_(shared, arguments, first_row, first_column, slab * 4 + quarter, a_scales[0],
                                           b_scales[0]);
        nk_u32_t a_fragments[4][8], b_fragments[4][8];
        nk_cross_advance_slab_cdna3_(arguments, first_row, first_column, slab, end_slab, stage, chunks, a_fragments,
                                     b_fragments);
        nk_dots_mxfp8e5m2_multiply_cdna4_(accumulators, a_fragments, b_fragments, a_scales, b_scales);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of mxfp8e5m2 through the scaled MFMA on 64-lane
 *  wavefronts, staging 128-byte slabs as the plain tiles do. */
NUMKONG_DEVICE void nk_cross_tile_mxfp8e5m2_cdna4_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                   nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_scaled_shared_cdna4_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    nk_fui32_t accumulators[4][4][4];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the bases and stages this run rewrites.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp8e5m2_cdna4_(&shared, metric, band, arguments, piece, accumulators,
                                                     &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_cdna3_k, nk_cross_tile_cdna3_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 4;
        nk_size_t const end_block = piece.end_slab * 4 < depth_blocks ? piece.end_slab * 4 : depth_blocks;
        nk_cross_scaled_store_mxfp8e5m2_cdna4_(metric, band, arguments, &shared, &factors, first_row, first_column,
                                               accumulators, slot, first_block, end_block);
    }
}

#pragma endregion MX Tiles

#if NUMKONG_TARGET_CDNA4
#if NUMKONG_FAMILY_DOTS

#pragma region BF16

#if NUMKONG_DTYPE_BF16
/** Rescans the norms of a BF16 pack near F32's range, after the pack kernel wrote them. */
static __global__ void __launch_bounds__(nk_cross_pack_threads_simt_k, 1)
    nk_dots_pack_bf16_cdna4_finish_kernel_(nk_byte_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t,
                                           nk_size_t b_stride, nk_byte_t *b_packed, nk_size_t columns_begin,
                                           nk_size_t columns_end, nk_size_t depth_values_padded) {
    nk_cross_pack_finish_bf16_simt_(b, column_count, depth, b_stride, b_packed, columns_begin, columns_end,
                                    depth_values_padded);
}
nk_define_cross_pack_rocm_(bf16, cdna4, bf16, bf16, nk_load_b8_simt_, /*norm_value_type=*/f32, nk_bf16_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1,
                           (void const *)nk_dots_pack_bf16_cdna4_finish_kernel_)
nk_define_cross_pack_transposed_simt_(bf16, cdna4, /*depth_simd_dimensions=*/8,
                                      (void const *)nk_dots_pack_bf16_cdna4_finish_kernel_, rocm)
nk_define_cross_rocm_(dot, bf16, cdna4, cdna3, bf16, bf16, f32, /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_cross_pack_rocm_(f16, cdna4, f16, f16, nk_load_b8_simt_, /*norm_value_type=*/f32, nk_f16_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_pack_transposed_simt_(f16, cdna4, /*depth_simd_dimensions=*/8, NUMKONG_NULL, rocm)
nk_define_cross_rocm_(dot, f16, cdna4, cdna3, f16, f16, f32, /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion F16

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_rocm_(e5m2, cdna4, e5m2, e5m2, nk_load_b8_simt_, /*norm_value_type=*/f32, nk_e5m2_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e5m2, cdna4, cdna3, e5m2, e5m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_rocm_(e4m3, cdna4, e4m3, e4m3, nk_load_b8_simt_, /*norm_value_type=*/f32, nk_e4m3_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e4m3, cdna4, cdna3, e4m3, e4m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_rocm_(e3m2, cdna4, e3m2, e3m2, nk_load_b8_simt_, /*norm_value_type=*/f32, nk_e3m2_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e3m2, cdna4, cdna3, e3m2, e3m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_rocm_(e2m3, cdna4, e2m3, e2m3, nk_load_b8_simt_, /*norm_value_type=*/f32, nk_e2m3_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e2m3, cdna4, cdna3, e2m3, e2m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_cross_pack_rocm_(e2m1, cdna4, e2m1x2, e2m1x2, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           nk_e2m1_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e2m1, cdna4, cdna3, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion E2M1

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_cross_pack_rocm_(i8, cdna4, i8, i8, nk_load_b8_simt_, /*norm_value_type=*/u32, nk_i8_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, i8, cdna4, cdna3, i8, i8, i32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion I8

#pragma region I4

#if NUMKONG_DTYPE_I4
nk_define_cross_pack_rocm_(i4, cdna4, i4x2, i4x2, nk_load_b8_simt_, /*norm_value_type=*/u32, nk_i4_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, i4, cdna4, cdna3, i4x2, i4x2, i32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion I4

#pragma region U8

#if NUMKONG_DTYPE_U8
nk_define_cross_pack_rocm_(u8, cdna4, u8, u8, nk_load_b8_simt_, /*norm_value_type=*/u32, nk_u8_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, u8, cdna4, cdna3, u8, u8, u32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion U8

#pragma region U4

#if NUMKONG_DTYPE_U4
nk_define_cross_pack_rocm_(u4, cdna4, u4x2, u4x2, nk_load_b8_simt_, /*norm_value_type=*/u32, nk_u4_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, u4, cdna4, cdna3, u4x2, u4x2, u32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion U4

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_rocm_(nvfp4, cdna4, e2m1x2, e2m1x2, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_nvfp4_rocm_, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, nvfp4, cdna4, nvfp4_cdna3, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion NVFP4

#pragma region MX

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_rocm_(mxfp4, cdna4, e2m1x2, e2m1x2, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp4_rocm_, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp4, cdna4, cdna3, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_rocm_(mxfp6e2m3, cdna4, e2m3, e2m3, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp6e2m3_rocm_, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp6e2m3, cdna4, cdna3, e2m3, e2m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_rocm_(mxfp6e3m2, cdna4, e3m2, e3m2, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp6e3m2_rocm_, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp6e3m2, cdna4, cdna3, e3m2, e3m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_rocm_(mxfp8e4m3, cdna4, e4m3, e4m3, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp8e4m3_rocm_, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp8e4m3, cdna4, cdna3, e4m3, e4m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_rocm_(mxfp8e5m2, cdna4, e5m2, e5m2, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp8e5m2_rocm_, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp8e5m2, cdna4, cdna3, e5m2, e5m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MX
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_CDNA4

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_CDNA4_
#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_DOTS_CDNA4_CUH
