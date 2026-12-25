/**
 *  @file include/numkong/sets/smebi32.h
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief SIMD-accelerated batched set distances for SME.
 *  @sa c/numkong/sets.h
 *
 *  Runs binary set operations on the Arm Scalable Matrix Extension, whose streaming mode offers
 *  512-bit vectors on Apple M4 for fast XOR and POPCNT over binary vectors.
 *
 *  @section smebi32_math Mathematical Foundation
 *
 *  Hamming distance is popcount(a ⊕ b), the number of differing bits. Jaccard distance is 1 − ∩ / ∪
 *  over the intersection ∩ = popcount(a ∧ b) and the union ∪ = popcount(a) + popcount(b) − ∩.
 *
 *  @section smebi32_tiles SME Dimensions (512-bit SVL)
 *
 *  - svcntw(): 16 (number of 32-bit elements per vector)
 *  - svcntb(): 64 (number of bytes per SVE vector)
 *  - Tile blocking: 16x16 output tiles for cache efficiency
 *  - Depth processing: 64 bytes (512 bits) per iteration
 *
 *  @section smebi32_perf Performance Characteristics (Apple M4)
 *
 *  - SVL: 512 bits (64 bytes)
 *  - Streaming mode provides dedicated register file
 *  - Streaming mode overhead: ~50-100 cycles for SMSTART/SMSTOP
 */

#ifndef NUMKONG_SETS_SMEBI32_H
#define NUMKONG_SETS_SMEBI32_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_SMEBI32_

#include "numkong/types.h" // `nk_u8_t`
#include "numkong/set/serial.h"  // `nk_u8_t`
#include "numkong/sets/serial.h" // `nk_u8_t`
#include "numkong/dots/smebi32.h" // `nk_dots_pack_u1_smebi32`, `nk_zero_za32_sme_*`
#include "numkong/dots/sme.h"     // `nk_start_sme_streaming_`, `nk_stop_sme_streaming_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sme2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+sme2")
#endif

/*
 *  Binary set operations using SME BMOPA instruction.
 *
 *  BMOPA computes: ZA[i,j] += popcount(~(Zn[i] ^ Zm[j])) = popcount(XNOR)
 *  This counts matching bits. Hamming = depth_bits - matching.
 *
 *  Tile layout (SVL=512, Apple M4):
 *  - ZA32 output tile: 16 × 16 u32 elements (1 KB)
 *  - Input vectors: 16 u32 elements (SVL/32)
 *  - Each BMOPA processes 32 bits (one u32) across 16×16 pairs
 *  - BMOPA predicates: b32 (u32 input granularity)
 *  - Packed kernel: 4-tile path (ZA0-ZA3) for 4 B-column tiles simultaneously
 *  - Unpacked kernel: ZA transpose (ZA0.S=staging, ZA1-3.S=accumulation, 3-tile fast path)
 *  - Packed format: column-major u32 within each tile
 */

#pragma region Hamming Distance

/**
 *  @brief SME Hamming kernel using ZA transpose for unpacked A.
 *
 *  ZA0.S stages A rows, loaded horizontally and read vertically for BMOPA, while ZA1-3.S hold the
 *  BMOPA accumulators for the 3 B column tiles of the fast path.
 *
 *  Each ZA0.S batch covers 16 depth u32 steps, one full depth tile. BMOPA has an expansion of 1 for
 *  u32, so each u32 contributes 32 bits via XNOR and POPCNT.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_hammings_packed_u1_smebi32_streaming_( //
    nk_u1x8_t const *a, void const *b_packed, nk_u32_t *c, nk_size_t row_count_a, nk_size_t row_count_b,
    nk_size_t depth_bits, nk_size_t a_stride, nk_size_t c_stride) NUMKONG_STREAMING_ {

    nk_dots_smebi32_packed_header_t const *header = (nk_dots_smebi32_packed_header_t const *)b_packed;
    nk_size_t const row_tile_count_b = header->row_tile_count;
    nk_size_t const depth_tile_count = header->depth_tile_count;

    nk_size_t const tile_dim = svcntw();        // 16 for 512-bit SVL
    nk_size_t const depth_tile_size = svcntw(); // 16 u32 per depth tile
    nk_size_t const tile_elements = tile_dim * depth_tile_size;
    // BMOPA processes binary data in 32-bit words: each svbmopa_za32_u32_m step
    // handles one u32 (32 bits) across all row × column pairs simultaneously.
    nk_size_t const depth_words = nk_size_divide_round_up_(depth_bits, 32);
    nk_size_t const depth_bytes = depth_bits / NUMKONG_BITS_PER_BYTE;

    nk_u32_t const *b_tiles = (nk_u32_t const *)nk_advance_bytes_const_(b_packed,
                                                                        sizeof(nk_dots_smebi32_packed_header_t));

    svbool_t const predicate_all_b32x = svptrue_b32();
    // Use padded depth (depth_words * 32) for BMOPA: zero-padded bits always match in XNOR,
    // so the effective depth for the matching→hamming conversion is the rounded-up bit count.
    svuint32_t const depth_u32x = svdup_u32((nk_u32_t)(depth_words * 32));
    nk_size_t const row_tile_count_a = nk_size_divide_round_up_(row_count_a, tile_dim);

    for (nk_size_t row_tile_a = 0; row_tile_a < row_tile_count_a; row_tile_a++) {
        nk_size_t const row_start_a = row_tile_a * tile_dim;
        nk_size_t const rows_a_remaining = (row_start_a + tile_dim <= row_count_a) ? tile_dim
                                                                                   : (row_count_a - row_start_a);
        svbool_t const row_predicate_b32x = svwhilelt_b32_u64(0u, rows_a_remaining);

        // Fast path: 3 B column tiles using ZA1-ZA3 (ZA0.S = staging)
        nk_size_t row_tile_b = 0;
        for (; row_tile_b + 3 <= row_tile_count_b; row_tile_b += 3) {
            svzero_mask_za(nk_sme_zero_za32_tiles_123_k);

            for (nk_size_t d_tile = 0; d_tile < depth_tile_count; d_tile++) {
                nk_size_t const d_start_u32 = d_tile * depth_tile_size;
                nk_size_t const u32s_this_tile = (d_start_u32 + depth_tile_size <= depth_words)
                                                     ? depth_tile_size
                                                     : (depth_words > d_start_u32 ? depth_words - d_start_u32 : 0);
                if (u32s_this_tile == 0) break;

                svzero_mask_za(nk_sme_zero_za32_tile_0_k);

                svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(0u, u32s_this_tile);

                svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(d_start_u32 * 4, depth_bytes);

                // Load A rows into ZA0.S, byte-predicated to zero garbage bits
                for (nk_size_t row_in_tile = 0; row_in_tile < rows_a_remaining; row_in_tile++) {
                    nk_u8_t const *a_row = (nk_u8_t const *)a + (row_start_a + row_in_tile) * a_stride +
                                           d_start_u32 * 4;
                    svuint8_t row_u8x = svld1_u8(depth_predicate_b8x, a_row);
                    svwrite_hor_za32_u32_m(0, row_in_tile, batch_predicate_b32x, svreinterpret_u32_u8(row_u8x));
                }

                // B tile pointers for 3 column tiles
                nk_u32_t const *b_tile0 = b_tiles + ((row_tile_b + 0) * depth_tile_count + d_tile) * tile_elements;
                nk_u32_t const *b_tile1 = b_tiles + ((row_tile_b + 1) * depth_tile_count + d_tile) * tile_elements;
                nk_u32_t const *b_tile2 = b_tiles + ((row_tile_b + 2) * depth_tile_count + d_tile) * tile_elements;

                // Vertical read + BMOPA for each depth step
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_column_u32x = svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, step);

                    svbmopa_za32_u32_m(1, row_predicate_b32x, predicate_all_b32x, a_column_u32x,
                                       svld1_u32(predicate_all_b32x, b_tile0 + step * tile_dim));
                    svbmopa_za32_u32_m(2, row_predicate_b32x, predicate_all_b32x, a_column_u32x,
                                       svld1_u32(predicate_all_b32x, b_tile1 + step * tile_dim));
                    svbmopa_za32_u32_m(3, row_predicate_b32x, predicate_all_b32x, a_column_u32x,
                                       svld1_u32(predicate_all_b32x, b_tile2 + step * tile_dim));
                }
            }

            // Extract from ZA1-3: Hamming = depth_bits - matching_bits
            svbool_t const third_bound_b32x = svwhilelt_b32_u64((row_tile_b + 2) * tile_dim, row_count_b);
            for (nk_size_t row = 0; row < rows_a_remaining; row++) {
                nk_u32_t *c_row = (nk_u32_t *)nk_advance_bytes_(c, (row_start_a + row) * c_stride);

                svuint32_t za1_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 1, row);
                svuint32_t za2_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 2, row);
                svuint32_t za3_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 3, row);

                svst1_u32(predicate_all_b32x, c_row + (row_tile_b + 0) * tile_dim,
                          svsub_u32_x(predicate_all_b32x, depth_u32x, za1_u32x));
                svst1_u32(predicate_all_b32x, c_row + (row_tile_b + 1) * tile_dim,
                          svsub_u32_x(predicate_all_b32x, depth_u32x, za2_u32x));
                svst1_u32(third_bound_b32x, c_row + (row_tile_b + 2) * tile_dim,
                          svsub_u32_x(predicate_all_b32x, depth_u32x, za3_u32x));
            }
        }

        // Remainder: 1 B column tile at a time using ZA1
        for (; row_tile_b < row_tile_count_b; row_tile_b++) {
            nk_size_t const row_start_b = row_tile_b * tile_dim;
            nk_size_t const rows_b_remaining = (row_start_b + tile_dim <= row_count_b) ? tile_dim
                                                                                       : (row_count_b - row_start_b);
            svbool_t const column_predicate_b32x = svwhilelt_b32_u64(0u, rows_b_remaining);

            svzero_mask_za(nk_sme_zero_za32_tile_1_k);

            for (nk_size_t d_tile = 0; d_tile < depth_tile_count; d_tile++) {
                nk_size_t const d_start_u32 = d_tile * depth_tile_size;
                nk_size_t const u32s_this_tile = (d_start_u32 + depth_tile_size <= depth_words)
                                                     ? depth_tile_size
                                                     : (depth_words > d_start_u32 ? depth_words - d_start_u32 : 0);
                if (u32s_this_tile == 0) break;

                svzero_mask_za(nk_sme_zero_za32_tile_0_k);

                svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(0u, u32s_this_tile);

                // Load A rows into ZA0.S horizontally
                svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(d_start_u32 * 4, depth_bytes);
                for (nk_size_t row_in_tile = 0; row_in_tile < rows_a_remaining; row_in_tile++) {
                    nk_u8_t const *a_row = (nk_u8_t const *)a + (row_start_a + row_in_tile) * a_stride +
                                           d_start_u32 * 4;
                    svuint8_t row_u8x = svld1_u8(depth_predicate_b8x, a_row);
                    svwrite_hor_za32_u32_m(0, row_in_tile, batch_predicate_b32x, svreinterpret_u32_u8(row_u8x));
                }

                nk_u32_t const *b_tile = b_tiles + (row_tile_b * depth_tile_count + d_tile) * tile_elements;

                // Vertical read + BMOPA
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_column_u32x = svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, step);
                    svuint32_t b_u32x = svld1_u32(predicate_all_b32x, b_tile + step * tile_dim);
                    svbmopa_za32_u32_m(1, row_predicate_b32x, column_predicate_b32x, a_column_u32x, b_u32x);
                }
            }

            // Extract from ZA1: Hamming = depth_bits - matching_bits
            for (nk_size_t row = 0; row < rows_a_remaining; row++) {
                svuint32_t za1_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 1, row);
                svuint32_t hamming_u32x = svsub_u32_x(predicate_all_b32x, depth_u32x, za1_u32x);
                nk_u32_t *c_row = (nk_u32_t *)nk_advance_bytes_(c, (row_start_a + row) * c_stride);
                svst1_u32(column_predicate_b32x, c_row + row_start_b, hamming_u32x);
            }
        }
    }
}

#if NUMKONG_TARGET_SMEBI32
#if NUMKONG_FAMILY_SETS
NUMKONG_API nk_status_t nk_hammings_packed_workspace_u1_smebi32(nk_size_t rows, nk_size_t columns, nk_size_t depth_bits,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth_bits), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hammings_packed_u1_smebi32( //
    nk_u1x8_t const *a, void const *b_packed, nk_u32_t *c, nk_size_t row_count_a, nk_size_t row_count_b,
    nk_size_t depth_bits, nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_smebi32_packed_header_t const *header = (nk_dots_smebi32_packed_header_t const *)b_packed;
    if (header->capability != nk_cap_smebi32_k) return nk_pack_mismatch_k;
    if (header->rows != row_count_b || header->depth_bits != depth_bits) return nk_unexpected_dimensions_k;
    nk_start_sme_streaming_();
    nk_hammings_packed_u1_smebi32_streaming_(a, b_packed, c, row_count_a, row_count_b, depth_bits, a_stride, c_stride);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

/** Symmetric Hamming using ZA0 time-sharing and a 3-tile fast path. ZA0.S stages A rows, loaded
 *  horizontally and read vertically for BMOPA, while ZA1-3.S hold the BMOPA accumulators for 3 B
 *  column tiles, mirroring the unpacked @c nk_hammings_packed_u1_smebi32_streaming_ kernel. */
__arm_new("za") NUMKONG_OUTLINED void nk_hammings_symmetric_u1_smebi32_streaming_( //
    nk_u1x8_t const *vectors, nk_size_t vector_count, nk_size_t depth_bits, nk_size_t stride, nk_u32_t *result,
    nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dim = svcntw();        // 16 for 512-bit SVL
    nk_size_t const depth_tile_size = svcntw(); // 16 u32 per depth tile
    // BMOPA processes binary data in 32-bit words: each svbmopa_za32_u32_m step
    // handles one u32 (32 bits) across all row × column pairs simultaneously.
    nk_size_t const depth_words = nk_size_divide_round_up_(depth_bits, 32);
    nk_size_t const depth_bytes = depth_bits / NUMKONG_BITS_PER_BYTE;
    nk_size_t const depth_tile_count = nk_size_divide_round_up_(depth_words, depth_tile_size);

    svbool_t const predicate_all_b32x = svptrue_b32();
    // Use padded depth (depth_words * 32) for BMOPA: zero-padded bits always match in XNOR,
    // so the effective depth for the matching→hamming conversion is the rounded-up bit count.
    svuint32_t const depth_u32x = svdup_u32((nk_u32_t)(depth_words * 32));

    nk_align_(64) nk_u32_t a_buffer[nk_sme_max_tile_k][nk_sme_max_tile_k]; // Stack buffer for A column save

    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const column_tile_count = nk_size_divide_round_up_(vector_count, tile_dim);

    for (nk_size_t row_tile_start = rows_begin; row_tile_start < rows_end && row_tile_start < vector_count;
         row_tile_start += tile_dim) {
        nk_size_t const rows_left = rows_end - row_tile_start;
        nk_size_t const rows_remaining = rows_left < tile_dim ? rows_left : tile_dim;
        nk_size_t const rows_clamped = (row_tile_start + rows_remaining <= vector_count)
                                           ? rows_remaining
                                           : (vector_count - row_tile_start);
        svbool_t const row_predicate_b32x = svwhilelt_b32_u64(0u, rows_clamped);

        // Upper triangle: start from this row tile's column
        nk_size_t column_tile_index = row_tile_start / tile_dim;

        // Fast path: 3 column tiles using ZA1-ZA3 (ZA0 = staging)
        for (; column_tile_index + 3 <= column_tile_count; column_tile_index += 3) {
            svzero_mask_za(nk_sme_zero_za32_tiles_123_k);

            for (nk_size_t d_tile = 0; d_tile < depth_tile_count; d_tile++) {
                nk_size_t const d_start_u32 = d_tile * depth_tile_size;
                nk_size_t const u32s_this_tile = (d_start_u32 + depth_tile_size <= depth_words)
                                                     ? depth_tile_size
                                                     : (depth_words > d_start_u32 ? depth_words - d_start_u32 : 0);
                if (u32s_this_tile == 0) break;

                // Load A rows into ZA0 horizontally
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(0u, u32s_this_tile);

                svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(d_start_u32 * 4, depth_bytes);
                for (nk_size_t row_in_tile = 0; row_in_tile < rows_clamped; row_in_tile++) {
                    nk_u8_t const *a_row = (nk_u8_t const *)vectors + (row_tile_start + row_in_tile) * stride +
                                           d_start_u32 * 4;
                    svuint8_t row_u8x = svld1_u8(depth_predicate_b8x, a_row);
                    svwrite_hor_za32_u32_m(0, row_in_tile, batch_predicate_b32x, svreinterpret_u32_u8(row_u8x));
                }

                // Save A columns from ZA0 to stack buffer
                for (nk_size_t s = 0; s < u32s_this_tile; s++)
                    svst1_u32(predicate_all_b32x, a_buffer[s],
                              svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, s));

                // B column tile 0
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                for (nk_size_t col = 0; col < tile_dim; col++) {
                    nk_size_t const col_abs = (column_tile_index + 0) * tile_dim + col;
                    if (col_abs < vector_count) {
                        nk_u8_t const *b_row = (nk_u8_t const *)vectors + col_abs * stride + d_start_u32 * 4;
                        svuint8_t col_u8x = svld1_u8(depth_predicate_b8x, b_row);
                        svwrite_hor_za32_u32_m(0, col, batch_predicate_b32x, svreinterpret_u32_u8(col_u8x));
                    }
                }
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_u32x = svld1_u32(predicate_all_b32x, a_buffer[step]);
                    svuint32_t b_u32x = svread_ver_za32_u32_m(svdup_u32(0), predicate_all_b32x, 0, step);
                    svbmopa_za32_u32_m(1, row_predicate_b32x, predicate_all_b32x, a_u32x, b_u32x);
                }

                // B column tile 1
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                for (nk_size_t col = 0; col < tile_dim; col++) {
                    nk_size_t const col_abs = (column_tile_index + 1) * tile_dim + col;
                    if (col_abs < vector_count) {
                        nk_u8_t const *b_row = (nk_u8_t const *)vectors + col_abs * stride + d_start_u32 * 4;
                        svuint8_t col_u8x = svld1_u8(depth_predicate_b8x, b_row);
                        svwrite_hor_za32_u32_m(0, col, batch_predicate_b32x, svreinterpret_u32_u8(col_u8x));
                    }
                }
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_u32x = svld1_u32(predicate_all_b32x, a_buffer[step]);
                    svuint32_t b_u32x = svread_ver_za32_u32_m(svdup_u32(0), predicate_all_b32x, 0, step);
                    svbmopa_za32_u32_m(2, row_predicate_b32x, predicate_all_b32x, a_u32x, b_u32x);
                }

                // B column tile 2
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                for (nk_size_t col = 0; col < tile_dim; col++) {
                    nk_size_t const col_abs = (column_tile_index + 2) * tile_dim + col;
                    if (col_abs < vector_count) {
                        nk_u8_t const *b_row = (nk_u8_t const *)vectors + col_abs * stride + d_start_u32 * 4;
                        svuint8_t col_u8x = svld1_u8(depth_predicate_b8x, b_row);
                        svwrite_hor_za32_u32_m(0, col, batch_predicate_b32x, svreinterpret_u32_u8(col_u8x));
                    }
                }
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_u32x = svld1_u32(predicate_all_b32x, a_buffer[step]);
                    svuint32_t b_u32x = svread_ver_za32_u32_m(svdup_u32(0), predicate_all_b32x, 0, step);
                    svbmopa_za32_u32_m(3, row_predicate_b32x, predicate_all_b32x, a_u32x, b_u32x);
                }
            }

            nk_size_t const first_column_start = (column_tile_index + 0) * tile_dim;
            nk_size_t const second_column_start = (column_tile_index + 1) * tile_dim;
            svbool_t const first_bound_b32x = svwhilelt_b32_u64(first_column_start, vector_count);
            svbool_t const second_bound_b32x = svwhilelt_b32_u64(second_column_start, vector_count);
            svbool_t const third_bound_b32x = svwhilelt_b32_u64((column_tile_index + 2) * tile_dim, vector_count);
            int const first_crosses_diagonal = first_column_start < row_tile_start + tile_dim;
            int const second_crosses_diagonal = second_column_start < row_tile_start + tile_dim;
            // Extract ZA1-3: hamming = depth_bits - ZA[i][j]
            for (nk_size_t row = 0; row < rows_clamped; row++) {
                svbool_t const first_b32x = first_crosses_diagonal
                                                ? nk_diagonal_cut_b32x_sme_(first_bound_b32x, first_column_start,
                                                                            row_tile_start + row)
                                                : first_bound_b32x;
                svbool_t const second_b32x = second_crosses_diagonal
                                                 ? nk_diagonal_cut_b32x_sme_(second_bound_b32x, second_column_start,
                                                                             row_tile_start + row)
                                                 : second_bound_b32x;
                nk_u32_t *c_row = (nk_u32_t *)nk_advance_bytes_(result, (row_tile_start + row) * result_stride);

                svuint32_t za1_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 1, row);
                svuint32_t za2_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 2, row);
                svuint32_t za3_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 3, row);

                svst1_u32(first_b32x, c_row + (column_tile_index + 0) * tile_dim,
                          svsub_u32_x(predicate_all_b32x, depth_u32x, za1_u32x));
                svst1_u32(second_b32x, c_row + (column_tile_index + 1) * tile_dim,
                          svsub_u32_x(predicate_all_b32x, depth_u32x, za2_u32x));
                svst1_u32(third_bound_b32x, c_row + (column_tile_index + 2) * tile_dim,
                          svsub_u32_x(predicate_all_b32x, depth_u32x, za3_u32x));
            }
        }

        // Remainder: 1 column tile at a time using ZA1
        for (; column_tile_index < column_tile_count; column_tile_index++) {
            nk_size_t const col_tile_start = column_tile_index * tile_dim;
            nk_size_t const columns_remaining = (col_tile_start + tile_dim <= vector_count)
                                                    ? tile_dim
                                                    : (vector_count - col_tile_start);
            svbool_t const column_predicate_b32x = svwhilelt_b32_u64(0u, columns_remaining);

            svzero_mask_za(nk_sme_zero_za32_tile_1_k);

            for (nk_size_t d_tile = 0; d_tile < depth_tile_count; d_tile++) {
                nk_size_t const d_start_u32 = d_tile * depth_tile_size;
                nk_size_t const u32s_this_tile = (d_start_u32 + depth_tile_size <= depth_words)
                                                     ? depth_tile_size
                                                     : (depth_words > d_start_u32 ? depth_words - d_start_u32 : 0);
                if (u32s_this_tile == 0) break;

                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(0u, u32s_this_tile);

                // Load A rows into ZA0 horizontally
                svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(d_start_u32 * 4, depth_bytes);
                for (nk_size_t row_in_tile = 0; row_in_tile < rows_clamped; row_in_tile++) {
                    nk_u8_t const *a_row = (nk_u8_t const *)vectors + (row_tile_start + row_in_tile) * stride +
                                           d_start_u32 * 4;
                    svuint8_t row_u8x = svld1_u8(depth_predicate_b8x, a_row);
                    svwrite_hor_za32_u32_m(0, row_in_tile, batch_predicate_b32x, svreinterpret_u32_u8(row_u8x));
                }

                // Save A columns from ZA0 to stack buffer
                for (nk_size_t s = 0; s < u32s_this_tile; s++)
                    svst1_u32(predicate_all_b32x, a_buffer[s],
                              svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, s));

                // Load B column tile into ZA0
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                for (nk_size_t col = 0; col < tile_dim; col++) {
                    nk_size_t const col_abs = col_tile_start + col;
                    if (col_abs < vector_count) {
                        nk_u8_t const *b_row = (nk_u8_t const *)vectors + col_abs * stride + d_start_u32 * 4;
                        svuint8_t col_u8x = svld1_u8(depth_predicate_b8x, b_row);
                        svwrite_hor_za32_u32_m(0, col, batch_predicate_b32x, svreinterpret_u32_u8(col_u8x));
                    }
                }
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_u32x = svld1_u32(predicate_all_b32x, a_buffer[step]);
                    svuint32_t b_u32x = svread_ver_za32_u32_m(svdup_u32(0), column_predicate_b32x, 0, step);
                    svbmopa_za32_u32_m(1, row_predicate_b32x, column_predicate_b32x, a_u32x, b_u32x);
                }
            }

            int const crosses_diagonal = col_tile_start < row_tile_start + tile_dim;
            for (nk_size_t row = 0; row < rows_clamped; row++) {
                svbool_t const store_b32x = crosses_diagonal
                                                ? nk_diagonal_cut_b32x_sme_(column_predicate_b32x, col_tile_start,
                                                                            row_tile_start + row)
                                                : column_predicate_b32x;
                svuint32_t za1_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 1, row);
                svuint32_t hamming_u32x = svsub_u32_x(predicate_all_b32x, depth_u32x, za1_u32x);
                nk_u32_t *c_row = (nk_u32_t *)nk_advance_bytes_(result, (row_tile_start + row) * result_stride);
                svst1_u32(store_b32x, c_row + col_tile_start, hamming_u32x);
            }
        }
    }
}

NUMKONG_API nk_status_t nk_hammings_symmetric_workspace_u1_smebi32(nk_size_t vector_count, nk_size_t depth_bits,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth_bits), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hammings_symmetric_u1_smebi32( //
    nk_u1x8_t const *vectors, nk_size_t vector_count, nk_size_t depth_bits, nk_size_t stride, nk_u32_t *result,
    nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= nk_size_divide_round_up_(depth_bits, 8) * sizeof(*vectors));
    nk_start_sme_streaming_();
    nk_hammings_symmetric_u1_smebi32_streaming_(vectors, vector_count, depth_bits, stride, result, result_stride,
                                                rows_begin, rows_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

#pragma endregion Hamming Distance

/*
 *  Jaccard distance via BMOPA matching counts and algebraic normalization, where BMOPA gives the
 *  matching count and the rest follows:
 *
 *  @verbatim
 *  matching     = popcount(XNOR(a,b))
 *  hamming      = depth_bits - matching
 *  intersection = (norm_a + norm_b - hamming) / 2 = (norm_a + norm_b - depth_bits + matching) / 2
 *  union        = (norm_a + norm_b + hamming) / 2 = sum_norms - intersection
 *  jaccard      = 1 - intersection / union, or 1.0 when union == 0
 *  @endverbatim
 *
 *  The inner BMOPA loop is identical to Hamming, and only the extraction phase differs. The packed
 *  format shares the Hamming tile layout for the B operand, plus per-row norms.
 */

#pragma region Jaccard Distance

/**
 *  @brief SME Jaccard kernel using BMOPA for matching-bit counts.
 *
 *  Mirrors @c nk_hammings_packed_u1_smebi32_streaming_ exactly in structure, but derives the
 *  intersection and union algebraically from the matching counts BMOPA produces:
 *
 *  @verbatim
 *  matching     = popcount(XNOR(a,b))
 *  hamming      = depth_bits - matching
 *  intersection = (norm_a + norm_b - hamming) / 2
 *  union        = (norm_a + norm_b + hamming) / 2
 *  jaccard      = 1 - intersection / union, or 1.0 when union == 0
 *  @endverbatim
 */
__arm_new("za") NUMKONG_OUTLINED void nk_jaccards_packed_u1_smebi32_streaming_( //
    nk_u1x8_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t row_count_a, nk_size_t row_count_b,
    nk_size_t depth_bits, nk_size_t a_stride, nk_size_t c_stride) NUMKONG_STREAMING_ {

    nk_dots_smebi32_packed_header_t const *header = (nk_dots_smebi32_packed_header_t const *)b_packed;
    nk_size_t const row_tile_count_b = header->row_tile_count;
    nk_size_t const depth_tile_count = header->depth_tile_count;

    nk_size_t const tile_dim = svcntw();        // 16 for 512-bit SVL
    nk_size_t const depth_tile_size = svcntw(); // 16 u32 per depth tile
    nk_size_t const tile_elements = tile_dim * depth_tile_size;
    // BMOPA processes binary data in 32-bit words: each svbmopa_za32_u32_m step
    // handles one u32 (32 bits) across all row × column pairs simultaneously.
    nk_size_t const depth_words = nk_size_divide_round_up_(depth_bits, 32);
    nk_size_t const depth_bytes = depth_bits / NUMKONG_BITS_PER_BYTE;

    nk_u32_t const *b_tiles = (nk_u32_t const *)nk_advance_bytes_const_(b_packed,
                                                                        sizeof(nk_dots_smebi32_packed_header_t));
    nk_u32_t const *b_norms = header->norms_offset
                                  ? (nk_u32_t const *)nk_advance_bytes_const_(b_packed, header->norms_offset)
                                  : (nk_u32_t const *)0;

    svbool_t const predicate_all_b32x = svptrue_b32();
    svfloat32_t const depth_f32x = svdup_f32((nk_f32_t)(depth_words * 32));
    svfloat32_t const half_f32x = svdup_f32(0.5f);
    svfloat32_t const one_f32x = svdup_f32(1.0f);
    svfloat32_t const zero_f32x = svdup_f32(0.0f);
    nk_size_t const row_tile_count_a = nk_size_divide_round_up_(row_count_a, tile_dim);

    for (nk_size_t row_tile_a = 0; row_tile_a < row_tile_count_a; row_tile_a++) {
        nk_size_t const row_start_a = row_tile_a * tile_dim;
        nk_size_t const rows_a_remaining = (row_start_a + tile_dim <= row_count_a) ? tile_dim
                                                                                   : (row_count_a - row_start_a);
        svbool_t const row_predicate_b32x = svwhilelt_b32_u64(0u, rows_a_remaining);

        // Compute A tile norms using streaming SVE popcount
        nk_align_(64) nk_f32_t a_tile_norms[nk_sme_max_tile_k];
        for (nk_size_t r = 0; r < rows_a_remaining; r++) {
            nk_u1x8_t const *a_row = (nk_u1x8_t const *)nk_advance_bytes_const_(a, (row_start_a + r) * a_stride);
            a_tile_norms[r] = (nk_f32_t)nk_dots_reduce_sum_u1_smebi32_streaming_(a_row, depth_bytes);
        }

        // Fast path: 3 B column tiles using ZA1-ZA3 (ZA0.S = staging)
        nk_size_t row_tile_b = 0;
        for (; row_tile_b + 3 <= row_tile_count_b; row_tile_b += 3) {
            svzero_mask_za(nk_sme_zero_za32_tiles_123_k);

            for (nk_size_t d_tile = 0; d_tile < depth_tile_count; d_tile++) {
                nk_size_t const d_start_u32 = d_tile * depth_tile_size;
                nk_size_t const u32s_this_tile = (d_start_u32 + depth_tile_size <= depth_words)
                                                     ? depth_tile_size
                                                     : (depth_words > d_start_u32 ? depth_words - d_start_u32 : 0);
                if (u32s_this_tile == 0) break;

                svzero_mask_za(nk_sme_zero_za32_tile_0_k);

                svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(0u, u32s_this_tile);

                svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(d_start_u32 * 4, depth_bytes);

                // Load A rows into ZA0.S, byte-predicated to zero garbage bits
                for (nk_size_t row_in_tile = 0; row_in_tile < rows_a_remaining; row_in_tile++) {
                    nk_u8_t const *a_row = (nk_u8_t const *)a + (row_start_a + row_in_tile) * a_stride +
                                           d_start_u32 * 4;
                    svuint8_t row_u8x = svld1_u8(depth_predicate_b8x, a_row);
                    svwrite_hor_za32_u32_m(0, row_in_tile, batch_predicate_b32x, svreinterpret_u32_u8(row_u8x));
                }

                // B tile pointers for 3 column tiles
                nk_u32_t const *b_tile0 = b_tiles + ((row_tile_b + 0) * depth_tile_count + d_tile) * tile_elements;
                nk_u32_t const *b_tile1 = b_tiles + ((row_tile_b + 1) * depth_tile_count + d_tile) * tile_elements;
                nk_u32_t const *b_tile2 = b_tiles + ((row_tile_b + 2) * depth_tile_count + d_tile) * tile_elements;

                // Vertical read + BMOPA for each depth step
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_column_u32x = svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, step);

                    svbmopa_za32_u32_m(1, row_predicate_b32x, predicate_all_b32x, a_column_u32x,
                                       svld1_u32(predicate_all_b32x, b_tile0 + step * tile_dim));
                    svbmopa_za32_u32_m(2, row_predicate_b32x, predicate_all_b32x, a_column_u32x,
                                       svld1_u32(predicate_all_b32x, b_tile1 + step * tile_dim));
                    svbmopa_za32_u32_m(3, row_predicate_b32x, predicate_all_b32x, a_column_u32x,
                                       svld1_u32(predicate_all_b32x, b_tile2 + step * tile_dim));
                }
            }

            // Extract from ZA1-3: Jaccard normalization via streaming SVE
            // Hoist B norms outside row loop (same for all A rows in this tile-pair)
            svbool_t const third_bound_b32x = svwhilelt_b32_u64((row_tile_b + 2) * tile_dim, row_count_b);
            svfloat32_t b_norms_0_f32x = svcvt_f32_u32_x(
                predicate_all_b32x, svld1_u32(predicate_all_b32x, b_norms + (row_tile_b + 0) * tile_dim));
            svfloat32_t b_norms_1_f32x = svcvt_f32_u32_x(
                predicate_all_b32x, svld1_u32(predicate_all_b32x, b_norms + (row_tile_b + 1) * tile_dim));
            svfloat32_t b_norms_2_f32x = svcvt_f32_u32_x(
                predicate_all_b32x, svld1_u32(third_bound_b32x, b_norms + (row_tile_b + 2) * tile_dim));

            for (nk_size_t row = 0; row < rows_a_remaining; row++) {
                nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c, (row_start_a + row) * c_stride);
                svfloat32_t norm_a_f32x = svdup_f32(a_tile_norms[row]);

                // ZA1
                {
                    svuint32_t za1_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 1, row);
                    svfloat32_t matching_f32x = svcvt_f32_u32_x(predicate_all_b32x, za1_u32x);
                    svfloat32_t sum_norms_f32x = svadd_f32_x(predicate_all_b32x, norm_a_f32x, b_norms_0_f32x);
                    svfloat32_t intersection_f32x = svmul_f32_x(
                        predicate_all_b32x,
                        svadd_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, sum_norms_f32x, depth_f32x),
                                    matching_f32x),
                        half_f32x);
                    svfloat32_t union_val_f32x = svsub_f32_x(predicate_all_b32x, sum_norms_f32x, intersection_f32x);
                    svbool_t nonzero_b32x = svcmpne_f32(predicate_all_b32x, union_val_f32x, zero_f32x);
                    svfloat32_t ratio_f32x = svdiv_f32_x(predicate_all_b32x, intersection_f32x, union_val_f32x);
                    svfloat32_t jaccard_f32x = svsel_f32(
                        nonzero_b32x, svsub_f32_x(predicate_all_b32x, one_f32x, ratio_f32x), zero_f32x);
                    svst1_f32(predicate_all_b32x, c_row + (row_tile_b + 0) * tile_dim, jaccard_f32x);
                }
                // ZA2
                {
                    svuint32_t za2_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 2, row);
                    svfloat32_t matching_f32x = svcvt_f32_u32_x(predicate_all_b32x, za2_u32x);
                    svfloat32_t sum_norms_f32x = svadd_f32_x(predicate_all_b32x, norm_a_f32x, b_norms_1_f32x);
                    svfloat32_t intersection_f32x = svmul_f32_x(
                        predicate_all_b32x,
                        svadd_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, sum_norms_f32x, depth_f32x),
                                    matching_f32x),
                        half_f32x);
                    svfloat32_t union_val_f32x = svsub_f32_x(predicate_all_b32x, sum_norms_f32x, intersection_f32x);
                    svbool_t nonzero_b32x = svcmpne_f32(predicate_all_b32x, union_val_f32x, zero_f32x);
                    svfloat32_t ratio_f32x = svdiv_f32_x(predicate_all_b32x, intersection_f32x, union_val_f32x);
                    svfloat32_t jaccard_f32x = svsel_f32(
                        nonzero_b32x, svsub_f32_x(predicate_all_b32x, one_f32x, ratio_f32x), zero_f32x);
                    svst1_f32(predicate_all_b32x, c_row + (row_tile_b + 1) * tile_dim, jaccard_f32x);
                }
                // ZA3
                {
                    svuint32_t za3_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 3, row);
                    svfloat32_t matching_f32x = svcvt_f32_u32_x(predicate_all_b32x, za3_u32x);
                    svfloat32_t sum_norms_f32x = svadd_f32_x(predicate_all_b32x, norm_a_f32x, b_norms_2_f32x);
                    svfloat32_t intersection_f32x = svmul_f32_x(
                        predicate_all_b32x,
                        svadd_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, sum_norms_f32x, depth_f32x),
                                    matching_f32x),
                        half_f32x);
                    svfloat32_t union_val_f32x = svsub_f32_x(predicate_all_b32x, sum_norms_f32x, intersection_f32x);
                    svbool_t nonzero_b32x = svcmpne_f32(predicate_all_b32x, union_val_f32x, zero_f32x);
                    svfloat32_t ratio_f32x = svdiv_f32_x(predicate_all_b32x, intersection_f32x, union_val_f32x);
                    svfloat32_t jaccard_f32x = svsel_f32(
                        nonzero_b32x, svsub_f32_x(predicate_all_b32x, one_f32x, ratio_f32x), zero_f32x);
                    svst1_f32(third_bound_b32x, c_row + (row_tile_b + 2) * tile_dim, jaccard_f32x);
                }
            }
        }

        // Remainder: 1 B column tile at a time using ZA1
        for (; row_tile_b < row_tile_count_b; row_tile_b++) {
            nk_size_t const row_start_b = row_tile_b * tile_dim;
            nk_size_t const rows_b_remaining = (row_start_b + tile_dim <= row_count_b) ? tile_dim
                                                                                       : (row_count_b - row_start_b);
            svbool_t const column_predicate_b32x = svwhilelt_b32_u64(0u, rows_b_remaining);

            svzero_mask_za(nk_sme_zero_za32_tile_1_k);

            for (nk_size_t d_tile = 0; d_tile < depth_tile_count; d_tile++) {
                nk_size_t const d_start_u32 = d_tile * depth_tile_size;
                nk_size_t const u32s_this_tile = (d_start_u32 + depth_tile_size <= depth_words)
                                                     ? depth_tile_size
                                                     : (depth_words > d_start_u32 ? depth_words - d_start_u32 : 0);
                if (u32s_this_tile == 0) break;

                svzero_mask_za(nk_sme_zero_za32_tile_0_k);

                svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(0u, u32s_this_tile);

                // Load A rows into ZA0.S horizontally
                svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(d_start_u32 * 4, depth_bytes);
                for (nk_size_t row_in_tile = 0; row_in_tile < rows_a_remaining; row_in_tile++) {
                    nk_u8_t const *a_row = (nk_u8_t const *)a + (row_start_a + row_in_tile) * a_stride +
                                           d_start_u32 * 4;
                    svuint8_t row_u8x = svld1_u8(depth_predicate_b8x, a_row);
                    svwrite_hor_za32_u32_m(0, row_in_tile, batch_predicate_b32x, svreinterpret_u32_u8(row_u8x));
                }

                nk_u32_t const *b_tile = b_tiles + (row_tile_b * depth_tile_count + d_tile) * tile_elements;

                // Vertical read + BMOPA
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_column_u32x = svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, step);
                    svuint32_t b_u32x = svld1_u32(predicate_all_b32x, b_tile + step * tile_dim);
                    svbmopa_za32_u32_m(1, row_predicate_b32x, column_predicate_b32x, a_column_u32x, b_u32x);
                }
            }

            // Extract from ZA1: Jaccard normalization
            svfloat32_t b_norms_f32x = svcvt_f32_u32_x(predicate_all_b32x,
                                                       svld1_u32(column_predicate_b32x, b_norms + row_start_b));
            for (nk_size_t row = 0; row < rows_a_remaining; row++) {
                svuint32_t za1_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 1, row);
                svfloat32_t matching_f32x = svcvt_f32_u32_x(predicate_all_b32x, za1_u32x);
                svfloat32_t norm_a_f32x = svdup_f32(a_tile_norms[row]);
                svfloat32_t sum_norms_f32x = svadd_f32_x(predicate_all_b32x, norm_a_f32x, b_norms_f32x);
                svfloat32_t intersection_f32x = svmul_f32_x(
                    predicate_all_b32x,
                    svadd_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, sum_norms_f32x, depth_f32x),
                                matching_f32x),
                    half_f32x);
                svfloat32_t union_val_f32x = svsub_f32_x(predicate_all_b32x, sum_norms_f32x, intersection_f32x);
                svbool_t nonzero_b32x = svcmpne_f32(predicate_all_b32x, union_val_f32x, zero_f32x);
                svfloat32_t ratio_f32x = svdiv_f32_x(predicate_all_b32x, intersection_f32x, union_val_f32x);
                svfloat32_t jaccard_f32x = svsel_f32(nonzero_b32x,
                                                     svsub_f32_x(predicate_all_b32x, one_f32x, ratio_f32x), zero_f32x);
                nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c, (row_start_a + row) * c_stride);
                svst1_f32(column_predicate_b32x, c_row + row_start_b, jaccard_f32x);
            }
        }
    }
}

NUMKONG_API nk_status_t nk_jaccards_packed_workspace_u1_smebi32(nk_size_t rows, nk_size_t columns, nk_size_t depth_bits,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth_bits), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jaccards_packed_u1_smebi32( //
    nk_u1x8_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t row_count_a, nk_size_t row_count_b,
    nk_size_t depth_bits, nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_smebi32_packed_header_t const *header = (nk_dots_smebi32_packed_header_t const *)b_packed;
    if (header->capability != nk_cap_smebi32_k) return nk_pack_mismatch_k;
    if (header->rows != row_count_b || header->depth_bits != depth_bits) return nk_unexpected_dimensions_k;
    nk_start_sme_streaming_();
    nk_jaccards_packed_u1_smebi32_streaming_(a, b_packed, c, row_count_a, row_count_b, depth_bits, a_stride, c_stride);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

/** Symmetric Jaccard kernel using ZA0 time-sharing and a 3-tile fast path. Fills the upper triangle
 *  only, where column_tile ≥ row_tile, so the caller sees result[i][j] for j ≥ i. Norms are
 *  computed on the fly using streaming SVE popcount. */
__arm_new("za") NUMKONG_OUTLINED void nk_jaccards_symmetric_u1_smebi32_streaming_( //
    nk_u1x8_t const *vectors, nk_size_t vector_count, nk_size_t depth_bits, nk_size_t stride, nk_f32_t *result,
    nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dim = svcntw();        // 16 for 512-bit SVL
    nk_size_t const depth_tile_size = svcntw(); // 16 u32 per depth tile
    // BMOPA processes binary data in 32-bit words: each svbmopa_za32_u32_m step
    // handles one u32 (32 bits) across all row × column pairs simultaneously.
    nk_size_t const depth_words = nk_size_divide_round_up_(depth_bits, 32);
    nk_size_t const depth_tile_count = nk_size_divide_round_up_(depth_words, depth_tile_size);
    nk_size_t const depth_bytes = depth_bits / NUMKONG_BITS_PER_BYTE;

    svbool_t const predicate_all_b32x = svptrue_b32();
    svfloat32_t const depth_f32x = svdup_f32((nk_f32_t)(depth_words * 32));
    svfloat32_t const half_f32x = svdup_f32(0.5f);
    svfloat32_t const one_f32x = svdup_f32(1.0f);
    svfloat32_t const zero_f32x = svdup_f32(0.0f);

    nk_align_(64) nk_u32_t a_buffer[nk_sme_max_tile_k][nk_sme_max_tile_k]; // Stack buffer for A column save

    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const column_tile_count = nk_size_divide_round_up_(vector_count, tile_dim);

    for (nk_size_t row_tile_start = rows_begin; row_tile_start < rows_end && row_tile_start < vector_count;
         row_tile_start += tile_dim) {
        nk_size_t const rows_left = rows_end - row_tile_start;
        nk_size_t const rows_remaining = rows_left < tile_dim ? rows_left : tile_dim;
        nk_size_t const rows_clamped = (row_tile_start + rows_remaining <= vector_count)
                                           ? rows_remaining
                                           : (vector_count - row_tile_start);
        svbool_t const row_predicate_b32x = svwhilelt_b32_u64(0u, rows_clamped);

        // Compute A tile norms
        nk_align_(64) nk_f32_t a_tile_norms[nk_sme_max_tile_k];
        for (nk_size_t r = 0; r < rows_clamped; r++) {
            nk_u1x8_t const *a_row = (nk_u1x8_t const *)nk_advance_bytes_const_(vectors, (row_tile_start + r) * stride);
            a_tile_norms[r] = (nk_f32_t)nk_dots_reduce_sum_u1_smebi32_streaming_(a_row, depth_bytes);
        }
        // A store, not a loop: Apple Clang lowers loops to `__sme_memset`, absent before macOS 15
        svst1_f32(svnot_b_z(svptrue_b32(), row_predicate_b32x), a_tile_norms, zero_f32x);

        // Upper triangle: start from this row tile's column
        nk_size_t column_tile_index = row_tile_start / tile_dim;

        // Fast path: 3 column tiles using ZA1-ZA3 (ZA0 = staging)
        for (; column_tile_index + 3 <= column_tile_count; column_tile_index += 3) {
            svzero_mask_za(nk_sme_zero_za32_tiles_123_k);

            for (nk_size_t d_tile = 0; d_tile < depth_tile_count; d_tile++) {
                nk_size_t const d_start_u32 = d_tile * depth_tile_size;
                nk_size_t const u32s_this_tile = (d_start_u32 + depth_tile_size <= depth_words)
                                                     ? depth_tile_size
                                                     : (depth_words > d_start_u32 ? depth_words - d_start_u32 : 0);
                if (u32s_this_tile == 0) break;

                // Load A rows into ZA0 horizontally
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(0u, u32s_this_tile);

                svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(d_start_u32 * 4, depth_bytes);
                for (nk_size_t row_in_tile = 0; row_in_tile < rows_clamped; row_in_tile++) {
                    nk_u8_t const *a_row = (nk_u8_t const *)vectors + (row_tile_start + row_in_tile) * stride +
                                           d_start_u32 * 4;
                    svuint8_t row_u8x = svld1_u8(depth_predicate_b8x, a_row);
                    svwrite_hor_za32_u32_m(0, row_in_tile, batch_predicate_b32x, svreinterpret_u32_u8(row_u8x));
                }

                // Save A columns from ZA0 to stack buffer
                for (nk_size_t s = 0; s < u32s_this_tile; s++)
                    svst1_u32(predicate_all_b32x, a_buffer[s],
                              svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, s));

                // B column tile 0
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                for (nk_size_t col = 0; col < tile_dim; col++) {
                    nk_size_t const col_abs = (column_tile_index + 0) * tile_dim + col;
                    if (col_abs < vector_count) {
                        nk_u8_t const *b_row = (nk_u8_t const *)vectors + col_abs * stride + d_start_u32 * 4;
                        svuint8_t col_u8x = svld1_u8(depth_predicate_b8x, b_row);
                        svwrite_hor_za32_u32_m(0, col, batch_predicate_b32x, svreinterpret_u32_u8(col_u8x));
                    }
                }
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_u32x = svld1_u32(predicate_all_b32x, a_buffer[step]);
                    svuint32_t b_u32x = svread_ver_za32_u32_m(svdup_u32(0), predicate_all_b32x, 0, step);
                    svbmopa_za32_u32_m(1, row_predicate_b32x, predicate_all_b32x, a_u32x, b_u32x);
                }

                // B column tile 1
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                for (nk_size_t col = 0; col < tile_dim; col++) {
                    nk_size_t const col_abs = (column_tile_index + 1) * tile_dim + col;
                    if (col_abs < vector_count) {
                        nk_u8_t const *b_row = (nk_u8_t const *)vectors + col_abs * stride + d_start_u32 * 4;
                        svuint8_t col_u8x = svld1_u8(depth_predicate_b8x, b_row);
                        svwrite_hor_za32_u32_m(0, col, batch_predicate_b32x, svreinterpret_u32_u8(col_u8x));
                    }
                }
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_u32x = svld1_u32(predicate_all_b32x, a_buffer[step]);
                    svuint32_t b_u32x = svread_ver_za32_u32_m(svdup_u32(0), predicate_all_b32x, 0, step);
                    svbmopa_za32_u32_m(2, row_predicate_b32x, predicate_all_b32x, a_u32x, b_u32x);
                }

                // B column tile 2
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                for (nk_size_t col = 0; col < tile_dim; col++) {
                    nk_size_t const col_abs = (column_tile_index + 2) * tile_dim + col;
                    if (col_abs < vector_count) {
                        nk_u8_t const *b_row = (nk_u8_t const *)vectors + col_abs * stride + d_start_u32 * 4;
                        svuint8_t col_u8x = svld1_u8(depth_predicate_b8x, b_row);
                        svwrite_hor_za32_u32_m(0, col, batch_predicate_b32x, svreinterpret_u32_u8(col_u8x));
                    }
                }
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_u32x = svld1_u32(predicate_all_b32x, a_buffer[step]);
                    svuint32_t b_u32x = svread_ver_za32_u32_m(svdup_u32(0), predicate_all_b32x, 0, step);
                    svbmopa_za32_u32_m(3, row_predicate_b32x, predicate_all_b32x, a_u32x, b_u32x);
                }
            }

            // Compute B tile norms for 3 column tiles
            nk_align_(64) nk_u32_t b_tile_norms_0[nk_sme_max_tile_k];
            nk_align_(64) nk_u32_t b_tile_norms_1[nk_sme_max_tile_k];
            nk_align_(64) nk_u32_t b_tile_norms_2[nk_sme_max_tile_k];
            for (nk_size_t col = 0; col < tile_dim; col++) {
                nk_size_t const col_abs_0 = (column_tile_index + 0) * tile_dim + col;
                nk_size_t const col_abs_1 = (column_tile_index + 1) * tile_dim + col;
                nk_size_t const col_abs_2 = (column_tile_index + 2) * tile_dim + col;
                b_tile_norms_0[col] = (col_abs_0 < vector_count)
                                          ? nk_dots_reduce_sum_u1_smebi32_streaming_(
                                                (nk_u1x8_t const *)nk_advance_bytes_const_(vectors, col_abs_0 * stride),
                                                depth_bytes)
                                          : 0;
                b_tile_norms_1[col] = (col_abs_1 < vector_count)
                                          ? nk_dots_reduce_sum_u1_smebi32_streaming_(
                                                (nk_u1x8_t const *)nk_advance_bytes_const_(vectors, col_abs_1 * stride),
                                                depth_bytes)
                                          : 0;
                b_tile_norms_2[col] = (col_abs_2 < vector_count)
                                          ? nk_dots_reduce_sum_u1_smebi32_streaming_(
                                                (nk_u1x8_t const *)nk_advance_bytes_const_(vectors, col_abs_2 * stride),
                                                depth_bytes)
                                          : 0;
            }

            // Extract ZA1-3: Jaccard normalization
            svfloat32_t b_norms_0_f32x = svcvt_f32_u32_x(predicate_all_b32x,
                                                         svld1_u32(predicate_all_b32x, b_tile_norms_0));
            svfloat32_t b_norms_1_f32x = svcvt_f32_u32_x(predicate_all_b32x,
                                                         svld1_u32(predicate_all_b32x, b_tile_norms_1));
            svfloat32_t b_norms_2_f32x = svcvt_f32_u32_x(predicate_all_b32x,
                                                         svld1_u32(predicate_all_b32x, b_tile_norms_2));

            nk_size_t const first_column_start = (column_tile_index + 0) * tile_dim;
            nk_size_t const second_column_start = (column_tile_index + 1) * tile_dim;
            svbool_t const first_bound_b32x = svwhilelt_b32_u64(first_column_start, vector_count);
            svbool_t const second_bound_b32x = svwhilelt_b32_u64(second_column_start, vector_count);
            svbool_t const third_bound_b32x = svwhilelt_b32_u64((column_tile_index + 2) * tile_dim, vector_count);
            int const first_crosses_diagonal = first_column_start < row_tile_start + tile_dim;
            int const second_crosses_diagonal = second_column_start < row_tile_start + tile_dim;
            for (nk_size_t row = 0; row < rows_clamped; row++) {
                svbool_t const first_b32x = first_crosses_diagonal
                                                ? nk_diagonal_cut_b32x_sme_(first_bound_b32x, first_column_start,
                                                                            row_tile_start + row)
                                                : first_bound_b32x;
                svbool_t const second_b32x = second_crosses_diagonal
                                                 ? nk_diagonal_cut_b32x_sme_(second_bound_b32x, second_column_start,
                                                                             row_tile_start + row)
                                                 : second_bound_b32x;
                nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(result, (row_tile_start + row) * result_stride);
                svfloat32_t norm_a_f32x = svdup_f32(a_tile_norms[row]);

                // ZA1
                {
                    svuint32_t za1_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 1, row);
                    svfloat32_t matching_f32x = svcvt_f32_u32_x(predicate_all_b32x, za1_u32x);
                    svfloat32_t sum_norms_f32x = svadd_f32_x(predicate_all_b32x, norm_a_f32x, b_norms_0_f32x);
                    svfloat32_t intersection_f32x = svmul_f32_x(
                        predicate_all_b32x,
                        svadd_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, sum_norms_f32x, depth_f32x),
                                    matching_f32x),
                        half_f32x);
                    svfloat32_t union_val_f32x = svsub_f32_x(predicate_all_b32x, sum_norms_f32x, intersection_f32x);
                    svbool_t nonzero_b32x = svcmpne_f32(predicate_all_b32x, union_val_f32x, zero_f32x);
                    svfloat32_t ratio_f32x = svdiv_f32_x(predicate_all_b32x, intersection_f32x, union_val_f32x);
                    svfloat32_t jaccard_f32x = svsel_f32(
                        nonzero_b32x, svsub_f32_x(predicate_all_b32x, one_f32x, ratio_f32x), zero_f32x);
                    svst1_f32(first_b32x, c_row + (column_tile_index + 0) * tile_dim, jaccard_f32x);
                }
                // ZA2
                {
                    svuint32_t za2_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 2, row);
                    svfloat32_t matching_f32x = svcvt_f32_u32_x(predicate_all_b32x, za2_u32x);
                    svfloat32_t sum_norms_f32x = svadd_f32_x(predicate_all_b32x, norm_a_f32x, b_norms_1_f32x);
                    svfloat32_t intersection_f32x = svmul_f32_x(
                        predicate_all_b32x,
                        svadd_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, sum_norms_f32x, depth_f32x),
                                    matching_f32x),
                        half_f32x);
                    svfloat32_t union_val_f32x = svsub_f32_x(predicate_all_b32x, sum_norms_f32x, intersection_f32x);
                    svbool_t nonzero_b32x = svcmpne_f32(predicate_all_b32x, union_val_f32x, zero_f32x);
                    svfloat32_t ratio_f32x = svdiv_f32_x(predicate_all_b32x, intersection_f32x, union_val_f32x);
                    svfloat32_t jaccard_f32x = svsel_f32(
                        nonzero_b32x, svsub_f32_x(predicate_all_b32x, one_f32x, ratio_f32x), zero_f32x);
                    svst1_f32(second_b32x, c_row + (column_tile_index + 1) * tile_dim, jaccard_f32x);
                }
                // ZA3
                {
                    svuint32_t za3_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 3, row);
                    svfloat32_t matching_f32x = svcvt_f32_u32_x(predicate_all_b32x, za3_u32x);
                    svfloat32_t sum_norms_f32x = svadd_f32_x(predicate_all_b32x, norm_a_f32x, b_norms_2_f32x);
                    svfloat32_t intersection_f32x = svmul_f32_x(
                        predicate_all_b32x,
                        svadd_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, sum_norms_f32x, depth_f32x),
                                    matching_f32x),
                        half_f32x);
                    svfloat32_t union_val_f32x = svsub_f32_x(predicate_all_b32x, sum_norms_f32x, intersection_f32x);
                    svbool_t nonzero_b32x = svcmpne_f32(predicate_all_b32x, union_val_f32x, zero_f32x);
                    svfloat32_t ratio_f32x = svdiv_f32_x(predicate_all_b32x, intersection_f32x, union_val_f32x);
                    svfloat32_t jaccard_f32x = svsel_f32(
                        nonzero_b32x, svsub_f32_x(predicate_all_b32x, one_f32x, ratio_f32x), zero_f32x);
                    svst1_f32(third_bound_b32x, c_row + (column_tile_index + 2) * tile_dim, jaccard_f32x);
                }
            }
        }

        // Remainder: 1 column tile at a time using ZA1
        for (; column_tile_index < column_tile_count; column_tile_index++) {
            nk_size_t const col_tile_start = column_tile_index * tile_dim;
            nk_size_t const columns_remaining = (col_tile_start + tile_dim <= vector_count)
                                                    ? tile_dim
                                                    : (vector_count - col_tile_start);
            svbool_t const column_predicate_b32x = svwhilelt_b32_u64(0u, columns_remaining);

            svzero_mask_za(nk_sme_zero_za32_tile_1_k);

            for (nk_size_t d_tile = 0; d_tile < depth_tile_count; d_tile++) {
                nk_size_t const d_start_u32 = d_tile * depth_tile_size;
                nk_size_t const u32s_this_tile = (d_start_u32 + depth_tile_size <= depth_words)
                                                     ? depth_tile_size
                                                     : (depth_words > d_start_u32 ? depth_words - d_start_u32 : 0);
                if (u32s_this_tile == 0) break;

                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(0u, u32s_this_tile);

                // Load A rows into ZA0 horizontally
                svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(d_start_u32 * 4, depth_bytes);
                for (nk_size_t row_in_tile = 0; row_in_tile < rows_clamped; row_in_tile++) {
                    nk_u8_t const *a_row = (nk_u8_t const *)vectors + (row_tile_start + row_in_tile) * stride +
                                           d_start_u32 * 4;
                    svuint8_t row_u8x = svld1_u8(depth_predicate_b8x, a_row);
                    svwrite_hor_za32_u32_m(0, row_in_tile, batch_predicate_b32x, svreinterpret_u32_u8(row_u8x));
                }

                // Save A columns from ZA0 to stack buffer
                for (nk_size_t s = 0; s < u32s_this_tile; s++)
                    svst1_u32(predicate_all_b32x, a_buffer[s],
                              svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, s));

                // Load B column tile into ZA0
                svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                for (nk_size_t col = 0; col < tile_dim; col++) {
                    nk_size_t const col_abs = col_tile_start + col;
                    if (col_abs < vector_count) {
                        nk_u8_t const *b_row = (nk_u8_t const *)vectors + col_abs * stride + d_start_u32 * 4;
                        svuint8_t col_u8x = svld1_u8(depth_predicate_b8x, b_row);
                        svwrite_hor_za32_u32_m(0, col, batch_predicate_b32x, svreinterpret_u32_u8(col_u8x));
                    }
                }
                for (nk_size_t step = 0; step < u32s_this_tile; step++) {
                    svuint32_t a_u32x = svld1_u32(predicate_all_b32x, a_buffer[step]);
                    svuint32_t b_u32x = svread_ver_za32_u32_m(svdup_u32(0), column_predicate_b32x, 0, step);
                    svbmopa_za32_u32_m(1, row_predicate_b32x, column_predicate_b32x, a_u32x, b_u32x);
                }
            }

            // Compute B tile norms for remainder tile
            nk_align_(64) nk_u32_t b_tile_norms[nk_sme_max_tile_k];
            for (nk_size_t col = 0; col < tile_dim; col++) {
                nk_size_t const col_abs = col_tile_start + col;
                b_tile_norms[col] = (col_abs < vector_count)
                                        ? nk_dots_reduce_sum_u1_smebi32_streaming_(
                                              (nk_u1x8_t const *)nk_advance_bytes_const_(vectors, col_abs * stride),
                                              depth_bytes)
                                        : 0;
            }

            svfloat32_t b_norms_f32x = svcvt_f32_u32_x(predicate_all_b32x, svld1_u32(predicate_all_b32x, b_tile_norms));
            int const crosses_diagonal = col_tile_start < row_tile_start + tile_dim;
            for (nk_size_t row = 0; row < rows_clamped; row++) {
                svbool_t const store_b32x = crosses_diagonal
                                                ? nk_diagonal_cut_b32x_sme_(column_predicate_b32x, col_tile_start,
                                                                            row_tile_start + row)
                                                : column_predicate_b32x;
                svuint32_t za1_u32x = svread_hor_za32_u32_m(svdup_u32(0), predicate_all_b32x, 1, row);
                svfloat32_t matching_f32x = svcvt_f32_u32_x(predicate_all_b32x, za1_u32x);
                svfloat32_t norm_a_f32x = svdup_f32(a_tile_norms[row]);
                svfloat32_t sum_norms_f32x = svadd_f32_x(predicate_all_b32x, norm_a_f32x, b_norms_f32x);
                svfloat32_t intersection_f32x = svmul_f32_x(
                    predicate_all_b32x,
                    svadd_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, sum_norms_f32x, depth_f32x),
                                matching_f32x),
                    half_f32x);
                svfloat32_t union_val_f32x = svsub_f32_x(predicate_all_b32x, sum_norms_f32x, intersection_f32x);
                svbool_t nonzero_b32x = svcmpne_f32(predicate_all_b32x, union_val_f32x, zero_f32x);
                svfloat32_t ratio_f32x = svdiv_f32_x(predicate_all_b32x, intersection_f32x, union_val_f32x);
                svfloat32_t jaccard_f32x = svsel_f32(nonzero_b32x,
                                                     svsub_f32_x(predicate_all_b32x, one_f32x, ratio_f32x), zero_f32x);
                nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(result, (row_tile_start + row) * result_stride);
                svst1_f32(store_b32x, c_row + col_tile_start, jaccard_f32x);
            }
        }
    }
}

NUMKONG_API nk_status_t nk_jaccards_symmetric_workspace_u1_smebi32(nk_size_t vector_count, nk_size_t depth_bits,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth_bits), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jaccards_symmetric_u1_smebi32( //
    nk_u1x8_t const *vectors, nk_size_t vector_count, nk_size_t depth_bits, nk_size_t stride, nk_f32_t *result,
    nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= nk_size_divide_round_up_(depth_bits, 8) * sizeof(*vectors));
    nk_start_sme_streaming_();
    nk_jaccards_symmetric_u1_smebi32_streaming_(vectors, vector_count, depth_bits, stride, result, result_stride,
                                                rows_begin, rows_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

#pragma endregion Jaccard Distance
#endif // NUMKONG_FAMILY_SETS

#endif // NUMKONG_TARGET_SMEBI32

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_SMEBI32_
#endif // NUMKONG_ARCH_ARM64_

#endif // NUMKONG_SETS_SMEBI32_H
