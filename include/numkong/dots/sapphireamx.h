/**
 *  @file include/numkong/dots/sapphireamx.h
 *  @author Ash Vardanian
 *  @date December 27, 2025
 *  @brief SIMD-accelerated Batched Dot Products for Sapphire Rapids.
 *
 *  @sa c/numkong/dots.h
 *
 *  This file contains tiled matrix-multiplication kernels optimized for Intel AMX instructions,
 *  leveraging the new TMM registers on Intel Sapphire Rapids CPUs. Those are much larger than ZMM:
 *
 *  - BF16 tiles: 16 rows × 32 elements = 512 BF16 values = 1KB per tile
 *  - INT8 tiles: 16 rows × 64 elements = 1024 INT8 values = 1KB per tile
 *
 *  We typically use 4 registers for the 2 × 2 tile output for the matrix C accumulators, leaving 4
 *  other registers for parts of A and B matrices:
 *
 *  - TMM0, TMM1: A matrix tiles (row blocks i and i+16)
 *  - TMM2, TMM3: B matrix tiles (column blocks j and j+16)
 *  - TMM4-7: C accumulator tiles (2 × 2 output grid)
 *
 *  In most synthetic benchmarks there seems to be no major difference between aggregating into 1 or
 *  4 output tiles, implying the CPU's ability to internally pipeline the accumulation, so using 2 ×
 *  2 for outputs is more of a memory-bandwidth saving measure.
 *
 *  Lacking High Bandwidth Memory, the performance in GEMM-like BLAS workloads is dominated by
 *  memory bandwidth. Latency hiding is also extremely hard, heavily affecting performance numbers.
 *  For reference, Intel MKL SGEMM for FP32 inputs yields around 250 GigaOPS per core on Intel
 *  Sapphire Rapids, leveraging AVX-512. At the same time, for AMX:
 *
 *  - BF16 peak: ≈ 3 TeraOPS per core in theory, ≈ 500 GigaOPS per core in practice
 *  - INT8 peak: ≈ 6 TeraOPS per core in theory, ≈ 1000 GigaOPS per core in practice
 *
 *  Several optimizations are used across file:
 *
 *  - Pre-pack B matrix once for repeated inference (avoids runtime reordering)
 *  - BF16 rows interleave pairs and INT8 rows quads, so each 32-bit slot feeds one multiply step,
 *    and @c LDTILECFG shrinks the edge tiles instead of masking them
 *  - Morton Z-curve tile ordering improves L2 cache hit rate by 5-25%
 *  - Use streaming stores for large C matrices to avoid cache pollution
 *  - E4M3 and E5M2 have no tile type, so they become BF16 at the pack and A staging through the Ice
 *    Lake @c VPERMI2W lookups, port-5-bound but the simplest route into @c TDPBF16PS
 *
 *  @section amx_instructions Intel AMX Instructions (Sapphire Rapids+)
 *
 *  Tile configuration and data movement:
 *
 *  @verbatim
 *  Intrinsic                   Instruction                     Notes
 *  _tile_loadconfig            LDTILECFG (mem64)               Configure tile palette
 *  _tile_loadd                 TILELOADD (TMM, mem, stride)    Load tile from memory
 *  _tile_stored                TILESTORED (mem, TMM, stride)   Store tile to memory
 *  _tile_zero                  TILEZERO (TMM)                  Zero a tile register
 *  @endverbatim
 *
 *  BF16 matrix multiply (AMX-BF16):
 *
 *  @verbatim
 *  Intrinsic                   Instruction                     Operation
 *  _tile_dpbf16ps              TDPBF16PS (TMM, TMM, TMM)       C += A × B (bf16 → f32)
 *  @endverbatim
 *
 *  INT8 matrix multiply (AMX-INT8):
 *
 *  @verbatim
 *  Intrinsic                   Instruction                     Operation
 *  _tile_dpbssd                TDPBSSD (TMM, TMM, TMM)         C += A × B (i8 × i8 → i32)
 *  _tile_dpbsud                TDPBSUD (TMM, TMM, TMM)         C += A × B (i8 × u8 → i32)
 *  _tile_dpbusd                TDPBUSD (TMM, TMM, TMM)         C += A × B (u8 × i8 → i32)
 *  _tile_dpbuud                TDPBUUD (TMM, TMM, TMM)         C += A × B (u8 × u8 → u32)
 *  @endverbatim
 *
 *  AMX performance characteristics:
 *  - TDPBF16PS: 16 × 16 × 32 = 8192 BF16 MACs per instruction
 *  - TDPBSSD: 16 × 16 × 64 = 16384 INT8 MACs per instruction
 *  - Tile load latency is ~20-30 cycles; software pipelining essential
 *  - PDEP/PEXT used for Morton Z-curve encoding (BMI2): 2-3cy @ p1
 */
#ifndef NUMKONG_DOTS_SAPPHIREAMX_H
#define NUMKONG_DOTS_SAPPHIREAMX_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SAPPHIREAMX_

#include "numkong/cast/icelake.h" // `nk_e3m2x32_to_bf16x32_icelake_`
#include "numkong/dots/serial.h"  // `nk_dots_recompute_mxfp4_serial_`
#include "numkong/dots/skylake.h" // `nk_dots_sumsq_bf16_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(                                                                                            \
    __attribute__((target(                                                                                               \
        "avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx512vbmi,f16c,fma,bmi,bmi2,amx-tile,amx-bf16,amx-int8"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "avx512vbmi", "f16c", "fma", \
                   "bmi", "bmi2", "amx-tile", "amx-bf16", "amx-int8")
#endif

/*  AMX-specific packed buffer header (64-byte aligned).
 *  Different from nk_dots_amx_packed_header_t as AMX uses tile-based layout. */
typedef struct {

    /** Columns, not padded, at offset 0, where every packed shape reader finds them. */
    nk_u32_t columns;

    /** Depth, not padded, at offset 4. */
    nk_u32_t depth;

    /** Full column tiles of 16 rows each. */
    nk_u32_t full_column_tiles;

    /** Depth tiles: 32 columns for BF16, 64 for I8. */
    nk_u32_t full_depth_tiles;

    /** Rows left after the full tiles, 0 to 15. */
    nk_u32_t column_remainder_count;

    /** Byte offset to the edge data region. */
    nk_u32_t column_edge_offset;

    /** Byte offset to the per-column norms, for angular and euclidean. */
    nk_u32_t norms_byte_offset;

    /** The packed operand's tensor scale, 1 when it has none, which every product multiplies in. */
    nk_f32_t tensor_scale;

    /** Zeroed; pads the header to 64 bytes. */
    nk_u32_t reserved[8];
} nk_dots_amx_packed_header_t;

/*  Composable tile structures for AMX operations.
 *  These enable reusable primitives and cross-correlation (A × Aᵀ) use cases. */

/*  BF16 A tile: 16 rows × 32 depth-elements, row-major layout.
 *  Loaded from source matrix, used as left operand in AMX multiply. */
typedef struct {
    nk_align_(64) nk_bf16_t data[16][32];
} nk_dots_a16x32_bf16_sapphireamx_t;

/*  BF16 B tile: 32 depth × 16 columns, pair-interleaved for TDPBF16PS.
 *  Access pattern: data[depth/2][column][depth%2] for logical B[depth, column].
 *  Pre-packed from column-major or transposed source. */
typedef struct {
    nk_align_(64) nk_bf16_t data[16][16][2];
} nk_dots_b32x16_bf16_sapphireamx_t;

/** The BF16 values of packed column @p column: in a full column tile, pair-interleaved B tiles one
 *  after another along the depth, and past the full tiles, a plain row of the edge region. */
NUMKONG_INLINE nk_bf16_strided_t nk_dots_packed_column_bf16_sapphireamx_(void const *b_packed, nk_size_t column) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_size_t const tiled_columns = (nk_size_t)header->full_column_tiles * 16;
    nk_bf16_strided_t column_values = {
        (nk_byte_t const *)b_packed + sizeof(nk_dots_amx_packed_header_t) +
            column / 16 * header->full_depth_tiles * sizeof(nk_dots_b32x16_bf16_sapphireamx_t) +
            column % 16 * 2 * sizeof(nk_bf16_t),
        16 * 2 * sizeof(nk_bf16_t), sizeof(nk_bf16_t)};
    if (column >= tiled_columns)
        column_values.first = (nk_byte_t const *)b_packed + header->column_edge_offset +
                              (column - tiled_columns) * header->depth * sizeof(nk_bf16_t),
        column_values.pair_stride = 2 * sizeof(nk_bf16_t);
    return column_values;
}

/*  BF16 output state: 16 × 16 F32 accumulator tile.
 *  Holds partial sums during depth-dimension accumulation. */
typedef struct {
    nk_align_(64) nk_f32_t data[16][16];
} nk_dots_state_bf16_sapphireamx_t;

/*  INT8 A tile: 16 rows × 64 depth-elements, row-major layout. */
typedef struct {
    nk_align_(64) nk_i8_t data[16][64];
} nk_dots_a16x64_i8_sapphireamx_t;

/*  INT8 B tile: 64 depth × 16 columns, quad-interleaved for TDPBSSD.
 *  Access pattern: data[depth/4][column][depth%4] for logical B[depth, column]. */
typedef struct {
    nk_align_(64) nk_i8_t data[16][16][4];
} nk_dots_b64x16_i8_sapphireamx_t;

/*  INT8 output state: 16 × 16 I32 accumulator tile. */
typedef struct {
    nk_align_(64) nk_i32_t data[16][16];
} nk_dots_state_i8_sapphireamx_t;

/*  BF16 2 × 2 output state: 32 × 32 F32 output (4 accumulator tiles, 4 KB).
 *  Used for GEMM's 2 × 2 output blocking pattern. */
typedef struct {
    nk_dots_state_bf16_sapphireamx_t c[2][2];
} nk_dots_state2x2_bf16_sapphireamx_t;

/*  INT8 2 × 2 output state: 32 × 32 I32 output (4 accumulator tiles, 4 KB). */
typedef struct {
    nk_dots_state_i8_sapphireamx_t c[2][2];
} nk_dots_state2x2_i8_sapphireamx_t;

/*  UINT8 A tile: 16 rows × 64 depth-elements, row-major layout.
 *  Same layout as I8, different interpretation of signed vs unsigned. */
typedef struct {
    nk_align_(64) nk_u8_t data[16][64];
} nk_dots_a16x64_u8_sapphireamx_t;

/*  UINT8 B tile: 64 depth × 16 columns, quad-interleaved for TDPBUUD. */
typedef struct {
    nk_align_(64) nk_u8_t data[16][16][4];
} nk_dots_b64x16_u8_sapphireamx_t;

/*  UINT8 output state: 16 × 16 U32 accumulator tile. */
typedef struct {
    nk_align_(64) nk_u32_t data[16][16];
} nk_dots_state_u8_sapphireamx_t;

/*  UINT8 2 × 2 output state: 32 × 32 U32 output (4 accumulator tiles, 4 KB). */
typedef struct {
    nk_dots_state_u8_sapphireamx_t c[2][2];
} nk_dots_state2x2_u8_sapphireamx_t;

/* Morton Z-curve encoding for cache-friendly tile traversal */
NUMKONG_INLINE nk_u64_t nk_morton_encode_sapphireamx_(nk_u32_t tile_row, nk_u32_t tile_col) {
    return _pdep_u64(tile_row, 0x5555555555555555ULL) | _pdep_u64(tile_col, 0xAAAAAAAAAAAAAAAAULL);
}

/* Configure AMX tile registers */
NUMKONG_INLINE void nk_amx_tile_configure_sapphireamx_(void) {
    nk_align_(64) nk_u8_t tile_config[64] = {0};
    tile_config[0] = 1; // palette 1 (standard tile configuration)

    nk_u16_t *bytes_per_row = (nk_u16_t *)&tile_config[16];
    nk_u8_t *rows_per_tile = &tile_config[48];

    for (int tile_idx = 0; tile_idx < 8; tile_idx++) {
        rows_per_tile[tile_idx] = 16; // 16 rows per tile
        bytes_per_row[tile_idx] = 64; // 64 bytes per row (1KB total)
    }
    _tile_loadconfig(tile_config);
}

/** Compiler memory barrier to ensure stores complete before AMX tile loads */
#if defined(_MSC_VER)
NUMKONG_INLINE void nk_compiler_barrier_sapphireamx_(void) { _ReadWriteBarrier(); }
#else
NUMKONG_INLINE void nk_compiler_barrier_sapphireamx_(void) { __asm__ volatile("" ::: "memory"); }
#endif

/* Initialize BF16 output state to zero */
NUMKONG_INLINE void nk_dots_init_bf16_sapphireamx_(nk_dots_state_bf16_sapphireamx_t *state) {
    __m512 zero_f32x16 = _mm512_setzero_ps();
    for (nk_size_t row_idx = 0; row_idx < 16; row_idx++) { _mm512_store_ps(state->data[row_idx], zero_f32x16); }
}

/* Load A tile from row-major source with masking for edge tiles */
NUMKONG_INLINE void nk_dots_load_a_bf16_sapphireamx_( //
    nk_dots_a16x32_bf16_sapphireamx_t *a_tile,        //
    nk_bf16_t const *src, nk_size_t src_stride,       //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    __mmask32 column_m32 = (valid_columns >= 32) ? 0xFFFFFFFF : ((__mmask32)1 << valid_columns) - 1;
    __m512i zero_i16x32 = _mm512_setzero_si512();

    for (nk_size_t row_idx = 0; row_idx < 16; row_idx++) {
        if (row_idx < valid_rows) {
            __m512i row_i16x32 = _mm512_maskz_loadu_epi16(column_m32, (nk_byte_t const *)src + row_idx * src_stride);
            _mm512_store_si512((__m512i *)a_tile->data[row_idx], row_i16x32);
        }
        else { _mm512_store_si512((__m512i *)a_tile->data[row_idx], zero_i16x32); }
    }
    nk_compiler_barrier_sapphireamx_();
}

/* Store state to output matrix with masking for edge tiles */
NUMKONG_INLINE void nk_dots_store_bf16_sapphireamx_( //
    nk_dots_state_bf16_sapphireamx_t const *state,   //
    nk_f32_t *dst, nk_size_t dst_stride,             //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    __mmask16 column_m16 = (valid_columns >= 16) ? 0xFFFF : ((__mmask16)1 << valid_columns) - 1;

    for (nk_size_t row_idx = 0; row_idx < valid_rows; row_idx++) {
        __m512 row_f32x16 = _mm512_load_ps(state->data[row_idx]);
        _mm512_mask_storeu_ps((nk_byte_t *)dst + row_idx * dst_stride, column_m16, row_f32x16);
    }
}

/** Store a 16 × 16 tile of 4-byte cells starting @p column_offset right of the diagonal, skipping
 *  the cells below it. */
NUMKONG_INLINE void nk_dots_symmetric_store_sapphireamx_( //
    void const *tile, void *dst, nk_size_t dst_stride,    //
    nk_size_t valid_rows, nk_size_t valid_columns, nk_size_t column_offset) {

    __mmask16 column_m16 = (valid_columns >= 16) ? 0xFFFF : ((__mmask16)1 << valid_columns) - 1;

    for (nk_size_t row_idx = 0; row_idx < valid_rows; row_idx++) {
        __mmask16 upper_m16 = row_idx > column_offset ? column_m16 & (__mmask16)(0xFFFFu << (row_idx - column_offset))
                                                      : column_m16;
        __m512i row_b32x16 = _mm512_load_si512((nk_u32_t const *)tile + row_idx * 16);
        _mm512_mask_storeu_epi32((nk_byte_t *)dst + row_idx * dst_stride, upper_m16, row_b32x16);
    }
}

/* Accumulate 3 A x B tile pairs into state using AMX TDPBF16PS */
NUMKONG_INLINE void nk_dots_update_bf16_sapphireamx_(  //
    nk_dots_state_bf16_sapphireamx_t *state,           //
    nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_0, //
    nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_1, //
    nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_2, //
    nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_0, //
    nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_1, //
    nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_2) {

    // Load all tiles into registers
    _tile_loadd(0, state->data, 64);    // C accumulator
    _tile_loadd(1, a_tile_0->data, 64); // A0
    _tile_loadd(2, a_tile_1->data, 64); // A1
    _tile_loadd(3, a_tile_2->data, 64); // A2
    _tile_loadd(4, b_tile_0->data, 64); // B0
    _tile_loadd(5, b_tile_1->data, 64); // B1
    _tile_loadd(6, b_tile_2->data, 64); // B2

    // Accumulate: C += A0 × B0 + A1 × B1 + A2 × B2
    _tile_dpbf16ps(0, 1, 4); // C += A0 × B0
    _tile_dpbf16ps(0, 2, 5); // C += A1 × B1
    _tile_dpbf16ps(0, 3, 6); // C += A2 × B2

    // Store result
    _tile_stored(0, state->data, 64);
}

/* Initialize INT8 output state to zero */
NUMKONG_INLINE void nk_dots_init_i8_sapphireamx_(nk_dots_state_i8_sapphireamx_t *state) {
    __m512i zero_i32x16 = _mm512_setzero_si512();
    for (nk_size_t row_idx = 0; row_idx < 16; row_idx++) {
        _mm512_store_si512((__m512i *)state->data[row_idx], zero_i32x16);
    }
}

/* Load A tile from row-major source with masking for edge tiles */
NUMKONG_INLINE void nk_dots_load_a_i8_sapphireamx_( //
    nk_dots_a16x64_i8_sapphireamx_t *a_tile,        //
    nk_i8_t const *src, nk_size_t src_stride,       //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    __mmask64 column_m64 = (valid_columns >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((__mmask64)1 << valid_columns) - 1;
    __m512i zero_i8x64 = _mm512_setzero_si512();

    for (nk_size_t row_idx = 0; row_idx < 16; row_idx++) {
        if (row_idx < valid_rows) {
            __m512i row_i8x64 = _mm512_maskz_loadu_epi8(column_m64, src + row_idx * src_stride);
            _mm512_store_si512((__m512i *)a_tile->data[row_idx], row_i8x64);
        }
        else { _mm512_store_si512((__m512i *)a_tile->data[row_idx], zero_i8x64); }
    }
    nk_compiler_barrier_sapphireamx_();
}

/* Load up to 16 rows of `depth` values into one A tile per 64 of them, zeros past the edges */
NUMKONG_INLINE void nk_dots_load_a_tiles_i8_sapphireamx_(nk_dots_a16x64_i8_sapphireamx_t *a_tiles, nk_i8_t const *src,
                                                         nk_size_t src_stride, nk_size_t valid_rows, nk_size_t depth) {
    for (nk_size_t start = 0; start < depth; start += 64)
        nk_dots_load_a_i8_sapphireamx_(&a_tiles[start / 64], src + start, src_stride, valid_rows,
                                       nk_min_of_two(depth - start, 64));
}

/* Store state to output matrix with masking for edge tiles */
NUMKONG_INLINE void nk_dots_store_i8_sapphireamx_( //
    nk_dots_state_i8_sapphireamx_t const *state,   //
    nk_i32_t *dst, nk_size_t dst_stride,           //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    __mmask16 column_m16 = (valid_columns >= 16) ? 0xFFFF : ((__mmask16)1 << valid_columns) - 1;

    for (nk_size_t row_idx = 0; row_idx < valid_rows; row_idx++) {
        __m512i row_i32x16 = _mm512_load_si512((__m512i const *)state->data[row_idx]);
        _mm512_mask_storeu_epi32((nk_byte_t *)dst + row_idx * dst_stride, column_m16, row_i32x16);
    }
}

/* Accumulate 3 A x B tile pairs into state using AMX TDPBSSD */
NUMKONG_INLINE void nk_dots_update_i8_sapphireamx_(  //
    nk_dots_state_i8_sapphireamx_t *state,           //
    nk_dots_a16x64_i8_sapphireamx_t const *a_tile_0, //
    nk_dots_a16x64_i8_sapphireamx_t const *a_tile_1, //
    nk_dots_a16x64_i8_sapphireamx_t const *a_tile_2, //
    nk_dots_b64x16_i8_sapphireamx_t const *b_tile_0, //
    nk_dots_b64x16_i8_sapphireamx_t const *b_tile_1, //
    nk_dots_b64x16_i8_sapphireamx_t const *b_tile_2) {

    // Load all tiles into registers
    _tile_loadd(0, state->data, 64);    // C accumulator
    _tile_loadd(1, a_tile_0->data, 64); // A0
    _tile_loadd(2, a_tile_1->data, 64); // A1
    _tile_loadd(3, a_tile_2->data, 64); // A2
    _tile_loadd(4, b_tile_0->data, 64); // B0
    _tile_loadd(5, b_tile_1->data, 64); // B1
    _tile_loadd(6, b_tile_2->data, 64); // B2

    // Accumulate: C += A0 × B0 + A1 × B1 + A2 × B2
    _tile_dpbssd(0, 1, 4); // C += A0 × B0
    _tile_dpbssd(0, 2, 5); // C += A1 × B1
    _tile_dpbssd(0, 3, 6); // C += A2 × B2

    // Store result
    _tile_stored(0, state->data, 64);
}

/* Store BF16 2x2 state to output matrix with masking for edge tiles */
NUMKONG_INLINE void nk_dots_output2x2_bf16_sapphireamx_( //
    nk_dots_state2x2_bf16_sapphireamx_t const *state,    //
    nk_f32_t *dst, nk_size_t dst_stride,                 //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    // Rows 0-15
    nk_size_t const rows_high = (valid_rows > 16) ? 16 : valid_rows;
    nk_size_t const columns_left = (valid_columns > 16) ? 16 : valid_columns;
    nk_size_t const columns_right = (valid_columns > 16) ? valid_columns - 16 : 0;

    if (rows_high > 0 && columns_left > 0)
        nk_dots_store_bf16_sapphireamx_(&state->c[0][0], dst, dst_stride, rows_high, columns_left);
    if (rows_high > 0 && columns_right > 0)
        nk_dots_store_bf16_sapphireamx_(&state->c[0][1], dst + 16, dst_stride, rows_high, columns_right);

    // Rows 16-31
    if (valid_rows > 16) {
        nk_size_t const rows_low = valid_rows - 16;
        nk_f32_t *dst_low = (nk_f32_t *)nk_advance_bytes_(dst, 16 * dst_stride);
        if (columns_left > 0)
            nk_dots_store_bf16_sapphireamx_(&state->c[1][0], dst_low, dst_stride, rows_low, columns_left);
        if (columns_right > 0)
            nk_dots_store_bf16_sapphireamx_(&state->c[1][1], dst_low + 16, dst_stride, rows_low, columns_right);
    }
}

/* Store INT8 2x2 state to output matrix with masking for edge tiles */
NUMKONG_INLINE void nk_dots_output2x2_i8_sapphireamx_( //
    nk_dots_state2x2_i8_sapphireamx_t const *state,    //
    nk_i32_t *dst, nk_size_t dst_stride,               //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    nk_size_t const rows_high = (valid_rows > 16) ? 16 : valid_rows;
    nk_size_t const columns_left = (valid_columns > 16) ? 16 : valid_columns;
    nk_size_t const columns_right = (valid_columns > 16) ? valid_columns - 16 : 0;

    if (rows_high > 0 && columns_left > 0)
        nk_dots_store_i8_sapphireamx_(&state->c[0][0], dst, dst_stride, rows_high, columns_left);
    if (rows_high > 0 && columns_right > 0)
        nk_dots_store_i8_sapphireamx_(&state->c[0][1], dst + 16, dst_stride, rows_high, columns_right);

    if (valid_rows > 16) {
        nk_size_t const rows_low = valid_rows - 16;
        nk_i32_t *dst_low = (nk_i32_t *)nk_advance_bytes_(dst, 16 * dst_stride);
        if (columns_left > 0)
            nk_dots_store_i8_sapphireamx_(&state->c[1][0], dst_low, dst_stride, rows_low, columns_left);
        if (columns_right > 0)
            nk_dots_store_i8_sapphireamx_(&state->c[1][1], dst_low + 16, dst_stride, rows_low, columns_right);
    }
}

/* Initialize UINT8 output state to zero */
NUMKONG_INLINE void nk_dots_init_u8_sapphireamx_(nk_dots_state_u8_sapphireamx_t *state) {
    nk_dots_init_i8_sapphireamx_((nk_dots_state_i8_sapphireamx_t *)state);
}

/* Load U8 A tile from row-major source with masking for edge tiles */
NUMKONG_INLINE void nk_dots_load_a_u8_sapphireamx_( //
    nk_dots_a16x64_u8_sapphireamx_t *a_tile,        //
    nk_u8_t const *src, nk_size_t src_stride,       //
    nk_size_t valid_rows, nk_size_t valid_columns) {
    nk_dots_load_a_i8_sapphireamx_(                //
        (nk_dots_a16x64_i8_sapphireamx_t *)a_tile, //
        (nk_i8_t const *)src, src_stride, valid_rows, valid_columns);
}

/* Store U8 state to output matrix with masking for edge tiles */
NUMKONG_INLINE void nk_dots_store_u8_sapphireamx_( //
    nk_dots_state_u8_sapphireamx_t const *state,   //
    nk_u32_t *dst, nk_size_t dst_stride,           //
    nk_size_t valid_rows, nk_size_t valid_columns) {
    nk_dots_store_i8_sapphireamx_(                     //
        (nk_dots_state_i8_sapphireamx_t const *)state, //
        (nk_i32_t *)dst, dst_stride, valid_rows, valid_columns);
}

/* Store UINT8 2x2 state to output matrix with masking for edge tiles */
NUMKONG_INLINE void nk_dots_output2x2_u8_sapphireamx_( //
    nk_dots_state2x2_u8_sapphireamx_t const *state,    //
    nk_u32_t *dst, nk_size_t dst_stride,               //
    nk_size_t valid_rows, nk_size_t valid_columns) {
    nk_dots_output2x2_i8_sapphireamx_(                    //
        (nk_dots_state2x2_i8_sapphireamx_t const *)state, //
        (nk_i32_t *)dst, dst_stride, valid_rows, valid_columns);
}

/* Pack U8 A transposed into B format */
NUMKONG_INLINE void nk_dots_pack_transposed_u8_sapphireamx_( //
    nk_dots_a16x64_u8_sapphireamx_t const *a_tile,           //
    nk_dots_b64x16_u8_sapphireamx_t *b_tile) {

    // Load all 16 rows - each row is 64 UINT8 = 64 bytes = 1 ZMM
    // Treat as 16 × 32-bit elements per row (each 32-bit = quad of UINT8)
    __m512i row00_i32x16 = _mm512_load_si512(&a_tile->data[0][0]);
    __m512i row01_i32x16 = _mm512_load_si512(&a_tile->data[1][0]);
    __m512i row02_i32x16 = _mm512_load_si512(&a_tile->data[2][0]);
    __m512i row03_i32x16 = _mm512_load_si512(&a_tile->data[3][0]);
    __m512i row04_i32x16 = _mm512_load_si512(&a_tile->data[4][0]);
    __m512i row05_i32x16 = _mm512_load_si512(&a_tile->data[5][0]);
    __m512i row06_i32x16 = _mm512_load_si512(&a_tile->data[6][0]);
    __m512i row07_i32x16 = _mm512_load_si512(&a_tile->data[7][0]);
    __m512i row08_i32x16 = _mm512_load_si512(&a_tile->data[8][0]);
    __m512i row09_i32x16 = _mm512_load_si512(&a_tile->data[9][0]);
    __m512i row10_i32x16 = _mm512_load_si512(&a_tile->data[10][0]);
    __m512i row11_i32x16 = _mm512_load_si512(&a_tile->data[11][0]);
    __m512i row12_i32x16 = _mm512_load_si512(&a_tile->data[12][0]);
    __m512i row13_i32x16 = _mm512_load_si512(&a_tile->data[13][0]);
    __m512i row14_i32x16 = _mm512_load_si512(&a_tile->data[14][0]);
    __m512i row15_i32x16 = _mm512_load_si512(&a_tile->data[15][0]);

    // 16×16 transpose of 32-bit elements using hierarchical unpacks
    // Stage 1: Unpack adjacent row pairs at 32-bit granularity
    __m512i t01_low_i32x16 = _mm512_unpacklo_epi32(row00_i32x16, row01_i32x16);
    __m512i t01_high_i32x16 = _mm512_unpackhi_epi32(row00_i32x16, row01_i32x16);
    __m512i t23_low_i32x16 = _mm512_unpacklo_epi32(row02_i32x16, row03_i32x16);
    __m512i t23_high_i32x16 = _mm512_unpackhi_epi32(row02_i32x16, row03_i32x16);
    __m512i t45_low_i32x16 = _mm512_unpacklo_epi32(row04_i32x16, row05_i32x16);
    __m512i t45_high_i32x16 = _mm512_unpackhi_epi32(row04_i32x16, row05_i32x16);
    __m512i t67_low_i32x16 = _mm512_unpacklo_epi32(row06_i32x16, row07_i32x16);
    __m512i t67_high_i32x16 = _mm512_unpackhi_epi32(row06_i32x16, row07_i32x16);
    __m512i t89_low_i32x16 = _mm512_unpacklo_epi32(row08_i32x16, row09_i32x16);
    __m512i t89_high_i32x16 = _mm512_unpackhi_epi32(row08_i32x16, row09_i32x16);
    __m512i tab_low_i32x16 = _mm512_unpacklo_epi32(row10_i32x16, row11_i32x16);
    __m512i tab_high_i32x16 = _mm512_unpackhi_epi32(row10_i32x16, row11_i32x16);
    __m512i tcd_low_i32x16 = _mm512_unpacklo_epi32(row12_i32x16, row13_i32x16);
    __m512i tcd_high_i32x16 = _mm512_unpackhi_epi32(row12_i32x16, row13_i32x16);
    __m512i tef_low_i32x16 = _mm512_unpacklo_epi32(row14_i32x16, row15_i32x16);
    __m512i tef_high_i32x16 = _mm512_unpackhi_epi32(row14_i32x16, row15_i32x16);

    // Stage 2: Unpack at 64-bit granularity
    __m512i u0123_ll_i32x16 = _mm512_unpacklo_epi64(t01_low_i32x16, t23_low_i32x16);
    __m512i u0123_lh_i32x16 = _mm512_unpackhi_epi64(t01_low_i32x16, t23_low_i32x16);
    __m512i u0123_hl_i32x16 = _mm512_unpacklo_epi64(t01_high_i32x16, t23_high_i32x16);
    __m512i u0123_hh_i32x16 = _mm512_unpackhi_epi64(t01_high_i32x16, t23_high_i32x16);
    __m512i u4567_ll_i32x16 = _mm512_unpacklo_epi64(t45_low_i32x16, t67_low_i32x16);
    __m512i u4567_lh_i32x16 = _mm512_unpackhi_epi64(t45_low_i32x16, t67_low_i32x16);
    __m512i u4567_hl_i32x16 = _mm512_unpacklo_epi64(t45_high_i32x16, t67_high_i32x16);
    __m512i u4567_hh_i32x16 = _mm512_unpackhi_epi64(t45_high_i32x16, t67_high_i32x16);
    __m512i u89ab_ll_i32x16 = _mm512_unpacklo_epi64(t89_low_i32x16, tab_low_i32x16);
    __m512i u89ab_lh_i32x16 = _mm512_unpackhi_epi64(t89_low_i32x16, tab_low_i32x16);
    __m512i u89ab_hl_i32x16 = _mm512_unpacklo_epi64(t89_high_i32x16, tab_high_i32x16);
    __m512i u89ab_hh_i32x16 = _mm512_unpackhi_epi64(t89_high_i32x16, tab_high_i32x16);
    __m512i ucdef_ll_i32x16 = _mm512_unpacklo_epi64(tcd_low_i32x16, tef_low_i32x16);
    __m512i ucdef_lh_i32x16 = _mm512_unpackhi_epi64(tcd_low_i32x16, tef_low_i32x16);
    __m512i ucdef_hl_i32x16 = _mm512_unpacklo_epi64(tcd_high_i32x16, tef_high_i32x16);
    __m512i ucdef_hh_i32x16 = _mm512_unpackhi_epi64(tcd_high_i32x16, tef_high_i32x16);

    // Stage 3: Shuffle 128-bit lanes
    __m512i v0_a_i32x16 = _mm512_shuffle_i32x4(u0123_ll_i32x16, u4567_ll_i32x16, 0x88);
    __m512i v0_b_i32x16 = _mm512_shuffle_i32x4(u0123_ll_i32x16, u4567_ll_i32x16, 0xDD);
    __m512i v1_a_i32x16 = _mm512_shuffle_i32x4(u0123_lh_i32x16, u4567_lh_i32x16, 0x88);
    __m512i v1_b_i32x16 = _mm512_shuffle_i32x4(u0123_lh_i32x16, u4567_lh_i32x16, 0xDD);
    __m512i v2_a_i32x16 = _mm512_shuffle_i32x4(u0123_hl_i32x16, u4567_hl_i32x16, 0x88);
    __m512i v2_b_i32x16 = _mm512_shuffle_i32x4(u0123_hl_i32x16, u4567_hl_i32x16, 0xDD);
    __m512i v3_a_i32x16 = _mm512_shuffle_i32x4(u0123_hh_i32x16, u4567_hh_i32x16, 0x88);
    __m512i v3_b_i32x16 = _mm512_shuffle_i32x4(u0123_hh_i32x16, u4567_hh_i32x16, 0xDD);
    __m512i v4_a_i32x16 = _mm512_shuffle_i32x4(u89ab_ll_i32x16, ucdef_ll_i32x16, 0x88);
    __m512i v4_b_i32x16 = _mm512_shuffle_i32x4(u89ab_ll_i32x16, ucdef_ll_i32x16, 0xDD);
    __m512i v5_a_i32x16 = _mm512_shuffle_i32x4(u89ab_lh_i32x16, ucdef_lh_i32x16, 0x88);
    __m512i v5_b_i32x16 = _mm512_shuffle_i32x4(u89ab_lh_i32x16, ucdef_lh_i32x16, 0xDD);
    __m512i v6_a_i32x16 = _mm512_shuffle_i32x4(u89ab_hl_i32x16, ucdef_hl_i32x16, 0x88);
    __m512i v6_b_i32x16 = _mm512_shuffle_i32x4(u89ab_hl_i32x16, ucdef_hl_i32x16, 0xDD);
    __m512i v7_a_i32x16 = _mm512_shuffle_i32x4(u89ab_hh_i32x16, ucdef_hh_i32x16, 0x88);
    __m512i v7_b_i32x16 = _mm512_shuffle_i32x4(u89ab_hh_i32x16, ucdef_hh_i32x16, 0xDD);

    // Stage 4: Final 256-bit shuffle to complete transpose
    __m512i out00_i32x16 = _mm512_shuffle_i32x4(v0_a_i32x16, v4_a_i32x16, 0x88);
    __m512i out01_i32x16 = _mm512_shuffle_i32x4(v1_a_i32x16, v5_a_i32x16, 0x88);
    __m512i out02_i32x16 = _mm512_shuffle_i32x4(v2_a_i32x16, v6_a_i32x16, 0x88);
    __m512i out03_i32x16 = _mm512_shuffle_i32x4(v3_a_i32x16, v7_a_i32x16, 0x88);
    __m512i out04_i32x16 = _mm512_shuffle_i32x4(v0_a_i32x16, v4_a_i32x16, 0xDD);
    __m512i out05_i32x16 = _mm512_shuffle_i32x4(v1_a_i32x16, v5_a_i32x16, 0xDD);
    __m512i out06_i32x16 = _mm512_shuffle_i32x4(v2_a_i32x16, v6_a_i32x16, 0xDD);
    __m512i out07_i32x16 = _mm512_shuffle_i32x4(v3_a_i32x16, v7_a_i32x16, 0xDD);
    __m512i out08_i32x16 = _mm512_shuffle_i32x4(v0_b_i32x16, v4_b_i32x16, 0x88);
    __m512i out09_i32x16 = _mm512_shuffle_i32x4(v1_b_i32x16, v5_b_i32x16, 0x88);
    __m512i out10_i32x16 = _mm512_shuffle_i32x4(v2_b_i32x16, v6_b_i32x16, 0x88);
    __m512i out11_i32x16 = _mm512_shuffle_i32x4(v3_b_i32x16, v7_b_i32x16, 0x88);
    __m512i out12_i32x16 = _mm512_shuffle_i32x4(v0_b_i32x16, v4_b_i32x16, 0xDD);
    __m512i out13_i32x16 = _mm512_shuffle_i32x4(v1_b_i32x16, v5_b_i32x16, 0xDD);
    __m512i out14_i32x16 = _mm512_shuffle_i32x4(v2_b_i32x16, v6_b_i32x16, 0xDD);
    __m512i out15_i32x16 = _mm512_shuffle_i32x4(v3_b_i32x16, v7_b_i32x16, 0xDD);

    // Store transposed results - each output row is one depth_group
    // Output layout: B.data[depth_group][column][quad] = 16 columns × 4 UINT8 = 64 bytes
    _mm512_store_si512(&b_tile->data[0][0][0], out00_i32x16);
    _mm512_store_si512(&b_tile->data[1][0][0], out01_i32x16);
    _mm512_store_si512(&b_tile->data[2][0][0], out02_i32x16);
    _mm512_store_si512(&b_tile->data[3][0][0], out03_i32x16);
    _mm512_store_si512(&b_tile->data[4][0][0], out08_i32x16);
    _mm512_store_si512(&b_tile->data[5][0][0], out09_i32x16);
    _mm512_store_si512(&b_tile->data[6][0][0], out10_i32x16);
    _mm512_store_si512(&b_tile->data[7][0][0], out11_i32x16);
    _mm512_store_si512(&b_tile->data[8][0][0], out04_i32x16);
    _mm512_store_si512(&b_tile->data[9][0][0], out05_i32x16);
    _mm512_store_si512(&b_tile->data[10][0][0], out06_i32x16);
    _mm512_store_si512(&b_tile->data[11][0][0], out07_i32x16);
    _mm512_store_si512(&b_tile->data[12][0][0], out12_i32x16);
    _mm512_store_si512(&b_tile->data[13][0][0], out13_i32x16);
    _mm512_store_si512(&b_tile->data[14][0][0], out14_i32x16);
    _mm512_store_si512(&b_tile->data[15][0][0], out15_i32x16);

    nk_compiler_barrier_sapphireamx_();
}

/* Accumulate 3 A x B tile pairs into state using AMX TDPBUUD */
NUMKONG_INLINE void nk_dots_update_u8_sapphireamx_(  //
    nk_dots_state_u8_sapphireamx_t *state,           //
    nk_dots_a16x64_u8_sapphireamx_t const *a_tile_0, //
    nk_dots_a16x64_u8_sapphireamx_t const *a_tile_1, //
    nk_dots_a16x64_u8_sapphireamx_t const *a_tile_2, //
    nk_dots_b64x16_u8_sapphireamx_t const *b_tile_0, //
    nk_dots_b64x16_u8_sapphireamx_t const *b_tile_1, //
    nk_dots_b64x16_u8_sapphireamx_t const *b_tile_2) {

    // Load all tiles into registers
    _tile_loadd(0, state->data, 64);    // C accumulator
    _tile_loadd(1, a_tile_0->data, 64); // A0
    _tile_loadd(2, a_tile_1->data, 64); // A1
    _tile_loadd(3, a_tile_2->data, 64); // A2
    _tile_loadd(4, b_tile_0->data, 64); // B0
    _tile_loadd(5, b_tile_1->data, 64); // B1
    _tile_loadd(6, b_tile_2->data, 64); // B2

    // Accumulate: C += A0 × B0 + A1 × B1 + A2 × B2
    _tile_dpbuud(0, 1, 4); // C += A0 × B0
    _tile_dpbuud(0, 2, 5); // C += A1 × B1
    _tile_dpbuud(0, 3, 6); // C += A2 × B2

    // Store result
    _tile_stored(0, state->data, 64);
}

/* Pack A transposed into B format for BF16 */
NUMKONG_INLINE void nk_dots_pack_transposed_bf16_sapphireamx_( //
    nk_dots_a16x32_bf16_sapphireamx_t const *a_tile,           //
    nk_dots_b32x16_bf16_sapphireamx_t *b_tile) {

    // Load all 16 rows - each row is 32 BF16 = 64 bytes = 1 ZMM
    // Treat as 16 × 32-bit elements per row (each 32-bit = pair of BF16)
    __m512i row00_i32x16 = _mm512_load_si512(&a_tile->data[0][0]);
    __m512i row01_i32x16 = _mm512_load_si512(&a_tile->data[1][0]);
    __m512i row02_i32x16 = _mm512_load_si512(&a_tile->data[2][0]);
    __m512i row03_i32x16 = _mm512_load_si512(&a_tile->data[3][0]);
    __m512i row04_i32x16 = _mm512_load_si512(&a_tile->data[4][0]);
    __m512i row05_i32x16 = _mm512_load_si512(&a_tile->data[5][0]);
    __m512i row06_i32x16 = _mm512_load_si512(&a_tile->data[6][0]);
    __m512i row07_i32x16 = _mm512_load_si512(&a_tile->data[7][0]);
    __m512i row08_i32x16 = _mm512_load_si512(&a_tile->data[8][0]);
    __m512i row09_i32x16 = _mm512_load_si512(&a_tile->data[9][0]);
    __m512i row10_i32x16 = _mm512_load_si512(&a_tile->data[10][0]);
    __m512i row11_i32x16 = _mm512_load_si512(&a_tile->data[11][0]);
    __m512i row12_i32x16 = _mm512_load_si512(&a_tile->data[12][0]);
    __m512i row13_i32x16 = _mm512_load_si512(&a_tile->data[13][0]);
    __m512i row14_i32x16 = _mm512_load_si512(&a_tile->data[14][0]);
    __m512i row15_i32x16 = _mm512_load_si512(&a_tile->data[15][0]);

    // 16×16 transpose of 32-bit elements using hierarchical unpacks
    // Stage 1: Unpack adjacent row pairs at 32-bit granularity
    __m512i t01_low_i32x16 = _mm512_unpacklo_epi32(row00_i32x16, row01_i32x16);
    __m512i t01_high_i32x16 = _mm512_unpackhi_epi32(row00_i32x16, row01_i32x16);
    __m512i t23_low_i32x16 = _mm512_unpacklo_epi32(row02_i32x16, row03_i32x16);
    __m512i t23_high_i32x16 = _mm512_unpackhi_epi32(row02_i32x16, row03_i32x16);
    __m512i t45_low_i32x16 = _mm512_unpacklo_epi32(row04_i32x16, row05_i32x16);
    __m512i t45_high_i32x16 = _mm512_unpackhi_epi32(row04_i32x16, row05_i32x16);
    __m512i t67_low_i32x16 = _mm512_unpacklo_epi32(row06_i32x16, row07_i32x16);
    __m512i t67_high_i32x16 = _mm512_unpackhi_epi32(row06_i32x16, row07_i32x16);
    __m512i t89_low_i32x16 = _mm512_unpacklo_epi32(row08_i32x16, row09_i32x16);
    __m512i t89_high_i32x16 = _mm512_unpackhi_epi32(row08_i32x16, row09_i32x16);
    __m512i tab_low_i32x16 = _mm512_unpacklo_epi32(row10_i32x16, row11_i32x16);
    __m512i tab_high_i32x16 = _mm512_unpackhi_epi32(row10_i32x16, row11_i32x16);
    __m512i tcd_low_i32x16 = _mm512_unpacklo_epi32(row12_i32x16, row13_i32x16);
    __m512i tcd_high_i32x16 = _mm512_unpackhi_epi32(row12_i32x16, row13_i32x16);
    __m512i tef_low_i32x16 = _mm512_unpacklo_epi32(row14_i32x16, row15_i32x16);
    __m512i tef_high_i32x16 = _mm512_unpackhi_epi32(row14_i32x16, row15_i32x16);

    // Stage 2: Unpack at 64-bit granularity
    __m512i u0123_ll_i32x16 = _mm512_unpacklo_epi64(t01_low_i32x16, t23_low_i32x16);
    __m512i u0123_lh_i32x16 = _mm512_unpackhi_epi64(t01_low_i32x16, t23_low_i32x16);
    __m512i u0123_hl_i32x16 = _mm512_unpacklo_epi64(t01_high_i32x16, t23_high_i32x16);
    __m512i u0123_hh_i32x16 = _mm512_unpackhi_epi64(t01_high_i32x16, t23_high_i32x16);
    __m512i u4567_ll_i32x16 = _mm512_unpacklo_epi64(t45_low_i32x16, t67_low_i32x16);
    __m512i u4567_lh_i32x16 = _mm512_unpackhi_epi64(t45_low_i32x16, t67_low_i32x16);
    __m512i u4567_hl_i32x16 = _mm512_unpacklo_epi64(t45_high_i32x16, t67_high_i32x16);
    __m512i u4567_hh_i32x16 = _mm512_unpackhi_epi64(t45_high_i32x16, t67_high_i32x16);
    __m512i u89ab_ll_i32x16 = _mm512_unpacklo_epi64(t89_low_i32x16, tab_low_i32x16);
    __m512i u89ab_lh_i32x16 = _mm512_unpackhi_epi64(t89_low_i32x16, tab_low_i32x16);
    __m512i u89ab_hl_i32x16 = _mm512_unpacklo_epi64(t89_high_i32x16, tab_high_i32x16);
    __m512i u89ab_hh_i32x16 = _mm512_unpackhi_epi64(t89_high_i32x16, tab_high_i32x16);
    __m512i ucdef_ll_i32x16 = _mm512_unpacklo_epi64(tcd_low_i32x16, tef_low_i32x16);
    __m512i ucdef_lh_i32x16 = _mm512_unpackhi_epi64(tcd_low_i32x16, tef_low_i32x16);
    __m512i ucdef_hl_i32x16 = _mm512_unpacklo_epi64(tcd_high_i32x16, tef_high_i32x16);
    __m512i ucdef_hh_i32x16 = _mm512_unpackhi_epi64(tcd_high_i32x16, tef_high_i32x16);

    // Stage 3: Shuffle 128-bit lanes using permute2x128 equivalent for 512-bit
    // Use shuffle_i32x4 to move 128-bit chunks
    __m512i v0_a_i32x16 = _mm512_shuffle_i32x4(u0123_ll_i32x16, u4567_ll_i32x16, 0x88); // lanes 0,2 from each
    __m512i v0_b_i32x16 = _mm512_shuffle_i32x4(u0123_ll_i32x16, u4567_ll_i32x16, 0xDD); // lanes 1,3 from each
    __m512i v1_a_i32x16 = _mm512_shuffle_i32x4(u0123_lh_i32x16, u4567_lh_i32x16, 0x88);
    __m512i v1_b_i32x16 = _mm512_shuffle_i32x4(u0123_lh_i32x16, u4567_lh_i32x16, 0xDD);
    __m512i v2_a_i32x16 = _mm512_shuffle_i32x4(u0123_hl_i32x16, u4567_hl_i32x16, 0x88);
    __m512i v2_b_i32x16 = _mm512_shuffle_i32x4(u0123_hl_i32x16, u4567_hl_i32x16, 0xDD);
    __m512i v3_a_i32x16 = _mm512_shuffle_i32x4(u0123_hh_i32x16, u4567_hh_i32x16, 0x88);
    __m512i v3_b_i32x16 = _mm512_shuffle_i32x4(u0123_hh_i32x16, u4567_hh_i32x16, 0xDD);
    __m512i v4_a_i32x16 = _mm512_shuffle_i32x4(u89ab_ll_i32x16, ucdef_ll_i32x16, 0x88);
    __m512i v4_b_i32x16 = _mm512_shuffle_i32x4(u89ab_ll_i32x16, ucdef_ll_i32x16, 0xDD);
    __m512i v5_a_i32x16 = _mm512_shuffle_i32x4(u89ab_lh_i32x16, ucdef_lh_i32x16, 0x88);
    __m512i v5_b_i32x16 = _mm512_shuffle_i32x4(u89ab_lh_i32x16, ucdef_lh_i32x16, 0xDD);
    __m512i v6_a_i32x16 = _mm512_shuffle_i32x4(u89ab_hl_i32x16, ucdef_hl_i32x16, 0x88);
    __m512i v6_b_i32x16 = _mm512_shuffle_i32x4(u89ab_hl_i32x16, ucdef_hl_i32x16, 0xDD);
    __m512i v7_a_i32x16 = _mm512_shuffle_i32x4(u89ab_hh_i32x16, ucdef_hh_i32x16, 0x88);
    __m512i v7_b_i32x16 = _mm512_shuffle_i32x4(u89ab_hh_i32x16, ucdef_hh_i32x16, 0xDD);

    // Stage 4: Final 256-bit shuffle to complete transpose
    __m512i out00_i32x16 = _mm512_shuffle_i32x4(v0_a_i32x16, v4_a_i32x16, 0x88);
    __m512i out01_i32x16 = _mm512_shuffle_i32x4(v1_a_i32x16, v5_a_i32x16, 0x88);
    __m512i out02_i32x16 = _mm512_shuffle_i32x4(v2_a_i32x16, v6_a_i32x16, 0x88);
    __m512i out03_i32x16 = _mm512_shuffle_i32x4(v3_a_i32x16, v7_a_i32x16, 0x88);
    __m512i out04_i32x16 = _mm512_shuffle_i32x4(v0_a_i32x16, v4_a_i32x16, 0xDD);
    __m512i out05_i32x16 = _mm512_shuffle_i32x4(v1_a_i32x16, v5_a_i32x16, 0xDD);
    __m512i out06_i32x16 = _mm512_shuffle_i32x4(v2_a_i32x16, v6_a_i32x16, 0xDD);
    __m512i out07_i32x16 = _mm512_shuffle_i32x4(v3_a_i32x16, v7_a_i32x16, 0xDD);
    __m512i out08_i32x16 = _mm512_shuffle_i32x4(v0_b_i32x16, v4_b_i32x16, 0x88);
    __m512i out09_i32x16 = _mm512_shuffle_i32x4(v1_b_i32x16, v5_b_i32x16, 0x88);
    __m512i out10_i32x16 = _mm512_shuffle_i32x4(v2_b_i32x16, v6_b_i32x16, 0x88);
    __m512i out11_i32x16 = _mm512_shuffle_i32x4(v3_b_i32x16, v7_b_i32x16, 0x88);
    __m512i out12_i32x16 = _mm512_shuffle_i32x4(v0_b_i32x16, v4_b_i32x16, 0xDD);
    __m512i out13_i32x16 = _mm512_shuffle_i32x4(v1_b_i32x16, v5_b_i32x16, 0xDD);
    __m512i out14_i32x16 = _mm512_shuffle_i32x4(v2_b_i32x16, v6_b_i32x16, 0xDD);
    __m512i out15_i32x16 = _mm512_shuffle_i32x4(v3_b_i32x16, v7_b_i32x16, 0xDD);

    // Store transposed results - each output row is one depth_group
    // Output layout: B.data[depth_group][column][pair] = 16 columns × 2 BF16 = 64 bytes
    _mm512_store_si512(&b_tile->data[0][0][0], out00_i32x16);
    _mm512_store_si512(&b_tile->data[1][0][0], out01_i32x16);
    _mm512_store_si512(&b_tile->data[2][0][0], out02_i32x16);
    _mm512_store_si512(&b_tile->data[3][0][0], out03_i32x16);
    _mm512_store_si512(&b_tile->data[4][0][0], out08_i32x16);
    _mm512_store_si512(&b_tile->data[5][0][0], out09_i32x16);
    _mm512_store_si512(&b_tile->data[6][0][0], out10_i32x16);
    _mm512_store_si512(&b_tile->data[7][0][0], out11_i32x16);
    _mm512_store_si512(&b_tile->data[8][0][0], out04_i32x16);
    _mm512_store_si512(&b_tile->data[9][0][0], out05_i32x16);
    _mm512_store_si512(&b_tile->data[10][0][0], out06_i32x16);
    _mm512_store_si512(&b_tile->data[11][0][0], out07_i32x16);
    _mm512_store_si512(&b_tile->data[12][0][0], out12_i32x16);
    _mm512_store_si512(&b_tile->data[13][0][0], out13_i32x16);
    _mm512_store_si512(&b_tile->data[14][0][0], out14_i32x16);
    _mm512_store_si512(&b_tile->data[15][0][0], out15_i32x16);

    nk_compiler_barrier_sapphireamx_();
}

/* Pack A transposed into B format for INT8 */
NUMKONG_INLINE void nk_dots_pack_transposed_i8_sapphireamx_( //
    nk_dots_a16x64_i8_sapphireamx_t const *a_tile,           //
    nk_dots_b64x16_i8_sapphireamx_t *b_tile) {

    // Load all 16 rows - each row is 64 INT8 = 64 bytes = 1 ZMM
    // Treat as 16 × 32-bit elements per row (each 32-bit = quad of INT8)
    __m512i row00_i32x16 = _mm512_load_si512(&a_tile->data[0][0]);
    __m512i row01_i32x16 = _mm512_load_si512(&a_tile->data[1][0]);
    __m512i row02_i32x16 = _mm512_load_si512(&a_tile->data[2][0]);
    __m512i row03_i32x16 = _mm512_load_si512(&a_tile->data[3][0]);
    __m512i row04_i32x16 = _mm512_load_si512(&a_tile->data[4][0]);
    __m512i row05_i32x16 = _mm512_load_si512(&a_tile->data[5][0]);
    __m512i row06_i32x16 = _mm512_load_si512(&a_tile->data[6][0]);
    __m512i row07_i32x16 = _mm512_load_si512(&a_tile->data[7][0]);
    __m512i row08_i32x16 = _mm512_load_si512(&a_tile->data[8][0]);
    __m512i row09_i32x16 = _mm512_load_si512(&a_tile->data[9][0]);
    __m512i row10_i32x16 = _mm512_load_si512(&a_tile->data[10][0]);
    __m512i row11_i32x16 = _mm512_load_si512(&a_tile->data[11][0]);
    __m512i row12_i32x16 = _mm512_load_si512(&a_tile->data[12][0]);
    __m512i row13_i32x16 = _mm512_load_si512(&a_tile->data[13][0]);
    __m512i row14_i32x16 = _mm512_load_si512(&a_tile->data[14][0]);
    __m512i row15_i32x16 = _mm512_load_si512(&a_tile->data[15][0]);

    // 16×16 transpose of 32-bit elements using hierarchical unpacks
    // Stage 1: Unpack adjacent row pairs at 32-bit granularity
    __m512i t01_low_i32x16 = _mm512_unpacklo_epi32(row00_i32x16, row01_i32x16);
    __m512i t01_high_i32x16 = _mm512_unpackhi_epi32(row00_i32x16, row01_i32x16);
    __m512i t23_low_i32x16 = _mm512_unpacklo_epi32(row02_i32x16, row03_i32x16);
    __m512i t23_high_i32x16 = _mm512_unpackhi_epi32(row02_i32x16, row03_i32x16);
    __m512i t45_low_i32x16 = _mm512_unpacklo_epi32(row04_i32x16, row05_i32x16);
    __m512i t45_high_i32x16 = _mm512_unpackhi_epi32(row04_i32x16, row05_i32x16);
    __m512i t67_low_i32x16 = _mm512_unpacklo_epi32(row06_i32x16, row07_i32x16);
    __m512i t67_high_i32x16 = _mm512_unpackhi_epi32(row06_i32x16, row07_i32x16);
    __m512i t89_low_i32x16 = _mm512_unpacklo_epi32(row08_i32x16, row09_i32x16);
    __m512i t89_high_i32x16 = _mm512_unpackhi_epi32(row08_i32x16, row09_i32x16);
    __m512i tab_low_i32x16 = _mm512_unpacklo_epi32(row10_i32x16, row11_i32x16);
    __m512i tab_high_i32x16 = _mm512_unpackhi_epi32(row10_i32x16, row11_i32x16);
    __m512i tcd_low_i32x16 = _mm512_unpacklo_epi32(row12_i32x16, row13_i32x16);
    __m512i tcd_high_i32x16 = _mm512_unpackhi_epi32(row12_i32x16, row13_i32x16);
    __m512i tef_low_i32x16 = _mm512_unpacklo_epi32(row14_i32x16, row15_i32x16);
    __m512i tef_high_i32x16 = _mm512_unpackhi_epi32(row14_i32x16, row15_i32x16);

    // Stage 2: Unpack at 64-bit granularity
    __m512i u0123_ll_i32x16 = _mm512_unpacklo_epi64(t01_low_i32x16, t23_low_i32x16);
    __m512i u0123_lh_i32x16 = _mm512_unpackhi_epi64(t01_low_i32x16, t23_low_i32x16);
    __m512i u0123_hl_i32x16 = _mm512_unpacklo_epi64(t01_high_i32x16, t23_high_i32x16);
    __m512i u0123_hh_i32x16 = _mm512_unpackhi_epi64(t01_high_i32x16, t23_high_i32x16);
    __m512i u4567_ll_i32x16 = _mm512_unpacklo_epi64(t45_low_i32x16, t67_low_i32x16);
    __m512i u4567_lh_i32x16 = _mm512_unpackhi_epi64(t45_low_i32x16, t67_low_i32x16);
    __m512i u4567_hl_i32x16 = _mm512_unpacklo_epi64(t45_high_i32x16, t67_high_i32x16);
    __m512i u4567_hh_i32x16 = _mm512_unpackhi_epi64(t45_high_i32x16, t67_high_i32x16);
    __m512i u89ab_ll_i32x16 = _mm512_unpacklo_epi64(t89_low_i32x16, tab_low_i32x16);
    __m512i u89ab_lh_i32x16 = _mm512_unpackhi_epi64(t89_low_i32x16, tab_low_i32x16);
    __m512i u89ab_hl_i32x16 = _mm512_unpacklo_epi64(t89_high_i32x16, tab_high_i32x16);
    __m512i u89ab_hh_i32x16 = _mm512_unpackhi_epi64(t89_high_i32x16, tab_high_i32x16);
    __m512i ucdef_ll_i32x16 = _mm512_unpacklo_epi64(tcd_low_i32x16, tef_low_i32x16);
    __m512i ucdef_lh_i32x16 = _mm512_unpackhi_epi64(tcd_low_i32x16, tef_low_i32x16);
    __m512i ucdef_hl_i32x16 = _mm512_unpacklo_epi64(tcd_high_i32x16, tef_high_i32x16);
    __m512i ucdef_hh_i32x16 = _mm512_unpackhi_epi64(tcd_high_i32x16, tef_high_i32x16);

    // Stage 3: Shuffle 128-bit lanes
    __m512i v0_a_i32x16 = _mm512_shuffle_i32x4(u0123_ll_i32x16, u4567_ll_i32x16, 0x88);
    __m512i v0_b_i32x16 = _mm512_shuffle_i32x4(u0123_ll_i32x16, u4567_ll_i32x16, 0xDD);
    __m512i v1_a_i32x16 = _mm512_shuffle_i32x4(u0123_lh_i32x16, u4567_lh_i32x16, 0x88);
    __m512i v1_b_i32x16 = _mm512_shuffle_i32x4(u0123_lh_i32x16, u4567_lh_i32x16, 0xDD);
    __m512i v2_a_i32x16 = _mm512_shuffle_i32x4(u0123_hl_i32x16, u4567_hl_i32x16, 0x88);
    __m512i v2_b_i32x16 = _mm512_shuffle_i32x4(u0123_hl_i32x16, u4567_hl_i32x16, 0xDD);
    __m512i v3_a_i32x16 = _mm512_shuffle_i32x4(u0123_hh_i32x16, u4567_hh_i32x16, 0x88);
    __m512i v3_b_i32x16 = _mm512_shuffle_i32x4(u0123_hh_i32x16, u4567_hh_i32x16, 0xDD);
    __m512i v4_a_i32x16 = _mm512_shuffle_i32x4(u89ab_ll_i32x16, ucdef_ll_i32x16, 0x88);
    __m512i v4_b_i32x16 = _mm512_shuffle_i32x4(u89ab_ll_i32x16, ucdef_ll_i32x16, 0xDD);
    __m512i v5_a_i32x16 = _mm512_shuffle_i32x4(u89ab_lh_i32x16, ucdef_lh_i32x16, 0x88);
    __m512i v5_b_i32x16 = _mm512_shuffle_i32x4(u89ab_lh_i32x16, ucdef_lh_i32x16, 0xDD);
    __m512i v6_a_i32x16 = _mm512_shuffle_i32x4(u89ab_hl_i32x16, ucdef_hl_i32x16, 0x88);
    __m512i v6_b_i32x16 = _mm512_shuffle_i32x4(u89ab_hl_i32x16, ucdef_hl_i32x16, 0xDD);
    __m512i v7_a_i32x16 = _mm512_shuffle_i32x4(u89ab_hh_i32x16, ucdef_hh_i32x16, 0x88);
    __m512i v7_b_i32x16 = _mm512_shuffle_i32x4(u89ab_hh_i32x16, ucdef_hh_i32x16, 0xDD);

    // Stage 4: Final 256-bit shuffle to complete transpose
    __m512i out00_i32x16 = _mm512_shuffle_i32x4(v0_a_i32x16, v4_a_i32x16, 0x88);
    __m512i out01_i32x16 = _mm512_shuffle_i32x4(v1_a_i32x16, v5_a_i32x16, 0x88);
    __m512i out02_i32x16 = _mm512_shuffle_i32x4(v2_a_i32x16, v6_a_i32x16, 0x88);
    __m512i out03_i32x16 = _mm512_shuffle_i32x4(v3_a_i32x16, v7_a_i32x16, 0x88);
    __m512i out04_i32x16 = _mm512_shuffle_i32x4(v0_a_i32x16, v4_a_i32x16, 0xDD);
    __m512i out05_i32x16 = _mm512_shuffle_i32x4(v1_a_i32x16, v5_a_i32x16, 0xDD);
    __m512i out06_i32x16 = _mm512_shuffle_i32x4(v2_a_i32x16, v6_a_i32x16, 0xDD);
    __m512i out07_i32x16 = _mm512_shuffle_i32x4(v3_a_i32x16, v7_a_i32x16, 0xDD);
    __m512i out08_i32x16 = _mm512_shuffle_i32x4(v0_b_i32x16, v4_b_i32x16, 0x88);
    __m512i out09_i32x16 = _mm512_shuffle_i32x4(v1_b_i32x16, v5_b_i32x16, 0x88);
    __m512i out10_i32x16 = _mm512_shuffle_i32x4(v2_b_i32x16, v6_b_i32x16, 0x88);
    __m512i out11_i32x16 = _mm512_shuffle_i32x4(v3_b_i32x16, v7_b_i32x16, 0x88);
    __m512i out12_i32x16 = _mm512_shuffle_i32x4(v0_b_i32x16, v4_b_i32x16, 0xDD);
    __m512i out13_i32x16 = _mm512_shuffle_i32x4(v1_b_i32x16, v5_b_i32x16, 0xDD);
    __m512i out14_i32x16 = _mm512_shuffle_i32x4(v2_b_i32x16, v6_b_i32x16, 0xDD);
    __m512i out15_i32x16 = _mm512_shuffle_i32x4(v3_b_i32x16, v7_b_i32x16, 0xDD);

    // Store transposed results - each output row is one depth_group
    // Output layout: B.data[depth_group][column][quad] = 16 columns × 4 INT8 = 64 bytes
    _mm512_store_si512(&b_tile->data[0][0][0], out00_i32x16);
    _mm512_store_si512(&b_tile->data[1][0][0], out01_i32x16);
    _mm512_store_si512(&b_tile->data[2][0][0], out02_i32x16);
    _mm512_store_si512(&b_tile->data[3][0][0], out03_i32x16);
    _mm512_store_si512(&b_tile->data[4][0][0], out08_i32x16);
    _mm512_store_si512(&b_tile->data[5][0][0], out09_i32x16);
    _mm512_store_si512(&b_tile->data[6][0][0], out10_i32x16);
    _mm512_store_si512(&b_tile->data[7][0][0], out11_i32x16);
    _mm512_store_si512(&b_tile->data[8][0][0], out04_i32x16);
    _mm512_store_si512(&b_tile->data[9][0][0], out05_i32x16);
    _mm512_store_si512(&b_tile->data[10][0][0], out06_i32x16);
    _mm512_store_si512(&b_tile->data[11][0][0], out07_i32x16);
    _mm512_store_si512(&b_tile->data[12][0][0], out12_i32x16);
    _mm512_store_si512(&b_tile->data[13][0][0], out13_i32x16);
    _mm512_store_si512(&b_tile->data[14][0][0], out14_i32x16);
    _mm512_store_si512(&b_tile->data[15][0][0], out15_i32x16);

    nk_compiler_barrier_sapphireamx_();
}

/** Copies @p count 16-bit values into @p destination, 32 at a time with masked loads and stores. */
NUMKONG_INLINE void nk_dots_copy_row_b16_sapphireamx_(void *destination, void const *source, nk_size_t count) {
    for (nk_size_t index = 0; index < count; index += 32) {
        nk_size_t const chunk = count - index < 32 ? count - index : 32;
        nk_b512_vec_t chunk_vec;
        nk_partial_load_b16x32_skylake_((nk_u16_t const *)source + index, &chunk_vec, chunk);
        nk_partial_store_b16x32_skylake_(&chunk_vec, (nk_u16_t *)destination + index, chunk);
    }
}

/** Copies @p count 8-bit values into @p destination, 64 at a time with masked loads and stores. */
NUMKONG_INLINE void nk_dots_copy_row_b8_sapphireamx_(void *destination, void const *source, nk_size_t count) {
    for (nk_size_t index = 0; index < count; index += 64) {
        nk_size_t const chunk = count - index < 64 ? count - index : 64;
        nk_b512_vec_t chunk_vec;
        nk_partial_load_b8x64_skylake_((nk_u8_t const *)source + index, &chunk_vec, chunk);
        nk_partial_store_b8x64_skylake_(&chunk_vec, (nk_u8_t *)destination + index, chunk);
    }
}

/** Align the norm array after the tightly packed edge rows. */
NUMKONG_INLINE nk_status_t nk_dots_pack_layout_sapphireamx_(nk_size_t column_count, nk_size_t depth,
                                                            nk_size_t value_bytes, nk_size_t norm_bytes,
                                                            nk_dots_amx_packed_header_t *layout, nk_size_t *bytes) {
    if (column_count > NUMKONG_U32_MAX || depth > NUMKONG_U32_MAX) return nk_unexpected_dimensions_k;
    nk_size_t const tile_rows = 16, tile_bytes = sizeof(nk_dots_b32x16_bf16_sapphireamx_t);
    nk_size_t const column_tiles = column_count / tile_rows, remainder = column_count % tile_rows;
    nk_size_t const depth_tiles = nk_size_divide_round_up_(depth, tile_bytes / tile_rows / value_bytes);
    nk_size_t const tiles = column_tiles * depth_tiles;
    if (tiles > (NUMKONG_U32_MAX - sizeof(*layout)) / tile_bytes) return nk_unexpected_dimensions_k;
    nk_size_t const edge_offset = sizeof(*layout) + tiles * tile_bytes;
    nk_size_t const edge_end = edge_offset + remainder * depth * value_bytes;
    nk_size_t const norms_offset = nk_size_round_up_to_multiple_(edge_end, norm_bytes);
    if (norms_offset > NUMKONG_U32_MAX) return nk_unexpected_dimensions_k;
    if (bytes) *bytes = norms_offset + column_count * norm_bytes;
    if (layout) {
        layout->columns = (nk_u32_t)column_count;
        layout->depth = (nk_u32_t)depth;
        layout->full_column_tiles = (nk_u32_t)column_tiles;
        layout->full_depth_tiles = (nk_u32_t)depth_tiles;
        layout->column_remainder_count = (nk_u32_t)remainder;
        layout->column_edge_offset = (nk_u32_t)edge_offset;
        layout->norms_byte_offset = (nk_u32_t)norms_offset;
    }
    return nk_success_k;
}

/** Only the window starting at column zero writes the header and padding. */
NUMKONG_INLINE nk_status_t nk_dots_pack_header_sapphireamx_(nk_size_t column_count, nk_size_t depth,
                                                            nk_size_t value_bytes, nk_size_t norm_bytes, void *b_packed,
                                                            nk_size_t columns_begin,
                                                            nk_dots_amx_packed_header_t *layout) {
    nk_status_t const status = nk_dots_pack_layout_sapphireamx_(column_count, depth, value_bytes, norm_bytes, layout,
                                                                NUMKONG_NULL);
    if (status != nk_success_k || columns_begin) return status;
    layout->tensor_scale = 1;
    for (nk_size_t index = 0; index < sizeof(layout->reserved) / sizeof(*layout->reserved); ++index)
        layout->reserved[index] = 0;
    nk_dots_amx_packed_header_t *header = (nk_dots_amx_packed_header_t *)b_packed;
    *header = *layout;
    nk_size_t const edge_end = layout->column_edge_offset + layout->column_remainder_count * depth * value_bytes;
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    for (nk_size_t index = edge_end; index < layout->norms_byte_offset; ++index) packed_bytes[index] = 0;
    return nk_success_k;
}

#pragma region F16 Floats

/** Zeros the @p columns_count results of each of @p rows rows, as an empty depth sums to. */
NUMKONG_INLINE void nk_dots_zero_results_b32_sapphireamx_(void *c, nk_size_t rows, nk_size_t columns_count,
                                                          nk_size_t c_stride) {
    for (nk_size_t row = 0; row < rows; row++)
        for (nk_size_t column = 0; column < columns_count; column += 16)
            _mm512_mask_storeu_epi32(
                (nk_byte_t *)c + row * c_stride + column * sizeof(nk_u32_t),
                columns_count - column < 16 ? (__mmask16)((1u << (columns_count - column)) - 1) : (__mmask16)0xFFFF,
                _mm512_setzero_si512());
}

/** Columns [first, end) of an AMX pack, first a multiple of 16 and end one too or the pack's last
 *  column, of which @p count columns from @p skip land at column @p target of a block. */
typedef struct nk_dots_amx_window_t {
    nk_size_t first, end, skip, count, target;
} nk_dots_amx_window_t;

/** Cuts @p columns columns from @p first_column of a pack of @p column_count columns into at most
 *  three windows, the whole tiles between partial leading and trailing ones; a window is partial
 *  when its @p skip or @p count leave some of its columns out. */
NUMKONG_INLINE nk_size_t nk_dots_amx_windows_sapphireamx_(nk_size_t column_count, nk_size_t first_column,
                                                          nk_size_t columns, nk_dots_amx_window_t *windows) {
    nk_size_t const column_end = first_column + columns;
    nk_size_t count = 0;
    for (nk_size_t cut = first_column; cut < column_end; count++) {
        nk_size_t const tile_first = cut / 16 * 16, tile_end = nk_min_of_two(tile_first + 16, column_count);
        nk_dots_amx_window_t window;
        window.target = cut - first_column;
        if (cut == tile_first && tile_end <= column_end)
            window.first = cut, window.end = column_end == column_count ? column_count : column_end / 16 * 16,
            window.skip = 0, window.count = window.end - cut;
        else
            window.first = tile_first, window.end = tile_end, window.skip = cut - tile_first,
            window.count = nk_min_of_two(tile_end, column_end) - cut;
        windows[count] = window;
        cut = window.first + window.skip + window.count;
    }
    return count;
}

/** Copies columns [skip, skip + columns) of the first @p rows rows of 32-bit values, 16 to a
 *  64-byte row at @p staged, to @p target. */
NUMKONG_INLINE void nk_dots_copy_window_b32_sapphireamx_(void const *staged, nk_size_t rows, nk_size_t skip,
                                                         nk_size_t columns, void *target, nk_size_t target_stride) {
    __mmask16 const window_m16 = (__mmask16)(_bzhi_u32(0xFFFF, (unsigned int)(skip + columns)) >> skip << skip);
    __mmask16 const columns_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)columns);
    for (nk_size_t row = 0; row < rows; row++)
        _mm512_mask_storeu_epi32(
            (nk_byte_t *)target + row * target_stride, columns_m16,
            _mm512_maskz_compress_epi32(window_m16,
                                        _mm512_maskz_loadu_epi32(window_m16, (nk_byte_t const *)staged + row * 64)));
}

/** Loads @p rows_in_high_tile rows of A from @p row_block_start into @p a_tile_top and the
 *  @p rows_in_low_tile rows 16 below them into @p a_tile_bottom, each over the @p valid_depth
 *  values that start at @p depth_offset. */
NUMKONG_INLINE void nk_dots_load_a_pair_bf16_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t *a_tile_top,
                                                          nk_dots_a16x32_bf16_sapphireamx_t *a_tile_bottom,
                                                          nk_bf16_t const *a, nk_size_t a_stride,
                                                          nk_size_t row_block_start, nk_size_t depth_offset,
                                                          nk_size_t rows_in_high_tile, nk_size_t rows_in_low_tile,
                                                          nk_size_t valid_depth) {
    nk_dots_load_a_bf16_sapphireamx_(
        a_tile_top, (nk_bf16_t const *)nk_advance_bytes_const_(a, row_block_start * a_stride) + depth_offset, a_stride,
        rows_in_high_tile, valid_depth);
    if (rows_in_low_tile > 0)
        nk_dots_load_a_bf16_sapphireamx_(
            a_tile_bottom,
            (nk_bf16_t const *)nk_advance_bytes_const_(a, (row_block_start + 16) * a_stride) + depth_offset, a_stride,
            rows_in_low_tile, valid_depth);
}

/** Adds the products of the 32 rows of A from @p row_block_start, @p valid_rows_count of them real,
 *  with the packed column tiles from @p b_column_left_base and @p b_column_right_base to TMM4-7
 *  over the whole depth: a full row block loads A in place, one depth tile ahead of the products,
 *  and an edge one through @p a_tile_top and @p a_tile_bottom. */
NUMKONG_INLINE void nk_dots_multiply_block_bf16_sapphireamx_(
    nk_bf16_t const *a, nk_size_t a_stride, nk_bf16_t const *b_tiles_base, nk_size_t b_column_left_base,
    nk_size_t b_column_right_base, nk_size_t row_block_start, nk_size_t valid_rows_count, nk_size_t depth_tiles_count,
    nk_size_t full_depth_tiles_count, nk_size_t depth_remainder, nk_dots_a16x32_bf16_sapphireamx_t *a_tile_top,
    nk_dots_a16x32_bf16_sapphireamx_t *a_tile_bottom) {
    nk_size_t const tile_depth = 32, tile_size = 512;
    nk_size_t const is_full_row_block = (valid_rows_count == 32);

    // Fast path: full row-block with full depth-tiles → direct A load with 2-deep pipelining
    if (is_full_row_block && full_depth_tiles_count > 0) {
        nk_bf16_t const *a_top_base = (nk_bf16_t const *)nk_advance_bytes_const_(a, row_block_start * a_stride);
        nk_bf16_t const *a_bottom_base = (nk_bf16_t const *)nk_advance_bytes_const_(a,
                                                                                    (row_block_start + 16) * a_stride);

        nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_left =
            (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base + b_column_left_base * tile_size);
        nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_right =
            (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base + b_column_right_base * tile_size);

        // Prologue: load first depth tile
        _tile_loadd(0, a_top_base, a_stride);
        _tile_loadd(1, a_bottom_base, a_stride);
        _tile_loadd(2, b_tile_left->data, 64);
        _tile_loadd(3, b_tile_right->data, 64);

        // Main loop: 2-deep software pipelining
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < full_depth_tiles_count - 1; depth_tile_idx++) {
            nk_size_t const next_depth_offset = (depth_tile_idx + 1) * tile_depth;

            _tile_dpbf16ps(4, 0, 2);
            _tile_dpbf16ps(5, 0, 3);
            _tile_dpbf16ps(6, 1, 2);
            _tile_dpbf16ps(7, 1, 3);

            _tile_loadd(0, a_top_base + next_depth_offset, a_stride);
            _tile_loadd(1, a_bottom_base + next_depth_offset, a_stride);
            b_tile_left = (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                                      (b_column_left_base + depth_tile_idx + 1) *
                                                                          tile_size);
            b_tile_right = (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                                       (b_column_right_base + depth_tile_idx + 1) *
                                                                           tile_size);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);
        }

        // Epilogue: final depth tile
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);

        // Handle partial depth-tile (if any)
        if (depth_remainder > 0) {
            nk_size_t const depth_offset = full_depth_tiles_count * tile_depth;

            nk_dots_load_a_bf16_sapphireamx_(a_tile_top, a_top_base + depth_offset, a_stride, 16, depth_remainder);
            nk_dots_load_a_bf16_sapphireamx_(a_tile_bottom, a_bottom_base + depth_offset, a_stride, 16,
                                             depth_remainder);

            b_tile_left = (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                                      (b_column_left_base + full_depth_tiles_count) *
                                                                          tile_size);
            b_tile_right = (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                                       (b_column_right_base + full_depth_tiles_count) *
                                                                           tile_size);

            _tile_loadd(0, a_tile_top->data, 64);
            _tile_loadd(1, a_tile_bottom->data, 64);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);

            _tile_dpbf16ps(4, 0, 2);
            _tile_dpbf16ps(5, 0, 3);
            _tile_dpbf16ps(6, 1, 2);
            _tile_dpbf16ps(7, 1, 3);
        }
    }
    // Full row-block but only partial depth tile (depth < tile_depth)
    else if (is_full_row_block) {
        nk_bf16_t const *a_top_base = (nk_bf16_t const *)nk_advance_bytes_const_(a, row_block_start * a_stride);
        nk_bf16_t const *a_bottom_base = (nk_bf16_t const *)nk_advance_bytes_const_(a,
                                                                                    (row_block_start + 16) * a_stride);

        nk_dots_load_a_bf16_sapphireamx_(a_tile_top, a_top_base, a_stride, 16, depth_remainder);
        nk_dots_load_a_bf16_sapphireamx_(a_tile_bottom, a_bottom_base, a_stride, 16, depth_remainder);

        nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_left =
            (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base + b_column_left_base * tile_size);
        nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_right =
            (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base + b_column_right_base * tile_size);

        _tile_loadd(0, a_tile_top->data, 64);
        _tile_loadd(1, a_tile_bottom->data, 64);
        _tile_loadd(2, b_tile_left->data, 64);
        _tile_loadd(3, b_tile_right->data, 64);

        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
    }
    // Slow path: edge row-block → buffered load with masking
    else {
        nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
        nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
            nk_size_t const depth_offset = depth_tile_idx * tile_depth;
            nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

            nk_dots_load_a_pair_bf16_sapphireamx_(a_tile_top, a_tile_bottom, a, a_stride, row_block_start, depth_offset,
                                                  rows_in_high_tile, rows_in_low_tile, valid_depth);

            nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_left =
                (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                            (b_column_left_base + depth_tile_idx) * tile_size);
            nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_right =
                (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                            (b_column_right_base + depth_tile_idx) * tile_size);

            _tile_loadd(0, a_tile_top->data, 64);
            _tile_loadd(1, a_tile_bottom->data, 64);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);

            _tile_dpbf16ps(4, 0, 2);
            _tile_dpbf16ps(5, 0, 3);
            _tile_dpbf16ps(6, 1, 2);
            _tile_dpbf16ps(7, 1, 3);
        }
    }
}

/** BF16 GEMM of @p a rows against pre-packed B columns into F32 @p c,on AMX tiles.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_bf16_sapphireamx_( //
    nk_bf16_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
    nk_size_t column_first, nk_size_t column_end) {
    // Parse packed B header
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != column_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const column_tiles_count = (nk_min_of_two(column_end, header->full_column_tiles * 16) - column_first) /
                                         16;
    nk_size_t const depth_tiles_count = header->full_depth_tiles;
    nk_size_t const column_remainder_count = column_end > header->full_column_tiles * 16
                                                 ? header->column_remainder_count
                                                 : 0;

    // Packed B data regions
    nk_bf16_t const *b_tiles_base = (nk_bf16_t const *)nk_advance_bytes_const_(
        b_packed, sizeof(nk_dots_amx_packed_header_t) + column_first / 16 * depth_tiles_count * 1024);
    nk_bf16_t const *col_edge_ptr = (nk_bf16_t const *)nk_advance_bytes_const_(b_packed, header->column_edge_offset);

    // Stride conversions

    // Tile dimensions
    nk_size_t const tile_depth = 32; // depth elements per BF16 tile
    nk_size_t const tile_size = 512; // elements per packed tile
    nk_size_t const full_columns = column_tiles_count * 16;

    // Block counts (32 × 32 output blocks = 2 × 2 tiles)
    nk_size_t const row_blocks_count = nk_size_divide_round_up_(rows, 32);
    nk_size_t const col_blocks_count = column_tiles_count / 2;

    if (depth_tiles_count == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, column_end - column_first, c_stride);
        return nk_success_k;
    }

    // Tile buffers for A (only used for edge tiles)
    nk_dots_a16x32_bf16_sapphireamx_t a_tile_top, a_tile_bottom;
    nk_dots_state2x2_bf16_sapphireamx_t c_accum_buffer;

    // Precompute: number of full depth-tiles (no masking needed)
    nk_size_t const full_depth_tiles_count = depth / tile_depth;
    nk_size_t const depth_remainder = depth % tile_depth;

    nk_amx_tile_configure_sapphireamx_();

    // Loop order: row_blocks outer, col_blocks inner - maximizes A tile L2 cache reuse
    // A tiles stay in L2 while we sweep through all col_blocks for a given row_block
    for (nk_size_t row_block_idx = 0; row_block_idx < row_blocks_count; row_block_idx++) {
        nk_size_t const row_block_start = row_block_idx * 32;
        nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
        nk_size_t const is_full_row_block = (valid_rows_count == 32);

        for (nk_size_t column_block_idx = 0; column_block_idx < col_blocks_count; column_block_idx++) {
            nk_size_t const col_block_start = column_block_idx * 32;
            nk_size_t const b_column_left_base = (column_block_idx * 2) * depth_tiles_count;
            nk_size_t const b_column_right_base = (column_block_idx * 2 + 1) * depth_tiles_count;

            // Zero accumulators (TMM4-7 stay resident across entire depth loop)
            _tile_zero(4);
            _tile_zero(5);
            _tile_zero(6);
            _tile_zero(7);

            nk_dots_multiply_block_bf16_sapphireamx_(
                a, a_stride, b_tiles_base, b_column_left_base, b_column_right_base, row_block_start, valid_rows_count,
                depth_tiles_count, full_depth_tiles_count, depth_remainder, &a_tile_top, &a_tile_bottom);

            // Store accumulators to output (once per output block)
            if (is_full_row_block) {
                nk_byte_t *c_block = (nk_byte_t *)c + row_block_start * c_stride + col_block_start * sizeof(*c);
                _tile_stored(4, c_block, c_stride);
                _tile_stored(5, c_block + 16 * sizeof(*c), c_stride);
                _tile_stored(6, c_block + 16 * c_stride, c_stride);
                _tile_stored(7, c_block + 16 * c_stride + 16 * sizeof(*c), c_stride);
            }
            else {
                _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
                _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
                _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
                _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
                nk_dots_output2x2_bf16_sapphireamx_(
                    &c_accum_buffer, (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_block_start,
                    c_stride, valid_rows_count, 32);
            }
        }
    }

    // Handle odd column-tile (single 16-column tile if column_tiles_count is odd)
    if (column_tiles_count % 2 == 1) {
        nk_size_t const column_tile_idx = column_tiles_count - 1;
        nk_size_t const col_start = column_tile_idx * 16;
        nk_size_t const b_column_base = column_tile_idx * depth_tiles_count;

        for (nk_size_t row_block_idx = 0; row_block_idx < row_blocks_count; row_block_idx++) {
            nk_size_t const row_block_start = row_block_idx * 32;
            nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
            nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
            nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

            nk_dots_state_bf16_sapphireamx_t c_high_state, c_low_state;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_bf16_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b32x16_bf16_sapphireamx_t const *b_tile =
                    (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                                (b_column_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile->data, 64);

                _tile_dpbf16ps(4, 0, 2);
                _tile_dpbf16ps(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_bf16_sapphireamx_(&c_high_state,
                                            (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_start,
                                            c_stride, rows_in_high_tile, 16);
            if (rows_in_low_tile > 0) {
                nk_dots_store_bf16_sapphireamx_(
                    &c_low_state, (nk_f32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + col_start,
                    c_stride, rows_in_low_tile, 16);
            }
        }
    }

    // Handle column-edge (remaining columns < 16) using AMX with partial tiles
    if (column_remainder_count > 0) {
        for (nk_size_t row_block_idx = 0; row_block_idx < row_blocks_count; row_block_idx++) {
            nk_size_t const row_block_start = row_block_idx * 32;
            nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
            nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
            nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

            nk_dots_state_bf16_sapphireamx_t c_high_state, c_low_state;
            nk_dots_a16x32_bf16_sapphireamx_t b_as_a;
            nk_dots_b32x16_bf16_sapphireamx_t b_tile;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_bf16_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_load_a_bf16_sapphireamx_(&b_as_a, col_edge_ptr + depth_offset, depth * sizeof(nk_bf16_t),
                                                 column_remainder_count, valid_depth);
                nk_dots_pack_transposed_bf16_sapphireamx_(&b_as_a, &b_tile);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile.data, 64);

                _tile_dpbf16ps(4, 0, 2);
                _tile_dpbf16ps(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_bf16_sapphireamx_(&c_high_state,
                                            (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + full_columns,
                                            c_stride, rows_in_high_tile, column_remainder_count);
            if (rows_in_low_tile > 0) {
                nk_dots_store_bf16_sapphireamx_(
                    &c_low_state, (nk_f32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + full_columns,
                    c_stride, rows_in_low_tile, column_remainder_count);
            }
        }
    }

    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles from @p depth_base of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_bf16_sapphireamx_(nk_bf16_t const *vectors, nk_size_t stride, nk_size_t depth,
                                                        nk_size_t depth_base, nk_size_t row_tile, nk_size_t valid_rows,
                                                        nk_size_t col_tile, nk_size_t valid_columns,
                                                        nk_dots_a16x32_bf16_sapphireamx_t *a_tiles,
                                                        nk_dots_a16x32_bf16_sapphireamx_t *b_src_tiles,
                                                        nk_dots_b32x16_bf16_sapphireamx_t *b_tiles) {
    for (int tile_idx = 0; tile_idx < 3; tile_idx++) {
        nk_size_t const depth_start = depth_base + tile_idx * 32;
        nk_size_t const valid_depth = (depth_start + 32 <= depth) ? 32
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_bf16_sapphireamx_(                                                         //
            &a_tiles[tile_idx],                                                                   //
            (nk_bf16_t const *)nk_advance_bytes_const_(vectors, row_tile * stride) + depth_start, //
            stride, valid_rows, valid_depth);

        if (row_tile == col_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_bf16_sapphireamx_(&a_tiles[tile_idx], &b_tiles[tile_idx]);
            continue;
        }
        nk_dots_load_a_bf16_sapphireamx_(                                                         //
            &b_src_tiles[tile_idx],                                                               //
            (nk_bf16_t const *)nk_advance_bytes_const_(vectors, col_tile * stride) + depth_start, //
            stride, valid_columns, valid_depth);
        nk_dots_pack_transposed_bf16_sapphireamx_(&b_src_tiles[tile_idx], &b_tiles[tile_idx]);
    }
}

/** BF16 Gram upper triangle of @p vectors on AMX tiles, rows @p rows_begin to @p rows_end. */
NUMKONG_INLINE nk_status_t nk_gram_bf16_sapphireamx_(                  //
    nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,       //
    nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));

    // Handle row slicing: compute rows [rows_begin, rows_end)
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Round depth up to multiple of 96 (3 tiles × 32 elements)
    nk_size_t const depth_tiles = nk_size_divide_round_up_(depth, 32);
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(depth_tiles, 3);

    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[3];
    nk_dots_a16x32_bf16_sapphireamx_t b_src_tiles[3];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[3];
    nk_dots_state_bf16_sapphireamx_t state;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);

        for (nk_size_t col_tile = row_tile; col_tile < vector_count; col_tile += 16) {
            nk_size_t const valid_columns = (col_tile + 16 <= vector_count) ? 16 : (vector_count - col_tile);

            nk_dots_init_bf16_sapphireamx_(&state);

            for (nk_size_t depth_group_idx = 0; depth_group_idx < depth_tile_groups; depth_group_idx++) {
                nk_size_t const depth_base = depth_group_idx * 96;

                nk_dots_load_gram_bf16_sapphireamx_(vectors, stride, depth, depth_base, row_tile, valid_rows, col_tile,
                                                    valid_columns, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_bf16_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_dots_symmetric_store_sapphireamx_(                                                       //
                state.data, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + col_tile, //
                result_stride, valid_rows, valid_columns, col_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion F16 Floats

#pragma region Signed Integers

/** Loads @p rows_in_high_tile rows of A from @p row_block_start into @p a_tile_top and the
 *  @p rows_in_low_tile rows 16 below them into @p a_tile_bottom, each over the @p valid_depth
 *  values that start at @p depth_offset. */
NUMKONG_INLINE void nk_dots_load_a_pair_i8_sapphireamx_(nk_dots_a16x64_i8_sapphireamx_t *a_tile_top,
                                                        nk_dots_a16x64_i8_sapphireamx_t *a_tile_bottom,
                                                        nk_i8_t const *a, nk_size_t a_stride, nk_size_t row_block_start,
                                                        nk_size_t depth_offset, nk_size_t rows_in_high_tile,
                                                        nk_size_t rows_in_low_tile, nk_size_t valid_depth) {
    nk_dots_load_a_i8_sapphireamx_(a_tile_top, a + row_block_start * a_stride + depth_offset, a_stride,
                                   rows_in_high_tile, valid_depth);
    if (rows_in_low_tile > 0)
        nk_dots_load_a_i8_sapphireamx_(a_tile_bottom, a + (row_block_start + 16) * a_stride + depth_offset, a_stride,
                                       rows_in_low_tile, valid_depth);
}

/** Adds the products of the 32 rows of A from @p row_block_start, @p valid_rows_count of them real,
 *  with the packed column tiles from @p b_column_left_base and @p b_column_right_base to TMM4-7
 *  over the whole depth: a full row block loads A in place, one depth tile ahead of the products,
 *  and an edge one through @p a_tile_top and @p a_tile_bottom. */
NUMKONG_INLINE void nk_dots_multiply_block_i8_sapphireamx_(nk_i8_t const *a, nk_size_t a_stride,
                                                           nk_i8_t const *b_tiles_base, nk_size_t b_column_left_base,
                                                           nk_size_t b_column_right_base, nk_size_t row_block_start,
                                                           nk_size_t valid_rows_count, nk_size_t depth_tiles_count,
                                                           nk_size_t full_depth_tiles_count, nk_size_t depth_remainder,
                                                           nk_dots_a16x64_i8_sapphireamx_t *a_tile_top,
                                                           nk_dots_a16x64_i8_sapphireamx_t *a_tile_bottom) {
    nk_size_t const tile_depth = 64, tile_size = 1024;
    nk_size_t const is_full_row_block = (valid_rows_count == 32);

    // Fast path: full row-block with full depth-tiles → direct A load with 2-deep pipelining
    if (is_full_row_block && full_depth_tiles_count > 0) {
        // A row pointers for direct load
        nk_i8_t const *a_top_base = a + row_block_start * a_stride;
        nk_i8_t const *a_bottom_base = a + (row_block_start + 16) * a_stride;

        // B tile pointers
        nk_dots_b64x16_i8_sapphireamx_t const *b_tile_left =
            (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base + b_column_left_base * tile_size);
        nk_dots_b64x16_i8_sapphireamx_t const *b_tile_right =
            (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base + b_column_right_base * tile_size);

        // Prologue: load first depth tile into TMM0-3
        _tile_loadd(0, a_top_base, a_stride);
        _tile_loadd(1, a_bottom_base, a_stride);
        _tile_loadd(2, b_tile_left->data, 64);
        _tile_loadd(3, b_tile_right->data, 64);

        // Main loop: 2-deep software pipelining (compute current while loading next)
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < full_depth_tiles_count - 1; depth_tile_idx++) {
            nk_size_t const next_depth_offset = (depth_tile_idx + 1) * tile_depth;

            _tile_dpbssd(4, 0, 2);
            _tile_dpbssd(5, 0, 3);
            _tile_dpbssd(6, 1, 2);
            _tile_dpbssd(7, 1, 3);

            _tile_loadd(0, a_top_base + next_depth_offset, a_stride);
            _tile_loadd(1, a_bottom_base + next_depth_offset, a_stride);
            b_tile_left = (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                                    (b_column_left_base + depth_tile_idx + 1) *
                                                                        tile_size);
            b_tile_right = (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                                     (b_column_right_base + depth_tile_idx + 1) *
                                                                         tile_size);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);
        }

        // Epilogue: final depth tile (no next to load)
        _tile_dpbssd(4, 0, 2);
        _tile_dpbssd(5, 0, 3);
        _tile_dpbssd(6, 1, 2);
        _tile_dpbssd(7, 1, 3);

        // Handle partial depth-tile (if any) with buffered load
        if (depth_remainder > 0) {
            nk_size_t const depth_offset = full_depth_tiles_count * tile_depth;

            nk_dots_load_a_i8_sapphireamx_(a_tile_top, a_top_base + depth_offset, a_stride, 16, depth_remainder);
            nk_dots_load_a_i8_sapphireamx_(a_tile_bottom, a_bottom_base + depth_offset, a_stride, 16, depth_remainder);

            b_tile_left = (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                                    (b_column_left_base + full_depth_tiles_count) *
                                                                        tile_size);
            b_tile_right = (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                                     (b_column_right_base + full_depth_tiles_count) *
                                                                         tile_size);

            _tile_loadd(0, a_tile_top->data, 64);
            _tile_loadd(1, a_tile_bottom->data, 64);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);

            _tile_dpbssd(4, 0, 2);
            _tile_dpbssd(5, 0, 3);
            _tile_dpbssd(6, 1, 2);
            _tile_dpbssd(7, 1, 3);
        }
    }
    // Full row-block but only partial depth tile (depth < tile_depth)
    else if (is_full_row_block) {
        nk_i8_t const *a_top_base = a + row_block_start * a_stride;
        nk_i8_t const *a_bottom_base = a + (row_block_start + 16) * a_stride;

        nk_dots_load_a_i8_sapphireamx_(a_tile_top, a_top_base, a_stride, 16, depth_remainder);
        nk_dots_load_a_i8_sapphireamx_(a_tile_bottom, a_bottom_base, a_stride, 16, depth_remainder);

        nk_dots_b64x16_i8_sapphireamx_t const *b_tile_left =
            (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base + b_column_left_base * tile_size);
        nk_dots_b64x16_i8_sapphireamx_t const *b_tile_right =
            (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base + b_column_right_base * tile_size);

        _tile_loadd(0, a_tile_top->data, 64);
        _tile_loadd(1, a_tile_bottom->data, 64);
        _tile_loadd(2, b_tile_left->data, 64);
        _tile_loadd(3, b_tile_right->data, 64);

        _tile_dpbssd(4, 0, 2);
        _tile_dpbssd(5, 0, 3);
        _tile_dpbssd(6, 1, 2);
        _tile_dpbssd(7, 1, 3);
    }
    // Slow path: edge row-block → always use buffered load with masking
    else {
        nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
        nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
            nk_size_t const depth_offset = depth_tile_idx * tile_depth;
            nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

            nk_dots_load_a_pair_i8_sapphireamx_(a_tile_top, a_tile_bottom, a, a_stride, row_block_start, depth_offset,
                                                rows_in_high_tile, rows_in_low_tile, valid_depth);

            nk_dots_b64x16_i8_sapphireamx_t const *b_tile_left =
                (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                          (b_column_left_base + depth_tile_idx) * tile_size);
            nk_dots_b64x16_i8_sapphireamx_t const *b_tile_right =
                (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                          (b_column_right_base + depth_tile_idx) * tile_size);

            _tile_loadd(0, a_tile_top->data, 64);
            _tile_loadd(1, a_tile_bottom->data, 64);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);

            _tile_dpbssd(4, 0, 2);
            _tile_dpbssd(5, 0, 3);
            _tile_dpbssd(6, 1, 2);
            _tile_dpbssd(7, 1, 3);
        }
    }
}

/** I8 GEMM of @p a rows against pre-packed B columns into I32 @p c,on AMX tiles.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_i8_sapphireamx_( //
    nk_i8_t const *a, void const *b_packed, nk_i32_t *c,   //
    nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
    nk_size_t column_first, nk_size_t column_end) {
    // Parse packed B header
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != column_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const column_tiles_count = (nk_min_of_two(column_end, header->full_column_tiles * 16) - column_first) /
                                         16;
    nk_size_t const depth_tiles_count = header->full_depth_tiles;
    nk_size_t const column_remainder_count = column_end > header->full_column_tiles * 16
                                                 ? header->column_remainder_count
                                                 : 0;

    // Packed B data regions
    nk_i8_t const *b_tiles_base = (nk_i8_t const *)nk_advance_bytes_const_(
        b_packed, sizeof(nk_dots_amx_packed_header_t) + column_first / 16 * depth_tiles_count * 1024);
    nk_i8_t const *col_edge_ptr = (nk_i8_t const *)nk_advance_bytes_const_(b_packed, header->column_edge_offset);

    // Tile dimensions
    nk_size_t const tile_depth = 64;  // depth elements per INT8 tile
    nk_size_t const tile_size = 1024; // bytes per packed tile
    nk_size_t const full_columns = column_tiles_count * 16;

    // Block counts (32 × 32 output blocks = 2 × 2 tiles)
    nk_size_t const row_blocks_count = nk_size_divide_round_up_(rows, 32);
    nk_size_t const col_blocks_count = column_tiles_count / 2;

    if (depth_tiles_count == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, column_end - column_first, c_stride);
        return nk_success_k;
    }

    // Tile buffers for A (only used for edge tiles)
    nk_dots_a16x64_i8_sapphireamx_t a_tile_top, a_tile_bottom;
    nk_dots_state2x2_i8_sapphireamx_t c_accum_buffer;

    // Precompute: number of full depth-tiles (no masking needed)
    nk_size_t const full_depth_tiles_count = depth / tile_depth;
    nk_size_t const depth_remainder = depth % tile_depth;

    nk_amx_tile_configure_sapphireamx_();

    // Process all 32 × 32 row × column blocks (including partial edge blocks)
    for (nk_size_t row_block_idx = 0; row_block_idx < row_blocks_count; row_block_idx++) {
        nk_size_t const row_block_start = row_block_idx * 32;
        nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
        nk_size_t const is_full_row_block = (valid_rows_count == 32);

        // Process full column-blocks (pairs of 16-column tiles = 32 columns)
        for (nk_size_t column_block_idx = 0; column_block_idx < col_blocks_count; column_block_idx++) {
            nk_size_t const col_block_start = column_block_idx * 32;

            // B tile base indices (linear layout: col_tile × depth_tiles_count + depth_tile)
            nk_size_t const b_column_left_base = (column_block_idx * 2) * depth_tiles_count;
            nk_size_t const b_column_right_base = (column_block_idx * 2 + 1) * depth_tiles_count;

            // Zero accumulators (TMM4-7 stay resident across entire depth loop)
            _tile_zero(4); // C[upper, left]
            _tile_zero(5); // C[upper, right]
            _tile_zero(6); // C[lower, left]
            _tile_zero(7); // C[lower, right]

            nk_dots_multiply_block_i8_sapphireamx_(
                a, a_stride, b_tiles_base, b_column_left_base, b_column_right_base, row_block_start, valid_rows_count,
                depth_tiles_count, full_depth_tiles_count, depth_remainder, &a_tile_top, &a_tile_bottom);

            // Store accumulators to output (once per output block, not per depth tile)
            if (is_full_row_block) {
                nk_byte_t *c_block = (nk_byte_t *)c + row_block_start * c_stride + col_block_start * sizeof(*c);
                _tile_stored(4, c_block, c_stride);
                _tile_stored(5, c_block + 16 * sizeof(*c), c_stride);
                _tile_stored(6, c_block + 16 * c_stride, c_stride);
                _tile_stored(7, c_block + 16 * c_stride + 16 * sizeof(*c), c_stride);
            }
            else {
                // Slow path: edge row-block needs masked output
                _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
                _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
                _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
                _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
                nk_dots_output2x2_i8_sapphireamx_(
                    &c_accum_buffer, (nk_i32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_block_start,
                    c_stride, valid_rows_count, 32);
            }
        }

        // Handle odd column-tile (single 16-column tile if column_tiles_count is odd)
        if (column_tiles_count % 2 == 1) {
            nk_size_t const column_tile_idx = column_tiles_count - 1;
            nk_size_t const col_start = column_tile_idx * 16;
            nk_size_t const b_column_base = column_tile_idx * depth_tiles_count;
            nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
            nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

            // Use 1 × 2 blocking for single column-tile (2 row-tiles × 1 column-tile)
            nk_dots_state_i8_sapphireamx_t c_high_state, c_low_state;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_i8_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                    depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b64x16_i8_sapphireamx_t const *b_tile =
                    (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                              (b_column_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile->data, 64);

                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_i8_sapphireamx_(&c_high_state,
                                          (nk_i32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_start,
                                          c_stride, rows_in_high_tile, 16);
            if (rows_in_low_tile > 0) {
                nk_dots_store_i8_sapphireamx_(
                    &c_low_state, (nk_i32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + col_start,
                    c_stride, rows_in_low_tile, 16);
            }
        }

        // Handle column-edge (remaining columns < 16) using AMX with partial tiles
        if (column_remainder_count > 0) {
            nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
            nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

            nk_dots_state_i8_sapphireamx_t c_high_state, c_low_state;
            nk_dots_a16x64_i8_sapphireamx_t b_as_a;
            nk_dots_b64x16_i8_sapphireamx_t b_tile;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                // Load A tiles
                nk_dots_load_a_pair_i8_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                    depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                // Load B edge data (row-major: b_edge[row × depth + column]) and pack into B tile
                // Each "row" in edge data corresponds to one output column
                nk_dots_load_a_i8_sapphireamx_(&b_as_a, col_edge_ptr + depth_offset, depth, column_remainder_count,
                                               valid_depth);
                nk_dots_pack_transposed_i8_sapphireamx_(&b_as_a, &b_tile);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile.data, 64);

                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_i8_sapphireamx_(&c_high_state,
                                          (nk_i32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + full_columns,
                                          c_stride, rows_in_high_tile, column_remainder_count);
            if (rows_in_low_tile > 0) {
                nk_dots_store_i8_sapphireamx_(
                    &c_low_state, (nk_i32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + full_columns,
                    c_stride, rows_in_low_tile, column_remainder_count);
            }
        }
    }

    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles from @p depth_base of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_i8_sapphireamx_(nk_i8_t const *vectors, nk_size_t stride, nk_size_t depth,
                                                      nk_size_t depth_base, nk_size_t row_tile, nk_size_t valid_rows,
                                                      nk_size_t col_tile, nk_size_t valid_columns,
                                                      nk_dots_a16x64_i8_sapphireamx_t *a_tiles,
                                                      nk_dots_a16x64_i8_sapphireamx_t *b_src_tiles,
                                                      nk_dots_b64x16_i8_sapphireamx_t *b_tiles) {
    for (int tile_idx = 0; tile_idx < 3; tile_idx++) {
        nk_size_t const depth_start = depth_base + tile_idx * 64;
        nk_size_t const valid_depth = (depth_start + 64 <= depth) ? 64
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_i8_sapphireamx_(                //
            &a_tiles[tile_idx],                        //
            vectors + row_tile * stride + depth_start, //
            stride, valid_rows, valid_depth);

        if (row_tile == col_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_i8_sapphireamx_(&a_tiles[tile_idx], &b_tiles[tile_idx]);
            continue;
        }
        nk_dots_load_a_i8_sapphireamx_(                //
            &b_src_tiles[tile_idx],                    //
            vectors + col_tile * stride + depth_start, //
            stride, valid_columns, valid_depth);
        nk_dots_pack_transposed_i8_sapphireamx_(&b_src_tiles[tile_idx], &b_tiles[tile_idx]);
    }
}

/** I8 Gram upper triangle of @p vectors on AMX tiles, rows @p rows_begin to @p rows_end. */
NUMKONG_INLINE nk_status_t nk_gram_i8_sapphireamx_(                  //
    nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_i32_t *result, nk_size_t result_stride,     //
    nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));

    // Handle row slicing: compute rows [rows_begin, rows_end)
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Round depth up to multiple of 192 (3 tiles × 64 elements)
    nk_size_t const depth_tiles = nk_size_divide_round_up_(depth, 64);
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(depth_tiles, 3);

    nk_dots_a16x64_i8_sapphireamx_t a_tiles[3];
    nk_dots_a16x64_i8_sapphireamx_t b_src_tiles[3];
    nk_dots_b64x16_i8_sapphireamx_t b_tiles[3];
    nk_dots_state_i8_sapphireamx_t state;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);

        for (nk_size_t col_tile = row_tile; col_tile < vector_count; col_tile += 16) {
            nk_size_t const valid_columns = (col_tile + 16 <= vector_count) ? 16 : (vector_count - col_tile);

            nk_dots_init_i8_sapphireamx_(&state);

            for (nk_size_t depth_group_idx = 0; depth_group_idx < depth_tile_groups; depth_group_idx++) {
                nk_size_t const depth_base = depth_group_idx * 192;

                nk_dots_load_gram_i8_sapphireamx_(vectors, stride, depth, depth_base, row_tile, valid_rows, col_tile,
                                                  valid_columns, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_i8_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_dots_symmetric_store_sapphireamx_(                                                       //
                state.data, (nk_i32_t *)nk_advance_bytes_(result, row_tile * result_stride) + col_tile, //
                result_stride, valid_rows, valid_columns, col_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion Signed Integers

#pragma region Unsigned Integers

/** Loads @p rows_in_high_tile rows of A from @p row_block_start into @p a_tile_top and the
 *  @p rows_in_low_tile rows 16 below them into @p a_tile_bottom, each over the @p valid_depth
 *  values that start at @p depth_offset. */
NUMKONG_INLINE void nk_dots_load_a_pair_u8_sapphireamx_(nk_dots_a16x64_u8_sapphireamx_t *a_tile_top,
                                                        nk_dots_a16x64_u8_sapphireamx_t *a_tile_bottom,
                                                        nk_u8_t const *a, nk_size_t a_stride, nk_size_t row_block_start,
                                                        nk_size_t depth_offset, nk_size_t rows_in_high_tile,
                                                        nk_size_t rows_in_low_tile, nk_size_t valid_depth) {
    nk_dots_load_a_u8_sapphireamx_(a_tile_top, a + row_block_start * a_stride + depth_offset, a_stride,
                                   rows_in_high_tile, valid_depth);
    if (rows_in_low_tile > 0)
        nk_dots_load_a_u8_sapphireamx_(a_tile_bottom, a + (row_block_start + 16) * a_stride + depth_offset, a_stride,
                                       rows_in_low_tile, valid_depth);
}

/** Adds the products of the 32 rows of A from @p row_block_start, @p valid_rows_count of them real,
 *  with the packed column tiles from @p b_column_left_base and @p b_column_right_base to TMM4-7
 *  over the whole depth: a full row block loads A in place, one depth tile ahead of the products,
 *  and an edge one through @p a_tile_top and @p a_tile_bottom. */
NUMKONG_INLINE void nk_dots_multiply_block_u8_sapphireamx_(nk_u8_t const *a, nk_size_t a_stride,
                                                           nk_u8_t const *b_tiles_base, nk_size_t b_column_left_base,
                                                           nk_size_t b_column_right_base, nk_size_t row_block_start,
                                                           nk_size_t valid_rows_count, nk_size_t depth_tiles_count,
                                                           nk_size_t full_depth_tiles_count, nk_size_t depth_remainder,
                                                           nk_dots_a16x64_u8_sapphireamx_t *a_tile_top,
                                                           nk_dots_a16x64_u8_sapphireamx_t *a_tile_bottom) {
    nk_size_t const tile_depth = 64, tile_size = 1024;
    nk_size_t const is_full_row_block = (valid_rows_count == 32);

    // Fast path: full row-block with full depth-tiles → direct A load with 2-deep pipelining
    if (is_full_row_block && full_depth_tiles_count > 0) {
        nk_u8_t const *a_top_base = a + row_block_start * a_stride;
        nk_u8_t const *a_bottom_base = a + (row_block_start + 16) * a_stride;

        nk_dots_b64x16_u8_sapphireamx_t const *b_tile_left =
            (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base + b_column_left_base * tile_size);
        nk_dots_b64x16_u8_sapphireamx_t const *b_tile_right =
            (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base + b_column_right_base * tile_size);

        // Prologue: load first depth tile into TMM0-3
        _tile_loadd(0, a_top_base, a_stride);
        _tile_loadd(1, a_bottom_base, a_stride);
        _tile_loadd(2, b_tile_left->data, 64);
        _tile_loadd(3, b_tile_right->data, 64);

        // Main loop: 2-deep software pipelining (compute current while loading next)
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < full_depth_tiles_count - 1; depth_tile_idx++) {
            nk_size_t const next_depth_offset = (depth_tile_idx + 1) * tile_depth;

            _tile_dpbuud(4, 0, 2);
            _tile_dpbuud(5, 0, 3);
            _tile_dpbuud(6, 1, 2);
            _tile_dpbuud(7, 1, 3);

            _tile_loadd(0, a_top_base + next_depth_offset, a_stride);
            _tile_loadd(1, a_bottom_base + next_depth_offset, a_stride);
            b_tile_left = (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base +
                                                                    (b_column_left_base + depth_tile_idx + 1) *
                                                                        tile_size);
            b_tile_right = (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base +
                                                                     (b_column_right_base + depth_tile_idx + 1) *
                                                                         tile_size);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);
        }

        // Epilogue: final depth tile (no next to load)
        _tile_dpbuud(4, 0, 2);
        _tile_dpbuud(5, 0, 3);
        _tile_dpbuud(6, 1, 2);
        _tile_dpbuud(7, 1, 3);

        // Handle partial depth-tile (if any) with buffered load
        if (depth_remainder > 0) {
            nk_size_t const depth_offset = full_depth_tiles_count * tile_depth;

            nk_dots_load_a_u8_sapphireamx_(a_tile_top, a_top_base + depth_offset, a_stride, 16, depth_remainder);
            nk_dots_load_a_u8_sapphireamx_(a_tile_bottom, a_bottom_base + depth_offset, a_stride, 16, depth_remainder);

            b_tile_left = (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base +
                                                                    (b_column_left_base + full_depth_tiles_count) *
                                                                        tile_size);
            b_tile_right = (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base +
                                                                     (b_column_right_base + full_depth_tiles_count) *
                                                                         tile_size);

            _tile_loadd(0, a_tile_top->data, 64);
            _tile_loadd(1, a_tile_bottom->data, 64);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);

            _tile_dpbuud(4, 0, 2);
            _tile_dpbuud(5, 0, 3);
            _tile_dpbuud(6, 1, 2);
            _tile_dpbuud(7, 1, 3);
        }
    }
    // Full row-block but only partial depth tile (depth < tile_depth)
    else if (is_full_row_block) {
        nk_u8_t const *a_top_base = a + row_block_start * a_stride;
        nk_u8_t const *a_bottom_base = a + (row_block_start + 16) * a_stride;

        nk_dots_load_a_u8_sapphireamx_(a_tile_top, a_top_base, a_stride, 16, depth_remainder);
        nk_dots_load_a_u8_sapphireamx_(a_tile_bottom, a_bottom_base, a_stride, 16, depth_remainder);

        nk_dots_b64x16_u8_sapphireamx_t const *b_tile_left =
            (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base + b_column_left_base * tile_size);
        nk_dots_b64x16_u8_sapphireamx_t const *b_tile_right =
            (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base + b_column_right_base * tile_size);

        _tile_loadd(0, a_tile_top->data, 64);
        _tile_loadd(1, a_tile_bottom->data, 64);
        _tile_loadd(2, b_tile_left->data, 64);
        _tile_loadd(3, b_tile_right->data, 64);

        _tile_dpbuud(4, 0, 2);
        _tile_dpbuud(5, 0, 3);
        _tile_dpbuud(6, 1, 2);
        _tile_dpbuud(7, 1, 3);
    }
    // Slow path: edge row-block → always use buffered load
    else {
        nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
        nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
            nk_size_t const depth_offset = depth_tile_idx * tile_depth;
            nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

            nk_dots_load_a_pair_u8_sapphireamx_(a_tile_top, a_tile_bottom, a, a_stride, row_block_start, depth_offset,
                                                rows_in_high_tile, rows_in_low_tile, valid_depth);

            nk_dots_b64x16_u8_sapphireamx_t const *b_tile_left =
                (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base +
                                                          (b_column_left_base + depth_tile_idx) * tile_size);
            nk_dots_b64x16_u8_sapphireamx_t const *b_tile_right =
                (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base +
                                                          (b_column_right_base + depth_tile_idx) * tile_size);

            _tile_loadd(0, a_tile_top->data, 64);
            _tile_loadd(1, a_tile_bottom->data, 64);
            _tile_loadd(2, b_tile_left->data, 64);
            _tile_loadd(3, b_tile_right->data, 64);

            _tile_dpbuud(4, 0, 2);
            _tile_dpbuud(5, 0, 3);
            _tile_dpbuud(6, 1, 2);
            _tile_dpbuud(7, 1, 3);
        }
    }
}

/** U8 GEMM of @p a rows against pre-packed B columns into U32 @p c,on AMX tiles.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_u8_sapphireamx_( //
    nk_u8_t const *a, void const *b_packed, nk_u32_t *c,   //
    nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
    nk_size_t column_first, nk_size_t column_end) {
    // Parse packed B header
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != column_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const column_tiles_count = (nk_min_of_two(column_end, header->full_column_tiles * 16) - column_first) /
                                         16;
    nk_size_t const depth_tiles_count = header->full_depth_tiles;
    nk_size_t const column_remainder_count = column_end > header->full_column_tiles * 16
                                                 ? header->column_remainder_count
                                                 : 0;

    // Packed B data regions
    nk_u8_t const *b_tiles_base = (nk_u8_t const *)nk_advance_bytes_const_(
        b_packed, sizeof(nk_dots_amx_packed_header_t) + column_first / 16 * depth_tiles_count * 1024);
    nk_u8_t const *col_edge_ptr = (nk_u8_t const *)nk_advance_bytes_const_(b_packed, header->column_edge_offset);

    // Tile dimensions
    nk_size_t const tile_depth = 64;  // depth elements per U8 tile
    nk_size_t const tile_size = 1024; // bytes per packed tile
    nk_size_t const full_columns = column_tiles_count * 16;

    // Block counts (32 × 32 output blocks = 2 × 2 tiles)
    nk_size_t const row_blocks_count = nk_size_divide_round_up_(rows, 32);
    nk_size_t const col_blocks_count = column_tiles_count / 2;

    if (depth_tiles_count == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, column_end - column_first, c_stride);
        return nk_success_k;
    }

    // Tile buffers for A (only used for edge tiles)
    nk_dots_a16x64_u8_sapphireamx_t a_tile_top, a_tile_bottom;
    nk_dots_state2x2_u8_sapphireamx_t c_accum_buffer;

    // Precompute: number of full depth-tiles
    nk_size_t const full_depth_tiles_count = depth / tile_depth;
    nk_size_t const depth_remainder = depth % tile_depth;

    nk_amx_tile_configure_sapphireamx_();

    // Process all 32 × 32 row × column blocks
    for (nk_size_t row_block_idx = 0; row_block_idx < row_blocks_count; row_block_idx++) {
        nk_size_t const row_block_start = row_block_idx * 32;
        nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
        nk_size_t const is_full_row_block = (valid_rows_count == 32);

        // Process full column-blocks (pairs of 16-column tiles = 32 columns)
        for (nk_size_t column_block_idx = 0; column_block_idx < col_blocks_count; column_block_idx++) {
            nk_size_t const col_block_start = column_block_idx * 32;

            // B tile base indices
            nk_size_t const b_column_left_base = (column_block_idx * 2) * depth_tiles_count;
            nk_size_t const b_column_right_base = (column_block_idx * 2 + 1) * depth_tiles_count;

            // Zero accumulators (TMM4-7 stay resident across entire depth loop)
            _tile_zero(4);
            _tile_zero(5);
            _tile_zero(6);
            _tile_zero(7);

            nk_dots_multiply_block_u8_sapphireamx_(
                a, a_stride, b_tiles_base, b_column_left_base, b_column_right_base, row_block_start, valid_rows_count,
                depth_tiles_count, full_depth_tiles_count, depth_remainder, &a_tile_top, &a_tile_bottom);

            // Store accumulators to output (once per output block, not per depth tile)
            if (is_full_row_block) {
                nk_byte_t *c_block = (nk_byte_t *)c + row_block_start * c_stride + col_block_start * sizeof(*c);
                _tile_stored(4, c_block, c_stride);
                _tile_stored(5, c_block + 16 * sizeof(*c), c_stride);
                _tile_stored(6, c_block + 16 * c_stride, c_stride);
                _tile_stored(7, c_block + 16 * c_stride + 16 * sizeof(*c), c_stride);
            }
            else {
                _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
                _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
                _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
                _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
                nk_dots_output2x2_u8_sapphireamx_(
                    &c_accum_buffer, (nk_u32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_block_start,
                    c_stride, valid_rows_count, 32);
            }
        }

        // Handle odd column-tile (single 16-column tile if column_tiles_count is odd)
        if (column_tiles_count % 2 == 1) {
            nk_size_t const column_tile_idx = column_tiles_count - 1;
            nk_size_t const col_start = column_tile_idx * 16;
            nk_size_t const b_column_base = column_tile_idx * depth_tiles_count;
            nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
            nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

            nk_dots_state_u8_sapphireamx_t c_high_state, c_low_state;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_u8_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                    depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b64x16_u8_sapphireamx_t const *b_tile =
                    (nk_dots_b64x16_u8_sapphireamx_t const *)(b_tiles_base +
                                                              (b_column_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile->data, 64);

                _tile_dpbuud(4, 0, 2);
                _tile_dpbuud(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_u8_sapphireamx_(&c_high_state,
                                          (nk_u32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_start,
                                          c_stride, rows_in_high_tile, 16);
            if (rows_in_low_tile > 0) {
                nk_dots_store_u8_sapphireamx_(
                    &c_low_state, (nk_u32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + col_start,
                    c_stride, rows_in_low_tile, 16);
            }
        }

        // Handle column-edge (remaining columns < 16) using AMX with partial tiles
        if (column_remainder_count > 0) {
            nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
            nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

            nk_dots_state_u8_sapphireamx_t c_high_state, c_low_state;
            nk_dots_a16x64_u8_sapphireamx_t b_as_a;
            nk_dots_b64x16_u8_sapphireamx_t b_tile;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_u8_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                    depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_load_a_u8_sapphireamx_(&b_as_a, col_edge_ptr + depth_offset, depth, column_remainder_count,
                                               valid_depth);
                nk_dots_pack_transposed_u8_sapphireamx_(&b_as_a, &b_tile);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile.data, 64);

                _tile_dpbuud(4, 0, 2);
                _tile_dpbuud(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_u8_sapphireamx_(&c_high_state,
                                          (nk_u32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + full_columns,
                                          c_stride, rows_in_high_tile, column_remainder_count);
            if (rows_in_low_tile > 0) {
                nk_dots_store_u8_sapphireamx_(
                    &c_low_state, (nk_u32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + full_columns,
                    c_stride, rows_in_low_tile, column_remainder_count);
            }
        }
    }

    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles from @p depth_base of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_u8_sapphireamx_(nk_u8_t const *vectors, nk_size_t stride, nk_size_t depth,
                                                      nk_size_t depth_base, nk_size_t row_tile, nk_size_t valid_rows,
                                                      nk_size_t col_tile, nk_size_t valid_columns,
                                                      nk_dots_a16x64_u8_sapphireamx_t *a_tiles,
                                                      nk_dots_a16x64_u8_sapphireamx_t *b_src_tiles,
                                                      nk_dots_b64x16_u8_sapphireamx_t *b_tiles) {
    for (int tile_idx = 0; tile_idx < 3; tile_idx++) {
        nk_size_t const depth_start = depth_base + tile_idx * 64;
        nk_size_t const valid_depth = (depth_start + 64 <= depth) ? 64
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_u8_sapphireamx_(                //
            &a_tiles[tile_idx],                        //
            vectors + row_tile * stride + depth_start, //
            stride, valid_rows, valid_depth);

        if (row_tile == col_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_u8_sapphireamx_(&a_tiles[tile_idx], &b_tiles[tile_idx]);
            continue;
        }
        nk_dots_load_a_u8_sapphireamx_(                //
            &b_src_tiles[tile_idx],                    //
            vectors + col_tile * stride + depth_start, //
            stride, valid_columns, valid_depth);
        nk_dots_pack_transposed_u8_sapphireamx_(&b_src_tiles[tile_idx], &b_tiles[tile_idx]);
    }
}

/** U8 Gram upper triangle of @p vectors on AMX tiles, rows @p rows_begin to @p rows_end. */
NUMKONG_INLINE nk_status_t nk_gram_u8_sapphireamx_(                  //
    nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_u32_t *result, nk_size_t result_stride,     //
    nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));

    // Handle row slicing: compute rows [rows_begin, rows_end)
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Round depth up to multiple of 192 (3 tiles × 64 elements)
    nk_size_t const depth_tiles = nk_size_divide_round_up_(depth, 64);
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(depth_tiles, 3);

    nk_dots_a16x64_u8_sapphireamx_t a_tiles[3];
    nk_dots_a16x64_u8_sapphireamx_t b_src_tiles[3];
    nk_dots_b64x16_u8_sapphireamx_t b_tiles[3];
    nk_dots_state_u8_sapphireamx_t state;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);

        for (nk_size_t col_tile = row_tile; col_tile < vector_count; col_tile += 16) {
            nk_size_t const valid_columns = (col_tile + 16 <= vector_count) ? 16 : (vector_count - col_tile);

            nk_dots_init_u8_sapphireamx_(&state);

            for (nk_size_t depth_group_idx = 0; depth_group_idx < depth_tile_groups; depth_group_idx++) {
                nk_size_t const depth_base = depth_group_idx * 192;

                nk_dots_load_gram_u8_sapphireamx_(vectors, stride, depth, depth_base, row_tile, valid_rows, col_tile,
                                                  valid_columns, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_u8_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_dots_symmetric_store_sapphireamx_(                                                       //
                state.data, (nk_u32_t *)nk_advance_bytes_(result, row_tile * result_stride) + col_tile, //
                result_stride, valid_rows, valid_columns, col_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion Unsigned Integers

/*  FP8 rows and block-scaled rows reach the AMX units as BF16, which holds every E4M3 and E5M2
 *  value and every block-scaled element times its scale exactly: an E2M1 value times a UE4M3
 *  scale needs 6 significant bits of BF16's 8, and the MX scales are powers of two, so only
 *  products leaving BF16's exponent range, beyond 2^±126, round. Each such dtype widens its own
 *  rows and runs its own GEMM, Gram and pack around the dtype-free tile helpers below. */
#pragma region Through BF16

/** Byte mask of the first @p valid of 32 elements. */
NUMKONG_INLINE __mmask32 nk_dots_valid_mask_bf16_sapphireamx_(nk_size_t valid) {
    return valid >= 32 ? 0xFFFFFFFFu : ((__mmask32)1 << valid) - 1;
}

/** 16 floats whose low halves are zero, as BF16. */
NUMKONG_INLINE __m256i nk_f32x16_to_exact_bf16x16_sapphireamx_(__m512 values_f32x16) {
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(values_f32x16), 16));
}

/** Two halves of 16 values, each times its own scale, as 32 BF16. */
NUMKONG_INLINE __m512i nk_scaled_halves_to_bf16x32_sapphireamx_(__m512 low_f32x16, __m512 high_f32x16,
                                                                nk_f32_t low_scale, nk_f32_t high_scale) {
    __m256i const low_bf16x16 = nk_f32x16_to_exact_bf16x16_sapphireamx_(
        _mm512_mul_ps(low_f32x16, _mm512_set1_ps(low_scale)));
    __m256i const high_bf16x16 = nk_f32x16_to_exact_bf16x16_sapphireamx_(
        _mm512_mul_ps(high_f32x16, _mm512_set1_ps(high_scale)));
    return _mm512_inserti64x4(_mm512_castsi256_si512(low_bf16x16), high_bf16x16, 1);
}

NUMKONG_INLINE nk_f32_t nk_ue8m0_scale_sapphireamx_(nk_ue8m0_t const *scales, nk_size_t block) {
    nk_f32_t scale;
    nk_ue8m0_to_f32_serial_(scales + block, &scale);
    return scale;
}

NUMKONG_INLINE nk_f32_t nk_ue4m3_scale_sapphireamx_(nk_ue4m3_t const *scales, nk_size_t block) {
    nk_f32_t scale;
    nk_ue4m3_to_f32_serial_(scales + block, &scale);
    return scale;
}

/** The 16 values per half of 32 E2M1 elements from @p first of row @p row, zero past @p valid. */
NUMKONG_INLINE void nk_e2m1x32_to_f32x16x2_sapphireamx_(nk_e2m1x2_t const *values, nk_size_t stride, nk_size_t row,
                                                        nk_size_t first, nk_size_t valid, __m512 *low_f32x16,
                                                        __m512 *high_f32x16) {
    __m128i const bytes_u8x16 = _mm_maskz_loadu_epi8((__mmask16)((1u << ((valid + 1) / 2)) - 1),
                                                     values + row * stride + first / 2);
    *low_f32x16 = nk_e2m1x16_to_f32x16_skylake_(bytes_u8x16);
    *high_f32x16 = nk_e2m1x16_to_f32x16_skylake_(_mm_srli_si128(bytes_u8x16, 8));
}

/** The squares of 32 BF16, added to @p sum_f32x16 in F32. */
NUMKONG_INLINE __m512 nk_dots_sumsq_step_bf16x32_sapphireamx_(__m512 sum_f32x16, __m512i widened_bf16x32) {
    __m512 const low_f32x16 = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(widened_bf16x32)), 16));
    __m512 const high_f32x16 = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(widened_bf16x32, 1)), 16));
    return _mm512_fmadd_ps(low_f32x16, low_f32x16, _mm512_fmadd_ps(high_f32x16, high_f32x16, sum_f32x16));
}

NUMKONG_INLINE nk_dots_b32x16_bf16_sapphireamx_t const *nk_dots_b_tile_bf16_sapphireamx_(nk_bf16_t const *b_tiles,
                                                                                         nk_size_t tile_index) {
    return (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles + tile_index * 512);
}

NUMKONG_INLINE nk_f32_t const *nk_dots_packed_norms_bf16_sapphireamx_(void const *b_packed) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    return (nk_f32_t const *)nk_advance_bytes_const_(b_packed, header->norms_byte_offset);
}

NUMKONG_INLINE void nk_dots_zero_2x2_bf16_sapphireamx_(void) {
    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);
}

NUMKONG_INLINE void nk_dots_zero_2x1_bf16_sapphireamx_(void) {
    _tile_zero(4);
    _tile_zero(6);
}

/** One depth step of two A tiles against two B tiles into TMM4-7. */
NUMKONG_INLINE void nk_dots_update_2x2_bf16_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_top,
                                                         nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_bottom,
                                                         nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_left,
                                                         nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_right) {
    _tile_loadd(0, a_tile_top->data, 64);
    _tile_loadd(1, a_tile_bottom->data, 64);
    _tile_loadd(2, b_tile_left->data, 64);
    _tile_loadd(3, b_tile_right->data, 64);

    _tile_dpbf16ps(4, 0, 2);
    _tile_dpbf16ps(5, 0, 3);
    _tile_dpbf16ps(6, 1, 2);
    _tile_dpbf16ps(7, 1, 3);
}

/** One depth step of two A tiles against one B tile into TMM4 and TMM6. */
NUMKONG_INLINE void nk_dots_update_2x1_bf16_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_top,
                                                         nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_bottom,
                                                         nk_dots_b32x16_bf16_sapphireamx_t const *b_tile) {
    _tile_loadd(0, a_tile_top->data, 64);
    _tile_loadd(1, a_tile_bottom->data, 64);
    _tile_loadd(2, b_tile->data, 64);

    _tile_dpbf16ps(4, 0, 2);
    _tile_dpbf16ps(6, 1, 2);
}

/** One depth step of two A tiles against the BF16 column-edge rows at @p depth_offset, which are
 *  transposed into a B tile first. */
NUMKONG_INLINE void nk_dots_update_edge_bf16_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_top,
                                                          nk_dots_a16x32_bf16_sapphireamx_t const *a_tile_bottom,
                                                          nk_bf16_t const *column_edge, nk_size_t depth_offset,
                                                          nk_size_t depth, nk_size_t column_remainder_count,
                                                          nk_size_t valid_depth) {
    nk_dots_a16x32_bf16_sapphireamx_t b_as_a;
    nk_dots_b32x16_bf16_sapphireamx_t b_tile;
    nk_dots_load_a_bf16_sapphireamx_(&b_as_a, column_edge + depth_offset, depth * sizeof(nk_bf16_t),
                                     column_remainder_count, valid_depth);
    nk_dots_pack_transposed_bf16_sapphireamx_(&b_as_a, &b_tile);
    nk_dots_update_2x1_bf16_sapphireamx_(a_tile_top, a_tile_bottom, &b_tile);
}

/** Stores TMM4-7 as a 32 × 32 block of F32 at @p c_block, clipped to @p valid_rows_count rows. */
NUMKONG_INLINE void nk_dots_store_block_bf16_sapphireamx_(nk_f32_t *c_block, nk_size_t c_stride,
                                                          nk_size_t valid_rows_count) {
    if (valid_rows_count == 32) {
        _tile_stored(4, c_block, c_stride);
        _tile_stored(5, c_block + 16, c_stride);
        _tile_stored(6, (nk_byte_t *)c_block + 16 * c_stride, c_stride);
        _tile_stored(7, (nk_byte_t *)c_block + 16 * c_stride + 16 * sizeof(*c_block), c_stride);
    }
    else {
        nk_dots_state2x2_bf16_sapphireamx_t c_accum_buffer;
        _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
        _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
        _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
        _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
        nk_dots_output2x2_bf16_sapphireamx_(&c_accum_buffer, c_block, c_stride, valid_rows_count, 32);
    }
}

/** Stores TMM4 and TMM6 as up to 16 columns of F32 at @p c_column, the high and low tiles clipped
 *  to their row counts. */
NUMKONG_INLINE void nk_dots_store_column_bf16_sapphireamx_(nk_f32_t *c_column, nk_size_t c_stride,
                                                           nk_size_t rows_in_high_tile, nk_size_t rows_in_low_tile,
                                                           nk_size_t columns) {
    nk_dots_state_bf16_sapphireamx_t c_high_state, c_low_state;
    _tile_stored(4, c_high_state.data, 64);
    _tile_stored(6, c_low_state.data, 64);

    nk_dots_store_bf16_sapphireamx_(&c_high_state, c_column, c_stride, rows_in_high_tile, columns);
    if (rows_in_low_tile > 0)
        nk_dots_store_bf16_sapphireamx_(&c_low_state, (nk_f32_t *)nk_advance_bytes_(c_column, 16 * c_stride), c_stride,
                                        rows_in_low_tile, columns);
}

/** Transposes a widened 16 × 32 BF16 tile into the B tile layout at @p tile_output. */
NUMKONG_INLINE void nk_dots_pack_tile_bf16_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t const *source_tile,
                                                        nk_bf16_t *tile_output) {
    nk_dots_b32x16_bf16_sapphireamx_t transposed_tile;
    nk_dots_pack_transposed_bf16_sapphireamx_(source_tile, &transposed_tile);
    for (nk_size_t i = 0; i < 512 * sizeof(nk_bf16_t); i += 64)
        _mm512_storeu_si512((char *)tile_output + i, _mm512_load_si512((char const *)&transposed_tile + i));
}

/*  Block-scaled packs stay compact: per-column norms, rebasing exponents and spreads padded to
 *  whole tiles, then one record per 16 columns and 32 or 64 depths holding codes in tile order and
 *  their block scales. GEMMs widen a pair of B column tiles per depth chunk on the stack, between
 *  the products of the previous pair, and reuse it for every A row block of a panel. */
enum {
    nk_dots_scaled_panel_tiles_sapphireamx_k = 8,
    nk_dots_scaled_chunk_tiles_sapphireamx_k = 16,
};

/** Bytes a block-scaled pack of @p column_count columns takes, with records of @p record_bytes
 *  covering @p record_depth depths each. */
NUMKONG_INLINE nk_size_t nk_dots_scaled_bytes_sapphireamx_(nk_size_t column_count, nk_size_t depth,
                                                           nk_size_t record_depth, nk_size_t record_bytes) {
    nk_size_t const padded = nk_size_round_up_to_multiple_(column_count, 16);
    return sizeof(nk_dots_amx_packed_header_t) + padded * 3 * sizeof(nk_i32_t) +
           padded / 16 * nk_size_divide_round_up_(depth, record_depth) * record_bytes;
}

/** The arrays of a block-scaled pack: norms, exponents and spreads, then the records of each
 *  column tile, deepest last. */
typedef struct nk_dots_scaled_view_sapphireamx_t {
    nk_f32_t *norms;
    nk_i32_t *exponents;
    nk_i32_t *spreads;
    nk_u8_t *records;
    nk_size_t padded;
    nk_size_t depth_records;
    nk_size_t record_bytes;
} nk_dots_scaled_view_sapphireamx_t;

NUMKONG_INLINE nk_dots_scaled_view_sapphireamx_t nk_dots_scaled_view_sapphireamx_(
    void const *b_packed, nk_size_t column_count, nk_size_t depth, nk_size_t record_depth, nk_size_t record_bytes) {
    nk_dots_scaled_view_sapphireamx_t view;
    view.padded = nk_size_round_up_to_multiple_(column_count, 16);
    view.depth_records = nk_size_divide_round_up_(depth, record_depth);
    view.record_bytes = record_bytes;
    view.norms = (nk_f32_t *)nk_advance_bytes_const_(b_packed, sizeof(nk_dots_amx_packed_header_t));
    view.exponents = (nk_i32_t *)(view.norms + view.padded);
    view.spreads = view.exponents + view.padded;
    view.records = (nk_u8_t *)(view.spreads + view.padded);
    return view;
}

/** The columns of @p view from @p column_first, a multiple of 16, up to @p column_end. */
NUMKONG_INLINE nk_dots_scaled_view_sapphireamx_t nk_dots_scaled_window_sapphireamx_(
    nk_dots_scaled_view_sapphireamx_t view, nk_size_t column_first, nk_size_t column_end) {
    view.norms += column_first, view.exponents += column_first, view.spreads += column_first;
    view.records += column_first / 16 * view.depth_records * view.record_bytes;
    view.padded = nk_size_round_up_to_multiple_(column_end, 16) - column_first;
    return view;
}

/** Writes the header of a block-scaled pack, from the call packing column 0. */
NUMKONG_INLINE void nk_dots_scaled_header_sapphireamx_(void *b_packed, nk_f32_t tensor_scale, nk_size_t column_count,
                                                       nk_size_t depth, nk_size_t columns_begin) {
    if (columns_begin != 0) return;
    nk_dots_amx_packed_header_t *header = (nk_dots_amx_packed_header_t *)b_packed;
    _mm512_storeu_si512(header, _mm512_setzero_si512());
    header->tensor_scale = tensor_scale;
    header->columns = (nk_u32_t)column_count;
    header->depth = (nk_u32_t)depth;
    header->full_column_tiles = (nk_u32_t)nk_size_divide_round_up_(column_count, 16);
    header->full_depth_tiles = (nk_u32_t)nk_size_divide_round_up_(depth, 32);
}

/** The widest spread in the pack's @p padded columns. */
NUMKONG_INLINE nk_i32_t nk_dots_scaled_spread_max_sapphireamx_(nk_i32_t const *spreads, nk_size_t padded) {
    __m512i spread_max_i32x16 = _mm512_setzero_si512();
    for (nk_size_t column = 0; column < padded; column += 16)
        spread_max_i32x16 = _mm512_max_epi32(spread_max_i32x16, _mm512_loadu_si512(spreads + column));
    return _mm512_reduce_max_epi32(spread_max_i32x16);
}

/** Zeros the per-column arrays of @p view past @p column_count, which the epilogues read four
 *  columns at a time. */
NUMKONG_INLINE void nk_dots_scaled_pad_sapphireamx_(nk_dots_scaled_view_sapphireamx_t const *view,
                                                    nk_size_t column_count) {
    if (column_count == view->padded) return;
    __mmask16 const padding_m16 = (__mmask16)(0xFFFFu << (column_count % 16));
    nk_size_t const tile_start = column_count / 16 * 16;
    _mm512_mask_storeu_ps(view->norms + tile_start, padding_m16, _mm512_setzero_ps());
    _mm512_mask_storeu_epi32(view->exponents + tile_start, padding_m16, _mm512_setzero_si512());
    _mm512_mask_storeu_epi32(view->spreads + tile_start, padding_m16, _mm512_setzero_si512());
}

/** Transposes 16 rows of 16 bytes, four rows per register, into 16 columns, four per register. */
NUMKONG_INLINE void nk_dots_transpose_b8x16x16_sapphireamx_(__m512i rows_u8x64[4]) {
    nk_align_(64) static nk_u8_t const first[64] = {0, 16, 32, 48, 64, 80, 96,  112, 1, 17, 33, 49, 65, 81, 97,  113,
                                                    2, 18, 34, 50, 66, 82, 98,  114, 3, 19, 35, 51, 67, 83, 99,  115,
                                                    4, 20, 36, 52, 68, 84, 100, 116, 5, 21, 37, 53, 69, 85, 101, 117,
                                                    6, 22, 38, 54, 70, 86, 102, 118, 7, 23, 39, 55, 71, 87, 103, 119};
    nk_align_(64) static nk_u8_t const second[64] = {0,  1,  2,  3,  4,  5,  6,  7,  64, 65, 66, 67, 68, 69, 70, 71,
                                                     8,  9,  10, 11, 12, 13, 14, 15, 72, 73, 74, 75, 76, 77, 78, 79,
                                                     16, 17, 18, 19, 20, 21, 22, 23, 80, 81, 82, 83, 84, 85, 86, 87,
                                                     24, 25, 26, 27, 28, 29, 30, 31, 88, 89, 90, 91, 92, 93, 94, 95};
    __m512i const first_low_u8x64 = _mm512_load_si512(first);
    __m512i const first_high_u8x64 = _mm512_add_epi8(first_low_u8x64, _mm512_set1_epi8(8));
    __m512i const second_low_u8x64 = _mm512_load_si512(second);
    __m512i const second_high_u8x64 = _mm512_add_epi8(second_low_u8x64, _mm512_set1_epi8(32));
    __m512i const top_low_u8x64 = _mm512_permutex2var_epi8(rows_u8x64[0], first_low_u8x64, rows_u8x64[1]);
    __m512i const top_high_u8x64 = _mm512_permutex2var_epi8(rows_u8x64[0], first_high_u8x64, rows_u8x64[1]);
    __m512i const bottom_low_u8x64 = _mm512_permutex2var_epi8(rows_u8x64[2], first_low_u8x64, rows_u8x64[3]);
    __m512i const bottom_high_u8x64 = _mm512_permutex2var_epi8(rows_u8x64[2], first_high_u8x64, rows_u8x64[3]);
    rows_u8x64[0] = _mm512_permutex2var_epi8(top_low_u8x64, second_low_u8x64, bottom_low_u8x64);
    rows_u8x64[1] = _mm512_permutex2var_epi8(top_low_u8x64, second_high_u8x64, bottom_low_u8x64);
    rows_u8x64[2] = _mm512_permutex2var_epi8(top_high_u8x64, second_low_u8x64, bottom_high_u8x64);
    rows_u8x64[3] = _mm512_permutex2var_epi8(top_high_u8x64, second_high_u8x64, bottom_high_u8x64);
}

/** Transposes 16 rows of 16 words, two rows per register, into 16 columns, two per register. */
NUMKONG_INLINE void nk_dots_transpose_b16x16x16_sapphireamx_(__m512i rows_u16x32[8]) {
    nk_align_(64) static nk_u16_t const first[32] = {0, 16, 32, 48, 1, 17, 33, 49, 2, 18, 34, 50, 3, 19, 35, 51,
                                                     4, 20, 36, 52, 5, 21, 37, 53, 6, 22, 38, 54, 7, 23, 39, 55};
    nk_align_(64) static nk_u16_t const second[32] = {0, 1, 2,  3,  32, 33, 34, 35, 4,  5,  6,  7,  36, 37, 38, 39,
                                                      8, 9, 10, 11, 40, 41, 42, 43, 12, 13, 14, 15, 44, 45, 46, 47};
    nk_align_(64) static nk_u16_t const third[32] = {0, 1, 2,  3,  4,  5,  6,  7,  32, 33, 34, 35, 36, 37, 38, 39,
                                                     8, 9, 10, 11, 12, 13, 14, 15, 40, 41, 42, 43, 44, 45, 46, 47};
    __m512i const first_low_u16x32 = _mm512_load_si512(first);
    __m512i const first_high_u16x32 = _mm512_add_epi16(first_low_u16x32, _mm512_set1_epi16(8));
    __m512i const second_low_u16x32 = _mm512_load_si512(second);
    __m512i const second_high_u16x32 = _mm512_add_epi16(second_low_u16x32, _mm512_set1_epi16(16));
    __m512i const third_low_u16x32 = _mm512_load_si512(third);
    __m512i const third_high_u16x32 = _mm512_add_epi16(third_low_u16x32, _mm512_set1_epi16(16));
    __m512i quarters_u16x32[8], halves_u16x32[8];
    for (nk_size_t pair = 0; pair < 4; pair++) {
        quarters_u16x32[2 * pair] = _mm512_permutex2var_epi16(rows_u16x32[2 * pair], first_low_u16x32,
                                                              rows_u16x32[2 * pair + 1]);
        quarters_u16x32[2 * pair + 1] = _mm512_permutex2var_epi16(rows_u16x32[2 * pair], first_high_u16x32,
                                                                  rows_u16x32[2 * pair + 1]);
    }
    for (nk_size_t half = 0; half < 2; half++)
        for (nk_size_t side = 0; side < 2; side++) {
            __m512i const upper_u16x32 = quarters_u16x32[4 * half + side],
                          lower_u16x32 = quarters_u16x32[4 * half + 2 + side];
            halves_u16x32[4 * half + 2 * side] = _mm512_permutex2var_epi16(upper_u16x32, second_low_u16x32,
                                                                           lower_u16x32);
            halves_u16x32[4 * half + 2 * side + 1] = _mm512_permutex2var_epi16(upper_u16x32, second_high_u16x32,
                                                                               lower_u16x32);
        }
    for (nk_size_t group = 0; group < 4; group++) {
        rows_u16x32[2 * group] = _mm512_permutex2var_epi16(halves_u16x32[group], third_low_u16x32,
                                                           halves_u16x32[4 + group]);
        rows_u16x32[2 * group + 1] = _mm512_permutex2var_epi16(halves_u16x32[group], third_high_u16x32,
                                                               halves_u16x32[4 + group]);
    }
}

/** Loads 16 rows of 16 bytes @p stride apart, zeros past @p valid_rows rows and @p valid_bytes
 *  bytes, four rows per register. */
NUMKONG_INLINE void nk_dots_load_b8x16x16_sapphireamx_(__m512i rows_u8x64[4], nk_u8_t const *source, nk_size_t stride,
                                                       nk_size_t valid_rows, nk_size_t valid_bytes) {
    __mmask16 const bytes_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)valid_bytes);
    for (nk_size_t quarter = 0; quarter < 4; quarter++) {
        nk_b512_vec_t quarter_vec;
        for (nk_size_t row = 0; row < 4; row++) {
            nk_size_t const index = quarter * 4 + row;
            quarter_vec.xmms[row] = index < valid_rows ? _mm_maskz_loadu_epi8(bytes_m16, source + index * stride)
                                                       : _mm_setzero_si128();
        }
        rows_u8x64[quarter] = quarter_vec.zmm;
    }
}

/** Loads 16 rows of 32 bytes @p stride apart, zeros past @p valid_rows rows and @p valid_bytes
 *  bytes, two rows per register. */
NUMKONG_INLINE void nk_dots_load_b8x16x32_sapphireamx_(__m512i rows_u8x64[8], nk_u8_t const *source, nk_size_t stride,
                                                       nk_size_t valid_rows, nk_size_t valid_bytes) {
    __mmask32 const bytes_m32 = valid_bytes < 32 ? (__mmask32)_bzhi_u32(0xFFFFFFFFu, (unsigned int)valid_bytes)
                                                 : (__mmask32)0xFFFFFFFFu;
    for (nk_size_t pair = 0; pair < 8; pair++) {
        nk_b512_vec_t pair_vec;
        for (nk_size_t half = 0; half < 2; half++) {
            nk_size_t const row = pair * 2 + half;
            pair_vec.ymms[half] = row < valid_rows ? _mm256_maskz_loadu_epi8(bytes_m32, source + row * stride)
                                                   : _mm256_setzero_si256();
        }
        rows_u8x64[pair] = pair_vec.zmm;
    }
}

/** Packs the 16 × 16 transposed scales of each group of 16 blocks into the records of one column
 *  tile, @p scales_per_record rows of 16 bytes at offset @p scales_offset of each record. */
NUMKONG_INLINE void nk_dots_scaled_pack_scales_sapphireamx_(nk_u8_t *records, nk_size_t record_bytes,
                                                            nk_size_t scales_offset, nk_size_t scales_per_record,
                                                            nk_size_t depth_records, nk_u8_t const *scales,
                                                            nk_size_t scales_stride, nk_size_t columns,
                                                            nk_size_t blocks) {
    for (nk_size_t group = 0; group < depth_records * scales_per_record; group += 16) {
        __m512i rows_u8x64[4];
        nk_dots_load_b8x16x16_sapphireamx_(rows_u8x64, scales + group, scales_stride, columns,
                                           blocks > group ? nk_min_of_two(blocks - group, 16) : 0);
        nk_dots_transpose_b8x16x16_sapphireamx_(rows_u8x64);
        nk_size_t const group_blocks = nk_min_of_two(depth_records * scales_per_record - group, 16);
        for (nk_size_t block = 0; block < group_blocks; block++) {
            nk_b512_vec_t quarter_vec;
            quarter_vec.zmm = rows_u8x64[block / 4];
            nk_size_t const block_index = group + block;
            _mm_storeu_si128((__m128i *)(records + block_index / scales_per_record * record_bytes + scales_offset +
                                         block_index % scales_per_record * 16),
                             quarter_vec.xmms[block % 4]);
        }
    }
}

/** The exponent words, live masks and NaN words of 16 UE8M0 column scales, each rebased by its
 *  column's @p bases, both words of a column's pair alike; returns whether any is NaN. */
NUMKONG_INLINE int nk_dots_lanes_ue8m0_sapphireamx_(nk_u8_t const *scales, nk_i32_t const *bases,
                                                    __m512i *exponents_i16x32, __m512i *live_i16x32,
                                                    __m512i *nan_i16x32) {
    __m512i const codes_i32x16 = _mm512_cvtepu8_epi32(_mm_loadu_si128((__m128i const *)scales));
    __m512i const exponents_i32x16 = _mm512_slli_epi32(
        _mm512_sub_epi32(codes_i32x16, _mm512_add_epi32(_mm512_loadu_si512(bases), _mm512_set1_epi32(127))), 7);
    __mmask16 const zero_m16 = _mm512_cmpeq_epi32_mask(codes_i32x16, _mm512_setzero_si512());
    __mmask16 const nan_m16 = _mm512_cmpeq_epi32_mask(codes_i32x16, _mm512_set1_epi32(255));
    *exponents_i16x32 = _mm512_or_si512(_mm512_and_si512(exponents_i32x16, _mm512_set1_epi32(0xFFFF)),
                                        _mm512_slli_epi32(exponents_i32x16, 16));
    *live_i16x32 = _mm512_maskz_mov_epi32((__mmask16) ~(zero_m16 | nan_m16), _mm512_set1_epi32(0x00070007));
    *nan_i16x32 = _mm512_maskz_mov_epi32(nan_m16, _mm512_set1_epi32(0x7FC07FC0));
    return nan_m16 != 0;
}

/** The clip of a C block of up to 32 × 32 cells into its four tiles. */
typedef struct nk_dots_scaled_block_sapphireamx_t {
    nk_f32_t *c;
    nk_size_t c_stride;
    nk_size_t top_rows, bottom_rows, left_columns, right_columns;
} nk_dots_scaled_block_sapphireamx_t;

/** The C block of @p rows from @p first_row and @p columns from @p first_column. */
NUMKONG_INLINE nk_dots_scaled_block_sapphireamx_t nk_dots_scaled_block_sapphireamx_(nk_f32_t *c, nk_size_t c_stride,
                                                                                    nk_size_t first_row, nk_size_t rows,
                                                                                    nk_size_t first_column,
                                                                                    nk_size_t columns) {
    nk_dots_scaled_block_sapphireamx_t block;
    block.c = (nk_f32_t *)nk_advance_bytes_(c, first_row * c_stride) + first_column;
    block.c_stride = c_stride;
    block.top_rows = rows < 16 ? rows : 16, block.bottom_rows = rows > 16 ? rows - 16 : 0;
    block.left_columns = columns < 16 ? columns : 16, block.right_columns = columns > 16 ? columns - 16 : 0;
    return block;
}

/** Copies a clipped C tile into @p staging, zeros past @p rows and @p columns. */
NUMKONG_INLINE void nk_dots_scaled_stage_sapphireamx_(nk_dots_state_bf16_sapphireamx_t *staging, nk_f32_t const *c,
                                                      nk_size_t c_stride, nk_size_t rows, nk_size_t columns) {
    __mmask16 const columns_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)columns);
    for (nk_size_t row = 0; row < 16; row++)
        _mm512_store_ps(staging->data[row],
                        row < rows ? _mm512_maskz_loadu_ps(columns_m16, (nk_byte_t const *)c + row * c_stride)
                                   : _mm512_setzero_ps());
    nk_compiler_barrier_sapphireamx_();
}

/** Loads TMM4-7 from the C block, clipped tiles through @p staging, or zeros them when @p first. */
NUMKONG_INLINE void nk_dots_scaled_load_c_sapphireamx_(nk_dots_scaled_block_sapphireamx_t const *block, int first,
                                                       nk_dots_state2x2_bf16_sapphireamx_t *staging) {
    nk_f32_t *c_right = block->c + 16, *c_bottom = (nk_f32_t *)nk_advance_bytes_(block->c, 16 * block->c_stride),
             *c_bottom_right = c_bottom + 16;
    int const right = block->right_columns > 0, bottom = block->bottom_rows > 0;
    if (first) {
        _tile_zero(4);
        _tile_zero(5);
        _tile_zero(6);
        _tile_zero(7);
        return;
    }
    if (block->top_rows == 16 && block->left_columns == 16) _tile_loadd(4, block->c, block->c_stride);
    else {
        nk_dots_scaled_stage_sapphireamx_(&staging->c[0][0], block->c, block->c_stride, block->top_rows,
                                          block->left_columns);
        _tile_loadd(4, staging->c[0][0].data, 64);
    }
    if (right && block->top_rows == 16 && block->right_columns == 16) _tile_loadd(5, c_right, block->c_stride);
    else if (right) {
        nk_dots_scaled_stage_sapphireamx_(&staging->c[0][1], c_right, block->c_stride, block->top_rows,
                                          block->right_columns);
        _tile_loadd(5, staging->c[0][1].data, 64);
    }
    if (bottom && block->bottom_rows == 16 && block->left_columns == 16) _tile_loadd(6, c_bottom, block->c_stride);
    else if (bottom) {
        nk_dots_scaled_stage_sapphireamx_(&staging->c[1][0], c_bottom, block->c_stride, block->bottom_rows,
                                          block->left_columns);
        _tile_loadd(6, staging->c[1][0].data, 64);
    }
    if (bottom && right && block->bottom_rows == 16 && block->right_columns == 16)
        _tile_loadd(7, c_bottom_right, block->c_stride);
    else if (bottom && right) {
        nk_dots_scaled_stage_sapphireamx_(&staging->c[1][1], c_bottom_right, block->c_stride, block->bottom_rows,
                                          block->right_columns);
        _tile_loadd(7, staging->c[1][1].data, 64);
    }
}

/** One depth step of the present BF16 A and B tiles into TMM4-7. */
NUMKONG_INLINE void nk_dots_scaled_multiply_sapphireamx_(nk_dots_scaled_block_sapphireamx_t const *block,
                                                         void const *a_top, void const *a_bottom, void const *b_left,
                                                         void const *b_right) {
    int const right = block->right_columns > 0, bottom = block->bottom_rows > 0;
    _tile_loadd(0, a_top, 64);
    _tile_loadd(2, b_left, 64);
    if (bottom) _tile_loadd(1, a_bottom, 64);
    if (right) _tile_loadd(3, b_right, 64);
    _tile_dpbf16ps(4, 0, 2);
    if (right) _tile_dpbf16ps(5, 0, 3);
    if (bottom) _tile_dpbf16ps(6, 1, 2);
    if (bottom && right) _tile_dpbf16ps(7, 1, 3);
}

/** One depth step of the present I8 A and B tiles into TMM4-7. */
NUMKONG_INLINE void nk_dots_scaled_multiply_i8_sapphireamx_(nk_dots_scaled_block_sapphireamx_t const *block,
                                                            void const *a_top, void const *a_bottom, void const *b_left,
                                                            void const *b_right) {
    int const right = block->right_columns > 0, bottom = block->bottom_rows > 0;
    _tile_loadd(0, a_top, 64);
    _tile_loadd(2, b_left, 64);
    if (bottom) _tile_loadd(1, a_bottom, 64);
    if (right) _tile_loadd(3, b_right, 64);
    _tile_dpbssd(4, 0, 2);
    if (right) _tile_dpbssd(5, 0, 3);
    if (bottom) _tile_dpbssd(6, 1, 2);
    if (bottom && right) _tile_dpbssd(7, 1, 3);
}

/** Stores TMM4-7 into the C block, clipped tiles through @p staging. */
NUMKONG_INLINE void nk_dots_scaled_store_c_sapphireamx_(nk_dots_scaled_block_sapphireamx_t const *block,
                                                        nk_dots_state2x2_bf16_sapphireamx_t *staging) {
    nk_f32_t *c_right = block->c + 16, *c_bottom = (nk_f32_t *)nk_advance_bytes_(block->c, 16 * block->c_stride),
             *c_bottom_right = c_bottom + 16;
    int const right = block->right_columns > 0, bottom = block->bottom_rows > 0;
    if (block->top_rows == 16 && block->left_columns == 16) _tile_stored(4, block->c, block->c_stride);
    else {
        _tile_stored(4, staging->c[0][0].data, 64);
        nk_dots_store_bf16_sapphireamx_(&staging->c[0][0], block->c, block->c_stride, block->top_rows,
                                        block->left_columns);
    }
    if (right && block->top_rows == 16 && block->right_columns == 16) _tile_stored(5, c_right, block->c_stride);
    else if (right) {
        _tile_stored(5, staging->c[0][1].data, 64);
        nk_dots_store_bf16_sapphireamx_(&staging->c[0][1], c_right, block->c_stride, block->top_rows,
                                        block->right_columns);
    }
    if (bottom && block->bottom_rows == 16 && block->left_columns == 16) _tile_stored(6, c_bottom, block->c_stride);
    else if (bottom) {
        _tile_stored(6, staging->c[1][0].data, 64);
        nk_dots_store_bf16_sapphireamx_(&staging->c[1][0], c_bottom, block->c_stride, block->bottom_rows,
                                        block->left_columns);
    }
    if (bottom && right && block->bottom_rows == 16 && block->right_columns == 16)
        _tile_stored(7, c_bottom_right, block->c_stride);
    else if (bottom && right) {
        _tile_stored(7, staging->c[1][1].data, 64);
        nk_dots_store_bf16_sapphireamx_(&staging->c[1][1], c_bottom_right, block->c_stride, block->bottom_rows,
                                        block->right_columns);
    }
}

/** Prefetches the record two column pairs past @p record, which a later pair widens. */
NUMKONG_INLINE void nk_dots_scaled_prefetch_sapphireamx_(nk_dots_scaled_view_sapphireamx_t const *view,
                                                         nk_u8_t const *record) {
    nk_u8_t const *ahead = record + 2 * view->depth_records * view->record_bytes;
    for (nk_size_t offset = 0; offset < view->record_bytes; offset += 64)
        _mm_prefetch((char const *)ahead + offset, _MM_HINT_T0);
}

/*  AMX reads F32 subnormals as zero, so an MX row or column spreading past a dtype's limit, where
 *  its smallest element times its smallest rebased scale would be one, takes the exact path. A
 *  limit is 157 plus the binary exponent of the smallest element: 2⁻¹ for E2M1, 2⁻³ for E2M3, 2⁻⁴
 *  for E3M2, 2⁻⁹ for E4M3, 2⁻¹⁶ for E5M2. */
enum {
    nk_dots_spread_limit_mxfp4_sapphireamx_k = 156,
    nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k = 148,
    nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k = 141,
    nk_dots_spread_limit_mxfp6e2m3_sapphireamx_k = 154,
    nk_dots_spread_limit_mxfp6e3m2_sapphireamx_k = 153,
};

/** Whether a row and a column spreading @p row_spread and @p column_spread binades leave the
 *  rebased window, or either passes @p spread_limit. */
NUMKONG_INLINE int nk_dots_scaled_exceeds_sapphireamx_(nk_i32_t row_spread, nk_i32_t column_spread, int normalized,
                                                       nk_i32_t spread_limit) {
    return nk_dots_scaled_exceeds_serial_(row_spread, column_spread, normalized, nk_dots_scaled_spread_k) ||
           row_spread > spread_limit || column_spread > spread_limit;
}

/** Finishes @p count relative F32 sums at @p values, at any byte address, into dots, 16 at a time
 *  with masked tails. */
NUMKONG_INLINE void nk_dots_scaled_finalize_row_dot_sapphireamx_(void *values, nk_size_t count, nk_f32_t mantissa,
                                                                 nk_i32_t row_exponent,
                                                                 nk_i32_t const *column_exponents) {
    for (nk_size_t column = 0; column < count; column += 16) {
        nk_byte_t *destination = (nk_byte_t *)values + column * sizeof(nk_f32_t);
        __mmask16 const column_m16 = count - column < 16 ? (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(count - column))
                                                         : (__mmask16)0xFFFF;
        __m512i const exponents_i32x16 = _mm512_add_epi32(
            _mm512_maskz_loadu_epi32(column_m16, column_exponents + column), _mm512_set1_epi32(row_exponent));
        __m512 const dots_f32x16 = _mm512_scalef_ps(
            _mm512_mul_ps(_mm512_maskz_loadu_ps(column_m16, destination), _mm512_set1_ps(mantissa)),
            _mm512_cvtepi32_ps(exponents_i32x16));
        _mm512_mask_storeu_ps(destination, column_m16, dots_f32x16);
    }
}

#pragma endregion Through BF16

#pragma region E4M3 Floats

NUMKONG_INLINE __m512i nk_e4m3_widen_bf16_sapphireamx_(nk_e4m3_t const *values, nk_size_t stride, nk_size_t row,
                                                       nk_size_t first, nk_size_t valid) {
    return nk_e4m3x32_to_bf16x32_icelake_(
        _mm256_maskz_loadu_epi8(nk_dots_valid_mask_bf16_sapphireamx_(valid), values + row * stride + first));
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e4m3_sapphireamx_(nk_e4m3_t const *values, nk_size_t stride, nk_size_t row,
                                                        nk_size_t depth) {
    return nk_dots_sumsq_e4m3_skylake_(values + row * stride, depth, sizeof(nk_e4m3_t));
}

/** Loads rows @p first_row to <tt>first_row + 16</tt> of @p values into a BF16 A tile, zeros past
 *  @p valid_rows rows and @p valid_columns elements from @p depth_offset. */
NUMKONG_INLINE void nk_dots_load_a_e4m3_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t *a_tile, nk_e4m3_t const *values,
                                                     nk_size_t stride, nk_size_t first_row, nk_size_t depth_offset,
                                                     nk_size_t valid_rows, nk_size_t valid_columns) {
    for (nk_size_t row = 0; row < 16; row++)
        _mm512_store_si512((__m512i *)a_tile->data[row],
                           row < valid_rows ? nk_e4m3_widen_bf16_sapphireamx_(values, stride, first_row + row,
                                                                              depth_offset, valid_columns)
                                            : _mm512_setzero_si512());
    nk_compiler_barrier_sapphireamx_();
}

/** GEMM of @p a rows widened to BF16 against B columns from @c nk_dots_pack_e4m3_sapphireamx, into
 *  F32 @p c, on BF16 AMX tiles.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_e4m3_sapphireamx_( //
    nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
    nk_size_t column_first, nk_size_t column_end) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != columns_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const column_tiles_count = (nk_min_of_two(column_end, header->full_column_tiles * 16) - column_first) /
                                         16;
    nk_size_t const depth_tiles_count = header->full_depth_tiles;
    nk_size_t const column_remainder_count = column_end > header->full_column_tiles * 16
                                                 ? header->column_remainder_count
                                                 : 0;
    if (depth_tiles_count == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, column_end - column_first, c_stride);
        return nk_success_k;
    }

    nk_bf16_t const *b_tiles = (nk_bf16_t const *)nk_advance_bytes_const_(
        b_packed, sizeof(nk_dots_amx_packed_header_t) + column_first / 16 * depth_tiles_count * 1024);
    nk_bf16_t const *column_edge = (nk_bf16_t const *)nk_advance_bytes_const_(b_packed, header->column_edge_offset);
    nk_size_t const full_columns = column_tiles_count * 16;
    nk_size_t const row_blocks_count = nk_size_divide_round_up_(rows, 32);
    nk_size_t const column_blocks_count = column_tiles_count / 2;
    nk_size_t const full_depth_tiles_count = depth / 32;
    nk_size_t const depth_remainder = depth % 32;
    nk_dots_a16x32_bf16_sapphireamx_t a_tile_top, a_tile_bottom;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_block = 0; row_block < row_blocks_count; row_block++) {
        nk_size_t const row_block_start = row_block * 32;
        nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
        nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
        nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

        for (nk_size_t column_block = 0; column_block < column_blocks_count; column_block++) {
            nk_dots_zero_2x2_bf16_sapphireamx_();
            for (nk_size_t depth_tile = 0; depth_tile < depth_tiles_count; depth_tile++) {
                nk_size_t const depth_offset = depth_tile * 32;
                nk_size_t const valid_depth = (depth_tile < full_depth_tiles_count) ? 32 : depth_remainder;
                nk_dots_load_a_e4m3_sapphireamx_(&a_tile_top, a, a_stride, row_block_start, depth_offset,
                                                 rows_in_high_tile, valid_depth);
                if (rows_in_low_tile > 0)
                    nk_dots_load_a_e4m3_sapphireamx_(&a_tile_bottom, a, a_stride, row_block_start + 16, depth_offset,
                                                     rows_in_low_tile, valid_depth);
                nk_dots_update_2x2_bf16_sapphireamx_(
                    &a_tile_top, &a_tile_bottom,
                    nk_dots_b_tile_bf16_sapphireamx_(b_tiles, (column_block * 2) * depth_tiles_count + depth_tile),
                    nk_dots_b_tile_bf16_sapphireamx_(b_tiles, (column_block * 2 + 1) * depth_tiles_count + depth_tile));
            }
            nk_dots_store_block_bf16_sapphireamx_(
                (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + column_block * 32, c_stride,
                valid_rows_count);
        }

        if (column_tiles_count % 2 == 1) {
            nk_size_t const column_tile = column_tiles_count - 1;
            nk_dots_zero_2x1_bf16_sapphireamx_();
            for (nk_size_t depth_tile = 0; depth_tile < depth_tiles_count; depth_tile++) {
                nk_size_t const depth_offset = depth_tile * 32;
                nk_size_t const valid_depth = (depth_tile < full_depth_tiles_count) ? 32 : depth_remainder;
                nk_dots_load_a_e4m3_sapphireamx_(&a_tile_top, a, a_stride, row_block_start, depth_offset,
                                                 rows_in_high_tile, valid_depth);
                if (rows_in_low_tile > 0)
                    nk_dots_load_a_e4m3_sapphireamx_(&a_tile_bottom, a, a_stride, row_block_start + 16, depth_offset,
                                                     rows_in_low_tile, valid_depth);
                nk_dots_update_2x1_bf16_sapphireamx_(
                    &a_tile_top, &a_tile_bottom,
                    nk_dots_b_tile_bf16_sapphireamx_(b_tiles, column_tile * depth_tiles_count + depth_tile));
            }
            nk_dots_store_column_bf16_sapphireamx_(
                (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + column_tile * 16, c_stride,
                rows_in_high_tile, rows_in_low_tile, 16);
        }

        if (column_remainder_count > 0) {
            nk_dots_zero_2x1_bf16_sapphireamx_();
            for (nk_size_t depth_tile = 0; depth_tile < depth_tiles_count; depth_tile++) {
                nk_size_t const depth_offset = depth_tile * 32;
                nk_size_t const valid_depth = (depth_tile < full_depth_tiles_count) ? 32 : depth_remainder;
                nk_dots_load_a_e4m3_sapphireamx_(&a_tile_top, a, a_stride, row_block_start, depth_offset,
                                                 rows_in_high_tile, valid_depth);
                if (rows_in_low_tile > 0)
                    nk_dots_load_a_e4m3_sapphireamx_(&a_tile_bottom, a, a_stride, row_block_start + 16, depth_offset,
                                                     rows_in_low_tile, valid_depth);
                nk_dots_update_edge_bf16_sapphireamx_(&a_tile_top, &a_tile_bottom, column_edge, depth_offset, depth,
                                                      column_remainder_count, valid_depth);
            }
            nk_dots_store_column_bf16_sapphireamx_(
                (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + full_columns, c_stride,
                rows_in_high_tile, rows_in_low_tile, column_remainder_count);
        }
    }

    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles of group @p depth_group of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_e4m3_sapphireamx_(nk_e4m3_t const *vectors, nk_size_t stride, nk_size_t depth,
                                                        nk_size_t depth_group, nk_size_t row_tile, nk_size_t valid_rows,
                                                        nk_size_t column_tile, nk_size_t valid_columns,
                                                        nk_dots_a16x32_bf16_sapphireamx_t *a_tiles,
                                                        nk_dots_a16x32_bf16_sapphireamx_t *b_src_tiles,
                                                        nk_dots_b32x16_bf16_sapphireamx_t *b_tiles) {
    for (int tile_index = 0; tile_index < 3; tile_index++) {
        nk_size_t const depth_start = depth_group * 96 + tile_index * 32;
        nk_size_t const valid_depth = (depth_start + 32 <= depth) ? 32
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_e4m3_sapphireamx_(&a_tiles[tile_index], vectors, stride, row_tile, depth_start, valid_rows,
                                         valid_depth);
        if (row_tile == column_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_bf16_sapphireamx_(&a_tiles[tile_index], &b_tiles[tile_index]);
            continue;
        }
        nk_dots_load_a_e4m3_sapphireamx_(&b_src_tiles[tile_index], vectors, stride, column_tile, depth_start,
                                         valid_columns, valid_depth);
        nk_dots_pack_transposed_bf16_sapphireamx_(&b_src_tiles[tile_index], &b_tiles[tile_index]);
    }
}

/** Gram upper triangle of @p vectors widened to BF16, on AMX tiles, covering rows from
 *  @p rows_begin up to @p rows_end. */
NUMKONG_INLINE nk_status_t nk_gram_e4m3_sapphireamx_(                                    //
    nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Depth is walked in groups of 3 tiles × 32 elements
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(nk_size_divide_round_up_(depth, 32), 3);

    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[3];
    nk_dots_a16x32_bf16_sapphireamx_t b_src_tiles[3];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[3];
    nk_dots_state_bf16_sapphireamx_t state;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);

        for (nk_size_t column_tile = row_tile; column_tile < vector_count; column_tile += 16) {
            nk_size_t const valid_columns = (column_tile + 16 <= vector_count) ? 16 : (vector_count - column_tile);

            nk_dots_init_bf16_sapphireamx_(&state);

            for (nk_size_t depth_group = 0; depth_group < depth_tile_groups; depth_group++) {
                nk_dots_load_gram_e4m3_sapphireamx_(vectors, stride, depth, depth_group, row_tile, valid_rows,
                                                    column_tile, valid_columns, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_bf16_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_dots_symmetric_store_sapphireamx_(                                                          //
                state.data, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + column_tile, //
                result_stride, valid_rows, valid_columns, column_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion E4M3 Floats

#pragma region E5M2 Floats

NUMKONG_INLINE __m512i nk_e5m2_widen_bf16_sapphireamx_(nk_e5m2_t const *values, nk_size_t stride, nk_size_t row,
                                                       nk_size_t first, nk_size_t valid) {
    return nk_e5m2x32_to_bf16x32_icelake_(
        _mm256_maskz_loadu_epi8(nk_dots_valid_mask_bf16_sapphireamx_(valid), values + row * stride + first));
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e5m2_sapphireamx_(nk_e5m2_t const *values, nk_size_t stride, nk_size_t row,
                                                        nk_size_t depth) {
    return nk_dots_sumsq_e5m2_skylake_(values + row * stride, depth, sizeof(nk_e5m2_t));
}

/** Loads rows @p first_row to <tt>first_row + 16</tt> of @p values into a BF16 A tile, zeros past
 *  @p valid_rows rows and @p valid_columns elements from @p depth_offset. */
NUMKONG_INLINE void nk_dots_load_a_e5m2_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t *a_tile, nk_e5m2_t const *values,
                                                     nk_size_t stride, nk_size_t first_row, nk_size_t depth_offset,
                                                     nk_size_t valid_rows, nk_size_t valid_columns) {
    for (nk_size_t row = 0; row < 16; row++)
        _mm512_store_si512((__m512i *)a_tile->data[row],
                           row < valid_rows ? nk_e5m2_widen_bf16_sapphireamx_(values, stride, first_row + row,
                                                                              depth_offset, valid_columns)
                                            : _mm512_setzero_si512());
    nk_compiler_barrier_sapphireamx_();
}

/** GEMM of @p a rows widened to BF16 against B columns from @c nk_dots_pack_e5m2_sapphireamx, into
 *  F32 @p c, on BF16 AMX tiles.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_e5m2_sapphireamx_( //
    nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
    nk_size_t column_first, nk_size_t column_end) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != columns_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const column_tiles_count = (nk_min_of_two(column_end, header->full_column_tiles * 16) - column_first) /
                                         16;
    nk_size_t const depth_tiles_count = header->full_depth_tiles;
    nk_size_t const column_remainder_count = column_end > header->full_column_tiles * 16
                                                 ? header->column_remainder_count
                                                 : 0;
    if (depth_tiles_count == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, column_end - column_first, c_stride);
        return nk_success_k;
    }

    nk_bf16_t const *b_tiles = (nk_bf16_t const *)nk_advance_bytes_const_(
        b_packed, sizeof(nk_dots_amx_packed_header_t) + column_first / 16 * depth_tiles_count * 1024);
    nk_bf16_t const *column_edge = (nk_bf16_t const *)nk_advance_bytes_const_(b_packed, header->column_edge_offset);
    nk_size_t const full_columns = column_tiles_count * 16;
    nk_size_t const row_blocks_count = nk_size_divide_round_up_(rows, 32);
    nk_size_t const column_blocks_count = column_tiles_count / 2;
    nk_size_t const full_depth_tiles_count = depth / 32;
    nk_size_t const depth_remainder = depth % 32;
    nk_dots_a16x32_bf16_sapphireamx_t a_tile_top, a_tile_bottom;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_block = 0; row_block < row_blocks_count; row_block++) {
        nk_size_t const row_block_start = row_block * 32;
        nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
        nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
        nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

        for (nk_size_t column_block = 0; column_block < column_blocks_count; column_block++) {
            nk_dots_zero_2x2_bf16_sapphireamx_();
            for (nk_size_t depth_tile = 0; depth_tile < depth_tiles_count; depth_tile++) {
                nk_size_t const depth_offset = depth_tile * 32;
                nk_size_t const valid_depth = (depth_tile < full_depth_tiles_count) ? 32 : depth_remainder;
                nk_dots_load_a_e5m2_sapphireamx_(&a_tile_top, a, a_stride, row_block_start, depth_offset,
                                                 rows_in_high_tile, valid_depth);
                if (rows_in_low_tile > 0)
                    nk_dots_load_a_e5m2_sapphireamx_(&a_tile_bottom, a, a_stride, row_block_start + 16, depth_offset,
                                                     rows_in_low_tile, valid_depth);
                nk_dots_update_2x2_bf16_sapphireamx_(
                    &a_tile_top, &a_tile_bottom,
                    nk_dots_b_tile_bf16_sapphireamx_(b_tiles, (column_block * 2) * depth_tiles_count + depth_tile),
                    nk_dots_b_tile_bf16_sapphireamx_(b_tiles, (column_block * 2 + 1) * depth_tiles_count + depth_tile));
            }
            nk_dots_store_block_bf16_sapphireamx_(
                (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + column_block * 32, c_stride,
                valid_rows_count);
        }

        if (column_tiles_count % 2 == 1) {
            nk_size_t const column_tile = column_tiles_count - 1;
            nk_dots_zero_2x1_bf16_sapphireamx_();
            for (nk_size_t depth_tile = 0; depth_tile < depth_tiles_count; depth_tile++) {
                nk_size_t const depth_offset = depth_tile * 32;
                nk_size_t const valid_depth = (depth_tile < full_depth_tiles_count) ? 32 : depth_remainder;
                nk_dots_load_a_e5m2_sapphireamx_(&a_tile_top, a, a_stride, row_block_start, depth_offset,
                                                 rows_in_high_tile, valid_depth);
                if (rows_in_low_tile > 0)
                    nk_dots_load_a_e5m2_sapphireamx_(&a_tile_bottom, a, a_stride, row_block_start + 16, depth_offset,
                                                     rows_in_low_tile, valid_depth);
                nk_dots_update_2x1_bf16_sapphireamx_(
                    &a_tile_top, &a_tile_bottom,
                    nk_dots_b_tile_bf16_sapphireamx_(b_tiles, column_tile * depth_tiles_count + depth_tile));
            }
            nk_dots_store_column_bf16_sapphireamx_(
                (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + column_tile * 16, c_stride,
                rows_in_high_tile, rows_in_low_tile, 16);
        }

        if (column_remainder_count > 0) {
            nk_dots_zero_2x1_bf16_sapphireamx_();
            for (nk_size_t depth_tile = 0; depth_tile < depth_tiles_count; depth_tile++) {
                nk_size_t const depth_offset = depth_tile * 32;
                nk_size_t const valid_depth = (depth_tile < full_depth_tiles_count) ? 32 : depth_remainder;
                nk_dots_load_a_e5m2_sapphireamx_(&a_tile_top, a, a_stride, row_block_start, depth_offset,
                                                 rows_in_high_tile, valid_depth);
                if (rows_in_low_tile > 0)
                    nk_dots_load_a_e5m2_sapphireamx_(&a_tile_bottom, a, a_stride, row_block_start + 16, depth_offset,
                                                     rows_in_low_tile, valid_depth);
                nk_dots_update_edge_bf16_sapphireamx_(&a_tile_top, &a_tile_bottom, column_edge, depth_offset, depth,
                                                      column_remainder_count, valid_depth);
            }
            nk_dots_store_column_bf16_sapphireamx_(
                (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + full_columns, c_stride,
                rows_in_high_tile, rows_in_low_tile, column_remainder_count);
        }
    }

    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles of group @p depth_group of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_e5m2_sapphireamx_(nk_e5m2_t const *vectors, nk_size_t stride, nk_size_t depth,
                                                        nk_size_t depth_group, nk_size_t row_tile, nk_size_t valid_rows,
                                                        nk_size_t column_tile, nk_size_t valid_columns,
                                                        nk_dots_a16x32_bf16_sapphireamx_t *a_tiles,
                                                        nk_dots_a16x32_bf16_sapphireamx_t *b_src_tiles,
                                                        nk_dots_b32x16_bf16_sapphireamx_t *b_tiles) {
    for (int tile_index = 0; tile_index < 3; tile_index++) {
        nk_size_t const depth_start = depth_group * 96 + tile_index * 32;
        nk_size_t const valid_depth = (depth_start + 32 <= depth) ? 32
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_e5m2_sapphireamx_(&a_tiles[tile_index], vectors, stride, row_tile, depth_start, valid_rows,
                                         valid_depth);
        if (row_tile == column_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_bf16_sapphireamx_(&a_tiles[tile_index], &b_tiles[tile_index]);
            continue;
        }
        nk_dots_load_a_e5m2_sapphireamx_(&b_src_tiles[tile_index], vectors, stride, column_tile, depth_start,
                                         valid_columns, valid_depth);
        nk_dots_pack_transposed_bf16_sapphireamx_(&b_src_tiles[tile_index], &b_tiles[tile_index]);
    }
}

/** Gram upper triangle of @p vectors widened to BF16, on AMX tiles, covering rows from
 *  @p rows_begin up to @p rows_end. */
NUMKONG_INLINE nk_status_t nk_gram_e5m2_sapphireamx_(                                    //
    nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Depth is walked in groups of 3 tiles × 32 elements
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(nk_size_divide_round_up_(depth, 32), 3);

    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[3];
    nk_dots_a16x32_bf16_sapphireamx_t b_src_tiles[3];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[3];
    nk_dots_state_bf16_sapphireamx_t state;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);

        for (nk_size_t column_tile = row_tile; column_tile < vector_count; column_tile += 16) {
            nk_size_t const valid_columns = (column_tile + 16 <= vector_count) ? 16 : (vector_count - column_tile);

            nk_dots_init_bf16_sapphireamx_(&state);

            for (nk_size_t depth_group = 0; depth_group < depth_tile_groups; depth_group++) {
                nk_dots_load_gram_e5m2_sapphireamx_(vectors, stride, depth, depth_group, row_tile, valid_rows,
                                                    column_tile, valid_columns, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_bf16_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_dots_symmetric_store_sapphireamx_(                                                          //
                state.data, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + column_tile, //
                result_stride, valid_rows, valid_columns, column_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion E5M2 Floats

#pragma region NVFP4 Floats

/** NVFP4 scales are not rebased, so every row has base zero and spread zero. */
NUMKONG_INLINE nk_i32_t nk_nvfp4_base_sapphireamx_(nk_ue4m3_t const *scales, nk_size_t scales_stride, nk_size_t row,
                                                   nk_size_t depth, nk_i32_t *spread) {
    nk_unused_(scales), nk_unused_(scales_stride), nk_unused_(row), nk_unused_(depth);
    *spread = 0;
    return 0;
}

NUMKONG_INLINE __m512i nk_nvfp4_widen_bf16_sapphireamx_(nk_e2m1x2_t const *values, nk_size_t stride,
                                                        nk_ue4m3_t const *scales, nk_size_t scales_stride,
                                                        nk_i32_t base, nk_size_t row, nk_size_t first,
                                                        nk_size_t valid) {
    nk_unused_(base);
    __m512 low_f32x16, high_f32x16;
    nk_e2m1x32_to_f32x16x2_sapphireamx_(values, stride, row, first, valid, &low_f32x16, &high_f32x16);
    nk_ue4m3_t const *row_scales = scales + row * scales_stride;
    return nk_scaled_halves_to_bf16x32_sapphireamx_(
        low_f32x16, high_f32x16, nk_ue4m3_scale_sapphireamx_(row_scales, first / 16),
        valid > 16 ? nk_ue4m3_scale_sapphireamx_(row_scales, first / 16 + 1) : 0);
}

/** Squared norm of row @p row over @p depth elements of the BF16 values the GEMM multiplies,
 *  rebased by @p base, summed in F32. */
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_nvfp4_sapphireamx_(nk_e2m1x2_t const *values, nk_size_t stride,
                                                         nk_ue4m3_t const *scales, nk_size_t scales_stride,
                                                         nk_i32_t base, nk_size_t row, nk_size_t depth) {
    __m512 sum_f32x16 = _mm512_setzero_ps();
    for (nk_size_t first = 0; first < depth; first += 32)
        sum_f32x16 = nk_dots_sumsq_step_bf16x32_sapphireamx_(
            sum_f32x16, nk_nvfp4_widen_bf16_sapphireamx_(values, stride, scales, scales_stride, base, row, first,
                                                         depth - first < 32 ? depth - first : 32));
    return _mm512_reduce_add_ps(sum_f32x16);
}

/** Fills @p bases with the rebasing exponents of @p count rows of @p scales from @p first_row, and
 *  zeros up to @p capacity. */
NUMKONG_INLINE void nk_dots_bases_nvfp4_sapphireamx_(nk_ue4m3_t const *scales, nk_size_t scales_stride,
                                                     nk_size_t first_row, nk_size_t count, nk_size_t capacity,
                                                     nk_size_t depth, nk_i32_t *bases) {
    nk_i32_t spread;
    for (nk_size_t row = 0; row < capacity; row++)
        bases[row] = row < count ? nk_nvfp4_base_sapphireamx_(scales, scales_stride, first_row + row, depth, &spread)
                                 : 0;
}

/** Loads rows @p first_row to <tt>first_row + 16</tt> of @p values and @p scales, row r rebased by
 *  @p bases[r], into a BF16 A tile, zeros past @p valid_rows rows and @p valid_columns elements
 *  from @p depth_offset. A tile past the depth stays zero without reading scales past the row. */
NUMKONG_INLINE void nk_dots_load_a_nvfp4_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t *a_tile,
                                                      nk_e2m1x2_t const *values, nk_size_t stride,
                                                      nk_ue4m3_t const *scales, nk_size_t scales_stride,
                                                      nk_i32_t const *bases, nk_size_t first_row,
                                                      nk_size_t depth_offset, nk_size_t valid_rows,
                                                      nk_size_t valid_columns) {
    if (!valid_columns) valid_rows = 0;
    for (nk_size_t row = 0; row < 16; row++)
        _mm512_store_si512((__m512i *)a_tile->data[row],
                           row < valid_rows
                               ? nk_nvfp4_widen_bf16_sapphireamx_(values, stride, scales, scales_stride, bases[row],
                                                                  first_row + row, depth_offset, valid_columns)
                               : _mm512_setzero_si512());
    nk_compiler_barrier_sapphireamx_();
}

/*  NVFP4 records cover 32 depths: 256 bytes of codes, then the 16 columns' scales of each of the
 *  two blocks. Row k of the codes is B-tile row k, its 16-bit words holding the codes of tile
 *  words w, w + 8, w + 16 and w + 24 in their four nibbles, so one variable shift per 128-bit lane
 *  of a broadcast row selects each word's code. */

/** 16 UE4M3 scales as F16, exactly. */
NUMKONG_INLINE __m256i nk_ue4m3x16_to_f16x16_sapphireamx_(__m128i scales_u8x16) {
    __m256i const codes_u16x16 = _mm256_cvtepu8_epi16(scales_u8x16);
    __m256i const normal_f16x16 = _mm256_add_epi16(_mm256_slli_epi16(codes_u16x16, 7), _mm256_set1_epi16(0x2000));
    __m256h const subnormal_f16x16 = _mm256_mul_ph(
        _mm256_cvtepi16_ph(_mm256_and_si256(codes_u16x16, _mm256_set1_epi16(7))),
        _mm256_castsi256_ph(_mm256_set1_epi16(0x1800)));
    __mmask16 const subnormal_m16 = _mm256_testn_epi16_mask(codes_u16x16, _mm256_set1_epi16(0x78));
    __mmask16 const nan_m16 = _mm256_cmpeq_epi16_mask(codes_u16x16, _mm256_set1_epi16(0x7F));
    __m256i const values_f16x16 = _mm256_mask_blend_epi16(subnormal_m16, normal_f16x16,
                                                          _mm256_castph_si256(subnormal_f16x16));
    return _mm256_mask_blend_epi16(nan_m16, values_f16x16, _mm256_set1_epi16(0x7E00));
}

/** The 32 E2M1 codes of one row in order, one per word with the earlier code first, valid in
 *  their low 4 bits. */
NUMKONG_INLINE __m512i nk_e2m1x32_row_indices_sapphireamx_(__m128i codes_u8x16) {
    __m512i const spread_u8x64 = _mm512_set_epi8(                                                                   //
        0, 15, 0, 15, 0, 14, 0, 14, 0, 13, 0, 13, 0, 12, 0, 12, 0, 11, 0, 11, 0, 10, 0, 10, 0, 9, 0, 9, 0, 8, 0, 8, //
        0, 7, 0, 7, 0, 6, 0, 6, 0, 5, 0, 5, 0, 4, 0, 4, 0, 3, 0, 3, 0, 2, 0, 2, 0, 1, 0, 1, 0, 0, 0, 0);
    __m512i const bytes_u16x32 = _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, spread_u8x64,
                                                               _mm512_castsi128_si512(codes_u8x16));
    return _mm512_srlv_epi16(bytes_u16x32, _mm512_set1_epi32(0x00040000));
}

/** The 32 E2M1 codes of one NVFP4 record row, one per word, valid in their low 4 bits. */
NUMKONG_INLINE __m512i nk_nvfp4_record_indices_sapphireamx_(nk_u8_t const *codes) {
    __m512i const shifts_u16x32 = _mm512_set_epi64(0x000C000C000C000Cll, 0x000C000C000C000Cll, 0x0008000800080008ll,
                                                   0x0008000800080008ll, 0x0004000400040004ll, 0x0004000400040004ll, 0,
                                                   0);
    return _mm512_srlv_epi16(_mm512_broadcast_i32x4(_mm_loadu_si128((__m128i const *)codes)), shifts_u16x32);
}

/** 32 E2M1 codes at @p indices_u16x32 times the F16 scales in their lanes, as BF16, exact for
 *  finite scales: the products are zeros or normal F16 at least 2⁻¹⁰, which BF16 only rebiases. */
NUMKONG_INLINE __m512i nk_e2m1x32_scaled_to_bf16x32_sapphireamx_(__m512i indices_u16x32, __m512h scales_f16x32) {
    __m512i const magnitudes_f16x32 = _mm512_broadcast_i32x4(
        _mm_set_epi16(0x4600, 0x4400, 0x4200, 0x4000, 0x3E00, 0x3C00, 0x3800, 0x0000));
    __m512i const products_f16x32 = _mm512_castph_si512(
        _mm512_mul_ph(_mm512_castsi512_ph(_mm512_permutexvar_epi16(indices_u16x32, magnitudes_f16x32)), scales_f16x32));
    __mmask32 const nonzero_m32 = _mm512_test_epi16_mask(products_f16x32, _mm512_set1_epi16(0x7FFF));
    __m512i const magnitudes_bf16x32 = _mm512_maskz_add_epi16(nonzero_m32, _mm512_srli_epi16(products_f16x32, 3),
                                                              _mm512_set1_epi16(0x3800));
    return _mm512_ternarylogic_epi32(magnitudes_bf16x32, _mm512_slli_epi16(indices_u16x32, 12),
                                     _mm512_set1_epi16((short)0x8000), 0xF8);
}

/** Widens one NVFP4 record into a BF16 B tile. */
NUMKONG_INLINE void nk_dots_widen_nvfp4_sapphireamx_(nk_dots_b32x16_bf16_sapphireamx_t *b_tile, nk_u8_t const *record) {
    for (nk_size_t half = 0; half < 2; half++) {
        __m128i const codes_u8x16 = _mm_loadu_si128((__m128i const *)(record + 256 + half * 16));
        __m512i const scales_f16x16 = _mm512_cvtepu16_epi32(nk_ue4m3x16_to_f16x16_sapphireamx_(codes_u8x16));
        __m512h const scales_f16x32 = _mm512_castsi512_ph(
            _mm512_or_si512(scales_f16x16, _mm512_slli_epi32(scales_f16x16, 16)));
        for (nk_size_t row = half * 8; row < half * 8 + 8; row++)
            _mm512_store_si512(b_tile->data[row],
                               nk_e2m1x32_scaled_to_bf16x32_sapphireamx_(
                                   nk_nvfp4_record_indices_sapphireamx_(record + row * 16), scales_f16x32));
        __mmask16 const nan_m16 = _mm_cmpeq_epi8_mask(codes_u8x16, _mm_set1_epi8(0x7F));
        if (nan_m16)
            for (nk_size_t row = half * 8; row < half * 8 + 8; row++)
                _mm512_store_si512(b_tile->data[row],
                                   _mm512_or_si512(_mm512_load_si512(b_tile->data[row]),
                                                   _mm512_maskz_mov_epi32(nan_m16, _mm512_set1_epi32(0x7FC07FC0))));
    }
}

/** Widens rows @p first_row to <tt>first_row + 16</tt> of NVFP4 @p values over the 32 elements of
 *  @p depth_tile into a BF16 A tile, zeros past @p valid_rows rows and @p valid_depth elements. */
NUMKONG_INLINE void nk_dots_widen_a_nvfp4_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t *a_tile, nk_u8_t const *values,
                                                       nk_size_t stride, nk_u8_t const *scales, nk_size_t scales_stride,
                                                       nk_size_t first_row, nk_size_t depth_tile, nk_size_t valid_rows,
                                                       nk_size_t valid_depth) {
    __mmask16 const bytes_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)nk_size_divide_round_up_(valid_depth, 2));
    for (nk_size_t row = 0; row < 16; row++) {
        if (row >= valid_rows || !valid_depth) {
            _mm512_store_si512(a_tile->data[row], _mm512_setzero_si512());
            continue;
        }
        nk_u8_t const *row_scales = scales + (first_row + row) * scales_stride + depth_tile * 2;
        nk_u8_t const first_code = row_scales[0], second_code = valid_depth > 16 ? row_scales[1] : 0;
        __m256i const scales_f16x16 = nk_ue4m3x16_to_f16x16_sapphireamx_(
            _mm_insert_epi8(_mm_cvtsi32_si128(first_code), second_code, 8));
        __m512i const scales_f16x32 = _mm512_permutexvar_epi16(
            _mm512_set_epi64(0x0008000800080008ll, 0x0008000800080008ll, 0x0008000800080008ll, 0x0008000800080008ll, 0,
                             0, 0, 0),
            _mm512_castsi256_si512(scales_f16x16));
        __m512i widened_bf16x32 = nk_e2m1x32_scaled_to_bf16x32_sapphireamx_(
            nk_e2m1x32_row_indices_sapphireamx_(
                _mm_maskz_loadu_epi8(bytes_m16, values + (first_row + row) * stride + depth_tile * 16)),
            _mm512_castsi512_ph(scales_f16x32));
        __mmask32 const nan_m32 = (first_code == 0x7F ? 0x0000FFFFu : 0u) | (second_code == 0x7F ? 0xFFFF0000u : 0u);
        widened_bf16x32 = _mm512_mask_mov_epi16(widened_bf16x32, nan_m32, _mm512_set1_epi16(0x7FC0));
        _mm512_store_si512(a_tile->data[row], widened_bf16x32);
    }
    nk_compiler_barrier_sapphireamx_();
}

/** Packs the codes of one 16-column NVFP4 tile into its records. */
NUMKONG_INLINE void nk_dots_pack_codes_nvfp4_sapphireamx_(nk_u8_t *records, nk_size_t record_bytes,
                                                          nk_size_t depth_records, nk_u8_t const *values,
                                                          nk_size_t stride, nk_size_t columns, nk_size_t depth) {
    nk_align_(64) static nk_u8_t const pick[64] = {
        0,  8,  64, 72,  1,  9,  65,  73,  2,  10, 66,  74,  3,  11,  67,  75,  16, 24,  80,  88, 17, 25,
        81, 89, 18, 26,  82, 90, 19,  27,  83, 91, 32,  40,  96, 104, 33,  41,  97, 105, 34,  42, 98, 106,
        35, 43, 99, 107, 48, 56, 112, 120, 49, 57, 113, 121, 50, 58,  114, 122, 51, 59,  115, 123};
    __m512i const pick_low_u8x64 = _mm512_load_si512(pick);
    __m512i const pick_high_u8x64 = _mm512_add_epi8(pick_low_u8x64, _mm512_set1_epi8(4));
    for (nk_size_t record = 0; record < depth_records; record++) {
        __m512i rows_u8x64[4];
        nk_dots_load_b8x16x16_sapphireamx_(rows_u8x64, values + record * 16, stride, columns,
                                           nk_min_of_two(depth / 2 - record * 16, 16));
        nk_dots_transpose_b8x16x16_sapphireamx_(rows_u8x64);
        for (nk_size_t quarter = 0; quarter < 4; quarter++) {
            __m512i const earlier_u8x64 = _mm512_and_si512(rows_u8x64[quarter], _mm512_set1_epi8(0x0F));
            __m512i const later_u8x64 = _mm512_and_si512(_mm512_srli_epi16(rows_u8x64[quarter], 4),
                                                         _mm512_set1_epi8(0x0F));
            __m512i const low_u8x64 = _mm512_permutex2var_epi8(earlier_u8x64, pick_low_u8x64, later_u8x64);
            __m512i const high_u8x64 = _mm512_permutex2var_epi8(earlier_u8x64, pick_high_u8x64, later_u8x64);
            _mm512_storeu_si512(records + record * record_bytes + quarter * 64,
                                _mm512_or_si512(low_u8x64, _mm512_slli_epi16(high_u8x64, 4)));
        }
    }
}

NUMKONG_INLINE nk_dots_scaled_view_sapphireamx_t nk_dots_scaled_view_nvfp4_sapphireamx_(void const *b_packed,
                                                                                        nk_size_t column_count,
                                                                                        nk_size_t depth) {
    return nk_dots_scaled_view_sapphireamx_(b_packed, column_count, depth, 32, 288);
}

/** Widens the @p chunk_tiles depth tiles from @p chunk_start of @p row_tiles row tiles of a panel
 *  starting at @p panel_start into @p a_tiles. */
NUMKONG_INLINE void nk_dots_widen_a_chunk_nvfp4_sapphireamx_(
    nk_dots_a16x32_bf16_sapphireamx_t (*a_tiles)[nk_dots_scaled_chunk_tiles_sapphireamx_k], nk_u8_t const *a,
    nk_size_t a_stride, nk_u8_t const *a_scales, nk_size_t a_scales_stride, nk_size_t panel_start, nk_size_t valid_rows,
    nk_size_t row_tiles, nk_size_t chunk_start, nk_size_t chunk_tiles, nk_size_t depth) {
    for (nk_size_t row_tile = 0; row_tile < row_tiles; row_tile++)
        for (nk_size_t depth_tile = 0; depth_tile < chunk_tiles; depth_tile++)
            nk_dots_widen_a_nvfp4_sapphireamx_(&a_tiles[row_tile][depth_tile], a, a_stride, a_scales, a_scales_stride,
                                               panel_start + row_tile * 16, chunk_start + depth_tile,
                                               nk_min_of_two(valid_rows - row_tile * 16, 16),
                                               nk_min_of_two(depth - (chunk_start + depth_tile) * 32, 32));
}

/** Widens the records of the next column pair while the current pair multiplies, one depth chunk of
 *  one row block: the jobs spread evenly over the products, all before the first one. */
NUMKONG_INLINE void nk_dots_widen_pair_nvfp4_sapphireamx_(
    nk_dots_scaled_view_sapphireamx_t const *view,
    nk_dots_b32x16_bf16_sapphireamx_t (*widened)[nk_dots_scaled_chunk_tiles_sapphireamx_k], nk_size_t widen_tile,
    nk_size_t widen_sides, nk_size_t chunk_start, nk_size_t jobs, nk_size_t steps, nk_size_t step, nk_size_t *job) {
    for (; *job < jobs && (!steps || *job * steps < step * jobs); ++*job) {
        nk_size_t const side = *job % widen_sides, job_tile = *job / widen_sides;
        nk_u8_t const *record = view->records + ((widen_tile + side) * view->depth_records + chunk_start + job_tile) *
                                                    view->record_bytes;
        nk_dots_scaled_prefetch_sapphireamx_(view, record);
        nk_dots_widen_nvfp4_sapphireamx_(&widened[side][job_tile], record);
        nk_compiler_barrier_sapphireamx_();
    }
}

/** One pass of an NVFP4 GEMM depth chunk: pass 0 widens the first column pair, pass p multiplies
 *  pair p − 1 into the C blocks of every row block and widens pair p meanwhile. */
NUMKONG_INLINE void nk_dots_scaled_pass_nvfp4_sapphireamx_(
    nk_dots_scaled_view_sapphireamx_t const *view,
    nk_dots_a16x32_bf16_sapphireamx_t (*a_tiles)[nk_dots_scaled_chunk_tiles_sapphireamx_k],
    nk_dots_b32x16_bf16_sapphireamx_t (*b_tiles)[2][nk_dots_scaled_chunk_tiles_sapphireamx_k],
    nk_dots_state2x2_bf16_sapphireamx_t *staging, nk_f32_t *c, nk_size_t c_stride, nk_size_t columns_count,
    nk_size_t panel_start, nk_size_t valid_rows, nk_size_t row_blocks, nk_size_t chunk_start, nk_size_t chunk_tiles,
    nk_size_t pass) {
    nk_size_t const column_tiles = view->padded / 16;
    nk_size_t const pair = pass ? pass - 1 : 0, widen_tile = pass ? pair * 2 + 2 : 0;
    nk_size_t const widen_sides = widen_tile >= column_tiles ? 0 : widen_tile + 1 < column_tiles ? 2 : 1;
    nk_size_t const jobs = widen_sides * chunk_tiles, steps = pass ? row_blocks * chunk_tiles : 0;
    nk_dots_b32x16_bf16_sapphireamx_t(*current)[nk_dots_scaled_chunk_tiles_sapphireamx_k] = b_tiles[pair & 1];
    nk_dots_b32x16_bf16_sapphireamx_t(
        *widened)[nk_dots_scaled_chunk_tiles_sapphireamx_k] = b_tiles[pass ? (pair + 1) & 1 : 0];
    nk_size_t const block_columns = pass ? nk_min_of_two(columns_count - pair * 32, 32) : 0;
    nk_size_t job = 0, step = 0;
    for (nk_size_t row_block = 0; row_block < (pass ? row_blocks : 1); row_block++) {
        nk_dots_scaled_block_sapphireamx_t const block = nk_dots_scaled_block_sapphireamx_(
            c, c_stride, panel_start + row_block * 32, nk_min_of_two(valid_rows - row_block * 32, 32), pair * 32,
            block_columns);
        if (pass) nk_dots_scaled_load_c_sapphireamx_(&block, chunk_start == 0, staging);
        for (nk_size_t depth_tile = 0; depth_tile < chunk_tiles; depth_tile++) {
            if (pass)
                nk_dots_scaled_multiply_sapphireamx_(&block, &a_tiles[row_block * 2][depth_tile],
                                                     &a_tiles[row_block * 2 + 1][depth_tile], &current[0][depth_tile],
                                                     &current[1][depth_tile]);
            nk_dots_widen_pair_nvfp4_sapphireamx_(view, widened, widen_tile, widen_sides, chunk_start, jobs, steps,
                                                  ++step, &job);
        }
        if (pass) nk_dots_scaled_store_c_sapphireamx_(&block, staging);
    }
}

/** GEMM of @p a rows widened to BF16 against the columns packed by
 *  @c nk_dots_pack_nvfp4_sapphireamx, into F32 @p c: rows and columns rebased, before any tensor
 *  scale.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_nvfp4_sapphireamx_(                            //
    nk_e2m1x2_t const *a, nk_ue4m3_t const *a_scales, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns_count, nk_size_t depth, nk_size_t a_stride, nk_size_t a_scales_stride,
    nk_size_t c_stride, nk_size_t column_first, nk_size_t column_end) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != columns_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const columns = column_end - column_first;
    nk_dots_scaled_view_sapphireamx_t const view = nk_dots_scaled_window_sapphireamx_(
        nk_dots_scaled_view_nvfp4_sapphireamx_(b_packed, header->columns, depth), column_first, column_end);
    nk_size_t const column_tiles = view.padded / 16, pairs = nk_size_divide_round_up_(column_tiles, 2);
    // An empty depth gives zero sums, which the epilogues still finish
    if (view.depth_records == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, columns, c_stride);
        return nk_success_k;
    }
    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[nk_dots_scaled_panel_tiles_sapphireamx_k]
                                             [nk_dots_scaled_chunk_tiles_sapphireamx_k];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[2][2][nk_dots_scaled_chunk_tiles_sapphireamx_k];
    nk_dots_state2x2_bf16_sapphireamx_t staging;
    nk_size_t const panel_rows = nk_dots_scaled_panel_tiles_sapphireamx_k * 16;

    nk_amx_tile_configure_sapphireamx_();
    for (nk_size_t panel_start = 0; panel_start < rows; panel_start += panel_rows) {
        nk_size_t const valid_rows = nk_min_of_two(rows - panel_start, panel_rows);
        nk_size_t const row_tiles = nk_size_divide_round_up_(valid_rows, 16);
        nk_size_t const row_blocks = nk_size_divide_round_up_(row_tiles, 2);
        for (nk_size_t chunk_start = 0; chunk_start < view.depth_records;
             chunk_start += nk_dots_scaled_chunk_tiles_sapphireamx_k) {
            nk_size_t const chunk_tiles = nk_min_of_two(view.depth_records - chunk_start,
                                                        nk_dots_scaled_chunk_tiles_sapphireamx_k);
            nk_dots_widen_a_chunk_nvfp4_sapphireamx_(a_tiles, (nk_u8_t const *)a, a_stride, (nk_u8_t const *)a_scales,
                                                     a_scales_stride, panel_start, valid_rows, row_tiles, chunk_start,
                                                     chunk_tiles, depth);
            // Pass 0 widens the first pair; pass p multiplies pair p − 1 and widens pair p
            for (nk_size_t pass = 0; pass <= pairs; pass++)
                nk_dots_scaled_pass_nvfp4_sapphireamx_(&view, a_tiles, b_tiles, &staging, c, c_stride, columns,
                                                       panel_start, valid_rows, row_blocks, chunk_start, chunk_tiles,
                                                       pass);
        }
    }
    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles of group @p depth_group of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_nvfp4_sapphireamx_(
    nk_e2m1x2_t const *vectors, nk_ue4m3_t const *scales, nk_size_t depth, nk_size_t stride, nk_size_t scales_stride,
    nk_i32_t const *row_bases, nk_i32_t const *column_bases, nk_size_t row_tile, nk_size_t valid_rows,
    nk_size_t column_tile, nk_size_t valid_columns, nk_size_t depth_group, nk_dots_a16x32_bf16_sapphireamx_t *a_tiles,
    nk_dots_a16x32_bf16_sapphireamx_t *b_src_tiles, nk_dots_b32x16_bf16_sapphireamx_t *b_tiles) {
    for (int tile_index = 0; tile_index < 3; tile_index++) {
        nk_size_t const depth_start = depth_group * 96 + tile_index * 32;
        nk_size_t const valid_depth = (depth_start + 32 <= depth) ? 32
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_nvfp4_sapphireamx_(&a_tiles[tile_index], vectors, stride, scales, scales_stride, row_bases,
                                          row_tile, depth_start, valid_rows, valid_depth);
        if (row_tile == column_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_bf16_sapphireamx_(&a_tiles[tile_index], &b_tiles[tile_index]);
            continue;
        }
        nk_dots_load_a_nvfp4_sapphireamx_(&b_src_tiles[tile_index], vectors, stride, scales, scales_stride,
                                          column_bases, column_tile, depth_start, valid_columns, valid_depth);
        nk_dots_pack_transposed_bf16_sapphireamx_(&b_src_tiles[tile_index], &b_tiles[tile_index]);
    }
}

/** Gram upper triangle of @p vectors widened to BF16, on AMX tiles, covering rows from
 *  @p rows_begin up to @p rows_end: vectors rebased, before any tensor scale. */
NUMKONG_INLINE nk_status_t nk_gram_nvfp4_sapphireamx_(                                             //
    nk_e2m1x2_t const *vectors, nk_ue4m3_t const *scales, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_size_t scales_stride, nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin,
    nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Depth is walked in groups of 3 tiles × 32 elements
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(nk_size_divide_round_up_(depth, 32), 3);

    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[3];
    nk_dots_a16x32_bf16_sapphireamx_t b_src_tiles[3];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[3];
    nk_dots_state_bf16_sapphireamx_t state;
    nk_i32_t row_bases[16], column_bases[16];

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);
        nk_dots_bases_nvfp4_sapphireamx_(scales, scales_stride, row_tile, valid_rows, 16, depth, row_bases);

        for (nk_size_t column_tile = row_tile; column_tile < vector_count; column_tile += 16) {
            nk_size_t const valid_columns = (column_tile + 16 <= vector_count) ? 16 : (vector_count - column_tile);
            nk_dots_bases_nvfp4_sapphireamx_(scales, scales_stride, column_tile, valid_columns, 16, depth,
                                             column_bases);

            nk_dots_init_bf16_sapphireamx_(&state);

            for (nk_size_t depth_group = 0; depth_group < depth_tile_groups; depth_group++) {
                nk_dots_load_gram_nvfp4_sapphireamx_(vectors, scales, depth, stride, scales_stride, row_bases,
                                                     column_bases, row_tile, valid_rows, column_tile, valid_columns,
                                                     depth_group, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_bf16_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_dots_symmetric_store_sapphireamx_(                                                          //
                state.data, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + column_tile, //
                result_stride, valid_rows, valid_columns, column_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion NVFP4 Floats

#pragma region MXFP4 Floats

/** The rebasing exponent of row @p row over @p depth elements, as @c nk_dots_scaled_base_serial_
 *  gives it, and its spread into @p spread. */
NUMKONG_INLINE nk_i32_t nk_ue8m0_base_sapphireamx_(nk_ue8m0_t const *scales, nk_size_t scales_stride, nk_size_t row,
                                                   nk_size_t depth, nk_i32_t *spread) {
    nk_size_t const blocks = depth / 32;
    __m512i low_u8x64 = _mm512_set1_epi8((char)0xFF), high_u8x64 = _mm512_setzero_si512();
    for (nk_size_t block = 0; block < blocks; block += 64) {
        __mmask64 const blocks_m64 = blocks - block < 64 ? _bzhi_u64(~0ull, (unsigned int)(blocks - block)) : ~0ull;
        __m512i const codes_u8x64 = _mm512_maskz_loadu_epi8(blocks_m64, scales + row * scales_stride + block);
        // Codes 0x00 and 0xFF wrap to 0x01 and 0x00, the only ones not above 0x01
        __mmask64 const finite_m64 = _mm512_mask_cmpgt_epu8_mask(
            blocks_m64, _mm512_add_epi8(codes_u8x64, _mm512_set1_epi8(1)), _mm512_set1_epi8(1));
        low_u8x64 = _mm512_mask_min_epu8(low_u8x64, finite_m64, low_u8x64, codes_u8x64);
        high_u8x64 = _mm512_mask_max_epu8(high_u8x64, finite_m64, high_u8x64, codes_u8x64);
    }
    __m256i const low_u8x32 = _mm256_min_epu8(_mm512_castsi512_si256(low_u8x64),
                                              _mm512_extracti64x4_epi64(low_u8x64, 1));
    __m256i const high_u8x32 = _mm256_max_epu8(_mm512_castsi512_si256(high_u8x64),
                                               _mm512_extracti64x4_epi64(high_u8x64, 1));
    nk_i32_t const low = (nk_i32_t)_mm512_reduce_min_epu32(
        _mm512_cvtepu8_epi32(_mm_min_epu8(_mm256_castsi256_si128(low_u8x32), _mm256_extracti128_si256(low_u8x32, 1))));
    nk_i32_t const high = (nk_i32_t)_mm512_reduce_max_epu32(_mm512_cvtepu8_epi32(
        _mm_max_epu8(_mm256_castsi256_si128(high_u8x32), _mm256_extracti128_si256(high_u8x32, 1))));
    *spread = low > high ? 0 : high - low;
    return low > high ? 0 : high - 127 - nk_dots_scaled_headroom_k;
}

NUMKONG_INLINE __m512i nk_mxfp4_widen_bf16_sapphireamx_(nk_e2m1x2_t const *values, nk_size_t stride,
                                                        nk_ue8m0_t const *scales, nk_size_t scales_stride,
                                                        nk_i32_t base, nk_size_t row, nk_size_t first,
                                                        nk_size_t valid) {
    __m512 low_f32x16, high_f32x16;
    nk_e2m1x32_to_f32x16x2_sapphireamx_(values, stride, row, first, valid, &low_f32x16, &high_f32x16);
    nk_f32_t const scale = nk_relative_ue8m0_to_f32_serial_(scales[row * scales_stride + first / 32], base);
    return nk_scaled_halves_to_bf16x32_sapphireamx_(low_f32x16, high_f32x16, scale, scale);
}

/** Squared norm of row @p row over @p depth elements of the BF16 values the GEMM multiplies,
 *  rebased by @p base, summed in F32. */
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_mxfp4_sapphireamx_(nk_e2m1x2_t const *values, nk_size_t stride,
                                                         nk_ue8m0_t const *scales, nk_size_t scales_stride,
                                                         nk_i32_t base, nk_size_t row, nk_size_t depth) {
    __m512 sum_f32x16 = _mm512_setzero_ps();
    for (nk_size_t first = 0; first < depth; first += 32)
        sum_f32x16 = nk_dots_sumsq_step_bf16x32_sapphireamx_(
            sum_f32x16, nk_mxfp4_widen_bf16_sapphireamx_(values, stride, scales, scales_stride, base, row, first,
                                                         depth - first < 32 ? depth - first : 32));
    return _mm512_reduce_add_ps(sum_f32x16);
}

/** Fills @p bases with the rebasing exponents of @p count rows of @p scales from @p first_row, and
 *  zeros up to @p capacity. */
NUMKONG_INLINE void nk_dots_bases_ue8m0_sapphireamx_(nk_ue8m0_t const *scales, nk_size_t scales_stride,
                                                     nk_size_t first_row, nk_size_t count, nk_size_t capacity,
                                                     nk_size_t depth, nk_i32_t *bases) {
    nk_i32_t spread;
    for (nk_size_t row = 0; row < capacity; row++)
        bases[row] = row < count ? nk_ue8m0_base_sapphireamx_(scales, scales_stride, first_row + row, depth, &spread)
                                 : 0;
}

/** Loads rows @p first_row to <tt>first_row + 16</tt> of @p values and @p scales, row r rebased by
 *  @p bases[r], into a BF16 A tile, zeros past @p valid_rows rows and @p valid_columns elements
 *  from @p depth_offset. A tile past the depth stays zero without reading scales past the row. */
NUMKONG_INLINE void nk_dots_load_a_mxfp4_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t *a_tile,
                                                      nk_e2m1x2_t const *values, nk_size_t stride,
                                                      nk_ue8m0_t const *scales, nk_size_t scales_stride,
                                                      nk_i32_t const *bases, nk_size_t first_row,
                                                      nk_size_t depth_offset, nk_size_t valid_rows,
                                                      nk_size_t valid_columns) {
    if (!valid_columns) valid_rows = 0;
    for (nk_size_t row = 0; row < 16; row++)
        _mm512_store_si512((__m512i *)a_tile->data[row],
                           row < valid_rows
                               ? nk_mxfp4_widen_bf16_sapphireamx_(values, stride, scales, scales_stride, bases[row],
                                                                  first_row + row, depth_offset, valid_columns)
                               : _mm512_setzero_si512());
    nk_compiler_barrier_sapphireamx_();
}

/*  MXFP4 records cover 64 depths: 512 bytes of codes, then the 16 columns' scales of each of the
 *  two blocks. Row k of the codes holds each column's depths 4k to 4k + 3 in two bytes, earlier
 *  depths in lower nibbles, which is an I8 B-tile row once each nibble is a byte. BF16 tiles take
 *  two depths per column from such a row through one multishift per tile row. */

/** Widens rows @p first_row to <tt>first_row + 16</tt> of MXFP4 @p values over the 32 elements of
 *  @p depth_tile into a BF16 A tile, row r rebased by @p bases[r], zeros past @p valid_rows rows
 *  and @p valid_depth elements. */
NUMKONG_INLINE void nk_dots_widen_a_mxfp4_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t *a_tile, nk_u8_t const *values,
                                                       nk_size_t stride, nk_u8_t const *scales, nk_size_t scales_stride,
                                                       nk_i32_t const *bases, nk_size_t first_row, nk_size_t depth_tile,
                                                       nk_size_t valid_rows, nk_size_t valid_depth) {
    __m512i const values_bf16x32 = _mm512_broadcast_i64x4(_mm256_set_epi16( //
        (short)0xC0C0, (short)0xC080, (short)0xC040, (short)0xC000, (short)0xBFC0, (short)0xBF80, (short)0xBF00,
        (short)0x8000, 0x40C0, 0x4080, 0x4040, 0x4000, 0x3FC0, 0x3F80, 0x3F00, 0x0000));
    __mmask16 const bytes_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)nk_size_divide_round_up_(valid_depth, 2));
    for (nk_size_t row = 0; row < 16; row++) {
        if (row >= valid_rows || !valid_depth) {
            _mm512_store_si512(a_tile->data[row], _mm512_setzero_si512());
            continue;
        }
        nk_u8_t const code = scales[(first_row + row) * scales_stride + depth_tile];
        // The row's scale shifts the table but its zeros; scale 0 zeros it, 255 makes it NaN
        __m512i const table_bf16x32 = code == 0     ? _mm512_setzero_si512()
                                      : code == 255 ? _mm512_set1_epi16(0x7FC0)
                                                    : _mm512_mask_add_epi16(
                                                          values_bf16x32, 0xFEFEFEFE, values_bf16x32,
                                                          _mm512_set1_epi16((short)((code - 127 - bases[row]) << 7)));
        __m512i const indices_u16x32 = nk_e2m1x32_row_indices_sapphireamx_(
            _mm_maskz_loadu_epi8(bytes_m16, values + (first_row + row) * stride + depth_tile * 16));
        _mm512_store_si512(a_tile->data[row], _mm512_permutexvar_epi16(indices_u16x32, table_bf16x32));
    }
    nk_compiler_barrier_sapphireamx_();
}

/** Widens half @p half of an MXFP4 record, 32 depths, into a BF16 B tile, each column rebased by
 *  its @p bases. */
NUMKONG_INLINE void nk_dots_widen_mxfp4_sapphireamx_(nk_dots_b32x16_bf16_sapphireamx_t *b_tile, nk_u8_t const *record,
                                                     nk_size_t half, nk_i32_t const *bases) {
    __m512i const values_bf16x32 = _mm512_broadcast_i64x4(_mm256_set_epi16( //
        (short)0xC0C0, (short)0xC080, (short)0xC040, (short)0xC000, (short)0xBFC0, (short)0xBF80, (short)0xBF00,
        (short)0x8000, 0x40C0, 0x4080, 0x4040, 0x4000, 0x3FC0, 0x3F80, 0x3F00, 0x0000));
    // Each qword holds 2 columns' 4 depths and feeds 4 words, both columns' first or last 2
    __m512i const first_u8x64 = _mm512_set1_epi64(0x1414101004040000ll);
    __m512i const second_u8x64 = _mm512_set1_epi64(0x1C1C18180C0C0808ll);
    __m512i exponents_i16x32, live_i16x32, nan_i16x32;
    int const any_nan = nk_dots_lanes_ue8m0_sapphireamx_(record + 512 + half * 16, bases, &exponents_i16x32,
                                                         &live_i16x32, &nan_i16x32);
    for (nk_size_t row = 0; row < 8; row++) {
        __m512i const codes_u64x8 = _mm512_cvtepu32_epi64(
            _mm256_loadu_si256((__m256i const *)(record + (half * 8 + row) * 32)));
        __m512i const first_u16x32 = _mm512_multishift_epi64_epi8(first_u8x64, codes_u64x8);
        __m512i const second_u16x32 = _mm512_multishift_epi64_epi8(second_u8x64, codes_u64x8);
        _mm512_store_si512(
            b_tile->data[row * 2],
            _mm512_maskz_add_epi16(_mm512_test_epi16_mask(first_u16x32, live_i16x32),
                                   _mm512_permutexvar_epi16(first_u16x32, values_bf16x32), exponents_i16x32));
        _mm512_store_si512(
            b_tile->data[row * 2 + 1],
            _mm512_maskz_add_epi16(_mm512_test_epi16_mask(second_u16x32, live_i16x32),
                                   _mm512_permutexvar_epi16(second_u16x32, values_bf16x32), exponents_i16x32));
    }
    if (any_nan)
        for (nk_size_t row = 0; row < 16; row++)
            _mm512_store_si512(b_tile->data[row], _mm512_or_si512(_mm512_load_si512(b_tile->data[row]), nan_i16x32));
}

/** E2M1 codes doubled and shifted left by 0 to 3 bits as I8, at index shift · 16 + code. */
NUMKONG_INLINE __m512i nk_e2m1_shifted_i8x64_sapphireamx_(void) {
    return _mm512_set_epi8(                                                //
        -96, -64, -48, -32, -24, -16, -8, 0, 96, 64, 48, 32, 24, 16, 8, 0, //
        -48, -32, -24, -16, -12, -8, -4, 0, 48, 32, 24, 16, 12, 8, 4, 0,   //
        -24, -16, -12, -8, -6, -4, -2, 0, 24, 16, 12, 8, 6, 4, 2, 0,       //
        -12, -8, -6, -4, -3, -2, -1, 0, 12, 8, 6, 4, 3, 2, 1, 0);
}

/** Widens an MXFP4 record into an I8 B tile, each block shifted by its code less the column's
 *  @p lowest, columns of zero scales zeroed. */
NUMKONG_INLINE void nk_dots_widen_i8_mxfp4_sapphireamx_(nk_dots_b64x16_i8_sapphireamx_t *b_tile, nk_u8_t const *record,
                                                        nk_i32_t const *lowest) {
    __m512i const table_i8x64 = nk_e2m1_shifted_i8x64_sapphireamx_();
    __m512i const nibbles_u8x64 = _mm512_set1_epi64(0x1C1814100C080400ll);
    for (nk_size_t half = 0; half < 2; half++) {
        __m512i const codes_i32x16 = _mm512_cvtepu8_epi32(_mm_loadu_si128((__m128i const *)(record + 512 + half * 16)));
        // Every byte of a column's 4 depths takes its shift times 16, and its liveness in the sign
        __m512i const shifts_u8x64 = _mm512_mullo_epi32(
            _mm512_slli_epi32(_mm512_sub_epi32(codes_i32x16, _mm512_loadu_si512(lowest)), 4),
            _mm512_set1_epi32(0x01010101));
        __mmask64 const live_m64 = _mm512_movepi8_mask(
            _mm512_maskz_mov_epi32(_mm512_test_epi32_mask(codes_i32x16, codes_i32x16), _mm512_set1_epi32(-1)));
        for (nk_size_t row = half * 8; row < half * 8 + 8; row++) {
            __m512i const codes_u64x8 = _mm512_cvtepu32_epi64(_mm256_loadu_si256((__m256i const *)(record + row * 32)));
            __m512i const indices_u8x64 = _mm512_ternarylogic_epi32(
                _mm512_multishift_epi64_epi8(nibbles_u8x64, codes_u64x8), _mm512_set1_epi8(0x0F), shifts_u8x64, 0xEA);
            _mm512_store_si512(b_tile->data[row], _mm512_maskz_permutexvar_epi8(live_m64, indices_u8x64, table_i8x64));
        }
    }
}

/** Widens rows @p first_row to <tt>first_row + 16</tt> of MXFP4 @p values over the 64 elements of
 *  @p depth_tile into an I8 A tile, each block of row r shifted by its code less @p lowest[r]. */
NUMKONG_INLINE void nk_dots_widen_a_i8_mxfp4_sapphireamx_(nk_dots_a16x64_i8_sapphireamx_t *a_tile,
                                                          nk_u8_t const *values, nk_size_t stride,
                                                          nk_u8_t const *scales, nk_size_t scales_stride,
                                                          nk_i32_t const *lowest, nk_size_t first_row,
                                                          nk_size_t depth_tile, nk_size_t valid_rows,
                                                          nk_size_t valid_depth) {
    __m512i const table_i8x64 = nk_e2m1_shifted_i8x64_sapphireamx_();
    // Byte e of each qword takes code e of 4 bytes, whose earlier code is the low nibble
    __m512i const nibbles_u8x64 = _mm512_set1_epi64(0x1C1814100C080400ll);
    __mmask32 const bytes_m32 = valid_depth < 64 ? (__mmask32)_bzhi_u32(0xFFFFFFFFu, (unsigned int)valid_depth / 2)
                                                 : (__mmask32)0xFFFFFFFFu;
    for (nk_size_t row = 0; row < 16; row++) {
        if (row >= valid_rows || !valid_depth) {
            _mm512_store_si512(a_tile->data[row], _mm512_setzero_si512());
            continue;
        }
        nk_u8_t const *row_scales = scales + (first_row + row) * scales_stride + depth_tile * 2;
        nk_u8_t const first_code = row_scales[0], second_code = valid_depth > 32 ? row_scales[1] : 0;
        __m512i const shifts_u8x64 = _mm512_inserti64x4(_mm512_set1_epi8((char)((first_code - lowest[row]) << 4)),
                                                        _mm256_set1_epi8((char)((second_code - lowest[row]) << 4)), 1);
        __mmask64 const live_m64 = (first_code ? 0x00000000FFFFFFFFull : 0) | (second_code ? 0xFFFFFFFF00000000ull : 0);
        __m512i const codes_u64x8 = _mm512_cvtepu32_epi64(
            _mm256_maskz_loadu_epi8(bytes_m32, values + (first_row + row) * stride + depth_tile * 32));
        __m512i const indices_u8x64 = _mm512_ternarylogic_epi32(
            _mm512_multishift_epi64_epi8(nibbles_u8x64, codes_u64x8), _mm512_set1_epi8(0x0F), shifts_u8x64, 0xEA);
        _mm512_store_si512(a_tile->data[row], _mm512_maskz_permutexvar_epi8(live_m64, indices_u8x64, table_i8x64));
    }
    nk_compiler_barrier_sapphireamx_();
}

/** Whether every one of @p count rows spreads at most 3 binades without NaN scales. */
NUMKONG_INLINE int nk_dots_narrow_rows_mxfp4_sapphireamx_(nk_u8_t const *scales, nk_size_t scales_stride,
                                                          nk_size_t count, nk_size_t blocks) {
    for (nk_size_t row = 0; row < count; row++) {
        nk_i32_t spread;
        nk_ue8m0_base_sapphireamx_(scales, scales_stride, row, blocks * 32, &spread);
        if (spread > 3) return 0;
        for (nk_size_t block = 0; block < blocks; block += 64) {
            __mmask64 const blocks_m64 = blocks - block < 64 ? _bzhi_u64(~0ull, (unsigned int)(blocks - block)) : ~0ull;
            if (_mm512_mask_cmpeq_epi8_mask(blocks_m64,
                                            _mm512_maskz_loadu_epi8(blocks_m64, scales + row * scales_stride + block),
                                            _mm512_set1_epi8((char)0xFF)))
                return 0;
        }
    }
    return 1;
}

/** Whether every column of an MXFP4 pack spreads at most 3 binades without NaN scales. */
NUMKONG_INLINE int nk_dots_narrow_columns_mxfp4_sapphireamx_(nk_dots_scaled_view_sapphireamx_t const *view) {
    if (nk_dots_scaled_spread_max_sapphireamx_(view->spreads, view->padded) > 3) return 0;
    for (nk_size_t record = 0; record < view->padded / 16 * view->depth_records; record++)
        if (_mm256_cmpeq_epi8_mask(
                _mm256_loadu_si256((__m256i const *)(view->records + record * view->record_bytes + 512)),
                _mm256_set1_epi8((char)0xFF)))
            return 0;
    return 1;
}

/** Packs the codes of one 16-column MXFP4 tile into its records. */
NUMKONG_INLINE void nk_dots_pack_codes_mxfp4_sapphireamx_(nk_u8_t *records, nk_size_t record_bytes,
                                                          nk_size_t depth_records, nk_u8_t const *values,
                                                          nk_size_t stride, nk_size_t columns, nk_size_t depth) {
    for (nk_size_t record = 0; record < depth_records; record++) {
        __m512i rows_u16x32[8];
        nk_dots_load_b8x16x32_sapphireamx_(rows_u16x32, values + record * 32, stride, columns,
                                           nk_min_of_two(depth / 2 - record * 32, 32));
        nk_dots_transpose_b16x16x16_sapphireamx_(rows_u16x32);
        for (nk_size_t pair = 0; pair < 8; pair++)
            _mm512_storeu_si512(records + record * record_bytes + pair * 64, rows_u16x32[pair]);
    }
}

NUMKONG_INLINE nk_dots_scaled_view_sapphireamx_t nk_dots_scaled_view_mxfp4_sapphireamx_(void const *b_packed,
                                                                                        nk_size_t column_count,
                                                                                        nk_size_t depth) {
    return nk_dots_scaled_view_sapphireamx_(b_packed, column_count, depth, 64, 544);
}

/** Exact dot of A row codes and scales with column @p column of an MXFP4 pack, with both squared
 *  norms, block by block as @c nk_dots_recompute_mxfp4_serial_ sums a whole row. */
NUMKONG_INLINE nk_dot_wide_sum_t nk_dots_recompute_mxfp4_sapphireamx_(nk_dots_scaled_view_sapphireamx_t const *view,
                                                                      nk_size_t column, nk_u8_t const *a_row,
                                                                      nk_u8_t const *a_scales, nk_size_t depth,
                                                                      nk_dot_wide_sum_t *a_sumsq,
                                                                      nk_dot_wide_sum_t *b_sumsq) {
    nk_dot_wide_sum_t dot = {0, 0}, a_squares = {0, 0}, b_squares = {0, 0};
    nk_u8_t const *records = view->records + column / 16 * view->depth_records * view->record_bytes;
    nk_size_t const lane = column % 16;
    for (nk_size_t block = 0; block < depth / 32; block++) {
        nk_u8_t const *record = records + block / 2 * view->record_bytes;
        nk_u8_t codes[16];
        // The lane's 16-bit words in 8 rows; row 15's 4-byte read ends at byte 513 of the record
        _mm_storeu_si128((__m128i *)codes, _mm256_cvtepi32_epi16(_mm256_i32gather_epi32(
                                               (int const *)(record + block % 2 * 8 * 32 + lane * 2),
                                               _mm256_setr_epi32(0, 32, 64, 96, 128, 160, 192, 224), 1)));
        nk_dot_wide_sum_t block_a_sumsq, block_b_sumsq;
        nk_dot_wide_sum_t const block_dot = nk_dots_recompute_mxfp4_serial_(a_row + block * 16, a_scales + block, codes,
                                                                            record + 512 + block % 2 * 16 + lane, 32,
                                                                            &block_a_sumsq, &block_b_sumsq);
        nk_dot_wide_add_serial_(&dot, block_dot.sum, block_dot.exponent);
        nk_dot_wide_add_serial_(&a_squares, block_a_sumsq.sum, block_a_sumsq.exponent);
        nk_dot_wide_add_serial_(&b_squares, block_b_sumsq.sum, block_b_sumsq.exponent);
    }
    *a_sumsq = a_squares, *b_sumsq = b_squares;
    return dot;
}

/** Widens the @p chunk_tiles depth tiles from @p chunk_start of @p row_tiles row tiles of a panel
 *  starting at @p panel_start into @p a_tiles, as I8 tiles of twice the depth when @p narrow. */
NUMKONG_INLINE void nk_dots_widen_a_chunk_mxfp4_sapphireamx_(
    nk_dots_a16x32_bf16_sapphireamx_t (*a_tiles)[nk_dots_scaled_chunk_tiles_sapphireamx_k], nk_u8_t const *a,
    nk_size_t a_stride, nk_u8_t const *a_scales, nk_size_t a_scales_stride, nk_i32_t const *row_bases,
    nk_size_t panel_start, nk_size_t valid_rows, nk_size_t row_tiles, nk_size_t chunk_start, nk_size_t chunk_tiles,
    nk_size_t depth, int narrow) {
    nk_size_t const tile_depth = narrow ? 64 : 32;
    for (nk_size_t row_tile = 0; row_tile < row_tiles; row_tile++)
        for (nk_size_t depth_tile = 0; depth_tile < chunk_tiles; depth_tile++) {
            nk_size_t const valid_depth = nk_min_of_two(depth - (chunk_start + depth_tile) * tile_depth, tile_depth);
            if (narrow)
                nk_dots_widen_a_i8_mxfp4_sapphireamx_((nk_dots_a16x64_i8_sapphireamx_t *)&a_tiles[row_tile][depth_tile],
                                                      a, a_stride, a_scales, a_scales_stride, row_bases + row_tile * 16,
                                                      panel_start + row_tile * 16, chunk_start + depth_tile,
                                                      nk_min_of_two(valid_rows - row_tile * 16, 16), valid_depth);
            else
                nk_dots_widen_a_mxfp4_sapphireamx_(&a_tiles[row_tile][depth_tile], a, a_stride, a_scales,
                                                   a_scales_stride, row_bases + row_tile * 16,
                                                   panel_start + row_tile * 16, chunk_start + depth_tile,
                                                   nk_min_of_two(valid_rows - row_tile * 16, 16), valid_depth);
        }
}

/** Widens the records of the next column pair while the current pair multiplies, one depth chunk of
 *  one row block: the jobs spread evenly over the products, all before the first one. */
NUMKONG_INLINE void nk_dots_widen_pair_mxfp4_sapphireamx_(
    nk_dots_scaled_view_sapphireamx_t const *view,
    nk_dots_b32x16_bf16_sapphireamx_t (*widened)[nk_dots_scaled_chunk_tiles_sapphireamx_k],
    nk_i32_t const *column_lowest, nk_size_t widen_tile, nk_size_t widen_sides, nk_size_t chunk_start, nk_size_t jobs,
    nk_size_t steps, nk_size_t step, nk_size_t *job, int narrow) {
    for (; *job < jobs && (!steps || *job * steps < step * jobs); ++*job) {
        nk_size_t const side = *job % widen_sides, job_tile = chunk_start + *job / widen_sides;
        nk_u8_t const *record = view->records +
                                ((widen_tile + side) * view->depth_records + (narrow ? job_tile : job_tile / 2)) *
                                    view->record_bytes;
        if (narrow || job_tile % 2 == 0) nk_dots_scaled_prefetch_sapphireamx_(view, record);
        if (narrow)
            nk_dots_widen_i8_mxfp4_sapphireamx_(
                (nk_dots_b64x16_i8_sapphireamx_t *)&widened[side][job_tile - chunk_start], record,
                column_lowest + side * 16);
        else
            nk_dots_widen_mxfp4_sapphireamx_(&widened[side][job_tile - chunk_start], record, job_tile % 2,
                                             view->exponents + (widen_tile + side) * 16);
        nk_compiler_barrier_sapphireamx_();
    }
}

/** One pass of an MXFP4 GEMM depth chunk: pass 0 widens the first column pair, pass p multiplies
 *  pair p − 1 into the C blocks of every row block and widens pair p meanwhile, both on I8 tiles
 *  when @p narrow. */
NUMKONG_INLINE void nk_dots_scaled_pass_mxfp4_sapphireamx_(
    nk_dots_scaled_view_sapphireamx_t const *view,
    nk_dots_a16x32_bf16_sapphireamx_t (*a_tiles)[nk_dots_scaled_chunk_tiles_sapphireamx_k],
    nk_dots_b32x16_bf16_sapphireamx_t (*b_tiles)[2][nk_dots_scaled_chunk_tiles_sapphireamx_k],
    nk_dots_state2x2_bf16_sapphireamx_t *staging, nk_i32_t *column_lowest, nk_f32_t *c, nk_size_t c_stride,
    nk_size_t columns_count, nk_size_t panel_start, nk_size_t valid_rows, nk_size_t row_blocks, nk_size_t chunk_start,
    nk_size_t chunk_tiles, nk_size_t pass, int narrow) {
    nk_size_t const column_tiles = view->padded / 16;
    nk_size_t const pair = pass ? pass - 1 : 0, widen_tile = pass ? pair * 2 + 2 : 0;
    nk_size_t const widen_sides = widen_tile >= column_tiles ? 0 : widen_tile + 1 < column_tiles ? 2 : 1;
    nk_size_t const jobs = widen_sides * chunk_tiles, steps = pass ? row_blocks * chunk_tiles : 0;
    nk_dots_b32x16_bf16_sapphireamx_t(*current)[nk_dots_scaled_chunk_tiles_sapphireamx_k] = b_tiles[pair & 1];
    nk_dots_b32x16_bf16_sapphireamx_t(
        *widened)[nk_dots_scaled_chunk_tiles_sapphireamx_k] = b_tiles[pass ? (pair + 1) & 1 : 0];
    for (nk_size_t side = 0; narrow && side < widen_sides; side++)
        for (nk_size_t lane = 0; lane < 16; lane++) {
            nk_size_t const column = (widen_tile + side) * 16 + lane;
            column_lowest[side * 16 + lane] = view->exponents[column] + 158 - view->spreads[column];
        }
    nk_size_t const block_columns = pass ? nk_min_of_two(columns_count - pair * 32, 32) : 0;
    nk_size_t job = 0, step = 0;
    for (nk_size_t row_block = 0; row_block < (pass ? row_blocks : 1); row_block++) {
        nk_dots_scaled_block_sapphireamx_t const block = nk_dots_scaled_block_sapphireamx_(
            c, c_stride, panel_start + row_block * 32, nk_min_of_two(valid_rows - row_block * 32, 32), pair * 32,
            block_columns);
        if (pass) nk_dots_scaled_load_c_sapphireamx_(&block, chunk_start == 0, staging);
        for (nk_size_t depth_tile = 0; depth_tile < chunk_tiles; depth_tile++) {
            if (pass && narrow)
                nk_dots_scaled_multiply_i8_sapphireamx_(&block, &a_tiles[row_block * 2][depth_tile],
                                                        &a_tiles[row_block * 2 + 1][depth_tile],
                                                        &current[0][depth_tile], &current[1][depth_tile]);
            else if (pass)
                nk_dots_scaled_multiply_sapphireamx_(&block, &a_tiles[row_block * 2][depth_tile],
                                                     &a_tiles[row_block * 2 + 1][depth_tile], &current[0][depth_tile],
                                                     &current[1][depth_tile]);
            nk_dots_widen_pair_mxfp4_sapphireamx_(view, widened, column_lowest, widen_tile, widen_sides, chunk_start,
                                                  jobs, steps, ++step, &job, narrow);
        }
        if (pass) nk_dots_scaled_store_c_sapphireamx_(&block, staging);
    }
}

/** GEMM of @p a rows widened to BF16, or to I8 when every row and column spreads within 3 binades,
 *  against the columns packed by @c nk_dots_pack_mxfp4_sapphireamx, into F32 @p c: rows and
 *  columns rebased, before any tensor scale.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_mxfp4_sapphireamx_(                            //
    nk_e2m1x2_t const *a, nk_ue8m0_t const *a_scales, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns_count, nk_size_t depth, nk_size_t a_stride, nk_size_t a_scales_stride,
    nk_size_t c_stride, nk_size_t column_first, nk_size_t column_end) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != columns_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const columns = column_end - column_first;
    nk_dots_scaled_view_sapphireamx_t const view = nk_dots_scaled_window_sapphireamx_(
        nk_dots_scaled_view_mxfp4_sapphireamx_(b_packed, header->columns, depth), column_first, column_end);
    nk_size_t const column_tiles = view.padded / 16, pairs = nk_size_divide_round_up_(column_tiles, 2);
    // An empty depth gives zero sums, which the epilogues still finish
    if (view.depth_records == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, columns, c_stride);
        return nk_success_k;
    }
    // I8 values up to 96 keep |96 · 96| · depth below 2³¹
    int const narrow = depth <= 233016 && nk_dots_narrow_columns_mxfp4_sapphireamx_(&view) &&
                       nk_dots_narrow_rows_mxfp4_sapphireamx_((nk_u8_t const *)a_scales, a_scales_stride, rows,
                                                              depth / 32);
    nk_size_t const tile_depth = narrow ? 64 : 32, depth_tiles = nk_size_divide_round_up_(depth, tile_depth);
    // Both lanes share the tile buffers, as BF16 and I8 tiles are both 1 KB
    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[nk_dots_scaled_panel_tiles_sapphireamx_k]
                                             [nk_dots_scaled_chunk_tiles_sapphireamx_k];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[2][2][nk_dots_scaled_chunk_tiles_sapphireamx_k];
    nk_dots_state2x2_bf16_sapphireamx_t staging;
    nk_size_t const panel_rows = nk_dots_scaled_panel_tiles_sapphireamx_k * 16;
    nk_i32_t row_bases[nk_dots_scaled_panel_tiles_sapphireamx_k * 16];
    nk_i32_t row_spreads[nk_dots_scaled_panel_tiles_sapphireamx_k * 16];
    nk_i32_t column_lowest[32];

    nk_amx_tile_configure_sapphireamx_();
    for (nk_size_t panel_start = 0; panel_start < rows; panel_start += panel_rows) {
        nk_size_t const valid_rows = nk_min_of_two(rows - panel_start, panel_rows);
        nk_size_t const row_tiles = nk_size_divide_round_up_(valid_rows, 16);
        nk_size_t const row_blocks = nk_size_divide_round_up_(row_tiles, 2);
        for (nk_size_t row = 0; row < valid_rows; row++) {
            row_bases[row] = nk_ue8m0_base_sapphireamx_(a_scales, a_scales_stride, panel_start + row, depth,
                                                        &row_spreads[row]);
            // The I8 lane shifts blocks by their code less the lowest, the largest less the spread
            if (narrow) row_bases[row] += 158 - row_spreads[row];
        }
        for (nk_size_t chunk_start = 0; chunk_start < depth_tiles;
             chunk_start += nk_dots_scaled_chunk_tiles_sapphireamx_k) {
            nk_size_t const chunk_tiles = nk_min_of_two(depth_tiles - chunk_start,
                                                        nk_dots_scaled_chunk_tiles_sapphireamx_k);
            nk_dots_widen_a_chunk_mxfp4_sapphireamx_(a_tiles, (nk_u8_t const *)a, a_stride, (nk_u8_t const *)a_scales,
                                                     a_scales_stride, row_bases, panel_start, valid_rows, row_tiles,
                                                     chunk_start, chunk_tiles, depth, narrow);
            // Pass 0 widens the first pair; pass p multiplies pair p − 1 and widens pair p
            for (nk_size_t pass = 0; pass <= pairs; pass++)
                nk_dots_scaled_pass_mxfp4_sapphireamx_(&view, a_tiles, b_tiles, &staging, column_lowest, c, c_stride,
                                                       columns, panel_start, valid_rows, row_blocks, chunk_start,
                                                       chunk_tiles, pass, narrow);
        }
        // I8 sums are relative sums times 2^(30 − spread) per side, scaled out after the last chunk
        for (nk_size_t row = 0; narrow && row < valid_rows; row++) {
            nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c, (panel_start + row) * c_stride);
            for (nk_size_t column = 0; column < columns; column += 16) {
                __mmask16 const column_m16 = columns - column < 16
                                                 ? (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)(columns - column))
                                                 : (__mmask16)0xFFFF;
                __m512i const exponents_i32x16 = _mm512_sub_epi32(
                    _mm512_set1_epi32(60 - row_spreads[row]),
                    _mm512_maskz_loadu_epi32(column_m16, view.spreads + column));
                __m512 const sums_f32x16 = _mm512_cvtepi32_ps(_mm512_maskz_loadu_epi32(column_m16, c_row + column));
                _mm512_mask_storeu_ps(c_row + column, column_m16,
                                      _mm512_scalef_ps(sums_f32x16, _mm512_cvtepi32_ps(exponents_i32x16)));
            }
        }
    }
    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles of group @p depth_group of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_mxfp4_sapphireamx_(
    nk_e2m1x2_t const *vectors, nk_ue8m0_t const *scales, nk_size_t depth, nk_size_t stride, nk_size_t scales_stride,
    nk_i32_t const *row_bases, nk_i32_t const *column_bases, nk_size_t row_tile, nk_size_t valid_rows,
    nk_size_t column_tile, nk_size_t valid_columns, nk_size_t depth_group, nk_dots_a16x32_bf16_sapphireamx_t *a_tiles,
    nk_dots_a16x32_bf16_sapphireamx_t *b_src_tiles, nk_dots_b32x16_bf16_sapphireamx_t *b_tiles) {
    for (int tile_index = 0; tile_index < 3; tile_index++) {
        nk_size_t const depth_start = depth_group * 96 + tile_index * 32;
        nk_size_t const valid_depth = (depth_start + 32 <= depth) ? 32
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_mxfp4_sapphireamx_(&a_tiles[tile_index], vectors, stride, scales, scales_stride, row_bases,
                                          row_tile, depth_start, valid_rows, valid_depth);
        if (row_tile == column_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_bf16_sapphireamx_(&a_tiles[tile_index], &b_tiles[tile_index]);
            continue;
        }
        nk_dots_load_a_mxfp4_sapphireamx_(&b_src_tiles[tile_index], vectors, stride, scales, scales_stride,
                                          column_bases, column_tile, depth_start, valid_columns, valid_depth);
        nk_dots_pack_transposed_bf16_sapphireamx_(&b_src_tiles[tile_index], &b_tiles[tile_index]);
    }
}

/** Gram upper triangle of @p vectors widened to BF16, on AMX tiles, covering rows from
 *  @p rows_begin up to @p rows_end: vectors rebased, before any tensor scale. */
NUMKONG_INLINE nk_status_t nk_gram_mxfp4_sapphireamx_(                                             //
    nk_e2m1x2_t const *vectors, nk_ue8m0_t const *scales, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_size_t scales_stride, nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin,
    nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Depth is walked in groups of 3 tiles × 32 elements
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(nk_size_divide_round_up_(depth, 32), 3);

    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[3];
    nk_dots_a16x32_bf16_sapphireamx_t b_src_tiles[3];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[3];
    nk_dots_state_bf16_sapphireamx_t state;
    nk_i32_t row_bases[16], column_bases[16];

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);
        nk_dots_bases_ue8m0_sapphireamx_(scales, scales_stride, row_tile, valid_rows, 16, depth, row_bases);

        for (nk_size_t column_tile = row_tile; column_tile < vector_count; column_tile += 16) {
            nk_size_t const valid_columns = (column_tile + 16 <= vector_count) ? 16 : (vector_count - column_tile);
            nk_dots_bases_ue8m0_sapphireamx_(scales, scales_stride, column_tile, valid_columns, 16, depth,
                                             column_bases);

            nk_dots_init_bf16_sapphireamx_(&state);

            for (nk_size_t depth_group = 0; depth_group < depth_tile_groups; depth_group++) {
                nk_dots_load_gram_mxfp4_sapphireamx_(vectors, scales, depth, stride, scales_stride, row_bases,
                                                     column_bases, row_tile, valid_rows, column_tile, valid_columns,
                                                     depth_group, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_bf16_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_dots_symmetric_store_sapphireamx_(                                                          //
                state.data, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + column_tile, //
                result_stride, valid_rows, valid_columns, column_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion MXFP4 Floats

/*  MXFP6 and MXFP8 keep one code per byte and one UE8M0 scale per 32 codes, so they share one
 *  record layout, one GEMM and one Gram schedule: each format passes its 256-entry BF16 table of
 *  codes, and only the exact refinement past the window stays per format. */
#pragma region MX Byte Floats

/** BF16 values of the 256 E4M3 codes, NaNs quiet. */
static nk_u16_t const nk_e4m3_bf16_lut_sapphireamx_[256] = {
    0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60, 0x3C80, 0x3C90, 0x3CA0, 0x3CB0, 0x3CC0, 0x3CD0,
    0x3CE0, 0x3CF0, 0x3D00, 0x3D10, 0x3D20, 0x3D30, 0x3D40, 0x3D50, 0x3D60, 0x3D70, 0x3D80, 0x3D90, 0x3DA0, 0x3DB0,
    0x3DC0, 0x3DD0, 0x3DE0, 0x3DF0, 0x3E00, 0x3E10, 0x3E20, 0x3E30, 0x3E40, 0x3E50, 0x3E60, 0x3E70, 0x3E80, 0x3E90,
    0x3EA0, 0x3EB0, 0x3EC0, 0x3ED0, 0x3EE0, 0x3EF0, 0x3F00, 0x3F10, 0x3F20, 0x3F30, 0x3F40, 0x3F50, 0x3F60, 0x3F70,
    0x3F80, 0x3F90, 0x3FA0, 0x3FB0, 0x3FC0, 0x3FD0, 0x3FE0, 0x3FF0, 0x4000, 0x4010, 0x4020, 0x4030, 0x4040, 0x4050,
    0x4060, 0x4070, 0x4080, 0x4090, 0x40A0, 0x40B0, 0x40C0, 0x40D0, 0x40E0, 0x40F0, 0x4100, 0x4110, 0x4120, 0x4130,
    0x4140, 0x4150, 0x4160, 0x4170, 0x4180, 0x4190, 0x41A0, 0x41B0, 0x41C0, 0x41D0, 0x41E0, 0x41F0, 0x4200, 0x4210,
    0x4220, 0x4230, 0x4240, 0x4250, 0x4260, 0x4270, 0x4280, 0x4290, 0x42A0, 0x42B0, 0x42C0, 0x42D0, 0x42E0, 0x42F0,
    0x4300, 0x4310, 0x4320, 0x4330, 0x4340, 0x4350, 0x4360, 0x4370, 0x4380, 0x4390, 0x43A0, 0x43B0, 0x43C0, 0x43D0,
    0x43E0, 0x7FC0, 0x8000, 0xBB00, 0xBB80, 0xBBC0, 0xBC00, 0xBC20, 0xBC40, 0xBC60, 0xBC80, 0xBC90, 0xBCA0, 0xBCB0,
    0xBCC0, 0xBCD0, 0xBCE0, 0xBCF0, 0xBD00, 0xBD10, 0xBD20, 0xBD30, 0xBD40, 0xBD50, 0xBD60, 0xBD70, 0xBD80, 0xBD90,
    0xBDA0, 0xBDB0, 0xBDC0, 0xBDD0, 0xBDE0, 0xBDF0, 0xBE00, 0xBE10, 0xBE20, 0xBE30, 0xBE40, 0xBE50, 0xBE60, 0xBE70,
    0xBE80, 0xBE90, 0xBEA0, 0xBEB0, 0xBEC0, 0xBED0, 0xBEE0, 0xBEF0, 0xBF00, 0xBF10, 0xBF20, 0xBF30, 0xBF40, 0xBF50,
    0xBF60, 0xBF70, 0xBF80, 0xBF90, 0xBFA0, 0xBFB0, 0xBFC0, 0xBFD0, 0xBFE0, 0xBFF0, 0xC000, 0xC010, 0xC020, 0xC030,
    0xC040, 0xC050, 0xC060, 0xC070, 0xC080, 0xC090, 0xC0A0, 0xC0B0, 0xC0C0, 0xC0D0, 0xC0E0, 0xC0F0, 0xC100, 0xC110,
    0xC120, 0xC130, 0xC140, 0xC150, 0xC160, 0xC170, 0xC180, 0xC190, 0xC1A0, 0xC1B0, 0xC1C0, 0xC1D0, 0xC1E0, 0xC1F0,
    0xC200, 0xC210, 0xC220, 0xC230, 0xC240, 0xC250, 0xC260, 0xC270, 0xC280, 0xC290, 0xC2A0, 0xC2B0, 0xC2C0, 0xC2D0,
    0xC2E0, 0xC2F0, 0xC300, 0xC310, 0xC320, 0xC330, 0xC340, 0xC350, 0xC360, 0xC370, 0xC380, 0xC390, 0xC3A0, 0xC3B0,
    0xC3C0, 0xC3D0, 0xC3E0, 0x7FC0};

/** BF16 values of the 256 E5M2 codes, NaNs quiet. */
static nk_u16_t const nk_e5m2_bf16_lut_sapphireamx_[256] = {
    0x0000, 0x3780, 0x3800, 0x3840, 0x3880, 0x38A0, 0x38C0, 0x38E0, 0x3900, 0x3920, 0x3940, 0x3960, 0x3980, 0x39A0,
    0x39C0, 0x39E0, 0x3A00, 0x3A20, 0x3A40, 0x3A60, 0x3A80, 0x3AA0, 0x3AC0, 0x3AE0, 0x3B00, 0x3B20, 0x3B40, 0x3B60,
    0x3B80, 0x3BA0, 0x3BC0, 0x3BE0, 0x3C00, 0x3C20, 0x3C40, 0x3C60, 0x3C80, 0x3CA0, 0x3CC0, 0x3CE0, 0x3D00, 0x3D20,
    0x3D40, 0x3D60, 0x3D80, 0x3DA0, 0x3DC0, 0x3DE0, 0x3E00, 0x3E20, 0x3E40, 0x3E60, 0x3E80, 0x3EA0, 0x3EC0, 0x3EE0,
    0x3F00, 0x3F20, 0x3F40, 0x3F60, 0x3F80, 0x3FA0, 0x3FC0, 0x3FE0, 0x4000, 0x4020, 0x4040, 0x4060, 0x4080, 0x40A0,
    0x40C0, 0x40E0, 0x4100, 0x4120, 0x4140, 0x4160, 0x4180, 0x41A0, 0x41C0, 0x41E0, 0x4200, 0x4220, 0x4240, 0x4260,
    0x4280, 0x42A0, 0x42C0, 0x42E0, 0x4300, 0x4320, 0x4340, 0x4360, 0x4380, 0x43A0, 0x43C0, 0x43E0, 0x4400, 0x4420,
    0x4440, 0x4460, 0x4480, 0x44A0, 0x44C0, 0x44E0, 0x4500, 0x4520, 0x4540, 0x4560, 0x4580, 0x45A0, 0x45C0, 0x45E0,
    0x4600, 0x4620, 0x4640, 0x4660, 0x4680, 0x46A0, 0x46C0, 0x46E0, 0x4700, 0x4720, 0x4740, 0x4760, 0x7F80, 0x7FC0,
    0x7FC0, 0x7FC0, 0x8000, 0xB780, 0xB800, 0xB840, 0xB880, 0xB8A0, 0xB8C0, 0xB8E0, 0xB900, 0xB920, 0xB940, 0xB960,
    0xB980, 0xB9A0, 0xB9C0, 0xB9E0, 0xBA00, 0xBA20, 0xBA40, 0xBA60, 0xBA80, 0xBAA0, 0xBAC0, 0xBAE0, 0xBB00, 0xBB20,
    0xBB40, 0xBB60, 0xBB80, 0xBBA0, 0xBBC0, 0xBBE0, 0xBC00, 0xBC20, 0xBC40, 0xBC60, 0xBC80, 0xBCA0, 0xBCC0, 0xBCE0,
    0xBD00, 0xBD20, 0xBD40, 0xBD60, 0xBD80, 0xBDA0, 0xBDC0, 0xBDE0, 0xBE00, 0xBE20, 0xBE40, 0xBE60, 0xBE80, 0xBEA0,
    0xBEC0, 0xBEE0, 0xBF00, 0xBF20, 0xBF40, 0xBF60, 0xBF80, 0xBFA0, 0xBFC0, 0xBFE0, 0xC000, 0xC020, 0xC040, 0xC060,
    0xC080, 0xC0A0, 0xC0C0, 0xC0E0, 0xC100, 0xC120, 0xC140, 0xC160, 0xC180, 0xC1A0, 0xC1C0, 0xC1E0, 0xC200, 0xC220,
    0xC240, 0xC260, 0xC280, 0xC2A0, 0xC2C0, 0xC2E0, 0xC300, 0xC320, 0xC340, 0xC360, 0xC380, 0xC3A0, 0xC3C0, 0xC3E0,
    0xC400, 0xC420, 0xC440, 0xC460, 0xC480, 0xC4A0, 0xC4C0, 0xC4E0, 0xC500, 0xC520, 0xC540, 0xC560, 0xC580, 0xC5A0,
    0xC5C0, 0xC5E0, 0xC600, 0xC620, 0xC640, 0xC660, 0xC680, 0xC6A0, 0xC6C0, 0xC6E0, 0xC700, 0xC720, 0xC740, 0xC760,
    0xFF80, 0x7FC0, 0x7FC0, 0x7FC0};

/** BF16 values of the 256 E2M3 codes, the top two bits ignored. */
static nk_u16_t const nk_e2m3_bf16_lut_sapphireamx_[256] = {
    0x0000, 0x3E00, 0x3E80, 0x3EC0, 0x3F00, 0x3F20, 0x3F40, 0x3F60, 0x3F80, 0x3F90, 0x3FA0, 0x3FB0, 0x3FC0, 0x3FD0,
    0x3FE0, 0x3FF0, 0x4000, 0x4010, 0x4020, 0x4030, 0x4040, 0x4050, 0x4060, 0x4070, 0x4080, 0x4090, 0x40A0, 0x40B0,
    0x40C0, 0x40D0, 0x40E0, 0x40F0, 0x8000, 0xBE00, 0xBE80, 0xBEC0, 0xBF00, 0xBF20, 0xBF40, 0xBF60, 0xBF80, 0xBF90,
    0xBFA0, 0xBFB0, 0xBFC0, 0xBFD0, 0xBFE0, 0xBFF0, 0xC000, 0xC010, 0xC020, 0xC030, 0xC040, 0xC050, 0xC060, 0xC070,
    0xC080, 0xC090, 0xC0A0, 0xC0B0, 0xC0C0, 0xC0D0, 0xC0E0, 0xC0F0, 0x0000, 0x3E00, 0x3E80, 0x3EC0, 0x3F00, 0x3F20,
    0x3F40, 0x3F60, 0x3F80, 0x3F90, 0x3FA0, 0x3FB0, 0x3FC0, 0x3FD0, 0x3FE0, 0x3FF0, 0x4000, 0x4010, 0x4020, 0x4030,
    0x4040, 0x4050, 0x4060, 0x4070, 0x4080, 0x4090, 0x40A0, 0x40B0, 0x40C0, 0x40D0, 0x40E0, 0x40F0, 0x8000, 0xBE00,
    0xBE80, 0xBEC0, 0xBF00, 0xBF20, 0xBF40, 0xBF60, 0xBF80, 0xBF90, 0xBFA0, 0xBFB0, 0xBFC0, 0xBFD0, 0xBFE0, 0xBFF0,
    0xC000, 0xC010, 0xC020, 0xC030, 0xC040, 0xC050, 0xC060, 0xC070, 0xC080, 0xC090, 0xC0A0, 0xC0B0, 0xC0C0, 0xC0D0,
    0xC0E0, 0xC0F0, 0x0000, 0x3E00, 0x3E80, 0x3EC0, 0x3F00, 0x3F20, 0x3F40, 0x3F60, 0x3F80, 0x3F90, 0x3FA0, 0x3FB0,
    0x3FC0, 0x3FD0, 0x3FE0, 0x3FF0, 0x4000, 0x4010, 0x4020, 0x4030, 0x4040, 0x4050, 0x4060, 0x4070, 0x4080, 0x4090,
    0x40A0, 0x40B0, 0x40C0, 0x40D0, 0x40E0, 0x40F0, 0x8000, 0xBE00, 0xBE80, 0xBEC0, 0xBF00, 0xBF20, 0xBF40, 0xBF60,
    0xBF80, 0xBF90, 0xBFA0, 0xBFB0, 0xBFC0, 0xBFD0, 0xBFE0, 0xBFF0, 0xC000, 0xC010, 0xC020, 0xC030, 0xC040, 0xC050,
    0xC060, 0xC070, 0xC080, 0xC090, 0xC0A0, 0xC0B0, 0xC0C0, 0xC0D0, 0xC0E0, 0xC0F0, 0x0000, 0x3E00, 0x3E80, 0x3EC0,
    0x3F00, 0x3F20, 0x3F40, 0x3F60, 0x3F80, 0x3F90, 0x3FA0, 0x3FB0, 0x3FC0, 0x3FD0, 0x3FE0, 0x3FF0, 0x4000, 0x4010,
    0x4020, 0x4030, 0x4040, 0x4050, 0x4060, 0x4070, 0x4080, 0x4090, 0x40A0, 0x40B0, 0x40C0, 0x40D0, 0x40E0, 0x40F0,
    0x8000, 0xBE00, 0xBE80, 0xBEC0, 0xBF00, 0xBF20, 0xBF40, 0xBF60, 0xBF80, 0xBF90, 0xBFA0, 0xBFB0, 0xBFC0, 0xBFD0,
    0xBFE0, 0xBFF0, 0xC000, 0xC010, 0xC020, 0xC030, 0xC040, 0xC050, 0xC060, 0xC070, 0xC080, 0xC090, 0xC0A0, 0xC0B0,
    0xC0C0, 0xC0D0, 0xC0E0, 0xC0F0};

/** BF16 values of the 256 E3M2 codes, the top two bits ignored. */
static nk_u16_t const nk_e3m2_bf16_lut_sapphireamx_[256] = {
    0x0000, 0x3D80, 0x3E00, 0x3E40, 0x3E80, 0x3EA0, 0x3EC0, 0x3EE0, 0x3F00, 0x3F20, 0x3F40, 0x3F60, 0x3F80, 0x3FA0,
    0x3FC0, 0x3FE0, 0x4000, 0x4020, 0x4040, 0x4060, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100, 0x4120, 0x4140, 0x4160,
    0x4180, 0x41A0, 0x41C0, 0x41E0, 0x8000, 0xBD80, 0xBE00, 0xBE40, 0xBE80, 0xBEA0, 0xBEC0, 0xBEE0, 0xBF00, 0xBF20,
    0xBF40, 0xBF60, 0xBF80, 0xBFA0, 0xBFC0, 0xBFE0, 0xC000, 0xC020, 0xC040, 0xC060, 0xC080, 0xC0A0, 0xC0C0, 0xC0E0,
    0xC100, 0xC120, 0xC140, 0xC160, 0xC180, 0xC1A0, 0xC1C0, 0xC1E0, 0x0000, 0x3D80, 0x3E00, 0x3E40, 0x3E80, 0x3EA0,
    0x3EC0, 0x3EE0, 0x3F00, 0x3F20, 0x3F40, 0x3F60, 0x3F80, 0x3FA0, 0x3FC0, 0x3FE0, 0x4000, 0x4020, 0x4040, 0x4060,
    0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100, 0x4120, 0x4140, 0x4160, 0x4180, 0x41A0, 0x41C0, 0x41E0, 0x8000, 0xBD80,
    0xBE00, 0xBE40, 0xBE80, 0xBEA0, 0xBEC0, 0xBEE0, 0xBF00, 0xBF20, 0xBF40, 0xBF60, 0xBF80, 0xBFA0, 0xBFC0, 0xBFE0,
    0xC000, 0xC020, 0xC040, 0xC060, 0xC080, 0xC0A0, 0xC0C0, 0xC0E0, 0xC100, 0xC120, 0xC140, 0xC160, 0xC180, 0xC1A0,
    0xC1C0, 0xC1E0, 0x0000, 0x3D80, 0x3E00, 0x3E40, 0x3E80, 0x3EA0, 0x3EC0, 0x3EE0, 0x3F00, 0x3F20, 0x3F40, 0x3F60,
    0x3F80, 0x3FA0, 0x3FC0, 0x3FE0, 0x4000, 0x4020, 0x4040, 0x4060, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100, 0x4120,
    0x4140, 0x4160, 0x4180, 0x41A0, 0x41C0, 0x41E0, 0x8000, 0xBD80, 0xBE00, 0xBE40, 0xBE80, 0xBEA0, 0xBEC0, 0xBEE0,
    0xBF00, 0xBF20, 0xBF40, 0xBF60, 0xBF80, 0xBFA0, 0xBFC0, 0xBFE0, 0xC000, 0xC020, 0xC040, 0xC060, 0xC080, 0xC0A0,
    0xC0C0, 0xC0E0, 0xC100, 0xC120, 0xC140, 0xC160, 0xC180, 0xC1A0, 0xC1C0, 0xC1E0, 0x0000, 0x3D80, 0x3E00, 0x3E40,
    0x3E80, 0x3EA0, 0x3EC0, 0x3EE0, 0x3F00, 0x3F20, 0x3F40, 0x3F60, 0x3F80, 0x3FA0, 0x3FC0, 0x3FE0, 0x4000, 0x4020,
    0x4040, 0x4060, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100, 0x4120, 0x4140, 0x4160, 0x4180, 0x41A0, 0x41C0, 0x41E0,
    0x8000, 0xBD80, 0xBE00, 0xBE40, 0xBE80, 0xBEA0, 0xBEC0, 0xBEE0, 0xBF00, 0xBF20, 0xBF40, 0xBF60, 0xBF80, 0xBFA0,
    0xBFC0, 0xBFE0, 0xC000, 0xC020, 0xC040, 0xC060, 0xC080, 0xC0A0, 0xC0C0, 0xC0E0, 0xC100, 0xC120, 0xC140, 0xC160,
    0xC180, 0xC1A0, 0xC1C0, 0xC1E0};

/** 32 codes as the BF16 values @p lut, 256 entries, gives them. */
NUMKONG_INLINE __m512i nk_table_u8x32_to_bf16x32_sapphireamx_(nk_u16_t const *lut, __m256i codes_u8x32) {
    __m512i const codes_u16x32 = _mm512_cvtepu8_epi16(codes_u8x32);
    __m512i const first_bf16x32 = _mm512_permutex2var_epi16(_mm512_loadu_si512(lut), codes_u16x32,
                                                            _mm512_loadu_si512(lut + 32));
    __m512i const second_bf16x32 = _mm512_permutex2var_epi16(_mm512_loadu_si512(lut + 64), codes_u16x32,
                                                             _mm512_loadu_si512(lut + 96));
    __m512i const third_bf16x32 = _mm512_permutex2var_epi16(_mm512_loadu_si512(lut + 128), codes_u16x32,
                                                            _mm512_loadu_si512(lut + 160));
    __m512i const fourth_bf16x32 = _mm512_permutex2var_epi16(_mm512_loadu_si512(lut + 192), codes_u16x32,
                                                             _mm512_loadu_si512(lut + 224));
    __mmask32 const sixth_m32 = _mm512_test_epi16_mask(codes_u16x32, _mm512_set1_epi16(0x40));
    __mmask32 const seventh_m32 = _mm512_test_epi16_mask(codes_u16x32, _mm512_set1_epi16(0x80));
    return _mm512_mask_mov_epi16(_mm512_mask_mov_epi16(first_bf16x32, sixth_m32, second_bf16x32), seventh_m32,
                                 _mm512_mask_mov_epi16(third_bf16x32, sixth_m32, fourth_bf16x32));
}

NUMKONG_INLINE __m512i nk_ue8m0_widen_bf16_sapphireamx_(nk_u16_t const *lut, nk_u8_t const *values, nk_size_t stride,
                                                        nk_u8_t const *scales, nk_size_t scales_stride, nk_i32_t base,
                                                        nk_size_t row, nk_size_t first, nk_size_t valid) {
    __m512i const values_bf16x32 = nk_table_u8x32_to_bf16x32_sapphireamx_(
        lut, _mm256_maskz_loadu_epi8(nk_dots_valid_mask_bf16_sapphireamx_(valid), values + row * stride + first));
    nk_f32_t const scale = nk_relative_ue8m0_to_f32_serial_(scales[row * scales_stride + first / 32], base);
    return nk_scaled_halves_to_bf16x32_sapphireamx_(
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(values_bf16x32)), 16)),
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(values_bf16x32, 1)), 16)),
        scale, scale);
}

/** Squared norm of row @p row over @p depth elements of the BF16 values the GEMM multiplies,
 *  rebased by @p base, summed in F32. */
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_ue8m0_sapphireamx_(nk_u16_t const *lut, nk_u8_t const *values, nk_size_t stride,
                                                         nk_u8_t const *scales, nk_size_t scales_stride, nk_i32_t base,
                                                         nk_size_t row, nk_size_t depth) {
    __m512 sum_f32x16 = _mm512_setzero_ps();
    for (nk_size_t first = 0; first < depth; first += 32)
        sum_f32x16 = nk_dots_sumsq_step_bf16x32_sapphireamx_(
            sum_f32x16, nk_ue8m0_widen_bf16_sapphireamx_(lut, values, stride, scales, scales_stride, base, row, first,
                                                         depth - first < 32 ? depth - first : 32));
    return _mm512_reduce_add_ps(sum_f32x16);
}

/** Loads rows @p first_row to <tt>first_row + 16</tt> of @p values and @p scales, row r rebased by
 *  @p bases[r], into a BF16 A tile, zeros past @p valid_rows rows and @p valid_columns elements
 *  from @p depth_offset. A tile past the depth stays zero without reading scales past the row. */
NUMKONG_INLINE void nk_dots_load_a_ue8m0_sapphireamx_(nk_u16_t const *lut, nk_dots_a16x32_bf16_sapphireamx_t *a_tile,
                                                      nk_u8_t const *values, nk_size_t stride, nk_u8_t const *scales,
                                                      nk_size_t scales_stride, nk_i32_t const *bases,
                                                      nk_size_t first_row, nk_size_t depth_offset, nk_size_t valid_rows,
                                                      nk_size_t valid_columns) {
    if (!valid_columns) valid_rows = 0;
    for (nk_size_t row = 0; row < 16; row++)
        _mm512_store_si512(
            (__m512i *)a_tile->data[row],
            row < valid_rows ? nk_ue8m0_widen_bf16_sapphireamx_(lut, values, stride, scales, scales_stride, bases[row],
                                                                first_row + row, depth_offset, valid_columns)
                             : _mm512_setzero_si512());
    nk_compiler_barrier_sapphireamx_();
}

/** 32 codes as the BF16 values @p lut gives them, each times two to the power in its lane of
 *  @p exponents_i16x32 shifted into the exponent field, zero off @p live_i16x32, keeping zeros,
 *  infinities and NaNs. */
NUMKONG_INLINE __m512i nk_ue8m0_scaled_to_bf16x32_sapphireamx_(nk_u16_t const *lut, __m256i codes_u8x32,
                                                               __m512i exponents_i16x32, __m512i live_i16x32) {
    __m512i const values_bf16x32 = nk_table_u8x32_to_bf16x32_sapphireamx_(lut, codes_u8x32);
    __mmask32 const live_m32 = _mm512_test_epi16_mask(live_i16x32, live_i16x32);
    __mmask32 const finite_m32 = _mm512_test_epi16_mask(values_bf16x32, _mm512_set1_epi16(0x7FFF)) &
                                 _mm512_cmpneq_epi16_mask(_mm512_and_si512(values_bf16x32, _mm512_set1_epi16(0x7F80)),
                                                          _mm512_set1_epi16(0x7F80));
    return _mm512_mask_add_epi16(_mm512_maskz_mov_epi16(live_m32, values_bf16x32), finite_m32 & live_m32,
                                 values_bf16x32, exponents_i16x32);
}

/** Widens one MX record, 32 depths, into a BF16 B tile, each column rebased by its @p bases. */
NUMKONG_INLINE void nk_dots_widen_ue8m0_sapphireamx_(nk_u16_t const *lut, nk_dots_b32x16_bf16_sapphireamx_t *b_tile,
                                                     nk_u8_t const *record, nk_i32_t const *bases) {
    __m512i exponents_i16x32, live_i16x32, nan_i16x32;
    int const any_nan = nk_dots_lanes_ue8m0_sapphireamx_(record + 512, bases, &exponents_i16x32, &live_i16x32,
                                                         &nan_i16x32);
    for (nk_size_t row = 0; row < 16; row++)
        _mm512_store_si512(b_tile->data[row], nk_ue8m0_scaled_to_bf16x32_sapphireamx_(
                                                  lut, _mm256_loadu_si256((__m256i const *)(record + row * 32)),
                                                  exponents_i16x32, live_i16x32));
    if (any_nan)
        for (nk_size_t row = 0; row < 16; row++)
            _mm512_store_si512(b_tile->data[row], _mm512_or_si512(_mm512_load_si512(b_tile->data[row]), nan_i16x32));
}

/** Widens depth tile @p depth_tile of MX rows @p first_row to <tt>first_row + 16</tt> into a BF16
 *  A tile, row r rebased by @p bases[r], with zeros past @p valid_rows rows and past
 *  @p valid_depth elements. */
NUMKONG_INLINE void nk_dots_widen_a_ue8m0_sapphireamx_(nk_u16_t const *lut, nk_dots_a16x32_bf16_sapphireamx_t *a_tile,
                                                       nk_u8_t const *values, nk_size_t stride, nk_u8_t const *scales,
                                                       nk_size_t scales_stride, nk_i32_t const *bases,
                                                       nk_size_t first_row, nk_size_t depth_tile, nk_size_t valid_rows,
                                                       nk_size_t valid_depth) {
    __mmask32 const bytes_m32 = valid_depth < 32 ? (__mmask32)_bzhi_u32(0xFFFFFFFFu, (unsigned int)valid_depth)
                                                 : (__mmask32)0xFFFFFFFFu;
    for (nk_size_t row = 0; row < 16; row++) {
        if (row >= valid_rows || !valid_depth) {
            _mm512_store_si512(a_tile->data[row], _mm512_setzero_si512());
            continue;
        }
        nk_u8_t const code = scales[(first_row + row) * scales_stride + depth_tile];
        __m512i const widened_bf16x32 = nk_ue8m0_scaled_to_bf16x32_sapphireamx_(
            lut, _mm256_maskz_loadu_epi8(bytes_m32, values + (first_row + row) * stride + depth_tile * 32),
            _mm512_set1_epi16((short)((code - 127 - bases[row]) << 7)),
            _mm512_set1_epi16(code == 0 || code == 255 ? 0 : 0x7FFF));
        _mm512_store_si512(a_tile->data[row], code == 255 ? _mm512_set1_epi16(0x7FC0) : widened_bf16x32);
    }
    nk_compiler_barrier_sapphireamx_();
}

/** Widens the @p chunk_tiles depth tiles from @p chunk_start of @p row_tiles row tiles of a panel
 *  starting at @p panel_start into @p a_tiles. */
NUMKONG_INLINE void nk_dots_widen_a_chunk_ue8m0_sapphireamx_(
    nk_u16_t const *lut, nk_dots_a16x32_bf16_sapphireamx_t (*a_tiles)[nk_dots_scaled_chunk_tiles_sapphireamx_k],
    nk_u8_t const *a, nk_size_t a_stride, nk_u8_t const *a_scales, nk_size_t a_scales_stride, nk_i32_t const *row_bases,
    nk_size_t panel_start, nk_size_t valid_rows, nk_size_t row_tiles, nk_size_t chunk_start, nk_size_t chunk_tiles,
    nk_size_t depth) {
    for (nk_size_t row_tile = 0; row_tile < row_tiles; row_tile++)
        for (nk_size_t depth_tile = 0; depth_tile < chunk_tiles; depth_tile++)
            nk_dots_widen_a_ue8m0_sapphireamx_(lut, &a_tiles[row_tile][depth_tile], a, a_stride, a_scales,
                                               a_scales_stride, row_bases + row_tile * 16, panel_start + row_tile * 16,
                                               chunk_start + depth_tile, nk_min_of_two(valid_rows - row_tile * 16, 16),
                                               nk_min_of_two(depth - (chunk_start + depth_tile) * 32, 32));
}

NUMKONG_INLINE nk_dots_scaled_view_sapphireamx_t nk_dots_scaled_view_ue8m0_sapphireamx_(void const *b_packed,
                                                                                        nk_size_t column_count,
                                                                                        nk_size_t depth) {
    return nk_dots_scaled_view_sapphireamx_(b_packed, column_count, depth, 32, 528);
}

/** Gathers the 32 codes of column @p column in block @p block of an MX pack into @p codes and
 *  returns the address of the column's scale byte there. */
NUMKONG_INLINE nk_u8_t const *nk_dots_scaled_column_block_sapphireamx_(nk_dots_scaled_view_sapphireamx_t const *view,
                                                                       nk_size_t column, nk_size_t block,
                                                                       nk_u8_t *codes) {
    nk_u8_t const *record = view->records + (column / 16 * view->depth_records + block) * view->record_bytes;
    nk_size_t const lane = column % 16;
    // The lane's 16-bit words in 16 rows; row 15's 4-byte read ends at byte 513 of the record
    _mm256_storeu_si256(
        (__m256i *)codes,
        _mm512_cvtepi32_epi16(_mm512_i32gather_epi32(
            _mm512_setr_epi32(0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480),
            (int const *)(record + lane * 2), 1)));
    return record + 512 + lane;
}

/** The smallest column spread that leaves the window with a row spreading @p row_spread, as
 *  @c nk_dots_scaled_exceeds_sapphireamx_ judges, which only grows with the column's spread. */
NUMKONG_INLINE nk_i32_t nk_dots_scaled_threshold_sapphireamx_(nk_i32_t row_spread, int normalized,
                                                              nk_i32_t spread_limit) {
    nk_i32_t threshold = 0;
    for (nk_i32_t step = 128; step; step /= 2)
        if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, threshold + step - 1, normalized, spread_limit))
            threshold += step;
    return threshold;
}

/** The cells an exact refinement recomputes, row by row: those whose row and column leave the
 *  window, columns spreading as a pack's @p spreads say, or in a Gram as their @p scales do. */
typedef struct nk_dots_scaled_cells_sapphireamx_t {
    nk_u8_t const *scales;
    nk_i32_t const *spreads;
    nk_size_t scales_stride, depth, row, rows_end, column, column_first, columns_end;
    nk_i32_t column_spread_max, threshold, spread_limit;
    int normalized;
} nk_dots_scaled_cells_sapphireamx_t;

/** The cells of @p rows A rows against pack @p b whose lines leave the window. */
NUMKONG_INLINE nk_dots_scaled_cells_sapphireamx_t nk_dots_scaled_cells_packed_sapphireamx_(
    nk_dots_scaled_view_sapphireamx_t const *b, nk_kernel_kind_t metric, nk_u8_t const *scales, nk_size_t scales_stride,
    nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_i32_t spread_limit) {
    nk_dots_scaled_cells_sapphireamx_t cells;
    cells.scales = scales, cells.spreads = b->spreads, cells.scales_stride = scales_stride, cells.depth = depth;
    cells.row = (nk_size_t)-1, cells.rows_end = rows, cells.column = columns, cells.columns_end = columns;
    cells.column_first = 0;
    cells.column_spread_max = nk_dots_scaled_spread_max_sapphireamx_(b->spreads, b->padded);
    cells.threshold = 0, cells.spread_limit = spread_limit, cells.normalized = metric != nk_kernel_dot_k;
    return cells;
}

/** The upper-triangle cells of Gram rows @p rows_begin up to @p rows_end whose lines leave the
 *  window, past the diagonal for normalized metrics. */
NUMKONG_INLINE nk_dots_scaled_cells_sapphireamx_t nk_dots_scaled_cells_symmetric_sapphireamx_(
    nk_kernel_kind_t metric, nk_u8_t const *scales, nk_size_t scales_stride, nk_size_t vector_count, nk_size_t depth,
    nk_size_t rows_begin, nk_size_t rows_end, nk_i32_t spread_limit) {
    nk_dots_scaled_cells_sapphireamx_t cells;
    cells.scales = scales, cells.spreads = NUMKONG_NULL, cells.scales_stride = scales_stride, cells.depth = depth;
    cells.row = rows_begin - 1, cells.rows_end = nk_min_of_two(rows_end, vector_count);
    cells.column = vector_count, cells.column_first = 0, cells.columns_end = vector_count, cells.column_spread_max = 0;
    for (nk_size_t column = rows_begin; column < vector_count; column++) {
        nk_i32_t spread;
        nk_ue8m0_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
        cells.column_spread_max = spread > cells.column_spread_max ? spread : cells.column_spread_max;
    }
    cells.threshold = 0, cells.spread_limit = spread_limit, cells.normalized = metric != nk_kernel_dot_k;
    return cells;
}

/** The first column from @p column whose spread reaches the threshold of @p cells, or the end. */
NUMKONG_INLINE nk_size_t nk_dots_scaled_next_exceeding_sapphireamx_(nk_dots_scaled_cells_sapphireamx_t const *cells,
                                                                    nk_size_t column) {
    for (; !cells->spreads && column < cells->columns_end; column++) {
        nk_i32_t spread;
        nk_ue8m0_base_sapphireamx_(cells->scales, cells->scales_stride, column, cells->depth, &spread);
        if (spread >= cells->threshold) return column;
    }
    for (; cells->spreads && column < cells->columns_end; column += 16) {
        __mmask16 const columns_m16 = (__mmask16)_bzhi_u32(
            0xFFFF, (unsigned int)nk_min_of_two(cells->columns_end - column, 16));
        __mmask16 const exceeding_m16 = _mm512_mask_cmpgt_epi32_mask(
            columns_m16, _mm512_maskz_loadu_epi32(columns_m16, cells->spreads + column),
            _mm512_set1_epi32(cells->threshold - 1));
        if (exceeding_m16) return column + _tzcnt_u32(exceeding_m16);
    }
    return cells->columns_end;
}

/** Advances @p cells to their next one; false when none is left. */
NUMKONG_INLINE int nk_dots_scaled_next_cell_sapphireamx_(nk_dots_scaled_cells_sapphireamx_t *cells) {
    for (;;) {
        cells->column = nk_dots_scaled_next_exceeding_sapphireamx_(cells, cells->column + 1);
        if (cells->column < cells->columns_end) return 1;
        if (++cells->row >= cells->rows_end) return 0;
        nk_i32_t row_spread;
        nk_ue8m0_base_sapphireamx_(cells->scales, cells->scales_stride, cells->row, cells->depth, &row_spread);
        cells->threshold = nk_dots_scaled_threshold_sapphireamx_(row_spread, cells->normalized, cells->spread_limit);
        // Rows within the window skip the scan, which starts one past the column named here
        cells->column = cells->column_spread_max < cells->threshold ? cells->columns_end
                        : cells->spreads                            ? cells->column_first - 1
                                                                    : cells->row + cells->normalized - 1;
    }
}

/** A wide dot with its squared norms finished as @p metric does: dots, angulars or euclideans. */
NUMKONG_INLINE nk_f32_t nk_dots_finalize_wide_sapphireamx_(nk_kernel_kind_t metric, nk_dot_wide_sum_t dot,
                                                           nk_dot_wide_sum_t a_sumsq, nk_dot_wide_sum_t b_sumsq) {
    if (metric == nk_kernel_angular_k) return nk_angular_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
    if (metric == nk_kernel_euclidean_k) return nk_euclidean_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
    return nk_dot_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
}

/** Spreads and rebasing exponents of columns @p first to @p end into @p spreads and @p exponents
 *  from their first slot, returning the largest spread. */
NUMKONG_INLINE nk_i32_t nk_ue8m0_chunk_spreads_sapphireamx_(nk_u8_t const *scales, nk_size_t scales_stride,
                                                            nk_size_t first, nk_size_t end, nk_size_t depth,
                                                            nk_i32_t *spreads, nk_i32_t *exponents) {
    nk_i32_t spread_max = 0;
    for (nk_size_t column = first; column < end; column++) {
        exponents[column - first] = nk_ue8m0_base_sapphireamx_(scales, scales_stride, column, depth,
                                                               &spreads[column - first]);
        spread_max = spreads[column - first] > spread_max ? spreads[column - first] : spread_max;
    }
    return spread_max;
}

/** Widens the records of the next column pair while the current pair multiplies, one depth chunk
 *  of one row block: the jobs spread evenly over the products, all before the first one. */
NUMKONG_INLINE void nk_dots_widen_pair_ue8m0_sapphireamx_(
    nk_u16_t const *lut, nk_dots_scaled_view_sapphireamx_t const *view,
    nk_dots_b32x16_bf16_sapphireamx_t (*widened)[nk_dots_scaled_chunk_tiles_sapphireamx_k], nk_size_t widen_tile,
    nk_size_t widen_sides, nk_size_t chunk_start, nk_size_t jobs, nk_size_t steps, nk_size_t step, nk_size_t *job) {
    for (; *job < jobs && (!steps || *job * steps < step * jobs); ++*job) {
        nk_size_t const side = *job % widen_sides, job_tile = *job / widen_sides;
        nk_u8_t const *record = view->records + ((widen_tile + side) * view->depth_records + chunk_start + job_tile) *
                                                    view->record_bytes;
        nk_dots_scaled_prefetch_sapphireamx_(view, record);
        nk_dots_widen_ue8m0_sapphireamx_(lut, &widened[side][job_tile], record,
                                         view->exponents + (widen_tile + side) * 16);
        nk_compiler_barrier_sapphireamx_();
    }
}

/** One pass of an MX GEMM depth chunk: pass 0 widens the first column pair, pass p multiplies
 *  pair p − 1 into the C blocks of every row block and widens pair p meanwhile. */
NUMKONG_INLINE void nk_dots_scaled_pass_ue8m0_sapphireamx_(
    nk_u16_t const *lut, nk_dots_scaled_view_sapphireamx_t const *view,
    nk_dots_a16x32_bf16_sapphireamx_t (*a_tiles)[nk_dots_scaled_chunk_tiles_sapphireamx_k],
    nk_dots_b32x16_bf16_sapphireamx_t (*b_tiles)[2][nk_dots_scaled_chunk_tiles_sapphireamx_k],
    nk_dots_state2x2_bf16_sapphireamx_t *staging, nk_f32_t *c, nk_size_t c_stride, nk_size_t columns_count,
    nk_size_t panel_start, nk_size_t valid_rows, nk_size_t row_blocks, nk_size_t chunk_start, nk_size_t chunk_tiles,
    nk_size_t pass) {
    nk_size_t const column_tiles = view->padded / 16;
    nk_size_t const pair = pass ? pass - 1 : 0, widen_tile = pass ? pair * 2 + 2 : 0;
    nk_size_t const widen_sides = widen_tile >= column_tiles ? 0 : widen_tile + 1 < column_tiles ? 2 : 1;
    nk_size_t const jobs = widen_sides * chunk_tiles, steps = pass ? row_blocks * chunk_tiles : 0;
    nk_dots_b32x16_bf16_sapphireamx_t(*current)[nk_dots_scaled_chunk_tiles_sapphireamx_k] = b_tiles[pair & 1];
    nk_dots_b32x16_bf16_sapphireamx_t(
        *widened)[nk_dots_scaled_chunk_tiles_sapphireamx_k] = b_tiles[pass ? (pair + 1) & 1 : 0];
    nk_size_t const block_columns = pass ? nk_min_of_two(columns_count - pair * 32, 32) : 0;
    nk_size_t job = 0, step = 0;
    for (nk_size_t row_block = 0; row_block < (pass ? row_blocks : 1); row_block++) {
        nk_dots_scaled_block_sapphireamx_t const block = nk_dots_scaled_block_sapphireamx_(
            c, c_stride, panel_start + row_block * 32, nk_min_of_two(valid_rows - row_block * 32, 32), pair * 32,
            block_columns);
        if (pass) nk_dots_scaled_load_c_sapphireamx_(&block, chunk_start == 0, staging);
        for (nk_size_t depth_tile = 0; depth_tile < chunk_tiles; depth_tile++) {
            if (pass)
                nk_dots_scaled_multiply_sapphireamx_(&block, &a_tiles[row_block * 2][depth_tile],
                                                     &a_tiles[row_block * 2 + 1][depth_tile], &current[0][depth_tile],
                                                     &current[1][depth_tile]);
            nk_dots_widen_pair_ue8m0_sapphireamx_(lut, view, widened, widen_tile, widen_sides, chunk_start, jobs, steps,
                                                  ++step, &job);
        }
        if (pass) nk_dots_scaled_store_c_sapphireamx_(&block, staging);
    }
}

/** GEMM of MX @p a rows widened to BF16 against the columns an MX pack holds, into F32 @p c: rows
 *  and columns rebased, before any tensor scale.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_ue8m0_sapphireamx_(                                                //
    nk_u16_t const *lut, nk_u8_t const *a, nk_u8_t const *a_scales, void const *b_packed, nk_f32_t *c,       //
    nk_size_t rows, nk_size_t columns_count, nk_size_t depth, nk_size_t a_stride, nk_size_t a_scales_stride, //
    nk_size_t c_stride, nk_size_t column_first, nk_size_t column_end) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != columns_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const columns = column_end - column_first;
    nk_dots_scaled_view_sapphireamx_t const view = nk_dots_scaled_window_sapphireamx_(
        nk_dots_scaled_view_ue8m0_sapphireamx_(b_packed, header->columns, depth), column_first, column_end);
    nk_size_t const pairs = nk_size_divide_round_up_(view.padded / 16, 2);
    // An empty depth gives zero sums, which the epilogues still finish
    if (view.depth_records == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, columns, c_stride);
        return nk_success_k;
    }
    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[nk_dots_scaled_panel_tiles_sapphireamx_k]
                                             [nk_dots_scaled_chunk_tiles_sapphireamx_k];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[2][2][nk_dots_scaled_chunk_tiles_sapphireamx_k];
    nk_dots_state2x2_bf16_sapphireamx_t staging;
    nk_size_t const panel_rows = nk_dots_scaled_panel_tiles_sapphireamx_k * 16;
    nk_i32_t row_bases[nk_dots_scaled_panel_tiles_sapphireamx_k * 16];

    nk_amx_tile_configure_sapphireamx_();
    for (nk_size_t panel_start = 0; panel_start < rows; panel_start += panel_rows) {
        nk_size_t const valid_rows = nk_min_of_two(rows - panel_start, panel_rows);
        nk_size_t const row_tiles = nk_size_divide_round_up_(valid_rows, 16);
        nk_dots_bases_ue8m0_sapphireamx_(a_scales, a_scales_stride, panel_start, valid_rows, panel_rows, depth,
                                         row_bases);
        for (nk_size_t chunk_start = 0; chunk_start < view.depth_records;
             chunk_start += nk_dots_scaled_chunk_tiles_sapphireamx_k) {
            nk_size_t const chunk_tiles = nk_min_of_two(view.depth_records - chunk_start,
                                                        nk_dots_scaled_chunk_tiles_sapphireamx_k);
            nk_dots_widen_a_chunk_ue8m0_sapphireamx_(lut, a_tiles, a, a_stride, a_scales, a_scales_stride, row_bases,
                                                     panel_start, valid_rows, row_tiles, chunk_start, chunk_tiles,
                                                     depth);
            for (nk_size_t pass = 0; pass <= pairs; pass++)
                nk_dots_scaled_pass_ue8m0_sapphireamx_(lut, &view, a_tiles, b_tiles, &staging, c, c_stride, columns,
                                                       panel_start, valid_rows, nk_size_divide_round_up_(row_tiles, 2),
                                                       chunk_start, chunk_tiles, pass);
        }
    }
    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles of group @p depth_group of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_ue8m0_sapphireamx_(
    nk_u16_t const *lut, nk_u8_t const *vectors, nk_u8_t const *scales, nk_size_t depth, nk_size_t stride,
    nk_size_t scales_stride, nk_i32_t const *row_bases, nk_i32_t const *column_bases, nk_size_t row_tile,
    nk_size_t valid_rows, nk_size_t column_tile, nk_size_t valid_columns, nk_size_t depth_group,
    nk_dots_a16x32_bf16_sapphireamx_t *a_tiles, nk_dots_a16x32_bf16_sapphireamx_t *b_src_tiles,
    nk_dots_b32x16_bf16_sapphireamx_t *b_tiles) {
    for (int tile_index = 0; tile_index < 3; tile_index++) {
        nk_size_t const depth_start = depth_group * 96 + tile_index * 32;
        nk_size_t const valid_depth = (depth_start + 32 <= depth) ? 32
                                                                  : (depth > depth_start ? depth - depth_start : 0);
        nk_dots_load_a_ue8m0_sapphireamx_(lut, &a_tiles[tile_index], vectors, stride, scales, scales_stride, row_bases,
                                          row_tile, depth_start, valid_rows, valid_depth);
        if (row_tile == column_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_bf16_sapphireamx_(&a_tiles[tile_index], &b_tiles[tile_index]);
            continue;
        }
        nk_dots_load_a_ue8m0_sapphireamx_(lut, &b_src_tiles[tile_index], vectors, stride, scales, scales_stride,
                                          column_bases, column_tile, depth_start, valid_columns, valid_depth);
        nk_dots_pack_transposed_bf16_sapphireamx_(&b_src_tiles[tile_index], &b_tiles[tile_index]);
    }
}

/** Gram upper triangle of MX @p vectors widened to BF16, on AMX tiles, covering rows from
 *  @p rows_begin up to @p rows_end: vectors rebased, before any tensor scale. */
NUMKONG_INLINE nk_status_t nk_gram_ue8m0_sapphireamx_(                                                           //
    nk_u16_t const *lut, nk_u8_t const *vectors, nk_u8_t const *scales, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_size_t scales_stride, nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin,
    nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Depth is walked in groups of 3 tiles × 32 elements
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(nk_size_divide_round_up_(depth, 32), 3);

    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[3];
    nk_dots_a16x32_bf16_sapphireamx_t b_src_tiles[3];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[3];
    nk_dots_state_bf16_sapphireamx_t state;
    nk_i32_t row_bases[16], column_bases[16];

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);
        nk_dots_bases_ue8m0_sapphireamx_(scales, scales_stride, row_tile, valid_rows, 16, depth, row_bases);

        for (nk_size_t column_tile = row_tile; column_tile < vector_count; column_tile += 16) {
            nk_size_t const valid_columns = (column_tile + 16 <= vector_count) ? 16 : (vector_count - column_tile);
            nk_dots_bases_ue8m0_sapphireamx_(scales, scales_stride, column_tile, valid_columns, 16, depth,
                                             column_bases);
            nk_dots_init_bf16_sapphireamx_(&state);
            for (nk_size_t depth_group = 0; depth_group < depth_tile_groups; depth_group++) {
                nk_dots_load_gram_ue8m0_sapphireamx_(lut, vectors, scales, depth, stride, scales_stride, row_bases,
                                                     column_bases, row_tile, valid_rows, column_tile, valid_columns,
                                                     depth_group, a_tiles, b_src_tiles, b_tiles);
                nk_dots_update_bf16_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }
            nk_dots_symmetric_store_sapphireamx_(                                                          //
                state.data, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + column_tile, //
                result_stride, valid_rows, valid_columns, column_tile - row_tile);
        }
    }
    return nk_success_k;
}

/** Recomputes exactly, as @p metric finishes them, the cells of @p rows A rows against the
 *  @p columns packed columns from @p column_first, at @p c, whose lines leave the window. */
NUMKONG_INLINE void nk_dots_refine_packed_mxfp8e4m3_sapphireamx_(nk_kernel_kind_t metric, nk_u8_t const *values,
                                                                 nk_u8_t const *scales, nk_size_t scales_stride,
                                                                 void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                                 nk_size_t column_first, nk_size_t columns,
                                                                 nk_size_t depth, nk_size_t a_stride,
                                                                 nk_size_t c_stride) {
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_ue8m0_sapphireamx_(
        b_packed, ((nk_dots_amx_packed_header_t const *)b_packed)->columns, depth);
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_packed_sapphireamx_(
        &b, metric, scales, scales_stride, rows, column_first + columns, depth,
        nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k);
    cells.column_first = column_first;
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t dot = {0, 0}, a_sumsq = {0, 0}, b_sumsq = {0, 0};
        for (nk_size_t block = 0; block < depth / 32; block++) {
            nk_u8_t codes[32];
            nk_u8_t const *b_scale = nk_dots_scaled_column_block_sapphireamx_(&b, cells.column, block, codes);
            nk_dot_wide_sum_t block_a_sumsq, block_b_sumsq;
            nk_dot_wide_sum_t const block_dot = nk_dots_recompute_mxfp8e4m3_serial_(
                values + cells.row * a_stride + block * 32, scales + cells.row * scales_stride + block, codes, b_scale,
                32, &block_a_sumsq, &block_b_sumsq);
            nk_dot_wide_add_serial_(&dot, block_dot.sum, block_dot.exponent);
            nk_dot_wide_add_serial_(&a_sumsq, block_a_sumsq.sum, block_a_sumsq.exponent);
            nk_dot_wide_add_serial_(&b_sumsq, block_b_sumsq.sum, block_b_sumsq.exponent);
        }
        *(nk_f32_t *)nk_advance_bytes_(c, cells.row * c_stride + (cells.column - column_first) * sizeof(nk_f32_t)) =
            nk_dots_finalize_wide_sapphireamx_(metric, dot, a_sumsq, b_sumsq);
    }
}

/** Recomputes exactly, as @p metric finishes them, the upper-triangle cells of a Gram block whose
 *  lines leave the window, past the diagonal for normalized metrics. */
NUMKONG_INLINE void nk_dots_refine_symmetric_mxfp8e4m3_sapphireamx_(nk_kernel_kind_t metric, nk_u8_t const *values,
                                                                    nk_u8_t const *scales, nk_size_t scales_stride,
                                                                    nk_size_t vector_count, nk_size_t depth,
                                                                    nk_size_t stride, nk_f32_t *result,
                                                                    nk_size_t result_stride, nk_size_t rows_begin,
                                                                    nk_size_t rows_end) {
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_symmetric_sapphireamx_(
        metric, scales, scales_stride, vector_count, depth, rows_begin, rows_end,
        nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k);
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t row_sumsq, column_sumsq;
        nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp8e4m3_serial_(
            values + cells.row * stride, scales + cells.row * scales_stride, values + cells.column * stride,
            scales + cells.column * scales_stride, depth, &row_sumsq, &column_sumsq);
        *(nk_f32_t *)nk_advance_bytes_(result, cells.row * result_stride + cells.column * sizeof(nk_f32_t)) =
            nk_dots_finalize_wide_sapphireamx_(metric, dot, row_sumsq, column_sumsq);
    }
}

/** @copydoc nk_dots_refine_packed_mxfp8e4m3_sapphireamx_ */
NUMKONG_INLINE void nk_dots_refine_packed_mxfp8e5m2_sapphireamx_(nk_kernel_kind_t metric, nk_u8_t const *values,
                                                                 nk_u8_t const *scales, nk_size_t scales_stride,
                                                                 void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                                 nk_size_t column_first, nk_size_t columns,
                                                                 nk_size_t depth, nk_size_t a_stride,
                                                                 nk_size_t c_stride) {
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_ue8m0_sapphireamx_(
        b_packed, ((nk_dots_amx_packed_header_t const *)b_packed)->columns, depth);
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_packed_sapphireamx_(
        &b, metric, scales, scales_stride, rows, column_first + columns, depth,
        nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k);
    cells.column_first = column_first;
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t dot = {0, 0}, a_sumsq = {0, 0}, b_sumsq = {0, 0};
        for (nk_size_t block = 0; block < depth / 32; block++) {
            nk_u8_t codes[32];
            nk_u8_t const *b_scale = nk_dots_scaled_column_block_sapphireamx_(&b, cells.column, block, codes);
            nk_dot_wide_sum_t block_a_sumsq, block_b_sumsq;
            nk_dot_wide_sum_t const block_dot = nk_dots_recompute_mxfp8e5m2_serial_(
                values + cells.row * a_stride + block * 32, scales + cells.row * scales_stride + block, codes, b_scale,
                32, &block_a_sumsq, &block_b_sumsq);
            nk_dot_wide_add_serial_(&dot, block_dot.sum, block_dot.exponent);
            nk_dot_wide_add_serial_(&a_sumsq, block_a_sumsq.sum, block_a_sumsq.exponent);
            nk_dot_wide_add_serial_(&b_sumsq, block_b_sumsq.sum, block_b_sumsq.exponent);
        }
        *(nk_f32_t *)nk_advance_bytes_(c, cells.row * c_stride + (cells.column - column_first) * sizeof(nk_f32_t)) =
            nk_dots_finalize_wide_sapphireamx_(metric, dot, a_sumsq, b_sumsq);
    }
}

/** @copydoc nk_dots_refine_symmetric_mxfp8e4m3_sapphireamx_ */
NUMKONG_INLINE void nk_dots_refine_symmetric_mxfp8e5m2_sapphireamx_(nk_kernel_kind_t metric, nk_u8_t const *values,
                                                                    nk_u8_t const *scales, nk_size_t scales_stride,
                                                                    nk_size_t vector_count, nk_size_t depth,
                                                                    nk_size_t stride, nk_f32_t *result,
                                                                    nk_size_t result_stride, nk_size_t rows_begin,
                                                                    nk_size_t rows_end) {
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_symmetric_sapphireamx_(
        metric, scales, scales_stride, vector_count, depth, rows_begin, rows_end,
        nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k);
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t row_sumsq, column_sumsq;
        nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp8e5m2_serial_(
            values + cells.row * stride, scales + cells.row * scales_stride, values + cells.column * stride,
            scales + cells.column * scales_stride, depth, &row_sumsq, &column_sumsq);
        *(nk_f32_t *)nk_advance_bytes_(result, cells.row * result_stride + cells.column * sizeof(nk_f32_t)) =
            nk_dots_finalize_wide_sapphireamx_(metric, dot, row_sumsq, column_sumsq);
    }
}

/** @copydoc nk_dots_refine_packed_mxfp8e4m3_sapphireamx_ */
NUMKONG_INLINE void nk_dots_refine_packed_mxfp6e2m3_sapphireamx_(nk_kernel_kind_t metric, nk_u8_t const *values,
                                                                 nk_u8_t const *scales, nk_size_t scales_stride,
                                                                 void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                                 nk_size_t column_first, nk_size_t columns,
                                                                 nk_size_t depth, nk_size_t a_stride,
                                                                 nk_size_t c_stride) {
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_ue8m0_sapphireamx_(
        b_packed, ((nk_dots_amx_packed_header_t const *)b_packed)->columns, depth);
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_packed_sapphireamx_(
        &b, metric, scales, scales_stride, rows, column_first + columns, depth,
        nk_dots_spread_limit_mxfp6e2m3_sapphireamx_k);
    cells.column_first = column_first;
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t dot = {0, 0}, a_sumsq = {0, 0}, b_sumsq = {0, 0};
        for (nk_size_t block = 0; block < depth / 32; block++) {
            nk_u8_t codes[32];
            nk_u8_t const *b_scale = nk_dots_scaled_column_block_sapphireamx_(&b, cells.column, block, codes);
            nk_dot_wide_sum_t block_a_sumsq, block_b_sumsq;
            nk_dot_wide_sum_t const block_dot = nk_dots_recompute_mxfp6e2m3_serial_(
                values + cells.row * a_stride + block * 32, scales + cells.row * scales_stride + block, codes, b_scale,
                32, &block_a_sumsq, &block_b_sumsq);
            nk_dot_wide_add_serial_(&dot, block_dot.sum, block_dot.exponent);
            nk_dot_wide_add_serial_(&a_sumsq, block_a_sumsq.sum, block_a_sumsq.exponent);
            nk_dot_wide_add_serial_(&b_sumsq, block_b_sumsq.sum, block_b_sumsq.exponent);
        }
        *(nk_f32_t *)nk_advance_bytes_(c, cells.row * c_stride + (cells.column - column_first) * sizeof(nk_f32_t)) =
            nk_dots_finalize_wide_sapphireamx_(metric, dot, a_sumsq, b_sumsq);
    }
}

/** @copydoc nk_dots_refine_symmetric_mxfp8e4m3_sapphireamx_ */
NUMKONG_INLINE void nk_dots_refine_symmetric_mxfp6e2m3_sapphireamx_(nk_kernel_kind_t metric, nk_u8_t const *values,
                                                                    nk_u8_t const *scales, nk_size_t scales_stride,
                                                                    nk_size_t vector_count, nk_size_t depth,
                                                                    nk_size_t stride, nk_f32_t *result,
                                                                    nk_size_t result_stride, nk_size_t rows_begin,
                                                                    nk_size_t rows_end) {
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_symmetric_sapphireamx_(
        metric, scales, scales_stride, vector_count, depth, rows_begin, rows_end,
        nk_dots_spread_limit_mxfp6e2m3_sapphireamx_k);
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t row_sumsq, column_sumsq;
        nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp6e2m3_serial_(
            values + cells.row * stride, scales + cells.row * scales_stride, values + cells.column * stride,
            scales + cells.column * scales_stride, depth, &row_sumsq, &column_sumsq);
        *(nk_f32_t *)nk_advance_bytes_(result, cells.row * result_stride + cells.column * sizeof(nk_f32_t)) =
            nk_dots_finalize_wide_sapphireamx_(metric, dot, row_sumsq, column_sumsq);
    }
}

/** @copydoc nk_dots_refine_packed_mxfp8e4m3_sapphireamx_ */
NUMKONG_INLINE void nk_dots_refine_packed_mxfp6e3m2_sapphireamx_(nk_kernel_kind_t metric, nk_u8_t const *values,
                                                                 nk_u8_t const *scales, nk_size_t scales_stride,
                                                                 void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                                 nk_size_t column_first, nk_size_t columns,
                                                                 nk_size_t depth, nk_size_t a_stride,
                                                                 nk_size_t c_stride) {
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_ue8m0_sapphireamx_(
        b_packed, ((nk_dots_amx_packed_header_t const *)b_packed)->columns, depth);
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_packed_sapphireamx_(
        &b, metric, scales, scales_stride, rows, column_first + columns, depth,
        nk_dots_spread_limit_mxfp6e3m2_sapphireamx_k);
    cells.column_first = column_first;
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t dot = {0, 0}, a_sumsq = {0, 0}, b_sumsq = {0, 0};
        for (nk_size_t block = 0; block < depth / 32; block++) {
            nk_u8_t codes[32];
            nk_u8_t const *b_scale = nk_dots_scaled_column_block_sapphireamx_(&b, cells.column, block, codes);
            nk_dot_wide_sum_t block_a_sumsq, block_b_sumsq;
            nk_dot_wide_sum_t const block_dot = nk_dots_recompute_mxfp6e3m2_serial_(
                values + cells.row * a_stride + block * 32, scales + cells.row * scales_stride + block, codes, b_scale,
                32, &block_a_sumsq, &block_b_sumsq);
            nk_dot_wide_add_serial_(&dot, block_dot.sum, block_dot.exponent);
            nk_dot_wide_add_serial_(&a_sumsq, block_a_sumsq.sum, block_a_sumsq.exponent);
            nk_dot_wide_add_serial_(&b_sumsq, block_b_sumsq.sum, block_b_sumsq.exponent);
        }
        *(nk_f32_t *)nk_advance_bytes_(c, cells.row * c_stride + (cells.column - column_first) * sizeof(nk_f32_t)) =
            nk_dots_finalize_wide_sapphireamx_(metric, dot, a_sumsq, b_sumsq);
    }
}

/** @copydoc nk_dots_refine_symmetric_mxfp8e4m3_sapphireamx_ */
NUMKONG_INLINE void nk_dots_refine_symmetric_mxfp6e3m2_sapphireamx_(nk_kernel_kind_t metric, nk_u8_t const *values,
                                                                    nk_u8_t const *scales, nk_size_t scales_stride,
                                                                    nk_size_t vector_count, nk_size_t depth,
                                                                    nk_size_t stride, nk_f32_t *result,
                                                                    nk_size_t result_stride, nk_size_t rows_begin,
                                                                    nk_size_t rows_end) {
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_symmetric_sapphireamx_(
        metric, scales, scales_stride, vector_count, depth, rows_begin, rows_end,
        nk_dots_spread_limit_mxfp6e3m2_sapphireamx_k);
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t row_sumsq, column_sumsq;
        nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp6e3m2_serial_(
            values + cells.row * stride, scales + cells.row * scales_stride, values + cells.column * stride,
            scales + cells.column * scales_stride, depth, &row_sumsq, &column_sumsq);
        *(nk_f32_t *)nk_advance_bytes_(result, cells.row * result_stride + cells.column * sizeof(nk_f32_t)) =
            nk_dots_finalize_wide_sapphireamx_(metric, dot, row_sumsq, column_sumsq);
    }
}

#pragma endregion MX Byte Floats

#pragma region E2M3 Floats

/** Load E2M3 A tile with E2M3 to signed I8 conversion via VPERMB LUT. Each E2M3 byte keeps the
 *  sign in bit 5 and a 5-bit magnitude index in bits 4:0. The LUT maps the magnitude to 16 times
 *  its value, then the sign is applied via conditional negation. The result is stored in an INT8
 *  tile for use with @c _tile_dpbssd. */
NUMKONG_INLINE void nk_dots_load_a_e2m3_sapphireamx_( //
    nk_dots_a16x64_i8_sapphireamx_t *a_tile,          //
    nk_e2m3_t const *src, nk_size_t src_stride,       //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    // Repeat the 32 magnitudes in both halves for VPERMB.
    nk_align_(64) static nk_u8_t const lut_bytes[64] = {
        0,  2,  4,  6,  8,  10,  12,  14,  //
        16, 18, 20, 22, 24, 26,  28,  30,  //
        32, 36, 40, 44, 48, 52,  56,  60,  //
        64, 72, 80, 88, 96, 104, 112, 120, //
        0,  2,  4,  6,  8,  10,  12,  14,  //
        16, 18, 20, 22, 24, 26,  28,  30,  //
        32, 36, 40, 44, 48, 52,  56,  60,  //
        64, 72, 80, 88, 96, 104, 112, 120, //
    };
    __m512i magnitude_lut_u8x64 = _mm512_load_si512((__m512i const *)lut_bytes);
    __m512i sign_mask_u8x64 = _mm512_set1_epi8(0x20);
    __m512i magnitude_mask_u8x64 = _mm512_set1_epi8(0x1F);
    __m512i zero_i8x64 = _mm512_setzero_si512();

    __mmask64 column_m64 = (valid_columns >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((__mmask64)1 << valid_columns) - 1;

    for (nk_size_t row = 0; row < 16; row++) {
        if (row < valid_rows) {
            __m512i raw_u8x64 = _mm512_maskz_loadu_epi8(column_m64, src + row * src_stride);
            __m512i magnitude_u8x64 = _mm512_and_si512(raw_u8x64, magnitude_mask_u8x64);
            __m512i unsigned_value_u8x64 = _mm512_permutexvar_epi8(magnitude_u8x64, magnitude_lut_u8x64);
            __mmask64 negate_m64 = _mm512_test_epi8_mask(raw_u8x64, sign_mask_u8x64);
            __m512i signed_value_i8x64 = _mm512_mask_sub_epi8(unsigned_value_u8x64, negate_m64, zero_i8x64,
                                                              unsigned_value_u8x64);
            _mm512_store_si512(a_tile->data[row], signed_value_i8x64);
        }
        else { _mm512_store_si512(a_tile->data[row], zero_i8x64); }
    }
    nk_compiler_barrier_sapphireamx_();
}

/* Store E2M3 accumulator: read I32 state, convert to F32, multiply by 1/256, store as F32. */
NUMKONG_INLINE void nk_dots_store_e2m3_sapphireamx_( //
    nk_dots_state_i8_sapphireamx_t const *state,     //
    nk_f32_t *dst, nk_size_t dst_stride,             //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    __mmask16 column_m16 = (valid_columns >= 16) ? 0xFFFF : ((__mmask16)1 << valid_columns) - 1;
    __m512 scale_f32x16 = _mm512_set1_ps(1.0f / 256.0f);

    for (nk_size_t row = 0; row < valid_rows; row++) {
        __m512i i32_row_i32x16 = _mm512_load_si512(state->data[row]);
        __m512 f32_row_f32x16 = _mm512_mul_ps(_mm512_cvtepi32_ps(i32_row_i32x16), scale_f32x16);
        _mm512_mask_storeu_ps((nk_byte_t *)dst + row * dst_stride, column_m16, f32_row_f32x16);
    }
}

/* Store E2M3 2x2 accumulator state to F32 output matrix with masking for edge tiles. */
NUMKONG_INLINE void nk_dots_output2x2_e2m3_sapphireamx_( //
    nk_dots_state2x2_i8_sapphireamx_t const *state,      //
    nk_f32_t *dst, nk_size_t dst_stride,                 //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    nk_size_t const rows_high = (valid_rows > 16) ? 16 : valid_rows;
    nk_size_t const columns_left = (valid_columns > 16) ? 16 : valid_columns;
    nk_size_t const columns_right = (valid_columns > 16) ? valid_columns - 16 : 0;

    if (rows_high > 0 && columns_left > 0)
        nk_dots_store_e2m3_sapphireamx_(&state->c[0][0], dst, dst_stride, rows_high, columns_left);
    if (rows_high > 0 && columns_right > 0)
        nk_dots_store_e2m3_sapphireamx_(&state->c[0][1], dst + 16, dst_stride, rows_high, columns_right);

    if (valid_rows > 16) {
        nk_size_t const rows_low = valid_rows - 16;
        nk_f32_t *dst_low = (nk_f32_t *)nk_advance_bytes_(dst, 16 * dst_stride);
        if (columns_left > 0)
            nk_dots_store_e2m3_sapphireamx_(&state->c[1][0], dst_low, dst_stride, rows_low, columns_left);
        if (columns_right > 0)
            nk_dots_store_e2m3_sapphireamx_(&state->c[1][1], dst_low + 16, dst_stride, rows_low, columns_right);
    }
}

/** Loads @p rows_in_high_tile rows of A from @p row_block_start into @p a_tile_top and the
 *  @p rows_in_low_tile rows 16 below them into @p a_tile_bottom, each over the @p valid_depth
 *  values that start at @p depth_offset. */
NUMKONG_INLINE void nk_dots_load_a_pair_e2m3_sapphireamx_(nk_dots_a16x64_i8_sapphireamx_t *a_tile_top,
                                                          nk_dots_a16x64_i8_sapphireamx_t *a_tile_bottom,
                                                          nk_e2m3_t const *a, nk_size_t a_stride,
                                                          nk_size_t row_block_start, nk_size_t depth_offset,
                                                          nk_size_t rows_in_high_tile, nk_size_t rows_in_low_tile,
                                                          nk_size_t valid_depth) {
    nk_dots_load_a_e2m3_sapphireamx_(a_tile_top, a + row_block_start * a_stride + depth_offset, a_stride,
                                     rows_in_high_tile, valid_depth);
    if (rows_in_low_tile > 0)
        nk_dots_load_a_e2m3_sapphireamx_(a_tile_bottom, a + (row_block_start + 16) * a_stride + depth_offset, a_stride,
                                         rows_in_low_tile, valid_depth);
}

/** E2M3 GEMM of @p a rows against pre-packed B columns into F32 @p c,through I8 AMX tiles.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_e2m3_sapphireamx_( //
    nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
    nk_size_t column_first, nk_size_t column_end) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != column_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const column_tiles_count = (nk_min_of_two(column_end, header->full_column_tiles * 16) - column_first) /
                                         16;
    nk_size_t const depth_tiles_count = header->full_depth_tiles;
    nk_size_t const column_remainder_count = column_end > header->full_column_tiles * 16
                                                 ? header->column_remainder_count
                                                 : 0;

    // B tiles are already in I8 format
    nk_i8_t const *b_tiles_base = (nk_i8_t const *)nk_advance_bytes_const_(
        b_packed, sizeof(nk_dots_amx_packed_header_t) + column_first / 16 * depth_tiles_count * 1024);
    nk_i8_t const *col_edge_ptr = (nk_i8_t const *)nk_advance_bytes_const_(b_packed, header->column_edge_offset);

    nk_size_t const tile_depth = 64;
    nk_size_t const tile_size = 1024;
    nk_size_t const full_columns = column_tiles_count * 16;

    nk_size_t const row_blocks_count = nk_size_divide_round_up_(rows, 32);
    nk_size_t const col_blocks_count = column_tiles_count / 2;

    if (depth_tiles_count == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, column_end - column_first, c_stride);
        return nk_success_k;
    }

    nk_dots_a16x64_i8_sapphireamx_t a_tile_top, a_tile_bottom;
    nk_dots_state2x2_i8_sapphireamx_t c_accum_buffer;

    nk_size_t const full_depth_tiles_count = depth / tile_depth;
    nk_size_t const depth_remainder = depth % tile_depth;

    nk_amx_tile_configure_sapphireamx_();

    // Loop order: row_blocks outer, col_blocks inner
    for (nk_size_t row_block_idx = 0; row_block_idx < row_blocks_count; row_block_idx++) {
        nk_size_t const row_block_start = row_block_idx * 32;
        nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
        nk_size_t const is_full_row_block = (valid_rows_count == 32);
        nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
        nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

        for (nk_size_t column_block_idx = 0; column_block_idx < col_blocks_count; column_block_idx++) {
            nk_size_t const col_block_start = column_block_idx * 32;
            nk_size_t const b_column_left_base = (column_block_idx * 2) * depth_tiles_count;
            nk_size_t const b_column_right_base = (column_block_idx * 2 + 1) * depth_tiles_count;

            // Zero accumulators (TMM4-7 stay resident across entire depth loop)
            _tile_zero(4);
            _tile_zero(5);
            _tile_zero(6);
            _tile_zero(7);

            // E2M3 always uses buffered load for E2M3 → I8 conversion
            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                // Load A with E2M3 → I8 conversion
                nk_dots_load_a_pair_e2m3_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b64x16_i8_sapphireamx_t const *b_tile_left =
                    (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                              (b_column_left_base + depth_tile_idx) * tile_size);
                nk_dots_b64x16_i8_sapphireamx_t const *b_tile_right =
                    (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                              (b_column_right_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile_left->data, 64);
                _tile_loadd(3, b_tile_right->data, 64);

                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(5, 0, 3);
                _tile_dpbssd(6, 1, 2);
                _tile_dpbssd(7, 1, 3);
            }

            // AMX stores I32 tiles; buffer them before converting to F32.
            if (is_full_row_block) {
                nk_f32_t *c_block = (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_block_start;
                nk_dots_state2x2_i8_sapphireamx_t c_accum_buffer;
                _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
                _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
                _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
                _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
                nk_dots_output2x2_e2m3_sapphireamx_(&c_accum_buffer, c_block, c_stride, valid_rows_count, 32);
            }
            else {
                _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
                _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
                _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
                _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
                nk_dots_output2x2_e2m3_sapphireamx_(
                    &c_accum_buffer, (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_block_start,
                    c_stride, valid_rows_count, 32);
            }
        }

        // Handle odd column-tile (single 16-column tile if column_tiles_count is odd)
        if (column_tiles_count % 2 == 1) {
            nk_size_t const column_tile_idx = column_tiles_count - 1;
            nk_size_t const col_start = column_tile_idx * 16;
            nk_size_t const b_column_base = column_tile_idx * depth_tiles_count;

            nk_dots_state_i8_sapphireamx_t c_high_state, c_low_state;
            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_e2m3_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b64x16_i8_sapphireamx_t const *b_tile =
                    (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                              (b_column_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile->data, 64);

                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_e2m3_sapphireamx_(&c_high_state,
                                            (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_start,
                                            c_stride, rows_in_high_tile, 16);
            if (rows_in_low_tile > 0) {
                nk_dots_store_e2m3_sapphireamx_(
                    &c_low_state, (nk_f32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + col_start,
                    c_stride, rows_in_low_tile, 16);
            }
        }

        // Handle column-edge (remaining columns < 16) using AMX with partial tiles
        if (column_remainder_count > 0) {
            nk_dots_state_i8_sapphireamx_t c_high_state, c_low_state;
            nk_dots_a16x64_i8_sapphireamx_t b_as_a;
            nk_dots_b64x16_i8_sapphireamx_t b_tile;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_e2m3_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                // B edge data is already in I8 format
                nk_dots_load_a_i8_sapphireamx_(&b_as_a, col_edge_ptr + depth_offset, depth, column_remainder_count,
                                               valid_depth);
                nk_dots_pack_transposed_i8_sapphireamx_(&b_as_a, &b_tile);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile.data, 64);

                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_e2m3_sapphireamx_(&c_high_state,
                                            (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + full_columns,
                                            c_stride, rows_in_high_tile, column_remainder_count);
            if (rows_in_low_tile > 0) {
                nk_dots_store_e2m3_sapphireamx_(
                    &c_low_state, (nk_f32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + full_columns,
                    c_stride, rows_in_low_tile, column_remainder_count);
            }
        }
    }

    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles from @p depth_base of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_e2m3_sapphireamx_(nk_e2m3_t const *vectors, nk_size_t stride, nk_size_t depth,
                                                        nk_size_t depth_base, nk_size_t row_tile, nk_size_t valid_rows,
                                                        nk_size_t col_tile, nk_size_t valid_columns,
                                                        nk_dots_a16x64_i8_sapphireamx_t *a_tiles,
                                                        nk_dots_a16x64_i8_sapphireamx_t *b_src_tiles,
                                                        nk_dots_b64x16_i8_sapphireamx_t *b_tiles) {
    for (int tile_idx = 0; tile_idx < 3; tile_idx++) {
        nk_size_t const depth_start = depth_base + tile_idx * 64;
        nk_size_t const valid_depth = (depth_start + 64 <= depth) ? 64
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_e2m3_sapphireamx_(              //
            &a_tiles[tile_idx],                        //
            vectors + row_tile * stride + depth_start, //
            stride, valid_rows, valid_depth);

        if (row_tile == col_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_i8_sapphireamx_(&a_tiles[tile_idx], &b_tiles[tile_idx]);
            continue;
        }
        nk_dots_load_a_e2m3_sapphireamx_(              //
            &b_src_tiles[tile_idx],                    //
            vectors + col_tile * stride + depth_start, //
            stride, valid_columns, valid_depth);
        nk_dots_pack_transposed_i8_sapphireamx_(&b_src_tiles[tile_idx], &b_tiles[tile_idx]);
    }
}

/** E2M3 Gram upper triangle of @p vectors on AMX tiles, rows @p rows_begin to @p rows_end. */
NUMKONG_INLINE nk_status_t nk_gram_e2m3_sapphireamx_(                  //
    nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,       //
    nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));

    // Handle row slicing: compute rows [rows_begin, rows_end)
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Round depth up to multiple of 192 (3 tiles x 64 elements)
    nk_size_t const depth_tiles = nk_size_divide_round_up_(depth, 64);
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(depth_tiles, 3);

    nk_dots_a16x64_i8_sapphireamx_t a_tiles[3];
    nk_dots_a16x64_i8_sapphireamx_t b_src_tiles[3];
    nk_dots_b64x16_i8_sapphireamx_t b_tiles[3];
    nk_dots_state_i8_sapphireamx_t state;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);

        for (nk_size_t col_tile = row_tile; col_tile < vector_count; col_tile += 16) {
            nk_size_t const valid_columns = (col_tile + 16 <= vector_count) ? 16 : (vector_count - col_tile);

            nk_dots_init_i8_sapphireamx_(&state);

            for (nk_size_t depth_group_idx = 0; depth_group_idx < depth_tile_groups; depth_group_idx++) {
                nk_size_t const depth_base = depth_group_idx * 192;

                nk_dots_load_gram_e2m3_sapphireamx_(vectors, stride, depth, depth_base, row_tile, valid_rows, col_tile,
                                                    valid_columns, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_i8_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_align_(64) nk_f32_t scaled[16][16];
            nk_dots_store_e2m3_sapphireamx_(&state, &scaled[0][0], sizeof(scaled[0]), valid_rows, valid_columns);
            nk_dots_symmetric_store_sapphireamx_(                                                   //
                scaled, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + col_tile, //
                result_stride, valid_rows, valid_columns, col_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion E2M3 Floats

#pragma region E2M1 Floats

/** Decode 64 E2M1 nibbles from 32 bytes into doubled signed I8 values, the low nibble of each
 *  byte first. */
NUMKONG_INLINE __m512i nk_e2m1x64_to_i8x64_sapphireamx_(__m256i packed_u8x32) {
    __m512i const lut_i8x64 = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    __m512i bytes_u16x32 = _mm512_cvtepu8_epi16(packed_u8x32);
    __m512i low_u16x32 = _mm512_and_si512(bytes_u16x32, _mm512_set1_epi16(0x0F));
    __m512i high_u16x32 = _mm512_slli_epi16(_mm512_srli_epi16(bytes_u16x32, 4), 8);
    __m512i nibbles_u8x64 = _mm512_or_si512(low_u16x32, high_u16x32);
    return _mm512_permutexvar_epi8(nibbles_u8x64, lut_i8x64);
}

/** Load an E2M1 A tile of up to 64 dimensions per row, decoding nibbles to doubled I8 and zeroing
 *  past @p valid_columns. */
NUMKONG_INLINE void nk_dots_load_a_e2m1_sapphireamx_( //
    nk_dots_a16x64_i8_sapphireamx_t *a_tile,          //
    nk_e2m1x2_t const *src, nk_size_t src_stride,     //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    nk_size_t const valid_bytes = valid_columns / NUMKONG_NIBBLES_PER_BYTE;
    __mmask32 byte_m32 = (valid_bytes >= 32) ? 0xFFFFFFFFu : (((__mmask32)1 << valid_bytes) - 1);
    __mmask64 column_m64 = (valid_columns >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((__mmask64)1 << valid_columns) - 1;
    __m512i zero_i8x64 = _mm512_setzero_si512();

    for (nk_size_t row = 0; row < 16; row++) {
        if (row < valid_rows) {
            __m256i packed_u8x32 = _mm256_maskz_loadu_epi8(byte_m32, src + row * src_stride);
            __m512i values_i8x64 = _mm512_maskz_mov_epi8(column_m64, nk_e2m1x64_to_i8x64_sapphireamx_(packed_u8x32));
            _mm512_store_si512(a_tile->data[row], values_i8x64);
        }
        else { _mm512_store_si512(a_tile->data[row], zero_i8x64); }
    }
    nk_compiler_barrier_sapphireamx_();
}

/* Store E2M1 accumulator: read I32 state, convert to F32, multiply by 1/4, store as F32. */
NUMKONG_INLINE void nk_dots_store_e2m1_sapphireamx_( //
    nk_dots_state_i8_sapphireamx_t const *state,     //
    nk_f32_t *dst, nk_size_t dst_stride,             //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    __mmask16 column_m16 = (valid_columns >= 16) ? 0xFFFF : ((__mmask16)1 << valid_columns) - 1;
    __m512 scale_f32x16 = _mm512_set1_ps(0.25f);

    for (nk_size_t row = 0; row < valid_rows; row++) {
        __m512i i32_row_i32x16 = _mm512_load_si512(state->data[row]);
        __m512 f32_row_f32x16 = _mm512_mul_ps(_mm512_cvtepi32_ps(i32_row_i32x16), scale_f32x16);
        _mm512_mask_storeu_ps((nk_byte_t *)dst + row * dst_stride, column_m16, f32_row_f32x16);
    }
}

/* Store E2M1 2x2 accumulator state to F32 output matrix with masking for edge tiles. */
NUMKONG_INLINE void nk_dots_output2x2_e2m1_sapphireamx_( //
    nk_dots_state2x2_i8_sapphireamx_t const *state,      //
    nk_f32_t *dst, nk_size_t dst_stride,                 //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    nk_size_t const rows_high = (valid_rows > 16) ? 16 : valid_rows;
    nk_size_t const columns_left = (valid_columns > 16) ? 16 : valid_columns;
    nk_size_t const columns_right = (valid_columns > 16) ? valid_columns - 16 : 0;

    if (rows_high > 0 && columns_left > 0)
        nk_dots_store_e2m1_sapphireamx_(&state->c[0][0], dst, dst_stride, rows_high, columns_left);
    if (rows_high > 0 && columns_right > 0)
        nk_dots_store_e2m1_sapphireamx_(&state->c[0][1], dst + 16, dst_stride, rows_high, columns_right);

    if (valid_rows > 16) {
        nk_size_t const rows_low = valid_rows - 16;
        nk_f32_t *dst_low = (nk_f32_t *)nk_advance_bytes_(dst, 16 * dst_stride);
        if (columns_left > 0)
            nk_dots_store_e2m1_sapphireamx_(&state->c[1][0], dst_low, dst_stride, rows_low, columns_left);
        if (columns_right > 0)
            nk_dots_store_e2m1_sapphireamx_(&state->c[1][1], dst_low + 16, dst_stride, rows_low, columns_right);
    }
}

/** Loads @p rows_in_high_tile rows of A from @p row_block_start into @p a_tile_top and the
 *  @p rows_in_low_tile rows 16 below them into @p a_tile_bottom, each over the @p valid_depth
 *  values that start at @p depth_offset. */
NUMKONG_INLINE void nk_dots_load_a_pair_e2m1_sapphireamx_(nk_dots_a16x64_i8_sapphireamx_t *a_tile_top,
                                                          nk_dots_a16x64_i8_sapphireamx_t *a_tile_bottom,
                                                          nk_e2m1x2_t const *a, nk_size_t a_stride,
                                                          nk_size_t row_block_start, nk_size_t depth_offset,
                                                          nk_size_t rows_in_high_tile, nk_size_t rows_in_low_tile,
                                                          nk_size_t valid_depth) {
    nk_dots_load_a_e2m1_sapphireamx_(a_tile_top, a + row_block_start * a_stride + depth_offset / 2, a_stride,
                                     rows_in_high_tile, valid_depth);
    if (rows_in_low_tile > 0)
        nk_dots_load_a_e2m1_sapphireamx_(a_tile_bottom, a + (row_block_start + 16) * a_stride + depth_offset / 2,
                                         a_stride, rows_in_low_tile, valid_depth);
}

/** E2M1 GEMM of @p a rows against pre-packed B columns into F32 @p c,through I8 AMX tiles.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_e2m1_sapphireamx_( //
    nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
    nk_size_t column_first, nk_size_t column_end) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != column_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const column_tiles_count = (nk_min_of_two(column_end, header->full_column_tiles * 16) - column_first) /
                                         16;
    nk_size_t const depth_tiles_count = header->full_depth_tiles;
    nk_size_t const column_remainder_count = column_end > header->full_column_tiles * 16
                                                 ? header->column_remainder_count
                                                 : 0;

    // B tiles are already in I8 format
    nk_i8_t const *b_tiles_base = (nk_i8_t const *)nk_advance_bytes_const_(
        b_packed, sizeof(nk_dots_amx_packed_header_t) + column_first / 16 * depth_tiles_count * 1024);
    nk_i8_t const *col_edge_ptr = (nk_i8_t const *)nk_advance_bytes_const_(b_packed, header->column_edge_offset);

    nk_size_t const tile_depth = 64;
    nk_size_t const tile_size = 1024;
    nk_size_t const full_columns = column_tiles_count * 16;

    nk_size_t const row_blocks_count = nk_size_divide_round_up_(rows, 32);
    nk_size_t const col_blocks_count = column_tiles_count / 2;

    if (depth_tiles_count == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, column_end - column_first, c_stride);
        return nk_success_k;
    }

    nk_dots_a16x64_i8_sapphireamx_t a_tile_top, a_tile_bottom;
    nk_dots_state2x2_i8_sapphireamx_t c_accum_buffer;

    nk_size_t const full_depth_tiles_count = depth / tile_depth;
    nk_size_t const depth_remainder = depth % tile_depth;

    nk_amx_tile_configure_sapphireamx_();

    // Loop order: row_blocks outer, col_blocks inner
    for (nk_size_t row_block_idx = 0; row_block_idx < row_blocks_count; row_block_idx++) {
        nk_size_t const row_block_start = row_block_idx * 32;
        nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
        nk_size_t const is_full_row_block = (valid_rows_count == 32);
        nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
        nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

        for (nk_size_t column_block_idx = 0; column_block_idx < col_blocks_count; column_block_idx++) {
            nk_size_t const col_block_start = column_block_idx * 32;
            nk_size_t const b_column_left_base = (column_block_idx * 2) * depth_tiles_count;
            nk_size_t const b_column_right_base = (column_block_idx * 2 + 1) * depth_tiles_count;

            // Zero accumulators (TMM4-7 stay resident across entire depth loop)
            _tile_zero(4);
            _tile_zero(5);
            _tile_zero(6);
            _tile_zero(7);

            // E2M1 always uses buffered load for E2M1 → I8 conversion
            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                // Load A with E2M1 → I8 conversion
                nk_dots_load_a_pair_e2m1_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b64x16_i8_sapphireamx_t const *b_tile_left =
                    (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                              (b_column_left_base + depth_tile_idx) * tile_size);
                nk_dots_b64x16_i8_sapphireamx_t const *b_tile_right =
                    (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                              (b_column_right_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile_left->data, 64);
                _tile_loadd(3, b_tile_right->data, 64);

                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(5, 0, 3);
                _tile_dpbssd(6, 1, 2);
                _tile_dpbssd(7, 1, 3);
            }

            // AMX stores I32 tiles; buffer them before converting to F32.
            if (is_full_row_block) {
                nk_f32_t *c_block = (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_block_start;
                nk_dots_state2x2_i8_sapphireamx_t c_accum_buffer;
                _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
                _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
                _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
                _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
                nk_dots_output2x2_e2m1_sapphireamx_(&c_accum_buffer, c_block, c_stride, valid_rows_count, 32);
            }
            else {
                _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
                _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
                _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
                _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
                nk_dots_output2x2_e2m1_sapphireamx_(
                    &c_accum_buffer, (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_block_start,
                    c_stride, valid_rows_count, 32);
            }
        }

        // Handle odd column-tile (single 16-column tile if column_tiles_count is odd)
        if (column_tiles_count % 2 == 1) {
            nk_size_t const column_tile_idx = column_tiles_count - 1;
            nk_size_t const col_start = column_tile_idx * 16;
            nk_size_t const b_column_base = column_tile_idx * depth_tiles_count;

            nk_dots_state_i8_sapphireamx_t c_high_state, c_low_state;
            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_e2m1_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b64x16_i8_sapphireamx_t const *b_tile =
                    (nk_dots_b64x16_i8_sapphireamx_t const *)(b_tiles_base +
                                                              (b_column_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile->data, 64);

                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_e2m1_sapphireamx_(&c_high_state,
                                            (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_start,
                                            c_stride, rows_in_high_tile, 16);
            if (rows_in_low_tile > 0) {
                nk_dots_store_e2m1_sapphireamx_(
                    &c_low_state, (nk_f32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + col_start,
                    c_stride, rows_in_low_tile, 16);
            }
        }

        // Handle column-edge (remaining columns < 16) using AMX with partial tiles
        if (column_remainder_count > 0) {
            nk_dots_state_i8_sapphireamx_t c_high_state, c_low_state;
            nk_dots_a16x64_i8_sapphireamx_t b_as_a;
            nk_dots_b64x16_i8_sapphireamx_t b_tile;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_e2m1_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                // B edge data is already in I8 format
                nk_dots_load_a_i8_sapphireamx_(&b_as_a, col_edge_ptr + depth_offset, depth, column_remainder_count,
                                               valid_depth);
                nk_dots_pack_transposed_i8_sapphireamx_(&b_as_a, &b_tile);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile.data, 64);

                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_e2m1_sapphireamx_(&c_high_state,
                                            (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + full_columns,
                                            c_stride, rows_in_high_tile, column_remainder_count);
            if (rows_in_low_tile > 0) {
                nk_dots_store_e2m1_sapphireamx_(
                    &c_low_state, (nk_f32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + full_columns,
                    c_stride, rows_in_low_tile, column_remainder_count);
            }
        }
    }

    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles from @p depth_base of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_e2m1_sapphireamx_(nk_e2m1x2_t const *vectors, nk_size_t stride, nk_size_t depth,
                                                        nk_size_t depth_base, nk_size_t row_tile, nk_size_t valid_rows,
                                                        nk_size_t col_tile, nk_size_t valid_columns,
                                                        nk_dots_a16x64_i8_sapphireamx_t *a_tiles,
                                                        nk_dots_a16x64_i8_sapphireamx_t *b_src_tiles,
                                                        nk_dots_b64x16_i8_sapphireamx_t *b_tiles) {
    for (int tile_idx = 0; tile_idx < 3; tile_idx++) {
        nk_size_t const depth_start = depth_base + tile_idx * 64;
        nk_size_t const valid_depth = (depth_start + 64 <= depth) ? 64
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_e2m1_sapphireamx_(                  //
            &a_tiles[tile_idx],                            //
            vectors + row_tile * stride + depth_start / 2, //
            stride, valid_rows, valid_depth);

        if (row_tile == col_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_i8_sapphireamx_(&a_tiles[tile_idx], &b_tiles[tile_idx]);
            continue;
        }
        nk_dots_load_a_e2m1_sapphireamx_(                  //
            &b_src_tiles[tile_idx],                        //
            vectors + col_tile * stride + depth_start / 2, //
            stride, valid_columns, valid_depth);
        nk_dots_pack_transposed_i8_sapphireamx_(&b_src_tiles[tile_idx], &b_tiles[tile_idx]);
    }
}

/** E2M1 Gram upper triangle of @p vectors on AMX tiles, rows @p rows_begin to @p rows_end. */
NUMKONG_INLINE nk_status_t nk_gram_e2m1_sapphireamx_(                    //
    nk_e2m1x2_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,         //
    nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= nk_size_divide_round_up_(depth, 2) * sizeof(*vectors));

    rows_end = nk_min_of_two(rows_end, vector_count);

    nk_size_t const depth_tiles = nk_size_divide_round_up_(depth, 64);
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(depth_tiles, 3); // 3 tiles × 64 = 192 values

    nk_dots_a16x64_i8_sapphireamx_t a_tiles[3];
    nk_dots_a16x64_i8_sapphireamx_t b_src_tiles[3];
    nk_dots_b64x16_i8_sapphireamx_t b_tiles[3];
    nk_dots_state_i8_sapphireamx_t state;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);

        for (nk_size_t col_tile = row_tile; col_tile < vector_count; col_tile += 16) {
            nk_size_t const valid_columns = (col_tile + 16 <= vector_count) ? 16 : (vector_count - col_tile);

            nk_dots_init_i8_sapphireamx_(&state);

            for (nk_size_t depth_group_idx = 0; depth_group_idx < depth_tile_groups; depth_group_idx++) {
                nk_size_t const depth_base = depth_group_idx * 192;

                nk_dots_load_gram_e2m1_sapphireamx_(vectors, stride, depth, depth_base, row_tile, valid_rows, col_tile,
                                                    valid_columns, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_i8_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_align_(64) nk_f32_t scaled[16][16];
            nk_dots_store_e2m1_sapphireamx_(&state, &scaled[0][0], sizeof(scaled[0]), valid_rows, valid_columns);
            nk_dots_symmetric_store_sapphireamx_(                                                   //
                scaled, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + col_tile, //
                result_stride, valid_rows, valid_columns, col_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion E2M1 Floats

#pragma region E3M2 Floats

/** Load E3M2 A tile with FP8 to BF16 conversion. */
NUMKONG_INLINE void nk_dots_load_a_e3m2_sapphireamx_( //
    nk_dots_a16x32_bf16_sapphireamx_t *a_tile,        //
    nk_e3m2_t const *src, nk_size_t src_stride,       //
    nk_size_t valid_rows, nk_size_t valid_columns) {

    __mmask32 column_m32 = (valid_columns >= 32) ? 0xFFFFFFFF : ((__mmask32)1 << valid_columns) - 1;
    __m512i zero_i16x32 = _mm512_setzero_si512();

    for (nk_size_t row_idx = 0; row_idx < 16; row_idx++) {
        if (row_idx < valid_rows) {
            __m256i e3m2_row_u8x32 = _mm256_maskz_loadu_epi8(column_m32, src + row_idx * src_stride);
            __m512i bf16_row_i16x32 = nk_e3m2x32_to_bf16x32_icelake_(e3m2_row_u8x32);
            _mm512_store_si512((__m512i *)a_tile->data[row_idx], bf16_row_i16x32);
        }
        else { _mm512_store_si512((__m512i *)a_tile->data[row_idx], zero_i16x32); }
    }
    nk_compiler_barrier_sapphireamx_();
}

/** Loads @p rows_in_high_tile rows of A from @p row_block_start into @p a_tile_top and the
 *  @p rows_in_low_tile rows 16 below them into @p a_tile_bottom, each over the @p valid_depth
 *  values that start at @p depth_offset. */
NUMKONG_INLINE void nk_dots_load_a_pair_e3m2_sapphireamx_(nk_dots_a16x32_bf16_sapphireamx_t *a_tile_top,
                                                          nk_dots_a16x32_bf16_sapphireamx_t *a_tile_bottom,
                                                          nk_e3m2_t const *a, nk_size_t a_stride,
                                                          nk_size_t row_block_start, nk_size_t depth_offset,
                                                          nk_size_t rows_in_high_tile, nk_size_t rows_in_low_tile,
                                                          nk_size_t valid_depth) {
    nk_dots_load_a_e3m2_sapphireamx_(a_tile_top, a + row_block_start * a_stride + depth_offset, a_stride,
                                     rows_in_high_tile, valid_depth);
    if (rows_in_low_tile > 0)
        nk_dots_load_a_e3m2_sapphireamx_(a_tile_bottom, a + (row_block_start + 16) * a_stride + depth_offset, a_stride,
                                         rows_in_low_tile, valid_depth);
}

/** E3M2 GEMM of @p a rows against pre-packed B columns into F32 @p c,through BF16 AMX tiles.
 *  Covers columns [column_first, column_end) at @p c, column_first a multiple of 16 and column_end
 *  one too or the pack's last column. */
NUMKONG_INLINE nk_status_t nk_gemm_packed_e3m2_sapphireamx_( //
    nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
    nk_size_t column_first, nk_size_t column_end) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    if (header->columns != column_count || header->depth != depth) return nk_unexpected_dimensions_k;
    nk_size_t const column_tiles_count = (nk_min_of_two(column_end, header->full_column_tiles * 16) - column_first) /
                                         16;
    nk_size_t const depth_tiles_count = header->full_depth_tiles;
    nk_size_t const column_remainder_count = column_end > header->full_column_tiles * 16
                                                 ? header->column_remainder_count
                                                 : 0;

    nk_bf16_t const *b_tiles_base = (nk_bf16_t const *)nk_advance_bytes_const_(
        b_packed, sizeof(nk_dots_amx_packed_header_t) + column_first / 16 * depth_tiles_count * 1024);
    nk_bf16_t const *col_edge_ptr = (nk_bf16_t const *)nk_advance_bytes_const_(b_packed, header->column_edge_offset);

    nk_size_t const tile_depth = 32;
    nk_size_t const tile_size = 512;
    nk_size_t const full_columns = column_tiles_count * 16;

    nk_size_t const row_blocks_count = nk_size_divide_round_up_(rows, 32);
    nk_size_t const col_blocks_count = column_tiles_count / 2;

    if (depth_tiles_count == 0) {
        nk_dots_zero_results_b32_sapphireamx_(c, rows, column_end - column_first, c_stride);
        return nk_success_k;
    }

    nk_dots_a16x32_bf16_sapphireamx_t a_tile_top, a_tile_bottom;
    nk_dots_state2x2_bf16_sapphireamx_t c_accum_buffer;

    nk_size_t const full_depth_tiles_count = depth / tile_depth;
    nk_size_t const depth_remainder = depth % tile_depth;

    nk_amx_tile_configure_sapphireamx_();

    // Loop order: row_blocks outer, col_blocks inner
    for (nk_size_t row_block_idx = 0; row_block_idx < row_blocks_count; row_block_idx++) {
        nk_size_t const row_block_start = row_block_idx * 32;
        nk_size_t const valid_rows_count = (row_block_start + 32 <= rows) ? 32 : (rows - row_block_start);
        nk_size_t const is_full_row_block = (valid_rows_count == 32);
        nk_size_t const rows_in_high_tile = (valid_rows_count > 16) ? 16 : valid_rows_count;
        nk_size_t const rows_in_low_tile = (valid_rows_count > 16) ? valid_rows_count - 16 : 0;

        for (nk_size_t column_block_idx = 0; column_block_idx < col_blocks_count; column_block_idx++) {
            nk_size_t const col_block_start = column_block_idx * 32;
            nk_size_t const b_column_left_base = (column_block_idx * 2) * depth_tiles_count;
            nk_size_t const b_column_right_base = (column_block_idx * 2 + 1) * depth_tiles_count;

            // Zero accumulators (TMM4-7 stay resident across entire depth loop)
            _tile_zero(4);
            _tile_zero(5);
            _tile_zero(6);
            _tile_zero(7);

            // FP8 always uses buffered load for E3M2 → BF16 conversion
            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                // Load A with FP8 → BF16 conversion
                nk_dots_load_a_pair_e3m2_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_left =
                    (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                                (b_column_left_base + depth_tile_idx) * tile_size);
                nk_dots_b32x16_bf16_sapphireamx_t const *b_tile_right =
                    (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                                (b_column_right_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile_left->data, 64);
                _tile_loadd(3, b_tile_right->data, 64);

                _tile_dpbf16ps(4, 0, 2);
                _tile_dpbf16ps(5, 0, 3);
                _tile_dpbf16ps(6, 1, 2);
                _tile_dpbf16ps(7, 1, 3);
            }

            // Store accumulators to output (once per output block)
            if (is_full_row_block) {
                nk_byte_t *c_block = (nk_byte_t *)c + row_block_start * c_stride + col_block_start * sizeof(*c);
                _tile_stored(4, c_block, c_stride);
                _tile_stored(5, c_block + 16 * sizeof(*c), c_stride);
                _tile_stored(6, c_block + 16 * c_stride, c_stride);
                _tile_stored(7, c_block + 16 * c_stride + 16 * sizeof(*c), c_stride);
            }
            else {
                _tile_stored(4, c_accum_buffer.c[0][0].data, 64);
                _tile_stored(5, c_accum_buffer.c[0][1].data, 64);
                _tile_stored(6, c_accum_buffer.c[1][0].data, 64);
                _tile_stored(7, c_accum_buffer.c[1][1].data, 64);
                nk_dots_output2x2_bf16_sapphireamx_(
                    &c_accum_buffer, (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_block_start,
                    c_stride, valid_rows_count, 32);
            }
        }

        // Handle odd column-tile (single 16-column tile if column_tiles_count is odd)
        if (column_tiles_count % 2 == 1) {
            nk_size_t const column_tile_idx = column_tiles_count - 1;
            nk_size_t const col_start = column_tile_idx * 16;
            nk_size_t const b_column_base = column_tile_idx * depth_tiles_count;

            nk_dots_state_bf16_sapphireamx_t c_high_state, c_low_state;
            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_e3m2_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_b32x16_bf16_sapphireamx_t const *b_tile =
                    (nk_dots_b32x16_bf16_sapphireamx_t const *)(b_tiles_base +
                                                                (b_column_base + depth_tile_idx) * tile_size);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile->data, 64);

                _tile_dpbf16ps(4, 0, 2);
                _tile_dpbf16ps(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_bf16_sapphireamx_(&c_high_state,
                                            (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + col_start,
                                            c_stride, rows_in_high_tile, 16);
            if (rows_in_low_tile > 0) {
                nk_dots_store_bf16_sapphireamx_(
                    &c_low_state, (nk_f32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + col_start,
                    c_stride, rows_in_low_tile, 16);
            }
        }

        // Handle column-edge (remaining columns < 16) using AMX with partial tiles
        if (column_remainder_count > 0) {
            nk_dots_state_bf16_sapphireamx_t c_high_state, c_low_state;
            nk_dots_a16x32_bf16_sapphireamx_t b_as_a;
            nk_dots_b32x16_bf16_sapphireamx_t b_tile;

            _tile_zero(4);
            _tile_zero(6);

            for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
                nk_size_t const depth_offset = depth_tile_idx * tile_depth;
                nk_size_t const valid_depth = (depth_tile_idx < full_depth_tiles_count) ? tile_depth : depth_remainder;

                nk_dots_load_a_pair_e3m2_sapphireamx_(&a_tile_top, &a_tile_bottom, a, a_stride, row_block_start,
                                                      depth_offset, rows_in_high_tile, rows_in_low_tile, valid_depth);

                nk_dots_load_a_bf16_sapphireamx_(&b_as_a, col_edge_ptr + depth_offset, depth * sizeof(nk_bf16_t),
                                                 column_remainder_count, valid_depth);
                nk_dots_pack_transposed_bf16_sapphireamx_(&b_as_a, &b_tile);

                _tile_loadd(0, a_tile_top.data, 64);
                _tile_loadd(1, a_tile_bottom.data, 64);
                _tile_loadd(2, b_tile.data, 64);

                _tile_dpbf16ps(4, 0, 2);
                _tile_dpbf16ps(6, 1, 2);
            }

            _tile_stored(4, c_high_state.data, 64);
            _tile_stored(6, c_low_state.data, 64);

            nk_dots_store_bf16_sapphireamx_(&c_high_state,
                                            (nk_f32_t *)nk_advance_bytes_(c, row_block_start * c_stride) + full_columns,
                                            c_stride, rows_in_high_tile, column_remainder_count);
            if (rows_in_low_tile > 0) {
                nk_dots_store_bf16_sapphireamx_(
                    &c_low_state, (nk_f32_t *)nk_advance_bytes_(c, (row_block_start + 16) * c_stride) + full_columns,
                    c_stride, rows_in_low_tile, column_remainder_count);
            }
        }
    }

    _tile_release();
    return nk_success_k;
}

/** Loads the 3 depth tiles from @p depth_base of a Gram tile pair into @p a_tiles and their
 *  transposed counterparts into @p b_tiles, reusing the rows on the diagonal. */
NUMKONG_INLINE void nk_dots_load_gram_e3m2_sapphireamx_(
    nk_e3m2_t const *vectors, nk_size_t stride_elements, nk_size_t depth, nk_size_t depth_base, nk_size_t row_tile,
    nk_size_t valid_rows, nk_size_t col_tile, nk_size_t valid_columns, nk_dots_a16x32_bf16_sapphireamx_t *a_tiles,
    nk_dots_a16x32_bf16_sapphireamx_t *b_src_tiles, nk_dots_b32x16_bf16_sapphireamx_t *b_tiles) {
    for (int tile_idx = 0; tile_idx < 3; tile_idx++) {
        nk_size_t const depth_start = depth_base + tile_idx * 32;
        nk_size_t const valid_depth = (depth_start + 32 <= depth) ? 32
                                                                  : (depth > depth_start ? depth - depth_start : 0);

        nk_dots_load_a_e3m2_sapphireamx_(                       //
            &a_tiles[tile_idx],                                 //
            vectors + row_tile * stride_elements + depth_start, //
            stride_elements, valid_rows, valid_depth);

        if (row_tile == col_tile && valid_rows == valid_columns) {
            nk_dots_pack_transposed_bf16_sapphireamx_(&a_tiles[tile_idx], &b_tiles[tile_idx]);
            continue;
        }
        nk_dots_load_a_e3m2_sapphireamx_(                       //
            &b_src_tiles[tile_idx],                             //
            vectors + col_tile * stride_elements + depth_start, //
            stride_elements, valid_columns, valid_depth);
        nk_dots_pack_transposed_bf16_sapphireamx_(&b_src_tiles[tile_idx], &b_tiles[tile_idx]);
    }
}

/** E3M2 Gram upper triangle of @p vectors on AMX tiles, rows @p rows_begin to @p rows_end. */
NUMKONG_INLINE nk_status_t nk_gram_e3m2_sapphireamx_(                  //
    nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,       //
    nk_size_t rows_begin, nk_size_t rows_end) {
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));

    nk_size_t const stride_elements = stride; // sizeof(nk_e3m2_t) == 1, so bytes == elements

    // Handle row slicing: compute rows [rows_begin, rows_end)
    rows_end = nk_min_of_two(rows_end, vector_count);

    // Round depth up to multiple of 96 (3 tiles x 32 bf16 elements)
    nk_size_t const depth_tiles = nk_size_divide_round_up_(depth, 32);
    nk_size_t const depth_tile_groups = nk_size_divide_round_up_(depth_tiles, 3);

    nk_dots_a16x32_bf16_sapphireamx_t a_tiles[3];
    nk_dots_a16x32_bf16_sapphireamx_t b_src_tiles[3];
    nk_dots_b32x16_bf16_sapphireamx_t b_tiles[3];
    nk_dots_state_bf16_sapphireamx_t state;

    nk_amx_tile_configure_sapphireamx_();

    for (nk_size_t row_tile = rows_begin; row_tile < rows_end; row_tile += 16) {
        nk_size_t const valid_rows = (row_tile + 16 <= rows_end) ? 16 : (rows_end - row_tile);

        for (nk_size_t col_tile = row_tile; col_tile < vector_count; col_tile += 16) {
            nk_size_t const valid_columns = (col_tile + 16 <= vector_count) ? 16 : (vector_count - col_tile);

            nk_dots_init_bf16_sapphireamx_(&state);

            for (nk_size_t depth_group_idx = 0; depth_group_idx < depth_tile_groups; depth_group_idx++) {
                nk_size_t const depth_base = depth_group_idx * 96;

                nk_dots_load_gram_e3m2_sapphireamx_(vectors, stride_elements, depth, depth_base, row_tile, valid_rows,
                                                    col_tile, valid_columns, a_tiles, b_src_tiles, b_tiles);

                nk_dots_update_bf16_sapphireamx_( //
                    &state, &a_tiles[0], &a_tiles[1], &a_tiles[2], &b_tiles[0], &b_tiles[1], &b_tiles[2]);
            }

            nk_dots_symmetric_store_sapphireamx_(                                                       //
                state.data, (nk_f32_t *)nk_advance_bytes_(result, row_tile * result_stride) + col_tile, //
                result_stride, valid_rows, valid_columns, col_tile - row_tile);
        }
    }
    return nk_success_k;
}

#pragma endregion E3M2 Floats

#pragma region Transposed Packs

/** Packs columns @p columns_begin to @p columns_end of a 16-bit B read as @p depth rows of
 *  @p b_stride bytes into the AMX layout @c nk_dots_pack_bf16_sapphireamx_ writes for B: each pair
 *  of B's transposed rows interleaves straight into one row of a VNNI B-tile, and the remainder
 *  columns transpose into plain rows. Returns the per-column norms. */
NUMKONG_INLINE nk_f32_t *nk_dots_pack_transposed_b16_sapphireamx_(nk_u16_t const *b, nk_size_t column_count,
                                                                  nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                                  nk_size_t columns_begin, nk_size_t columns_end) {
    nk_dots_amx_packed_header_t layout;
    if (nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_u16_t), sizeof(nk_f32_t), b_packed,
                                         columns_begin, &layout) != nk_success_k)
        return NUMKONG_NULL;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_u16_t *tiles = (nk_u16_t *)(packed_bytes + sizeof(nk_dots_amx_packed_header_t));
    __m512i const interleave_u16x32 = _mm512_set_epi16(47, 15, 46, 14, 45, 13, 44, 12, 43, 11, 42, 10, 41, 9, 40, 8, 39,
                                                       7, 38, 6, 37, 5, 36, 4, 35, 3, 34, 2, 33, 1, 32, 0);
    nk_size_t tile_column_end = nk_size_divide_round_up_(columns_end, 16);
    if (tile_column_end > column_tiles_count) tile_column_end = column_tiles_count;
    for (nk_size_t column_tile = nk_size_divide_round_up_(columns_begin, 16); column_tile < tile_column_end;
         column_tile++)
        for (nk_size_t pair = 0; pair < depth_tiles_count * 16; pair++) {
            // Pair p of depth tile k interleaves B's transposed rows 32k + 2p and 32k + 2p + 1.
            nk_size_t const row = pair * 2;
            nk_byte_t const *source = (nk_byte_t const *)(b + column_tile * 16);
            __m256i const first_u16x16 = row < depth ? _mm256_loadu_si256((__m256i const *)(source + row * b_stride))
                                                     : _mm256_setzero_si256();
            __m256i const second_u16x16 = row + 1 < depth
                                              ? _mm256_loadu_si256((__m256i const *)(source + (row + 1) * b_stride))
                                              : _mm256_setzero_si256();
            _mm512_storeu_si512(tiles + (column_tile * depth_tiles_count + pair / 16) * 512 + pair % 16 * 32,
                                _mm512_permutex2var_epi16(_mm512_castsi256_si512(first_u16x16), interleave_u16x32,
                                                          _mm512_castsi256_si512(second_u16x16)));
        }
    nk_size_t const remainder_start = column_tiles_count * 16;
    nk_u16_t *column_edge = (nk_u16_t *)(packed_bytes + layout.column_edge_offset);
    if (column_remainder_count > 0 && remainder_start >= columns_begin && remainder_start < columns_end)
        for (nk_size_t column = 0; column < column_remainder_count; column += 8)
            nk_dots_transpose_columns_b16_haswell_(
                b + remainder_start + column, b_stride, depth,
                column_remainder_count - column < 8 ? column_remainder_count - column : 8, column_edge + column * depth,
                depth);
    return (nk_f32_t *)(packed_bytes + layout.norms_byte_offset);
}

/** Adds to the @p column_count @p norms the lanes of @p accumulators_f32x16, lane i of column c in
 *  @p accumulators_f32x16[i][c], reduced in the tree of the contiguous Skylake norms. */
NUMKONG_INLINE void nk_dots_sumsq_column_finalize_sapphireamx_(__m512 const accumulators_f32x16[16],
                                                               nk_size_t column_count, nk_f32_t *norms) {
    __m512i const lane_offsets_i32x16 = _mm512_setr_epi32(0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208,
                                                          224, 240);
    nk_align_(64) nk_f32_t lanes[16][16];
    for (nk_size_t lane = 0; lane < 16; lane++) _mm512_store_ps(lanes[lane], accumulators_f32x16[lane]);
    for (nk_size_t column = 0; column < column_count; column++)
        norms[column] += nk_reduce_add_f32x16_skylake_(
            _mm512_i32gather_ps(lane_offsets_i32x16, &lanes[0][column], sizeof(nk_f32_t)));
}

/** Sums of squares of @p column_count columns, at most 16, of a BF16 B read as @p depth rows of
 *  @p b_stride bytes, in the lane order of @c nk_dots_sumsq_bf16_skylake_ and rescanned like it
 *  near F32's range. */
NUMKONG_INLINE void nk_dots_sumsq_column_bf16_sapphireamx_(nk_bf16_t const *b, nk_size_t b_stride, nk_size_t depth,
                                                           nk_size_t column_count, nk_f32_t *norms) {
    nk_size_t const chunk = (nk_size_t)(NUMKONG_U16_MAX + 1) * 32;
    __mmask16 const columns_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)column_count);
    for (nk_size_t column = 0; column < column_count; column++) norms[column] = 0;
    for (nk_size_t chunk_first = 0; chunk_first < depth; chunk_first += chunk) {
        nk_size_t const chunk_end = depth - chunk_first < chunk ? depth : chunk_first + chunk;
        __m512 accumulators_f32x16[16];
        for (nk_size_t lane = 0; lane < 16; lane++) accumulators_f32x16[lane] = _mm512_setzero_ps();
        for (nk_size_t row = chunk_first; row < chunk_end; row++) {
            __m512 const values_f32x16 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(columns_m16, (nk_byte_t const *)b + row * b_stride)),
                16));
            nk_size_t const lane = (row - chunk_first) % 16;
            accumulators_f32x16[lane] = _mm512_fmadd_ps(values_f32x16, values_f32x16, accumulators_f32x16[lane]);
        }
        nk_dots_sumsq_column_finalize_sapphireamx_(accumulators_f32x16, column_count, norms);
    }
    for (nk_size_t column = 0; column < column_count; column++) {
        nk_f32_t sum;
        nk_reduce_moments_recompute_bf16_serial_(b + column, depth, b_stride, &sum, norms + column);
    }
}

/** The F16 twin of @c nk_dots_sumsq_column_bf16_sapphireamx_, in the lane order of
 *  @c nk_dots_sumsq_f16_skylake_. */
NUMKONG_INLINE void nk_dots_sumsq_column_f16_sapphireamx_(nk_f16_t const *b, nk_size_t b_stride, nk_size_t depth,
                                                          nk_size_t column_count, nk_f32_t *norms) {
    __mmask16 const columns_m16 = (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)column_count);
    __m512 accumulators_f32x16[16];
    for (nk_size_t column = 0; column < column_count; column++) norms[column] = 0;
    for (nk_size_t lane = 0; lane < 16; lane++) accumulators_f32x16[lane] = _mm512_setzero_ps();
    for (nk_size_t row = 0; row < depth; row++) {
        __m512 const values_f32x16 = _mm512_cvtph_ps(
            _mm256_maskz_loadu_epi16(columns_m16, (nk_byte_t const *)b + row * b_stride));
        accumulators_f32x16[row % 16] = _mm512_fmadd_ps(values_f32x16, values_f32x16, accumulators_f32x16[row % 16]);
    }
    nk_dots_sumsq_column_finalize_sapphireamx_(accumulators_f32x16, column_count, norms);
}

#pragma endregion Transposed Packs

#pragma region Packed Tiles

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_bf16_sapphireamx_(nk_bf16_t const *a, void const *b_packed, nk_size_t a_stride,
                                                     nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                     nk_size_t first_column, nk_size_t columns, nk_f32_t *tile,
                                                     nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_bf16_sapphireamx_(
                (nk_bf16_t const *)nk_advance_bytes_const_(a, (first_row + row) * a_stride), b_packed, target,
                chunk_rows, column_count, depth, a_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_i8_sapphireamx_(nk_i8_t const *a, void const *b_packed, nk_size_t a_stride,
                                                   nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                   nk_size_t first_column, nk_size_t columns, nk_i32_t *tile,
                                                   nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_i8_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_i32_t *target = whole ? tile + cut.target : (nk_i32_t *)staged;
            nk_unused_(nk_gemm_packed_i8_sapphireamx_(
                (nk_i8_t const *)nk_advance_bytes_const_(a, (first_row + row) * a_stride), b_packed, target, chunk_rows,
                column_count, depth, a_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_u8_sapphireamx_(nk_u8_t const *a, void const *b_packed, nk_size_t a_stride,
                                                   nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                   nk_size_t first_column, nk_size_t columns, nk_u32_t *tile,
                                                   nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_u8_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_u32_t *target = whole ? tile + cut.target : (nk_u32_t *)staged;
            nk_unused_(nk_gemm_packed_u8_sapphireamx_(
                (nk_u8_t const *)nk_advance_bytes_const_(a, (first_row + row) * a_stride), b_packed, target, chunk_rows,
                column_count, depth, a_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_e4m3_sapphireamx_(nk_e4m3_t const *a, void const *b_packed, nk_size_t a_stride,
                                                     nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                     nk_size_t first_column, nk_size_t columns, nk_f32_t *tile,
                                                     nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_e4m3_sapphireamx_(
                (nk_e4m3_t const *)nk_advance_bytes_const_(a, (first_row + row) * a_stride), b_packed, target,
                chunk_rows, column_count, depth, a_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_e5m2_sapphireamx_(nk_e5m2_t const *a, void const *b_packed, nk_size_t a_stride,
                                                     nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                     nk_size_t first_column, nk_size_t columns, nk_f32_t *tile,
                                                     nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_e5m2_sapphireamx_(
                (nk_e5m2_t const *)nk_advance_bytes_const_(a, (first_row + row) * a_stride), b_packed, target,
                chunk_rows, column_count, depth, a_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
}

/** Finishes the relative sums of @p rows rows against the @p columns packed columns from
 *  @p column_first, at @p c, into NVFP4 dots. */
NUMKONG_INLINE void nk_dots_finalize_window_nvfp4_sapphireamx_(nk_ue4m3_t const *scales, nk_size_t scales_stride,
                                                               nk_f32_t tensor_scale, void const *b_packed,
                                                               nk_size_t depth, nk_f32_t *c, nk_size_t c_stride,
                                                               nk_size_t rows, nk_size_t column_first,
                                                               nk_size_t columns) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_nvfp4_sapphireamx_(b_packed, header->columns,
                                                                                       depth);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_serial_(tensor_scale, header->tensor_scale);
    nk_dots_tensor_factor_t const a_factor = nk_dots_tensor_factor_serial_(tensor_scale, tensor_scale);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_byte_t *c_row = (nk_byte_t *)c + row * c_stride;
        nk_dots_scaled_finalize_row_dot_sapphireamx_(c_row, columns, factor.mantissa, row_base + a_factor.exponent / 2,
                                                     b.exponents + column_first);
    }
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_nvfp4_sapphireamx_(nk_nvfp4_cref_t const *a, void const *b_packed,
                                                      nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                      nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                      nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_nvfp4(), a, a_stride);
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)nk_advance_bytes_const_(a_unpacked.elements, first_row * a_stride);
    nk_ue4m3_t const *scales = (nk_ue4m3_t const *)nk_advance_bytes_const_(a_unpacked.scales,
                                                                           first_row * scales_stride);
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_nvfp4_sapphireamx_(
                (nk_e2m1x2_t const *)nk_advance_bytes_const_(values, row * a_stride),
                (nk_ue4m3_t const *)nk_advance_bytes_const_(scales, row * scales_stride), b_packed, target, chunk_rows,
                column_count, depth, a_stride, scales_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
    nk_dots_finalize_window_nvfp4_sapphireamx_(scales, scales_stride,
                                               nk_dots_tensor_scale_serial_(a_unpacked.tensor_scale), b_packed, depth,
                                               tile, tile_stride, rows, first_column, columns);
}

/** Finishes the relative sums of @p rows rows against the @p columns packed columns from
 *  @p column_first, at @p c, into MXFP4 dots, recomputing exactly those whose lines leave it. */
NUMKONG_INLINE void nk_dots_finalize_window_mxfp4_sapphireamx_(nk_e2m1x2_t const *values, nk_ue8m0_t const *scales,
                                                               nk_size_t scales_stride, void const *b_packed,
                                                               nk_size_t depth, nk_size_t a_stride, nk_f32_t *c,
                                                               nk_size_t c_stride, nk_size_t rows,
                                                               nk_size_t column_first, nk_size_t columns) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_mxfp4_sapphireamx_(b_packed, header->columns,
                                                                                       depth);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_ue8m0_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_dots_scaled_finalize_row_dot_sapphireamx_((nk_byte_t *)c + row * c_stride, columns, 1, row_base,
                                                     b.exponents + column_first);
    }
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_packed_sapphireamx_(
        &b, nk_kernel_dot_k, scales, scales_stride, rows, column_first + columns, depth,
        nk_dots_spread_limit_mxfp4_sapphireamx_k);
    cells.column_first = column_first;
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t a_sumsq, b_sumsq;
        nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp4_sapphireamx_(
            &b, cells.column, (nk_u8_t const *)values + cells.row * a_stride,
            (nk_u8_t const *)scales + cells.row * scales_stride, depth, &a_sumsq, &b_sumsq);
        *(nk_f32_t *)nk_advance_bytes_(c, cells.row * c_stride + (cells.column - column_first) * sizeof(nk_f32_t)) =
            nk_dot_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
    }
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows.
 *  The I8 or BF16 path is chosen per block, so its bits may differ from a whole-matrix entry's,
 *  within the MX bound. */
NUMKONG_INLINE void nk_dots_packed_mxfp4_sapphireamx_(nk_mxfp4_cref_t const *a, void const *b_packed,
                                                      nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                      nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                      nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp4(), a, a_stride);
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)nk_advance_bytes_const_(a_unpacked.elements, first_row * a_stride);
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)nk_advance_bytes_const_(a_unpacked.scales,
                                                                           first_row * scales_stride);
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_mxfp4_sapphireamx_(
                (nk_e2m1x2_t const *)nk_advance_bytes_const_(values, row * a_stride),
                (nk_ue8m0_t const *)nk_advance_bytes_const_(scales, row * scales_stride), b_packed, target, chunk_rows,
                column_count, depth, a_stride, scales_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
    nk_dots_finalize_window_mxfp4_sapphireamx_(values, scales, scales_stride, b_packed, depth, a_stride, tile,
                                               tile_stride, rows, first_column, columns);
}

/** Finishes the relative sums of @p rows rows against the @p columns packed columns from
 *  @p column_first, at @p c, into MX dots, before the exact refinement of cells past the window. */
NUMKONG_INLINE void nk_dots_finalize_window_ue8m0_sapphireamx_(nk_u8_t const *scales, nk_size_t scales_stride,
                                                               void const *b_packed, nk_size_t depth, nk_f32_t *c,
                                                               nk_size_t c_stride, nk_size_t rows,
                                                               nk_size_t column_first, nk_size_t columns) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_ue8m0_sapphireamx_(b_packed, header->columns,
                                                                                       depth);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_ue8m0_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_dots_scaled_finalize_row_dot_sapphireamx_((nk_byte_t *)c + row * c_stride, columns, 1, row_base,
                                                     b.exponents + column_first);
    }
}

/** Dots of @p rows MX @p values rows, decoded through @p lut, against the @p columns packed columns
 *  from @p first_column into @p tile, before the exact refinement of cells past the window. */
NUMKONG_INLINE void nk_dots_tile_ue8m0_sapphireamx_(nk_u16_t const *lut, nk_u8_t const *values, nk_u8_t const *scales,
                                                    nk_size_t scales_stride, void const *b_packed, nk_size_t a_stride,
                                                    nk_size_t depth, nk_size_t rows, nk_size_t first_column,
                                                    nk_size_t columns, nk_f32_t *tile, nk_size_t tile_stride) {
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_ue8m0_sapphireamx_(lut, values + row * a_stride, scales + row * scales_stride,
                                                         b_packed, target, chunk_rows, column_count, depth, a_stride,
                                                         scales_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
    nk_dots_finalize_window_ue8m0_sapphireamx_(scales, scales_stride, b_packed, depth, tile, tile_stride, rows,
                                               first_column, columns);
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_mxfp8e4m3_sapphireamx_(nk_mxfp8e4m3_cref_t const *a, void const *b_packed,
                                                          nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                          nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                          nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp8e4m3(), a, a_stride);
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_u8_t const *values = (nk_u8_t const *)a_unpacked.elements + first_row * a_stride;
    nk_u8_t const *scales = (nk_u8_t const *)a_unpacked.scales + first_row * scales_stride;
    nk_dots_tile_ue8m0_sapphireamx_(nk_e4m3_bf16_lut_sapphireamx_, values, scales, scales_stride, b_packed, a_stride,
                                    depth, rows, first_column, columns, tile, tile_stride);
    nk_dots_refine_packed_mxfp8e4m3_sapphireamx_(nk_kernel_dot_k, values, scales, scales_stride, b_packed, tile, rows,
                                                 first_column, columns, depth, a_stride, tile_stride);
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_mxfp8e5m2_sapphireamx_(nk_mxfp8e5m2_cref_t const *a, void const *b_packed,
                                                          nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                          nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                          nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp8e5m2(), a, a_stride);
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_u8_t const *values = (nk_u8_t const *)a_unpacked.elements + first_row * a_stride;
    nk_u8_t const *scales = (nk_u8_t const *)a_unpacked.scales + first_row * scales_stride;
    nk_dots_tile_ue8m0_sapphireamx_(nk_e5m2_bf16_lut_sapphireamx_, values, scales, scales_stride, b_packed, a_stride,
                                    depth, rows, first_column, columns, tile, tile_stride);
    nk_dots_refine_packed_mxfp8e5m2_sapphireamx_(nk_kernel_dot_k, values, scales, scales_stride, b_packed, tile, rows,
                                                 first_column, columns, depth, a_stride, tile_stride);
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_mxfp6e2m3_sapphireamx_(nk_mxfp6e2m3_cref_t const *a, void const *b_packed,
                                                          nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                          nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                          nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp6e2m3(), a, a_stride);
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_u8_t const *values = (nk_u8_t const *)a_unpacked.elements + first_row * a_stride;
    nk_u8_t const *scales = (nk_u8_t const *)a_unpacked.scales + first_row * scales_stride;
    nk_dots_tile_ue8m0_sapphireamx_(nk_e2m3_bf16_lut_sapphireamx_, values, scales, scales_stride, b_packed, a_stride,
                                    depth, rows, first_column, columns, tile, tile_stride);
    nk_dots_refine_packed_mxfp6e2m3_sapphireamx_(nk_kernel_dot_k, values, scales, scales_stride, b_packed, tile, rows,
                                                 first_column, columns, depth, a_stride, tile_stride);
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_mxfp6e3m2_sapphireamx_(nk_mxfp6e3m2_cref_t const *a, void const *b_packed,
                                                          nk_size_t a_stride, nk_size_t depth, nk_size_t first_row,
                                                          nk_size_t rows, nk_size_t first_column, nk_size_t columns,
                                                          nk_f32_t *tile, nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp6e3m2(), a, a_stride);
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_u8_t const *values = (nk_u8_t const *)a_unpacked.elements + first_row * a_stride;
    nk_u8_t const *scales = (nk_u8_t const *)a_unpacked.scales + first_row * scales_stride;
    nk_dots_tile_ue8m0_sapphireamx_(nk_e3m2_bf16_lut_sapphireamx_, values, scales, scales_stride, b_packed, a_stride,
                                    depth, rows, first_column, columns, tile, tile_stride);
    nk_dots_refine_packed_mxfp6e3m2_sapphireamx_(nk_kernel_dot_k, values, scales, scales_stride, b_packed, tile, rows,
                                                 first_column, columns, depth, a_stride, tile_stride);
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_e2m3_sapphireamx_(nk_e2m3_t const *a, void const *b_packed, nk_size_t a_stride,
                                                     nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                     nk_size_t first_column, nk_size_t columns, nk_f32_t *tile,
                                                     nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_e2m3_sapphireamx_(
                (nk_e2m3_t const *)nk_advance_bytes_const_(a, (first_row + row) * a_stride), b_packed, target,
                chunk_rows, column_count, depth, a_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_e2m1_sapphireamx_(nk_e2m1x2_t const *a, void const *b_packed, nk_size_t a_stride,
                                                     nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                     nk_size_t first_column, nk_size_t columns, nk_f32_t *tile,
                                                     nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_e2m1_sapphireamx_(
                (nk_e2m1x2_t const *)nk_advance_bytes_const_(a, (first_row + row) * a_stride), b_packed, target,
                chunk_rows, column_count, depth, a_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
}

/** Fills @p rows rows of C from @p first_row against @p columns packed columns from
 *  @p first_column, into @p tile, @p tile_stride bytes between rows. */
NUMKONG_INLINE void nk_dots_packed_e3m2_sapphireamx_(nk_e3m2_t const *a, void const *b_packed, nk_size_t a_stride,
                                                     nk_size_t depth, nk_size_t first_row, nk_size_t rows,
                                                     nk_size_t first_column, nk_size_t columns, nk_f32_t *tile,
                                                     nk_size_t tile_stride) {
    if (!rows || !columns) return;
    nk_size_t const column_count = ((nk_dots_amx_packed_header_t const *)b_packed)->columns;
    nk_dots_amx_window_t windows[3];
    nk_size_t const window_count = nk_dots_amx_windows_sapphireamx_(column_count, first_column, columns, windows);
    nk_dots_state_bf16_sapphireamx_t staged[2];
    for (nk_size_t window = 0; window < window_count; window++) {
        nk_dots_amx_window_t const cut = windows[window];
        int const whole = cut.skip == 0 && cut.count == cut.end - cut.first;
        for (nk_size_t row = 0; row < rows; row += whole ? rows : 32) {
            nk_size_t const chunk_rows = whole ? rows : nk_min_of_two(rows - row, 32);
            nk_f32_t *target = whole ? tile + cut.target : (nk_f32_t *)staged;
            nk_unused_(nk_gemm_packed_e3m2_sapphireamx_(
                (nk_e3m2_t const *)nk_advance_bytes_const_(a, (first_row + row) * a_stride), b_packed, target,
                chunk_rows, column_count, depth, a_stride, whole ? tile_stride : 64, cut.first, cut.end));
            if (!whole)
                nk_dots_copy_window_b32_sapphireamx_(staged, chunk_rows, cut.skip, cut.count,
                                                     (nk_byte_t *)tile + row * tile_stride + cut.target * sizeof(*tile),
                                                     tile_stride);
        }
    }
}

#pragma endregion Packed Tiles

/** Packs columns @p columns_begin to @p columns_end of MX @p values and @p scales into 528-byte
 *  records of 16 columns by 32 codes, decoded through @p lut, with each column's norm, rebasing
 *  exponent and spread. */
NUMKONG_INLINE void nk_dots_pack_ue8m0_sapphireamx_(nk_u16_t const *lut, nk_u8_t const *values, nk_u8_t const *scales,
                                                    nk_size_t scales_stride, nk_size_t column_count, nk_size_t depth,
                                                    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                    nk_size_t columns_end) {
    nk_dots_scaled_header_sapphireamx_(b_packed, 1, column_count, depth, columns_begin);
    nk_dots_scaled_view_sapphireamx_t const view = nk_dots_scaled_view_ue8m0_sapphireamx_(b_packed, column_count,
                                                                                          depth);
    for (nk_size_t column_tile = nk_size_divide_round_up_(columns_begin, 16);
         column_tile < nk_size_divide_round_up_(columns_end, 16); column_tile++) {
        nk_size_t const first_column = column_tile * 16, tile_columns = nk_min_of_two(column_count - first_column, 16);
        nk_u8_t *records = view.records + column_tile * view.depth_records * view.record_bytes;
        // Each column's 32 codes of a record are 16 words, which transpose into B-tile rows
        for (nk_size_t record = 0; record < view.depth_records; record++) {
            __m512i rows_u16x32[8];
            nk_dots_load_b8x16x32_sapphireamx_(rows_u16x32, values + first_column * b_stride + record * 32, b_stride,
                                               tile_columns, nk_min_of_two(depth - record * 32, 32));
            nk_dots_transpose_b16x16x16_sapphireamx_(rows_u16x32);
            for (nk_size_t pair = 0; pair < 8; pair++)
                _mm512_storeu_si512(records + record * view.record_bytes + pair * 64, rows_u16x32[pair]);
        }
        nk_dots_scaled_pack_scales_sapphireamx_(records, view.record_bytes, 512, 1, view.depth_records,
                                                scales + first_column * scales_stride, scales_stride, tile_columns,
                                                depth / 32);
    }
    for (nk_size_t column = columns_begin; column < columns_end; column++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_ue8m0_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
        view.norms[column] = nk_dots_sumsq_ue8m0_sapphireamx_(lut, values, b_stride, scales, scales_stride, base,
                                                              column, depth);
        view.exponents[column] = base, view.spreads[column] = spread;
    }
    if (columns_end == column_count) nk_dots_scaled_pad_sapphireamx_(&view, column_count);
}

/** Dots of MX @p values rows, decoded through @p lut, against an MX pack into F32 @p c, before
 *  the exact refinement of cells past the window. */
NUMKONG_INLINE nk_status_t nk_dots_packed_ue8m0_sapphireamx_(nk_u16_t const *lut, nk_u8_t const *values,
                                                             nk_u8_t const *scales, nk_size_t scales_stride,
                                                             void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                             nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                             nk_size_t c_stride) {
    nk_status_t const status = nk_gemm_packed_ue8m0_sapphireamx_(lut, values, scales, b_packed, c, rows, columns, depth,
                                                                 a_stride, scales_stride, c_stride, 0, columns);
    if (status != nk_success_k) return status;
    nk_dots_finalize_window_ue8m0_sapphireamx_(scales, scales_stride, b_packed, depth, c, c_stride, rows, 0, columns);
    return nk_success_k;
}

/** Gram dots of MX @p values, decoded through @p lut, into F32 @p result, rows from @p rows_begin
 *  up to @p rows_end, before the exact refinement of cells past the window. */
NUMKONG_INLINE nk_status_t nk_dots_symmetric_ue8m0_sapphireamx_(nk_u16_t const *lut, nk_u8_t const *values,
                                                                nk_u8_t const *scales, nk_size_t scales_stride,
                                                                nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t stride, nk_f32_t *result,
                                                                nk_size_t result_stride, nk_size_t rows_begin,
                                                                nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_status_t const status = nk_gram_ue8m0_sapphireamx_(lut, values, scales, vector_count, depth, stride,
                                                          scales_stride, result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_i32_t column_exponents[256], column_spreads[256];
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        nk_ue8m0_chunk_spreads_sapphireamx_(scales, scales_stride, chunk_start, chunk_end, depth, column_spreads,
                                            column_exponents);
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row ? chunk_start : row;
            if (column_first >= chunk_end) continue;
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_ue8m0_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            nk_dots_scaled_finalize_row_dot_sapphireamx_(
                (nk_f32_t *)nk_advance_bytes_(result, row * result_stride) + column_first, chunk_end - column_first, 1,
                row_base, column_exponents + (column_first - chunk_start));
        }
    }
    return nk_success_k;
}

#if NUMKONG_TARGET_SAPPHIREAMX
#if NUMKONG_FAMILY_DOTS

NUMKONG_API nk_status_t nk_dots_pack_size_bf16_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    return nk_workspace_fill_pack_(workspace, &bytes,
                                   nk_dots_pack_layout_sapphireamx_(column_count, depth, sizeof(nk_bf16_t),
                                                                    sizeof(nk_f32_t), NUMKONG_NULL, &bytes));
}

NUMKONG_API nk_status_t nk_dots_packed_shape_bf16_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                              nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_bf16_sapphireamx(           //
    nk_bf16_t const *b, nk_size_t column_count, nk_size_t depth, //
    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_amx_packed_header_t layout;
    nk_status_t const status = nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_bf16_t),
                                                                sizeof(nk_f32_t), b_packed, columns_begin, &layout);
    if (status != nk_success_k) return status;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_size_t const tmm_rows = 16;
    nk_size_t const tmm_columns = 32;
    nk_size_t const tile_elements = 512;
    nk_size_t const tile_bytes = tile_elements * sizeof(nk_bf16_t);
    nk_size_t const b_stride_elements = b_stride / sizeof(nk_bf16_t);
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_bf16_t *tiles_ptr = (nk_bf16_t *)(packed_bytes + sizeof(layout));
    nk_bf16_t *column_edge_ptr = (nk_bf16_t *)(packed_bytes + layout.column_edge_offset);
    nk_f32_t *norms = (nk_f32_t *)(packed_bytes + layout.norms_byte_offset);

    nk_size_t tile_column_begin = nk_size_divide_round_up_(columns_begin, tmm_rows);
    nk_size_t tile_column_end = nk_size_divide_round_up_(columns_end, tmm_rows);
    if (tile_column_end > column_tiles_count) tile_column_end = column_tiles_count;

    // Pack tiles using vectorized transposer: gather 16 strided rows into an aligned
    // temporary, transpose via SIMD, then copy the result to the packed buffer.
    for (nk_size_t column_tile_idx = tile_column_begin; column_tile_idx < tile_column_end; column_tile_idx++) {
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {

            nk_size_t const tile_index = column_tile_idx * depth_tiles_count + depth_tile_idx;
            nk_bf16_t *tile_output = tiles_ptr + tile_index * tile_elements;

            nk_size_t const src_row_start = column_tile_idx * tmm_rows;
            nk_size_t const src_column_start = depth_tile_idx * tmm_columns;
            nk_size_t const columns_to_pack = (src_column_start + tmm_columns <= depth) ? tmm_columns
                                                                                        : (depth - src_column_start);

            // Gather 16 strided source rows into a contiguous aligned tile
            nk_dots_a16x32_bf16_sapphireamx_t source_tile;
            if (columns_to_pack == tmm_columns) {
                for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                    nk_bf16_t const *source_row = b + (src_row_start + row_idx) * b_stride_elements + src_column_start;
                    _mm512_store_si512(&source_tile.data[row_idx][0], _mm512_loadu_si512(source_row));
                }
            }
            else {
                __mmask32 depth_m32 = (__mmask32)((columns_to_pack < 32) ? ((1U << columns_to_pack) - 1) : ~0U);
                for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                    nk_bf16_t const *source_row = b + (src_row_start + row_idx) * b_stride_elements + src_column_start;
                    _mm512_store_si512(&source_tile.data[row_idx][0], _mm512_maskz_loadu_epi16(depth_m32, source_row));
                }
            }

            // Transpose into aligned local, then copy to (potentially unaligned) packed buffer
            nk_dots_b32x16_bf16_sapphireamx_t transposed_tile;
            nk_dots_pack_transposed_bf16_sapphireamx_(&source_tile, &transposed_tile);
            for (nk_size_t i = 0; i < tile_bytes; i += 64)
                _mm512_storeu_si512((char *)tile_output + i, _mm512_load_si512((char const *)&transposed_tile + i));
        }
    }

    nk_size_t const remainder_start_row = column_tiles_count * tmm_rows;
    if (column_remainder_count > 0 && remainder_start_row >= columns_begin && remainder_start_row < columns_end)
        for (nk_size_t row_idx = 0; row_idx < column_remainder_count; row_idx++)
            nk_dots_copy_row_b16_sapphireamx_(column_edge_ptr + row_idx * depth,
                                              b + (remainder_start_row + row_idx) * b_stride_elements, depth);

    for (nk_size_t col = columns_begin; col < columns_end; col++)
        norms[col] = nk_dots_sumsq_bf16_skylake_(b + col * b_stride_elements, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_sapphireamx(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                                 nk_size_t b_stride, void *b_packed,
                                                                 nk_size_t columns_begin, nk_size_t columns_end,
                                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t *norms = nk_dots_pack_transposed_b16_sapphireamx_((nk_u16_t const *)b, columns, depth, b_stride, b_packed,
                                                               columns_begin, columns_end);
    if (!norms) return nk_unexpected_dimensions_k;
    for (nk_size_t column = columns_begin; column < columns_end; column += 16)
        nk_dots_sumsq_column_bf16_sapphireamx_(b + column, b_stride, depth,
                                               columns_end - column < 16 ? columns_end - column : 16, norms + column);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_bf16_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_bf16_sapphireamx(   //
    nk_bf16_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gemm_packed_bf16_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride, c_stride, 0, columns);
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_bf16_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_bf16_sapphireamx(            //
    nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,       //
    nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gram_bf16_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
}

NUMKONG_API nk_status_t nk_dots_pack_size_i8_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_I8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_dots_pack_layout_sapphireamx_(column_count, depth, sizeof(nk_i8_t), sizeof(nk_u32_t), NUMKONG_NULL, &bytes));
}

NUMKONG_API nk_status_t nk_dots_packed_shape_i8_sapphireamx(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_i8_sapphireamx(           //
    nk_i8_t const *b, nk_size_t column_count, nk_size_t depth, //
    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_amx_packed_header_t layout;
    nk_status_t const status = nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_i8_t), sizeof(nk_u32_t),
                                                                b_packed, columns_begin, &layout);
    if (status != nk_success_k) return status;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_size_t const tmm_rows = 16;
    nk_size_t const tmm_columns = 64;
    nk_size_t const tile_elements = 1024;
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_i8_t *tiles_ptr = (nk_i8_t *)(packed_bytes + sizeof(layout));
    nk_i8_t *column_edge_ptr = (nk_i8_t *)(packed_bytes + layout.column_edge_offset);
    nk_u32_t *norms = (nk_u32_t *)(packed_bytes + layout.norms_byte_offset);

    // Stack tiles provide the alignment that the packed output may lack.
    for (nk_size_t column_tile_idx = nk_size_divide_round_up_(columns_begin, 16);
         column_tile_idx < column_tiles_count && column_tile_idx < nk_size_divide_round_up_(columns_end, 16);
         column_tile_idx++) {
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {

            nk_size_t const tile_index = column_tile_idx * depth_tiles_count + depth_tile_idx;
            nk_i8_t *tile_output = tiles_ptr + tile_index * tile_elements;

            nk_size_t const src_row_start = column_tile_idx * tmm_rows;
            nk_size_t const src_column_start = depth_tile_idx * tmm_columns;
            nk_size_t const columns_to_pack = (src_column_start + tmm_columns <= depth) ? tmm_columns
                                                                                        : (depth - src_column_start);

            // Gather 16 strided source rows into a contiguous aligned tile
            nk_dots_a16x64_i8_sapphireamx_t source_tile;
            if (columns_to_pack == tmm_columns) {
                for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                    nk_i8_t const *source_row =
                        (nk_i8_t const *)((char const *)b + (src_row_start + row_idx) * b_stride) + src_column_start;
                    _mm512_store_si512(&source_tile.data[row_idx][0], _mm512_loadu_si512(source_row));
                }
            }
            else {
                __mmask64 depth_m64 = (__mmask64)((columns_to_pack < 64) ? ((1ULL << columns_to_pack) - 1) : ~0ULL);
                for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                    nk_i8_t const *source_row =
                        (nk_i8_t const *)((char const *)b + (src_row_start + row_idx) * b_stride) + src_column_start;
                    _mm512_store_si512(&source_tile.data[row_idx][0], _mm512_maskz_loadu_epi8(depth_m64, source_row));
                }
            }

            // Transpose into aligned local, then copy to (potentially unaligned) packed buffer
            nk_dots_b64x16_i8_sapphireamx_t transposed_tile;
            nk_dots_pack_transposed_i8_sapphireamx_(&source_tile, &transposed_tile);
            for (nk_size_t i = 0; i < tile_elements; i += 64)
                _mm512_storeu_si512(tile_output + i, _mm512_load_si512((char const *)&transposed_tile + i));
        }
    }

    // Pack column-remainder rows in simple row-major format (for AVX-512 fallback)
    if (column_remainder_count > 0 && column_tiles_count * 16 >= columns_begin &&
        column_tiles_count * 16 < columns_end) {
        nk_size_t const remainder_start_row = column_tiles_count * tmm_rows;
        for (nk_size_t row_idx = 0; row_idx < column_remainder_count; row_idx++)
            nk_dots_copy_row_b8_sapphireamx_(column_edge_ptr + row_idx * depth,
                                             b + (remainder_start_row + row_idx) * b_stride, depth);
    }

    for (nk_size_t col = columns_begin; col < columns_end; col++)
        norms[col] = nk_dots_sumsq_i8_skylake_(b + col * b_stride, depth, sizeof(nk_i8_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_i8_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_i8_sapphireamx(   //
    nk_i8_t const *a, void const *b_packed, nk_i32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gemm_packed_i8_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride, c_stride, 0, columns);
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_i8_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_i8_sapphireamx(            //
    nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_i32_t *result, nk_size_t result_stride,     //
    nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gram_i8_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
}

NUMKONG_API nk_status_t nk_dots_pack_size_u8_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_U8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_dots_pack_layout_sapphireamx_(column_count, depth, sizeof(nk_u8_t), sizeof(nk_u32_t), NUMKONG_NULL, &bytes));
}

NUMKONG_API nk_status_t nk_dots_packed_shape_u8_sapphireamx(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_u8_sapphireamx(           //
    nk_u8_t const *b, nk_size_t column_count, nk_size_t depth, //
    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_amx_packed_header_t layout;
    nk_status_t const status = nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_u8_t), sizeof(nk_u32_t),
                                                                b_packed, columns_begin, &layout);
    if (status != nk_success_k) return status;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_size_t const tmm_rows = 16;
    nk_size_t const tmm_columns = 64;
    nk_size_t const tile_elements = 1024;
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_u8_t *tiles_ptr = (nk_u8_t *)(packed_bytes + sizeof(layout));
    nk_u8_t *column_edge_ptr = (nk_u8_t *)(packed_bytes + layout.column_edge_offset);
    nk_u32_t *norms = (nk_u32_t *)(packed_bytes + layout.norms_byte_offset);

    // Stack tiles provide the alignment that the packed output may lack.
    for (nk_size_t column_tile_idx = nk_size_divide_round_up_(columns_begin, 16);
         column_tile_idx < column_tiles_count && column_tile_idx < nk_size_divide_round_up_(columns_end, 16);
         column_tile_idx++) {
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {

            nk_size_t const tile_index = column_tile_idx * depth_tiles_count + depth_tile_idx;
            nk_u8_t *tile_output = tiles_ptr + tile_index * tile_elements;

            nk_size_t const src_row_start = column_tile_idx * tmm_rows;
            nk_size_t const src_column_start = depth_tile_idx * tmm_columns;
            nk_size_t const columns_to_pack = (src_column_start + tmm_columns <= depth) ? tmm_columns
                                                                                        : (depth - src_column_start);

            // Gather 16 strided source rows into a contiguous aligned tile
            nk_dots_a16x64_u8_sapphireamx_t source_tile;
            if (columns_to_pack == tmm_columns) {
                for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                    nk_u8_t const *source_row =
                        (nk_u8_t const *)((char const *)b + (src_row_start + row_idx) * b_stride) + src_column_start;
                    _mm512_store_si512(&source_tile.data[row_idx][0], _mm512_loadu_si512(source_row));
                }
            }
            else {
                __mmask64 depth_m64 = (__mmask64)((columns_to_pack < 64) ? ((1ULL << columns_to_pack) - 1) : ~0ULL);
                for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                    nk_u8_t const *source_row =
                        (nk_u8_t const *)((char const *)b + (src_row_start + row_idx) * b_stride) + src_column_start;
                    _mm512_store_si512(&source_tile.data[row_idx][0], _mm512_maskz_loadu_epi8(depth_m64, source_row));
                }
            }

            // Transpose into aligned local, then copy to (potentially unaligned) packed buffer
            nk_dots_b64x16_u8_sapphireamx_t transposed_tile;
            nk_dots_pack_transposed_u8_sapphireamx_(&source_tile, &transposed_tile);
            for (nk_size_t i = 0; i < tile_elements; i += 64)
                _mm512_storeu_si512(tile_output + i, _mm512_load_si512((char const *)&transposed_tile + i));
        }
    }

    if (column_remainder_count > 0 && column_tiles_count * 16 >= columns_begin &&
        column_tiles_count * 16 < columns_end) {
        nk_size_t const remainder_start_row = column_tiles_count * tmm_rows;
        for (nk_size_t row_idx = 0; row_idx < column_remainder_count; row_idx++)
            nk_dots_copy_row_b8_sapphireamx_(column_edge_ptr + row_idx * depth,
                                             b + (remainder_start_row + row_idx) * b_stride, depth);
    }

    for (nk_size_t col = columns_begin; col < columns_end; col++)
        norms[col] = nk_dots_sumsq_u8_skylake_(b + col * b_stride, depth, sizeof(nk_u8_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_u8_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_u8_sapphireamx(   //
    nk_u8_t const *a, void const *b_packed, nk_u32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gemm_packed_u8_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride, c_stride, 0, columns);
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_u8_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_u8_sapphireamx(            //
    nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_u32_t *result, nk_size_t result_stride,     //
    nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gram_u8_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
}

NUMKONG_API nk_status_t nk_dots_pack_size_e4m3_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    return nk_workspace_fill_pack_(workspace, &bytes,
                                   nk_dots_pack_layout_sapphireamx_(column_count, depth, sizeof(nk_bf16_t),
                                                                    sizeof(nk_f32_t), NUMKONG_NULL, &bytes));
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e4m3_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                              nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e4m3_sapphireamx(           //
    nk_e4m3_t const *b, nk_size_t column_count, nk_size_t depth, //
    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_amx_packed_header_t layout;
    nk_status_t const status = nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_bf16_t),
                                                                sizeof(nk_f32_t), b_packed, columns_begin, &layout);
    if (status != nk_success_k) return status;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_bf16_t *tiles = (nk_bf16_t *)(packed_bytes + sizeof(layout));
    nk_bf16_t *column_edge = (nk_bf16_t *)(packed_bytes + layout.column_edge_offset);
    nk_f32_t *norms = (nk_f32_t *)(packed_bytes + layout.norms_byte_offset);

    for (nk_size_t column_tile = nk_size_divide_round_up_(columns_begin, 16);
         column_tile < column_tiles_count && column_tile < nk_size_divide_round_up_(columns_end, 16); column_tile++) {
        for (nk_size_t depth_tile = 0; depth_tile < depth_tiles_count; depth_tile++) {
            nk_size_t const depth_offset = depth_tile * 32;
            nk_dots_a16x32_bf16_sapphireamx_t source_tile;
            nk_dots_load_a_e4m3_sapphireamx_(&source_tile, b, b_stride, column_tile * 16, depth_offset, 16,
                                             nk_min_of_two(depth - depth_offset, 32));
            nk_dots_pack_tile_bf16_sapphireamx_(&source_tile,
                                                tiles + (column_tile * depth_tiles_count + depth_tile) * 512);
        }
    }

    if (column_remainder_count > 0 && column_tiles_count * 16 >= columns_begin &&
        column_tiles_count * 16 < columns_end) {
        for (nk_size_t row = 0; row < column_remainder_count; row++)
            for (nk_size_t column = 0; column < depth; column += 32) {
                nk_size_t const columns = nk_min_of_two(depth - column, 32);
                _mm512_mask_storeu_epi16(
                    column_edge + row * depth + column, nk_dots_valid_mask_bf16_sapphireamx_(columns),
                    nk_e4m3_widen_bf16_sapphireamx_(b, b_stride, column_tiles_count * 16 + row, column, columns));
            }
    }

    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_sumsq_e4m3_sapphireamx_(b, b_stride, column, depth);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e4m3_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e4m3_sapphireamx(   //
    nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t row_count, nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gemm_packed_e4m3_sapphireamx_(a, b_packed, c, row_count, columns, depth, a_stride, c_stride, 0, columns);
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e4m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e4m3_sapphireamx(            //
    nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,       //
    nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gram_e4m3_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
}

NUMKONG_API nk_status_t nk_dots_pack_size_e5m2_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E5M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    return nk_workspace_fill_pack_(workspace, &bytes,
                                   nk_dots_pack_layout_sapphireamx_(column_count, depth, sizeof(nk_bf16_t),
                                                                    sizeof(nk_f32_t), NUMKONG_NULL, &bytes));
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e5m2_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                              nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e5m2_sapphireamx(           //
    nk_e5m2_t const *b, nk_size_t column_count, nk_size_t depth, //
    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_amx_packed_header_t layout;
    nk_status_t const status = nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_bf16_t),
                                                                sizeof(nk_f32_t), b_packed, columns_begin, &layout);
    if (status != nk_success_k) return status;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_bf16_t *tiles = (nk_bf16_t *)(packed_bytes + sizeof(layout));
    nk_bf16_t *column_edge = (nk_bf16_t *)(packed_bytes + layout.column_edge_offset);
    nk_f32_t *norms = (nk_f32_t *)(packed_bytes + layout.norms_byte_offset);

    for (nk_size_t column_tile = nk_size_divide_round_up_(columns_begin, 16);
         column_tile < column_tiles_count && column_tile < nk_size_divide_round_up_(columns_end, 16); column_tile++) {
        for (nk_size_t depth_tile = 0; depth_tile < depth_tiles_count; depth_tile++) {
            nk_size_t const depth_offset = depth_tile * 32;
            nk_dots_a16x32_bf16_sapphireamx_t source_tile;
            nk_dots_load_a_e5m2_sapphireamx_(&source_tile, b, b_stride, column_tile * 16, depth_offset, 16,
                                             nk_min_of_two(depth - depth_offset, 32));
            nk_dots_pack_tile_bf16_sapphireamx_(&source_tile,
                                                tiles + (column_tile * depth_tiles_count + depth_tile) * 512);
        }
    }

    if (column_remainder_count > 0 && column_tiles_count * 16 >= columns_begin &&
        column_tiles_count * 16 < columns_end) {
        for (nk_size_t row = 0; row < column_remainder_count; row++)
            for (nk_size_t column = 0; column < depth; column += 32) {
                nk_size_t const columns = nk_min_of_two(depth - column, 32);
                _mm512_mask_storeu_epi16(
                    column_edge + row * depth + column, nk_dots_valid_mask_bf16_sapphireamx_(columns),
                    nk_e5m2_widen_bf16_sapphireamx_(b, b_stride, column_tiles_count * 16 + row, column, columns));
            }
    }

    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_sumsq_e5m2_sapphireamx_(b, b_stride, column, depth);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e5m2_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e5m2_sapphireamx(   //
    nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t row_count, nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gemm_packed_e5m2_sapphireamx_(a, b_packed, c, row_count, columns, depth, a_stride, c_stride, 0, columns);
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e5m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e5m2_sapphireamx(            //
    nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,       //
    nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gram_e5m2_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
}

NUMKONG_API nk_status_t nk_dots_pack_size_nvfp4_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_NVFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_dots_scaled_bytes_sapphireamx_(column_count, depth, 32, 288);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_dots_packed_shape_nvfp4_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                               nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_nvfp4_sapphireamx(nk_nvfp4_cref_t const *b, nk_size_t column_count,
                                                       nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                       nk_size_t columns_begin, nk_size_t columns_end,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const b_unpacked = nk_dots_operand_serial_(nk_nvfp4(), b, b_stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)b_unpacked.elements;
    nk_ue4m3_t const *scales = (nk_ue4m3_t const *)b_unpacked.scales;
    nk_size_t const scales_stride = b_unpacked.scales_stride;
    nk_f32_t const tensor_scale = nk_dots_tensor_scale_serial_(b_unpacked.tensor_scale);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_serial_(tensor_scale, tensor_scale);
    nk_dots_scaled_header_sapphireamx_(b_packed, tensor_scale, column_count, depth, columns_begin);
    nk_dots_scaled_view_sapphireamx_t const view = nk_dots_scaled_view_nvfp4_sapphireamx_(b_packed, column_count,
                                                                                          depth);
    for (nk_size_t column_tile = nk_size_divide_round_up_(columns_begin, 16);
         column_tile < nk_size_divide_round_up_(columns_end, 16); column_tile++) {
        nk_size_t const first_column = column_tile * 16, tile_columns = nk_min_of_two(column_count - first_column, 16);
        nk_u8_t *records = view.records + column_tile * view.depth_records * view.record_bytes;
        nk_dots_pack_codes_nvfp4_sapphireamx_(records, view.record_bytes, view.depth_records,
                                              (nk_u8_t const *)values + first_column * b_stride, b_stride, tile_columns,
                                              depth);
        nk_dots_scaled_pack_scales_sapphireamx_(records, view.record_bytes, 256, 2, view.depth_records,
                                                (nk_u8_t const *)scales + first_column * scales_stride, scales_stride,
                                                tile_columns, depth / 16);
    }
    for (nk_size_t column = columns_begin; column < columns_end; column++) {
        view.norms[column] = nk_dots_sumsq_nvfp4_sapphireamx_(values, b_stride, scales, scales_stride, 0, column,
                                                              depth) *
                             factor.mantissa;
        view.exponents[column] = factor.exponent / 2, view.spreads[column] = 0;
    }
    if (columns_end == column_count) nk_dots_scaled_pad_sapphireamx_(&view, column_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_nvfp4_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_nvfp4_sapphireamx(nk_nvfp4_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                         nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                         nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_nvfp4(), a, a_stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)a_unpacked.elements;
    nk_ue4m3_t const *scales = (nk_ue4m3_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_f32_t const tensor_scale = nk_dots_tensor_scale_serial_(a_unpacked.tensor_scale);
    nk_status_t const status = nk_gemm_packed_nvfp4_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                 a_stride, scales_stride, c_stride, 0, columns);
    if (status != nk_success_k) return status;
    nk_dots_finalize_window_nvfp4_sapphireamx_(scales, scales_stride, tensor_scale, b_packed, depth, c, c_stride, rows,
                                               0, columns);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_nvfp4_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                      nk_size_t rows_begin, nk_size_t rows_end,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_nvfp4_sapphireamx(nk_nvfp4_cref_t const *vectors, nk_size_t vector_count,
                                                            nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                            nk_size_t result_stride, nk_size_t rows_begin,
                                                            nk_size_t rows_end, void *workspace,
                                                            nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_dots_operand_t const vectors_unpacked = nk_dots_operand_serial_(nk_nvfp4(), vectors, stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)vectors_unpacked.elements;
    nk_ue4m3_t const *scales = (nk_ue4m3_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_f32_t const tensor_scale = nk_dots_tensor_scale_serial_(vectors_unpacked.tensor_scale);
    nk_status_t const status = nk_gram_nvfp4_sapphireamx_(values, scales, vector_count, depth, stride, scales_stride,
                                                          result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_serial_(tensor_scale, tensor_scale);
    nk_i32_t column_exponents[256] = {0};
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base + factor.exponent / 2;
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 0 ? chunk_start : row + 0;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)nk_advance_bytes_(result, row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            nk_dots_scaled_finalize_row_dot_sapphireamx_(result_row + column_first, chunk_end - column_first,
                                                         factor.mantissa, row_base + factor.exponent / 2,
                                                         column_exponents + (column_first - chunk_start));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_size_mxfp4_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_dots_scaled_bytes_sapphireamx_(column_count, depth, 64, 544);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp4_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                               nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_mxfp4_sapphireamx(nk_mxfp4_cref_t const *b, nk_size_t column_count,
                                                       nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                       nk_size_t columns_begin, nk_size_t columns_end,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const b_unpacked = nk_dots_operand_serial_(nk_mxfp4(), b, b_stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)b_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)b_unpacked.scales;
    nk_size_t const scales_stride = b_unpacked.scales_stride;
    nk_dots_scaled_header_sapphireamx_(b_packed, 1, column_count, depth, columns_begin);
    nk_dots_scaled_view_sapphireamx_t const view = nk_dots_scaled_view_mxfp4_sapphireamx_(b_packed, column_count,
                                                                                          depth);
    for (nk_size_t column_tile = nk_size_divide_round_up_(columns_begin, 16);
         column_tile < nk_size_divide_round_up_(columns_end, 16); column_tile++) {
        nk_size_t const first_column = column_tile * 16, tile_columns = nk_min_of_two(column_count - first_column, 16);
        nk_u8_t *records = view.records + column_tile * view.depth_records * view.record_bytes;
        nk_dots_pack_codes_mxfp4_sapphireamx_(records, view.record_bytes, view.depth_records,
                                              (nk_u8_t const *)values + first_column * b_stride, b_stride, tile_columns,
                                              depth);
        nk_dots_scaled_pack_scales_sapphireamx_(records, view.record_bytes, 512, 2, view.depth_records,
                                                (nk_u8_t const *)scales + first_column * scales_stride, scales_stride,
                                                tile_columns, depth / 32);
    }
    for (nk_size_t column = columns_begin; column < columns_end; column++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_ue8m0_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
        view.norms[column] = nk_dots_sumsq_mxfp4_sapphireamx_(values, b_stride, scales, scales_stride, base, column,
                                                              depth);
        view.exponents[column] = base, view.spreads[column] = spread;
    }
    if (columns_end == column_count) nk_dots_scaled_pad_sapphireamx_(&view, column_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp4_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_mxfp4_sapphireamx(nk_mxfp4_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                         nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                         nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp4(), a, a_stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)a_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_status_t const status = nk_gemm_packed_mxfp4_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                 a_stride, scales_stride, c_stride, 0, columns);
    if (status != nk_success_k) return status;
    nk_dots_finalize_window_mxfp4_sapphireamx_(values, scales, scales_stride, b_packed, depth, a_stride, c, c_stride,
                                               rows, 0, columns);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp4_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                      nk_size_t rows_begin, nk_size_t rows_end,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_mxfp4_sapphireamx(nk_mxfp4_cref_t const *vectors, nk_size_t vector_count,
                                                            nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                            nk_size_t result_stride, nk_size_t rows_begin,
                                                            nk_size_t rows_end, void *workspace,
                                                            nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_dots_operand_t const vectors_unpacked = nk_dots_operand_serial_(nk_mxfp4(), vectors, stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)vectors_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_status_t const status = nk_gram_mxfp4_sapphireamx_(values, scales, vector_count, depth, stride, scales_stride,
                                                          result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_i32_t column_exponents[256], column_spreads[256];
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        nk_ue8m0_chunk_spreads_sapphireamx_(scales, scales_stride, chunk_start, chunk_end, depth, column_spreads,
                                            column_exponents);
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row ? chunk_start : row;
            if (column_first >= chunk_end) continue;
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_ue8m0_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            nk_dots_scaled_finalize_row_dot_sapphireamx_(
                (nk_f32_t *)nk_advance_bytes_(result, row * result_stride) + column_first, chunk_end - column_first, 1,
                row_base, column_exponents + (column_first - chunk_start));
        }
    }
    nk_dots_scaled_cells_sapphireamx_t cells = nk_dots_scaled_cells_symmetric_sapphireamx_(
        nk_kernel_dot_k, scales, scales_stride, vector_count, depth, rows_begin, rows_end,
        nk_dots_spread_limit_mxfp4_sapphireamx_k);
    while (nk_dots_scaled_next_cell_sapphireamx_(&cells)) {
        nk_dot_wide_sum_t row_sumsq, column_sumsq;
        nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp4_serial_(
            (nk_u8_t const *)values + cells.row * stride, (nk_u8_t const *)scales + cells.row * scales_stride,
            (nk_u8_t const *)values + cells.column * stride, (nk_u8_t const *)scales + cells.column * scales_stride,
            depth, &row_sumsq, &column_sumsq);
        *(nk_f32_t *)nk_advance_bytes_(result, cells.row * result_stride + cells.column * sizeof(nk_f32_t)) =
            nk_dot_from_wide_f32_serial_(dot, row_sumsq, column_sumsq);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_size_mxfp8e4m3_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_dots_scaled_bytes_sapphireamx_(column_count, depth, 32, 528);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp8e4m3_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                                   nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_mxfp8e4m3_sapphireamx(nk_mxfp8e4m3_cref_t const *b, nk_size_t column_count,
                                                           nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                           nk_size_t columns_begin, nk_size_t columns_end,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const b_unpacked = nk_dots_operand_serial_(nk_mxfp8e4m3(), b, b_stride);
    nk_dots_pack_ue8m0_sapphireamx_(nk_e4m3_bf16_lut_sapphireamx_, (nk_u8_t const *)b_unpacked.elements,
                                    (nk_u8_t const *)b_unpacked.scales, b_unpacked.scales_stride, column_count, depth,
                                    b_stride, b_packed, columns_begin, columns_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp8e4m3_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_mxfp8e4m3_sapphireamx(nk_mxfp8e4m3_cref_t const *a, void const *b_packed,
                                                             nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp8e4m3(), a, a_stride);
    nk_u8_t const *values = (nk_u8_t const *)a_unpacked.elements, *scales = (nk_u8_t const *)a_unpacked.scales;
    nk_status_t const status = nk_dots_packed_ue8m0_sapphireamx_(nk_e4m3_bf16_lut_sapphireamx_, values, scales,
                                                                 a_unpacked.scales_stride, b_packed, c, rows, columns,
                                                                 depth, a_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_refine_packed_mxfp8e4m3_sapphireamx_(nk_kernel_dot_k, values, scales, a_unpacked.scales_stride, b_packed, c,
                                                 rows, 0, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp8e4m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                          nk_size_t rows_begin, nk_size_t rows_end,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_mxfp8e4m3_sapphireamx(nk_mxfp8e4m3_cref_t const *vectors,
                                                                nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t stride, nk_f32_t *result,
                                                                nk_size_t result_stride, nk_size_t rows_begin,
                                                                nk_size_t rows_end, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const unpacked = nk_dots_operand_serial_(nk_mxfp8e4m3(), vectors, stride);
    nk_u8_t const *values = (nk_u8_t const *)unpacked.elements, *scales = (nk_u8_t const *)unpacked.scales;
    nk_status_t const status = nk_dots_symmetric_ue8m0_sapphireamx_(nk_e4m3_bf16_lut_sapphireamx_, values, scales,
                                                                    unpacked.scales_stride, vector_count, depth, stride,
                                                                    result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_dots_refine_symmetric_mxfp8e4m3_sapphireamx_(nk_kernel_dot_k, values, scales, unpacked.scales_stride,
                                                    vector_count, depth, stride, result, result_stride, rows_begin,
                                                    rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_size_mxfp8e5m2_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_dots_scaled_bytes_sapphireamx_(column_count, depth, 32, 528);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp8e5m2_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                                   nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_mxfp8e5m2_sapphireamx(nk_mxfp8e5m2_cref_t const *b, nk_size_t column_count,
                                                           nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                           nk_size_t columns_begin, nk_size_t columns_end,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const b_unpacked = nk_dots_operand_serial_(nk_mxfp8e5m2(), b, b_stride);
    nk_dots_pack_ue8m0_sapphireamx_(nk_e5m2_bf16_lut_sapphireamx_, (nk_u8_t const *)b_unpacked.elements,
                                    (nk_u8_t const *)b_unpacked.scales, b_unpacked.scales_stride, column_count, depth,
                                    b_stride, b_packed, columns_begin, columns_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp8e5m2_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_mxfp8e5m2_sapphireamx(nk_mxfp8e5m2_cref_t const *a, void const *b_packed,
                                                             nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp8e5m2(), a, a_stride);
    nk_u8_t const *values = (nk_u8_t const *)a_unpacked.elements, *scales = (nk_u8_t const *)a_unpacked.scales;
    nk_status_t const status = nk_dots_packed_ue8m0_sapphireamx_(nk_e5m2_bf16_lut_sapphireamx_, values, scales,
                                                                 a_unpacked.scales_stride, b_packed, c, rows, columns,
                                                                 depth, a_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_refine_packed_mxfp8e5m2_sapphireamx_(nk_kernel_dot_k, values, scales, a_unpacked.scales_stride, b_packed, c,
                                                 rows, 0, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp8e5m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                          nk_size_t rows_begin, nk_size_t rows_end,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_mxfp8e5m2_sapphireamx(nk_mxfp8e5m2_cref_t const *vectors,
                                                                nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t stride, nk_f32_t *result,
                                                                nk_size_t result_stride, nk_size_t rows_begin,
                                                                nk_size_t rows_end, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const unpacked = nk_dots_operand_serial_(nk_mxfp8e5m2(), vectors, stride);
    nk_u8_t const *values = (nk_u8_t const *)unpacked.elements, *scales = (nk_u8_t const *)unpacked.scales;
    nk_status_t const status = nk_dots_symmetric_ue8m0_sapphireamx_(nk_e5m2_bf16_lut_sapphireamx_, values, scales,
                                                                    unpacked.scales_stride, vector_count, depth, stride,
                                                                    result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_dots_refine_symmetric_mxfp8e5m2_sapphireamx_(nk_kernel_dot_k, values, scales, unpacked.scales_stride,
                                                    vector_count, depth, stride, result, result_stride, rows_begin,
                                                    rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_size_mxfp6e2m3_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_dots_scaled_bytes_sapphireamx_(column_count, depth, 32, 528);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp6e2m3_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                                   nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_mxfp6e2m3_sapphireamx(nk_mxfp6e2m3_cref_t const *b, nk_size_t column_count,
                                                           nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                           nk_size_t columns_begin, nk_size_t columns_end,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const b_unpacked = nk_dots_operand_serial_(nk_mxfp6e2m3(), b, b_stride);
    nk_dots_pack_ue8m0_sapphireamx_(nk_e2m3_bf16_lut_sapphireamx_, (nk_u8_t const *)b_unpacked.elements,
                                    (nk_u8_t const *)b_unpacked.scales, b_unpacked.scales_stride, column_count, depth,
                                    b_stride, b_packed, columns_begin, columns_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp6e2m3_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_mxfp6e2m3_sapphireamx(nk_mxfp6e2m3_cref_t const *a, void const *b_packed,
                                                             nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp6e2m3(), a, a_stride);
    nk_u8_t const *values = (nk_u8_t const *)a_unpacked.elements, *scales = (nk_u8_t const *)a_unpacked.scales;
    nk_status_t const status = nk_dots_packed_ue8m0_sapphireamx_(nk_e2m3_bf16_lut_sapphireamx_, values, scales,
                                                                 a_unpacked.scales_stride, b_packed, c, rows, columns,
                                                                 depth, a_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_refine_packed_mxfp6e2m3_sapphireamx_(nk_kernel_dot_k, values, scales, a_unpacked.scales_stride, b_packed, c,
                                                 rows, 0, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp6e2m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                          nk_size_t rows_begin, nk_size_t rows_end,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_mxfp6e2m3_sapphireamx(nk_mxfp6e2m3_cref_t const *vectors,
                                                                nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t stride, nk_f32_t *result,
                                                                nk_size_t result_stride, nk_size_t rows_begin,
                                                                nk_size_t rows_end, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const unpacked = nk_dots_operand_serial_(nk_mxfp6e2m3(), vectors, stride);
    nk_u8_t const *values = (nk_u8_t const *)unpacked.elements, *scales = (nk_u8_t const *)unpacked.scales;
    nk_status_t const status = nk_dots_symmetric_ue8m0_sapphireamx_(nk_e2m3_bf16_lut_sapphireamx_, values, scales,
                                                                    unpacked.scales_stride, vector_count, depth, stride,
                                                                    result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_dots_refine_symmetric_mxfp6e2m3_sapphireamx_(nk_kernel_dot_k, values, scales, unpacked.scales_stride,
                                                    vector_count, depth, stride, result, result_stride, rows_begin,
                                                    rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_size_mxfp6e3m2_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_dots_scaled_bytes_sapphireamx_(column_count, depth, 32, 528);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp6e3m2_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                                   nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_mxfp6e3m2_sapphireamx(nk_mxfp6e3m2_cref_t const *b, nk_size_t column_count,
                                                           nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                           nk_size_t columns_begin, nk_size_t columns_end,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const b_unpacked = nk_dots_operand_serial_(nk_mxfp6e3m2(), b, b_stride);
    nk_dots_pack_ue8m0_sapphireamx_(nk_e3m2_bf16_lut_sapphireamx_, (nk_u8_t const *)b_unpacked.elements,
                                    (nk_u8_t const *)b_unpacked.scales, b_unpacked.scales_stride, column_count, depth,
                                    b_stride, b_packed, columns_begin, columns_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp6e3m2_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_mxfp6e3m2_sapphireamx(nk_mxfp6e3m2_cref_t const *a, void const *b_packed,
                                                             nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const a_unpacked = nk_dots_operand_serial_(nk_mxfp6e3m2(), a, a_stride);
    nk_u8_t const *values = (nk_u8_t const *)a_unpacked.elements, *scales = (nk_u8_t const *)a_unpacked.scales;
    nk_status_t const status = nk_dots_packed_ue8m0_sapphireamx_(nk_e3m2_bf16_lut_sapphireamx_, values, scales,
                                                                 a_unpacked.scales_stride, b_packed, c, rows, columns,
                                                                 depth, a_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_refine_packed_mxfp6e3m2_sapphireamx_(nk_kernel_dot_k, values, scales, a_unpacked.scales_stride, b_packed, c,
                                                 rows, 0, columns, depth, a_stride, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp6e3m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                          nk_size_t rows_begin, nk_size_t rows_end,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_mxfp6e3m2_sapphireamx(nk_mxfp6e3m2_cref_t const *vectors,
                                                                nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t stride, nk_f32_t *result,
                                                                nk_size_t result_stride, nk_size_t rows_begin,
                                                                nk_size_t rows_end, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_operand_t const unpacked = nk_dots_operand_serial_(nk_mxfp6e3m2(), vectors, stride);
    nk_u8_t const *values = (nk_u8_t const *)unpacked.elements, *scales = (nk_u8_t const *)unpacked.scales;
    nk_status_t const status = nk_dots_symmetric_ue8m0_sapphireamx_(nk_e3m2_bf16_lut_sapphireamx_, values, scales,
                                                                    unpacked.scales_stride, vector_count, depth, stride,
                                                                    result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_dots_refine_symmetric_mxfp6e3m2_sapphireamx_(nk_kernel_dot_k, values, scales, unpacked.scales_stride,
                                                    vector_count, depth, stride, result, result_stride, rows_begin,
                                                    rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_size_e2m3_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E2M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_dots_pack_layout_sapphireamx_(column_count, depth, sizeof(nk_i8_t), sizeof(nk_f32_t), NUMKONG_NULL, &bytes));
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e2m3_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                              nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e2m3_sapphireamx(           //
    nk_e2m3_t const *b, nk_size_t column_count, nk_size_t depth, //
    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_amx_packed_header_t layout;
    nk_status_t const status = nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_i8_t), sizeof(nk_f32_t),
                                                                b_packed, columns_begin, &layout);
    if (status != nk_success_k) return status;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_size_t const tmm_rows = 16;
    nk_size_t const tmm_columns = 64;
    nk_size_t const tile_elements = 1024;
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_i8_t *tiles_ptr = (nk_i8_t *)(packed_bytes + sizeof(layout));
    nk_i8_t *column_edge_ptr = (nk_i8_t *)(packed_bytes + layout.column_edge_offset);
    nk_f32_t *norms = (nk_f32_t *)(packed_bytes + layout.norms_byte_offset);

    // Pack tiles using vectorized E2M3 → I8 conversion + SIMD transpose
    for (nk_size_t column_tile_idx = nk_size_divide_round_up_(columns_begin, 16);
         column_tile_idx < column_tiles_count && column_tile_idx < nk_size_divide_round_up_(columns_end, 16);
         column_tile_idx++) {
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
            nk_size_t const tile_index = column_tile_idx * depth_tiles_count + depth_tile_idx;
            nk_i8_t *tile_output = tiles_ptr + tile_index * tile_elements;

            nk_size_t const src_row_start = column_tile_idx * tmm_rows;
            nk_size_t const src_column_start = depth_tile_idx * tmm_columns;
            nk_size_t const columns_to_pack = (src_column_start + tmm_columns <= depth) ? tmm_columns
                                                                                        : (depth - src_column_start);

            // Convert E2M3 → I8 and gather into aligned source tile
            nk_dots_a16x64_i8_sapphireamx_t source_tile;
            if (columns_to_pack == tmm_columns) {
                for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                    __m512i raw_row_i8x64 = _mm512_loadu_si512(
                        (nk_e2m3_t const *)((char const *)b + (src_row_start + row_idx) * b_stride) + src_column_start);
                    _mm512_store_si512(&source_tile.data[row_idx][0], nk_e2m3x64_to_i8x64_skylake_(raw_row_i8x64));
                }
            }
            else {
                __mmask64 depth_m64 = (__mmask64)((columns_to_pack < 64) ? ((1ULL << columns_to_pack) - 1) : ~0ULL);
                for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                    __m512i raw_row_i8x64 = _mm512_maskz_loadu_epi8(
                        depth_m64,
                        (nk_e2m3_t const *)((char const *)b + (src_row_start + row_idx) * b_stride) + src_column_start);
                    _mm512_store_si512(&source_tile.data[row_idx][0], nk_e2m3x64_to_i8x64_skylake_(raw_row_i8x64));
                }
            }

            nk_dots_b64x16_i8_sapphireamx_t transposed_tile;
            nk_dots_pack_transposed_i8_sapphireamx_(&source_tile, &transposed_tile);
            for (nk_size_t i = 0; i < tile_elements; i += 64)
                _mm512_storeu_si512(tile_output + i, _mm512_load_si512((char const *)&transposed_tile + i));
        }
    }

    // Pack column-remainder rows, converting E2M3 to I8 64 values at a time
    if (column_remainder_count > 0 && column_tiles_count * 16 >= columns_begin &&
        column_tiles_count * 16 < columns_end) {
        nk_size_t const remainder_start_row = column_tiles_count * tmm_rows;
        for (nk_size_t row_idx = 0; row_idx < column_remainder_count; row_idx++) {
            nk_e2m3_t const *source_row = b + (remainder_start_row + row_idx) * b_stride;
            for (nk_size_t column_idx = 0; column_idx < depth; column_idx += 64) {
                nk_size_t const columns = depth - column_idx < 64 ? depth - column_idx : 64;
                nk_b512_vec_t codes_vec;
                nk_partial_load_b8x64_skylake_(source_row + column_idx, &codes_vec, columns);
                codes_vec.zmm = nk_e2m3x64_to_i8x64_skylake_(codes_vec.zmm);
                nk_partial_store_b8x64_skylake_(&codes_vec, column_edge_ptr + row_idx * depth + column_idx, columns);
            }
        }
    }

    for (nk_size_t col = columns_begin; col < columns_end; col++)
        norms[col] = nk_dots_sumsq_e2m3_skylake_(b + col * b_stride, depth, sizeof(nk_e2m3_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e2m3_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e2m3_sapphireamx(   //
    nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gemm_packed_e2m3_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride, c_stride, 0, columns);
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e2m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e2m3_sapphireamx(            //
    nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,       //
    nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gram_e2m3_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
}

NUMKONG_API nk_status_t nk_dots_pack_size_e2m1_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E2M1) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_dots_pack_layout_sapphireamx_(column_count, depth, sizeof(nk_i8_t), sizeof(nk_f32_t), NUMKONG_NULL, &bytes));
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e2m1_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                              nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e2m1_sapphireamx(             //
    nk_e2m1x2_t const *b, nk_size_t column_count, nk_size_t depth, //
    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_amx_packed_header_t layout;
    nk_status_t const status = nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_i8_t), sizeof(nk_f32_t),
                                                                b_packed, columns_begin, &layout);
    if (status != nk_success_k) return status;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_size_t const tmm_rows = 16;
    nk_size_t const tmm_columns = 64;
    nk_size_t const tile_elements = 1024;
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_i8_t *tiles_ptr = (nk_i8_t *)(packed_bytes + sizeof(layout));
    nk_i8_t *column_edge_ptr = (nk_i8_t *)(packed_bytes + layout.column_edge_offset);
    nk_f32_t *norms = (nk_f32_t *)(packed_bytes + layout.norms_byte_offset);

    // Pack tiles decoding E2M1 nibbles into I8 rows, then transposing
    for (nk_size_t column_tile_idx = nk_size_divide_round_up_(columns_begin, 16);
         column_tile_idx < column_tiles_count && column_tile_idx < nk_size_divide_round_up_(columns_end, 16);
         column_tile_idx++) {
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
            nk_size_t const tile_index = column_tile_idx * depth_tiles_count + depth_tile_idx;
            nk_i8_t *tile_output = tiles_ptr + tile_index * tile_elements;

            nk_size_t const src_row_start = column_tile_idx * tmm_rows;
            nk_size_t const src_column_start = depth_tile_idx * tmm_columns;
            nk_size_t const columns_to_pack = (src_column_start + tmm_columns <= depth) ? tmm_columns
                                                                                        : (depth - src_column_start);

            nk_dots_a16x64_i8_sapphireamx_t source_tile;
            nk_dots_load_a_e2m1_sapphireamx_(
                &source_tile,
                (nk_e2m1x2_t const *)nk_advance_bytes_const_(b, src_row_start * b_stride) + src_column_start / 2,
                b_stride, tmm_rows, columns_to_pack);

            nk_dots_b64x16_i8_sapphireamx_t transposed_tile;
            nk_dots_pack_transposed_i8_sapphireamx_(&source_tile, &transposed_tile);
            for (nk_size_t i = 0; i < tile_elements; i += 64)
                _mm512_storeu_si512(tile_output + i, _mm512_load_si512((char const *)&transposed_tile + i));
        }
    }

    // Pack column-remainder rows, decoding each nibble to its doubled I8 value
    if (column_remainder_count > 0 && column_tiles_count * 16 >= columns_begin &&
        column_tiles_count * 16 < columns_end) {
        nk_size_t const remainder_start_row = column_tiles_count * tmm_rows;
        for (nk_size_t row_idx = 0; row_idx < column_remainder_count; row_idx++) {
            nk_u8_t const *source_row = (nk_u8_t const *)b + (remainder_start_row + row_idx) * b_stride;
            for (nk_size_t column_idx = 0; column_idx < depth; column_idx++) {
                nk_u8_t raw = source_row[column_idx / 2];
                column_edge_ptr[row_idx * depth + column_idx] = nk_e2m1_nibble_to_i8x2_serial_(
                    (column_idx & 1) ? (raw >> 4) : (raw & 0x0F));
            }
        }
    }

    for (nk_size_t col = columns_begin; col < columns_end; col++)
        norms[col] = nk_dots_sumsq_e2m1_serial_(b + col * b_stride, depth, sizeof(nk_e2m1x2_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e2m1_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e2m1_sapphireamx(     //
    nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gemm_packed_e2m1_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride, c_stride, 0, columns);
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e2m1_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e2m1_sapphireamx(              //
    nk_e2m1x2_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,         //
    nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gram_e2m1_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
}

NUMKONG_API nk_status_t nk_dots_pack_size_e3m2_sapphireamx(nk_size_t column_count, nk_size_t depth,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E3M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    return nk_workspace_fill_pack_(workspace, &bytes,
                                   nk_dots_pack_layout_sapphireamx_(column_count, depth, sizeof(nk_bf16_t),
                                                                    sizeof(nk_f32_t), NUMKONG_NULL, &bytes));
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e3m2_sapphireamx(void const *b_packed, nk_size_t *columns,
                                                              nk_size_t *depth, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_dots_packed_shape_(b_packed, columns, depth);
}

NUMKONG_API nk_status_t nk_dots_pack_e3m2_sapphireamx(           //
    nk_e3m2_t const *b, nk_size_t column_count, nk_size_t depth, //
    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dots_amx_packed_header_t layout;
    nk_status_t const status = nk_dots_pack_header_sapphireamx_(column_count, depth, sizeof(nk_bf16_t),
                                                                sizeof(nk_f32_t), b_packed, columns_begin, &layout);
    if (status != nk_success_k) return status;
    nk_size_t const column_tiles_count = layout.full_column_tiles, depth_tiles_count = layout.full_depth_tiles;
    nk_size_t const column_remainder_count = layout.column_remainder_count;
    nk_size_t const tmm_rows = 16;
    nk_size_t const tmm_columns = 32;
    nk_size_t const tile_elements = 512;
    nk_size_t const tile_bytes = tile_elements * sizeof(nk_bf16_t);
    nk_byte_t *packed_bytes = (nk_byte_t *)b_packed;
    nk_bf16_t *tiles_ptr = (nk_bf16_t *)(packed_bytes + sizeof(layout));
    nk_bf16_t *column_edge_ptr = (nk_bf16_t *)(packed_bytes + layout.column_edge_offset);
    nk_f32_t *norms = (nk_f32_t *)(packed_bytes + layout.norms_byte_offset);

    // Pack tiles using vectorized convert + SIMD transpose
    for (nk_size_t column_tile_idx = nk_size_divide_round_up_(columns_begin, 16);
         column_tile_idx < column_tiles_count && column_tile_idx < nk_size_divide_round_up_(columns_end, 16);
         column_tile_idx++) {
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_tiles_count; depth_tile_idx++) {
            nk_size_t const tile_index = column_tile_idx * depth_tiles_count + depth_tile_idx;
            nk_bf16_t *tile_output = tiles_ptr + tile_index * tile_elements;

            nk_size_t const src_row_start = column_tile_idx * tmm_rows;
            nk_size_t const src_column_start = depth_tile_idx * tmm_columns;
            nk_size_t const columns_to_pack = (src_column_start + tmm_columns <= depth) ? tmm_columns
                                                                                        : (depth - src_column_start);

            __mmask32 column_m32 = (columns_to_pack >= 32) ? 0xFFFFFFFF : ((__mmask32)1 << columns_to_pack) - 1;
            nk_dots_a16x32_bf16_sapphireamx_t source_tile;
            for (nk_size_t row_idx = 0; row_idx < tmm_rows; row_idx++) {
                __m256i e3m2_row_u8x32 = _mm256_maskz_loadu_epi8(
                    column_m32, b + (src_row_start + row_idx) * b_stride + src_column_start);
                _mm512_store_si512(&source_tile.data[row_idx][0], nk_e3m2x32_to_bf16x32_icelake_(e3m2_row_u8x32));
            }

            nk_dots_b32x16_bf16_sapphireamx_t transposed_tile;
            nk_dots_pack_transposed_bf16_sapphireamx_(&source_tile, &transposed_tile);
            for (nk_size_t i = 0; i < tile_bytes; i += 64)
                _mm512_storeu_si512((char *)tile_output + i, _mm512_load_si512((char const *)&transposed_tile + i));
        }
    }

    if (column_remainder_count > 0 && column_tiles_count * 16 >= columns_begin &&
        column_tiles_count * 16 < columns_end) {
        nk_size_t const remainder_start_row = column_tiles_count * tmm_rows;
        for (nk_size_t row_idx = 0; row_idx < column_remainder_count; row_idx++) {
            for (nk_size_t column_idx = 0; column_idx < depth; column_idx += 32) {
                nk_size_t columns = (column_idx + 32 <= depth) ? 32 : (depth - column_idx);
                __mmask32 column_m32 = (columns >= 32) ? 0xFFFFFFFF : ((__mmask32)1 << columns) - 1;
                __m256i e3m2_chunk_u8x32 = _mm256_maskz_loadu_epi8(
                    column_m32, b + (remainder_start_row + row_idx) * b_stride + column_idx);
                __m512i bf16_chunk_i16x32 = nk_e3m2x32_to_bf16x32_icelake_(e3m2_chunk_u8x32);
                _mm512_mask_storeu_epi16(column_edge_ptr + row_idx * depth + column_idx, column_m32, bf16_chunk_i16x32);
            }
        }
    }

    for (nk_size_t col = columns_begin; col < columns_end; col++)
        norms[col] = nk_dots_sumsq_e3m2_skylake_(b + col * b_stride, depth, sizeof(nk_e3m2_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e3m2_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_e3m2_sapphireamx(   //
    nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gemm_packed_e3m2_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride, c_stride, 0, columns);
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e3m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e3m2_sapphireamx(            //
    nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth, //
    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,       //
    nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    return nk_gram_e3m2_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
}

#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_SAPPHIREAMX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SAPPHIREAMX_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_DOTS_SAPPHIREAMX_H
