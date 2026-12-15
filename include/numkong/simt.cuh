/**
 *  @file include/numkong/simt.cuh
 *  @author Ash Vardanian
 *  @date October 8, 2026
 *  @brief Device helpers every GPU family shares on the SIMT cores of CUDA and ROCm devices:
 *      operand swizzles, diagonal-band coverage, and the f64 roots each vendor generates.
 */
#ifndef NUMKONG_SIMT_CUH
#define NUMKONG_SIMT_CUH

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#include "numkong/types.h" // `nk_diagonal_band_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Addressing

/** The zero bits above the highest set bit of @p word, 32 for zero. */
NUMKONG_DEVICE int nk_u32_clz_simt_(nk_u32_t word) { return __clz((int)word); }

/** Byte @p byte of row @p row of an operand in the 32, 64 or 128-byte swizzle that @p row_bytes
 *  names, rows that wide: each 16-byte chunk XORs with the row's 128-byte line, modulo the chunks
 *  of a row, as the NVIDIA tensor cores and copy engines lay operands out. */
NUMKONG_DEVICE unsigned nk_swizzled_offset_xor_line_simt_(unsigned row, unsigned byte, unsigned row_bytes) {
    unsigned const line = (row / (128 / row_bytes)) & (row_bytes / 16 - 1);
    return row * row_bytes + (((byte >> 4) ^ line) << 4) + (byte & 15);
}

/** Byte @p byte of row @p row of an operand deeper than one swizzle: blocks of @p panel_bytes, each
 *  holding @p row_bytes of every row in the swizzle of that width. */
NUMKONG_DEVICE unsigned nk_swizzled_offset_xor_line_panels_simt_(unsigned row, unsigned byte, unsigned row_bytes,
                                                                 unsigned panel_bytes) {
    return byte / row_bytes * panel_bytes + nk_swizzled_offset_xor_line_simt_(row, byte % row_bytes, row_bytes);
}

/** Byte @p byte of row @p row of rows @p row_bytes wide, each 16-byte chunk XORed with the row's
 *  index in aligned groups of up to 8, so a warp's rows spread over the banks. */
NUMKONG_DEVICE unsigned nk_swizzled_offset_xor_row_simt_(unsigned row, unsigned byte, unsigned row_bytes) {
    return row * row_bytes + (((byte >> 4) ^ (row & 7 & (row_bytes / 16 - 1))) << 4) + (byte & 15);
}

/** Byte @p byte of row @p row of 128-byte rows, each 16-byte chunk XORed with the low 6 row bits
 *  folded to 3, so the same chunk of any 16 consecutive rows, and of rows 2 and 8 apart, sits on
 *  distinct banks whether the LDS serves 8 or 16 lanes of 16 bytes a clock. */
NUMKONG_DEVICE unsigned nk_swizzled_offset_xor_folded_row_simt_(unsigned row, unsigned byte, unsigned row_bytes) {
    unsigned const line = (row & 7) ^ (((row >> 3) & 1) * 3) ^ ((((row >> 4) ^ (row >> 5)) & 1) << 2);
    return row * row_bytes + (((byte >> 4) ^ line) << 4) + (byte & 15);
}

#pragma endregion Addressing

#pragma region Diagonal Band

/** Writes the half-open range of the first @p columns that @p band shows to @p row, which may sit
 *  before column 0 or past the last column; @p column_begin equals @p column_end when none is. */
NUMKONG_DEVICE void nk_diagonal_band_row_range_simt_(nk_diagonal_band_t band, nk_i64_t row, nk_size_t columns,
                                                     nk_size_t *column_begin, nk_size_t *column_end) {
    nk_size_t const superdiagonals = band.superdiagonals;
    if (row < 0) {
        nk_size_t const lag = (nk_size_t)-row;
        *column_begin = 0;
        *column_end = superdiagonals < lag ? 0 : superdiagonals - lag < columns ? superdiagonals - lag + 1 : columns;
        return;
    }
    nk_size_t const lead = (nk_size_t)row;
    nk_size_t const begin = lead > band.subdiagonals ? lead - band.subdiagonals : 0;
    *column_begin = begin < columns ? begin : columns;
    *column_end = lead < columns && superdiagonals < columns - lead - 1 ? lead + superdiagonals + 1 : columns;
}

/** Classifies the tile of @p rows rows from @p row by @p columns columns from @p column against
 *  @p band, so tiled kernels skip outside tiles and run inside ones without per-cell masks.
 *  Symmetric dots skip the outside of band (0, NUMKONG_SIZE_MAX) as mirrored, while attention skips
 *  it as forbidden. */
NUMKONG_DEVICE nk_diagonal_band_coverage_t nk_diagonal_band_tile_coverage_simt_(nk_diagonal_band_t band, nk_i64_t row,
                                                                                nk_size_t rows, nk_size_t column,
                                                                                nk_size_t columns) {
    if (rows == 0 || columns == 0) return nk_diagonal_band_outside_k;
    // Visible ranges only grow with the row, so the first and last rows bound the whole tile.
    nk_size_t const column_end = column + columns;
    nk_size_t first_begin, first_end, last_begin, last_end;
    nk_diagonal_band_row_range_simt_(band, row, column_end, &first_begin, &first_end);
    nk_diagonal_band_row_range_simt_(band, row + (nk_i64_t)rows - 1, column_end, &last_begin, &last_end);
    if (last_end <= column || first_begin >= column_end) return nk_diagonal_band_outside_k;
    if (last_begin <= column && first_end >= column_end) return nk_diagonal_band_inside_k;
    return nk_diagonal_band_crossing_k;
}

/** Bit i set when key @p first_key + i of a segment of @p key_count keys is visible to @p row, for
 *  the 32 keys a thread holds of a crossing tile, so each score tests one bit instead of
 *  recomputing the band. */
NUMKONG_DEVICE nk_u32_t nk_diagonal_band_row_mask_simt_(nk_diagonal_band_t band, nk_i64_t row, nk_size_t first_key,
                                                        nk_size_t key_count) {
    nk_size_t key_begin, key_end;
    nk_diagonal_band_row_range_simt_(band, row, key_count, &key_begin, &key_end);
    nk_size_t const begin = key_begin > first_key ? key_begin - first_key : 0;
    nk_size_t const end = key_end > first_key + 32 ? 32 : key_end > first_key ? key_end - first_key : 0;
    return begin < end ? (0xFFFFFFFFu >> (32 - (unsigned)(end - begin))) << (unsigned)begin : 0u;
}

#pragma endregion Diagonal Band

#pragma region Serial Arithmetic

/** Reciprocal square root as @c nk_rsqrt_f32_serial_ seeds and refines it. */
NUMKONG_DEVICE nk_f32_t nk_rsqrt_f32_simt_(nk_f32_t number) {
    nk_u32_t bits = (nk_u32_t)__float_as_uint(number);
    nk_u32_t const result_mask = (nk_u32_t)0 - (bits != 0x7F800000u);
    int const subnormal = bits - 1 < 0x007FFFFFu;
    number = (number == NUMKONG_F32_INF ? 1.0f : number) * (subnormal ? 0x1p24f : 1.0f);
    bits = 0x5F375A86u - (__float_as_uint(number) >> 1);
    nk_f32_t y = __uint_as_float(bits), half_number_y_squared;
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    bits = __float_as_uint(subnormal ? 0x1p12f : 1.0f) & result_mask;
    return y * __uint_as_float(bits);
}

/** The f32 product that sums may fuse, standing where f64 rounds its own through @c .rn . */
NUMKONG_DEVICE nk_f32_t nk_f32_mul_simt_(nk_f32_t a, nk_f32_t b) { return a * b; }

/** Generates the @p math_type square root as its serial twin rounds it, mapping NaN to NaN and -0
 *  to +0, over the reciprocal root of @p suffix . */
#define nk_define_roots_simt_(math_type, suffix, infinity)                                           \
    NUMKONG_DEVICE nk_##math_type##_t nk_sqrt_##math_type##_##suffix##_(nk_##math_type##_t number) { \
        nk_##math_type##_t const positive = !(number <= 0) ? number : 0;                             \
        nk_##math_type##_t const finite = number > 0 && number < infinity ? number : 1;              \
        return positive * nk_rsqrt_##math_type##_##suffix##_(finite);                                \
    }

nk_define_roots_simt_(f32, simt, NUMKONG_F32_INF)

/** Adds @p a × @p b into the Dot2 pair, as @c nk_dot2_f64_serial_ does. */
NUMKONG_DEVICE void nk_dot2_f64_simt_(nk_f64_t *sum, nk_f64_t *compensation, nk_f64_t a, nk_f64_t b) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` is a plain product, which would fuse with this sum
    nk_f64_t const product = __dmul_rn(a, b);
    nk_f64_t const product_error = __fma_rn(a, b, -product);
    nk_f64_t const running_sum = *sum + product;
    nk_f64_t const recovered_addend = running_sum - *sum;
    nk_f64_t const sum_error = (*sum - (running_sum - recovered_addend)) + (product - recovered_addend);
    *sum = running_sum;
    *compensation += sum_error + product_error;
}

#pragma endregion Serial Arithmetic

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_SIMT_CUH
