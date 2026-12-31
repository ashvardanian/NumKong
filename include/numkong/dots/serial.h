/**
 *  @file include/numkong/dots/serial.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SWAR-accelerated Batched Dot Products for SIMD-free CPUs.
 *
 *  @sa c/numkong/dots.h for API overview and use cases
 *
 *  Every capability composes its matrix kernels from the macros below, each making one private
 *  function whose full name it takes first, followed by the functions it calls:
 *
 *  - nk_define_dots_pack_: rearranges one matrix, the rows of B or a panel of A
 *  - nk_define_dots_tile_: computes one small block of results, all held in registers
 *  - nk_define_dots_packed_: loops over tiles for A × Bᵀ, over any range of rows and columns
 *  - nk_define_dots_symmetric_: loops over tiles for A × Aᵀ, from the diagonal on
 *  - nk_define_dots_sumsq_block_scaled_: squares the norms of a panel
 *  - nk_define_dots_recompute_block_scaled_: recomputes a pair whose scales are too far apart
 *
 *  Only the macros ending in @c _entries_ paste names, all of them public.
 *
 *  @section dots_serial_packing B Matrix Packing Format
 *
 *  Computing C = A × Bᵀ where:
 *
 *  - A[rows, depth] row-major: A[i, k] at address A + i × lda + k
 *  - B[column_count, depth] row-major (pre-transposed): B[j, k] at address B + j × ldb + k
 *  - C[rows, column_count] row-major: C[i, j] at address C + i × ldc + j
 *
 *  The API convention stores B as Bᵀ for efficient SIMD access:
 *
 *  - A[i, k:k+4] is contiguous in row-major (good)
 *  - B[j, k:k+4] is contiguous in row-major (good - already transposed)
 *
 *  Packing keeps the rows and pads each with zeros to whole SIMD steps, and to one step more where
 *  the stride would land on a power of two, whose rows would share cache sets. A 64-byte header
 *  comes first, and the scales, norms and sums of the rows follow them:
 *
 *  @verbatim
 *          k=0   k=1   k=2   k=3   k=4   k=5   pad   pad
 *       ┌─────────────────────────────────────────────────┐
 *  j=0  │  a0    a1    a2    a3    a4    a5    00    00   │
 *  j=1  │  b0    b1    b2    b3    b4    b5    00    00   │
 *  j=2  │  c0    c1    c2    c3    c4    c5    00    00   │
 *       └─────────────────────────────────────────────────┘
 *  B_packed[j, k] = packed[j * depth_padded + k]
 *  @endverbatim
 *
 *  The inner loop accesses B_packed[j, k:k+simd], which is contiguous, at just <tt>pointer + k</tt>.
 */

#ifndef NUMKONG_DOTS_SERIAL_H
#define NUMKONG_DOTS_SERIAL_H

#include "numkong/types.h"          // `nk_u8_t`
#include "numkong/capabilities.h"   // `nk_capability_t`
#include "numkong/cast/serial.h"    // `nk_partial_load_b32x4_serial_`
#include "numkong/dot/serial.h"     // `nk_dot_state_f32x4_serial_t`
#include "numkong/spatial/serial.h" // `nk_sqrt_f32_serial_`
#include "numkong/reduce/serial.h"  // `nk_reduce_moments_strided_f32_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  Packed buffer header, 64-byte aligned. Used by all packed matmul backends — serial, NEON,
 *  AVX-512, SVE.
 *
 *  Important units clarification:
 *  - For types where dimensions_per_value = 1 (f32, i8, u8, etc.): dimensions == values
 *  - For sub-byte types (i4x2, u4x2): dimensions ≠ values
 *    - dimensions = individual 4-bit nibbles (e.g., 128 nibbles)
 *    - values = storage bytes containing nibbles (e.g., 64 bytes for 128 nibbles)
 *    - dimensions_per_value = 2 (2 nibbles per byte) */
typedef struct {

    /** Columns, not padded. */
    nk_u32_t column_count;

    /** Logical depth in dimensions: nibbles for i4 and u4, values for i8 and f32. */
    nk_u32_t depth_dimensions;

    /** Padded depth in storage values: bytes for i4 and u4, values for i8 and f32. */
    nk_u32_t depth_padded_values;

    /** Bytes between the scale rows that follow the packed rows of a block-scaled dtype, else 0. */
    nk_u32_t scales_stride;

    /** The packed operand's tensor scale, 1 when it has none, which every product multiplies in. */
    nk_f32_t tensor_scale;

    /** Byte offset from the buffer start to the per-column norms, as in SME packs. */
    nk_u32_t norms_offset;

    /** Zeroed; pads the header to 64 bytes. */
    nk_u32_t reserved[10];
} nk_dots_packed_buffer_header_t;

/** Every CPU dots pack opens with its columns and depth, whichever capability packed it. */
NUMKONG_INLINE nk_status_t nk_dots_packed_shape_(void const *packed, nk_size_t *columns, nk_size_t *depth) {
    nk_dots_packed_buffer_header_t header;
    nk_copy_bytes_(&header, packed, sizeof(header));
    *columns = header.column_count;
    *depth = header.depth_dimensions;
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_dots_packed_validate_(void const *packed, nk_size_t columns, nk_size_t depth) {
    nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)packed;
    if (header->column_count != columns || header->depth_dimensions != depth) return nk_unexpected_dimensions_k;
    return nk_success_k;
}

/** Values one packed row spans: @p depth rounded up to @p depth_simd_dimensions, in values of
 *  @p dimensions_per_value, plus one more step when that lands on a power-of-two byte stride,
 *  whose rows would share cache sets. The Metal packs size their rows with it, while the CUDA and
 *  ROCm packs skip the extra step through @c nk_dots_padded_values_simt_. */
NUMKONG_INLINE nk_size_t nk_dots_padded_values_serial_(nk_size_t depth, nk_size_t depth_simd_dimensions,
                                                       nk_size_t dimensions_per_value, nk_size_t value_bytes) {
    nk_size_t values = nk_size_round_up_to_multiple_(depth, depth_simd_dimensions) / dimensions_per_value;
    nk_size_t const stride = values * value_bytes;
    if ((stride & (stride - 1)) == 0 && stride > 0) values += depth_simd_dimensions / dimensions_per_value;
    return values;
}

/** Blocks of scales in a row of @p depth elements of @p dtype, zero for plain dtypes. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_scale_blocks_serial_(nk_dtype_t dtype, nk_size_t depth) {
    nk_size_t const block_size = nk_block_scaled_format_of_dtype(dtype).block_size;
    return block_size ? depth / block_size : 0;
}

/** Whether @p depth spans whole blocks of @p dtype, as every block-scaled kernel requires; true for
 *  plain dtypes. */
NUMKONG_CONSTEXPR int nk_dots_whole_blocks_serial_(nk_dtype_t dtype, nk_size_t depth) {
    nk_size_t const block_size = nk_block_scaled_format_of_dtype(dtype).block_size;
    return block_size == 0 || depth % block_size == 0;
}

/** Bytes between scale rows of @p depth elements of @p dtype, one byte per block rounded up to 16
 *  so every row starts where a tensor-memory copy can load it; zero for plain dtypes. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_scales_stride_serial_(nk_dtype_t dtype, nk_size_t depth) {
    nk_size_t const blocks = nk_dots_scale_blocks_serial_(dtype, depth);
    return blocks ? nk_size_round_up_to_multiple_(blocks, 16) : 0;
}

/*  The operand each generated entry point takes, by the input type name it is generated for: an
 *  element pointer for plain dtypes, and a reference to codes and scales for block-scaled ones. */
typedef nk_f64_t nk_dots_operand_f64_t;
typedef nk_f32_t nk_dots_operand_f32_t;
typedef nk_bf16_t nk_dots_operand_bf16_t;
typedef nk_f16_t nk_dots_operand_f16_t;
typedef nk_e4m3_t nk_dots_operand_e4m3_t;
typedef nk_e5m2_t nk_dots_operand_e5m2_t;
typedef nk_e2m3_t nk_dots_operand_e2m3_t;
typedef nk_e3m2_t nk_dots_operand_e3m2_t;
typedef nk_e2m1x2_t nk_dots_operand_e2m1_t;

typedef nk_mxfp8e5m2_cref_t nk_dots_operand_mxfp8e5m2_t;
typedef nk_mxfp8e4m3_cref_t nk_dots_operand_mxfp8e4m3_t;
typedef nk_mxfp6e3m2_cref_t nk_dots_operand_mxfp6e3m2_t;
typedef nk_mxfp6e2m3_cref_t nk_dots_operand_mxfp6e2m3_t;
typedef nk_mxfp4_cref_t nk_dots_operand_mxfp4_t;
typedef nk_nvfp4_cref_t nk_dots_operand_nvfp4_t;

typedef nk_i8_t nk_dots_operand_i8_t;
typedef nk_i4x2_t nk_dots_operand_i4_t;

typedef nk_u8_t nk_dots_operand_u8_t;
typedef nk_u4x2_t nk_dots_operand_u4_t;
typedef nk_u1x8_t nk_dots_operand_u1_t;

/** One operand unpacked: its codes, and for block-scaled dtypes its scales, their row stride and
 *  its tensor scale, which stays a pointer so GPU entry points never read device memory. */
typedef struct {
    void const *elements;
    nk_u8_t const *scales;
    nk_size_t scales_stride;
    nk_f32_t const *tensor_scale;
} nk_dots_operand_t;

/** Unpacks @p operand of @p format , whose rows of codes are @p stride bytes apart, folding to a
 *  plain pointer copy for plain dtypes. Every MX reference shares @c nk_mxfp4_cref_t's layout. */
NUMKONG_INLINE nk_dots_operand_t nk_dots_operand_serial_(nk_block_scaled_format_t format, void const *operand,
                                                         nk_size_t stride) {
    nk_dots_operand_t unpacked = {operand, NUMKONG_NULL, 0, NUMKONG_NULL};
    if (format.scale_dtype == nk_ue4m3_k) {
        nk_nvfp4_cref_t const *reference = (nk_nvfp4_cref_t const *)operand;
        unpacked.elements = reference->elements, unpacked.scales = reference->scales;
        unpacked.tensor_scale = reference->tensor_scale;
    }
    else if (format.block_size) {
        nk_mxfp4_cref_t const reference = *(nk_mxfp4_cref_t const *)operand;
        unpacked.elements = reference.elements, unpacked.scales = reference.scales;
    }
    nk_assert_(!format.block_size || stride % format.block_bytes == 0);
    if (format.block_size) unpacked.scales_stride = stride / format.block_bytes;
    return unpacked;
}

/** The value behind @p tensor_scale, 1 when it is null. */
NUMKONG_INLINE nk_f32_t nk_dots_tensor_scale_serial_(nk_f32_t const *tensor_scale) NUMKONG_STREAMABLE_ {
    return tensor_scale ? *tensor_scale : 1;
}

/** Multiplies @p count F32 results by @p factor, skipped when it is 1, as for plain dtypes. */
NUMKONG_INLINE void nk_dots_scale_results_serial_(nk_f32_t *results, nk_size_t count, nk_f32_t factor) {
    if (factor != 1)
        for (nk_size_t index = 0; index != count; ++index) results[index] *= factor;
}

/** Rebased MX scales lie in 2^(31 − spread) … 2³¹, one byte each as <tt>code − base</tt> in [2,
 *  158]; lines spreading past 156 binades keep raw scale bytes and take the exact path. */
enum { nk_dots_scaled_headroom_k = 31, nk_dots_scaled_spread_k = 156 };

/** The rebasing exponent of @p blocks UE8M0 scales: their largest finite exponent less the
 *  headroom; @p spread receives their spread. Zero for rows of only 0 and 0xFF codes; NVFP4 rows
 *  never call it and rebase by zero. */
NUMKONG_INLINE nk_i32_t nk_dots_scaled_base_serial_(nk_u8_t const *scales, nk_size_t blocks,
                                                    nk_i32_t *spread) NUMKONG_STREAMABLE_ {
    nk_i32_t low = 255, high = 0;
    *spread = 0;
    for (nk_size_t block = 0; block != blocks; ++block) {
        nk_i32_t const code = scales[block];
        if (code == 0 || code == 255) continue;
        low = code < low ? code : low, high = code > high ? code : high;
    }
    if (low > high) return 0;
    *spread = high - low;
    return high - 127 - nk_dots_scaled_headroom_k;
}

/** The widest row-plus-column spread a block-flush kernel keeps for block-scaled @p format:
 *  188 − 2f binades for elements of smallest step 2^−f (FP4 186, E2M3 182, E3M2 180, E4M3 170,
 *  E5M2 156), so every block product stays a normal F32 under the headroom. */
NUMKONG_INLINE nk_i32_t nk_dots_scaled_window_serial_(nk_block_scaled_format_t format) NUMKONG_STREAMABLE_ {
    nk_dtype_t const element = format.element_dtype;
    nk_i32_t const step = element == nk_e2m1_k   ? 1
                          : element == nk_e2m3_k ? 3
                          : element == nk_e3m2_k ? 4
                          : element == nk_e4m3_k ? 9
                                                 : 16;
    return 188 - 2 * step;
}

/** Whether rows and columns spreading @p row_spread and @p column_spread binades leave a kernel's
 *  @p window: their products past it, @p normalized norms past it at twice the larger, as a norm
 *  squares one side's scales, or either line past the encoding window with raw scale bytes. */
NUMKONG_INLINE int nk_dots_scaled_exceeds_serial_(nk_i32_t row_spread, nk_i32_t column_spread, int normalized,
                                                  nk_i32_t window) {
    nk_i32_t const larger = row_spread > column_spread ? row_spread : column_spread;
    return (normalized ? 2 * larger : row_spread + column_spread) > window || larger > nk_dots_scaled_spread_k;
}

/** One UE8M0 scale relative to @p base: 2^(code − 127 − base), 0x00 to zero, 0xFF to a NaN. Codes
 *  more than 157 binades under the base decode garbage, which the exact overwrite replaces. */
NUMKONG_INLINE nk_f32_t nk_relative_ue8m0_to_f32_serial_(nk_u8_t code, nk_i32_t base) NUMKONG_STREAMABLE_ {
    nk_fui32_t bits;
    bits.u = code == 0 ? 0 : code == 0xFF ? 0x7FC00000u : (nk_u32_t)((nk_i32_t)code - base) << 23;
    return bits.f;
}

/** The product of two F32 tensor scales as a mantissa product and a power of two, so tiny or huge
 *  scales never round through a subnormal or overflow before the result does. */
typedef struct nk_dots_tensor_factor_t {
    nk_f32_t mantissa;
    nk_i32_t exponent;
} nk_dots_tensor_factor_t;

NUMKONG_INLINE nk_dots_tensor_factor_t nk_dots_tensor_factor_serial_(nk_f32_t first,
                                                                     nk_f32_t second) NUMKONG_STREAMABLE_ {
    nk_dots_tensor_factor_t factor;
    nk_i32_t first_exponent, second_exponent;
    factor.mantissa = nk_split_f32_serial_(first, &first_exponent) * nk_split_f32_serial_(second, &second_exponent);
    factor.exponent = first_exponent + second_exponent;
    return factor;
}

/** @p value times a tensor @p factor, its mantissa into the sum and its power into the exponent. */
NUMKONG_INLINE nk_dot_wide_sum_t nk_dots_wide_times_serial_(nk_dot_wide_sum_t value,
                                                            nk_dots_tensor_factor_t factor) NUMKONG_STREAMABLE_ {
    value.sum *= factor.mantissa, value.exponent += factor.exponent;
    return value;
}

/** Whether a cross distance of @p depth BF16 values can stand on its F32 squared norms @p a_sumsq
 *  and @p b_sumsq: each zero, NaN, or in the window @c nk_reduce_moments_in_range_bf16_serial_
 *  keeps, where no product flushed past the norms and no sum overflows. */
NUMKONG_CONSTEXPR int nk_dots_norms_in_range_bf16_serial_(nk_f32_t a_sumsq, nk_f32_t b_sumsq,
                                                          nk_size_t depth) NUMKONG_STREAMABLE_ {
    return (a_sumsq == 0 || nk_reduce_moments_in_range_bf16_serial_(a_sumsq, depth)) &&
           (b_sumsq == 0 || nk_reduce_moments_in_range_bf16_serial_(b_sumsq, depth));
}

/** Whether each of the @p count F32 squared norms @p norms of BF16 rows @p depth deep stands, as
 *  @c nk_dots_norms_in_range_bf16_serial_ decides, without branches, so the scan vectorizes. */
NUMKONG_INLINE int nk_dots_all_in_range_bf16_serial_(nk_f32_t const *norms, nk_size_t count, nk_size_t depth) {
    nk_f32_t const padding = 1 + (4.0f * (nk_f32_t)depth + 256) * 0x1p-24f;
    int outside = 0;
    for (nk_size_t index = 0; index != count; ++index) {
        nk_f32_t norm;
        nk_copy_bytes_(&norm, (nk_byte_t const *)norms + index * sizeof(norm), sizeof(norm));
        outside |= (norm != 0) & (norm == norm) & ((norm < 0x1p-100f) | (norm * padding >= 0x1p126f));
    }
    return !outside;
}

/** The scale row of packed column @p column, among the scale rows between a pack's packed rows and
 *  its norms. */
NUMKONG_INLINE nk_u8_t const *nk_dots_packed_scales_serial_(void const *b_packed, nk_size_t packed_value_bytes,
                                                            nk_size_t column) {
    nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;
    return (nk_u8_t const *)b_packed + sizeof(nk_dots_packed_buffer_header_t) +
           (nk_size_t)header->column_count * header->depth_padded_values * packed_value_bytes +
           column * header->scales_stride;
}

/** The BF16 values of packed column @p column in the row-major packs of the generic packer. */
NUMKONG_INLINE nk_bf16_strided_t nk_dots_packed_column_bf16_serial_(void const *b_packed, nk_size_t column) {
    nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;
    nk_byte_t const *values = (nk_byte_t const *)b_packed + sizeof(nk_dots_packed_buffer_header_t);
    nk_size_t const share = (nk_size_t)header->depth_padded_values * sizeof(nk_bf16_t);
    nk_bf16_strided_t const column_values = {values + column * share, 2 * sizeof(nk_bf16_t), sizeof(nk_bf16_t)};
    return column_values;
}

/** The BF16 values of packed column @p column in the 8-column panels of
 *  @c nk_dots_pack_panels_b32_powermma_, whose 16-byte depth chunks hold columns 0-3, then 4-7,
 *  as 32-bit pairs. */
NUMKONG_INLINE nk_bf16_strided_t nk_dots_packed_column_panels_bf16_serial_(void const *b_packed, nk_size_t column) {
    nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;
    nk_byte_t const *values = (nk_byte_t const *)b_packed + sizeof(nk_dots_packed_buffer_header_t);
    nk_size_t const share = (nk_size_t)header->depth_padded_values * sizeof(nk_bf16_t);
    nk_bf16_strided_t const column_values = {values + column / 8 * 8 * share + column % 8 / 4 * 16 + column % 4 * 4, 32,
                                             sizeof(nk_bf16_t)};
    return column_values;
}

/** Recounts from their rows the @p metric distances @p results of BF16 row @p row, of squared norm
 *  @p row_sumsq, against @p columns rows from @p columns_first, @p stride bytes apart, of squared
 *  norms @p column_norms, where @c nk_dots_norms_in_range_bf16_serial_ refuses the pair. */
NUMKONG_OUTLINED void nk_dots_recompute_symmetric_bf16_serial_(nk_kernel_kind_t metric, nk_bf16_t const *row,
                                                               nk_f32_t row_sumsq, nk_bf16_t const *columns_first,
                                                               nk_size_t stride, nk_f32_t const *column_norms,
                                                               nk_size_t columns, nk_size_t depth, nk_f32_t *results) {
    for (nk_size_t column = 0; column < columns; ++column) {
        if (nk_dots_norms_in_range_bf16_serial_(row_sumsq, column_norms[column], depth)) continue;
        nk_bf16_strided_t const column_values = {(nk_byte_t const *)columns_first + column * stride,
                                                 2 * sizeof(nk_bf16_t), sizeof(nk_bf16_t)};
        nk_f32_t const distance = metric == nk_kernel_angular_k
                                      ? nk_angular_rescaled_bf16_serial_(row, column_values, depth)
                                      : nk_euclidean_rescaled_bf16_serial_(row, column_values, depth);
        nk_copy_bytes_((nk_byte_t *)results + column * sizeof(distance), &distance, sizeof(distance));
    }
}

/** Copies @p blocks raw scale bytes into a packed row of @p stride bytes, zeroing the rest; raw
 *  packs keep codes, so they ignore the row's rebasing @p base. */
NUMKONG_INLINE void nk_dots_pack_scales_bytes_serial_(nk_u8_t const *source, nk_size_t blocks, nk_u8_t *destination,
                                                      nk_size_t stride, nk_i32_t base) {
    nk_unused_(base);
    for (nk_size_t byte = 0; byte != stride; ++byte) destination[byte] = byte < blocks ? source[byte] : 0;
}

/** Writes @p blocks UE4M3 scales as F32 times the element @p lift, @p copies times each, then the
 *  raw codes the exact path reads. A scale row of @p stride bytes holds 4 · copies + 1 bytes per
 *  block, and the rest stays zero. */
NUMKONG_INLINE void nk_dots_pack_scales_ue4m3_f32_serial_(nk_u8_t const *source, nk_size_t blocks, nk_u8_t *destination,
                                                          nk_size_t stride, nk_f32_t lift, nk_size_t copies) {
    nk_size_t const padded_blocks = stride / (4 * copies + 1);
    nk_f32_t *scales = (nk_f32_t *)destination;
    nk_u8_t *codes = destination + padded_blocks * copies * sizeof(nk_f32_t);
    for (nk_size_t block = 0; block != padded_blocks; ++block) {
        nk_u8_t const code = block < blocks ? source[block] : 0;
        nk_f32_t scale;
        nk_ue4m3_to_f32_serial_(&code, &scale);
        for (nk_size_t copy = 0; copy != copies; ++copy) scales[block * copies + copy] = lift * scale;
        codes[block] = code;
    }
}

/** Writes @p blocks UE8M0 scales as F32 relative to @p base, laid out as
 *  @c nk_dots_pack_scales_ue4m3_f32_serial_ lays out UE4M3 ones. */
NUMKONG_INLINE void nk_dots_pack_scales_ue8m0_f32_serial_(nk_u8_t const *source, nk_size_t blocks, nk_u8_t *destination,
                                                          nk_size_t stride, nk_i32_t base, nk_f32_t lift,
                                                          nk_size_t copies) {
    nk_size_t const padded_blocks = stride / (4 * copies + 1);
    nk_f32_t *scales = (nk_f32_t *)destination;
    nk_u8_t *codes = destination + padded_blocks * copies * sizeof(nk_f32_t);
    for (nk_size_t block = 0; block != padded_blocks; ++block) {
        nk_u8_t const code = block < blocks ? source[block] : 0;
        nk_f32_t const scale = lift * nk_relative_ue8m0_to_f32_serial_(code, base);
        for (nk_size_t copy = 0; copy != copies; ++copy) scales[block * copies + copy] = scale;
        codes[block] = code;
    }
}

/** Reads @p count packed lines: their @p bases as half their norms' exponents, their @p spreads
 *  from their packed UE8M0 @p codes, @p stride bytes apart and @p blocks long, which rebasing
 *  leaves unchanged, or zero when @p codes is null, and their @p exponents and @p norms with the
 *  tensor @p factor applied; returns the largest spread. */
NUMKONG_INLINE nk_i32_t nk_dots_lines_read_serial_(nk_dot_wide_sum_t const *lines, nk_u8_t const *codes,
                                                   nk_size_t stride, nk_size_t blocks, nk_size_t count,
                                                   nk_dots_tensor_factor_t factor, nk_i32_t *spreads, nk_i32_t *bases,
                                                   nk_i32_t *exponents, nk_f32_t *norms) {
    nk_i32_t spread_max = 0;
    for (nk_size_t index = 0; index != count; ++index) {
        nk_i32_t spread = 0;
        if (codes) nk_dots_scaled_base_serial_(codes + index * stride, blocks, &spread);
        nk_i32_t const base = lines[index].exponent / 2;
        spreads[index] = spread, bases[index] = base;
        exponents[index] = base + factor.exponent / 2, norms[index] = lines[index].sum * factor.mantissa;
        spread_max = spread > spread_max ? spread : spread_max;
    }
    return spread_max;
}

/** Scans the UE8M0 scales of @p count lines, @p stride bytes apart and @p blocks long, into their
 *  @p bases, zero for raw lines past the encoding window or unless @p rebased, their @p spreads,
 *  and @p exponents with the tensor @p factor's half power; returns the largest spread. */
NUMKONG_INLINE nk_i32_t nk_dots_lines_scan_serial_(nk_u8_t const *scales, nk_size_t stride, nk_size_t blocks,
                                                   int rebased, nk_size_t count, nk_dots_tensor_factor_t factor,
                                                   nk_i32_t *bases, nk_i32_t *spreads, nk_i32_t *exponents) {
    nk_i32_t spread_max = 0;
    for (nk_size_t index = 0; index != count; ++index) {
        nk_i32_t spread = 0;
        nk_i32_t const base = rebased ? nk_dots_scaled_base_serial_(scales + index * stride, blocks, &spread) : 0;
        bases[index] = spread > nk_dots_scaled_spread_k ? 0 : base, spreads[index] = spread;
        exponents[index] = bases[index] + factor.exponent / 2;
        spread_max = spread > spread_max ? spread : spread_max;
    }
    return spread_max;
}

/** Decodes @p count one-byte scales at @p codes, a multiple of 16, into the F32 slots ending at
 *  @p end, last block first, as @c nk_f32_staged_scale_ reads them; UE8M0 codes are rebased by
 *  @p base first, 0x00 and 0xFF kept. */
NUMKONG_INLINE void nk_dots_scales_to_f32_serial_(nk_block_scaled_format_t format, nk_u8_t const *codes,
                                                  nk_size_t count, nk_i32_t base, nk_u8_t *end) {
    nk_f32_t *scales = (nk_f32_t *)end;
    for (nk_size_t block = 0; block != count; ++block) {
        nk_u8_t const code = codes[block];
        nk_u8_t const rebased = code == 0 || code == 0xFF ? code : (nk_u8_t)(code - base);
        if (format.scale_dtype == nk_ue4m3_k) nk_ue4m3_to_f32_serial_(&code, scales - 1 - block);
        else nk_ue8m0_to_f32_serial_(&rebased, scales - 1 - block);
    }
}

/** Prepares @p count squared norms once per line for scaled kernels with @c prepare_norms, whose
 *  finishers read prepared lines, such as @c nk_angular_f32x4_from_prepared_serial_: each becomes
 *  its inverse square root, a zero norm infinity, and a NaN stays a NaN. */
NUMKONG_INLINE void nk_dots_norms_prepare_serial_(nk_f32_t *norms, nk_size_t count) {
    for (nk_size_t index = 0; index != count; ++index)
        norms[index] = norms[index] == 0 ? NUMKONG_F32_INF : nk_rsqrt_f32_serial_(norms[index]);
}

/** Stages @p rows one-byte scale rows of @p blocks blocks, @p source_stride apart, as the scaled
 *  kernels' stage helper does, copying their F32 scales from blocks @p first on of @p table rows,
 *  @p table_blocks long, instead of decoding them; @p first is a multiple of 4, so either decoder's
 *  layout copies whole. */
NUMKONG_INLINE nk_u8_t const *nk_dots_stage_scales_tabled_serial_(nk_u8_t const *source, nk_size_t source_stride,
                                                                  nk_size_t blocks, nk_size_t rows,
                                                                  nk_f32_t const *table, nk_size_t table_blocks,
                                                                  nk_size_t first, nk_u8_t *staged,
                                                                  nk_size_t *staged_stride) {
    nk_size_t const stride = nk_size_round_up_to_multiple_(blocks * 5, 4);
    *staged_stride = stride;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_u8_t *bytes = staged + row * stride + blocks * 4;
        nk_f32_t const *row_end = table + (row + 1) * table_blocks;
        nk_copy_bytes_(bytes - blocks * 4, row_end - first - blocks, blocks * 4);
        nk_copy_bytes_(bytes, source + row * source_stride, blocks);
    }
    return staged + blocks * 4;
}

/** Writes @p blocks UE8M0 scales rebased to the line @p base, one byte each: zero stays 0, 0xFF
 *  stays 0xFF, and raw lines pass base 0. The rest of the @p stride-byte row stays zero. */
NUMKONG_INLINE void nk_dots_pack_scales_rebased_ue8m0_serial_(nk_u8_t const *source, nk_size_t blocks,
                                                              nk_u8_t *destination, nk_size_t stride, nk_i32_t base) {
    for (nk_size_t block = 0; block != stride; ++block) {
        nk_u8_t const code = block < blocks ? source[block] : 0;
        destination[block] = code == 0 || code == 0xFF ? code : (nk_u8_t)(code - base);
    }
}

/*  Serial block-scaled packs and panels keep raw codes and one scale byte per block: UE4M3 raw,
 *  UE8M0 rebased to the line. Loaders decode one 16-value step into exact F32 once, which a 4×4
 *  tile reuses across 4 partners. */

/** 16 decoded values of one step, and their block's scale. */
typedef struct nk_dot_operand_scaled_f32x16_serial_t {
    nk_b512_vec_t values;
    nk_f32_t scale;
} nk_dot_operand_scaled_f32x16_serial_t;

/** Exact step partials times exact scale products, summed in F32 relative to the bases. */
typedef struct nk_dot_state_scaled_f32_serial_t {
    nk_f32_t sum;
} nk_dot_state_scaled_f32_serial_t;

/** Starts a sum at @p seed, the raw partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_init_scaled_f32_serial_(nk_dot_state_scaled_f32_serial_t *state, nk_f32_t seed) {
    state->sum = seed;
}

NUMKONG_INLINE void nk_dot_reduce_scaled_f32_serial_(                                                 //
    nk_dot_state_scaled_f32_serial_t const *state_a, nk_dot_state_scaled_f32_serial_t const *state_b, //
    nk_dot_state_scaled_f32_serial_t const *state_c, nk_dot_state_scaled_f32_serial_t const *state_d, //
    nk_b128_vec_t *result) {
    result->f32s[0] = state_a->sum, result->f32s[1] = state_b->sum;
    result->f32s[2] = state_c->sum, result->f32s[3] = state_d->sum;
}

/*  Loaders of one 16-value step of a pack or panel, @p offset in dims: codes decoded once into
 *  exact F32, and the block's scale as the kernels staged it. */

NUMKONG_INLINE void nk_load_scaled_nvfp4x16_serial_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                    nk_dot_operand_scaled_f32x16_serial_t *operand) {
    for (nk_size_t index = 0; index != 16; ++index)
        operand->values.f32s[index] = nk_e2m1_load_f32_serial_((nk_u8_t const *)values, offset + index);
    operand->scale = nk_f32_staged_scale_(scales, offset / 16);
}

NUMKONG_INLINE void nk_load_scaled_mxfp4x16_serial_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                    nk_dot_operand_scaled_f32x16_serial_t *operand) {
    for (nk_size_t index = 0; index != 16; ++index)
        operand->values.f32s[index] = nk_e2m1_load_f32_serial_((nk_u8_t const *)values, offset + index);
    operand->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_mxfp6e2m3x16_serial_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                        nk_dot_operand_scaled_f32x16_serial_t *operand) {
    for (nk_size_t index = 0; index != 16; ++index)
        operand->values.f32s[index] = nk_e2m3_load_f32_serial_((nk_u8_t const *)values, offset + index);
    operand->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_mxfp6e3m2x16_serial_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                        nk_dot_operand_scaled_f32x16_serial_t *operand) {
    for (nk_size_t index = 0; index != 16; ++index)
        operand->values.f32s[index] = nk_e3m2_load_f32_serial_((nk_u8_t const *)values, offset + index);
    operand->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_mxfp8e4m3x16_serial_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                        nk_dot_operand_scaled_f32x16_serial_t *operand) {
    for (nk_size_t index = 0; index != 16; ++index)
        operand->values.f32s[index] = nk_e4m3_load_f32_serial_((nk_u8_t const *)values, offset + index);
    operand->scale = nk_f32_staged_scale_(scales, offset / 32);
}

NUMKONG_INLINE void nk_load_scaled_mxfp8e5m2x16_serial_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                        nk_dot_operand_scaled_f32x16_serial_t *operand) {
    for (nk_size_t index = 0; index != 16; ++index)
        operand->values.f32s[index] = nk_e5m2_load_f32_serial_((nk_u8_t const *)values, offset + index);
    operand->scale = nk_f32_staged_scale_(scales, offset / 32);
}

/** Exact products summed in F32: exactly for E2M1, E2M3 and E3M2, whose block sums stay under 2²⁴
 *  of their products' step; each scale product is exact too, so one rounding per step. NaNs and
 *  infinities propagate, and a zero scale turns them into NaN. */
NUMKONG_INLINE void nk_dot_update_scaled_f32x16_serial_(nk_dot_state_scaled_f32_serial_t *state,
                                                        nk_dot_operand_scaled_f32x16_serial_t a,
                                                        nk_dot_operand_scaled_f32x16_serial_t b) {
    nk_f32_t const *a_values = a.values.f32s, *b_values = b.values.f32s;
    nk_f32_t sum0 = a_values[0] * b_values[0], sum1 = a_values[1] * b_values[1];
    nk_f32_t sum2 = a_values[2] * b_values[2], sum3 = a_values[3] * b_values[3];
    sum0 += a_values[4] * b_values[4], sum1 += a_values[5] * b_values[5];
    sum2 += a_values[6] * b_values[6], sum3 += a_values[7] * b_values[7];
    sum0 += a_values[8] * b_values[8], sum1 += a_values[9] * b_values[9];
    sum2 += a_values[10] * b_values[10], sum3 += a_values[11] * b_values[11];
    sum0 += a_values[12] * b_values[12], sum1 += a_values[13] * b_values[13];
    sum2 += a_values[14] * b_values[14], sum3 += a_values[15] * b_values[15];
    state->sum += ((sum0 + sum1) + (sum2 + sum3)) * (a.scale * b.scale);
}

/*  Finishers of four relative sums, shaped like @c nk_dot_f32x4_from_relative_neon_: lane i's dot
 *  is values[i] · mantissa · 2^(row_exponent + column_exponents[i]), and its squared norms are
 *  row_norm · 4^row_exponent and column_norms[i] · 4^column_exponents[i]. */

NUMKONG_INLINE void nk_dot_f32x4_from_relative_serial_(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t row_exponent,
                                                       nk_i32_t const *column_exponents, nk_f32_t row_norm,
                                                       nk_f32_t const *column_norms) {
    nk_unused_(row_norm), nk_unused_(column_norms);
    for (nk_size_t lane = 0; lane != 4; ++lane)
        values->f32s[lane] = nk_scale_f32_serial_(values->f32s[lane] * mantissa, row_exponent + column_exponents[lane]);
}

/** Angular distances from relative dots and prepared lines, the inverse square roots of their
 *  squared norms, whose exponents cancel: 0 for two zero vectors, 1 for a zero dot, else one fused
 *  step per cell, clamped at zero; NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_prepared_serial_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                           nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                           nk_f32_t row_inverse, nk_f32_t const *column_inverses) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    nk_f32_t const row_factor = mantissa * row_inverse;
    nk_f32_t const empty = row_inverse == NUMKONG_F32_INF ? 0 : 1;
    for (nk_size_t lane = 0; lane != 4; ++lane) {
        nk_f32_t const dot = values->f32s[lane];
        nk_f32_t const angular = 1 - dot * row_factor * column_inverses[lane];
        nk_f32_t const zero_dot = column_inverses[lane] == NUMKONG_F32_INF ? empty : 1;
        values->f32s[lane] = dot == 0 ? zero_dot : angular < 0 ? 0 : angular;
    }
}

/** A squared norm as a mantissa in [1, 4) times four to the power of @p halves; zeros, NaNs and
 *  infinities stay themselves at zero halves. */
NUMKONG_INLINE nk_f32_t nk_f32_split_square_serial_(nk_f32_t square, nk_i32_t *halves) {
    nk_i32_t exponent;
    nk_f32_t const mantissa = nk_split_f32_serial_(square, &exponent);
    *halves = exponent >> 1;
    return exponent & 1 ? mantissa * 2 : mantissa;
}

/** Euclidean distances from dots over the leading squared norm's even power of two, clamped at
 *  zero, with the root scaled back by half that power, as @c nk_euclidean_f32x4_from_relative_neon_
 *  finishes them; a vector against itself gives zero, and NaNs propagate. */
NUMKONG_INLINE void nk_euclidean_f32x4_from_relative_serial_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                             nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                             nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_i32_t row_halves;
    nk_f32_t const row_mantissa = nk_f32_split_square_serial_(row_norm, &row_halves);
    nk_i32_t const row_power = row_norm == 0 ? -(1 << 20) : 2 * (row_exponent + row_halves);
    for (nk_size_t lane = 0; lane != 4; ++lane) {
        nk_i32_t column_halves;
        nk_f32_t const column_mantissa = nk_f32_split_square_serial_(column_norms[lane], &column_halves);
        nk_i32_t const column_power = column_norms[lane] == 0 ? -(1 << 20)
                                                              : 2 * (column_exponents[lane] + column_halves);
        nk_i32_t const top = row_power > column_power ? row_power : column_power;
        nk_i32_t const mean_shift = ((row_power + column_power) >> 1) - top;
        nk_f32_t const row_term = nk_scale_f32_serial_(row_mantissa, row_power - top);
        nk_f32_t const column_term = nk_scale_f32_serial_(column_mantissa, column_power - top);
        nk_f32_t const dot_term = nk_scale_f32_serial_(values->f32s[lane] * (2 * mantissa),
                                                       mean_shift - row_halves - column_halves);
        nk_f32_t squares = row_term + column_term - dot_term;
        squares = squares != squares ? squares : squares > 0 ? squares : 0;
        values->f32s[lane] = nk_scale_f32_serial_(nk_sqrt_f32_serial_(squares), top >> 1);
    }
}

/*  Norm helpers that @c nk_define_dots_pack_ uses to append per-column norms to packed buffers.
 *  Each computes the norm, sum-of-squares or popcount, of a row whose values sit @p stride bytes
 *  apart with the serial reduction, which every packing capability shares. */
NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f64_serial_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_reduce_moments_strided_f64_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f64_t nk_dots_sumsq_f32_serial_(nk_f32_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_reduce_moments_strided_f32_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_f16_serial_(nk_f16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_strided_f16_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_bf16_serial_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_strided_bf16_serial_(data, count, stride, &sum, &sumsq);
    nk_reduce_moments_recompute_bf16_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e4m3_serial_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_strided_e4m3_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e5m2_serial_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_strided_e5m2_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m3_serial_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_strided_e2m3_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m1_serial_(nk_e2m1x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_strided_e2m1_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e3m2_serial_(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_strided_e3m2_serial_(data, count, stride, &sum, &sumsq);
    return sumsq;
}
NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i8_serial_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_reduce_moments_strided_i8_serial_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}
NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u8_serial_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_reduce_moments_strided_u8_serial_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}
NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i4_serial_(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_reduce_moments_strided_i4_serial_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}
NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u4_serial_(nk_u4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_reduce_moments_strided_u4_serial_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}
NUMKONG_INLINE nk_u32_t nk_dots_sum_u1_serial_(nk_u1x8_t const *data, nk_size_t count_bits, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_reduce_moments_strided_u1_serial_(data, count_bits, stride, &sum, &sumsq);
    return (nk_u32_t)sum;
}

/*  Combined moment trampolines for compensated GEMM, each computing a sum and a norm, the sum of
 *  squares, of a row whose values sit @p stride bytes apart, in a single @c nk_reduce_moments_*
 *  call for @c nk_define_dots_pack_compensated_ to store both in the packed buffer. */
NUMKONG_INLINE void nk_dots_moments_i8_serial_(nk_i8_t const *data, nk_size_t count, nk_size_t stride, nk_i32_t *sum,
                                               nk_u32_t *norm) {
    nk_i64_t s;
    nk_u64_t sq;
    nk_reduce_moments_strided_i8_serial_(data, count, stride, &s, &sq);
    *sum = (nk_i32_t)s;
    *norm = (nk_u32_t)sq;
}
NUMKONG_INLINE void nk_dots_moments_u8_serial_(nk_u8_t const *data, nk_size_t count, nk_size_t stride, nk_u32_t *sum,
                                               nk_u32_t *norm) {
    nk_u64_t s, sq;
    nk_reduce_moments_strided_u8_serial_(data, count, stride, &s, &sq);
    *sum = (nk_u32_t)s;
    *norm = (nk_u32_t)sq;
}
NUMKONG_INLINE void nk_dots_moments_i4_serial_(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride, nk_i32_t *sum,
                                               nk_u32_t *norm) {
    nk_i64_t s;
    nk_u64_t sq;
    nk_reduce_moments_strided_i4_serial_(data, count, stride, &s, &sq);
    *sum = (nk_i32_t)s;
    *norm = (nk_u32_t)sq;
}

/** Byte offsets of the parts that follow a pack's header and padded rows. */
typedef struct nk_dots_pack_layout_t {

    /** Values from one padded row to the next. */
    nk_size_t values_stride;

    /** Side data, @c scales_stride bytes a row: the block scales, which precede the norms, or the
     *  32-bit sums of compensated packs, which follow them. */
    nk_size_t scales_offset, scales_stride;

    /** One norm per row, or one @c nk_dot_wide_sum_t for block-scaled dtypes. */
    nk_size_t norms_offset, norm_bytes;

    /** Bytes of the whole pack. */
    nk_size_t bytes;
} nk_dots_pack_layout_t;

/** The layout of a pack of @p columns rows of @p depth dimensions, padded as
 *  @c nk_dots_padded_values_serial_ pads @p value_bytes values, with scales for every
 *  @p block_size dimensions, @p norm_bytes per norm and @p sum_bytes per row; plain dtypes pass a
 *  zero block size, and only compensated packs keep sums. */
NUMKONG_INLINE nk_dots_pack_layout_t nk_dots_pack_layout_serial_(nk_size_t columns, nk_size_t depth,
                                                                 nk_size_t block_size, nk_size_t depth_simd_dimensions,
                                                                 nk_size_t dimensions_per_value, nk_size_t value_bytes,
                                                                 nk_size_t norm_bytes, nk_size_t sum_bytes) {
    nk_dots_pack_layout_t layout;
    layout.values_stride = nk_dots_padded_values_serial_(depth, depth_simd_dimensions, dimensions_per_value,
                                                         value_bytes);
    layout.scales_stride = block_size ? nk_size_round_up_to_multiple_(depth / block_size, 16) : sum_bytes;
    layout.norm_bytes = norm_bytes;
    nk_size_t const rows_end = sizeof(nk_dots_packed_buffer_header_t) + columns * layout.values_stride * value_bytes;
    layout.scales_offset = rows_end + (block_size ? 0 : columns * norm_bytes);
    layout.norms_offset = rows_end + (block_size ? columns * layout.scales_stride : 0);
    layout.bytes = rows_end + columns * (layout.scales_stride + norm_bytes);
    return layout;
}

/** Writes the header of a pack of @p layout, whose windows of columns all share it. */
NUMKONG_INLINE void nk_dots_pack_header_serial_(void *b_packed, nk_size_t columns, nk_size_t depth,
                                                nk_size_t block_size, nk_f32_t const *tensor_scale,
                                                nk_dots_pack_layout_t layout) {
    nk_dots_packed_buffer_header_t header = {0};
    header.column_count = (nk_u32_t)columns;
    header.depth_dimensions = (nk_u32_t)depth;
    header.depth_padded_values = (nk_u32_t)layout.values_stride;
    header.scales_stride = block_size ? (nk_u32_t)layout.scales_stride : 0;
    header.tensor_scale = nk_dots_tensor_scale_serial_(tensor_scale);
    header.norms_offset = (nk_u32_t)layout.norms_offset;
    nk_copy_bytes_(b_packed, &header, sizeof(header));
}

/** The exponent packs and panels rebase the @p blocks UE8M0 scales at @p codes by, zero for lines
 *  past the encoding window; @p spread receives their spread. */
NUMKONG_INLINE nk_i32_t nk_dots_scales_base_serial_(nk_u8_t const *codes, nk_size_t blocks, nk_i32_t *spread) {
    nk_i32_t const base = nk_dots_scaled_base_serial_(codes, blocks, spread);
    return *spread > nk_dots_scaled_spread_k ? 0 : base;
}

/**
 *  @brief Generates the packer of one dtype on one capability, for the rows of B or a panel of A.
 *
 *  Packs rows [rows_begin, rows_end) of @c source over dimensions [depth_first, depth_first +
 *  depth) into zero-padded rows of @c values_stride values. Block-scaled rows also get a scale row
 *  of @c scales_stride bytes, rebased by @c bases[row - rows_begin]. Unless @c norms is null, it
 *  receives each squared norm, relative for block-scaled rows to four to the power of their base,
 *  and beside twice that base as its exponent.
 *
 *  @param[in] pack_fn Full name of the function to define.
 *  @param[in] load_fn void fn(input_type const *, vec_type *), converting to the packed type.
 *  @param[in] pack_scales_fn Writer of a scale row, like @c nk_dots_pack_scales_bytes_serial_.
 *  @param[in] sumsq_fn norm_type fn(input_type const *, nk_size_t depth, nk_size_t stride).
 *  @param[in] simd_width Values per load and store.
 */
#define nk_define_dots_pack_(pack_fn, dtype, input_type, packed_type, norm_type, vec_type, load_fn, partial_load_fn, \
                             store_fn, partial_store_fn, pack_scales_fn, sumsq_fn, simd_width, dimensions_per_value) \
    NUMKONG_OUTLINED void pack_fn(nk_dots_operand_t source, nk_size_t source_stride, nk_size_t rows_begin,           \
                                  nk_size_t rows_end, nk_size_t depth_first, nk_size_t depth, nk_i32_t const *bases, \
                                  packed_type *values, nk_size_t values_stride, nk_u8_t *scales,                     \
                                  nk_size_t scales_stride, void *norms) {                                            \
        nk_block_scaled_format_t const format = nk_block_scaled_format_of_dtype(dtype);                              \
        nk_size_t const blocks = nk_dots_scale_blocks_serial_(dtype, depth);                                         \
        norm_type *row_norms = (norm_type *)norms;                                                                   \
        nk_dot_wide_sum_t *row_lines = (nk_dot_wide_sum_t *)norms;                                                   \
        nk_size_t const depth_values = depth / (dimensions_per_value), values_left = depth_values % (simd_width);    \
        nk_size_t const values_full = depth_values - values_left;                                                    \
        for (nk_size_t row = rows_begin; row < rows_end; ++row) {                                                    \
            input_type const *source_row = (input_type const *)nk_advance_bytes_const_(source.elements,              \
                                                                                       row * source_stride) +        \
                                           depth_first / (dimensions_per_value);                                     \
            packed_type *values_row = values + (row - rows_begin) * values_stride;                                   \
            for (nk_size_t value = 0; value < values_full; value += (simd_width)) {                                  \
                vec_type vec;                                                                                        \
                load_fn(source_row + value, &vec);                                                                   \
                store_fn(&vec, values_row + value);                                                                  \
            }                                                                                                        \
            /* Zero the padding first: a tail store may spill decoded values past the depth */                       \
            for (nk_size_t pad = depth_values; pad < values_stride; ++pad) values_row[pad] = 0;                      \
            if (values_left) {                                                                                       \
                vec_type vec;                                                                                        \
                partial_load_fn(source_row + values_full, &vec, values_left);                                        \
                partial_store_fn(&vec, values_row + values_full, values_left);                                       \
            }                                                                                                        \
            if (!format.block_size && norms)                                                                         \
                row_norms[row - rows_begin] = sumsq_fn(source_row, depth, sizeof(input_type));                       \
            if (!format.block_size) continue;                                                                        \
            nk_i32_t const base = bases[row - rows_begin];                                                           \
            nk_u8_t const *codes = source.scales + row * source.scales_stride +                                      \
                                   nk_dots_scale_blocks_serial_(dtype, depth_first);                                 \
            pack_scales_fn(codes, blocks, scales + (row - rows_begin) * scales_stride, scales_stride, base);         \
            nk_dot_wide_sum_t line = {0, 0};                                                                         \
            for (nk_size_t block = 0; norms && block != blocks; ++block) {                                           \
                nk_i32_t exponent;                                                                                   \
                nk_f32_t const mantissa = format.scale_dtype == nk_ue4m3_k                                           \
                                              ? nk_ue4m3_split_serial_(codes[block], &exponent)                      \
                                              : nk_ue8m0_split_serial_(codes[block], &exponent);                     \
                nk_f32_t const block_sumsq = (nk_f32_t)sumsq_fn(                                                     \
                    source_row + block * format.block_size / (dimensions_per_value), format.block_size,              \
                    sizeof(input_type));                                                                             \
                nk_dot_wide_add_serial_(&line, block_sumsq * mantissa * mantissa, 2 * exponent);                     \
            }                                                                                                        \
            /* Never normalized: readers take the base back as half the exponent */                                  \
            line.sum = nk_scale_f32_serial_(line.sum, line.exponent - 2 * base), line.exponent = 2 * base;           \
            if (norms) row_lines[row - rows_begin] = line;                                                           \
        }                                                                                                            \
    }

/**
 *  @brief Like @c nk_define_dots_pack_ for plain integers whose finalizers correct by the sum of
 *      each packed row, which @c scales receives.
 *
 *  @param[in] moments_fn void fn(input_type const *, nk_size_t depth, nk_size_t stride, sum_type *,
 *      nk_u32_t *), the sum and squared norm of a row in one pass.
 */
#define nk_define_dots_pack_compensated_(pack_fn, input_type, packed_type, sum_type, vec_type, load_fn,              \
                                         partial_load_fn, store_fn, partial_store_fn, moments_fn, simd_width,        \
                                         dimensions_per_value)                                                       \
    NUMKONG_OUTLINED void pack_fn(nk_dots_operand_t source, nk_size_t source_stride, nk_size_t rows_begin,           \
                                  nk_size_t rows_end, nk_size_t depth_first, nk_size_t depth, nk_i32_t const *bases, \
                                  packed_type *values, nk_size_t values_stride, nk_u8_t *scales,                     \
                                  nk_size_t scales_stride, void *norms) {                                            \
        nk_unused_(bases);                                                                                           \
        nk_u32_t *row_norms = (nk_u32_t *)norms;                                                                     \
        nk_size_t const depth_values = depth / (dimensions_per_value), values_left = depth_values % (simd_width);    \
        nk_size_t const values_full = depth_values - values_left;                                                    \
        for (nk_size_t row = rows_begin; row < rows_end; ++row) {                                                    \
            input_type const *source_row = (input_type const *)nk_advance_bytes_const_(source.elements,              \
                                                                                       row * source_stride) +        \
                                           depth_first / (dimensions_per_value);                                     \
            packed_type *values_row = values + (row - rows_begin) * values_stride;                                   \
            for (nk_size_t value = 0; value < values_full; value += (simd_width)) {                                  \
                vec_type vec;                                                                                        \
                load_fn(source_row + value, &vec);                                                                   \
                store_fn(&vec, values_row + value);                                                                  \
            }                                                                                                        \
            for (nk_size_t pad = depth_values; pad < values_stride; ++pad) values_row[pad] = 0;                      \
            if (values_left) {                                                                                       \
                vec_type vec;                                                                                        \
                partial_load_fn(source_row + values_full, &vec, values_left);                                        \
                partial_store_fn(&vec, values_row + values_full, values_left);                                       \
            }                                                                                                        \
            moments_fn(source_row, depth, sizeof(input_type),                                                        \
                       (sum_type *)(scales + (row - rows_begin) * scales_stride), row_norms + (row - rows_begin));   \
        }                                                                                                            \
    }

/**
 *  @brief Generates the public pack size, packed shape and pack of one dtype on one capability.
 *
 *  @param[in] norm_type Type of a plain norm, unused for block-scaled dtypes.
 *  @param[in] pack_fn Made by @c nk_define_dots_pack_ or @c nk_define_dots_pack_compensated_.
 *  @param[in] sum_bytes Bytes of the row sums a compensated pack keeps, else zero.
 */
#define nk_define_dots_pack_entries_(input_type_name, isa_suffix, packed_type, norm_type, pack_fn,                    \
                                     depth_simd_dimensions, dimensions_per_value, sum_bytes)                          \
    NUMKONG_API nk_status_t nk_dots_pack_size_##input_type_name##_##isa_suffix(nk_size_t columns, nk_size_t depth,    \
                                                                               nk_workspace_t *workspace) {           \
        nk_assert_(depth % (dimensions_per_value) == 0);                                                              \
        nk_size_t const block_size = nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size,            \
                        norm_bytes = block_size ? sizeof(nk_dot_wide_sum_t) : sizeof(norm_type);                      \
        nk_dots_pack_layout_t const layout = nk_dots_pack_layout_serial_(columns, depth, block_size,                  \
                                                                         depth_simd_dimensions, dimensions_per_value, \
                                                                         sizeof(packed_type), norm_bytes, sum_bytes); \
        return nk_workspace_fill_pack_(workspace, &layout.bytes, nk_success_k);                                       \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_dots_packed_shape_##input_type_name##_##isa_suffix(                                    \
        void const *b_packed, nk_size_t *columns, nk_size_t *depth, nk_stream_t stream) {                             \
        if (stream) return nk_device_memory_mismatch_k;                                                               \
        return nk_dots_packed_shape_(b_packed, columns, depth);                                                       \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_dots_pack_##input_type_name##_##isa_suffix(                                            \
        nk_dots_operand_##input_type_name##_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,       \
        void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {                         \
        if (stream) return nk_device_memory_mismatch_k;                                                               \
        nk_assert_(depth % (dimensions_per_value) == 0 &&                                                             \
                   nk_dots_whole_blocks_serial_(nk_##input_type_name##_k, depth));                                    \
        nk_dots_operand_t const source = nk_dots_operand_serial_(                                                     \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k), b, b_stride);                                  \
        int const rebased = nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).scale_dtype == nk_ue8m0_k;      \
        nk_size_t const block_size = nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size,            \
                        norm_bytes = block_size ? sizeof(nk_dot_wide_sum_t) : sizeof(norm_type);                      \
        nk_dots_pack_layout_t const layout = nk_dots_pack_layout_serial_(columns, depth, block_size,                  \
                                                                         depth_simd_dimensions, dimensions_per_value, \
                                                                         sizeof(packed_type), norm_bytes, sum_bytes); \
        packed_type *values = (packed_type *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));     \
        nk_u8_t *scales = (nk_u8_t *)nk_advance_bytes_(b_packed, layout.scales_offset);                               \
        if (columns_begin == 0)                                                                                       \
            nk_dots_pack_header_serial_(b_packed, columns, depth, block_size, source.tensor_scale, layout);           \
        for (nk_size_t column = columns_begin; column < columns_end; ++column) {                                      \
            nk_i32_t spread;                                                                                          \
            nk_i32_t const base = rebased                                                                             \
                                      ? nk_dots_scales_base_serial_(                                                  \
                                            source.scales + column * source.scales_stride,                            \
                                            nk_dots_scale_blocks_serial_(nk_##input_type_name##_k, depth), &spread)   \
                                      : 0;                                                                            \
            pack_fn(source, b_stride, column, column + 1, 0, depth, &base, values + column * layout.values_stride,    \
                    layout.values_stride, scales + column * layout.scales_stride, layout.scales_stride,               \
                    nk_advance_bytes_(b_packed, layout.norms_offset + column * layout.norm_bytes));                   \
        }                                                                                                             \
        return nk_success_k;                                                                                          \
    }

/** The most rows and columns a register tile takes, though never both at once. */
enum { nk_dots_tile_rows_k = 4, nk_dots_tile_columns_k = 8 };

/**
 *  @brief Generates the register tile of one dtype on one capability, for A × Bᵀ or A × Aᵀ.
 *
 *  Computes @c rows by @c columns cells of C, up to 4 × 4 or 1 × 8, over the whole depth, with the
 *  accumulators in registers. Callers pass @c rows, @c columns and @c diagonal as constants, so the
 *  compiler folds each shape into its own loop. The tile stops at @c columns_left, as the products
 *  past it would be thrown away, and a @c diagonal tile leaves the cells below the diagonal alone.
 *  Both strides are in bytes, and @c b_sums is for compensated tiles.
 *
 *  @param[in] tile_fn Full name of the function to define.
 *  @param[in] init_fn void fn(state_type *).
 *  @param[in] load_a_fn void fn(input_type const *, vec_type *).
 *  @param[in] partial_load_a_fn void fn(input_type const *, vec_type *, nk_size_t dimensions).
 *  @param[in] load_b_fn void fn(packed_type const *, vec_type *).
 *  @param[in] update_fn void fn(state_type *, vec_type a, vec_type b, nk_size_t depth_offset,
 *      nk_size_t active_dimensions).
 *  @param[in] finalize_fn void fn(state_type const * × 4, nk_size_t depth, result_vec_type *).
 *  @param[in] store_fn void fn(result_vec_type const *, void *).
 *  @param[in] depth_simd_dimensions Dimensions per depth step, 8 for F32 on AVX2.
 *  @param[in] dimensions_per_value Dimensions per stored value, 2 for I4x2 and 8 for U1x8.
 *
 *  Drivers choose the rows as @c register_rows. Four is the default, as every converted operand
 *  then serves four products. Where converting takes an instruction at most, as for I8, U8 and U1,
 *  CPUs with 16 vector registers take as many rows as fit them with a vector of B and the update's
 *  constants: 3 on Haswell and Sierra, 2 on Alder. Serial tiles take 2 to stay small, and 4 for the
 *  packed products that 2 slow down.
 */
#define nk_define_dots_tile_(tile_fn, input_type, packed_type, result_type, vec_type, state_type, result_vec_type,    \
                             init_fn, load_a_fn, partial_load_a_fn, load_b_fn, partial_load_b_fn, update_fn,          \
                             finalize_fn, store_fn, depth_simd_dimensions, dimensions_per_value)                      \
    NUMKONG_INLINE void tile_fn(input_type const *a, nk_size_t a_stride, packed_type const *b, nk_size_t b_stride,    \
                                result_type const *b_sums, nk_size_t depth, nk_size_t rows, nk_size_t columns,        \
                                int diagonal, result_type *c, nk_size_t c_stride, nk_size_t columns_left) {           \
        nk_unused_(b_sums);                                                                                           \
        nk_assert_(depth % (dimensions_per_value) == 0);                                                              \
        nk_size_t const depth_step = (depth_simd_dimensions) / (dimensions_per_value);                                \
        nk_size_t const depth_full = depth / (depth_simd_dimensions) * depth_step;                                    \
        nk_size_t const dimensions_left = depth % (depth_simd_dimensions);                                            \
        input_type const *a_rows[nk_dots_tile_rows_k];                                                                \
        packed_type const *b_columns[nk_dots_tile_columns_k];                                                         \
        nk_align_(64) state_type states[nk_dots_tile_rows_k][nk_dots_tile_columns_k];                                 \
        _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row != nk_dots_tile_rows_k; ++row)          \
            a_rows[row] = (input_type const *)nk_advance_bytes_const_(a, row < rows ? row * a_stride : 0);            \
        _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0; column != nk_dots_tile_columns_k;     \
                                                          ++column)                                                   \
            b_columns[column] = (packed_type const *)nk_advance_bytes_const_(                                         \
                b, column < nk_min_of_two(columns, columns_left) ? column * b_stride : 0);                            \
        /* A diagonal row finalizes four states from its own column on, the last ones empty */                        \
        _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row < rows; ++row)                          \
            _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0;                                   \
                                                              column < (diagonal ? row + 4 : columns); ++column)      \
                init_fn(&states[row][column]);                                                                        \
        for (nk_size_t value = 0; value < depth_full; value += depth_step) {                                          \
            /* One vector of B at a time leaves the registers to the sums. A is named, as GCC                         \
             * keeps an array of scalar unions in memory. */                                                          \
            vec_type a_0, a_1, a_2, a_3, b_vec;                                                                       \
            load_a_fn(a_rows[0] + value, &a_0);                                                                       \
            if (rows > 1) load_a_fn(a_rows[1] + value, &a_1);                                                         \
            if (rows > 2) load_a_fn(a_rows[2] + value, &a_2);                                                         \
            if (rows > 3) load_a_fn(a_rows[3] + value, &a_3);                                                         \
            _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0; column < columns; ++column) {     \
                if (column >= columns_left) break;                                                                    \
                load_b_fn(b_columns[column] + value, &b_vec);                                                         \
                update_fn(&states[0][column], a_0, b_vec, value * (dimensions_per_value), depth_simd_dimensions);     \
                if (rows > 1 && (!diagonal || column >= 1))                                                           \
                    update_fn(&states[1][column], a_1, b_vec, value * (dimensions_per_value), depth_simd_dimensions); \
                if (rows > 2 && (!diagonal || column >= 2))                                                           \
                    update_fn(&states[2][column], a_2, b_vec, value * (dimensions_per_value), depth_simd_dimensions); \
                if (rows > 3 && (!diagonal || column >= 3))                                                           \
                    update_fn(&states[3][column], a_3, b_vec, value * (dimensions_per_value), depth_simd_dimensions); \
            }                                                                                                         \
        }                                                                                                             \
        if (dimensions_left) {                                                                                        \
            /* The rolled loops index a copy, so the sums above still live in registers */                            \
            nk_align_(64) state_type sums[nk_dots_tile_rows_k][nk_dots_tile_columns_k];                               \
            vec_type a_vec, b_vecs[nk_dots_tile_columns_k];                                                           \
            _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row < rows; ++row)                      \
                _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = diagonal ? row : 0;              \
                                                                  column < columns; ++column)                         \
                    sums[row][column] = states[row][column];                                                          \
            for (nk_size_t column = 0; column < columns; ++column)                                                    \
                partial_load_b_fn(b_columns[column] + depth_full, &b_vecs[column], dimensions_left);                  \
            for (nk_size_t row = 0; row < rows; ++row) {                                                              \
                partial_load_a_fn(a_rows[row] + depth_full, &a_vec, dimensions_left);                                 \
                for (nk_size_t column = diagonal ? row : 0; column < columns; ++column)                               \
                    update_fn(&sums[row][column], a_vec, b_vecs[column], depth_full * (dimensions_per_value),         \
                              dimensions_left);                                                                       \
            }                                                                                                         \
            _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row < rows; ++row)                      \
                _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = diagonal ? row : 0;              \
                                                                  column < columns; ++column)                         \
                    states[row][column] = sums[row][column];                                                          \
        }                                                                                                             \
        /* Whole tiles store straight into C, partial and diagonal ones through a buffer */                           \
        nk_align_(64) result_type edge[nk_dots_tile_rows_k][nk_dots_tile_columns_k];                                  \
        int const whole = columns_left >= columns && !diagonal;                                                       \
        result_type *target = whole ? c : edge[0];                                                                    \
        nk_size_t const target_stride = whole ? c_stride : sizeof(edge[0]);                                           \
        _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row < rows; ++row)                          \
            _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0; column < columns; column += 4) {  \
            if (column >= columns_left) break;                                                                        \
            nk_size_t const first = diagonal ? row : column;                                                          \
            result_vec_type results;                                                                                  \
            finalize_fn(&states[row][first], &states[row][first + 1], &states[row][first + 2],                        \
                        &states[row][first + 3], depth, &results);                                                    \
            store_fn(&results, (result_type *)nk_advance_bytes_(target, row * target_stride) + first);                \
        }                                                                                                             \
        for (nk_size_t row = 0; row < rows && !whole; ++row) {                                                        \
            result_type *c_row = (result_type *)nk_advance_bytes_(c, row * c_stride);                                 \
            for (nk_size_t column = diagonal ? row : 0; column < nk_min_of_two(columns, columns_left); ++column)      \
                c_row[column] = edge[row][column];                                                                    \
        }                                                                                                             \
    }

/**
 *  @brief Like @c nk_define_dots_tile_ for plain integers whose accumulators are off by a multiple
 *      of each column's sum, which @c b_sums holds and the finalizer takes back.
 *
 *  @param[in] finalize_fn void fn(state_type const * × 4, nk_size_t depth, result_type a_sum,
 *      result_vec_type b_sums, result_vec_type *), whose @c a_sum no capability reads.
 *  @param[in] partial_load_sums_fn void fn(result_type const *, result_vec_type *, nk_size_t).
 */
#define nk_define_dots_tile_compensated_(tile_fn, input_type, packed_type, result_type, vec_type, state_type,         \
                                         result_vec_type, init_fn, load_a_fn, partial_load_a_fn, load_b_fn,           \
                                         partial_load_b_fn, update_fn, finalize_fn, store_fn, partial_load_sums_fn,   \
                                         depth_simd_dimensions, dimensions_per_value)                                 \
    NUMKONG_INLINE void tile_fn(input_type const *a, nk_size_t a_stride, packed_type const *b, nk_size_t b_stride,    \
                                result_type const *b_sums, nk_size_t depth, nk_size_t rows, nk_size_t columns,        \
                                int diagonal, result_type *c, nk_size_t c_stride, nk_size_t columns_left) {           \
        nk_assert_(depth % (dimensions_per_value) == 0);                                                              \
        nk_size_t const depth_step = (depth_simd_dimensions) / (dimensions_per_value);                                \
        nk_size_t const depth_full = depth / (depth_simd_dimensions) * depth_step;                                    \
        nk_size_t const dimensions_left = depth % (depth_simd_dimensions);                                            \
        input_type const *a_rows[nk_dots_tile_rows_k];                                                                \
        packed_type const *b_columns[nk_dots_tile_columns_k];                                                         \
        nk_align_(64) state_type states[nk_dots_tile_rows_k][nk_dots_tile_columns_k];                                 \
        _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row != nk_dots_tile_rows_k; ++row)          \
            a_rows[row] = (input_type const *)nk_advance_bytes_const_(a, row < rows ? row * a_stride : 0);            \
        _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0; column != nk_dots_tile_columns_k;     \
                                                          ++column)                                                   \
            b_columns[column] = (packed_type const *)nk_advance_bytes_const_(                                         \
                b, column < nk_min_of_two(columns, columns_left) ? column * b_stride : 0);                            \
        /* A diagonal row finalizes four states from its own column on, the last ones empty */                        \
        _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row < rows; ++row)                          \
            _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0;                                   \
                                                              column < (diagonal ? row + 4 : columns); ++column)      \
                init_fn(&states[row][column]);                                                                        \
        for (nk_size_t value = 0; value < depth_full; value += depth_step) {                                          \
            /* One vector of B at a time leaves the registers to the sums. A is named, as GCC                         \
             * keeps an array of scalar unions in memory. */                                                          \
            vec_type a_0, a_1, a_2, a_3, b_vec;                                                                       \
            load_a_fn(a_rows[0] + value, &a_0);                                                                       \
            if (rows > 1) load_a_fn(a_rows[1] + value, &a_1);                                                         \
            if (rows > 2) load_a_fn(a_rows[2] + value, &a_2);                                                         \
            if (rows > 3) load_a_fn(a_rows[3] + value, &a_3);                                                         \
            _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0; column < columns; ++column) {     \
                if (column >= columns_left) break;                                                                    \
                load_b_fn(b_columns[column] + value, &b_vec);                                                         \
                update_fn(&states[0][column], a_0, b_vec, value * (dimensions_per_value), depth_simd_dimensions);     \
                if (rows > 1 && (!diagonal || column >= 1))                                                           \
                    update_fn(&states[1][column], a_1, b_vec, value * (dimensions_per_value), depth_simd_dimensions); \
                if (rows > 2 && (!diagonal || column >= 2))                                                           \
                    update_fn(&states[2][column], a_2, b_vec, value * (dimensions_per_value), depth_simd_dimensions); \
                if (rows > 3 && (!diagonal || column >= 3))                                                           \
                    update_fn(&states[3][column], a_3, b_vec, value * (dimensions_per_value), depth_simd_dimensions); \
            }                                                                                                         \
        }                                                                                                             \
        if (dimensions_left) {                                                                                        \
            /* The rolled loops index a copy, so the sums above still live in registers */                            \
            nk_align_(64) state_type sums[nk_dots_tile_rows_k][nk_dots_tile_columns_k];                               \
            vec_type a_vec, b_vecs[nk_dots_tile_columns_k];                                                           \
            _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row < rows; ++row)                      \
                _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = diagonal ? row : 0;              \
                                                                  column < columns; ++column)                         \
                    sums[row][column] = states[row][column];                                                          \
            for (nk_size_t column = 0; column < columns; ++column)                                                    \
                partial_load_b_fn(b_columns[column] + depth_full, &b_vecs[column], dimensions_left);                  \
            for (nk_size_t row = 0; row < rows; ++row) {                                                              \
                partial_load_a_fn(a_rows[row] + depth_full, &a_vec, dimensions_left);                                 \
                for (nk_size_t column = diagonal ? row : 0; column < columns; ++column)                               \
                    update_fn(&sums[row][column], a_vec, b_vecs[column], depth_full * (dimensions_per_value),         \
                              dimensions_left);                                                                       \
            }                                                                                                         \
            _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row < rows; ++row)                      \
                _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = diagonal ? row : 0;              \
                                                                  column < columns; ++column)                         \
                    states[row][column] = sums[row][column];                                                          \
        }                                                                                                             \
        /* Whole tiles store straight into C, partial and diagonal ones through a buffer */                           \
        nk_align_(64) result_type edge[nk_dots_tile_rows_k][nk_dots_tile_columns_k];                                  \
        int const whole = columns_left >= columns && !diagonal;                                                       \
        result_type *target = whole ? c : edge[0];                                                                    \
        nk_size_t const target_stride = whole ? c_stride : sizeof(edge[0]);                                           \
        _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row < rows; ++row)                          \
            _Pragma("GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0; column < columns; column += 4) {  \
            if (column >= columns_left) break;                                                                        \
            nk_size_t const first = diagonal ? row : column;                                                          \
            result_vec_type results, sums;                                                                            \
            partial_load_sums_fn(b_sums + first, &sums,                                                               \
                                 first < columns_left ? nk_min_of_two(columns_left - first, 4) : 0);                  \
            finalize_fn(&states[row][first], &states[row][first + 1], &states[row][first + 2],                        \
                        &states[row][first + 3], depth, /*a_sum=*/0, &sums, &results);                                \
            store_fn(&results, (result_type *)nk_advance_bytes_(target, row * target_stride) + first);                \
        }                                                                                                             \
        for (nk_size_t row = 0; row < rows && !whole; ++row) {                                                        \
            result_type *c_row = (result_type *)nk_advance_bytes_(c, row * c_stride);                                 \
            for (nk_size_t column = diagonal ? row : 0; column < nk_min_of_two(columns, columns_left); ++column)      \
                c_row[column] = edge[row][column];                                                                    \
        }                                                                                                             \
    }

/** Column sums for the tiles that correct nothing. */
NUMKONG_INLINE void nk_dots_sums_none_serial_(void const *row, nk_size_t depth, nk_size_t stride, void *sum,
                                              nk_u32_t *norm) {
    nk_unused_(row), nk_unused_(depth), nk_unused_(stride), nk_unused_(sum), nk_unused_(norm);
}

/** Rows and columns per cache block: 128 rows of A stay in L2 while a tile's columns repeat over
 *  them, and 2048 columns of B stay in L3 while blocks of rows do. */
enum { nk_dots_row_block_k = 128, nk_dots_column_block_k = 2048 };

/**
 *  @brief Generates the driver of A × Bᵀ over a packed B: any range of its rows and columns.
 *
 *  Fills rows [first_row, first_row + rows) of A against packed columns [first_column, first_column
 *  + columns) into @c c, whose first cell is the first of the range. Rows go @c register_rows at a
 *  time against four columns, and the rows left one by one against eight. The depth is never split,
 *  as both operands stream through it and packs pad away the strides that caches alias.
 *
 *  @param[in] packed_fn Full name of the function to define.
 *  @param[in] tile_fn Made by @c nk_define_dots_tile_ or @c nk_define_dots_tile_compensated_.
 *  @param[in] register_rows Rows per tile, a divisor of 12 up to 4.
 */
#define nk_define_dots_packed_(packed_fn, tile_fn, input_type, packed_type, result_type, register_rows)            \
    NUMKONG_INLINE void packed_fn(input_type const *a, void const *b_packed, nk_size_t a_stride, nk_size_t depth,  \
                                  nk_size_t first_row, nk_size_t rows, nk_size_t first_column, nk_size_t columns,  \
                                  result_type *c, nk_size_t c_stride, void *workspace) {                           \
        nk_unused_(workspace);                                                                                     \
        if (!rows || !columns) return;                                                                             \
        nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;           \
        nk_size_t const b_stride = header->depth_padded_values * sizeof(packed_type);                              \
        nk_byte_t const *b_values = (nk_byte_t const *)(header + 1) + first_column * b_stride;                     \
        /* Compensated packs keep their sums after the norms, other tiles read none */                             \
        result_type const *b_sums = (result_type const *)nk_advance_bytes_const_(                                  \
                                        header + 1, header->column_count * (b_stride + sizeof(nk_u32_t))) +        \
                                    first_column;                                                                  \
        nk_byte_t const *a_first = (nk_byte_t const *)a + first_row * a_stride;                                    \
        /* Whole tiles of 4 rows, for a diagonal, and of @c register_rows */                                       \
        enum { rows_k = nk_dots_row_block_k / (4 * (register_rows)) * (4 * (register_rows)) };                     \
        nk_size_t const row_blocks = nk_size_divide_round_up_(rows, rows_k),                                       \
                        column_blocks = nk_size_divide_round_up_(columns, nk_dots_column_block_k);                 \
        for (nk_size_t block = 0; block != row_blocks * column_blocks; ++block) {                                  \
            nk_size_t const row_first = block % row_blocks * rows_k,                                               \
                            column_first = block / row_blocks * nk_dots_column_block_k;                            \
            nk_size_t const row_end = nk_min_of_two(rows, row_first + rows_k),                                     \
                            column_end = nk_min_of_two(columns, column_first + nk_dots_column_block_k);            \
            nk_size_t const row_single = row_end - row_end % (register_rows);                                      \
            for (nk_size_t column = column_first; column < column_end; column += 4)                                \
                for (nk_size_t row = row_first; row < row_single; row += (register_rows))                          \
                    tile_fn((input_type const *)(a_first + row * a_stride), a_stride,                              \
                            (packed_type const *)(b_values + column * b_stride), b_stride, b_sums + column, depth, \
                            /*rows=*/(register_rows), /*columns=*/4, /*diagonal=*/0,                               \
                            (result_type *)nk_advance_bytes_(c, row * c_stride) + column, c_stride,                \
                            column_end - column);                                                                  \
            for (nk_size_t row = row_single; row < row_end; ++row) {                                               \
                input_type const *a_row = (input_type const *)(a_first + row * a_stride);                          \
                result_type *c_row = (result_type *)nk_advance_bytes_(c, row * c_stride);                          \
                nk_size_t column = column_first;                                                                   \
                for (; column + 8 <= column_end; column += 8)                                                      \
                    tile_fn(a_row, a_stride, (packed_type const *)(b_values + column * b_stride), b_stride,        \
                            b_sums + column, depth, /*rows=*/1, /*columns=*/8, /*diagonal=*/0, c_row + column,     \
                            c_stride, /*columns_left=*/8);                                                         \
                if (column < column_end)                                                                           \
                    tile_fn(a_row, a_stride, (packed_type const *)(b_values + column * b_stride), b_stride,        \
                            b_sums + column, depth, /*rows=*/1, /*columns=*/8, /*diagonal=*/0, c_row + column,     \
                            c_stride, column_end - column);                                                        \
            }                                                                                                      \
        }                                                                                                          \
    }

/**
 *  @brief Generates the driver of A × Aᵀ over any range of rows, from the diagonal on.
 *
 *  Tiles as @c nk_define_dots_packed_ does, with one diagonal tile per four rows. Its blocks of
 *  rows and columns both count from @c rows_begin, so the diagonal always meets a tile's corner.
 *
 *  @param[in] symmetric_fn Full name of the function to define.
 *  @param[in] tile_fn A tile that reads both sides unpacked.
 *  @param[in] sums_fn The @c moments_fn of a compensated pack, or @c nk_dots_sums_none_serial_.
 *  @param[in] register_rows Rows per tile, a divisor of 12 up to 4.
 */
#define nk_define_dots_symmetric_(symmetric_fn, tile_fn, sums_fn, input_type, result_type, dimensions_per_value,       \
                                  register_rows)                                                                       \
    NUMKONG_INLINE void symmetric_fn(input_type const *vectors, nk_size_t vector_count, nk_size_t depth,               \
                                     nk_size_t stride, result_type *result, nk_size_t result_stride,                   \
                                     nk_size_t rows_begin, nk_size_t rows_end, void *workspace) {                      \
        nk_unused_(workspace);                                                                                         \
        nk_assert_(stride % sizeof(input_type) == 0 &&                                                                 \
                   stride >= nk_size_divide_round_up_(depth, dimensions_per_value) * sizeof(input_type));              \
        if (rows_begin >= nk_min_of_two(rows_end, vector_count)) return;                                               \
        nk_size_t const rows = nk_min_of_two(rows_end, vector_count) - rows_begin,                                     \
                        columns = vector_count - rows_begin;                                                           \
        nk_byte_t const *first = (nk_byte_t const *)vectors + rows_begin * stride;                                     \
        result_type *c = (result_type *)nk_advance_bytes_(result, rows_begin * result_stride) + rows_begin;            \
        /* Whole tiles of 4 rows, for a diagonal, and of @c register_rows */                                           \
        enum { rows_k = nk_dots_row_block_k / (4 * (register_rows)) * (4 * (register_rows)) };                         \
        nk_size_t const row_blocks = nk_size_divide_round_up_(rows, rows_k),                                           \
                        column_blocks = nk_size_divide_round_up_(columns, nk_dots_column_block_k);                     \
        result_type sums[nk_dots_column_block_k];                                                                      \
        for (nk_size_t block = 0; block != row_blocks * column_blocks; ++block) {                                      \
            nk_size_t const row_first = block % row_blocks * rows_k,                                                   \
                            column_block = block / row_blocks * nk_dots_column_block_k;                                \
            nk_size_t const row_end = nk_min_of_two(rows, row_first + rows_k),                                         \
                            column_end = nk_min_of_two(columns, column_block + nk_dots_column_block_k);                \
            nk_size_t const column_first = nk_max_of_two(row_first, column_block), row_single = row_end - row_end % 4; \
            for (nk_size_t column = column_first; column < column_end; ++column) {                                     \
                nk_u32_t norm;                                                                                         \
                sums_fn((input_type const *)(first + column * stride), depth, sizeof(input_type),                      \
                        &sums[column - column_block], &norm);                                                          \
            }                                                                                                          \
            for (nk_size_t column = column_first; column < column_end; column += 4) {                                  \
                input_type const *columns_first = (input_type const *)(first + column * stride);                       \
                nk_size_t const above = nk_min_of_two(row_single, column),                                             \
                                above_single = above - (4 % (register_rows) ? above % (register_rows) : 0);            \
                for (nk_size_t row = row_first; row < above_single; row += (register_rows))                            \
                    tile_fn((input_type const *)(first + row * stride), stride, columns_first, stride,                 \
                            sums + (column - column_block), depth, /*rows=*/(register_rows), /*columns=*/4,            \
                            /*diagonal=*/0, (result_type *)nk_advance_bytes_(c, row * result_stride) + column,         \
                            result_stride, column_end - column);                                                       \
                for (nk_size_t row = above_single; row < above; ++row)                                                 \
                    tile_fn((input_type const *)(first + row * stride), stride, columns_first, stride,                 \
                            sums + (column - column_block), depth, /*rows=*/1, /*columns=*/4, /*diagonal=*/0,          \
                            (result_type *)nk_advance_bytes_(c, row * result_stride) + column, result_stride,          \
                            column_end - column);                                                                      \
                if (column < row_single)                                                                               \
                    tile_fn(columns_first, stride, columns_first, stride, sums + (column - column_block), depth,       \
                            /*rows=*/4, /*columns=*/4, /*diagonal=*/1,                                                 \
                            (result_type *)nk_advance_bytes_(c, column * result_stride) + column, result_stride,       \
                            /*columns_left=*/4);                                                                       \
            }                                                                                                          \
            for (nk_size_t row = row_single; row < row_end; ++row)                                                     \
                for (nk_size_t column = nk_max_of_two(row, column_first); column < column_end; column += 8)            \
                    tile_fn((input_type const *)(first + row * stride), stride,                                        \
                            (input_type const *)(first + column * stride), stride, sums + (column - column_block),     \
                            depth, /*rows=*/1, /*columns=*/8, /*diagonal=*/0,                                          \
                            (result_type *)nk_advance_bytes_(c, row * result_stride) + column, result_stride,          \
                            column_end - column);                                                                      \
        }                                                                                                              \
    }

/** Bytes of workspace that let a packed product stage every column's scales once instead of once
 *  per panel of rows, zero for plain dtypes, whose @p block_size is zero. */
NUMKONG_INLINE nk_size_t nk_dots_packed_workspace_serial_(nk_size_t columns, nk_size_t depth, nk_size_t block_size) {
    if (!block_size) return 0;
    return columns * nk_size_round_up_to_multiple_(depth / block_size, 16) * 5 + 4;
}

/** F32 slots a symmetric product keeps for the decoded scales of a vector of @p blocks blocks. */
NUMKONG_INLINE nk_size_t nk_dots_scales_table_blocks_serial_(nk_size_t blocks) {
    return nk_size_round_up_to_multiple_(blocks, 16) + 16;
}

/** Bytes of workspace that let a symmetric product decode the scales of each of its @p vectors
 *  once, zero for plain dtypes. */
NUMKONG_INLINE nk_size_t nk_dots_symmetric_workspace_serial_(nk_size_t vectors, nk_size_t depth, nk_size_t block_size) {
    if (!block_size) return 0;
    return vectors * nk_dots_scales_table_blocks_serial_(depth / block_size) * sizeof(nk_f32_t) + 4;
}

/**
 *  @brief Generates the public packed and symmetric products of one dtype on one capability, with
 *      their workspace queries.
 *
 *  Block-scaled products run fastest with room to decode every scale once; plain ones need none.
 *
 *  @param[in] family_name Either @c dots, or @c angulars or @c euclideans for block-scaled dtypes,
 *      whose drivers finish the distance themselves.
 *  @param[in] packed_fn Made by @c nk_define_dots_packed_ or its block-scaled twin.
 *  @param[in] symmetric_fn Made by @c nk_define_dots_symmetric_ or its block-scaled twin.
 */
#define nk_define_dots_entries_(family_name, input_type_name, isa_suffix, result_type, packed_fn, symmetric_fn)        \
    NUMKONG_API nk_status_t nk_##family_name##_packed_workspace_##input_type_name##_##isa_suffix(                      \
        nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_workspace_t *workspace, nk_stream_t stream) {           \
        nk_unused_(rows), nk_unused_(stream);                                                                          \
        nk_workspace_fill_device_(                                                                                     \
            workspace,                                                                                                 \
            nk_dots_packed_workspace_serial_(columns, depth,                                                           \
                                             nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size),    \
            0, 0);                                                                                                     \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##family_name##_packed_##input_type_name##_##isa_suffix(                                \
        nk_dots_operand_##input_type_name##_t const *a, void const *b_packed, result_type *c, nk_size_t rows,          \
        nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,                   \
        nk_size_t workspace_bytes, nk_stream_t stream) {                                                               \
        if (stream) return nk_device_memory_mismatch_k;                                                                \
        nk_status_t const status = nk_dots_packed_validate_(b_packed, columns, depth);                                 \
        if (status != nk_success_k) return status;                                                                     \
        nk_size_t const bytes = nk_dots_packed_workspace_serial_(                                                      \
            columns, depth, nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size);                     \
        if (workspace_bytes && workspace_bytes < bytes) return nk_unexpected_dimensions_k;                             \
        packed_fn(a, b_packed, a_stride, depth, 0, rows, 0, columns, c, c_stride,                                      \
                  workspace_bytes ? workspace : NUMKONG_NULL);                                                         \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##family_name##_symmetric_workspace_##input_type_name##_##isa_suffix(                   \
        nk_size_t vector_count, nk_size_t depth, nk_size_t rows_begin, nk_size_t rows_end, nk_workspace_t *workspace,  \
        nk_stream_t stream) {                                                                                          \
        nk_unused_(rows_end), nk_unused_(stream);                                                                      \
        nk_size_t const vectors = vector_count - nk_min_of_two(rows_begin, vector_count);                              \
        nk_workspace_fill_device_(                                                                                     \
            workspace,                                                                                                 \
            nk_dots_symmetric_workspace_serial_(vectors, depth,                                                        \
                                                nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size), \
            0, 0);                                                                                                     \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##family_name##_symmetric_##input_type_name##_##isa_suffix(                             \
        nk_dots_operand_##input_type_name##_t const *vectors, nk_size_t vector_count, nk_size_t depth,                 \
        nk_size_t stride, result_type *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end,      \
        void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                                              \
        if (stream) return nk_device_memory_mismatch_k;                                                                \
        nk_size_t const bytes = nk_dots_symmetric_workspace_serial_(                                                   \
            vector_count - nk_min_of_two(rows_begin, vector_count), depth,                                             \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size);                                     \
        if (workspace_bytes && workspace_bytes < bytes) return nk_unexpected_dimensions_k;                             \
        symmetric_fn(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end,                \
                     workspace_bytes ? workspace : NUMKONG_NULL);                                                      \
        return nk_success_k;                                                                                           \
    }

/** Stages @p rows one-byte scale rows of @p blocks blocks, a multiple of 16 and @p codes_stride
 *  apart, returning where loaders find them, @p staged_stride apart: each row keeps its scale bytes
 *  there and their F32 decodes right before them, last block first. */
NUMKONG_INLINE nk_u8_t const *nk_dots_scales_stage_serial_(nk_block_scaled_format_t format, nk_u8_t const *codes,
                                                           nk_size_t codes_stride, nk_size_t blocks, nk_size_t rows,
                                                           nk_u8_t *staged, nk_size_t *staged_stride) {
    nk_size_t const stride = nk_size_round_up_to_multiple_(blocks * 5, 4);
    *staged_stride = stride;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_u8_t *bytes = staged + row * stride + blocks * 4;
        nk_dots_scales_to_f32_serial_(format, codes + row * codes_stride, blocks, 0, bytes);
        nk_copy_bytes_(bytes, codes + row * codes_stride, blocks);
    }
    return staged + blocks * 4;
}

/** Decodes the scales of @p rows vectors, @p stride bytes apart and @p blocks long, each rebased as
 *  panels rebase it, into zero-padded rows of @p table_blocks F32 slots, last block first. */
NUMKONG_INLINE void nk_dots_scales_table_serial_(nk_block_scaled_format_t format, nk_u8_t const *codes,
                                                 nk_size_t stride, nk_size_t blocks, nk_size_t rows,
                                                 nk_size_t table_blocks, nk_f32_t *table) {
    for (nk_size_t slot = 0; slot != rows * table_blocks; ++slot) table[slot] = 0;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_i32_t spread;
        nk_i32_t const base = format.scale_dtype == nk_ue8m0_k
                                  ? nk_dots_scales_base_serial_(codes + row * stride, blocks, &spread)
                                  : 0;
        nk_dots_scales_to_f32_serial_(format, codes + row * stride, blocks, base,
                                      (nk_u8_t *)(table + (row + 1) * table_blocks));
    }
}

/** The next of @p cells cells from @p cell on, counted along rows of @p columns, whose spreads
 *  leave the @p window as @c nk_dots_scaled_exceeds_serial_ decides, skipping those left of column
 *  row + @p diagonal; at least @p cells when none is left. */
NUMKONG_INLINE nk_size_t nk_dots_recompute_next_serial_(nk_size_t cell, nk_size_t cells, nk_size_t columns,
                                                        nk_i32_t const *row_spreads, nk_i32_t const *column_spreads,
                                                        nk_ssize_t diagonal, int normalized, nk_i32_t window) {
    for (; cell < cells; ++cell) {
        nk_size_t const row = cell / columns, column = cell % columns;
        if ((nk_ssize_t)column < (nk_ssize_t)row + diagonal) continue;
        if (nk_dots_scaled_exceeds_serial_(row_spreads[row], column_spreads[column], normalized, window)) break;
    }
    return cell;
}

/** Reads the four cells at @p c into @p sums, with zeros before @p first and from @p last on. */
NUMKONG_INLINE void nk_dots_lanes_read_serial_(nk_f32_t const *c, nk_ssize_t first, nk_ssize_t last,
                                               nk_b128_vec_t *sums) {
    nk_b128_vec_t const none = {{0}};
    *sums = none;
    if (first <= 0 && last >= 4) nk_copy_bytes_(sums, c, sizeof(*sums));
    else
        for (nk_ssize_t lane = nk_max_of_two(first, 0); lane < nk_min_of_two(last, 4); ++lane)
            sums->f32s[lane] = c[lane];
}

/** Writes the four lanes of @p sums to @p c, except those before @p first and from @p last on. */
NUMKONG_INLINE void nk_dots_lanes_write_serial_(nk_b128_vec_t const *sums, nk_ssize_t first, nk_ssize_t last,
                                                nk_f32_t *c) {
    if (first <= 0 && last >= 4) nk_copy_bytes_(c, sums, sizeof(*sums));
    else
        for (nk_ssize_t lane = nk_max_of_two(first, 0); lane < nk_min_of_two(last, 4); ++lane)
            c[lane] = sums->f32s[lane];
}

/**
 *  @brief Generates the register tile of one block-scaled dtype on one capability.
 *
 *  Adds the products of @c register_rows panel rows of A with @c register_columns packed or panel
 *  rows of B over @c depth dimensions to @c sums, four cells a vector and @c sums_stride vectors a
 *  row, relative to the bases of both sides, which no metric has finished. Past @c rows_left and
 *  @c columns_left it reads the last line again, for sums that callers drop.
 *
 *  @param[in] tile_fn Full name of the function to define.
 *  @param[in] operand_type One decoded depth step of either operand.
 *  @param[in] init_fn void fn(state_type *, nk_f32_t seed), starting from an earlier sum.
 *  @param[in] load_fn void fn(packed_type const *, nk_u8_t const *scales, nk_size_t offset,
 *      operand_type *), @p offset in dimensions, of scales staged by
 *      @c nk_dots_scales_stage_serial_.
 *  @param[in] update_fn void fn(state_type *, operand_type a, operand_type b).
 *  @param[in] finalize_fn void fn(state_type const * × 4, nk_b128_vec_t *).
 *  @param[in] register_columns A multiple of 4 and of @c register_rows.
 */
#define nk_define_dots_tile_block_scaled_(tile_fn, packed_type, operand_type, state_type, init_fn, load_fn, update_fn, \
                                          finalize_fn, depth_simd_dimensions, register_rows, register_columns)         \
    NUMKONG_INLINE void tile_fn(packed_type const *a, nk_size_t a_stride, nk_u8_t const *a_scales,                     \
                                nk_size_t a_scales_stride, packed_type const *b, nk_size_t b_stride,                   \
                                nk_u8_t const *b_scales, nk_size_t b_scales_stride, nk_size_t b_offset,                \
                                nk_size_t depth, nk_size_t rows_left, nk_size_t columns_left, nk_b128_vec_t *sums,     \
                                nk_size_t sums_stride) {                                                               \
        /* Clang unrolls the depth loop by this count as well, which spills 8 columns at 8 */                          \
        enum { columns_unroll_k = 32 / (register_columns) };                                                           \
        state_type states[register_rows][register_columns];                                                            \
        _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row != (register_rows); ++row) _Pragma(      \
            "GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0; column != (register_columns); ++column)    \
            init_fn(&states[row][column], sums[row * sums_stride + column / 4].f32s[column % 4]);                      \
        for (nk_size_t step = 0; step < depth; step += (depth_simd_dimensions)) {                                      \
            operand_type a_operands[register_rows], b_operand;                                                         \
            _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row != (register_rows); ++row) {         \
                nk_size_t const a_row = row < rows_left ? row : rows_left - 1;                                         \
                load_fn(a + a_row * a_stride, a_scales + a_row * a_scales_stride, step, &a_operands[row]);             \
            }                                                                                                          \
            _Pragma("GCC unroll columns_unroll_k") for (nk_size_t column = 0; column != (register_columns);            \
                                                        ++column) {                                                    \
                nk_size_t const b_row = column < columns_left ? column : columns_left - 1;                             \
                load_fn(b + b_row * b_stride, b_scales + b_row * b_scales_stride, b_offset + step, &b_operand);        \
                _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row != (register_rows); ++row)       \
                    update_fn(&states[row][column], a_operands[row], b_operand);                                       \
            }                                                                                                          \
        }                                                                                                              \
        _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t row = 0; row != (register_rows); ++row) _Pragma(      \
            "GCC unroll nk_dots_tile_columns_k") for (nk_size_t column = 0; column != (register_columns); column += 4) \
            finalize_fn(&states[row][column], &states[row][column + 1], &states[row][column + 2],                      \
                        &states[row][column + 3], &sums[row * sums_stride + column / 4]);                              \
    }

/**
 *  @brief Generates the squared norms of a panel, the products of its rows with themselves.
 *
 *  Adds to @c norms[row] what the tile of the same dtype adds to a diagonal cell, so equal vectors
 *  give equal sums; its parameters are those of @c nk_define_dots_tile_block_scaled_.
 */
#define nk_define_dots_sumsq_block_scaled_(sumsq_fn, packed_type, operand_type, state_type, init_fn, load_fn,   \
                                           update_fn, finalize_fn, depth_simd_dimensions)                       \
    NUMKONG_OUTLINED void sumsq_fn(packed_type const *values, nk_size_t stride, nk_u8_t const *scales,          \
                                   nk_size_t scales_stride, nk_size_t rows, nk_size_t depth, nk_f32_t *norms) { \
        for (nk_size_t first = 0; first < rows; first += 4) {                                                   \
            nk_size_t const last_row = nk_min_of_two(rows - first, 4) - 1;                                      \
            state_type states[4];                                                                               \
            nk_b128_vec_t sums = {{0}};                                                                         \
            nk_copy_bytes_(&sums, norms + first, (last_row + 1) * sizeof(nk_f32_t));                            \
            for (nk_size_t row = 0; row != 4; ++row) init_fn(&states[row], sums.f32s[row]);                     \
            for (nk_size_t step = 0; step < depth; step += (depth_simd_dimensions))                             \
                for (nk_size_t row = 0; row != 4; ++row) {                                                      \
                    nk_size_t const panel_row = first + nk_min_of_two(row, last_row);                           \
                    operand_type operand;                                                                       \
                    load_fn(values + panel_row * stride, scales + panel_row * scales_stride, step, &operand);   \
                    update_fn(&states[row], operand, operand);                                                  \
                }                                                                                               \
            finalize_fn(&states[0], &states[1], &states[2], &states[3], &sums);                                 \
            nk_copy_bytes_(norms + first, &sums, (last_row + 1) * sizeof(nk_f32_t));                            \
        }                                                                                                       \
    }

/**
 *  @brief Generates the exact product of two rows of one block-scaled dtype, for the cells whose
 *      scales spread too far for the rebased sums of a tile.
 *
 *  Returns the dot of an A row and a B row as an unrounded wide sum of exact block sums, summing
 *  both squared norms the same way into @c a_sumsq and @c b_sumsq, so a row against itself gives
 *  three equal sums.
 *
 *  @param[in] recompute_fn Full name of the function to define.
 *  @param[in] load_a_fn nk_f32_t fn(nk_u8_t const *row, nk_size_t index), one element, exactly.
 *  @param[in] load_b_fn The same over a B row in its own layout, raw or packed.
 *  @param[in] scale_split_fn nk_f32_t fn(nk_u8_t code, nk_i32_t *exponent), a scale code as a
 *      mantissa and a power of two.
 *  @param[in] block_size Elements per scale.
 */
#define nk_define_dots_recompute_block_scaled_(recompute_fn, dtype, load_a_fn, load_b_fn, scale_split_fn, block_size)  \
    NUMKONG_OUTLINED nk_dot_wide_sum_t recompute_fn(                                                                   \
        nk_u8_t const *a_row, nk_u8_t const *a_scales, nk_u8_t const *b_row, nk_u8_t const *b_scales, nk_size_t depth, \
        nk_dot_wide_sum_t *a_sumsq, nk_dot_wide_sum_t *b_sumsq) NUMKONG_STREAMABLE_ {                                  \
        nk_dtype_t const element_dtype = nk_block_scaled_format_of_dtype(dtype).element_dtype;                         \
        /* E2M1, E2M3 and E3M2 block sums hold under 2²⁴ of their products' granule */                                 \
        int const compensated = element_dtype == nk_e4m3_k || element_dtype == nk_e5m2_k;                              \
        nk_dot_wide_sum_t dot = {0, 0}, a_squares = {0, 0}, b_squares = {0, 0};                                        \
        for (nk_size_t block = 0; block * (block_size) < depth; ++block) {                                             \
            /* TwoSum keeps what each sum of exact products sheds, so cancelling blocks give zero */                   \
            nk_f32_t sums[3] = {0, 0, 0}, errors[3] = {0, 0, 0};                                                       \
            for (nk_size_t index = block * (block_size); index != (block + 1) * (block_size); ++index) {               \
                nk_f32_t const a_value = load_a_fn(a_row, index), b_value = load_b_fn(b_row, index);                   \
                nk_f32_t const products[3] = {a_value * b_value, a_value * a_value, b_value * b_value};                \
                for (nk_size_t term = 0; term != 3; ++term) {                                                          \
                    nk_f32_t const sum = sums[term] + products[term], split = sum - sums[term];                        \
                    errors[term] += compensated ? (sums[term] - (sum - split)) + (products[term] - split) : 0;         \
                    sums[term] = sum;                                                                                  \
                }                                                                                                      \
            }                                                                                                          \
            nk_i32_t a_exponent, b_exponent;                                                                           \
            nk_f32_t const a_mantissa = scale_split_fn(a_scales[block], &a_exponent);                                  \
            nk_f32_t const b_mantissa = scale_split_fn(b_scales[block], &b_exponent);                                  \
            nk_dot_wide_add_serial_(&dot, (sums[0] + errors[0]) * (a_mantissa * b_mantissa), a_exponent + b_exponent); \
            nk_dot_wide_add_serial_(&a_squares, (sums[1] + errors[1]) * (a_mantissa * a_mantissa), 2 * a_exponent);    \
            nk_dot_wide_add_serial_(&b_squares, (sums[2] + errors[2]) * (b_mantissa * b_mantissa), 2 * b_exponent);    \
        }                                                                                                              \
        *a_sumsq = a_squares, *b_sumsq = b_squares;                                                                    \
        return dot;                                                                                                    \
    }

/**
 *  @brief Generates the driver of a block-scaled A × Bᵀ, or of a distance over it: any range of
 *      rows of A against any range of packed columns.
 *
 *  Packs 32 rows of A at a time into a stack panel, one depth chunk at a time, so one loader reads
 *  both sides. Tiles gather relative sums, which C holds between chunks, and after the last one
 *  @c finalize_fn turns four of them at a time into results, from the bases and tensor scales of
 *  both sides and, when @c normalized, their relative squared norms. Cells whose spreads leave the
 *  rebased window are then computed again exactly.
 *
 *  @param[in] packed_fn Full name of the function to define.
 *  @param[in] pack_fn Made by @c nk_define_dots_pack_.
 *  @param[in] recompute_fn Reads raw rows of A and packed rows of B.
 *  @param[in] stage_scales_fn Decoder of scale rows, like @c nk_dots_scales_stage_serial_.
 *  @param[in] finalize_fn void fn(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t row_exponent,
 *      nk_i32_t const *column_exponents, nk_f32_t row_norm, nk_f32_t const *column_norms), like
 *      @c nk_dot_f32x4_from_relative_serial_.
 *  @param[in] finalize_wide_fn The same step from wide sums, like @c nk_dot_from_wide_f32_serial_.
 *  @param[in] reference_type Reference to the codes and scales of A, like @c nk_mxfp4_cref_t.
 *  @param[in] normalized 1 when @c finalize_fn reads norms, which square one side's scales: a line
 *      then takes the exact path once its own spread passes half the window.
 *  @param[in] prepare_norms 1 when @c finalize_fn reads the inverse square roots of the norms that
 *      @c nk_dots_norms_prepare_serial_ leaves.
 */
#define nk_define_dots_packed_block_scaled_(packed_fn, pack_fn, tile_fn, sumsq_fn, recompute_fn, stage_scales_fn,      \
                                            finalize_fn, finalize_wide_fn, dtype, reference_type, packed_type,         \
                                            normalized, prepare_norms, depth_simd_dimensions, dimensions_per_value,    \
                                            register_rows, register_columns)                                           \
    NUMKONG_INLINE void packed_fn(reference_type const *a_reference, void const *b_packed, nk_size_t a_stride,         \
                                  nk_size_t depth, nk_size_t first_row, nk_size_t rows, nk_size_t first_column,        \
                                  nk_size_t columns, nk_f32_t *c, nk_size_t c_stride, void *workspace) {               \
        /* Rows per panel, columns per window, and up to 2048 dimensions or 64 KB per chunk */                         \
        enum {                                                                                                         \
            rows_k = 32,                                                                                               \
            columns_k = 64,                                                                                            \
            chunk_k = 2048 * (dimensions_per_value) / sizeof(packed_type) < 2048                                       \
                          ? 2048 * (dimensions_per_value) / sizeof(packed_type)                                        \
                          : 2048                                                                                       \
        };                                                                                                             \
        if (!rows || !columns) return;                                                                                 \
        nk_assert_(depth % (dimensions_per_value) == 0 && nk_dots_whole_blocks_serial_(dtype, depth));                 \
        nk_block_scaled_format_t const format = nk_block_scaled_format_of_dtype(dtype);                                \
        int const rebased = format.scale_dtype == nk_ue8m0_k;                                                          \
        nk_i32_t const window = nk_dots_scaled_window_serial_(format);                                                 \
        nk_dots_operand_t const a = nk_dots_operand_serial_(format, a_reference, a_stride);                            \
        nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;               \
        nk_f32_t const a_tensor_scale = nk_dots_tensor_scale_serial_(a.tensor_scale),                                  \
                       b_tensor_scale = header->tensor_scale;                                                          \
        nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_serial_(a_tensor_scale, b_tensor_scale);          \
        nk_dots_tensor_factor_t const a_factor = nk_dots_tensor_factor_serial_(a_tensor_scale, a_tensor_scale);        \
        nk_dots_tensor_factor_t const b_factor = nk_dots_tensor_factor_serial_(b_tensor_scale, b_tensor_scale);        \
        nk_size_t const blocks = depth / format.block_size, b_stride = header->depth_padded_values,                    \
                        b_scales_stride = header->scales_stride;                                                       \
        packed_type const *b_values = (packed_type const *)(header + 1) + first_column * b_stride;                     \
        nk_u8_t const *b_scales = nk_dots_packed_scales_serial_(b_packed, sizeof(packed_type), first_column);          \
        nk_dot_wide_sum_t const *b_lines = (nk_dot_wide_sum_t const *)nk_dots_packed_scales_serial_(                   \
                                               b_packed, sizeof(packed_type), header->column_count) +                  \
                                           first_column;                                                               \
        nk_align_(64) packed_type panel[rows_k * chunk_k / (dimensions_per_value)];                                    \
        nk_align_(64) nk_u8_t panel_scales[rows_k * chunk_k / 16];                                                     \
        nk_align_(64) nk_u8_t panel_staged[rows_k * (chunk_k / 16 * 5 + 4)];                                           \
        nk_align_(64) nk_u8_t columns_staged[columns_k * (chunk_k / 16 * 5 + 4)];                                      \
        nk_i32_t row_bases[rows_k], row_spreads[rows_k], row_exponents[rows_k] = {0};                                  \
        nk_i32_t column_bases[columns_k], column_spreads[columns_k], column_exponents[columns_k] = {0};                \
        nk_f32_t row_norms[rows_k] = {0}, column_norms[columns_k] = {0};                                               \
        nk_u8_t const *panel_ready = panel_staged;                                                                     \
        nk_size_t panel_staged_stride = 0, columns_staged_stride = 0;                                                  \
        nk_i32_t row_spread_max = 0;                                                                                   \
        /* A workspace stages every column's scales once, else each window stages them again */                        \
        nk_u8_t *const whole_staged = (nk_u8_t *)nk_advance_bytes_(workspace, (4 - (nk_size_t)workspace % 4) % 4);     \
        nk_u8_t const *const whole = workspace ? stage_scales_fn(format, b_scales, b_scales_stride, b_scales_stride,   \
                                                                 columns, whole_staged, &columns_staged_stride)        \
                                               : NUMKONG_NULL;                                                         \
        /* An empty depth still takes one chunk, which finishes zero sums */                                           \
        nk_size_t const windows = nk_size_divide_round_up_(columns, columns_k),                                        \
                        chunks = depth ? nk_size_divide_round_up_(depth, chunk_k) : 1;                                 \
        nk_size_t const steps = nk_size_divide_round_up_(rows, rows_k) * chunks * windows;                             \
        for (nk_size_t step = 0; step != steps; ++step) {                                                              \
            nk_size_t const panel_first = step / windows / chunks * rows_k,                                            \
                            depth_first = step / windows % chunks * chunk_k,                                           \
                            window_first = step % windows * columns_k;                                                 \
            nk_size_t const panel_rows = nk_min_of_two(rows - panel_first, rows_k);                                    \
            nk_size_t const window_columns = nk_min_of_two(columns - window_first, columns_k);                         \
            nk_size_t const chunk_depth = nk_min_of_two(depth - depth_first, chunk_k),                                 \
                            chunk_blocks = nk_dots_scales_stride_serial_(dtype, chunk_depth);                          \
            nk_size_t const panel_stride = nk_size_round_up_to_multiple_(chunk_depth, depth_simd_dimensions) /         \
                                           (dimensions_per_value);                                                     \
            int const last = depth - depth_first <= chunk_k;                                                           \
            if (window_first == 0) {                                                                                   \
                nk_size_t const a_row = first_row + panel_first;                                                       \
                row_spread_max = nk_dots_lines_scan_serial_(a.scales + a_row * a.scales_stride, a.scales_stride,       \
                                                            blocks, rebased, panel_rows, a_factor, row_bases,          \
                                                            row_spreads, row_exponents);                               \
                pack_fn(a, a_stride, a_row, a_row + panel_rows, depth_first, chunk_depth, row_bases, panel,            \
                        panel_stride, panel_scales, chunk_blocks, /*norms=*/NUMKONG_NULL);                             \
                panel_ready = stage_scales_fn(format, panel_scales, chunk_blocks, chunk_blocks, panel_rows,            \
                                              panel_staged, &panel_staged_stride);                                     \
                for (nk_size_t row = 0; depth_first == 0 && row != panel_rows; ++row) row_norms[row] = 0;              \
                sumsq_fn(panel, panel_stride, panel_ready, panel_staged_stride, (normalized) ? panel_rows : 0,         \
                         chunk_depth, row_norms);                                                                      \
                for (nk_size_t row = 0; (normalized) && last && row != panel_rows; ++row)                              \
                    row_norms[row] *= a_factor.mantissa;                                                               \
                nk_dots_norms_prepare_serial_(row_norms, (prepare_norms) && last ? panel_rows : 0);                    \
            }                                                                                                          \
            /* Scales staged per window start at its chunk, so tiles read both from offset 0 */                        \
            nk_size_t const columns_offset = whole ? depth_first : 0;                                                  \
            nk_u8_t const *columns_ready =                                                                             \
                whole ? whole + window_first * columns_staged_stride                                                   \
                      : stage_scales_fn(                                                                               \
                            format, b_scales + window_first * b_scales_stride + depth_first / format.block_size,       \
                            b_scales_stride, chunk_blocks, window_columns, columns_staged, &columns_staged_stride);    \
            packed_type const *columns_values = b_values + window_first * b_stride +                                   \
                                                (depth_first - columns_offset) / (dimensions_per_value);               \
            nk_i32_t const column_spread_max = nk_dots_lines_read_serial_(                                             \
                b_lines + window_first, rebased ? b_scales + window_first * b_scales_stride : NUMKONG_NULL,            \
                b_scales_stride, blocks, last ? window_columns : 0, b_factor, column_spreads, column_bases,            \
                column_exponents, column_norms);                                                                       \
            nk_dots_norms_prepare_serial_(column_norms, (prepare_norms) && last ? window_columns : 0);                 \
            nk_f32_t *c_window = (nk_f32_t *)nk_advance_bytes_(c, panel_first * c_stride) + window_first;              \
            for (nk_size_t column = 0; column < window_columns; column += (register_columns))                          \
                for (nk_size_t row = 0; row < panel_rows; row += (register_rows)) {                                    \
                    /* Tiles keep their sums in C between chunks, and finish them in the last */                       \
                    nk_b128_vec_t sums[(register_rows) * (register_columns) / 4];                                      \
                    _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t cell = 0;                                 \
                                                                   cell != (register_rows) * (register_columns) / 4;   \
                                                                   ++cell) {                                           \
                        nk_size_t const c_row = row + cell / ((register_columns) / 4),                                 \
                                        c_column = column + cell % ((register_columns) / 4) * 4;                       \
                        nk_dots_lanes_read_serial_(                                                                    \
                            (nk_f32_t const *)nk_advance_bytes_const_(c_window, c_row * c_stride) + c_column,          \
                            /*first=*/0,                                                                               \
                            depth_first && c_row < panel_rows ? (nk_ssize_t)(window_columns - c_column) : 0,           \
                            &sums[cell]);                                                                              \
                    }                                                                                                  \
                    tile_fn(panel + row * panel_stride, panel_stride, panel_ready + row * panel_staged_stride,         \
                            panel_staged_stride, columns_values + column * b_stride, b_stride,                         \
                            columns_ready + column * columns_staged_stride, columns_staged_stride, columns_offset,     \
                            chunk_depth, nk_min_of_two(panel_rows - row, (register_rows)),                             \
                            nk_min_of_two(window_columns - column, (register_columns)), sums, (register_columns) / 4); \
                    for (nk_size_t cell = 0; cell != (register_rows) * (register_columns) / 4; ++cell) {               \
                        nk_size_t const c_row = row + cell / ((register_columns) / 4),                                 \
                                        c_column = column + cell % ((register_columns) / 4) * 4;                       \
                        if (last && c_row < panel_rows)                                                                \
                            finalize_fn(&sums[cell], factor.mantissa, row_exponents[c_row],                            \
                                        column_exponents + c_column, row_norms[c_row], column_norms + c_column);       \
                        nk_dots_lanes_write_serial_(                                                                   \
                            &sums[cell], /*first=*/0,                                                                  \
                            c_row < panel_rows ? (nk_ssize_t)(window_columns - c_column) : 0,                          \
                            (nk_f32_t *)nk_advance_bytes_(c_window, c_row * c_stride) + c_column);                     \
                    }                                                                                                  \
                }                                                                                                      \
            int const exceeds = rebased && last &&                                                                     \
                                nk_dots_scaled_exceeds_serial_(row_spread_max, column_spread_max, normalized, window); \
            nk_size_t const cells = exceeds ? panel_rows * window_columns : 0;                                         \
            for (nk_size_t cell = 0;                                                                                   \
                 (cell = nk_dots_recompute_next_serial_(cell, cells, window_columns, row_spreads, column_spreads,      \
                                                        /*diagonal=*/-rows_k, normalized, window)) < cells;            \
                 ++cell) {                                                                                             \
                nk_size_t const row = cell / window_columns, column = cell % window_columns,                           \
                                a_row = first_row + panel_first + row, b_row = window_first + column;                  \
                nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                    \
                nk_dot_wide_sum_t dot = recompute_fn((nk_u8_t const *)a.elements + a_row * a_stride,                   \
                                                     a.scales + a_row * a.scales_stride,                               \
                                                     (nk_u8_t const *)(b_values + b_row * b_stride),                   \
                                                     b_scales + b_row * b_scales_stride, depth, &a_sumsq, &b_sumsq);   \
                /* Packed scales are rebased, so the sums over them take the base back */                              \
                dot.exponent += column_bases[column], b_sumsq.exponent += 2 * column_bases[column];                    \
                nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c_window, row * c_stride);                             \
                c_row[column] = finalize_wide_fn(nk_dots_wide_times_serial_(dot, factor),                              \
                                                 nk_dots_wide_times_serial_(a_sumsq, a_factor),                        \
                                                 nk_dots_wide_times_serial_(b_sumsq, b_factor));                       \
            }                                                                                                          \
        }                                                                                                              \
    }

/**
 *  @brief Generates the driver of a block-scaled A × Aᵀ, or of a distance over it: the cells of
 *      rows [rows_begin, rows_end) from the diagonal on.
 *
 *  Packs 32 rows and windows of 32 columns into panels, one depth chunk at a time, each rebased by
 *  its own bases, and a window on the diagonal reuses the rows' panel. Norms of the other windows
 *  come from all their chunks, packed again at the last one. Everything else, its parameters
 *  included, is as in @c nk_define_dots_packed_block_scaled_.
 *
 *  @param[in] symmetric_fn Full name of the function to define.
 *  @param[in] recompute_fn Reads raw rows on both sides, like @c nk_dots_recompute_mxfp4_serial_.
 *  @param[in] table_scales_fn Decoder of whole vectors' scales, like
 *      @c nk_dots_scales_table_serial_.
 */
#define nk_define_dots_symmetric_block_scaled_(                                                                        \
    symmetric_fn, pack_fn, tile_fn, sumsq_fn, recompute_fn, stage_scales_fn, table_scales_fn, finalize_fn,             \
    finalize_wide_fn, dtype, reference_type, packed_type, normalized, prepare_norms, depth_simd_dimensions,            \
    dimensions_per_value, register_rows, register_columns)                                                             \
    NUMKONG_INLINE void symmetric_fn(reference_type const *vectors_reference, nk_size_t vector_count, nk_size_t depth, \
                                     nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,                      \
                                     nk_size_t rows_begin, nk_size_t rows_end, void *workspace) {                      \
        /* Lines per panel of either side, and at most 1024 dimensions or 32 KB a panel per chunk */                   \
        enum {                                                                                                         \
            rows_k = 32,                                                                                               \
            chunk_k = 1024 * (dimensions_per_value) / sizeof(packed_type) < 1024                                       \
                          ? 1024 * (dimensions_per_value) / sizeof(packed_type)                                        \
                          : 1024                                                                                       \
        };                                                                                                             \
        nk_assert_(depth % (dimensions_per_value) == 0 && nk_dots_whole_blocks_serial_(dtype, depth));                 \
        rows_end = nk_min_of_two(rows_end, vector_count);                                                              \
        nk_block_scaled_format_t const format = nk_block_scaled_format_of_dtype(dtype);                                \
        int const rebased = format.scale_dtype == nk_ue8m0_k;                                                          \
        nk_i32_t const window = nk_dots_scaled_window_serial_(format);                                                 \
        nk_dots_operand_t const vectors = nk_dots_operand_serial_(format, vectors_reference, stride);                  \
        nk_f32_t const tensor_scale = nk_dots_tensor_scale_serial_(vectors.tensor_scale);                              \
        nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_serial_(tensor_scale, tensor_scale);              \
        nk_size_t const blocks = depth / format.block_size;                                                            \
        nk_align_(64) packed_type row_panel[rows_k * chunk_k / (dimensions_per_value)];                                \
        nk_align_(64) packed_type column_panel[rows_k * chunk_k / (dimensions_per_value)];                             \
        nk_align_(64) nk_u8_t panel_scales[rows_k * chunk_k / 16];                                                     \
        nk_align_(64) nk_u8_t row_staged[rows_k * (chunk_k / 16 * 5 + 4)];                                             \
        nk_align_(64) nk_u8_t column_staged[rows_k * (chunk_k / 16 * 5 + 4)];                                          \
        nk_i32_t row_bases[rows_k], row_spreads[rows_k], row_exponents[rows_k] = {0};                                  \
        nk_i32_t column_bases[rows_k], column_spreads[rows_k], column_exponents[rows_k] = {0};                         \
        nk_f32_t row_norms[rows_k] = {0}, column_norms[rows_k] = {0};                                                  \
        nk_u8_t const *rows_ready = row_staged;                                                                        \
        nk_size_t staged_stride = 0;                                                                                   \
        nk_i32_t row_spread_max = 0;                                                                                   \
        /* A workspace decodes each vector's scales once, else every window stages them again */                       \
        nk_size_t const table_blocks = nk_dots_scales_table_blocks_serial_(blocks);                                    \
        nk_f32_t *const table = (nk_f32_t *)nk_advance_bytes_(workspace, (4 - (nk_size_t)workspace % 4) % 4);          \
        table_scales_fn(format, vectors.scales + rows_begin * vectors.scales_stride, vectors.scales_stride, blocks,    \
                        workspace && rows_begin < rows_end ? vector_count - rows_begin : 0, table_blocks, table);      \
        /* An empty depth still takes one chunk, which finishes zero sums */                                           \
        nk_size_t const chunks = depth ? nk_size_divide_round_up_(depth, chunk_k) : 1;                                 \
        nk_size_t const passes = rows_begin < rows_end                                                                 \
                                     ? nk_size_divide_round_up_(rows_end - rows_begin, rows_k) * chunks                \
                                     : 0;                                                                              \
        for (nk_size_t pass = 0, window_first = rows_begin; pass != passes;                                            \
             window_first + rows_k < vector_count ? (window_first += rows_k)                                           \
                                                  : (++pass, window_first = rows_begin + pass / chunks * rows_k)) {    \
            nk_size_t const panel_first = rows_begin + pass / chunks * rows_k, depth_first = pass % chunks * chunk_k,  \
                            lead = window_first - panel_first;                                                         \
            nk_size_t const panel_rows = nk_min_of_two(rows_end - panel_first, rows_k);                                \
            nk_size_t const window_columns = nk_min_of_two(vector_count - window_first, rows_k);                       \
            nk_size_t const chunk_depth = nk_min_of_two(depth - depth_first, chunk_k),                                 \
                            chunk_blocks = nk_dots_scales_stride_serial_(dtype, chunk_depth);                          \
            nk_size_t const panel_stride = nk_size_round_up_to_multiple_(chunk_depth, depth_simd_dimensions) /         \
                                           (dimensions_per_value);                                                     \
            int const last = depth - depth_first <= chunk_k;                                                           \
            if (lead == 0) {                                                                                           \
                row_spread_max = nk_dots_lines_scan_serial_(vectors.scales + panel_first * vectors.scales_stride,      \
                                                            vectors.scales_stride, blocks, rebased, panel_rows,        \
                                                            factor, row_bases, row_spreads, row_exponents);            \
                pack_fn(vectors, stride, panel_first, panel_first + panel_rows, depth_first, chunk_depth, row_bases,   \
                        row_panel, panel_stride, panel_scales, chunk_blocks, /*norms=*/NUMKONG_NULL);                  \
                rows_ready = stage_scales_fn(format, panel_scales, chunk_blocks, chunk_blocks, panel_rows, row_staged, \
                                             &staged_stride);                                                          \
                for (nk_size_t row = 0; depth_first == 0 && row != panel_rows; ++row) row_norms[row] = 0;              \
                sumsq_fn(row_panel, panel_stride, rows_ready, staged_stride, (normalized) ? panel_rows : 0,            \
                         chunk_depth, row_norms);                                                                      \
                for (nk_size_t row = 0; (normalized) && last && row != panel_rows; ++row)                              \
                    row_norms[row] *= factor.mantissa;                                                                 \
                nk_dots_norms_prepare_serial_(row_norms, (prepare_norms) && last ? panel_rows : 0);                    \
            }                                                                                                          \
            /* A window on the diagonal reads its columns from the rows' panel */                                      \
            int const shared = lead == 0 && window_columns == panel_rows;                                              \
            nk_u8_t const *columns_ready = rows_ready;                                                                 \
            nk_i32_t const column_spread_max = shared ? row_spread_max                                                 \
                                                      : nk_dots_lines_scan_serial_(                                    \
                                                            vectors.scales + window_first * vectors.scales_stride,     \
                                                            vectors.scales_stride, blocks, rebased, window_columns,    \
                                                            factor, column_bases, column_spreads, column_exponents);   \
            for (nk_size_t column = 0; column != window_columns; ++column) column_norms[column] = 0;                   \
            /* The last chunk's norms need the earlier ones packed again */                                            \
            for (nk_size_t norm_first = (normalized) && last ? 0 : depth_first; !shared && norm_first <= depth_first;  \
                 norm_first += chunk_k) {                                                                              \
                nk_size_t const norm_depth = nk_min_of_two(depth - norm_first, chunk_k),                               \
                                norm_blocks = nk_dots_scales_stride_serial_(dtype, norm_depth);                        \
                nk_size_t const norm_stride = nk_size_round_up_to_multiple_(norm_depth, depth_simd_dimensions) /       \
                                              (dimensions_per_value);                                                  \
                pack_fn(vectors, stride, window_first, window_first + window_columns, norm_first, norm_depth,          \
                        column_bases, column_panel, norm_stride, panel_scales, norm_blocks, /*norms=*/NUMKONG_NULL);   \
                columns_ready = workspace ? nk_dots_stage_scales_tabled_serial_(                                       \
                                                panel_scales, norm_blocks, norm_blocks, window_columns,                \
                                                table + (window_first - rows_begin) * table_blocks, table_blocks,      \
                                                norm_first / format.block_size, column_staged, &staged_stride)         \
                                          : stage_scales_fn(format, panel_scales, norm_blocks, norm_blocks,            \
                                                            window_columns, column_staged, &staged_stride);            \
                sumsq_fn(column_panel, norm_stride, columns_ready, staged_stride,                                      \
                         (normalized) && last ? window_columns : 0, norm_depth, column_norms);                         \
            }                                                                                                          \
            for (nk_size_t column = 0; (normalized) && last && column != window_columns; ++column)                     \
                column_norms[column] *= factor.mantissa;                                                               \
            nk_dots_norms_prepare_serial_(column_norms, (prepare_norms) && last ? window_columns : 0);                 \
            packed_type const *columns_values = shared ? row_panel : column_panel;                                     \
            nk_i32_t const *exponents = shared ? row_exponents : column_exponents,                                     \
                           *spreads = shared ? row_spreads : column_spreads;                                           \
            nk_f32_t const *norms = shared ? row_norms : column_norms;                                                 \
            nk_f32_t *c_window = (nk_f32_t *)nk_advance_bytes_(result, panel_first * result_stride) + window_first;    \
            for (nk_size_t column = 0; column < window_columns; column += (register_columns))                          \
                for (nk_size_t row = 0; row < nk_min_of_two(panel_rows, lead + column + (register_columns));           \
                     row += (register_rows)) {                                                                         \
                    /* Tiles keep their sums in C between chunks, and finish them in the last */                       \
                    nk_b128_vec_t sums[(register_rows) * (register_columns) / 4];                                      \
                    _Pragma("GCC unroll nk_dots_tile_rows_k") for (nk_size_t cell = 0;                                 \
                                                                   cell != (register_rows) * (register_columns) / 4;   \
                                                                   ++cell) {                                           \
                        nk_size_t const c_row = row + cell / ((register_columns) / 4),                                 \
                                        c_column = column + cell % ((register_columns) / 4) * 4;                       \
                        nk_dots_lanes_read_serial_(                                                                    \
                            (nk_f32_t const *)nk_advance_bytes_const_(c_window, c_row * result_stride) + c_column,     \
                            (nk_ssize_t)(c_row - c_column) - (nk_ssize_t)lead,                                         \
                            depth_first && c_row < panel_rows ? (nk_ssize_t)(window_columns - c_column) : 0,           \
                            &sums[cell]);                                                                              \
                    }                                                                                                  \
                    tile_fn(row_panel + row * panel_stride, panel_stride, rows_ready + row * staged_stride,            \
                            staged_stride, columns_values + column * panel_stride, panel_stride,                       \
                            columns_ready + column * staged_stride, staged_stride, /*b_offset=*/0, chunk_depth,        \
                            nk_min_of_two(panel_rows - row, (register_rows)),                                          \
                            nk_min_of_two(window_columns - column, (register_columns)), sums, (register_columns) / 4); \
                    for (nk_size_t cell = 0; cell != (register_rows) * (register_columns) / 4; ++cell) {               \
                        nk_size_t const c_row = row + cell / ((register_columns) / 4),                                 \
                                        c_column = column + cell % ((register_columns) / 4) * 4;                       \
                        if (last && c_row < panel_rows)                                                                \
                            finalize_fn(&sums[cell], factor.mantissa, row_exponents[c_row], exponents + c_column,      \
                                        row_norms[c_row], norms + c_column);                                           \
                        nk_dots_lanes_write_serial_(                                                                   \
                            &sums[cell], (nk_ssize_t)(c_row - c_column) - (nk_ssize_t)lead,                            \
                            c_row < panel_rows ? (nk_ssize_t)(window_columns - c_column) : 0,                          \
                            (nk_f32_t *)nk_advance_bytes_(c_window, c_row * result_stride) + c_column);                \
                    }                                                                                                  \
                }                                                                                                      \
            int const exceeds = rebased && last &&                                                                     \
                                nk_dots_scaled_exceeds_serial_(row_spread_max, column_spread_max, normalized, window); \
            nk_size_t const cells = exceeds ? panel_rows * window_columns : 0;                                         \
            for (nk_size_t cell = 0;                                                                                   \
                 (cell = nk_dots_recompute_next_serial_(cell, cells, window_columns, row_spreads, spreads,             \
                                                        /*diagonal=*/-(nk_ssize_t)lead, normalized, window)) < cells;  \
                 ++cell) {                                                                                             \
                nk_size_t const row = cell / window_columns, column = cell % window_columns,                           \
                                a_row = panel_first + row, b_row = window_first + column;                              \
                nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                    \
                nk_dot_wide_sum_t const dot = recompute_fn((nk_u8_t const *)vectors.elements + a_row * stride,         \
                                                           vectors.scales + a_row * vectors.scales_stride,             \
                                                           (nk_u8_t const *)vectors.elements + b_row * stride,         \
                                                           vectors.scales + b_row * vectors.scales_stride, depth,      \
                                                           &a_sumsq, &b_sumsq);                                        \
                nk_f32_t *c_row = (nk_f32_t *)nk_advance_bytes_(c_window, row * result_stride);                        \
                c_row[column] = finalize_wide_fn(nk_dots_wide_times_serial_(dot, factor),                              \
                                                 nk_dots_wide_times_serial_(a_sumsq, factor),                          \
                                                 nk_dots_wide_times_serial_(b_sumsq, factor));                         \
            }                                                                                                          \
        }                                                                                                              \
    }

/** Lays out a plain pack of @p columns rows of @p depth values, @p packed_value_bytes each, padded
 *  for @p depth_simd_dimensions; writes its header when the window starts at column 0 and returns
 *  the values from one row to the next. */
NUMKONG_INLINE nk_size_t nk_dots_pack_init_serial_(void *b_packed, nk_size_t columns, nk_size_t depth,
                                                   nk_size_t depth_simd_dimensions, nk_size_t packed_value_bytes,
                                                   nk_size_t columns_begin) {
    nk_dots_pack_layout_t const layout = nk_dots_pack_layout_serial_(
        columns, depth, /*block_size=*/0, depth_simd_dimensions, /*dimensions_per_value=*/1, packed_value_bytes,
        /*norm_bytes=*/0, /*sum_bytes=*/0);
    if (columns_begin == 0)
        nk_dots_pack_header_serial_(b_packed, columns, depth, /*block_size=*/0, /*tensor_scale=*/NUMKONG_NULL, layout);
    return layout.values_stride;
}

/** An F32 at @p source, which may sit at any byte address. */
NUMKONG_INLINE nk_f32_t nk_dots_gradients_load_f32_serial_(void const *source) {
    nk_f32_t value;
    nk_copy_bytes_(&value, source, sizeof(value));
    return value;
}

/** A BF16 at @p source, which may sit at any byte address, widened to F32. */
NUMKONG_INLINE nk_f32_t nk_dots_gradients_load_bf16_serial_(void const *source) {
    nk_bf16_t code;
    nk_f32_t value;
    nk_copy_bytes_(&code, source, sizeof(code));
    nk_bf16_to_f32_serial_(&code, &value);
    return value;
}

/** An F16 at @p source, which may sit at any byte address, widened to F32. */
NUMKONG_INLINE nk_f32_t nk_dots_gradients_load_f16_serial_(void const *source) {
    nk_f16_t code;
    nk_f32_t value;
    nk_copy_bytes_(&code, source, sizeof(code));
    nk_f16_to_f32_serial_(&code, &value);
    return value;
}

/** Whether all @p count F32 values at @p values, at any byte address, are finite, OR-reducing
 *  so the loop vectorizes. */
NUMKONG_INLINE int nk_dots_gradients_finite_serial_(void const *values, nk_size_t count) {
    nk_u32_t specials = 0;
    for (nk_size_t index = 0; index < count; ++index) {
        nk_u32_t bits;
        nk_copy_bytes_(&bits, (nk_byte_t const *)values + index * sizeof(bits), sizeof(bits));
        specials |= (bits & 0x7F800000u) == 0x7F800000u;
    }
    return !specials;
}

/** The class and largest exponent of a sum of F32 products, from a first pass over its terms, and
 *  the F32 sum of the terms rebased under that exponent, from a second. */
typedef struct nk_dots_gradients_rebased_serial_t {
    nk_f32_t sum;
    nk_i32_t exponent;
    nk_u32_t classes;
} nk_dots_gradients_rebased_serial_t;

/** Splits a finite nonzero @p value into its @p exponent and a mantissa of magnitude in
 *  [0.5, 1). */
NUMKONG_INLINE nk_f32_t nk_dots_gradients_split_f32_serial_(nk_f32_t value, nk_i32_t *exponent) {
    nk_fui32_t bits;
    bits.f = value;
    nk_i32_t subnormal_shift = 0;
    if (!(bits.u & 0x7F800000u)) bits.f *= 0x1p64f, subnormal_shift = 64;
    *exponent = (nk_i32_t)((bits.u >> 23) & 0xFFu) - 126 - subnormal_shift;
    bits.u = (bits.u & 0x807FFFFFu) | 0x3F000000u;
    return bits.f;
}

/** @p mantissa, of magnitude in [0.5, 1), times 2 to the power @p exponent, at most 128,
 *  rounded once. */
NUMKONG_INLINE nk_f32_t nk_dots_gradients_scale_f32_serial_(nk_f32_t mantissa, nk_i32_t exponent) {
    if (exponent >= -125) return mantissa * 2 * nk_f32_power_of_two_serial_(exponent - 1);
    if (exponent >= -149) return mantissa * nk_f32_power_of_two_serial_(exponent + 126) * 0x1p-126f;
    return mantissa * 0.0f;
}

/** The first pass over the term @p first × @p second: its IEEE class, or its binary exponent. */
NUMKONG_INLINE void nk_dots_gradients_rebased_scan_serial_(nk_dots_gradients_rebased_serial_t *rebased, nk_f32_t first,
                                                           nk_f32_t second) {
    nk_fui32_t first_bits, second_bits;
    first_bits.f = first, second_bits.f = second;
    nk_u32_t const first_magnitude = first_bits.u & 0x7FFFFFFFu, second_magnitude = second_bits.u & 0x7FFFFFFFu;
    if (first_magnitude > 0x7F800000u || second_magnitude > 0x7F800000u ||
        (first_magnitude == 0x7F800000u && !second_magnitude) || (second_magnitude == 0x7F800000u && !first_magnitude))
        rebased->classes |= 1;
    else if (first_magnitude == 0x7F800000u || second_magnitude == 0x7F800000u)
        rebased->classes |= (first_bits.u ^ second_bits.u) >> 31 ? 4 : 2;
    else if (first_magnitude && second_magnitude) {
        nk_i32_t first_exponent, second_exponent;
        nk_dots_gradients_split_f32_serial_(first, &first_exponent);
        nk_dots_gradients_split_f32_serial_(second, &second_exponent);
        if (first_exponent + second_exponent > rebased->exponent) rebased->exponent = first_exponent + second_exponent;
    }
}

/** The second pass over the term @p first × @p second: adds it, rebased, to the F32 sum. */
NUMKONG_INLINE void nk_dots_gradients_rebased_add_serial_(nk_dots_gradients_rebased_serial_t *rebased, nk_f32_t first,
                                                          nk_f32_t second) {
    if (rebased->classes || first == 0 || second == 0) return;
    nk_i32_t first_exponent, second_exponent;
    nk_f32_t const first_mantissa = nk_dots_gradients_split_f32_serial_(first, &first_exponent);
    nk_f32_t const second_mantissa = nk_dots_gradients_split_f32_serial_(second, &second_exponent);
    nk_f32_t const rebased_first = nk_dots_gradients_scale_f32_serial_(
        first_mantissa, first_exponent + second_exponent - rebased->exponent);
    rebased->sum = nk_fma_f32_serial_(rebased_first, second_mantissa, rebased->sum);
}

/** The rebased sum: NaN for a NaN term or infinities of both signs, an infinity for terms of
 *  one, and otherwise the F32 sum times 2 to the largest exponent, rounded once and saturating
 *  at F32's largest value. */
NUMKONG_INLINE nk_f32_t nk_dots_gradients_rebased_f32_serial_(nk_dots_gradients_rebased_serial_t const *rebased) {
    nk_fui32_t special;
    if ((rebased->classes & 1) || (rebased->classes & 6) == 6) return special.u = 0x7FC00000u, special.f;
    if (rebased->classes) return special.u = rebased->classes & 4 ? 0xFF800000u : 0x7F800000u, special.f;
    if (rebased->sum == 0) return rebased->sum;
    nk_i32_t exponent;
    nk_f32_t const mantissa = nk_dots_gradients_split_f32_serial_(rebased->sum, &exponent);
    exponent += rebased->exponent;
    if (exponent > 128) return mantissa < 0 ? -3.40282347e+38f : 3.40282347e+38f;
    return nk_dots_gradients_scale_f32_serial_(mantissa, exponent);
}

/** Recomputes through the rebased sum each non-finite output of the dB row at @p b_gradient, from
 *  the dC column at @p c_gradient and BF16 @p a, @p rows deep; finite outputs stay. */
NUMKONG_INLINE void nk_dots_gradients_rebase_row_bf16_serial_(void const *c_gradient, nk_size_t c_gradient_stride,
                                                              void const *a, nk_size_t a_stride, nk_size_t rows,
                                                              nk_size_t depth, void *b_gradient) {
    if (nk_dots_gradients_finite_serial_(b_gradient, depth)) return;
    for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index) {
        nk_byte_t *target = (nk_byte_t *)b_gradient + depth_index * sizeof(nk_f32_t);
        if (nk_dots_gradients_finite_serial_(target, 1)) continue;
        nk_byte_t const *a_column = (nk_byte_t const *)a + depth_index * sizeof(nk_bf16_t);
        nk_dots_gradients_rebased_serial_t rebased = {0, -(1 << 30), 0};
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_gradients_rebased_scan_serial_(
                &rebased, nk_dots_gradients_load_f32_serial_((nk_byte_t const *)c_gradient + row * c_gradient_stride),
                nk_dots_gradients_load_bf16_serial_(a_column + row * a_stride));
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_gradients_rebased_add_serial_(
                &rebased, nk_dots_gradients_load_f32_serial_((nk_byte_t const *)c_gradient + row * c_gradient_stride),
                nk_dots_gradients_load_bf16_serial_(a_column + row * a_stride));
        nk_f32_t const result = nk_dots_gradients_rebased_f32_serial_(&rebased);
        nk_copy_bytes_(target, &result, sizeof(result));
    }
}

/** Recomputes through the rebased sum each non-finite output of the dB row at @p b_gradient, from
 *  the dC column at @p c_gradient and F16 @p a, @p rows deep; finite outputs stay. */
NUMKONG_INLINE void nk_dots_gradients_rebase_row_f16_serial_(void const *c_gradient, nk_size_t c_gradient_stride,
                                                             void const *a, nk_size_t a_stride, nk_size_t rows,
                                                             nk_size_t depth, void *b_gradient) {
    if (nk_dots_gradients_finite_serial_(b_gradient, depth)) return;
    for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index) {
        nk_byte_t *target = (nk_byte_t *)b_gradient + depth_index * sizeof(nk_f32_t);
        if (nk_dots_gradients_finite_serial_(target, 1)) continue;
        nk_byte_t const *a_column = (nk_byte_t const *)a + depth_index * sizeof(nk_f16_t);
        nk_dots_gradients_rebased_serial_t rebased = {0, -(1 << 30), 0};
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_gradients_rebased_scan_serial_(
                &rebased, nk_dots_gradients_load_f32_serial_((nk_byte_t const *)c_gradient + row * c_gradient_stride),
                nk_dots_gradients_load_f16_serial_(a_column + row * a_stride));
        for (nk_size_t row = 0; row < rows; ++row)
            nk_dots_gradients_rebased_add_serial_(
                &rebased, nk_dots_gradients_load_f32_serial_((nk_byte_t const *)c_gradient + row * c_gradient_stride),
                nk_dots_gradients_load_f16_serial_(a_column + row * a_stride));
        nk_f32_t const result = nk_dots_gradients_rebased_f32_serial_(&rebased);
        nk_copy_bytes_(target, &result, sizeof(result));
    }
}

/*  The exact products over raw codes on both sides, which unpacked operands and the serial and
 *  Skylake packs share. */
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_nvfp4_serial_, nk_nvfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_load_f32_serial_, nk_ue4m3_split_serial_, /*block_size=*/16)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp4_serial_, nk_mxfp4_k, nk_e2m1_load_f32_serial_,
                                       nk_e2m1_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e2m3_serial_, nk_mxfp6e2m3_k, nk_e2m3_load_f32_serial_,
                                       nk_e2m3_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e3m2_serial_, nk_mxfp6e3m2_k, nk_e3m2_load_f32_serial_,
                                       nk_e3m2_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e4m3_serial_, nk_mxfp8e4m3_k, nk_e4m3_load_f32_serial_,
                                       nk_e4m3_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e5m2_serial_, nk_mxfp8e5m2_k, nk_e5m2_load_f32_serial_,
                                       nk_e5m2_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)

#pragma region Packed Tiles

#if defined(__NVCC_DIAG_PRAGMA_SUPPORT__) // NVCC's host pass warns of every `GCC unroll` it skips
#pragma nv_diagnostic push
#pragma nv_diag_suppress 1675
#endif

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#if NUMKONG_DTYPE_F64
nk_define_dots_pack_(nk_dots_pack_f64_serial_, nk_f64_k, nk_f64_t, nk_f64_t, nk_f64_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b64x2_serial_, nk_store_b128_serial_,
                     nk_partial_store_b64x2_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f64_serial_,
                     /*simd_width=*/2, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f64_serial_, nk_f64_t, nk_f64_t, nk_f64_t, nk_b128_vec_t, nk_dot_state_f64x2_serial_t,
                     nk_b256_vec_t, nk_dot_init_f64x2_serial, nk_load_b128_serial_, nk_partial_load_b64x2_serial_,
                     nk_load_b128_serial_, nk_partial_load_b64x2_serial_, nk_dot_update_f64x2_serial,
                     nk_dot_finalize_f64x2_serial, nk_store_b256_serial_, /*depth_simd_dimensions=*/2,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f64_serial_, nk_dots_tile_f64_serial_, nk_f64_t, nk_f64_t, nk_f64_t,
                       /*register_rows=*/2)
nk_define_dots_symmetric_(nk_dots_symmetric_f64_serial_, nk_dots_tile_f64_serial_, nk_dots_sums_none_serial_, nk_f64_t,
                          nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_F32
nk_define_dots_pack_(nk_dots_pack_f32_serial_, nk_f32_k, nk_f32_t, nk_f32_t, nk_f64_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                     nk_partial_store_b32x4_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f32_serial_,
                     /*simd_width=*/4, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f32_serial_, nk_f32_t, nk_f32_t, nk_f64_t, nk_b128_vec_t, nk_dot_state_f32x4_serial_t,
                     nk_b256_vec_t, nk_dot_init_f32x4_serial, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                     nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_dot_update_f32x4_serial,
                     nk_dot_finalize_f32x4_serial, nk_store_b256_serial_, /*depth_simd_dimensions=*/4,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f32_serial_, nk_dots_tile_f32_serial_, nk_f32_t, nk_f32_t, nk_f64_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f32_serial_, nk_dots_tile_f32_serial_, nk_dots_sums_none_serial_, nk_f32_t,
                          nk_f64_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_pack_(nk_dots_pack_f16_serial_, nk_f16_k, nk_f16_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_f16x4_to_f32x4_serial_, nk_partial_load_f16x4_to_f32x4_serial_, nk_store_b128_serial_,
                     nk_partial_store_b32x4_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f16_serial_,
                     /*simd_width=*/4, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f16_serial_, nk_f16_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_through_f32x4_serial_t, nk_b128_vec_t, nk_dot_init_through_f32x4_serial,
                     nk_load_f16x4_to_f32x4_serial_, nk_partial_load_f16x4_to_f32x4_serial_, nk_load_b128_serial_,
                     nk_partial_load_b32x4_serial_, nk_dot_update_through_f32x4_serial,
                     nk_dot_finalize_through_f32x4_serial, nk_store_b128_serial_, /*depth_simd_dimensions=*/4,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_f16_serial_, nk_f16_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_f16x8_serial_t, nk_b128_vec_t, nk_dot_init_f16x8_serial, nk_load_b128_serial_,
                     nk_partial_load_b16x8_serial_, nk_load_b128_serial_, nk_partial_load_b16x8_serial_,
                     nk_dot_update_f16x8_serial, nk_dot_finalize_f16x8_serial, nk_store_b128_serial_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f16_serial_, nk_dots_tile_f16_serial_, nk_f16_t, nk_f32_t, nk_f32_t,
                       /*register_rows=*/2)
nk_define_dots_symmetric_(nk_dots_symmetric_f16_serial_, nk_dots_tile_symmetric_f16_serial_, nk_dots_sums_none_serial_,
                          nk_f16_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_pack_(nk_dots_pack_bf16_serial_, nk_bf16_k, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b16x8_serial_, nk_store_b128_serial_,
                     nk_partial_store_b16x8_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_bf16_serial_,
                     /*simd_width=*/8, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_bf16_serial_, nk_bf16_t, nk_bf16_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_bf16x8_serial_t, nk_b128_vec_t, nk_dot_init_bf16x8_serial, nk_load_b128_serial_,
                     nk_partial_load_b16x8_serial_, nk_load_b128_serial_, nk_partial_load_b16x8_serial_,
                     nk_dot_update_bf16x8_serial, nk_dot_finalize_bf16x8_serial, nk_store_b128_serial_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_bf16_serial_, nk_dots_tile_bf16_serial_, nk_bf16_t, nk_bf16_t, nk_f32_t,
                       /*register_rows=*/2)
nk_define_dots_symmetric_(nk_dots_symmetric_bf16_serial_, nk_dots_tile_bf16_serial_, nk_dots_sums_none_serial_,
                          nk_bf16_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_I8
nk_define_dots_pack_(nk_dots_pack_i8_serial_, nk_i8_k, nk_i8_t, nk_i8_t, nk_u32_t, nk_b128_vec_t, nk_load_b128_serial_,
                     nk_partial_load_b8x16_serial_, nk_store_b128_serial_, nk_partial_store_b8x16_serial_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_i8_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_i8_serial_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b128_vec_t, nk_dot_state_i8x16_serial_t,
                     nk_b128_vec_t, nk_dot_init_i8x16_serial, nk_load_b128_serial_, nk_partial_load_b8x16_serial_,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_dot_update_i8x16_serial,
                     nk_dot_finalize_i8x16_serial, nk_store_b128_serial_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_i8_serial_, nk_dots_tile_i8_serial_, nk_i8_t, nk_i8_t, nk_i32_t,
                       /*register_rows=*/2)
nk_define_dots_symmetric_(nk_dots_symmetric_i8_serial_, nk_dots_tile_i8_serial_, nk_dots_sums_none_serial_, nk_i8_t,
                          nk_i32_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_pack_(nk_dots_pack_u8_serial_, nk_u8_k, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t, nk_load_b128_serial_,
                     nk_partial_load_b8x16_serial_, nk_store_b128_serial_, nk_partial_store_b8x16_serial_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u8_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_u8_serial_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t, nk_dot_state_u8x16_serial_t,
                     nk_b128_vec_t, nk_dot_init_u8x16_serial, nk_load_b128_serial_, nk_partial_load_b8x16_serial_,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_dot_update_u8x16_serial,
                     nk_dot_finalize_u8x16_serial, nk_store_b128_serial_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_u8_serial_, nk_dots_tile_u8_serial_, nk_u8_t, nk_u8_t, nk_u32_t,
                       /*register_rows=*/2)
nk_define_dots_symmetric_(nk_dots_symmetric_u8_serial_, nk_dots_tile_u8_serial_, nk_dots_sums_none_serial_, nk_u8_t,
                          nk_u32_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_(nk_dots_pack_e4m3_serial_, nk_e4m3_k, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e4m3_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e4m3_serial_, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e4m3x16_serial_t, nk_b128_vec_t, nk_dot_init_e4m3x16_serial, nk_load_b128_serial_,
                     nk_partial_load_b8x16_serial_, nk_load_b128_serial_, nk_partial_load_b8x16_serial_,
                     nk_dot_update_e4m3x16_serial, nk_dot_finalize_e4m3x16_serial, nk_store_b128_serial_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e4m3_serial_, nk_dots_tile_e4m3_serial_, nk_e4m3_t, nk_e4m3_t, nk_f32_t,
                       /*register_rows=*/2)
nk_define_dots_symmetric_(nk_dots_symmetric_e4m3_serial_, nk_dots_tile_e4m3_serial_, nk_dots_sums_none_serial_,
                          nk_e4m3_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_(nk_dots_pack_e5m2_serial_, nk_e5m2_k, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e5m2_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e5m2_serial_, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e5m2x16_serial_t, nk_b128_vec_t, nk_dot_init_e5m2x16_serial, nk_load_b128_serial_,
                     nk_partial_load_b8x16_serial_, nk_load_b128_serial_, nk_partial_load_b8x16_serial_,
                     nk_dot_update_e5m2x16_serial, nk_dot_finalize_e5m2x16_serial, nk_store_b128_serial_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e5m2_serial_, nk_dots_tile_e5m2_serial_, nk_e5m2_t, nk_e5m2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e5m2_serial_, nk_dots_tile_e5m2_serial_, nk_dots_sums_none_serial_,
                          nk_e5m2_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_serial_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e4m3_serial_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_serial_, nk_e4m3_t, nk_dot_operand_scaled_f32x16_serial_t,
                                  nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                  nk_load_scaled_mxfp8e4m3x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                  nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16, /*register_rows=*/4,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_serial_, nk_e4m3_t, nk_dot_operand_scaled_f32x16_serial_t,
                                   nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                   nk_load_scaled_mxfp8e4m3x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                   nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_serial_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m3_serial_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_serial_, nk_e2m3_t, nk_dot_operand_scaled_f32x16_serial_t,
                                  nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                  nk_load_scaled_mxfp6e2m3x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                  nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16, /*register_rows=*/4,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_serial_, nk_e2m3_t, nk_dot_operand_scaled_f32x16_serial_t,
                                   nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                   nk_load_scaled_mxfp6e2m3x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                   nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_(nk_dots_pack_mxfp6e3m2_serial_, nk_mxfp6e3m2_k, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e3m2_serial_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e3m2_serial_, nk_e3m2_t, nk_dot_operand_scaled_f32x16_serial_t,
                                  nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                  nk_load_scaled_mxfp6e3m2x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                  nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16, /*register_rows=*/4,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e3m2_serial_, nk_e3m2_t, nk_dot_operand_scaled_f32x16_serial_t,
                                   nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                   nk_load_scaled_mxfp6e3m2x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                   nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_serial_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e5m2_serial_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_serial_, nk_e5m2_t, nk_dot_operand_scaled_f32x16_serial_t,
                                  nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                  nk_load_scaled_mxfp8e5m2x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                  nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16, /*register_rows=*/4,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_serial_, nk_e5m2_t, nk_dot_operand_scaled_f32x16_serial_t,
                                   nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                   nk_load_scaled_mxfp8e5m2x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                   nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_(nk_dots_pack_e2m3_serial_, nk_e2m3_k, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m3_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e2m3_serial_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e2m3x16_serial_t, nk_b128_vec_t, nk_dot_init_e2m3x16_serial, nk_load_b128_serial_,
                     nk_partial_load_b8x16_serial_, nk_load_b128_serial_, nk_partial_load_b8x16_serial_,
                     nk_dot_update_e2m3x16_serial, nk_dot_finalize_e2m3x16_serial, nk_store_b128_serial_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e2m3_serial_, nk_dots_tile_e2m3_serial_, nk_e2m3_t, nk_e2m3_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m3_serial_, nk_dots_tile_e2m3_serial_, nk_dots_sums_none_serial_,
                          nk_e2m3_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_(nk_dots_pack_e2m1_serial_, nk_e2m1_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_e2m1_serial_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b64_vec_t,
                     nk_dot_state_e2m1x16_serial_t, nk_b128_vec_t, nk_dot_init_e2m1x16_serial, nk_load_b64_serial_,
                     nk_partial_load_b4x16_serial_, nk_load_b64_serial_, nk_partial_load_b4x16_serial_,
                     nk_dot_update_e2m1x16_serial, nk_dot_finalize_e2m1x16_serial, nk_store_b128_serial_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_e2m1_serial_, nk_dots_tile_e2m1_serial_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m1_serial_, nk_dots_tile_e2m1_serial_, nk_dots_sums_none_serial_,
                          nk_e2m1x2_t, nk_f32_t, /*dimensions_per_value=*/2, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_serial_, nk_nvfp4_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_serial_, nk_e2m1x2_t, nk_dot_operand_scaled_f32x16_serial_t,
                                  nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                  nk_load_scaled_nvfp4x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                  nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16, /*register_rows=*/4,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_serial_, nk_e2m1x2_t, nk_dot_operand_scaled_f32x16_serial_t,
                                   nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                   nk_load_scaled_nvfp4x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                   nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_serial_, nk_mxfp4_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m1_serial_, /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_serial_, nk_e2m1x2_t, nk_dot_operand_scaled_f32x16_serial_t,
                                  nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                  nk_load_scaled_mxfp4x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                  nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16, /*register_rows=*/4,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_serial_, nk_e2m1x2_t, nk_dot_operand_scaled_f32x16_serial_t,
                                   nk_dot_state_scaled_f32_serial_t, nk_dot_init_scaled_f32_serial_,
                                   nk_load_scaled_mxfp4x16_serial_, nk_dot_update_scaled_f32x16_serial_,
                                   nk_dot_reduce_scaled_f32_serial_, /*depth_simd_dimensions=*/16)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_(nk_dots_pack_e3m2_serial_, nk_e3m2_k, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e3m2_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e3m2_serial_, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e3m2x16_serial_t, nk_b128_vec_t, nk_dot_init_e3m2x16_serial, nk_load_b128_serial_,
                     nk_partial_load_b8x16_serial_, nk_load_b128_serial_, nk_partial_load_b8x16_serial_,
                     nk_dot_update_e3m2x16_serial, nk_dot_finalize_e3m2x16_serial, nk_store_b128_serial_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e3m2_serial_, nk_dots_tile_e3m2_serial_, nk_e3m2_t, nk_e3m2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e3m2_serial_, nk_dots_tile_e3m2_serial_, nk_dots_sums_none_serial_,
                          nk_e3m2_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_U4
nk_define_dots_pack_(nk_dots_pack_u4_serial_, nk_u4_k, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u4_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_u4_serial_, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b64_vec_t, nk_dot_state_u4x16_serial_t,
                     nk_b128_vec_t, nk_dot_init_u4x16_serial, nk_load_b64_serial_, nk_partial_load_b4x16_serial_,
                     nk_load_b64_serial_, nk_partial_load_b4x16_serial_, nk_dot_update_u4x16_serial,
                     nk_dot_finalize_u4x16_serial, nk_store_b128_serial_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_u4_serial_, nk_dots_tile_u4_serial_, nk_u4x2_t, nk_u4x2_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u4_serial_, nk_dots_tile_u4_serial_, nk_dots_sums_none_serial_, nk_u4x2_t,
                          nk_u32_t, /*dimensions_per_value=*/2, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_I4
nk_define_dots_pack_(nk_dots_pack_i4_serial_, nk_i4_k, nk_i4x2_t, nk_i4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_i4_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_i4_serial_, nk_i4x2_t, nk_i4x2_t, nk_i32_t, nk_b64_vec_t, nk_dot_state_i4x16_serial_t,
                     nk_b128_vec_t, nk_dot_init_i4x16_serial, nk_load_b64_serial_, nk_partial_load_b4x16_serial_,
                     nk_load_b64_serial_, nk_partial_load_b4x16_serial_, nk_dot_update_i4x16_serial,
                     nk_dot_finalize_i4x16_serial, nk_store_b128_serial_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_i4_serial_, nk_dots_tile_i4_serial_, nk_i4x2_t, nk_i4x2_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i4_serial_, nk_dots_tile_i4_serial_, nk_dots_sums_none_serial_, nk_i4x2_t,
                          nk_i32_t, /*dimensions_per_value=*/2, /*register_rows=*/2)
#endif

#if NUMKONG_DTYPE_U1
nk_define_dots_pack_(nk_dots_pack_u1_serial_, nk_u1_k, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_serial_, nk_partial_load_b8x16_serial_, nk_store_b128_serial_,
                     nk_partial_store_b8x16_serial_, nk_dots_pack_scales_bytes_serial_, nk_dots_sum_u1_serial_,
                     /*simd_width=*/16, /*dimensions_per_value=*/8)

nk_define_dots_tile_(nk_dots_tile_u1_serial_, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b128_vec_t,
                     nk_dot_state_u1x128_serial_t, nk_b128_vec_t, nk_dot_init_u1x128_serial, nk_load_b128_serial_,
                     nk_partial_load_b1x128_serial_, nk_load_b128_serial_, nk_partial_load_b1x128_serial_,
                     nk_dot_update_u1x128_serial, nk_dot_finalize_u1x128_serial, nk_store_b128_serial_,
                     /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/8)
nk_define_dots_packed_(nk_dots_packed_u1_serial_, nk_dots_tile_u1_serial_, nk_u1x8_t, nk_u1x8_t, nk_u32_t,
                       /*register_rows=*/2)
nk_define_dots_symmetric_(nk_dots_symmetric_u1_serial_, nk_dots_tile_u1_serial_, nk_dots_sums_none_serial_, nk_u1x8_t,
                          nk_u32_t, /*dimensions_per_value=*/8, /*register_rows=*/2)
#endif

#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#if defined(__NVCC_DIAG_PRAGMA_SUPPORT__)
#pragma nv_diagnostic pop
#endif

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_DOTS

/*  Plain entries stay out of the size-biased region, as GCC inlines no tile into a caller there. */
#if NUMKONG_DTYPE_F64
/* F64 GEMM: depth_simd_dimensions=2 (2 f64s = 16 bytes) */
nk_define_dots_pack_entries_(f64, serial, nk_f64_t, nk_f64_t, nk_dots_pack_f64_serial_, /*depth_simd_dimensions=*/2,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f64, serial, nk_f64_t, nk_dots_packed_f64_serial_, nk_dots_symmetric_f64_serial_)
#endif

#if NUMKONG_DTYPE_F32
/* F32 GEMM: depth_simd_dimensions=4 (4 f32s = 16 bytes) */
nk_define_dots_pack_entries_(f32, serial, nk_f32_t, nk_f64_t, nk_dots_pack_f32_serial_, /*depth_simd_dimensions=*/4,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f32, serial, nk_f64_t, nk_dots_packed_f32_serial_, nk_dots_symmetric_f32_serial_)
#endif

#if NUMKONG_DTYPE_F16
/* F16 packed GEMM: pre-upcast B to f32 and process 4 logical dimensions per 128-bit step. */
nk_define_dots_pack_entries_(f16, serial, nk_f32_t, nk_f32_t, nk_dots_pack_f16_serial_, /*depth_simd_dimensions=*/4,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f16, serial, nk_f32_t, nk_dots_packed_f16_serial_, nk_dots_symmetric_f16_serial_)
#endif

#if NUMKONG_DTYPE_BF16
/* BF16 GEMM: depth_simd_dimensions=8 (8 bf16s = 16 bytes), F32 accumulator */
nk_define_dots_pack_entries_(bf16, serial, nk_bf16_t, nk_f32_t, nk_dots_pack_bf16_serial_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, bf16, serial, nk_f32_t, nk_dots_packed_bf16_serial_, nk_dots_symmetric_bf16_serial_)
#endif

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=16 (16 i8s = 16 bytes), I32 accumulator */
nk_define_dots_pack_entries_(i8, serial, nk_i8_t, nk_u32_t, nk_dots_pack_i8_serial_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, i8, serial, nk_i32_t, nk_dots_packed_i8_serial_, nk_dots_symmetric_i8_serial_)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=16 (16 u8s = 16 bytes), U32 accumulator */
nk_define_dots_pack_entries_(u8, serial, nk_u8_t, nk_u32_t, nk_dots_pack_u8_serial_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u8, serial, nk_u32_t, nk_dots_packed_u8_serial_, nk_dots_symmetric_u8_serial_)
#endif

#if NUMKONG_DTYPE_E4M3
/* E4M3 GEMM: depth_simd_dimensions=16 (16 e4m3s = 16 bytes), F32 accumulator */
nk_define_dots_pack_entries_(e4m3, serial, nk_e4m3_t, nk_f32_t, nk_dots_pack_e4m3_serial_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e4m3, serial, nk_f32_t, nk_dots_packed_e4m3_serial_, nk_dots_symmetric_e4m3_serial_)
#endif

#if NUMKONG_DTYPE_E5M2
/* E5M2 GEMM: depth_simd_dimensions=16 (16 e5m2s = 16 bytes), F32 accumulator */
nk_define_dots_pack_entries_(e5m2, serial, nk_e5m2_t, nk_f32_t, nk_dots_pack_e5m2_serial_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e5m2, serial, nk_f32_t, nk_dots_packed_e5m2_serial_, nk_dots_symmetric_e5m2_serial_)
#endif

#if NUMKONG_DTYPE_E2M3
/* E2M3 GEMM: depth_simd_dimensions=16 (16 e2m3s = 16 bytes), F32 accumulator */
nk_define_dots_pack_entries_(e2m3, serial, nk_e2m3_t, nk_f32_t, nk_dots_pack_e2m3_serial_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m3, serial, nk_f32_t, nk_dots_packed_e2m3_serial_, nk_dots_symmetric_e2m3_serial_)
#endif

#if NUMKONG_DTYPE_E2M1
/* E2M1 GEMM: depth_simd_dimensions=16, 8 bytes = 16 nibbles, doubled values in I32 accumulator */
nk_define_dots_pack_entries_(e2m1, serial, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_e2m1_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m1, serial, nk_f32_t, nk_dots_packed_e2m1_serial_, nk_dots_symmetric_e2m1_serial_)
#endif

#if NUMKONG_DTYPE_E3M2
/* E3M2 GEMM: depth_simd_dimensions=16 (16 e3m2s = 16 bytes), F32 accumulator */
nk_define_dots_pack_entries_(e3m2, serial, nk_e3m2_t, nk_f32_t, nk_dots_pack_e3m2_serial_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e3m2, serial, nk_f32_t, nk_dots_packed_e3m2_serial_, nk_dots_symmetric_e3m2_serial_)
#endif

#if NUMKONG_DTYPE_U4
/* U4 GEMM: u4x2 for both A and B */
nk_define_dots_pack_entries_(u4, serial, nk_u4x2_t, nk_u32_t, nk_dots_pack_u4_serial_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u4, serial, nk_u32_t, nk_dots_packed_u4_serial_, nk_dots_symmetric_u4_serial_)
#endif

#if NUMKONG_DTYPE_I4
/* I4 GEMM: i4x2 for both A and B */
nk_define_dots_pack_entries_(i4, serial, nk_i4x2_t, nk_u32_t, nk_dots_pack_i4_serial_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, i4, serial, nk_i32_t, nk_dots_packed_i4_serial_, nk_dots_symmetric_i4_serial_)
#endif

#if NUMKONG_DTYPE_U1
/* U1 GEMM: u1x8 for both A and B */
nk_define_dots_pack_entries_(u1, serial, nk_u1x8_t, nk_u32_t, nk_dots_pack_u1_serial_, /*depth_simd_dimensions=*/128,
                             /*dimensions_per_value=*/8, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u1, serial, nk_u32_t, nk_dots_packed_u1_serial_, nk_dots_symmetric_u1_serial_)
#endif

/*  Keep the serial instantiations below actually scalar, regardless of build type. They are the
 *  dispatch floor that runs on every CPU of the architecture; without this, -O3 + LTO can
 *  vectorize or clone them under AVX-512 callers in dispatch_*.c, emitting instructions the CPUs
 *  that need this path lack, and ~1 MB of extra binary.
 *
 *  Clang gets no blanket region here, as the kernels inline @c always_inline drivers and tiles,
 *  which it rejects under @c noinline; `no-ipa-cp-clone` stops the cloning instead. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

/*  Size bias for release. Gated on NDEBUG so Debug builds keep -O0 for stepping. */
#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("s", on)
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif
#endif

/*  Block-scaled serial products tile exact step partials times exact scale products in rebased F32
 *  over raw packs and panels; cells past each format's window take the exact path. */
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_serial_, nk_dots_pack_mxfp8e4m3_serial_,
                                    nk_dots_tile_mxfp8e4m3_serial_, nk_dots_sumsq_mxfp8e4m3_serial_,
                                    nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_serial_, nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k,
                                    nk_mxfp8e4m3_cref_t, nk_e4m3_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_serial_, nk_dots_pack_mxfp8e4m3_serial_,
                                       nk_dots_tile_mxfp8e4m3_serial_, nk_dots_sumsq_mxfp8e4m3_serial_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_serial_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_e4m3_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                       /*register_columns=*/4)

nk_define_dots_pack_entries_(mxfp8e4m3, serial, nk_e4m3_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e4m3, serial, nk_f32_t, nk_dots_packed_mxfp8e4m3_serial_,
                        nk_dots_symmetric_mxfp8e4m3_serial_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_serial_, nk_dots_pack_mxfp6e2m3_serial_,
                                    nk_dots_tile_mxfp6e2m3_serial_, nk_dots_sumsq_mxfp6e2m3_serial_,
                                    nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_serial_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_e2m3_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_serial_, nk_dots_pack_mxfp6e2m3_serial_,
                                       nk_dots_tile_mxfp6e2m3_serial_, nk_dots_sumsq_mxfp6e2m3_serial_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_serial_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_e2m3_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                       /*register_columns=*/4)

nk_define_dots_pack_entries_(mxfp6e2m3, serial, nk_e2m3_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, serial, nk_f32_t, nk_dots_packed_mxfp6e2m3_serial_,
                        nk_dots_symmetric_mxfp6e2m3_serial_)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e3m2_serial_, nk_dots_pack_mxfp6e3m2_serial_,
                                    nk_dots_tile_mxfp6e3m2_serial_, nk_dots_sumsq_mxfp6e3m2_serial_,
                                    nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_serial_, nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k,
                                    nk_mxfp6e3m2_cref_t, nk_e3m2_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e3m2_serial_, nk_dots_pack_mxfp6e3m2_serial_,
                                       nk_dots_tile_mxfp6e3m2_serial_, nk_dots_sumsq_mxfp6e3m2_serial_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_serial_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_e3m2_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                       /*register_columns=*/4)

nk_define_dots_pack_entries_(mxfp6e3m2, serial, nk_e3m2_t, nk_f32_t, nk_dots_pack_mxfp6e3m2_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e3m2, serial, nk_f32_t, nk_dots_packed_mxfp6e3m2_serial_,
                        nk_dots_symmetric_mxfp6e3m2_serial_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_serial_, nk_dots_pack_mxfp8e5m2_serial_,
                                    nk_dots_tile_mxfp8e5m2_serial_, nk_dots_sumsq_mxfp8e5m2_serial_,
                                    nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_serial_, nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k,
                                    nk_mxfp8e5m2_cref_t, nk_e5m2_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_serial_, nk_dots_pack_mxfp8e5m2_serial_,
                                       nk_dots_tile_mxfp8e5m2_serial_, nk_dots_sumsq_mxfp8e5m2_serial_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_serial_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_e5m2_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                       /*register_columns=*/4)

nk_define_dots_pack_entries_(mxfp8e5m2, serial, nk_e5m2_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e5m2, serial, nk_f32_t, nk_dots_packed_mxfp8e5m2_serial_,
                        nk_dots_symmetric_mxfp8e5m2_serial_)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_serial_, nk_dots_pack_nvfp4_serial_,
                                    nk_dots_tile_nvfp4_serial_, nk_dots_sumsq_nvfp4_serial_,
                                    nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_serial_, nk_dot_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_e2m1x2_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_serial_, nk_dots_pack_nvfp4_serial_,
                                       nk_dots_tile_nvfp4_serial_, nk_dots_sumsq_nvfp4_serial_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_serial_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_e2m1x2_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/4)

nk_define_dots_pack_entries_(nvfp4, serial, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_nvfp4_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, nvfp4, serial, nk_f32_t, nk_dots_packed_nvfp4_serial_, nk_dots_symmetric_nvfp4_serial_)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_serial_, nk_dots_pack_mxfp4_serial_,
                                    nk_dots_tile_mxfp4_serial_, nk_dots_sumsq_mxfp4_serial_,
                                    nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_serial_, nk_dot_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_e2m1x2_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_serial_, nk_dots_pack_mxfp4_serial_,
                                       nk_dots_tile_mxfp4_serial_, nk_dots_sumsq_mxfp4_serial_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_serial_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_e2m1x2_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/4)

nk_define_dots_pack_entries_(mxfp4, serial, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_mxfp4_serial_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp4, serial, nk_f32_t, nk_dots_packed_mxfp4_serial_, nk_dots_symmetric_mxfp4_serial_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_serial(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/8, sizeof(nk_bf16_t),
                                                              columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_byte_t const *source = (nk_byte_t const *)(b + column);
        nk_bf16_t *row = packed + column * values_stride;
        for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index)
            nk_copy_bytes_(row + depth_index, source + depth_index * b_stride, sizeof(nk_bf16_t));
        for (nk_size_t pad = depth; pad < values_stride; ++pad) row[pad] = 0;
        norms[column] = nk_dots_sumsq_bf16_serial_(row, depth, sizeof(nk_bf16_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_serial(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                           nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                           nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/4, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_byte_t const *source = (nk_byte_t const *)(b + column);
        nk_f32_t *row = packed + column * values_stride;
        nk_f32_t sumsq = 0;
        for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index) {
            nk_f16_t value;
            nk_copy_bytes_(&value, source + depth_index * b_stride, sizeof(value));
            nk_f16_to_f32_serial_(&value, row + depth_index);
            sumsq += row[depth_index] * row[depth_index];
        }
        for (nk_size_t pad = depth; pad < values_stride; ++pad) row[pad] = 0;
        norms[column] = sumsq;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_serial(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                           nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                           nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/4, sizeof(nk_f32_t),
                                                              columns_begin);
    nk_f32_t *packed = (nk_f32_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f64_t *norms = (nk_f64_t *)(packed + columns * values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column) {
        nk_byte_t const *source = (nk_byte_t const *)(b + column);
        nk_f32_t *row = packed + column * values_stride;
        for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index)
            nk_copy_bytes_(row + depth_index, source + depth_index * b_stride, sizeof(nk_f32_t));
        for (nk_size_t pad = depth; pad < values_stride; ++pad) row[pad] = 0;
        norms[column] = nk_dots_sumsq_f32_serial_(row, depth, sizeof(nk_f32_t));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_bf16_serial(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_bf16_serial(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                             nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t c_gradient_stride,
                                                             nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const zero = 0;
    for (nk_size_t column = 0; column < columns; ++column)
        for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index)
            nk_copy_bytes_((nk_byte_t *)b_gradient + column * b_gradient_stride + depth_index * sizeof(nk_f32_t), &zero,
                           sizeof(zero));
    for (nk_size_t row = 0; row < rows; ++row) {
        nk_byte_t const *c_gradient_row = (nk_byte_t const *)c_gradient + row * c_gradient_stride;
        nk_byte_t const *a_row = (nk_byte_t const *)a + row * a_stride;
        for (nk_size_t column = 0; column < columns; ++column) {
            nk_f32_t const output_gradient = nk_dots_gradients_load_f32_serial_(c_gradient_row +
                                                                                column * sizeof(nk_f32_t));
            nk_byte_t *b_gradient_row = (nk_byte_t *)b_gradient + column * b_gradient_stride;
            for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index) {
                nk_byte_t *target = b_gradient_row + depth_index * sizeof(nk_f32_t);
                nk_f32_t const sum = nk_dots_gradients_load_f32_serial_(target) +
                                     output_gradient *
                                         nk_dots_gradients_load_bf16_serial_(a_row + depth_index * sizeof(nk_bf16_t));
                nk_copy_bytes_(target, &sum, sizeof(sum));
            }
        }
    }
    for (nk_size_t column = 0; column < columns; ++column)
        nk_dots_gradients_rebase_row_bf16_serial_((nk_byte_t const *)c_gradient + column * sizeof(nk_f32_t),
                                                  c_gradient_stride, a, a_stride, rows, depth,
                                                  (nk_byte_t *)b_gradient + column * b_gradient_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_f16_serial(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dots_packed_gradients_f16_serial(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                            nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                            nk_size_t depth, nk_size_t c_gradient_stride,
                                                            nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                            void *workspace, nk_size_t workspace_bytes,
                                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const zero = 0;
    for (nk_size_t column = 0; column < columns; ++column)
        for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index)
            nk_copy_bytes_((nk_byte_t *)b_gradient + column * b_gradient_stride + depth_index * sizeof(nk_f32_t), &zero,
                           sizeof(zero));
    for (nk_size_t row = 0; row < rows; ++row) {
        nk_byte_t const *c_gradient_row = (nk_byte_t const *)c_gradient + row * c_gradient_stride;
        nk_byte_t const *a_row = (nk_byte_t const *)a + row * a_stride;
        for (nk_size_t column = 0; column < columns; ++column) {
            nk_f32_t const output_gradient = nk_dots_gradients_load_f32_serial_(c_gradient_row +
                                                                                column * sizeof(nk_f32_t));
            nk_byte_t *b_gradient_row = (nk_byte_t *)b_gradient + column * b_gradient_stride;
            for (nk_size_t depth_index = 0; depth_index < depth; ++depth_index) {
                nk_byte_t *target = b_gradient_row + depth_index * sizeof(nk_f32_t);
                nk_f32_t const sum = nk_dots_gradients_load_f32_serial_(target) +
                                     output_gradient *
                                         nk_dots_gradients_load_f16_serial_(a_row + depth_index * sizeof(nk_f16_t));
                nk_copy_bytes_(target, &sum, sizeof(sum));
            }
        }
    }
    for (nk_size_t column = 0; column < columns; ++column)
        nk_dots_gradients_rebase_row_f16_serial_((nk_byte_t const *)c_gradient + column * sizeof(nk_f32_t),
                                                 c_gradient_stride, a, a_stride, rows, depth,
                                                 (nk_byte_t *)b_gradient + column * b_gradient_stride);
    return nk_success_k;
}

#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("", on)
#elif defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_SERIAL

/**
 *  @brief Generates the public packed and symmetric distances of one plain dtype on one capability,
 *      with their workspace queries, from the dot products of the same dtype.
 *
 *  Dots land in the output first, and @c from_dot_fn turns four of them at a time into distances. A
 *  symmetric matrix keeps the squared norms of its rows on its diagonal until the last step.
 *
 *  @param[in] metric_name One of @c angular, @c euclidean, @c hamming and @c jaccard.
 *  @param[in] dots_packed_fn The public packed dots, over the same pack.
 *  @param[in] dots_symmetric_fn The public symmetric dots.
 *  @param[in] from_dot_fn void fn(vec_type const *dots, norm_type query_norm, vec_type const
 *      *target_norms, vec_type *results).
 *  @param[in] sumsq_fn norm_type fn(input_type const *, nk_size_t depth, nk_size_t stride).
 *  @param[in] load_fn Loads four dots or norms, as wide as each other.
 */
#define nk_define_dots_normalized_entries_(metric_name, input_type_name, isa_suffix, input_type, dot_type, norm_type,  \
                                           result_type, vec_type, dots_packed_fn, dots_symmetric_fn, from_dot_fn,      \
                                           sumsq_fn, load_fn, partial_load_fn, store_fn, partial_store_fn)             \
    NUMKONG_API nk_status_t nk_##metric_name##s_packed_workspace_##input_type_name##_##isa_suffix(                     \
        nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_workspace_t *workspace, nk_stream_t stream) {           \
        nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);                                  \
        nk_workspace_fill_device_(workspace, 0, 0, 0);                                                                 \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric_name##s_packed_##input_type_name##_##isa_suffix(                               \
        input_type const *a, void const *b_packed, result_type *c, nk_size_t rows, nk_size_t columns, nk_size_t depth, \
        nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {      \
        nk_status_t const status = dots_packed_fn(a, b_packed, (dot_type *)c, rows, columns, depth, a_stride,          \
                                                  c_stride, workspace, workspace_bytes, stream);                       \
        if (status != nk_success_k) return status;                                                                     \
        nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;               \
        norm_type const *b_norms = (norm_type const *)nk_advance_bytes_const_(header, header->norms_offset);           \
        /* Only BF16 sums leave F32's range, so only its cells past the norm window recount */                         \
        int const columns_in_range = nk_##input_type_name##_k != nk_bf16_k ||                                          \
                                     nk_dots_all_in_range_bf16_serial_((nk_f32_t const *)b_norms, columns, depth);     \
        for (nk_size_t row = 0; row < rows; ++row) {                                                                   \
            input_type const *a_row = (input_type const *)nk_advance_bytes_const_(a, row * a_stride);                  \
            norm_type const query_norm = sumsq_fn(a_row, depth, sizeof(input_type));                                   \
            result_type *results = (result_type *)nk_advance_bytes_(c, row * c_stride);                                \
            dot_type const *dots = (dot_type const *)results;                                                          \
            nk_size_t column = 0;                                                                                      \
            for (; column + 4 <= columns; column += 4) {                                                               \
                vec_type dots_vec, norms_vec, results_vec;                                                             \
                load_fn(dots + column, &dots_vec);                                                                     \
                load_fn(b_norms + column, &norms_vec);                                                                 \
                from_dot_fn(&dots_vec, query_norm, &norms_vec, &results_vec);                                          \
                store_fn(&results_vec, results + column);                                                              \
            }                                                                                                          \
            if (column < columns) {                                                                                    \
                vec_type dots_vec = {{0}}, norms_vec = {{0}}, results_vec;                                             \
                partial_load_fn(dots + column, &dots_vec, columns - column);                                           \
                partial_load_fn(b_norms + column, &norms_vec, columns - column);                                       \
                from_dot_fn(&dots_vec, query_norm, &norms_vec, &results_vec);                                          \
                partial_store_fn(&results_vec, results + column, columns - column);                                    \
            }                                                                                                          \
            nk_f32_t const row_norm = (nk_f32_t)query_norm;                                                            \
            int const row_in_range = nk_##input_type_name##_k != nk_bf16_k ||                                          \
                                     (columns_in_range &&                                                              \
                                      nk_dots_norms_in_range_bf16_serial_(row_norm, row_norm, depth));                 \
            for (column = 0; !row_in_range && column < columns; ++column) {                                            \
                norm_type column_norm;                                                                                 \
                nk_copy_bytes_(&column_norm, (nk_byte_t const *)b_norms + column * sizeof(column_norm),                \
                               sizeof(column_norm));                                                                   \
                if (nk_dots_norms_in_range_bf16_serial_(row_norm, (nk_f32_t)column_norm, depth)) continue;             \
                nk_bf16_strided_t const b_values = nk_cap_##isa_suffix##_k == nk_cap_powermma_k                        \
                                                       ? nk_dots_packed_column_panels_bf16_serial_(b_packed, column)   \
                                                       : nk_dots_packed_column_bf16_serial_(b_packed, column);         \
                result_type const distance = (result_type)(nk_kernel_##metric_name##_k == nk_kernel_angular_k          \
                                                               ? nk_angular_rescaled_bf16_serial_(                     \
                                                                     (nk_bf16_t const *)a_row, b_values, depth)        \
                                                               : nk_euclidean_rescaled_bf16_serial_(                   \
                                                                     (nk_bf16_t const *)a_row, b_values, depth));      \
                nk_copy_bytes_((nk_byte_t *)results + column * sizeof(distance), &distance, sizeof(distance));         \
            }                                                                                                          \
        }                                                                                                              \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric_name##s_symmetric_workspace_##input_type_name##_##isa_suffix(                  \
        nk_size_t vector_count, nk_size_t depth, nk_size_t rows_begin, nk_size_t rows_end, nk_workspace_t *workspace,  \
        nk_stream_t stream) {                                                                                          \
        nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream); \
        nk_workspace_fill_device_(workspace, 0, 0, 0);                                                                 \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric_name##s_symmetric_##input_type_name##_##isa_suffix(                            \
        input_type const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, result_type *result,     \
        nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, \
        nk_stream_t stream) {                                                                                          \
        rows_end = nk_min_of_two(rows_end, vector_count);                                                              \
        nk_status_t const status = dots_symmetric_fn(vectors, vector_count, depth, stride, (dot_type *)result,         \
                                                     result_stride, rows_begin, rows_end, workspace, workspace_bytes,  \
                                                     stream);                                                          \
        if (status != nk_success_k) return status;                                                                     \
        for (nk_size_t row = rows_begin; row < rows_end; ++row) {                                                      \
            norm_type *row_norms = (norm_type *)nk_advance_bytes_(result, row * result_stride);                        \
            row_norms[row] = sumsq_fn((input_type const *)nk_advance_bytes_const_(vectors, row * stride), depth,       \
                                      sizeof(input_type));                                                             \
        }                                                                                                              \
        /* Columns go in chunks, so each one's norm is summed once and reused by every row */                          \
        norm_type column_norms[256];                                                                                   \
        for (nk_size_t chunk_first = 0; chunk_first < vector_count; chunk_first += 256) {                              \
            nk_size_t const chunk_end = nk_min_of_two(chunk_first + 256, vector_count);                                \
            for (nk_size_t column = chunk_first; column < chunk_end; ++column)                                         \
                column_norms[column - chunk_first] = sumsq_fn(                                                         \
                    (input_type const *)nk_advance_bytes_const_(vectors, column * stride), depth, sizeof(input_type)); \
            /* Only BF16 sums leave F32's range, so only its cells past the norm window recount */                     \
            int const chunk_in_range = nk_##input_type_name##_k != nk_bf16_k ||                                        \
                                       nk_dots_all_in_range_bf16_serial_((nk_f32_t const *)column_norms,               \
                                                                         chunk_end - chunk_first, depth);              \
            for (nk_size_t row = rows_begin; row < rows_end; ++row) {                                                  \
                nk_size_t const column_first = nk_max_of_two(row + 1, chunk_first);                                    \
                if (column_first >= chunk_end) continue;                                                               \
                result_type *results = (result_type *)nk_advance_bytes_(result, row * result_stride);                  \
                dot_type const *dots = (dot_type const *)results;                                                      \
                norm_type const *row_norms = (norm_type const *)results;                                               \
                norm_type const query_norm = row_norms[row];                                                           \
                nk_size_t column = column_first;                                                                       \
                for (; column + 4 <= chunk_end; column += 4) {                                                         \
                    vec_type dots_vec, norms_vec, results_vec;                                                         \
                    load_fn(&column_norms[column - chunk_first], &norms_vec);                                          \
                    load_fn(dots + column, &dots_vec);                                                                 \
                    from_dot_fn(&dots_vec, query_norm, &norms_vec, &results_vec);                                      \
                    store_fn(&results_vec, results + column);                                                          \
                }                                                                                                      \
                if (column < chunk_end) {                                                                              \
                    vec_type dots_vec = {{0}}, norms_vec = {{0}}, results_vec;                                         \
                    partial_load_fn(dots + column, &dots_vec, chunk_end - column);                                     \
                    partial_load_fn(&column_norms[column - chunk_first], &norms_vec, chunk_end - column);              \
                    from_dot_fn(&dots_vec, query_norm, &norms_vec, &results_vec);                                      \
                    partial_store_fn(&results_vec, results + column, chunk_end - column);                              \
                }                                                                                                      \
                if (nk_##input_type_name##_k != nk_bf16_k ||                                                           \
                    (chunk_in_range &&                                                                                 \
                     nk_dots_norms_in_range_bf16_serial_((nk_f32_t)query_norm, (nk_f32_t)query_norm, depth)))          \
                    continue;                                                                                          \
                nk_dots_recompute_symmetric_bf16_serial_(                                                              \
                    nk_kernel_##metric_name##_k, (nk_bf16_t const *)nk_advance_bytes_const_(vectors, row * stride),    \
                    (nk_f32_t)query_norm, (nk_bf16_t const *)nk_advance_bytes_const_(vectors, column_first * stride),  \
                    stride, (nk_f32_t const *)&column_norms[column_first - chunk_first], chunk_end - column_first,     \
                    depth, (nk_f32_t *)(results + column_first));                                                      \
            }                                                                                                          \
        }                                                                                                              \
        for (nk_size_t row = rows_begin; row < rows_end; ++row) {                                                      \
            result_type *results = (result_type *)nk_advance_bytes_(result, row * result_stride);                      \
            results[row] = 0;                                                                                          \
        }                                                                                                              \
        return nk_success_k;                                                                                           \
    }

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_DOTS_SERIAL_H
