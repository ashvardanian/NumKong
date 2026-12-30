/**
 *  @file include/numkong/dots/simt.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batched Dot Products on the SIMT cores of every CUDA and ROCm device.
 *
 *  @sa c/numkong/dots.h
 *
 *  The portable half of the baseline every other GPU capability stands on, as serial is on the CPU:
 *  no matrix unit and no vendor instruction. F64 inputs sum in Dot2 and F32 inputs in F64 on the
 *  F64 tile. Every narrower type folds 32-bit words on the B32 tile: integers into wrapping I32 or
 *  U32 like the serial backends, and the 16-bit and narrower floats into F32. Each of 256 threads
 *  owns a 4 × 4 grid of one 64 × 64 output tile, over 16-word slabs staged in shared memory. The
 *  pack stores rows as they are, padded to 16 bytes, with the serial backends' norm types.
 *
 *  Every tensor tile of the other capabilities builds on the contract and kernel generators here, so
 *  the file runs from the contract to device code, then to the tiles' portable stages. The tiles
 *  themselves live beside this file: each vendor's F64 tile, merging lanes and rounding through its
 *  own primitives, and each capability's B32 tile, folding through its own dot instructions, in
 *  <tt>cuda.cuh</tt>, <tt>rocm.cuh</tt> and <tt>cdna3.cuh</tt>, which also size, launch and export them.
 *
 *  @sa include/numkong/dots/cuda.cuh
 *  @sa include/numkong/dots/rocm.cuh
 *  @sa include/numkong/dots/cdna3.cuh
 */
#ifndef NUMKONG_DOTS_SIMT_CUH
#define NUMKONG_DOTS_SIMT_CUH

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#include "numkong/dots/serial.h" // `nk_dots_tensor_factor_t`
#include "numkong/simt.cuh"      // `nk_diagonal_band_row_range_simt_`
#include "numkong/cast/simt.cuh" // `nk_e4m3_to_f32_simt_`, `nk_f32_to_f16_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  The baseline tiles' launch shape, the same on every vendor. AMD blocks stay whole multiples of
 *  64 threads, so they hold whole wavefronts of either width. The grid side counts the threads
 *  along each side of a tile, and each block of a device pack holds 8 groups of 32 lanes, the
 *  threads its launch passes and its kernel is bounded by. A pack from the transpose stages tiles
 *  of 128 bytes of columns by a depth of 128 rows in shared memory. */
#pragma region Configuration

enum {
    nk_dots_threads_simt_k = 256,
    nk_dots_tile_simt_k = 64,
    nk_dots_shared_bytes_simt_k = 0,
    nk_dots_slab_bytes_simt_k = 64,
    nk_dots_thread_tile_simt_k = 4,
    nk_dots_slab_simt_k = 16,
    nk_dots_slab_log2_simt_k = 4,
    nk_dots_loads_simt_k = nk_dots_tile_simt_k * nk_dots_slab_simt_k / nk_dots_threads_simt_k,
    nk_dots_grid_side_simt_k = nk_dots_tile_simt_k / nk_dots_thread_tile_simt_k,
    nk_dots_pack_groups_k = 8,
    nk_dots_pack_threads_simt_k = nk_dots_pack_groups_k * 32,
    nk_dots_pack_transpose_depth_k = 128,
};

nk_static_assert_(nk_dots_grid_side_simt_k *nk_dots_grid_side_simt_k == nk_dots_threads_simt_k, nk_dots_grid_is_square);
nk_static_assert_(nk_dots_threads_simt_k % 64 == 0, nk_dots_blocks_hold_whole_wavefronts);
nk_static_assert_(nk_dots_threads_simt_k % nk_dots_slab_simt_k == 0 && nk_dots_slab_simt_k <= 32,
                  nk_dots_slab_fits_a_warp);

/** Elements of depth one staged 32-bit word holds, by the shape of the word. */
enum {
    nk_dots_dimensions_f32x1_simt_k = 1,
    nk_dots_dimensions_f16x2_simt_k = 2,
    nk_dots_dimensions_b8x4_simt_k = 4,
    nk_dots_dimensions_b4x8_simt_k = 8,
};

/** What a tile turns each dot product into. */
typedef enum {

    /** The dot product itself. */
    nk_dots_metric_dot_k,

    /** 1 − dot / (‖a‖ ‖b‖), clamped at 0. */
    nk_dots_metric_angular_k,

    /** √(‖a‖² + ‖b‖² − 2 · dot), clamped at 0. */
    nk_dots_metric_euclidean_k,
} nk_dots_metric_t;

/** Everything one launch shares, passed by value as the kernels' only argument. */
typedef struct {

    /** Row-major A, or the vectors for @c symmetric. */
    nk_byte_t const *a;

    /** Packed B rows past the header, or the vectors again for @c symmetric. */
    nk_byte_t const *b;

    /** Row-major output, indexed by absolute row. */
    void *c;

    /** First output row. */
    nk_size_t rows_begin;

    /** One past the last output row. */
    nk_size_t rows_end;

    /** Output columns, the rows of B. */
    nk_size_t column_count;

    /** Bytes of depth per row, past which A and B read as zeros. */
    nk_size_t depth_bytes;

    /** Elements of depth per row, which the baseline tiles count in. */
    nk_size_t depth;

    /** Bytes between rows of A. */
    nk_size_t a_stride;

    /** Bytes between rows of B. */
    nk_size_t b_stride;

    /** Bytes between rows of C. */
    nk_size_t c_stride;

    /** One scale byte per block of each A row, or NULL for plain dtypes. */
    nk_byte_t const *a_scales;

    /** One scale byte per block of each B row: the pack's scale rows, or the vectors' for
     *  @c symmetric. */
    nk_byte_t const *b_scales;

    /** Bytes between scale rows of A and of B. */
    nk_size_t a_scales_stride, b_scales_stride;

    /** Tensor scales of A and of B in device memory, or NULL for 1. */
    nk_f32_t const *a_tensor_scale, *b_tensor_scale;

    /** 64-byte slabs of depth, which the tensor tiles count in. */
    nk_size_t depth_slabs;

    /** Output tiles per row of tiles. */
    nk_size_t column_tiles;

    /** Rows and columns of an output tile, and the row tiles of a group, which the blocks walk down
     *  before moving right, so the group's A rows stay in L2: 1 for row-major order.
     *  Gram matrices ignore groups and walk their band row by row. */
    nk_size_t tile_rows, tile_columns, group_rows;

    /** Output tiles in all, which the blocks walk with a stride of the grid: for a launch cutting
     *  pieces, only those inside its band. */
    nk_size_t tiles;

    /** The first tiles, a whole number of grid strides, which the blocks walk undivided, before the
     *  rest spread by slabs over the first @c spread_blocks blocks; or all @c tiles and none. */
    nk_size_t whole_tiles, spread_blocks;

    /** Two slots per spreading block, for the partial sums and norms of its piece stopping short of
     *  a tile's depth and of its piece ending one, or NULL. */
    nk_byte_t *slots;

    /** Column norms past the packed rows, which only a @c packed metric reads. */
    void const *b_norms;
} nk_dots_tile_arguments_t;

/** What the accumulators hold and how they reach the output. */
typedef enum {

    /** F32 sums, stored times the output scale. */
    nk_dots_epilogue_f32_k,

    /** Integer sums, stored as they are. */
    nk_dots_epilogue_i32_k,

    /** Integer sums of scaled codes, converted and stored times the output scale. */
    nk_dots_epilogue_i32_to_f32_k,

    /** Integer sums of U8 codes offset by −128, restored from the byte sums. */
    nk_dots_epilogue_offset_u32_k,
} nk_dots_epilogue_t;

/** How squared norms are stored, which also fixes the precision a metric is computed in. */
typedef enum {

    /** F32 in true units. */
    nk_dots_norm_f32_k,

    /** F64. */
    nk_dots_norm_f64_k,

    /** Wrapping U32 sums of a signed integer type, whose dots are I32. */
    nk_dots_norm_i32_k,

    /** Wrapping U32 sums of an unsigned integer type, whose dots are U32. */
    nk_dots_norm_u32_k,
} nk_dots_norm_t;

#pragma endregion Configuration

#pragma region Pack Layout

/** Storage values in one packed GPU row: @c nk_dots_padded_values_serial_ without its power-of-two
 *  break, since the GPU loaders never read the padding and only lose bandwidth to it. */
NUMKONG_INLINE nk_size_t nk_dots_padded_values_simt_(nk_size_t depth, nk_size_t depth_simd_dimensions,
                                                     nk_size_t dimensions_per_value, nk_size_t packed_value_bytes) {
    nk_unused_(packed_value_bytes);
    return nk_size_round_up_to_multiple_(depth, depth_simd_dimensions) / dimensions_per_value;
}

/** Bits of one dimension's code in @p dtype , whose block scales sit apart. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_code_bits_simt_(nk_dtype_t dtype) {
    nk_block_scaled_format_t const format = nk_block_scaled_format_of_dtype(dtype);
    return format.block_size ? format.block_bytes * 8 / format.block_size : nk_dtype_bits(dtype);
}

/** The bytes of one stored value of @p dtype , a byte for the codes that share one. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_value_bytes_simt_(nk_dtype_t dtype) {
    return nk_size_divide_round_up_(nk_dots_code_bits_simt_(dtype), 8);
}

/** The bytes of @p depth codes of @p dtype , or @c NUMKONG_SIZE_MAX past what a size holds. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_depth_bytes_simt_(nk_dtype_t dtype, nk_size_t depth) {
    nk_size_t const value_bytes = nk_dots_value_bytes_simt_(dtype);
    if (depth > NUMKONG_SIZE_MAX / value_bytes) return NUMKONG_SIZE_MAX;
    return depth / (8 / nk_min_of_two(nk_dots_code_bits_simt_(dtype), 8)) * value_bytes;
}

/** The bytes of a device pack: its header, then rows of @p row_bytes , their scales, and a norm per
 *  column: F64 for F64 sums, a rebased wide sum for block-scaled ones, and 32 bits for the rest. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_packed_bytes_simt_(nk_dtype_t dtype, nk_size_t column_count, nk_size_t depth,
                                                       nk_size_t row_bytes) {
    nk_size_t const norm_bytes = nk_block_scaled_format_of_dtype(dtype).block_size ? sizeof(nk_dot_wide_sum_t)
                                 : dtype == nk_f64_k || dtype == nk_f32_k          ? sizeof(nk_f64_t)
                                                                                   : sizeof(nk_u32_t);
    nk_assert_(depth * nk_dots_code_bits_simt_(dtype) % 8 == 0);
    return sizeof(nk_dots_packed_buffer_header_t) +
           column_count * (row_bytes + nk_dots_scales_stride_serial_(dtype, depth) + norm_bytes);
}

#pragma endregion Pack Layout

/*  Portable folds of one 32-bit word of each operand, for capabilities lacking a dot instruction of
 *  that shape; the capabilities that have one name it in their own helpers. */
#pragma region Folds

/** Adds the four signed byte products of @p a and @p b to @p sum, wrapping like serial I32. */
NUMKONG_DEVICE nk_i32_t nk_dot_i8x4_simt_(nk_u32_t a, nk_u32_t b, nk_i32_t sum) {
    nk_i32_t products = 0;
    for (unsigned shift = 0; shift < 32; shift += 8)
        products += (nk_i32_t)(signed char)(a >> shift) * (nk_i32_t)(signed char)(b >> shift);
    return (nk_i32_t)((nk_u32_t)sum + (nk_u32_t)products);
}

/** Adds the four unsigned byte products of @p a and @p b to @p sum, wrapping like serial U32. */
NUMKONG_DEVICE nk_u32_t nk_dot_u8x4_simt_(nk_u32_t a, nk_u32_t b, nk_u32_t sum) {
    for (unsigned shift = 0; shift < 32; shift += 8) sum += ((a >> shift) & 0xFFu) * ((b >> shift) & 0xFFu);
    return sum;
}

/** Adds the eight signed nibble products of @p a and @p b, paired by position, to @p sum. */
NUMKONG_DEVICE nk_i32_t nk_dot_i4x8_simt_(nk_u32_t a, nk_u32_t b, nk_i32_t sum) {
    nk_i32_t products = 0;
    for (unsigned shift = 0; shift < 32; shift += 4)
        products += ((nk_i32_t)(((a >> shift) & 0xFu) ^ 8u) - 8) * ((nk_i32_t)(((b >> shift) & 0xFu) ^ 8u) - 8);
    return (nk_i32_t)((nk_u32_t)sum + (nk_u32_t)products);
}

/** Adds the eight unsigned nibble products of @p a and @p b, paired by position, to @p sum. */
NUMKONG_DEVICE nk_u32_t nk_dot_u4x8_simt_(nk_u32_t a, nk_u32_t b, nk_u32_t sum) {
    for (unsigned shift = 0; shift < 32; shift += 4) sum += ((a >> shift) & 0xFu) * ((b >> shift) & 0xFu);
    return sum;
}

#pragma endregion Folds

/*  Widenings every vendor's tiles share, then element decoders that widen one element exactly: F64
 *  and F32 to F64 for the F64 tile, and every narrower float to F32. The Float8 and Float6 ones go
 *  through F16, which holds E5M2 exactly, E4M3 over 256 and E3M2 over 4096. Nibble types hold
 *  element 2 × i in the low nibble of byte i and element 2 × i + 1 in the high one. 16-bit types
 *  read bytewise, since a pack's source row stride need not be a whole number of elements. */
#pragma region Conversions

/** Eight I4 nibbles become two registers of four sign-extended I8, each (v ^ 8) − 8 without
 *  cross-byte borrows. */
NUMKONG_DEVICE void nk_i4x8_to_i8x8_simt_(nk_u32_t codes, nk_u32_t *low, nk_u32_t *high) {
    nk_u32_t const low_nibbles = codes & 0x0F0F0F0Fu, high_nibbles = (codes >> 4) & 0x0F0F0F0Fu;
    *low = (((low_nibbles ^ 0x08080808u) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
    *high = (((high_nibbles ^ 0x08080808u) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}

/** Eight U4 nibbles become two registers of four U8. */
NUMKONG_DEVICE void nk_u4x8_to_u8x8_simt_(nk_u32_t codes, nk_u32_t *low, nk_u32_t *high) {
    *low = codes & 0x0F0F0F0Fu, *high = (codes >> 4) & 0x0F0F0F0Fu;
}

/** Four E2M3 magnitudes times 8 as U8: @c m where e = 0, otherwise (8 + m) << (e − 1), at most
 *  60. */
NUMKONG_DEVICE nk_u32_t nk_e2m3x4_to_u8x4_magnitudes_simt_(nk_u32_t codes) {
    nk_u32_t const exponent_low = (codes >> 3) & 0x01010101u, exponent_high = (codes >> 4) & 0x01010101u;
    nk_u32_t const significand = (codes & 0x07070707u) | ((exponent_low | exponent_high) << 3);
    nk_u32_t const doubled_mask = exponent_high * 0xFFu, quadrupled_mask = (exponent_high & exponent_low) * 0xFFu;
    return significand + (significand & doubled_mask) + ((significand << 1) & quadrupled_mask);
}

/** One E3M2 code over 4096. */
NUMKONG_DEVICE nk_f32_t nk_e3m2_to_scaled_f32_simt_(nk_u32_t code) {
    return __half2float(__ushort_as_half((unsigned short)(((code & 0x1Fu) << 8) | ((code & 0x20u) << 10))));
}

/** Keeps a packed byte as it is. */
NUMKONG_DEVICE unsigned char nk_load_b8_simt_(unsigned char value) { return value; }

NUMKONG_DEVICE nk_f64_t nk_f64_load_f64_simt_(nk_byte_t const *row, nk_size_t index) {
    nk_f64_t const *elements = (nk_f64_t const *)row;
    return elements[index];
}

NUMKONG_DEVICE nk_f64_t nk_f32_load_f64_simt_(nk_byte_t const *row, nk_size_t index) {
    nk_f32_t const *elements = (nk_f32_t const *)row;
    return (nk_f64_t)elements[index];
}

NUMKONG_DEVICE nk_f32_t nk_bf16_load_f32_simt_(nk_byte_t const *row, nk_size_t index) {
    return __uint_as_float(((nk_u32_t)row[index * 2] | ((nk_u32_t)row[index * 2 + 1] << 8)) << 16);
}

NUMKONG_DEVICE nk_f32_t nk_f16_load_f32_simt_(nk_byte_t const *row, nk_size_t index) {
    return __half2float(__ushort_as_half((unsigned short)(row[index * 2] | (row[index * 2 + 1] << 8))));
}

NUMKONG_DEVICE nk_f32_t nk_e5m2_load_f32_simt_(nk_byte_t const *row, nk_size_t index) {
    nk_f32_t value;
    nk_e5m2_to_f32_simt_(row + index, &value);
    return value;
}

NUMKONG_DEVICE nk_f32_t nk_e4m3_load_f32_simt_(nk_byte_t const *row, nk_size_t index) {
    nk_f32_t value;
    nk_e4m3_to_f32_simt_(row + index, &value);
    return value;
}

NUMKONG_DEVICE nk_f32_t nk_e3m2_load_f32_simt_(nk_byte_t const *row, nk_size_t index) {
    return nk_e3m2_to_scaled_f32_simt_(row[index]) * 4096.0f;
}

NUMKONG_DEVICE nk_f32_t nk_e2m3_load_f32_simt_(nk_byte_t const *row, nk_size_t index) {
    unsigned const code = row[index];
    nk_f32_t const magnitude = (nk_f32_t)nk_e2m3x4_to_u8x4_magnitudes_simt_(code) * 0.125f;
    return code & 0x20u ? -magnitude : magnitude;
}

NUMKONG_DEVICE nk_f32_t nk_e2m1_load_f32_simt_(nk_byte_t const *row, nk_size_t index) {
    return nk_e2m1_nibble_to_f32_simt_(nk_cast_nibble_simt_(row, index));
}

/** Four E4M3 codes of a zero-scale block: NaNs, @c 0x7F or @c 0xFF , as the NaN @c 0x7F and the
 *  rest as zero. */
NUMKONG_DEVICE nk_u32_t nk_e4m3x4_zero_scaled_simt_(nk_u32_t codes) {
    return ((((codes & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u) >> 7) * 0x7Fu;
}

/** Four E5M2 codes of a zero-scale block: infinities and NaNs as the NaN @c 0x7F and the rest as
 *  zero. */
NUMKONG_DEVICE nk_u32_t nk_e5m2x4_zero_scaled_simt_(nk_u32_t codes) {
    return ((((codes & 0x7C7C7C7Cu) + 0x04040404u) & 0x80808080u) >> 7) * 0x7Fu;
}

#pragma endregion Conversions

/*  Each pack norm sums a lane's share of a column's squares and merges the 32 lanes: F32 for the
 *  narrow floats, over the 16-byte chunks lane + 32 × k of the row, and exact 64-bit sums over the
 *  indices lane + 32 × k for integers, while block-scaled columns come whole in F32 rebased form.
 *  The Dot2-compensated norms of F64 and F32 inputs, and the merges, round through each vendor's
 *  primitives in its own header. A chunk loads whole when the row is 16-byte aligned and bytewise
 *  otherwise, since the source's stride need not be element-aligned; bytes past the depth read as
 *  zero, which every float format decodes as +0. */
#pragma region Norms

/** Generates the squared norm of a row of @p input_type_name , @p chunk_dimensions values to a
 *  16-byte chunk, each of 32 lanes summing its share through the F32 FMA of @p vendor . */
#define nk_define_dots_sumsq_lane_simt_(input_type_name, chunk_dimensions, vendor)                                  \
    NUMKONG_DEVICE nk_f32_t nk_dots_sumsq_lane_##input_type_name##_##vendor##_(                                     \
        nk_byte_t const *row, nk_size_t depth, unsigned lane, nk_byte_t const *, nk_f32_t) {                        \
        nk_size_t const depth_bytes = nk_size_divide_round_up_(depth * 16, chunk_dimensions);                       \
        int const aligned = ((nk_size_t)row & 15) == 0;                                                             \
        nk_f32_t sum = 0;                                                                                           \
        for (nk_size_t first = (nk_size_t)lane * 16; first < depth_bytes; first += 32 * 16) {                       \
            nk_b128_vec_t chunk;                                                                                    \
            if (aligned && first + 16 <= depth_bytes) {                                                             \
                uint4 const words = *(uint4 const *)(row + first);                                                  \
                chunk.u32s[0] = words.x, chunk.u32s[1] = words.y, chunk.u32s[2] = words.z, chunk.u32s[3] = words.w; \
            }                                                                                                       \
            else                                                                                                    \
                for (unsigned byte = 0; byte < 16; ++byte)                                                          \
                    chunk.u8s[byte] = first + byte < depth_bytes ? row[first + byte] : 0;                           \
            for (unsigned index = 0; index < chunk_dimensions; ++index) {                                           \
                nk_f32_t const value = nk_##input_type_name##_load_f32_simt_(chunk.u8s, index);                     \
                sum = nk_f32_fma_rn_##vendor##_(value, value, sum);                                                 \
            }                                                                                                       \
        }                                                                                                           \
        return nk_dots_pack_merge_f32_##vendor##_(sum);                                                             \
    }

/** The squares of the @p depth BF16 values of @p row summed in fixed point on one thread and
 *  rounded once to F32. Outlined, as only columns near F32's range reach it. */
static __device__ __noinline__ nk_f32_t nk_dots_sumsq_fixed_bf16_simt_(nk_byte_t const *row, nk_size_t depth) {
    nk_reduce_fixed_moments_bf16_t moments = {{0}, {0}, 0, 0, 0};
    for (nk_size_t index = 0; index < depth; ++index) {
        nk_reduce_fixed_moments_add_bf16_serial_(&moments, (nk_u16_t)(row[2 * index] | row[2 * index + 1] << 8));
        if ((index & 0x3FFFFFFFu) == 0x3FFFFFFFu) nk_reduce_fixed_moments_carry_bf16_serial_(&moments);
    }
    nk_f32_t sum, sumsq;
    nk_reduce_fixed_moments_round_bf16_serial_(&moments, &sum, &sumsq);
    return sumsq;
}

/** Rescans in fixed point the norms of a BF16 pack's columns @p columns_begin to @p columns_end,
 *  one thread a column, whose F32 sums of squares near F32's range, as the CPU packs rescan theirs.
 *  The norms follow the @p column_count packed rows of @p depth_values_padded values. */
NUMKONG_DEVICE void nk_dots_pack_finalize_bf16_simt_(nk_byte_t const *b, nk_size_t column_count, nk_size_t depth,
                                                     nk_size_t b_stride, nk_byte_t *b_packed, nk_size_t columns_begin,
                                                     nk_size_t columns_end, nk_size_t depth_values_padded) {
    nk_f32_t *norms = (nk_f32_t *)(b_packed + sizeof(nk_dots_packed_buffer_header_t) +
                                   column_count * depth_values_padded * sizeof(nk_bf16_t));
    for (nk_size_t column = columns_begin + (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; column < columns_end;
         column += (nk_size_t)gridDim.x * blockDim.x)
        if (!nk_reduce_moments_in_range_bf16_serial_(norms[column], depth))
            norms[column] = nk_dots_sumsq_fixed_bf16_simt_(b + column * b_stride, depth);
}

/** The @p bytes, at most 4, at @p source as one little-endian word, read at once when @p aligned
 *  and all 4 are there. */
NUMKONG_DEVICE nk_u32_t nk_dots_pack_word_simt_(nk_byte_t const *source, nk_size_t bytes, int aligned) {
    if (aligned && bytes == 4) return *(nk_u32_t const *)source;
    nk_u32_t word = 0;
    for (unsigned byte = 0; byte < bytes; ++byte) word |= (nk_u32_t)source[byte] << (8 * byte);
    return word;
}

/** Writes the header of a device pack of @p column_count rows of @p row_bytes , each with
 *  @p scales_stride bytes of scales. */
NUMKONG_DEVICE void nk_dots_pack_header_simt_(nk_byte_t *b_packed, nk_size_t column_count, nk_size_t depth,
                                              nk_size_t depth_values_padded, nk_size_t row_bytes,
                                              nk_size_t scales_stride, nk_f32_t tensor_scale) {
    nk_dots_packed_buffer_header_t *header = (nk_dots_packed_buffer_header_t *)b_packed;
    header->column_count = (nk_u32_t)column_count;
    header->depth_dimensions = (nk_u32_t)depth;
    header->depth_padded_values = (nk_u32_t)depth_values_padded;
    header->scales_stride = (nk_u32_t)scales_stride;
    header->tensor_scale = tensor_scale;
    header->norms_offset = (nk_u32_t)(sizeof(nk_dots_packed_buffer_header_t) +
                                      column_count * (row_bytes + scales_stride));
    for (unsigned reserved_index = 0; reserved_index < 10; ++reserved_index) header->reserved[reserved_index] = 0;
}

/** Copies columns @p columns_begin to @p columns_end of the @p depth rows of @p b, values of
 *  @p value_bytes, 2 or 4, at any byte, into rows of @p row_values zero-padded values at @p rows,
 *  which hold whole words. Each tile spans 128 bytes of the source rows, staged in shared memory,
 *  so every lane reads and writes one 32-bit word along a row. */
NUMKONG_DEVICE void nk_dots_pack_transpose_simt_(nk_byte_t const *b, nk_size_t value_bytes, nk_size_t depth,
                                                 nk_size_t b_stride, nk_byte_t *rows, nk_size_t row_values,
                                                 nk_size_t columns_begin, nk_size_t columns_end) {
    __shared__ nk_u32_t tile[nk_dots_pack_transpose_depth_k][33];
    unsigned const lane = threadIdx.x & 31, group = threadIdx.x >> 5, groups = blockDim.x >> 5;
    unsigned const values_per_word = 4 / (unsigned)value_bytes, value_bits = 8 * (unsigned)value_bytes;
    nk_u32_t const value_mask = value_bytes == 4 ? 0xFFFFFFFFu : 0xFFFFu;
    int const aligned = (((nk_size_t)b | b_stride | columns_begin * value_bytes) & 3) == 0;
    nk_size_t const tile_columns = 32 * values_per_word;
    nk_size_t const column_tiles = nk_size_divide_round_up_(columns_end - columns_begin, tile_columns);
    nk_size_t const tiles = column_tiles * nk_size_divide_round_up_(row_values, nk_dots_pack_transpose_depth_k);
    for (nk_size_t index = blockIdx.x; index < tiles; index += gridDim.x) {
        nk_size_t const first_column = columns_begin + index % column_tiles * tile_columns;
        nk_size_t const first_depth = index / column_tiles * nk_dots_pack_transpose_depth_k;
        nk_size_t const column = first_column + lane * values_per_word;
        nk_size_t const word_bytes = column >= columns_end                      ? 0
                                     : (columns_end - column) * value_bytes < 4 ? (columns_end - column) * value_bytes
                                                                                : 4;
        for (unsigned row = group; row < nk_dots_pack_transpose_depth_k; row += groups)
            tile[row][lane] = first_depth + row < depth
                                  ? nk_dots_pack_word_simt_(b + (first_depth + row) * b_stride + column * value_bytes,
                                                            word_bytes, aligned)
                                  : 0;
        __syncthreads();
        unsigned const column_words = nk_dots_pack_transpose_depth_k / values_per_word;
        for (unsigned item = threadIdx.x; item < tile_columns * column_words; item += blockDim.x) {
            unsigned const offset = item / column_words, word = item % column_words;
            if (first_column + offset >= columns_end || first_depth + word * values_per_word >= row_values) continue;
            unsigned const word_column = offset / values_per_word, shift = offset % values_per_word * value_bits;
            nk_u32_t packed = 0;
            for (unsigned part = 0; part < values_per_word; ++part)
                packed |= (tile[word * values_per_word + part][word_column] >> shift & value_mask)
                          << (part * value_bits);
            nk_u32_t *destination = (nk_u32_t *)(rows +
                                                 ((first_column + offset) * row_values + first_depth) * value_bytes);
            destination[word] = packed;
        }
        __syncthreads();
    }
}

/** Generates the lane shares of the narrow floats and integers, the rescaled BF16 distances and
 *  the tensor tiles' norm updates over the F32 arithmetic of @p vendor . */
#define nk_define_dots_norms_simt_(vendor)                                                                             \
    nk_define_dots_sumsq_lane_simt_(bf16, 8, vendor)                                                                   \
    nk_define_dots_sumsq_lane_simt_(f16, 8, vendor)                                                                    \
    nk_define_dots_sumsq_lane_simt_(e5m2, 16, vendor)                                                                  \
    nk_define_dots_sumsq_lane_simt_(e4m3, 16, vendor)                                                                  \
    nk_define_dots_sumsq_lane_simt_(e3m2, 16, vendor)                                                                  \
    nk_define_dots_sumsq_lane_simt_(e2m3, 16, vendor)                                                                  \
    nk_define_dots_sumsq_lane_simt_(e2m1, 32, vendor)                                                                  \
                                                                                                                       \
    /* Angular distance between the @p depth BF16 values of @p a and @p b, as                                          \
     *  @c nk_angular_rescaled_bf16_serial_ recounts it: each row divided by its largest value's                       \
     *  power of two before the dot and norms, 0 for two zero rows, 1 for one, and NaN for a row                       \
     *  holding a NaN or an infinity. */                                                                               \
    static __device__ __noinline__ nk_f32_t nk_angular_rescaled_bf16_##vendor##_(                                      \
        nk_byte_t const *a, nk_byte_t const *b, nk_size_t depth) {                                                     \
        nk_f32_t a_largest = 0, b_largest = 0;                                                                         \
        int infinite = 0;                                                                                              \
        for (nk_size_t i = 0; i != depth; ++i) {                                                                       \
            nk_f32_t const a_magnitude = fabsf(nk_bf16_load_f32_simt_(a, i));                                          \
            nk_f32_t const b_magnitude = fabsf(nk_bf16_load_f32_simt_(b, i));                                          \
            if (a_magnitude != a_magnitude) return a_magnitude;                                                        \
            if (b_magnitude != b_magnitude) return b_magnitude;                                                        \
            if (isinf(a_magnitude) || isinf(b_magnitude)) infinite = 1;                                                \
            a_largest = fmaxf(a_largest, a_magnitude), b_largest = fmaxf(b_largest, b_magnitude);                      \
        }                                                                                                              \
        if (infinite) return __uint_as_float(0x7FC00000u);                                                             \
        if (a_largest == 0 && b_largest == 0) return 0;                                                                \
        if (a_largest == 0 || b_largest == 0) return 1;                                                                \
        nk_u32_t a_unit = __float_as_uint(a_largest) & 0x7F800000u, b_unit = __float_as_uint(b_largest) & 0x7F800000u; \
        /* Clamped to normal powers of two, so each inverse stays normal under flush-to-zero too */                    \
        a_unit = a_unit == 0 ? 0x00800000u : a_unit == 0x7F000000u ? 0x7E800000u : a_unit;                             \
        b_unit = b_unit == 0 ? 0x00800000u : b_unit == 0x7F000000u ? 0x7E800000u : b_unit;                             \
        nk_f32_t const a_inverse = 1.0f / __uint_as_float(a_unit), b_inverse = 1.0f / __uint_as_float(b_unit);         \
        nk_f32_t dot = 0, a_sumsq = 0, b_sumsq = 0;                                                                    \
        for (nk_size_t i = 0; i != depth; ++i) {                                                                       \
            nk_f32_t const a_scaled = nk_f32_mul_rn_##vendor##_(nk_bf16_load_f32_simt_(a, i), a_inverse);              \
            nk_f32_t const b_scaled = nk_f32_mul_rn_##vendor##_(nk_bf16_load_f32_simt_(b, i), b_inverse);              \
            dot = nk_f32_fma_rn_##vendor##_(a_scaled, b_scaled, dot);                                                  \
            a_sumsq = nk_f32_fma_rn_##vendor##_(a_scaled, a_scaled, a_sumsq),                                          \
            b_sumsq = nk_f32_fma_rn_##vendor##_(b_scaled, b_scaled, b_sumsq);                                          \
        }                                                                                                              \
        if (dot == 0) return 1;                                                                                        \
        nk_f32_t const angular = 1.0f - dot * rsqrtf(a_sumsq) * rsqrtf(b_sumsq);                                       \
        return angular < 0 ? 0.0f : angular;                                                                           \
    }                                                                                                                  \
                                                                                                                       \
    /* Euclidean distance between the @p depth BF16 values of @p a and @p b, as                                        \
     *  @c nk_euclidean_rescaled_bf16_serial_ recounts it: each difference and the residual its                        \
     *  rounding drops divided by the largest difference's power of two, their squares and cross                       \
     *  term added through Dot2, and +Inf only past the overflow midpoint by the sum's error                           \
     *  bound. */                                                                                                      \
    static __device__ __noinline__ nk_f32_t nk_euclidean_rescaled_bf16_##vendor##_(                                    \
        nk_byte_t const *a, nk_byte_t const *b, nk_size_t depth) {                                                     \
        nk_f32_t largest = 0;                                                                                          \
        int infinite = 0;                                                                                              \
        for (nk_size_t i = 0; i != depth; ++i) {                                                                       \
            nk_f32_t const magnitude = fabsf(nk_bf16_load_f32_simt_(a, i) - nk_bf16_load_f32_simt_(b, i));             \
            if (magnitude != magnitude) return magnitude;                                                              \
            /* A difference of finite values past the range bounds the distance past it too */                         \
            if (isinf(magnitude)) infinite = 1;                                                                        \
            else largest = fmaxf(largest, magnitude);                                                                  \
        }                                                                                                              \
        if (infinite) return __uint_as_float(0x7F800000u);                                                             \
        if (largest == 0) return 0;                                                                                    \
        nk_u32_t unit = __float_as_uint(largest) & 0x7F800000u;                                                        \
        /* Clamped to normal powers of two, so the inverse stays normal under flush-to-zero too */                     \
        unit = unit == 0 ? 0x00800000u : unit == 0x7F000000u ? 0x7E800000u : unit;                                     \
        nk_f32_t const scale = __uint_as_float(unit), inverse = 1.0f / scale;                                          \
        nk_f32_t sum = 0, compensation = 0;                                                                            \
        for (nk_size_t i = 0; i != depth; ++i) {                                                                       \
            nk_f32_t const a_value = nk_bf16_load_f32_simt_(a, i), b_value = nk_bf16_load_f32_simt_(b, i);             \
            /* Fast2Sum, larger operand first, recovers the residual a rounded difference drops */                     \
            nk_f32_t const difference = a_value - b_value;                                                             \
            nk_f32_t const residual = fabsf(a_value) >= fabsf(b_value) ? (a_value - difference) - b_value              \
                                                                       : a_value - (difference + b_value);             \
            nk_f32_t const rescaled = nk_f32_mul_rn_##vendor##_(difference, inverse),                                  \
                           rescaled_residual = nk_f32_mul_rn_##vendor##_(residual, inverse);                           \
            nk_f32_t const multiplicands[3] = {rescaled, 2 * rescaled, rescaled_residual};                             \
            nk_f32_t const multipliers[3] = {rescaled, rescaled_residual, rescaled_residual};                          \
            for (unsigned term = 0; term != 3; ++term) {                                                               \
                nk_f32_t const product = nk_f32_mul_rn_##vendor##_(multiplicands[term], multipliers[term]);            \
                nk_f32_t const product_error = nk_f32_fma_rn_##vendor##_(multiplicands[term], multipliers[term],       \
                                                                         -product);                                    \
                nk_f32_t const running_sum = sum + product, recovered_product = running_sum - sum;                     \
                compensation += (sum - (running_sum - recovered_product)) + (product - recovered_product) +            \
                                product_error;                                                                         \
                sum = running_sum;                                                                                     \
            }                                                                                                          \
            /* Fast2Sum folds the compensation back, so its own rounding grows with n rather than                      \
             *  n² */                                                                                                 \
            nk_f32_t const renormalized = sum + compensation;                                                          \
            compensation -= renormalized - sum, sum = renormalized;                                                    \
        }                                                                                                              \
        nk_f32_t const distance = nk_f32_mul_rn_##vendor##_(nk_f32_sqrt_rn_##vendor##_(sum), scale);                   \
        if (distance < 0x1p127f) return distance;                                                                      \
        /* The sum strays at most 16n × 2^-48 of itself, so only an excess past twice that                            \
         *  overflows */                                                                                               \
        nk_f32_t const grow = 0x1p127f / scale, factor = nk_f32_mul_rn_##vendor##_(grow, grow);                        \
        nk_f32_t const excess = (sum - nk_f32_mul_rn_##vendor##_(0x1.fffffep1f, factor)) + compensation;               \
        if (excess >=                                                                                                  \
            nk_f32_mul_rn_##vendor##_(0x1p-48f, factor) + nk_f32_mul_rn_##vendor##_((nk_f32_t)depth * 0x1p-43f, sum))  \
            return __uint_as_float(0x7F800000u);                                                                       \
        return isinf(distance) ? 0x1.fffffep127f : distance;                                                           \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE nk_u32_t nk_dots_sumsq_lane_i8_##vendor##_(nk_byte_t const *row, nk_size_t depth, unsigned lane,    \
                                                              nk_byte_t const *, nk_f32_t) {                           \
        nk_u64_t sum = 0;                                                                                              \
        for (nk_size_t index = lane; index < depth; index += 32) {                                                     \
            nk_i32_t const value = (signed char)row[index];                                                            \
            sum += (nk_u64_t)(value * value);                                                                          \
        }                                                                                                              \
        return nk_dots_pack_merge_u32_##vendor##_(sum);                                                                \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE nk_u32_t nk_dots_sumsq_lane_u8_##vendor##_(nk_byte_t const *row, nk_size_t depth, unsigned lane,    \
                                                              nk_byte_t const *, nk_f32_t) {                           \
        nk_u64_t sum = 0;                                                                                              \
        for (nk_size_t index = lane; index < depth; index += 32) sum += (nk_u64_t)row[index] * row[index];             \
        return nk_dots_pack_merge_u32_##vendor##_(sum);                                                                \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE nk_u32_t nk_dots_sumsq_lane_i4_##vendor##_(nk_byte_t const *row, nk_size_t depth, unsigned lane,    \
                                                              nk_byte_t const *, nk_f32_t) {                           \
        nk_u64_t sum = 0;                                                                                              \
        for (nk_size_t index = lane; index < depth; index += 32) {                                                     \
            nk_i32_t const value = (nk_i32_t)(nk_cast_nibble_simt_(row, index) ^ 8u) - 8;                              \
            sum += (nk_u64_t)(value * value);                                                                          \
        }                                                                                                              \
        return nk_dots_pack_merge_u32_##vendor##_(sum);                                                                \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE nk_u32_t nk_dots_sumsq_lane_u4_##vendor##_(nk_byte_t const *row, nk_size_t depth, unsigned lane,    \
                                                              nk_byte_t const *, nk_f32_t) {                           \
        nk_u64_t sum = 0;                                                                                              \
        for (nk_size_t index = lane; index < depth; index += 32) {                                                     \
            nk_u64_t const value = nk_cast_nibble_simt_(row, index);                                                   \
            sum += value * value;                                                                                      \
        }                                                                                                              \
        return nk_dots_pack_merge_u32_##vendor##_(sum);                                                                \
    }                                                                                                                  \
                                                                                                                       \
    /*  The tensor tiles' row norms: each update adds the squares of one 16-byte chunk of a staged                     \
     *  row, in any order, since a sum of squares has none, and the finish stores them in 32                           \
     *  bits. */                                                                                                       \
                                                                                                                       \
    /* Adds the squares of both F16 halves of @p halves to @p real_sum. */                                             \
    NUMKONG_DEVICE void nk_f16x2_norm_update_##vendor##_(nk_u32_t halves, nk_f32_t *real_sum) {                        \
        nk_f32_t const low = __half2float(__ushort_as_half((unsigned short)(halves & 0xFFFFu)));                       \
        nk_f32_t const high = __half2float(__ushort_as_half((unsigned short)(halves >> 16)));                          \
        *real_sum = nk_f32_fma_rn_##vendor##_(high, high, nk_f32_fma_rn_##vendor##_(low, low, *real_sum));             \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_bf16_norm_update_##vendor##_(nk_u32_t const words[4], nk_u32_t *integer_sum,                \
                                                        nk_f32_t *real_sum) {                                          \
        _Pragma("unroll 4") for (unsigned word = 0; word != 4; ++word) {                                               \
            nk_f32_t const low = __uint_as_float(words[word] << 16),                                                   \
                           high = __uint_as_float(words[word] & 0xFFFF0000u);                                          \
            *real_sum = nk_f32_fma_rn_##vendor##_(high, high, nk_f32_fma_rn_##vendor##_(low, low, *real_sum));         \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_f16_norm_update_##vendor##_(nk_u32_t const words[4], nk_u32_t *integer_sum,                 \
                                                       nk_f32_t *real_sum) {                                           \
        _Pragma("unroll 4") for (unsigned word = 0; word != 4; ++word)                                                 \
            nk_f16x2_norm_update_##vendor##_(words[word], real_sum);                                                   \
    }

/** A thread's accumulated squared norm in the 32 bits the epilogue reads: integers as summed,
 *  floats in true units. */
NUMKONG_DEVICE nk_fui32_t nk_dots_norm_finalize_simt_(nk_dots_norm_t norm, nk_u32_t integer_sum, nk_f32_t real_sum,
                                                      nk_f32_t norm_scale) {
    nk_fui32_t result;
    if (norm == nk_dots_norm_f32_k) result.f = ((nk_f32_t)integer_sum + real_sum) * norm_scale;
    else result.u = integer_sum;
    return result;
}

#pragma endregion Norms

#pragma region Metrics

/** 1 − dot / (‖a‖ ‖b‖) clamped at 0, by the rule of <tt>spatials.h</tt>: 0 for two zero norms, 1 for one
 *  zero norm or a zero dot, and NaN for a NaN dot. */
NUMKONG_DEVICE nk_f64_t nk_f64_angular_simt_(nk_f64_t dot, nk_f64_t row_norm, nk_f64_t column_norm) {
    if (dot != dot) return dot;
    if (row_norm == 0 && column_norm == 0) return 0.0;
    if (dot == 0 || row_norm == 0 || column_norm == 0) return 1.0;
    nk_f64_t const unclipped = 1.0 - dot * rsqrt(row_norm) * rsqrt(column_norm);
    return unclipped < 0 ? 0.0 : unclipped;
}

/** √(‖a‖² + ‖b‖² − 2 · dot), with a negative radicand from rounding clamped to 0 and NaN kept. */
NUMKONG_DEVICE nk_f64_t nk_f64_euclidean_simt_(nk_f64_t dot, nk_f64_t row_norm, nk_f64_t column_norm) {
    nk_f64_t const squared = row_norm + column_norm - 2.0 * dot;
    return squared < 0 ? 0.0 : sqrt(squared);
}

/** 1 − dot / (‖a‖ ‖b‖) clamped at 0, by the rule of <tt>spatials.h</tt>: 0 for two zero norms, 1 for one
 *  zero norm or a zero dot, and NaN for a NaN dot. */
NUMKONG_DEVICE nk_f32_t nk_f32_angular_simt_(nk_f32_t dot, nk_f32_t row_norm, nk_f32_t column_norm) {
    if (dot != dot) return dot;
    if (row_norm == 0 && column_norm == 0) return 0.0f;
    if (dot == 0 || row_norm == 0 || column_norm == 0) return 1.0f;
    nk_f32_t const unclipped = 1.0f - dot * rsqrtf(row_norm) * rsqrtf(column_norm);
    return unclipped < 0 ? 0.0f : unclipped;
}

/** √(‖a‖² + ‖b‖² − 2 · dot), with a negative radicand from rounding clamped to 0 and NaN kept. */
NUMKONG_DEVICE nk_f32_t nk_f32_euclidean_simt_(nk_f32_t dot, nk_f32_t row_norm, nk_f32_t column_norm) {
    nk_f32_t const squared = row_norm + column_norm - 2.0f * dot;
    return squared < 0 ? 0.0f : sqrtf(squared);
}

/** The angular or euclidean distance of an integer pair from its exact @p dot bits, I32 or U32 as
 *  @p norm says, and wrapping U32 norms, as the serial backends finish it: ab − d² and a + b − 2d
 *  stay exact in 64 bits, so equal rows are exactly 0 apart, and each rounds once into F32. */
NUMKONG_DEVICE nk_f32_t nk_dots_integer_metric_simt_(nk_dots_metric_t metric, nk_dots_norm_t norm, nk_u32_t dot_bits,
                                                     nk_u32_t row_norm, nk_u32_t column_norm) {
    nk_i64_t const dot = norm == nk_dots_norm_u32_k ? (nk_i64_t)dot_bits : (nk_i64_t)(nk_i32_t)dot_bits;
    if (metric == nk_dots_metric_euclidean_k) {
        nk_i64_t const distance_sq = (nk_i64_t)row_norm + column_norm - 2 * dot;
        return distance_sq > 0 ? sqrtf((nk_f32_t)distance_sq) : 0.0f;
    }
    nk_u64_t const product = (nk_u64_t)row_norm * column_norm;
    if (product == 0) return (row_norm | column_norm) != 0 ? 1.0f : 0.0f;
    nk_f32_t const product_f32 = (nk_f32_t)product, root = sqrtf(product_f32);
    if (dot <= 0) return 1.0f + (nk_f32_t)(-dot) / root;
    nk_u64_t const dot_sq = (nk_u64_t)dot * (nk_u64_t)dot;
    return (nk_f32_t)(product - dot_sq) / fmaf((nk_f32_t)dot, root, product_f32);
}

/** A tensor-core dot product of a floating type as F32: F32 sums, or integer sums of its scaled
 *  codes, times @p output_scale. */
NUMKONG_DEVICE nk_f32_t nk_dots_dot_to_f32_simt_(nk_fui32_t sum, nk_dots_epilogue_t epilogue, nk_f32_t output_scale) {
    return epilogue == nk_dots_epilogue_f32_k ? sum.f * output_scale : (nk_f32_t)sum.i * output_scale;
}

/** The output of a tensor-core tile's @p sum : its dot product as @p epilogue stores it, or the
 *  @p metric from it and both squared norms, zero on a Gram matrix's @p diagonal . */
NUMKONG_DEVICE nk_fui32_t nk_dots_tile_output_simt_(nk_dots_metric_t metric, nk_dots_norm_t norm,
                                                    nk_dots_epilogue_t epilogue, nk_f32_t output_scale, int diagonal,
                                                    nk_fui32_t sum, nk_fui32_t row_norm, nk_fui32_t column_norm) {
    nk_fui32_t output = sum;
    if (metric == nk_dots_metric_dot_k) {
        if (epilogue != nk_dots_epilogue_i32_k) output.f = nk_dots_dot_to_f32_simt_(sum, epilogue, output_scale);
        return output;
    }
    nk_f32_t const dot = nk_dots_dot_to_f32_simt_(sum, epilogue, output_scale);
    if (diagonal) output.f = 0;
    else if (norm != nk_dots_norm_f32_k)
        output.f = nk_dots_integer_metric_simt_(metric, norm, sum.u, row_norm.u, column_norm.u);
    else if (metric == nk_dots_metric_angular_k) output.f = nk_f32_angular_simt_(dot, row_norm.f, column_norm.f);
    else output.f = nk_f32_euclidean_simt_(dot, row_norm.f, column_norm.f);
    return output;
}

#pragma endregion Metrics

/*  The two baseline tiles share one shape: each of 256 threads owns a 4 × 4 grid of one 64 × 64
 *  output tile, strided by 16, so shared-memory reads broadcast along one axis and sweep the banks
 *  along the other. The F64 tile stages F64 values and sums F64 or Dot2; the B32 tile stages 32-bit
 *  words and folds each pair with one instruction. For a metric, each thread also squares the A
 *  and, for @c symmetric, B elements it stages, and the threads staging one row merge them. Here
 *  are the stages needing no vendor instruction, which each capability's tile runs around its own
 *  folds and lane merges. */
#pragma region Baseline Tile

/** Whether @p band asks for a Gram matrix: the diagonal and above, whose lower half is mirrored. */
NUMKONG_DEVICE int nk_dots_symmetric_simt_(nk_diagonal_band_t band) { return band.subdiagonals == 0; }

/** Where tile @p tile of square tiles @p side wide starts, or zero when @p band hides all of it. */
NUMKONG_DEVICE int nk_dots_tile_origin_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                             nk_size_t tile, nk_size_t side, nk_size_t *first_row,
                                             nk_size_t *first_column) {
    *first_row = arguments->rows_begin + tile / arguments->column_tiles * side;
    *first_column = tile % arguments->column_tiles * side;
    return nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)*first_row, side, *first_column, side) !=
           nk_diagonal_band_outside_k;
}

/** One thread's cell of a staged slab: its row in the tile, its word in the slab, and the rows of A
 *  and B to read it from, null past the operand's rows or past @c words . */
typedef struct {
    unsigned tile_row, offset;
    nk_size_t word;
    nk_byte_t const *a_row, *b_row;
} nk_dots_cell_simt_t;

NUMKONG_DEVICE nk_dots_cell_simt_t nk_dots_cell_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                      nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                      unsigned step) {
    unsigned const element = threadIdx.x + step * nk_dots_threads_simt_k;
    nk_dots_cell_simt_t cell;
    cell.tile_row = element / nk_dots_slab_simt_k, cell.offset = element % nk_dots_slab_simt_k;
    cell.word = slab + cell.offset;
    nk_size_t const row = first_row + cell.tile_row, column = first_column + cell.tile_row;
    cell.a_row = row < arguments->rows_end && cell.word < words ? arguments->a + row * arguments->a_stride
                                                                : NUMKONG_NULL;
    cell.b_row = column < arguments->column_count && cell.word < words ? arguments->b + column * arguments->b_stride
                                                                       : NUMKONG_NULL;
    return cell;
}

/** Stages one slab of F64 values of an F64 row for the tile at @p first_row and @p first_column,
 *  returning the values this thread staged in @p a_values and @p b_values for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_f64_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                 nk_size_t first_column, nk_size_t slab,
                                                 nk_f64_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                 nk_f64_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                 nk_f64_t a_values[nk_dots_loads_simt_k],
                                                 nk_f64_t b_values[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, arguments->depth,
                                                            step);
        nk_f64_t const a_value = cell.a_row ? nk_f64_load_f64_simt_(cell.a_row, cell.word) : 0;
        nk_f64_t const b_value = cell.b_row ? nk_f64_load_f64_simt_(cell.b_row, cell.word) : 0;
        a_slab[cell.offset][cell.tile_row] = a_value, b_slab[cell.offset][cell.tile_row] = b_value;
        a_values[step] = a_value, b_values[step] = b_value;
    }
}

enum {

    /** Bits A's mantissas shift left by, so a floor stays under 2⁻⁵³ of the anchor product. */
    nk_dots_anchored_shift_simt_k = 7,

    /** Products between flushes: each stays under 2⁵⁵, so 128 of them stay under 2⁶². */
    nk_dots_anchored_flush_terms_simt_k = 128,

    /** Exponents carry this bias, so a zeroed anchor sits below every F32 product, 2⁻²⁹⁸ and up. */
    nk_dots_anchored_bias_simt_k = 160,

    /** The biased exponent of a zero, below which no product of it can raise an anchor. */
    nk_dots_anchored_zero_exponent_simt_k = -4096,
};

/** An F32 value as the signed integer @c mantissa times 2^(exponent − bias − 23), its leading bit
 *  at bit 23 for every nonzero value, subnormals included. */
typedef struct {
    nk_i32_t mantissa;
    nk_i32_t exponent;
} nk_dots_parts_f32_simt_t;

/** A running sum of exact F32 products as @c sum times 2^(anchor − 2 · bias − 53), where
 *  @c anchor is the largest product exponent since the last flush; zeroed, it holds nothing. */
typedef struct {
    nk_i64_t sum;
    nk_i32_t anchor;
} nk_dots_anchored_i64_simt_t;

/** Splits the F32 @p bits into its parts, the mantissa shifted left by @p shift, and flags Inf and
 *  NaN in @p nonfinite, whose parts read as zero. */
NUMKONG_DEVICE nk_dots_parts_f32_simt_t nk_dots_parts_f32_simt_(nk_u32_t bits, unsigned shift, int *nonfinite) {
    nk_u32_t const field = (bits >> 23) & 0xFF;
    nk_u32_t const mantissa = field == 0xFF ? 0 : (bits & 0x7FFFFF) | (field ? 0x800000u : 0);
    int const normalization = nk_u32_clz_simt_(mantissa) - 8;
    nk_i32_t const magnitude = (nk_i32_t)((mantissa << normalization) << shift);
    nk_dots_parts_f32_simt_t parts;
    parts.mantissa = bits >> 31 ? -magnitude : magnitude;
    parts.exponent = mantissa ? (nk_i32_t)(field ? field : 1) - 127 - normalization + nk_dots_anchored_bias_simt_k
                              : nk_dots_anchored_zero_exponent_simt_k;
    *nonfinite |= field == 0xFF;
    return parts;
}

/** Adds the exact product a × b into @p anchored, raising its anchor to a larger product exponent,
 *  and drops the sum or the product to zero once it falls 64 binades or more below the anchor.
 *  Each shift floors by under one unit, 2⁻⁵³ of the anchor product, which the n/4 term absorbs. */
NUMKONG_DEVICE void nk_dots_step_anchored_f32_simt_(nk_dots_parts_f32_simt_t a, nk_dots_parts_f32_simt_t b,
                                                    nk_dots_anchored_i64_simt_t *anchored) {
    nk_i32_t const exponent = a.exponent + b.exponent;
    nk_i32_t const anchor = anchored->anchor > exponent ? anchored->anchor : exponent;
    nk_i32_t const raise = anchor - anchored->anchor, lag = anchor - exponent;
    nk_i64_t const product = (nk_i64_t)a.mantissa * b.mantissa;
    // The masks keep both shifts defined, so the selects stay and the far lags read as zero
    anchored->sum = (raise < 64 ? anchored->sum >> (raise & 63) : 0) + (lag < 64 ? product >> (lag & 63) : 0);
    anchored->anchor = anchor;
}

/** Adds @p anchored into the F64 @p sum and clears it, anchor included. */
NUMKONG_DEVICE void nk_dots_flush_anchored_i64_simt_(nk_dots_anchored_i64_simt_t *anchored, nk_f64_t *sum) {
    nk_i64_t const unit_exponent = 1023 + anchored->anchor - 2 * nk_dots_anchored_bias_simt_k - 46 -
                                   nk_dots_anchored_shift_simt_k;
    *sum += (nk_f64_t)anchored->sum * __longlong_as_double((long long)(unit_exponent << 52));
    anchored->sum = 0, anchored->anchor = 0;
}

/** Stages one slab of F32 rows for the tile at @p first_row and @p first_column as parts, A's
 *  mantissas shifted by @c nk_dots_anchored_shift_simt_k , returning the parts this thread staged
 *  for a metric's norms and flagging Inf and NaN in @p nonfinite. */
NUMKONG_DEVICE void nk_dots_stage_slab_parts_f32_simt_(
    nk_dots_tile_arguments_t const *arguments, nk_size_t first_row, nk_size_t first_column, nk_size_t slab,
    nk_dots_parts_f32_simt_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_dots_parts_f32_simt_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_dots_parts_f32_simt_t a_parts[nk_dots_loads_simt_k], nk_dots_parts_f32_simt_t b_parts[nk_dots_loads_simt_k],
    int *nonfinite) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, arguments->depth,
                                                            step);
        nk_u32_t const *a_words = (nk_u32_t const *)cell.a_row, *b_words = (nk_u32_t const *)cell.b_row;
        nk_u32_t const a_bits = a_words ? a_words[cell.word] : 0, b_bits = b_words ? b_words[cell.word] : 0;
        a_parts[step] = nk_dots_parts_f32_simt_(a_bits, nk_dots_anchored_shift_simt_k, nonfinite);
        b_parts[step] = nk_dots_parts_f32_simt_(b_bits, 0, nonfinite);
        a_slab[cell.offset][cell.tile_row] = a_parts[step], b_slab[cell.offset][cell.tile_row] = b_parts[step];
    }
}

/** Folds one staged slab of F32 parts into this thread's grid of anchored I64 sums, one exact
 *  integer product each. */
NUMKONG_DEVICE void nk_dots_update_slab_anchored_f32_simt_(
    nk_dots_parts_f32_simt_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_dots_parts_f32_simt_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_dots_anchored_i64_simt_t anchored[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
#pragma unroll nk_dots_slab_simt_k
    for (unsigned offset = 0; offset != nk_dots_slab_simt_k; ++offset) {
        nk_dots_parts_f32_simt_t a_values[nk_dots_thread_tile_simt_k], b_values[nk_dots_thread_tile_simt_k];
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned step = 0; step != nk_dots_thread_tile_simt_k; ++step)
            a_values[step] = a_slab[offset][thread_row + nk_dots_grid_side_simt_k * step],
            b_values[step] = b_slab[offset][thread_column + nk_dots_grid_side_simt_k * step];
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                nk_dots_step_anchored_f32_simt_(a_values[row_step], b_values[column_step],
                                                &anchored[row_step][column_step]);
    }
}

/** Squares the parts this thread staged into the anchored norms of its rows, and for a Gram matrix
 *  of its columns too. */
NUMKONG_DEVICE void nk_dots_update_norms_anchored_f32_simt_(
    nk_diagonal_band_t band, nk_dots_parts_f32_simt_t const a_parts[nk_dots_loads_simt_k],
    nk_dots_parts_f32_simt_t const b_parts[nk_dots_loads_simt_k],
    nk_dots_anchored_i64_simt_t a_norms[nk_dots_loads_simt_k],
    nk_dots_anchored_i64_simt_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_parts_f32_simt_t a_unshifted = a_parts[step], b_shifted = b_parts[step];
        a_unshifted.mantissa >>= nk_dots_anchored_shift_simt_k;
        b_shifted.mantissa = (nk_i32_t)((nk_u32_t)b_shifted.mantissa << nk_dots_anchored_shift_simt_k);
        nk_dots_step_anchored_f32_simt_(a_parts[step], a_unshifted, &a_norms[step]);
        if (nk_dots_symmetric_simt_(band)) nk_dots_step_anchored_f32_simt_(b_shifted, b_parts[step], &b_norms[step]);
    }
}

/** Flushes this thread's anchored dots and norms into their F64 sums. */
NUMKONG_DEVICE void nk_dots_flush_tile_anchored_i64_simt_(
    nk_dots_anchored_i64_simt_t anchored[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
    nk_f64_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
    nk_dots_anchored_i64_simt_t a_anchored_norms[nk_dots_loads_simt_k],
    nk_dots_anchored_i64_simt_t b_anchored_norms[nk_dots_loads_simt_k], nk_f64_t a_norms[nk_dots_loads_simt_k],
    nk_f64_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
            nk_dots_flush_anchored_i64_simt_(&anchored[row_step][column_step], &sums[row_step][column_step]);
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step)
        nk_dots_flush_anchored_i64_simt_(&a_anchored_norms[step], &a_norms[step]),
            nk_dots_flush_anchored_i64_simt_(&b_anchored_norms[step], &b_norms[step]);
}

/** Recomputes in plain F64, straight from the rows, this thread's dots of a tile holding Inf or
 *  NaN, where IEEE rules decide the specials, and the full norms of the rows it publishes. */
NUMKONG_DEVICE void nk_dots_refold_tile_f32_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                  nk_size_t first_row, nk_size_t first_column,
                                                  nk_f64_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
                                                  nk_f64_t a_norms[nk_dots_loads_simt_k],
                                                  nk_f64_t b_norms[nk_dots_loads_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step) {
            nk_size_t const row = first_row + thread_row + nk_dots_grid_side_simt_k * row_step;
            nk_size_t const column = first_column + thread_column + nk_dots_grid_side_simt_k * column_step;
            if (row >= arguments->rows_end || column >= arguments->column_count) continue;
            nk_byte_t const *a_row = arguments->a + row * arguments->a_stride;
            nk_byte_t const *b_row = arguments->b + column * arguments->b_stride;
            nk_f64_t sum = 0;
            for (nk_size_t index = 0; index < arguments->depth; ++index)
                sum = fma(nk_f32_load_f64_simt_(a_row, index), nk_f32_load_f64_simt_(b_row, index), sum);
            sums[row_step][column_step] = sum;
        }
    if (threadIdx.x % nk_dots_slab_simt_k) return;
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_size_t const tile_row = threadIdx.x / nk_dots_slab_simt_k +
                                   step * (nk_dots_threads_simt_k / nk_dots_slab_simt_k);
        nk_size_t const row = first_row + tile_row, column = first_column + tile_row;
        nk_f64_t a_sum = 0, b_sum = 0;
        for (nk_size_t index = 0; row < arguments->rows_end && index < arguments->depth; ++index) {
            nk_f64_t const value = nk_f32_load_f64_simt_(arguments->a + row * arguments->a_stride, index);
            a_sum = fma(value, value, a_sum);
        }
        for (nk_size_t index = 0;
             nk_dots_symmetric_simt_(band) && column < arguments->column_count && index < arguments->depth; ++index) {
            nk_f64_t const value = nk_f32_load_f64_simt_(arguments->b + column * arguments->b_stride, index);
            b_sum = fma(value, value, b_sum);
        }
        a_norms[step] = a_sum, b_norms[step] = b_sum;
    }
}

/** Publishes the tile's row norms, which the threads staging each row merged and rounded, and its
 *  column norms, merged likewise for a Gram matrix and read from @p b_norms for a packed one. */
NUMKONG_DEVICE void nk_dots_publish_norms_f64_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_size_t first_column,
                                                    nk_f64_t const a_norms[nk_dots_loads_simt_k],
                                                    nk_f64_t const b_norms[nk_dots_loads_simt_k],
                                                    nk_f64_t norms[2][nk_dots_tile_simt_k]) {
    // Zero-depth tiles skip the slab loop's barriers, so this one retires the last epilogue reads.
    __syncthreads();
    if (threadIdx.x % nk_dots_slab_simt_k == 0)
#pragma unroll nk_dots_loads_simt_k
        for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
            unsigned const tile_row = threadIdx.x / nk_dots_slab_simt_k +
                                      step * (nk_dots_threads_simt_k / nk_dots_slab_simt_k);
            norms[0][tile_row] = a_norms[step];
            if (nk_dots_symmetric_simt_(band)) norms[1][tile_row] = b_norms[step];
        }
    if (!nk_dots_symmetric_simt_(band) && threadIdx.x < nk_dots_tile_simt_k) {
        nk_size_t const column = first_column + threadIdx.x;
        nk_f64_t const *column_norms = (nk_f64_t const *)arguments->b_norms;
        norms[1][threadIdx.x] = column < arguments->column_count ? column_norms[column] : 0;
    }
    __syncthreads();
}

/** Writes this thread's outputs of the tile as F64: its rounded @p dots, or metrics with zeros on
 *  the diagonal of a Gram matrix. */
NUMKONG_DEVICE void nk_dots_store_tile_f64_simt_(nk_diagonal_band_t band, nk_dots_metric_t metric,
                                                 nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                 nk_size_t first_column,
                                                 nk_f64_t dots[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
                                                 nk_f64_t norms[2][nk_dots_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step) {
        unsigned const tile_row = thread_row + nk_dots_grid_side_simt_k * row_step;
        nk_size_t const row = first_row + tile_row;
        if (row >= arguments->rows_end) continue;
        nk_size_t column_begin, column_end;
        nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
        nk_f64_t *output = (nk_f64_t *)nk_advance_bytes_(arguments->c, row * arguments->c_stride);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step) {
            unsigned const tile_column = thread_column + nk_dots_grid_side_simt_k * column_step;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            nk_f64_t const dot = dots[row_step][column_step];
            if (metric == nk_dots_metric_dot_k) output[column] = dot;
            else if (nk_dots_symmetric_simt_(band) && column == row) output[column] = 0;
            else if (metric == nk_dots_metric_angular_k)
                output[column] = nk_f64_angular_simt_(dot, norms[0][tile_row], norms[1][tile_column]);
            else output[column] = nk_f64_euclidean_simt_(dot, norms[0][tile_row], norms[1][tile_column]);
        }
    }
}

/** Stores the staged words of a cell, and returns them for the metric's norms. */
NUMKONG_DEVICE void nk_dots_store_cell_simt_(nk_dots_cell_simt_t const *cell, nk_u32_t a_word, nk_u32_t b_word,
                                             nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                             nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                             nk_u32_t *a_staged, nk_u32_t *b_staged) {
    a_slab[cell->offset][cell->tile_row] = a_word, b_slab[cell->offset][cell->tile_row] = b_word;
    *a_staged = a_word, *b_staged = b_word;
}

/** The word of a row of bytes: 4 consecutive ones, zeros past @p depth. Rows start on 16 bytes, so
 *  whole words load aligned. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_b8x4_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 4;
    if (first + 4 <= depth) return *(nk_u32_t const *)(row + first);
    nk_u32_t bits = 0;
    for (unsigned byte = 0; byte < 4; ++byte)
        if (first + byte < depth) bits |= (nk_u32_t)row[first + byte] << (byte * 8);
    return bits;
}

/** The word of a row of nibbles as packed: 8 consecutive ones, zeros past @p depth. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_b4x8_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 8;
    if (first + 8 <= depth) return *(nk_u32_t const *)(row + first / 2);
    nk_u32_t bits = 0;
    for (unsigned nibble = 0; nibble < 8; ++nibble)
        if (first + nibble < depth) bits |= nk_cast_nibble_simt_(row, first + nibble) << (nibble * 4);
    return bits;
}

/** The word of a row of signed nibbles, each sign-extended into its own byte for byte-wise dots. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_i4x4_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 4;
    nk_u32_t bits = 0;
    for (unsigned nibble = 0; nibble < 4; ++nibble) {
        if (first + nibble >= depth) continue;
        nk_u32_t const code = nk_cast_nibble_simt_(row, first + nibble);
        bits |= (((0u - (code & 8u)) | code) & 0xFFu) << (nibble * 8);
    }
    return bits;
}

/** The word of a row of unsigned nibbles, each zero-extended into its own byte. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_u4x4_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 4;
    nk_u32_t bits = 0;
    for (unsigned nibble = 0; nibble < 4; ++nibble)
        if (first + nibble < depth) bits |= nk_cast_nibble_simt_(row, first + nibble) << (nibble * 8);
    return bits;
}

/** The word of a row of F16: 2 consecutive elements as F16 pairs, low first, a second one past
 *  @p depth as zero. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_f16_f16x2_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 2;
    unsigned short halves[2] = {0, 0};
    nk_f32_t value = nk_f16_load_f32_simt_(row, first);
    nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[0]);
    if (first + 1 < depth) {
        value = nk_f16_load_f32_simt_(row, first + 1);
        nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[1]);
    }
    return (nk_u32_t)halves[0] | ((nk_u32_t)halves[1] << 16);
}

/** The word of a row of E5M2: 2 consecutive elements as F16 pairs, low first, a second one past
 *  @p depth as zero. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_e5m2_f16x2_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 2;
    unsigned short halves[2] = {0, 0};
    nk_f32_t value = nk_e5m2_load_f32_simt_(row, first);
    nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[0]);
    if (first + 1 < depth) {
        value = nk_e5m2_load_f32_simt_(row, first + 1);
        nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[1]);
    }
    return (nk_u32_t)halves[0] | ((nk_u32_t)halves[1] << 16);
}

/** The word of a row of E4M3: 2 consecutive elements as F16 pairs, low first, a second one past
 *  @p depth as zero. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_e4m3_f16x2_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 2;
    unsigned short halves[2] = {0, 0};
    nk_f32_t value = nk_e4m3_load_f32_simt_(row, first);
    nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[0]);
    if (first + 1 < depth) {
        value = nk_e4m3_load_f32_simt_(row, first + 1);
        nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[1]);
    }
    return (nk_u32_t)halves[0] | ((nk_u32_t)halves[1] << 16);
}

/** The word of a row of E3M2: 2 consecutive elements as F16 pairs, low first, a second one past
 *  @p depth as zero. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_e3m2_f16x2_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 2;
    unsigned short halves[2] = {0, 0};
    nk_f32_t value = nk_e3m2_load_f32_simt_(row, first);
    nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[0]);
    if (first + 1 < depth) {
        value = nk_e3m2_load_f32_simt_(row, first + 1);
        nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[1]);
    }
    return (nk_u32_t)halves[0] | ((nk_u32_t)halves[1] << 16);
}

/** The word of a row of E2M3: 2 consecutive elements as F16 pairs, low first, a second one past
 *  @p depth as zero. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_e2m3_f16x2_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 2;
    unsigned short halves[2] = {0, 0};
    nk_f32_t value = nk_e2m3_load_f32_simt_(row, first);
    nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[0]);
    if (first + 1 < depth) {
        value = nk_e2m3_load_f32_simt_(row, first + 1);
        nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[1]);
    }
    return (nk_u32_t)halves[0] | ((nk_u32_t)halves[1] << 16);
}

/** The word of a row of E2M1: 2 consecutive elements as F16 pairs, low first, a second one past
 *  @p depth as zero. */
NUMKONG_DEVICE nk_u32_t nk_dots_word_e2m1_f16x2_simt_(nk_byte_t const *row, nk_size_t word, nk_size_t depth) {
    nk_size_t const first = word * 2;
    unsigned short halves[2] = {0, 0};
    nk_f32_t value = nk_e2m1_load_f32_simt_(row, first);
    nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[0]);
    if (first + 1 < depth) {
        value = nk_e2m1_load_f32_simt_(row, first + 1);
        nk_f32_to_f16_simt_(&value, (nk_f16_t *)&halves[1]);
    }
    return (nk_u32_t)halves[0] | ((nk_u32_t)halves[1] << 16);
}

/** Stages one slab of BF16 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_bf16_f32x1_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? __float_as_uint(nk_bf16_load_f32_simt_(cell.a_row, cell.word)) : 0;
        nk_u32_t const b_word = cell.b_row ? __float_as_uint(nk_bf16_load_f32_simt_(cell.b_row, cell.word)) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of F16 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_f16_f32x1_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                       nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                       nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                       nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                       nk_u32_t a_words[nk_dots_loads_simt_k],
                                                       nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? __float_as_uint(nk_f16_load_f32_simt_(cell.a_row, cell.word)) : 0;
        nk_u32_t const b_word = cell.b_row ? __float_as_uint(nk_f16_load_f32_simt_(cell.b_row, cell.word)) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E5M2 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e5m2_f32x1_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? __float_as_uint(nk_e5m2_load_f32_simt_(cell.a_row, cell.word)) : 0;
        nk_u32_t const b_word = cell.b_row ? __float_as_uint(nk_e5m2_load_f32_simt_(cell.b_row, cell.word)) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E4M3 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e4m3_f32x1_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? __float_as_uint(nk_e4m3_load_f32_simt_(cell.a_row, cell.word)) : 0;
        nk_u32_t const b_word = cell.b_row ? __float_as_uint(nk_e4m3_load_f32_simt_(cell.b_row, cell.word)) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E3M2 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e3m2_f32x1_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? __float_as_uint(nk_e3m2_load_f32_simt_(cell.a_row, cell.word)) : 0;
        nk_u32_t const b_word = cell.b_row ? __float_as_uint(nk_e3m2_load_f32_simt_(cell.b_row, cell.word)) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E2M3 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e2m3_f32x1_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? __float_as_uint(nk_e2m3_load_f32_simt_(cell.a_row, cell.word)) : 0;
        nk_u32_t const b_word = cell.b_row ? __float_as_uint(nk_e2m3_load_f32_simt_(cell.b_row, cell.word)) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E2M1 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e2m1_f32x1_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? __float_as_uint(nk_e2m1_load_f32_simt_(cell.a_row, cell.word)) : 0;
        nk_u32_t const b_word = cell.b_row ? __float_as_uint(nk_e2m1_load_f32_simt_(cell.b_row, cell.word)) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of F16 words as F16 pairs for the tile at @p first_row and @p first_column,
 *  returning the words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_f16_f16x2_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                       nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                       nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                       nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                       nk_u32_t a_words[nk_dots_loads_simt_k],
                                                       nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_f16_f16x2_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_f16_f16x2_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E5M2 words as F16 pairs for the tile at @p first_row and @p first_column,
 *  returning the words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e5m2_f16x2_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_e5m2_f16x2_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_e5m2_f16x2_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E4M3 words as F16 pairs for the tile at @p first_row and @p first_column,
 *  returning the words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e4m3_f16x2_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_e4m3_f16x2_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_e4m3_f16x2_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E3M2 words as F16 pairs for the tile at @p first_row and @p first_column,
 *  returning the words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e3m2_f16x2_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_e3m2_f16x2_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_e3m2_f16x2_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E2M3 words as F16 pairs for the tile at @p first_row and @p first_column,
 *  returning the words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e2m3_f16x2_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_e2m3_f16x2_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_e2m3_f16x2_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of E2M1 words as F16 pairs for the tile at @p first_row and @p first_column,
 *  returning the words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_e2m1_f16x2_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                        nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                        nk_u32_t a_words[nk_dots_loads_simt_k],
                                                        nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_e2m1_f16x2_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_e2m1_f16x2_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of I8 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_i8_b8x4_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                     nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                     nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t a_words[nk_dots_loads_simt_k],
                                                     nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_b8x4_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_b8x4_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of U8 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_u8_b8x4_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                     nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                     nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t a_words[nk_dots_loads_simt_k],
                                                     nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_b8x4_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_b8x4_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of I4 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_i4_i4x4_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                     nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                     nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t a_words[nk_dots_loads_simt_k],
                                                     nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_i4x4_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_i4x4_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of U4 words for the tile at @p first_row and @p first_column, returning the
 *  words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_u4_u4x4_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                     nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                     nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t a_words[nk_dots_loads_simt_k],
                                                     nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_u4x4_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_u4x4_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of I4 words as packed nibbles for the tile at @p first_row and @p first_column,
 *  returning the words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_i4_b4x8_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                     nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                     nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t a_words[nk_dots_loads_simt_k],
                                                     nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_b4x8_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_b4x8_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** Stages one slab of U4 words as packed nibbles for the tile at @p first_row and @p first_column,
 *  returning the words this thread staged in @p a_words and @p b_words for a metric's norms. */
NUMKONG_DEVICE void nk_dots_stage_slab_u4_b4x8_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                     nk_size_t first_column, nk_size_t slab, nk_size_t words,
                                                     nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                     nk_u32_t a_words[nk_dots_loads_simt_k],
                                                     nk_u32_t b_words[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dots_cell_simt_t const cell = nk_dots_cell_simt_(arguments, first_row, first_column, slab, words, step);
        nk_u32_t const a_word = cell.a_row ? nk_dots_word_b4x8_simt_(cell.a_row, cell.word, arguments->depth) : 0;
        nk_u32_t const b_word = cell.b_row ? nk_dots_word_b4x8_simt_(cell.b_row, cell.word, arguments->depth) : 0;
        nk_dots_store_cell_simt_(&cell, a_word, b_word, a_slab, b_slab, &a_words[step], &b_words[step]);
    }
}

/** The F32 squared @p norm of BF16 line @p index of the @p count lines at @p lines, @p stride bytes
 *  apart, rescanned in fixed point when it nears F32's range. */
NUMKONG_DEVICE nk_f32_t nk_dots_line_norm_bf16_simt_(nk_byte_t const *lines, nk_size_t stride, nk_size_t index,
                                                     nk_size_t count, nk_size_t depth, nk_f32_t norm) {
    if (index >= count || nk_reduce_moments_in_range_bf16_serial_(norm, depth)) return norm;
    return nk_dots_sumsq_fixed_bf16_simt_(lines + index * stride, depth);
}

/** Rescans the merged F32 norms of the BF16 rows this thread publishes, and of its columns for a
 *  Gram matrix, as @c nk_dots_line_norm_bf16_simt_ does, before the tile uses them. */
NUMKONG_DEVICE void nk_dots_recompute_norms_bf16_simt_(nk_diagonal_band_t band,
                                                       nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                       nk_size_t first_column, nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                       nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
    if (threadIdx.x % nk_dots_slab_simt_k) return;
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        unsigned const tile_row = threadIdx.x / nk_dots_slab_simt_k +
                                  step * (nk_dots_threads_simt_k / nk_dots_slab_simt_k);
        a_norms[step].f = nk_dots_line_norm_bf16_simt_(arguments->a, arguments->a_stride, first_row + tile_row,
                                                       arguments->rows_end, arguments->depth, a_norms[step].f);
        if (nk_dots_symmetric_simt_(band))
            b_norms[step].f = nk_dots_line_norm_bf16_simt_(arguments->b, arguments->b_stride, first_column + tile_row,
                                                           arguments->column_count, arguments->depth, b_norms[step].f);
    }
}

/** Publishes the tile's row norms, which the threads staging each row merged, and its column norms,
 *  merged likewise for a Gram matrix and read from the pack for a packed one. */
NUMKONG_DEVICE void nk_dots_publish_norms_b32_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_size_t first_column,
                                                    nk_fui32_t const a_norms[nk_dots_loads_simt_k],
                                                    nk_fui32_t const b_norms[nk_dots_loads_simt_k],
                                                    nk_fui32_t norms[2][nk_dots_tile_simt_k]) {
    // Zero-depth tiles skip the slab loop's barriers, so this one retires the last epilogue reads.
    __syncthreads();
    if (threadIdx.x % nk_dots_slab_simt_k == 0)
#pragma unroll nk_dots_loads_simt_k
        for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
            unsigned const tile_row = threadIdx.x / nk_dots_slab_simt_k +
                                      step * (nk_dots_threads_simt_k / nk_dots_slab_simt_k);
            norms[0][tile_row] = a_norms[step];
            if (nk_dots_symmetric_simt_(band)) norms[1][tile_row] = b_norms[step];
        }
    if (!nk_dots_symmetric_simt_(band) && threadIdx.x < nk_dots_tile_simt_k) {
        nk_size_t const column = first_column + threadIdx.x;
        nk_u32_t const *column_norms = (nk_u32_t const *)arguments->b_norms;
        norms[1][threadIdx.x].u = column < arguments->column_count ? column_norms[column] : 0;
    }
    __syncthreads();
}

/** Writes this thread's outputs of a tile of F32 sums: dots as their 32 bits, or metrics in F32
 *  with zeros on the diagonal of a Gram matrix. */
NUMKONG_DEVICE void nk_dots_store_tile_f32_simt_(
    nk_diagonal_band_t band, nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
    nk_size_t first_column, nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
    nk_fui32_t norms[2][nk_dots_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step) {
        unsigned const tile_row = thread_row + nk_dots_grid_side_simt_k * row_step;
        nk_size_t const row = first_row + tile_row;
        if (row >= arguments->rows_end) continue;
        nk_size_t column_begin, column_end;
        nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
        nk_fui32_t *output = (nk_fui32_t *)nk_advance_bytes_(arguments->c, row * arguments->c_stride);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step) {
            unsigned const tile_column = thread_column + nk_dots_grid_side_simt_k * column_step;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            nk_fui32_t const sum = sums[row_step][column_step];
            nk_fui32_t const row_norm = norms[0][tile_row], column_norm = norms[1][tile_column];
            if (metric == nk_dots_metric_dot_k) output[column] = sum;
            else if (nk_dots_symmetric_simt_(band) && column == row) output[column].f = 0;
            else if (metric == nk_dots_metric_angular_k)
                output[column].f = nk_f32_angular_simt_(sum.f, row_norm.f, column_norm.f);
            else output[column].f = nk_f32_euclidean_simt_(sum.f, row_norm.f, column_norm.f);
        }
    }
}

/** Generates the BF16 cell recounts over the rescaled distances of @p vendor . */
#define nk_define_dots_tile_baseline_simt_(vendor)                                                                     \
    /* Recounts from their rows the cells of a BF16 tile's @p side × @p side outputs at                               \
     *  @p first_row, @p first_column whose row or column norm leaves                                                  \
     *  @c nk_dots_norms_in_range_bf16_serial_, once a barrier ordered the store's writes before                       \
     *  them. */                                                                                                       \
    NUMKONG_DEVICE void nk_dots_recompute_cells_bf16_##vendor##_(                                                      \
        nk_diagonal_band_t band, nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments,                   \
        nk_size_t first_row, nk_size_t first_column, unsigned side, nk_fui32_t const *row_norms,                       \
        nk_fui32_t const *column_norms) {                                                                              \
        for (unsigned cell = threadIdx.x; cell < side * side; cell += blockDim.x) {                                    \
            unsigned const tile_row = cell / side, tile_column = cell % side;                                          \
            nk_size_t const row = first_row + tile_row, column = first_column + tile_column;                           \
            if (row >= arguments->rows_end ||                                                                          \
                nk_dots_norms_in_range_bf16_serial_(row_norms[tile_row].f, column_norms[tile_column].f,                \
                                                    arguments->depth))                                                 \
                continue;                                                                                              \
            nk_size_t column_begin, column_end;                                                                        \
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin,              \
                                             &column_end);                                                             \
            if (column < column_begin || column >= column_end || (nk_dots_symmetric_simt_(band) && column == row))     \
                continue;                                                                                              \
            nk_byte_t const *a_row = arguments->a + row * arguments->a_stride;                                         \
            nk_byte_t const *b_row = arguments->b + column * arguments->b_stride;                                      \
            nk_f32_t *output = (nk_f32_t *)nk_advance_bytes_(arguments->c, row * arguments->c_stride);                 \
            output[column] = metric == nk_dots_metric_angular_k                                                        \
                                 ? nk_angular_rescaled_bf16_##vendor##_(a_row, b_row, arguments->depth)                \
                                 : nk_euclidean_rescaled_bf16_##vendor##_(a_row, b_row, arguments->depth);             \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Recounts, as @c nk_dots_recompute_cells_bf16_<vendor>_ does, a BF16 tile's cells once its                       \
     *  store wrote them, when any of its @p side rows or columns has a norm outside the window.                       \
     *  Every thread must reach it, as its barrier decides for the block. */                                           \
    NUMKONG_DEVICE void nk_dots_recompute_tile_bf16_##vendor##_(                                                       \
        nk_diagonal_band_t band, nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments,                   \
        nk_size_t first_row, nk_size_t first_column, unsigned side, nk_fui32_t const *row_norms,                       \
        nk_fui32_t const *column_norms) {                                                                              \
        int outside = 0;                                                                                               \
        for (unsigned line = threadIdx.x; line < side; line += blockDim.x)                                             \
            outside |= !nk_dots_norms_in_range_bf16_serial_(row_norms[line].f, column_norms[line].f,                   \
                                                            arguments->depth);                                         \
        /* The barrier also orders the store's writes before any recount overwrites them */                            \
        if (__syncthreads_or(outside))                                                                                 \
            nk_dots_recompute_cells_bf16_##vendor##_(band, metric, arguments, first_row, first_column, side,           \
                                                     row_norms, column_norms);                                         \
    }                                                                                                                  \
                                                                                                                       \
    /* Adds part after part the partial dots and squared norms inside @p band that a launch of the                     \
     *  @p metric left in its workspace, norms stored as @p norm says, then writes the metric into                     \
     *  its F32 output, zero on the diagonal of a Gram matrix. BF16 rows whose norms near F32's                        \
     *  range rescan as @c nk_dots_recompute_tile_bf16_<vendor>_ does for a tile. */                                   \
    NUMKONG_DEVICE void nk_dots_join_metric_##vendor##_(nk_dots_metric_t metric, nk_dots_norm_t norm, int bf16,        \
                                                        nk_diagonal_band_t band,                                       \
                                                        nk_dots_tile_arguments_t const *arguments) {                   \
        int const symmetric = nk_dots_symmetric_simt_(band), real = norm == nk_dots_norm_f32_k;                        \
        nk_size_t const outputs = nk_dots_join_units_simt_(arguments, sizeof(nk_u32_t)), depth = arguments->depth;     \
        nk_u32_t const *packed_norms = (nk_u32_t const *)arguments->b_norms;                                           \
        for (nk_size_t index = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; index < outputs;                      \
             index += gridDim.x * (nk_size_t)blockDim.x) {                                                             \
            nk_size_t row, column, cell, column_begin, column_end, first_part, last_part;                              \
            unsigned lanes;                                                                                            \
            if (!nk_dots_join_unit_simt_(band, arguments, sizeof(nk_u32_t), index, &row, &column, &lanes, &cell,       \
                                         &column_begin, &column_end, &first_part, &last_part))                         \
                continue;                                                                                              \
            nk_fui32_t dots[4], column_norms[4], row_norm;                                                             \
            row_norm.u = 0;                                                                                            \
            for (unsigned lane = 0; lane != 4; ++lane)                                                                 \
                dots[lane].u = 0, column_norms[lane].u = symmetric || lane >= lanes ? 0 : packed_norms[column + lane]; \
            for (nk_size_t part = first_part; part <= last_part; ++part) {                                             \
                nk_fui32_t partials[4];                                                                                \
                nk_dots_join_load_simt_(                                                                               \
                    nk_dots_join_partials_simt_(arguments, sizeof(nk_u32_t), part, last_part, cell), partials);        \
                nk_dots_join_add_simt_(                                                                                \
                    &row_norm, nk_dots_join_norm_simt_(arguments, part, last_part, 0, cell / arguments->tile_columns), \
                    real);                                                                                             \
                for (unsigned lane = 0; lane != 4; ++lane) nk_dots_join_add_simt_(&dots[lane], partials[lane], real);  \
                /* Packed column norms stay as loaded, as adding zero may flush a subnormal one */                     \
                for (unsigned lane = 0; symmetric && lane < lanes; ++lane)                                             \
                    nk_dots_join_add_simt_(&column_norms[lane],                                                        \
                                           nk_dots_join_norm_simt_(arguments, part, last_part, 1,                      \
                                                                   (cell + lane) % arguments->tile_columns),           \
                                           real);                                                                      \
            }                                                                                                          \
            row_norm.f = bf16 ? nk_dots_line_norm_bf16_simt_(arguments->a, arguments->a_stride, row,                   \
                                                             arguments->rows_end, depth, row_norm.f)                   \
                              : row_norm.f;                                                                            \
            nk_f32_t *results = (nk_f32_t *)nk_advance_bytes_(arguments->c, row * arguments->c_stride);                \
            for (unsigned lane = 0; lane != 4; ++lane) {                                                               \
                nk_size_t const lane_column = column + lane;                                                           \
                int const in_band = lane < lanes && lane_column >= column_begin && lane_column < column_end;           \
                nk_fui32_t column_norm = column_norms[lane];                                                           \
                column_norm.f = bf16 && symmetric && in_band && lane_column != row                                     \
                                    ? nk_dots_line_norm_bf16_simt_(arguments->b, arguments->b_stride, lane_column,     \
                                                                   arguments->column_count, depth, column_norm.f)      \
                                    : column_norm.f;                                                                   \
                nk_byte_t const *a_row = arguments->a + row * arguments->a_stride;                                     \
                nk_byte_t const *b_row = arguments->b + lane_column * arguments->b_stride;                             \
                int const rescans = in_band && (!symmetric || lane_column != row) && bf16 &&                           \
                                    !nk_dots_norms_in_range_bf16_serial_(row_norm.f, column_norm.f, depth);            \
                nk_f32_t const value = !rescans ? nk_dots_join_finalize_simt_(metric, norm, dots[lane], row_norm,      \
                                                                              column_norm)                             \
                                       : metric == nk_dots_metric_angular_k                                            \
                                           ? nk_angular_rescaled_bf16_##vendor##_(a_row, b_row, depth)                 \
                                           : nk_euclidean_rescaled_bf16_##vendor##_(a_row, b_row, depth);              \
                if (in_band) results[lane_column] = symmetric && lane_column == row ? 0 : value;                       \
            }                                                                                                          \
        }                                                                                                              \
    }

/** Writes this thread's outputs of a tile of wrapping integer sums, signed or unsigned as @p norm
 *  says: dots as their 32 bits, or metrics in F32 with zeros on the diagonal of a Gram matrix. */
NUMKONG_DEVICE void nk_dots_store_tile_integer_simt_(
    nk_dots_norm_t norm, nk_diagonal_band_t band, nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments,
    nk_size_t first_row, nk_size_t first_column,
    nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k], nk_fui32_t norms[2][nk_dots_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step) {
        unsigned const tile_row = thread_row + nk_dots_grid_side_simt_k * row_step;
        nk_size_t const row = first_row + tile_row;
        if (row >= arguments->rows_end) continue;
        nk_size_t column_begin, column_end;
        nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
        nk_fui32_t *output = (nk_fui32_t *)nk_advance_bytes_(arguments->c, row * arguments->c_stride);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step) {
            unsigned const tile_column = thread_column + nk_dots_grid_side_simt_k * column_step;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            nk_fui32_t const sum = sums[row_step][column_step];
            if (metric == nk_dots_metric_dot_k) output[column] = sum;
            else if (nk_dots_symmetric_simt_(band) && column == row) output[column].f = 0;
            else
                output[column].f = nk_dots_integer_metric_simt_(metric, norm, sum.u, norms[0][tile_row].u,
                                                                norms[1][tile_column].u);
        }
    }
}

#pragma endregion Baseline Tile

/*  The block-scaled tiles follow the serial backends' rebased F32: every row and column rebases its
 *  scales to its largest exponent, relative block products stay normal F32, the epilogue applies
 *  both bases and the tensor factor once, and outputs whose spreads leave the window take exact
 *  wide sums. The scaling, splitting, wide-sum and metric helpers mirror `dots/serial.h`. */
#pragma region Block Scales

/** One UE8M0 scale @p code as one at 2^(code − 127), zero for 0x00 and a NaN for 0xFF, both at
 *  exponent zero. */
NUMKONG_DEVICE nk_f32_t nk_ue8m0_split_simt_(unsigned code, nk_i32_t *exponent) {
    *exponent = code == 0 || code == 0xFF ? 0 : (nk_i32_t)code - 127;
    return __uint_as_float(code == 0 ? 0 : code == 0xFF ? 0x7FC00000u : 0x3F800000u);
}

/** One UE4M3 scale @p code as its value at exponent zero, a NaN for 0x7F. */
NUMKONG_DEVICE nk_f32_t nk_ue4m3_split_simt_(unsigned code, nk_i32_t *exponent) {
    unsigned char const magnitude = (unsigned char)(code & 0x7F);
    nk_f32_t value;
    nk_e4m3_to_f32_simt_(&magnitude, &value);
    *exponent = 0;
    return value;
}

/** The rebasing exponent of @p blocks UE8M0 scale codes: their largest exponent less the headroom,
 *  over the codes that are neither zero nor NaN, or zero for none; @p spread receives the spread
 *  of their exponents. Rows at 8-byte boundaries load 8 codes at a time. */
NUMKONG_DEVICE nk_i32_t nk_dots_scaled_base_ue8m0_simt_(nk_byte_t const *scales, nk_size_t blocks, nk_i32_t *spread) {
    unsigned low = 255, high = 0;
    nk_u64_t const *const scale_words = (nk_u64_t const *)scales;
    nk_size_t const words = ((nk_size_t)scales & 7) == 0 ? blocks / 8 : 0;
    for (nk_size_t word = 0; word < words; ++word) {
        nk_u64_t const codes = scale_words[word];
#pragma unroll 8
        for (unsigned byte = 0; byte != 8; ++byte) {
            unsigned const code = (unsigned)(codes >> (byte * 8)) & 0xFFu;
            // Codes 0 and 255 are zero and NaN scales, which no rebasing covers
            if (code != 0 && code != 255) low = code < low ? code : low, high = code > high ? code : high;
        }
    }
    for (nk_size_t block = words * 8; block < blocks; ++block) {
        unsigned const code = scales[block];
        if (code != 0 && code != 255) low = code < low ? code : low, high = code > high ? code : high;
    }
    *spread = low > high ? 0 : (nk_i32_t)(high - low);
    return low > high ? 0 : (nk_i32_t)high - 127 - nk_dots_scaled_headroom_k;
}

/** One UE8M0 scale code as the MMA's byte relative to @p base, 2^(code − 127 − base): zero and
 *  NaN codes stay, and bytes under the normal range clamp, as only exact-path rows reach them. */
NUMKONG_DEVICE nk_u32_t nk_ue8m0_rebased_simt_(unsigned code, nk_i32_t base) {
    nk_i32_t const rebased = (nk_i32_t)code - base;
    return code == 0 || code == 255 ? code : rebased < 1 ? 1u : (nk_u32_t)rebased;
}

/** Whether a row and a column spreading @p row_spread and @p column_spread binades leave the
 *  rebased window: their products past its width, and @p normalized norms past twice the larger. */
NUMKONG_DEVICE int nk_dots_scaled_exceeds_simt_(nk_i32_t row_spread, nk_i32_t column_spread, int normalized) {
    nk_i32_t const larger = row_spread > column_spread ? row_spread : column_spread;
    return (normalized ? 2 * larger : row_spread + column_spread) > nk_dots_scaled_spread_k;
}

/** The tensor scales' products as mantissas and powers of two: A with B, A with A, and B with B. */
typedef struct {
    nk_dots_tensor_factor_t dot, a_squares, b_squares;
} nk_dots_scaled_factors_simt_t;

/** Packs row, column and tensor-factor products into the wide dot and squared norms of one output
 *  from its F32 @p total, rebased by both bases. */
NUMKONG_DEVICE void nk_dots_scaled_wide_simt_(nk_f32_t total, nk_i32_t row_base, nk_i32_t column_base,
                                              nk_f32_t row_norm, nk_f32_t column_norm,
                                              nk_dots_scaled_factors_simt_t const *factors, nk_dot_wide_sum_t *dot,
                                              nk_dot_wide_sum_t *a_sumsq, nk_dot_wide_sum_t *b_sumsq) {
    dot->sum = total * factors->dot.mantissa, dot->exponent = row_base + column_base + factors->dot.exponent;
    a_sumsq->sum = row_norm * factors->a_squares.mantissa,
    a_sumsq->exponent = 2 * row_base + factors->a_squares.exponent;
    b_sumsq->sum = column_norm * factors->b_squares.mantissa,
    b_sumsq->exponent = 2 * column_base + factors->b_squares.exponent;
}

/** Adds the F32 partial sums of a block into the totals, times both relative scales, once the
 *  block ends or the depth does. */
NUMKONG_DEVICE void nk_dots_update_scaled_simt_(
    nk_size_t slab, nk_size_t depth, nk_size_t block_size, nk_f32_t const a_scales[nk_dots_tile_simt_k],
    nk_f32_t const b_scales[nk_dots_tile_simt_k],
    nk_fui32_t partials[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
    nk_f32_t totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
    if ((slab + nk_dots_slab_simt_k) % block_size != 0 && slab + nk_dots_slab_simt_k < depth) return;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step) {
            // Scales multiply first: a partial times one edge scale alone can underflow
            totals[row_step][column_step] += partials[row_step][column_step].f *
                                             (a_scales[thread_row + nk_dots_grid_side_simt_k * row_step] *
                                              b_scales[thread_column + nk_dots_grid_side_simt_k * column_step]);
            partials[row_step][column_step].f = 0;
        }
}

/** The row and column of this thread's output @p cell, numbered as the rebased store's bits. */
NUMKONG_DEVICE void nk_dots_exact_cell_simt_(nk_size_t first_row, nk_size_t first_column, unsigned cell, nk_size_t *row,
                                             nk_size_t *column) {
    *row = first_row + threadIdx.x / nk_dots_grid_side_simt_k +
           nk_dots_grid_side_simt_k * (cell / nk_dots_thread_tile_simt_k);
    *column = first_column + threadIdx.x % nk_dots_grid_side_simt_k +
              nk_dots_grid_side_simt_k * (cell % nk_dots_thread_tile_simt_k);
}

/** Writes this thread's wide dots of a cut block-scaled tile into its @p slot , in rows of the
 *  tile, both bases applied and the tensor factors left to the join, and answers the cells whose
 *  spreads leave the rebased window, numbered as @c nk_dots_exact_cell_simt_ reads them, for an
 *  @p exact_piece to sum exactly; every piece leaves those cells zero. */
NUMKONG_DEVICE unsigned nk_dots_store_slot_rebased_simt_(
    nk_byte_t *slot, int exact_piece, nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
    nk_size_t first_column, nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
    nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
    nk_dot_wide_sum_t *partials = (nk_dot_wide_sum_t *)slot;
    unsigned exact = 0;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step) {
            unsigned const tile_row = thread_row + nk_dots_grid_side_simt_k * row_step;
            unsigned const tile_column = thread_column + nk_dots_grid_side_simt_k * column_step;
            nk_dot_wide_sum_t dot = {0, 0};
            if (!nk_dots_scaled_exceeds_simt_(spreads[0][tile_row], spreads[1][tile_column], 0))
                dot.sum = totals[row_step][column_step], dot.exponent = bases[0][tile_row] + bases[1][tile_column];
            else if (exact_piece && first_row + tile_row < arguments->rows_end &&
                     first_column + tile_column < arguments->column_count)
                exact |= 1u << (row_step * nk_dots_thread_tile_simt_k + column_step);
            partials[tile_row * nk_dots_tile_simt_k + tile_column] = dot;
        }
    return exact;
}

/** Generates the block-scaled norms, exact sums, metrics and tile stores over the F32
 *  arithmetic of @p vendor . */
#define nk_define_dots_block_scaled_simt_(vendor)                                                                      \
    /* The product of two F32 tensor scales as a mantissa product and a power of two. */                               \
    NUMKONG_DEVICE nk_dots_tensor_factor_t nk_dots_tensor_factor_##vendor##_(nk_f32_t first, nk_f32_t second) {        \
        nk_dots_tensor_factor_t factor;                                                                                \
        nk_i32_t first_exponent, second_exponent;                                                                      \
        nk_f32_t const first_mantissa = nk_f32_split_simt_(first, &first_exponent);                                    \
        factor.mantissa = nk_f32_mul_rn_##vendor##_(first_mantissa, nk_f32_split_simt_(second, &second_exponent));     \
        factor.exponent = first_exponent + second_exponent;                                                            \
        return factor;                                                                                                 \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_dots_wide_add_##vendor##_(nk_dot_wide_sum_t *state, nk_f32_t value, nk_i32_t exponent) {    \
        if (value == 0) return;                                                                                        \
        if (state->sum == 0 || exponent > state->exponent)                                                             \
            state->sum = nk_f32_scale_simt_(state->sum, state->exponent - exponent), state->exponent = exponent;       \
        else value = nk_f32_scale_simt_(value, exponent - state->exponent);                                            \
        state->sum = nk_f32_add_rn_##vendor##_(state->sum, value);                                                     \
    }                                                                                                                  \
                                                                                                                       \
    /* @p value times a tensor @p factor, its mantissa into the sum and its power into the                             \
     *  exponent. */                                                                                                   \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_wide_times_##vendor##_(nk_dot_wide_sum_t value,                           \
                                                                    nk_dots_tensor_factor_t factor) {                  \
        value.sum = nk_f32_mul_rn_##vendor##_(value.sum, factor.mantissa), value.exponent += factor.exponent;          \
        return value;                                                                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* UE8M0 scale code @p code relative to a row's @p base, exact while the row's spread fits the                     \
     *  window. */                                                                                                     \
    NUMKONG_DEVICE nk_f32_t nk_dots_relative_scale_ue8m0_##vendor##_(unsigned code, nk_i32_t base) {                   \
        nk_i32_t exponent;                                                                                             \
        nk_f32_t const mantissa = nk_ue8m0_split_simt_(code, &exponent);                                               \
        return nk_f32_scale_simt_(mantissa, exponent - base);                                                          \
    }                                                                                                                  \
                                                                                                                       \
    /* UE4M3 scale code @p code relative to a row's @p base, exact while the row's spread fits the                     \
     *  window. */                                                                                                     \
    NUMKONG_DEVICE nk_f32_t nk_dots_relative_scale_ue4m3_##vendor##_(unsigned code, nk_i32_t base) {                   \
        nk_i32_t exponent;                                                                                             \
        nk_f32_t const mantissa = nk_ue4m3_split_simt_(code, &exponent);                                               \
        return nk_f32_scale_simt_(mantissa, exponent - base);                                                          \
    }                                                                                                                  \
                                                                                                                       \
    /* The squared norm of a nvfp4 row of codes relative to its @p base: each block's squares summed                   \
     *  in F32 times its relative scale squared. */                                                                    \
    NUMKONG_DEVICE nk_f32_t nk_dots_sumsq_nvfp4_##vendor##_(nk_byte_t const *row, nk_byte_t const *scales,             \
                                                            nk_size_t depth, nk_i32_t base) {                          \
        nk_f32_t sum = 0;                                                                                              \
        for (nk_size_t block = 0; block * 16 < depth; ++block) {                                                       \
            nk_f32_t block_sum = 0;                                                                                    \
            for (nk_size_t index = block * 16; index != (block + 1) * 16; ++index) {                                   \
                nk_f32_t const value = nk_e2m1_load_f32_simt_(row, index);                                             \
                block_sum = nk_f32_fma_rn_##vendor##_(value, value, block_sum);                                        \
            }                                                                                                          \
            nk_f32_t const scale = nk_dots_relative_scale_ue4m3_##vendor##_(scales[block], base);                      \
            sum = nk_f32_add_rn_##vendor##_(                                                                           \
                sum, nk_f32_mul_rn_##vendor##_(block_sum, nk_f32_mul_rn_##vendor##_(scale, scale)));                   \
        }                                                                                                              \
        return sum;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The squared norm of a mxfp4 row of codes relative to its @p base: each block's squares summed                   \
     *  in F32 times its relative scale squared. */                                                                    \
    NUMKONG_DEVICE nk_f32_t nk_dots_sumsq_mxfp4_##vendor##_(nk_byte_t const *row, nk_byte_t const *scales,             \
                                                            nk_size_t depth, nk_i32_t base) {                          \
        nk_f32_t sum = 0;                                                                                              \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t block_sum = 0;                                                                                    \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index) {                                   \
                nk_f32_t const value = nk_e2m1_load_f32_simt_(row, index);                                             \
                block_sum = nk_f32_fma_rn_##vendor##_(value, value, block_sum);                                        \
            }                                                                                                          \
            nk_f32_t const scale = nk_dots_relative_scale_ue8m0_##vendor##_(scales[block], base);                      \
            sum = nk_f32_add_rn_##vendor##_(                                                                           \
                sum, nk_f32_mul_rn_##vendor##_(block_sum, nk_f32_mul_rn_##vendor##_(scale, scale)));                   \
        }                                                                                                              \
        return sum;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The squared norm of a mxfp8e4m3 row of codes relative to its @p base: each block's squares                      \
     *  summed in F32 times its relative scale squared. */                                                             \
    NUMKONG_DEVICE nk_f32_t nk_dots_sumsq_mxfp8e4m3_##vendor##_(nk_byte_t const *row, nk_byte_t const *scales,         \
                                                                nk_size_t depth, nk_i32_t base) {                      \
        nk_f32_t sum = 0;                                                                                              \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t block_sum = 0;                                                                                    \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index) {                                   \
                nk_f32_t const value = nk_e4m3_load_f32_simt_(row, index);                                             \
                block_sum = nk_f32_fma_rn_##vendor##_(value, value, block_sum);                                        \
            }                                                                                                          \
            nk_f32_t const scale = nk_dots_relative_scale_ue8m0_##vendor##_(scales[block], base);                      \
            sum = nk_f32_add_rn_##vendor##_(                                                                           \
                sum, nk_f32_mul_rn_##vendor##_(block_sum, nk_f32_mul_rn_##vendor##_(scale, scale)));                   \
        }                                                                                                              \
        return sum;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The squared norm of a mxfp8e5m2 row of codes relative to its @p base: each block's squares                      \
     *  summed in F32 times its relative scale squared. */                                                             \
    NUMKONG_DEVICE nk_f32_t nk_dots_sumsq_mxfp8e5m2_##vendor##_(nk_byte_t const *row, nk_byte_t const *scales,         \
                                                                nk_size_t depth, nk_i32_t base) {                      \
        nk_f32_t sum = 0;                                                                                              \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t block_sum = 0;                                                                                    \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index) {                                   \
                nk_f32_t const value = nk_e5m2_load_f32_simt_(row, index);                                             \
                block_sum = nk_f32_fma_rn_##vendor##_(value, value, block_sum);                                        \
            }                                                                                                          \
            nk_f32_t const scale = nk_dots_relative_scale_ue8m0_##vendor##_(scales[block], base);                      \
            sum = nk_f32_add_rn_##vendor##_(                                                                           \
                sum, nk_f32_mul_rn_##vendor##_(block_sum, nk_f32_mul_rn_##vendor##_(scale, scale)));                   \
        }                                                                                                              \
        return sum;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The squared norm of a mxfp6e2m3 row of codes relative to its @p base: each block's squares                      \
     *  summed in F32 times its relative scale squared. */                                                             \
    NUMKONG_DEVICE nk_f32_t nk_dots_sumsq_mxfp6e2m3_##vendor##_(nk_byte_t const *row, nk_byte_t const *scales,         \
                                                                nk_size_t depth, nk_i32_t base) {                      \
        nk_f32_t sum = 0;                                                                                              \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t block_sum = 0;                                                                                    \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index) {                                   \
                nk_f32_t const value = nk_e2m3_load_f32_simt_(row, index);                                             \
                block_sum = nk_f32_fma_rn_##vendor##_(value, value, block_sum);                                        \
            }                                                                                                          \
            nk_f32_t const scale = nk_dots_relative_scale_ue8m0_##vendor##_(scales[block], base);                      \
            sum = nk_f32_add_rn_##vendor##_(                                                                           \
                sum, nk_f32_mul_rn_##vendor##_(block_sum, nk_f32_mul_rn_##vendor##_(scale, scale)));                   \
        }                                                                                                              \
        return sum;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The squared norm of a mxfp6e3m2 row of codes relative to its @p base: each block's squares                      \
     *  summed in F32 times its relative scale squared. */                                                             \
    NUMKONG_DEVICE nk_f32_t nk_dots_sumsq_mxfp6e3m2_##vendor##_(nk_byte_t const *row, nk_byte_t const *scales,         \
                                                                nk_size_t depth, nk_i32_t base) {                      \
        nk_f32_t sum = 0;                                                                                              \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t block_sum = 0;                                                                                    \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index) {                                   \
                nk_f32_t const value = nk_e3m2_load_f32_simt_(row, index);                                             \
                block_sum = nk_f32_fma_rn_##vendor##_(value, value, block_sum);                                        \
            }                                                                                                          \
            nk_f32_t const scale = nk_dots_relative_scale_ue8m0_##vendor##_(scales[block], base);                      \
            sum = nk_f32_add_rn_##vendor##_(                                                                           \
                sum, nk_f32_mul_rn_##vendor##_(block_sum, nk_f32_mul_rn_##vendor##_(scale, scale)));                   \
        }                                                                                                              \
        return sum;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* A packed nvfp4 column's squared norm at base 0, without the tensor scale; lane 0 sums it                        \
     *  whole, as the tiles do. */                                                                                     \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_sumsq_lane_nvfp4_##vendor##_(                                             \
        nk_byte_t const *row, nk_size_t depth, unsigned lane, nk_byte_t const *scales, nk_f32_t) {                     \
        nk_dot_wide_sum_t norm = {0, 0};                                                                               \
        if (lane != 0) return norm;                                                                                    \
        norm.sum = nk_dots_sumsq_nvfp4_##vendor##_(row, scales, depth, 0);                                             \
        return norm;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* A packed mxfp4 column's squared norm relative to four to the power of its base, at twice the                    \
     *  base as the exponent and without the tensor scale; lane 0 sums it whole, as the tiles do. */                   \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_sumsq_lane_mxfp4_##vendor##_(                                             \
        nk_byte_t const *row, nk_size_t depth, unsigned lane, nk_byte_t const *scales, nk_f32_t) {                     \
        nk_dot_wide_sum_t norm = {0, 0};                                                                               \
        if (lane != 0) return norm;                                                                                    \
        nk_i32_t spread;                                                                                               \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales, depth / 32, &spread);                            \
        norm.sum = nk_dots_sumsq_mxfp4_##vendor##_(row, scales, depth, base), norm.exponent = 2 * base;                \
        return norm;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* A packed mxfp8e4m3 column's squared norm relative to four to the power of its base, at twice                    \
     *  the base as the exponent and without the tensor scale; lane 0 sums it whole, as the tiles                      \
     *  do. */                                                                                                         \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_sumsq_lane_mxfp8e4m3_##vendor##_(                                         \
        nk_byte_t const *row, nk_size_t depth, unsigned lane, nk_byte_t const *scales, nk_f32_t) {                     \
        nk_dot_wide_sum_t norm = {0, 0};                                                                               \
        if (lane != 0) return norm;                                                                                    \
        nk_i32_t spread;                                                                                               \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales, depth / 32, &spread);                            \
        norm.sum = nk_dots_sumsq_mxfp8e4m3_##vendor##_(row, scales, depth, base), norm.exponent = 2 * base;            \
        return norm;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* A packed mxfp8e5m2 column's squared norm relative to four to the power of its base, at twice                    \
     *  the base as the exponent and without the tensor scale; lane 0 sums it whole, as the tiles                      \
     *  do. */                                                                                                         \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_sumsq_lane_mxfp8e5m2_##vendor##_(                                         \
        nk_byte_t const *row, nk_size_t depth, unsigned lane, nk_byte_t const *scales, nk_f32_t) {                     \
        nk_dot_wide_sum_t norm = {0, 0};                                                                               \
        if (lane != 0) return norm;                                                                                    \
        nk_i32_t spread;                                                                                               \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales, depth / 32, &spread);                            \
        norm.sum = nk_dots_sumsq_mxfp8e5m2_##vendor##_(row, scales, depth, base), norm.exponent = 2 * base;            \
        return norm;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* A packed mxfp6e2m3 column's squared norm relative to four to the power of its base, at twice                    \
     *  the base as the exponent and without the tensor scale; lane 0 sums it whole, as the tiles                      \
     *  do. */                                                                                                         \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_sumsq_lane_mxfp6e2m3_##vendor##_(                                         \
        nk_byte_t const *row, nk_size_t depth, unsigned lane, nk_byte_t const *scales, nk_f32_t) {                     \
        nk_dot_wide_sum_t norm = {0, 0};                                                                               \
        if (lane != 0) return norm;                                                                                    \
        nk_i32_t spread;                                                                                               \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales, depth / 32, &spread);                            \
        norm.sum = nk_dots_sumsq_mxfp6e2m3_##vendor##_(row, scales, depth, base), norm.exponent = 2 * base;            \
        return norm;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* A packed mxfp6e3m2 column's squared norm relative to four to the power of its base, at twice                    \
     *  the base as the exponent and without the tensor scale; lane 0 sums it whole, as the tiles                      \
     *  do. */                                                                                                         \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_sumsq_lane_mxfp6e3m2_##vendor##_(                                         \
        nk_byte_t const *row, nk_size_t depth, unsigned lane, nk_byte_t const *scales, nk_f32_t) {                     \
        nk_dot_wide_sum_t norm = {0, 0};                                                                               \
        if (lane != 0) return norm;                                                                                    \
        nk_i32_t spread;                                                                                               \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales, depth / 32, &spread);                            \
        norm.sum = nk_dots_sumsq_mxfp6e3m2_##vendor##_(row, scales, depth, base), norm.exponent = 2 * base;            \
        return norm;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* Adds one block's exact sums and TwoSum errors of the dot and of both squared norms into the                     \
     *  wide sums, at the exponents of the block's two scale mantissas. */                                             \
    NUMKONG_DEVICE void nk_dots_wide_block_##vendor##_(                                                                \
        nk_dot_wide_sum_t *dot, nk_dot_wide_sum_t *a_squares, nk_dot_wide_sum_t *b_squares, nk_f32_t const sums[3],    \
        nk_f32_t const errors[3], nk_f32_t a_mantissa, nk_i32_t a_exponent, nk_f32_t b_mantissa,                       \
        nk_i32_t b_exponent) {                                                                                         \
        nk_dots_wide_add_##vendor##_(dot,                                                                              \
                                     nk_f32_mul_rn_##vendor##_(nk_f32_add_rn_##vendor##_(sums[0], errors[0]),          \
                                                               nk_f32_mul_rn_##vendor##_(a_mantissa, b_mantissa)),     \
                                     a_exponent + b_exponent);                                                         \
        nk_dots_wide_add_##vendor##_(a_squares,                                                                        \
                                     nk_f32_mul_rn_##vendor##_(nk_f32_add_rn_##vendor##_(sums[1], errors[1]),          \
                                                               nk_f32_mul_rn_##vendor##_(a_mantissa, a_mantissa)),     \
                                     2 * a_exponent);                                                                  \
        nk_dots_wide_add_##vendor##_(b_squares,                                                                        \
                                     nk_f32_mul_rn_##vendor##_(nk_f32_add_rn_##vendor##_(sums[2], errors[2]),          \
                                                               nk_f32_mul_rn_##vendor##_(b_mantissa, b_mantissa)),     \
                                     2 * b_exponent);                                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* TwoSum of the three products of one element pair into the running sums and their errors, so                     \
     *  cancelling blocks give zero. */                                                                                \
    NUMKONG_DEVICE void nk_dots_two_sum_products_##vendor##_(nk_f32_t sums[3], nk_f32_t errors[3], nk_f32_t a_value,   \
                                                             nk_f32_t b_value) {                                       \
        nk_f32_t const products[3] = {nk_f32_mul_rn_##vendor##_(a_value, b_value),                                     \
                                      nk_f32_mul_rn_##vendor##_(a_value, a_value),                                     \
                                      nk_f32_mul_rn_##vendor##_(b_value, b_value)};                                    \
        for (unsigned term = 0; term != 3; ++term) {                                                                   \
            nk_f32_t const sum = nk_f32_add_rn_##vendor##_(sums[term], products[term]);                                \
            nk_f32_t const split_sum = nk_f32_sub_rn_##vendor##_(sum, sums[term]);                                     \
            errors[term] = nk_f32_add_rn_##vendor##_(                                                                  \
                errors[term], nk_f32_add_rn_##vendor##_(                                                               \
                                  nk_f32_sub_rn_##vendor##_(sums[term], nk_f32_sub_rn_##vendor##_(sum, split_sum)),    \
                                  nk_f32_sub_rn_##vendor##_(products[term], split_sum)));                              \
            sums[term] = sum;                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The dot of an A row and a B row of mxfp4 codes as an unrounded wide sum of exact block sums,                    \
     *  summing both rows' squared norms the same way into @p a_sumsq and @p b_sumsq. */                               \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_recompute_mxfp4_##vendor##_(                                              \
        nk_byte_t const *a_row, nk_byte_t const *a_scales, nk_byte_t const *b_row, nk_byte_t const *b_scales,          \
        nk_size_t depth, nk_dot_wide_sum_t *a_sumsq, nk_dot_wide_sum_t *b_sumsq) {                                     \
        nk_dot_wide_sum_t dot = {0, 0}, a_squares = {0, 0}, b_squares = {0, 0};                                        \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t sums[3] = {0, 0, 0}, errors[3] = {0, 0, 0};                                                       \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index)                                     \
                nk_dots_two_sum_products_##vendor##_(sums, errors, nk_e2m1_load_f32_simt_(a_row, index),               \
                                                     nk_e2m1_load_f32_simt_(b_row, index));                            \
            nk_i32_t a_exponent, b_exponent;                                                                           \
            nk_f32_t const a_mantissa = nk_ue8m0_split_simt_(a_scales[block], &a_exponent);                            \
            nk_f32_t const b_mantissa = nk_ue8m0_split_simt_(b_scales[block], &b_exponent);                            \
            nk_dots_wide_block_##vendor##_(&dot, &a_squares, &b_squares, sums, errors, a_mantissa, a_exponent,         \
                                           b_mantissa, b_exponent);                                                    \
        }                                                                                                              \
        *a_sumsq = a_squares, *b_sumsq = b_squares;                                                                    \
        return dot;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The dot of an A row and a B row of mxfp8e4m3 codes as an unrounded wide sum of exact block                      \
     *  sums, summing both rows' squared norms the same way into @p a_sumsq and @p b_sumsq. */                         \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_recompute_mxfp8e4m3_##vendor##_(                                          \
        nk_byte_t const *a_row, nk_byte_t const *a_scales, nk_byte_t const *b_row, nk_byte_t const *b_scales,          \
        nk_size_t depth, nk_dot_wide_sum_t *a_sumsq, nk_dot_wide_sum_t *b_sumsq) {                                     \
        nk_dot_wide_sum_t dot = {0, 0}, a_squares = {0, 0}, b_squares = {0, 0};                                        \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t sums[3] = {0, 0, 0}, errors[3] = {0, 0, 0};                                                       \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index)                                     \
                nk_dots_two_sum_products_##vendor##_(sums, errors, nk_e4m3_load_f32_simt_(a_row, index),               \
                                                     nk_e4m3_load_f32_simt_(b_row, index));                            \
            nk_i32_t a_exponent, b_exponent;                                                                           \
            nk_f32_t const a_mantissa = nk_ue8m0_split_simt_(a_scales[block], &a_exponent);                            \
            nk_f32_t const b_mantissa = nk_ue8m0_split_simt_(b_scales[block], &b_exponent);                            \
            nk_dots_wide_block_##vendor##_(&dot, &a_squares, &b_squares, sums, errors, a_mantissa, a_exponent,         \
                                           b_mantissa, b_exponent);                                                    \
        }                                                                                                              \
        *a_sumsq = a_squares, *b_sumsq = b_squares;                                                                    \
        return dot;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The dot of an A row and a B row of mxfp8e5m2 codes as an unrounded wide sum of exact block                      \
     *  sums, summing both rows' squared norms the same way into @p a_sumsq and @p b_sumsq. */                         \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_recompute_mxfp8e5m2_##vendor##_(                                          \
        nk_byte_t const *a_row, nk_byte_t const *a_scales, nk_byte_t const *b_row, nk_byte_t const *b_scales,          \
        nk_size_t depth, nk_dot_wide_sum_t *a_sumsq, nk_dot_wide_sum_t *b_sumsq) {                                     \
        nk_dot_wide_sum_t dot = {0, 0}, a_squares = {0, 0}, b_squares = {0, 0};                                        \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t sums[3] = {0, 0, 0}, errors[3] = {0, 0, 0};                                                       \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index)                                     \
                nk_dots_two_sum_products_##vendor##_(sums, errors, nk_e5m2_load_f32_simt_(a_row, index),               \
                                                     nk_e5m2_load_f32_simt_(b_row, index));                            \
            nk_i32_t a_exponent, b_exponent;                                                                           \
            nk_f32_t const a_mantissa = nk_ue8m0_split_simt_(a_scales[block], &a_exponent);                            \
            nk_f32_t const b_mantissa = nk_ue8m0_split_simt_(b_scales[block], &b_exponent);                            \
            nk_dots_wide_block_##vendor##_(&dot, &a_squares, &b_squares, sums, errors, a_mantissa, a_exponent,         \
                                           b_mantissa, b_exponent);                                                    \
        }                                                                                                              \
        *a_sumsq = a_squares, *b_sumsq = b_squares;                                                                    \
        return dot;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The dot of an A row and a B row of mxfp6e2m3 codes as an unrounded wide sum of exact block                      \
     *  sums, summing both rows' squared norms the same way into @p a_sumsq and @p b_sumsq. */                         \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_recompute_mxfp6e2m3_##vendor##_(                                          \
        nk_byte_t const *a_row, nk_byte_t const *a_scales, nk_byte_t const *b_row, nk_byte_t const *b_scales,          \
        nk_size_t depth, nk_dot_wide_sum_t *a_sumsq, nk_dot_wide_sum_t *b_sumsq) {                                     \
        nk_dot_wide_sum_t dot = {0, 0}, a_squares = {0, 0}, b_squares = {0, 0};                                        \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t sums[3] = {0, 0, 0}, errors[3] = {0, 0, 0};                                                       \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index)                                     \
                nk_dots_two_sum_products_##vendor##_(sums, errors, nk_e2m3_load_f32_simt_(a_row, index),               \
                                                     nk_e2m3_load_f32_simt_(b_row, index));                            \
            nk_i32_t a_exponent, b_exponent;                                                                           \
            nk_f32_t const a_mantissa = nk_ue8m0_split_simt_(a_scales[block], &a_exponent);                            \
            nk_f32_t const b_mantissa = nk_ue8m0_split_simt_(b_scales[block], &b_exponent);                            \
            nk_dots_wide_block_##vendor##_(&dot, &a_squares, &b_squares, sums, errors, a_mantissa, a_exponent,         \
                                           b_mantissa, b_exponent);                                                    \
        }                                                                                                              \
        *a_sumsq = a_squares, *b_sumsq = b_squares;                                                                    \
        return dot;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The dot of an A row and a B row of mxfp6e3m2 codes as an unrounded wide sum of exact block                      \
     *  sums, summing both rows' squared norms the same way into @p a_sumsq and @p b_sumsq. */                         \
    NUMKONG_DEVICE nk_dot_wide_sum_t nk_dots_recompute_mxfp6e3m2_##vendor##_(                                          \
        nk_byte_t const *a_row, nk_byte_t const *a_scales, nk_byte_t const *b_row, nk_byte_t const *b_scales,          \
        nk_size_t depth, nk_dot_wide_sum_t *a_sumsq, nk_dot_wide_sum_t *b_sumsq) {                                     \
        nk_dot_wide_sum_t dot = {0, 0}, a_squares = {0, 0}, b_squares = {0, 0};                                        \
        for (nk_size_t block = 0; block * 32 < depth; ++block) {                                                       \
            nk_f32_t sums[3] = {0, 0, 0}, errors[3] = {0, 0, 0};                                                       \
            for (nk_size_t index = block * 32; index != (block + 1) * 32; ++index)                                     \
                nk_dots_two_sum_products_##vendor##_(sums, errors, nk_e3m2_load_f32_simt_(a_row, index),               \
                                                     nk_e3m2_load_f32_simt_(b_row, index));                            \
            nk_i32_t a_exponent, b_exponent;                                                                           \
            nk_f32_t const a_mantissa = nk_ue8m0_split_simt_(a_scales[block], &a_exponent);                            \
            nk_f32_t const b_mantissa = nk_ue8m0_split_simt_(b_scales[block], &b_exponent);                            \
            nk_dots_wide_block_##vendor##_(&dot, &a_squares, &b_squares, sums, errors, a_mantissa, a_exponent,         \
                                           b_mantissa, b_exponent);                                                    \
        }                                                                                                              \
        *a_sumsq = a_squares, *b_sumsq = b_squares;                                                                    \
        return dot;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The angular distance of wide sums: 0 for two zero vectors, else 1 for a zero dot, else                          \
     *  max(0, 1 − cosine), the norms' product halved through an even exponent; NaNs propagate. */                   \
    NUMKONG_DEVICE nk_f32_t nk_angular_f32_from_wide_##vendor##_(nk_dot_wide_sum_t dot, nk_dot_wide_sum_t a_sumsq,     \
                                                                 nk_dot_wide_sum_t b_sumsq) {                          \
        if (a_sumsq.sum == 0 && b_sumsq.sum == 0) return 0;                                                            \
        if (dot.sum == 0) return 1;                                                                                    \
        nk_i32_t dot_exponent, a_exponent, b_exponent;                                                                 \
        nk_f32_t const dot_mantissa = nk_f32_split_simt_(dot.sum, &dot_exponent);                                      \
        nk_f32_t const a_mantissa = nk_f32_split_simt_(a_sumsq.sum, &a_exponent);                                      \
        nk_f32_t norms_mantissa = nk_f32_mul_rn_##vendor##_(a_mantissa, nk_f32_split_simt_(b_sumsq.sum, &b_exponent)); \
        nk_i32_t norms_exponent = a_exponent + a_sumsq.exponent + b_exponent + b_sumsq.exponent;                       \
        if (norms_exponent & 1) norms_mantissa = nk_f32_mul_rn_##vendor##_(norms_mantissa, 2.0f), norms_exponent -= 1; \
        nk_f32_t const cosine = nk_f32_scale_simt_(nk_f32_mul_rn_##vendor##_(dot_mantissa, rsqrtf(norms_mantissa)),    \
                                                   dot_exponent + dot.exponent - norms_exponent / 2);                  \
        nk_f32_t const angular = 1 - cosine;                                                                           \
        return angular < 0 ? 0 : angular;                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The euclidean distance of wide sums: the squared norms of a and b less twice their dot,                         \
     *  summed wide, clamped at zero, its root taken through an even exponent; NaNs propagate. */                      \
    NUMKONG_DEVICE nk_f32_t nk_euclidean_f32_from_wide_##vendor##_(nk_dot_wide_sum_t dot, nk_dot_wide_sum_t a_sumsq,   \
                                                                   nk_dot_wide_sum_t b_sumsq) {                        \
        nk_dot_wide_sum_t squares = {0, 0};                                                                            \
        nk_i32_t exponent;                                                                                             \
        nk_f32_t mantissa = nk_f32_split_simt_(a_sumsq.sum, &exponent);                                                \
        nk_dots_wide_add_##vendor##_(&squares, mantissa, exponent + a_sumsq.exponent);                                 \
        mantissa = nk_f32_split_simt_(b_sumsq.sum, &exponent);                                                         \
        nk_dots_wide_add_##vendor##_(&squares, mantissa, exponent + b_sumsq.exponent);                                 \
        mantissa = nk_f32_split_simt_(dot.sum, &exponent);                                                             \
        nk_dots_wide_add_##vendor##_(&squares, -mantissa, exponent + dot.exponent + 1);                                \
        if (squares.sum != squares.sum) return squares.sum;                                                            \
        if (squares.sum <= 0) return 0;                                                                                \
        if (squares.exponent & 1) squares.sum = nk_f32_mul_rn_##vendor##_(squares.sum, 2.0f), squares.exponent -= 1;   \
        return nk_f32_scale_simt_(sqrtf(squares.sum), squares.exponent / 2);                                           \
    }                                                                                                                  \
                                                                                                                       \
    /* The @p metric of one pair from its wide dot and wide squared norms, tensor factors applied,                     \
     *  rounding once. */                                                                                              \
    NUMKONG_DEVICE nk_f32_t nk_dots_wide_metric_##vendor##_(nk_dots_metric_t metric, nk_dot_wide_sum_t dot,            \
                                                            nk_dot_wide_sum_t a_sumsq, nk_dot_wide_sum_t b_sumsq) {    \
        switch (metric) {                                                                                              \
        case nk_dots_metric_dot_k: return nk_f32_scale_simt_(dot.sum, dot.exponent);                                   \
        case nk_dots_metric_angular_k: return nk_angular_f32_from_wide_##vendor##_(dot, a_sumsq, b_sumsq);             \
        default: return nk_euclidean_f32_from_wide_##vendor##_(dot, a_sumsq, b_sumsq);                                 \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Stores at @p column of the F32 row @p output the @p metric of the wide sums, rounded                            \
     *  once. */                                                                                                       \
    NUMKONG_DEVICE void nk_dots_store_scaled_##vendor##_(nk_byte_t *output, nk_size_t column, nk_dots_metric_t metric, \
                                                         nk_dot_wide_sum_t dot, nk_dot_wide_sum_t a_sumsq,             \
                                                         nk_dot_wide_sum_t b_sumsq) {                                  \
        nk_f32_t *results = (nk_f32_t *)output;                                                                        \
        results[column] = nk_dots_wide_metric_##vendor##_(metric, dot, a_sumsq, b_sumsq);                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Adds part after part the wide partials inside @p band that a launch of @p arguments left in                     \
     *  its workspace, and rounds each sum once into its F32 output. */                                                \
    NUMKONG_DEVICE void nk_dots_join_wide_##vendor##_(nk_diagonal_band_t band,                                         \
                                                      nk_dots_tile_arguments_t const *arguments) {                     \
        nk_size_t const outputs = nk_dots_join_units_simt_(arguments, sizeof(nk_dot_wide_sum_t));                      \
        nk_f32_t const a_tensor_scale = arguments->a_tensor_scale ? *arguments->a_tensor_scale : 1;                    \
        nk_f32_t const b_tensor_scale = arguments->b_tensor_scale ? *arguments->b_tensor_scale : 1;                    \
        nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_##vendor##_(a_tensor_scale, b_tensor_scale);      \
        for (nk_size_t index = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; index < outputs;                      \
             index += gridDim.x * (nk_size_t)blockDim.x) {                                                             \
            nk_size_t row, column, cell, column_begin, column_end, first_part, last_part;                              \
            unsigned lanes;                                                                                            \
            if (!nk_dots_join_unit_simt_(band, arguments, sizeof(nk_dot_wide_sum_t), index, &row, &column, &lanes,     \
                                         &cell, &column_begin, &column_end, &first_part, &last_part))                  \
                continue;                                                                                              \
            nk_dot_wide_sum_t totals[2] = {{0, 0}, {0, 0}};                                                            \
            for (nk_size_t part = first_part; part <= last_part; ++part) {                                             \
                nk_dot_wide_sum_t const *partials = (nk_dot_wide_sum_t const *)nk_dots_join_partials_simt_(            \
                    arguments, sizeof(nk_dot_wide_sum_t), part, last_part, cell);                                      \
                for (unsigned lane = 0; lane < lanes; ++lane)                                                          \
                    nk_dots_wide_add_##vendor##_(&totals[lane], partials[lane].sum, partials[lane].exponent);          \
            }                                                                                                          \
            nk_f32_t *results = (nk_f32_t *)nk_advance_bytes_(arguments->c, row * arguments->c_stride);                \
            for (unsigned lane = 0; lane < lanes; ++lane)                                                              \
                if (column + lane >= column_begin && column + lane < column_end) {                                     \
                    nk_dot_wide_sum_t const scaled = nk_dots_wide_times_##vendor##_(totals[lane], factor);             \
                    results[column + lane] = nk_f32_scale_simt_(scaled.sum, scaled.exponent);                          \
                }                                                                                                      \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Stages the UE8M0 scales of block @p block of the first 64 rows and columns relative to their                    \
     *  bases, zeros past the rows. */                                                                                 \
    NUMKONG_DEVICE void nk_dots_stage_scales_ue8m0_##vendor##_(                                                        \
        nk_dots_tile_arguments_t const *arguments, nk_size_t first_row, nk_size_t first_column, nk_size_t block,       \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_f32_t a_scales[nk_dots_tile_simt_k],                          \
        nk_f32_t b_scales[nk_dots_tile_simt_k]) {                                                                      \
        if (threadIdx.x >= nk_dots_tile_simt_k) return;                                                                \
        nk_size_t const row = first_row + threadIdx.x, column = first_column + threadIdx.x;                            \
        a_scales[threadIdx.x] = row < arguments->rows_end                                                              \
                                    ? nk_dots_relative_scale_ue8m0_##vendor##_(                                        \
                                          arguments->a_scales[row * arguments->a_scales_stride + block],               \
                                          bases[0][threadIdx.x])                                                       \
                                    : 0;                                                                               \
        b_scales[threadIdx.x] = column < arguments->column_count                                                       \
                                    ? nk_dots_relative_scale_ue8m0_##vendor##_(                                        \
                                          arguments->b_scales[column * arguments->b_scales_stride + block],            \
                                          bases[1][threadIdx.x])                                                       \
                                    : 0;                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Stages the UE4M3 scales of block @p block of the first 64 rows and columns relative to their                    \
     *  bases, zeros past the rows. */                                                                                 \
    NUMKONG_DEVICE void nk_dots_stage_scales_ue4m3_##vendor##_(                                                        \
        nk_dots_tile_arguments_t const *arguments, nk_size_t first_row, nk_size_t first_column, nk_size_t block,       \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_f32_t a_scales[nk_dots_tile_simt_k],                          \
        nk_f32_t b_scales[nk_dots_tile_simt_k]) {                                                                      \
        if (threadIdx.x >= nk_dots_tile_simt_k) return;                                                                \
        nk_size_t const row = first_row + threadIdx.x, column = first_column + threadIdx.x;                            \
        a_scales[threadIdx.x] = row < arguments->rows_end                                                              \
                                    ? nk_dots_relative_scale_ue4m3_##vendor##_(                                        \
                                          arguments->a_scales[row * arguments->a_scales_stride + block],               \
                                          bases[0][threadIdx.x])                                                       \
                                    : 0;                                                                               \
        b_scales[threadIdx.x] = column < arguments->column_count                                                       \
                                    ? nk_dots_relative_scale_ue4m3_##vendor##_(                                        \
                                          arguments->b_scales[column * arguments->b_scales_stride + block],            \
                                          bases[1][threadIdx.x])                                                       \
                                    : 0;                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases row <tt>first + threadIdx.x</tt> of @p count nvfp4 rows into a slot of @p bases and                     \
     *  @p spreads and, for a @p normalized metric, its squared norm relative to the base into                         \
     *  @p norms, read from @p packed_norms unless null; zeros past the rows. */                                       \
    NUMKONG_DEVICE void nk_dots_rebase_rows_nvfp4_##vendor##_(                                                         \
        nk_byte_t const *rows, nk_size_t stride, nk_u8_t const *scales, nk_size_t scales_stride, nk_size_t first,      \
        nk_size_t count, nk_size_t depth, int normalized, nk_dot_wide_sum_t const *packed_norms, nk_i32_t *bases,      \
        nk_i32_t *spreads, nk_f32_t *norms) {                                                                          \
        unsigned const slot = threadIdx.x % nk_dots_tile_simt_k;                                                       \
        nk_size_t const row = first + slot;                                                                            \
        if (row >= count) {                                                                                            \
            bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;                                                       \
            return;                                                                                                    \
        }                                                                                                              \
        /* UE4M3 scales keep NVFP4 lines at base 0, as the serial kernels do */                                        \
        bases[slot] = 0, spreads[slot] = 0;                                                                            \
        if (!normalized) norms[slot] = 0;                                                                              \
        else if (packed_norms) norms[slot] = packed_norms[row].sum;                                                    \
        else                                                                                                           \
            norms[slot] = nk_dots_sumsq_nvfp4_##vendor##_(rows + row * stride, scales + row * scales_stride, depth,    \
                                                          0);                                                          \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases row <tt>first + threadIdx.x</tt> of @p count mxfp4 rows into a slot of @p bases and                     \
     *  @p spreads and, for a @p normalized metric, its squared norm relative to the base into                         \
     *  @p norms, read from @p packed_norms unless null; zeros past the rows. */                                       \
    NUMKONG_DEVICE void nk_dots_rebase_rows_mxfp4_##vendor##_(                                                         \
        nk_byte_t const *rows, nk_size_t stride, nk_u8_t const *scales, nk_size_t scales_stride, nk_size_t first,      \
        nk_size_t count, nk_size_t depth, nk_size_t first_block, nk_size_t end_block, int normalized,                  \
        nk_dot_wide_sum_t const *packed_norms, nk_i32_t *bases, nk_i32_t *spreads, nk_f32_t *norms) {                  \
        unsigned const slot = threadIdx.x % nk_dots_tile_simt_k;                                                       \
        nk_size_t const row = first + slot;                                                                            \
        if (row >= count) {                                                                                            \
            bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;                                                       \
            return;                                                                                                    \
        }                                                                                                              \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales + row * scales_stride + first_block,              \
                                                              end_block - first_block, &spreads[slot]);                \
        bases[slot] = base;                                                                                            \
        if (!normalized) norms[slot] = 0;                                                                              \
        else if (packed_norms) norms[slot] = packed_norms[row].sum;                                                    \
        else                                                                                                           \
            norms[slot] = nk_dots_sumsq_mxfp4_##vendor##_(rows + row * stride, scales + row * scales_stride, depth,    \
                                                          base);                                                       \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases row <tt>first + threadIdx.x</tt> of @p count mxfp8e4m3 rows into a slot of @p bases                     \
     *  and @p spreads and, for a @p normalized metric, its squared norm relative to the base into                     \
     *  @p norms, read from @p packed_norms unless null; zeros past the rows. */                                       \
    NUMKONG_DEVICE void nk_dots_rebase_rows_mxfp8e4m3_##vendor##_(                                                     \
        nk_byte_t const *rows, nk_size_t stride, nk_u8_t const *scales, nk_size_t scales_stride, nk_size_t first,      \
        nk_size_t count, nk_size_t depth, nk_size_t first_block, nk_size_t end_block, int normalized,                  \
        nk_dot_wide_sum_t const *packed_norms, nk_i32_t *bases, nk_i32_t *spreads, nk_f32_t *norms) {                  \
        unsigned const slot = threadIdx.x % nk_dots_tile_simt_k;                                                       \
        nk_size_t const row = first + slot;                                                                            \
        if (row >= count) {                                                                                            \
            bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;                                                       \
            return;                                                                                                    \
        }                                                                                                              \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales + row * scales_stride + first_block,              \
                                                              end_block - first_block, &spreads[slot]);                \
        bases[slot] = base;                                                                                            \
        if (!normalized) norms[slot] = 0;                                                                              \
        else if (packed_norms) norms[slot] = packed_norms[row].sum;                                                    \
        else                                                                                                           \
            norms[slot] = nk_dots_sumsq_mxfp8e4m3_##vendor##_(rows + row * stride, scales + row * scales_stride,       \
                                                              depth, base);                                            \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases row <tt>first + threadIdx.x</tt> of @p count mxfp8e5m2 rows into a slot of @p bases                     \
     *  and @p spreads and, for a @p normalized metric, its squared norm relative to the base into                     \
     *  @p norms, read from @p packed_norms unless null; zeros past the rows. */                                       \
    NUMKONG_DEVICE void nk_dots_rebase_rows_mxfp8e5m2_##vendor##_(                                                     \
        nk_byte_t const *rows, nk_size_t stride, nk_u8_t const *scales, nk_size_t scales_stride, nk_size_t first,      \
        nk_size_t count, nk_size_t depth, nk_size_t first_block, nk_size_t end_block, int normalized,                  \
        nk_dot_wide_sum_t const *packed_norms, nk_i32_t *bases, nk_i32_t *spreads, nk_f32_t *norms) {                  \
        unsigned const slot = threadIdx.x % nk_dots_tile_simt_k;                                                       \
        nk_size_t const row = first + slot;                                                                            \
        if (row >= count) {                                                                                            \
            bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;                                                       \
            return;                                                                                                    \
        }                                                                                                              \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales + row * scales_stride + first_block,              \
                                                              end_block - first_block, &spreads[slot]);                \
        bases[slot] = base;                                                                                            \
        if (!normalized) norms[slot] = 0;                                                                              \
        else if (packed_norms) norms[slot] = packed_norms[row].sum;                                                    \
        else                                                                                                           \
            norms[slot] = nk_dots_sumsq_mxfp8e5m2_##vendor##_(rows + row * stride, scales + row * scales_stride,       \
                                                              depth, base);                                            \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases row <tt>first + threadIdx.x</tt> of @p count mxfp6e2m3 rows into a slot of @p bases                     \
     *  and @p spreads and, for a @p normalized metric, its squared norm relative to the base into                     \
     *  @p norms, read from @p packed_norms unless null; zeros past the rows. */                                       \
    NUMKONG_DEVICE void nk_dots_rebase_rows_mxfp6e2m3_##vendor##_(                                                     \
        nk_byte_t const *rows, nk_size_t stride, nk_u8_t const *scales, nk_size_t scales_stride, nk_size_t first,      \
        nk_size_t count, nk_size_t depth, nk_size_t first_block, nk_size_t end_block, int normalized,                  \
        nk_dot_wide_sum_t const *packed_norms, nk_i32_t *bases, nk_i32_t *spreads, nk_f32_t *norms) {                  \
        unsigned const slot = threadIdx.x % nk_dots_tile_simt_k;                                                       \
        nk_size_t const row = first + slot;                                                                            \
        if (row >= count) {                                                                                            \
            bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;                                                       \
            return;                                                                                                    \
        }                                                                                                              \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales + row * scales_stride + first_block,              \
                                                              end_block - first_block, &spreads[slot]);                \
        bases[slot] = base;                                                                                            \
        if (!normalized) norms[slot] = 0;                                                                              \
        else if (packed_norms) norms[slot] = packed_norms[row].sum;                                                    \
        else                                                                                                           \
            norms[slot] = nk_dots_sumsq_mxfp6e2m3_##vendor##_(rows + row * stride, scales + row * scales_stride,       \
                                                              depth, base);                                            \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases row <tt>first + threadIdx.x</tt> of @p count mxfp6e3m2 rows into a slot of @p bases                     \
     *  and @p spreads and, for a @p normalized metric, its squared norm relative to the base into                     \
     *  @p norms, read from @p packed_norms unless null; zeros past the rows. */                                       \
    NUMKONG_DEVICE void nk_dots_rebase_rows_mxfp6e3m2_##vendor##_(                                                     \
        nk_byte_t const *rows, nk_size_t stride, nk_u8_t const *scales, nk_size_t scales_stride, nk_size_t first,      \
        nk_size_t count, nk_size_t depth, nk_size_t first_block, nk_size_t end_block, int normalized,                  \
        nk_dot_wide_sum_t const *packed_norms, nk_i32_t *bases, nk_i32_t *spreads, nk_f32_t *norms) {                  \
        unsigned const slot = threadIdx.x % nk_dots_tile_simt_k;                                                       \
        nk_size_t const row = first + slot;                                                                            \
        if (row >= count) {                                                                                            \
            bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;                                                       \
            return;                                                                                                    \
        }                                                                                                              \
        nk_i32_t const base = nk_dots_scaled_base_ue8m0_simt_(scales + row * scales_stride + first_block,              \
                                                              end_block - first_block, &spreads[slot]);                \
        bases[slot] = base;                                                                                            \
        if (!normalized) norms[slot] = 0;                                                                              \
        else if (packed_norms) norms[slot] = packed_norms[row].sum;                                                    \
        else                                                                                                           \
            norms[slot] = nk_dots_sumsq_mxfp6e3m2_##vendor##_(rows + row * stride, scales + row * scales_stride,       \
                                                              depth, base);                                            \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE nk_dots_scaled_factors_simt_t nk_dots_tensor_factors_##vendor##_(                                   \
        nk_dots_tile_arguments_t const *arguments) {                                                                   \
        nk_f32_t const a_tensor_scale = arguments->a_tensor_scale ? *arguments->a_tensor_scale : 1;                    \
        nk_f32_t const b_tensor_scale = arguments->b_tensor_scale ? *arguments->b_tensor_scale : 1;                    \
        nk_dots_scaled_factors_simt_t factors;                                                                         \
        factors.dot = nk_dots_tensor_factor_##vendor##_(a_tensor_scale, b_tensor_scale);                               \
        factors.a_squares = nk_dots_tensor_factor_##vendor##_(a_tensor_scale, a_tensor_scale);                         \
        factors.b_squares = nk_dots_tensor_factor_##vendor##_(b_tensor_scale, b_tensor_scale);                         \
        return factors;                                                                                                \
    }                                                                                                                  \
                                                                                                                       \
    /* Applies the tensor factors to wide sums that were computed exactly. */                                          \
    NUMKONG_DEVICE void nk_dots_apply_factors_##vendor##_(nk_dots_scaled_factors_simt_t const *factors,                \
                                                          nk_dot_wide_sum_t *dot, nk_dot_wide_sum_t *a_sumsq,          \
                                                          nk_dot_wide_sum_t *b_sumsq) {                                \
        *dot = nk_dots_wide_times_##vendor##_(*dot, factors->dot);                                                     \
        *a_sumsq = nk_dots_wide_times_##vendor##_(*a_sumsq, factors->a_squares);                                       \
        *b_sumsq = nk_dots_wide_times_##vendor##_(*b_sumsq, factors->b_squares);                                       \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases the 64 rows of A from @p first_row and the 64 columns of B from @p first_column into                    \
     *  @p bases, @p spreads and, for a normalized @p metric, @p norms, one thread a row, B's norms                    \
     *  read from the pack when it has them. Its first barrier retires the previous tile's epilogue                    \
     *  reads, the second publishes these. */                                                                          \
    NUMKONG_DEVICE void nk_dots_rebase_tile_nvfp4_##vendor##_(                                                         \
        nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,                       \
        nk_size_t first_column, nk_i32_t bases[2][nk_dots_tile_simt_k], nk_i32_t spreads[2][nk_dots_tile_simt_k],      \
        nk_f32_t norms[2][nk_dots_tile_simt_k]) {                                                                      \
        int const normalized = metric != nk_dots_metric_dot_k;                                                         \
        __syncthreads();                                                                                               \
        if (threadIdx.x < nk_dots_tile_simt_k)                                                                         \
            nk_dots_rebase_rows_nvfp4_##vendor##_(                                                                     \
                arguments->a, arguments->a_stride, arguments->a_scales, arguments->a_scales_stride, first_row,         \
                arguments->rows_end, arguments->depth, normalized, NUMKONG_NULL, bases[0], spreads[0], norms[0]);      \
        else if (threadIdx.x < 2 * nk_dots_tile_simt_k)                                                                \
            nk_dots_rebase_rows_nvfp4_##vendor##_(                                                                     \
                arguments->b, arguments->b_stride, arguments->b_scales, arguments->b_scales_stride, first_column,      \
                arguments->column_count, arguments->depth, normalized, (nk_dot_wide_sum_t const *)arguments->b_norms,  \
                bases[1], spreads[1], norms[1]);                                                                       \
        __syncthreads();                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases the mxfp4 lines of the tile at @p first_row and @p first_column, A from the first 64                    \
     *  threads and B from the next, with their norms relative to the bases for a metric. */                           \
    NUMKONG_DEVICE void nk_dots_rebase_tile_mxfp4_##vendor##_(                                                         \
        nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,                       \
        nk_size_t first_column, nk_dots_piece_t const *piece, nk_size_t slab_blocks,                                   \
        nk_i32_t bases[2][nk_dots_tile_simt_k], nk_i32_t spreads[2][nk_dots_tile_simt_k],                              \
        nk_f32_t norms[2][nk_dots_tile_simt_k]) {                                                                      \
        int const normalized = metric != nk_dots_metric_dot_k;                                                         \
        nk_size_t const blocks = arguments->depth / 32, first_block = piece->first_slab * slab_blocks;                 \
        nk_size_t const end_block = piece->end_slab * slab_blocks < blocks ? piece->end_slab * slab_blocks : blocks;   \
        __syncthreads();                                                                                               \
        if (threadIdx.x < nk_dots_tile_simt_k)                                                                         \
            nk_dots_rebase_rows_mxfp4_##vendor##_(arguments->a, arguments->a_stride, arguments->a_scales,              \
                                                  arguments->a_scales_stride, first_row, arguments->rows_end,          \
                                                  arguments->depth, first_block, end_block, normalized, NUMKONG_NULL,  \
                                                  bases[0], spreads[0], norms[0]);                                     \
        else if (threadIdx.x < 2 * nk_dots_tile_simt_k)                                                                \
            nk_dots_rebase_rows_mxfp4_##vendor##_(                                                                     \
                arguments->b, arguments->b_stride, arguments->b_scales, arguments->b_scales_stride, first_column,      \
                arguments->column_count, arguments->depth, first_block, end_block, normalized,                         \
                (nk_dot_wide_sum_t const *)arguments->b_norms, bases[1], spreads[1], norms[1]);                        \
        __syncthreads();                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases the mxfp6e2m3 lines of the tile at @p first_row and @p first_column, A from the first                   \
     *  64 threads and B from the next, with their norms relative to the bases for a metric. */                        \
    NUMKONG_DEVICE void nk_dots_rebase_tile_mxfp6e2m3_##vendor##_(                                                     \
        nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,                       \
        nk_size_t first_column, nk_dots_piece_t const *piece, nk_size_t slab_blocks,                                   \
        nk_i32_t bases[2][nk_dots_tile_simt_k], nk_i32_t spreads[2][nk_dots_tile_simt_k],                              \
        nk_f32_t norms[2][nk_dots_tile_simt_k]) {                                                                      \
        int const normalized = metric != nk_dots_metric_dot_k;                                                         \
        nk_size_t const blocks = arguments->depth / 32, first_block = piece->first_slab * slab_blocks;                 \
        nk_size_t const end_block = piece->end_slab * slab_blocks < blocks ? piece->end_slab * slab_blocks : blocks;   \
        __syncthreads();                                                                                               \
        if (threadIdx.x < nk_dots_tile_simt_k)                                                                         \
            nk_dots_rebase_rows_mxfp6e2m3_##vendor##_(arguments->a, arguments->a_stride, arguments->a_scales,          \
                                                      arguments->a_scales_stride, first_row, arguments->rows_end,      \
                                                      arguments->depth, first_block, end_block, normalized,            \
                                                      NUMKONG_NULL, bases[0], spreads[0], norms[0]);                   \
        else if (threadIdx.x < 2 * nk_dots_tile_simt_k)                                                                \
            nk_dots_rebase_rows_mxfp6e2m3_##vendor##_(                                                                 \
                arguments->b, arguments->b_stride, arguments->b_scales, arguments->b_scales_stride, first_column,      \
                arguments->column_count, arguments->depth, first_block, end_block, normalized,                         \
                (nk_dot_wide_sum_t const *)arguments->b_norms, bases[1], spreads[1], norms[1]);                        \
        __syncthreads();                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases the mxfp6e3m2 lines of the tile at @p first_row and @p first_column, A from the first                   \
     *  64 threads and B from the next, with their norms relative to the bases for a metric. */                        \
    NUMKONG_DEVICE void nk_dots_rebase_tile_mxfp6e3m2_##vendor##_(                                                     \
        nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,                       \
        nk_size_t first_column, nk_dots_piece_t const *piece, nk_size_t slab_blocks,                                   \
        nk_i32_t bases[2][nk_dots_tile_simt_k], nk_i32_t spreads[2][nk_dots_tile_simt_k],                              \
        nk_f32_t norms[2][nk_dots_tile_simt_k]) {                                                                      \
        int const normalized = metric != nk_dots_metric_dot_k;                                                         \
        nk_size_t const blocks = arguments->depth / 32, first_block = piece->first_slab * slab_blocks;                 \
        nk_size_t const end_block = piece->end_slab * slab_blocks < blocks ? piece->end_slab * slab_blocks : blocks;   \
        __syncthreads();                                                                                               \
        if (threadIdx.x < nk_dots_tile_simt_k)                                                                         \
            nk_dots_rebase_rows_mxfp6e3m2_##vendor##_(arguments->a, arguments->a_stride, arguments->a_scales,          \
                                                      arguments->a_scales_stride, first_row, arguments->rows_end,      \
                                                      arguments->depth, first_block, end_block, normalized,            \
                                                      NUMKONG_NULL, bases[0], spreads[0], norms[0]);                   \
        else if (threadIdx.x < 2 * nk_dots_tile_simt_k)                                                                \
            nk_dots_rebase_rows_mxfp6e3m2_##vendor##_(                                                                 \
                arguments->b, arguments->b_stride, arguments->b_scales, arguments->b_scales_stride, first_column,      \
                arguments->column_count, arguments->depth, first_block, end_block, normalized,                         \
                (nk_dot_wide_sum_t const *)arguments->b_norms, bases[1], spreads[1], norms[1]);                        \
        __syncthreads();                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases the mxfp8e4m3 lines of the tile at @p first_row and @p first_column, A from the first                   \
     *  64 threads and B from the next, with their norms relative to the bases for a metric. */                        \
    NUMKONG_DEVICE void nk_dots_rebase_tile_mxfp8e4m3_##vendor##_(                                                     \
        nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,                       \
        nk_size_t first_column, nk_dots_piece_t const *piece, nk_size_t slab_blocks,                                   \
        nk_i32_t bases[2][nk_dots_tile_simt_k], nk_i32_t spreads[2][nk_dots_tile_simt_k],                              \
        nk_f32_t norms[2][nk_dots_tile_simt_k]) {                                                                      \
        int const normalized = metric != nk_dots_metric_dot_k;                                                         \
        nk_size_t const blocks = arguments->depth / 32, first_block = piece->first_slab * slab_blocks;                 \
        nk_size_t const end_block = piece->end_slab * slab_blocks < blocks ? piece->end_slab * slab_blocks : blocks;   \
        __syncthreads();                                                                                               \
        if (threadIdx.x < nk_dots_tile_simt_k)                                                                         \
            nk_dots_rebase_rows_mxfp8e4m3_##vendor##_(arguments->a, arguments->a_stride, arguments->a_scales,          \
                                                      arguments->a_scales_stride, first_row, arguments->rows_end,      \
                                                      arguments->depth, first_block, end_block, normalized,            \
                                                      NUMKONG_NULL, bases[0], spreads[0], norms[0]);                   \
        else if (threadIdx.x < 2 * nk_dots_tile_simt_k)                                                                \
            nk_dots_rebase_rows_mxfp8e4m3_##vendor##_(                                                                 \
                arguments->b, arguments->b_stride, arguments->b_scales, arguments->b_scales_stride, first_column,      \
                arguments->column_count, arguments->depth, first_block, end_block, normalized,                         \
                (nk_dot_wide_sum_t const *)arguments->b_norms, bases[1], spreads[1], norms[1]);                        \
        __syncthreads();                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Rebases the mxfp8e5m2 lines of the tile at @p first_row and @p first_column, A from the first                   \
     *  64 threads and B from the next, with their norms relative to the bases for a metric. */                        \
    NUMKONG_DEVICE void nk_dots_rebase_tile_mxfp8e5m2_##vendor##_(                                                     \
        nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,                       \
        nk_size_t first_column, nk_dots_piece_t const *piece, nk_size_t slab_blocks,                                   \
        nk_i32_t bases[2][nk_dots_tile_simt_k], nk_i32_t spreads[2][nk_dots_tile_simt_k],                              \
        nk_f32_t norms[2][nk_dots_tile_simt_k]) {                                                                      \
        int const normalized = metric != nk_dots_metric_dot_k;                                                         \
        nk_size_t const blocks = arguments->depth / 32, first_block = piece->first_slab * slab_blocks;                 \
        nk_size_t const end_block = piece->end_slab * slab_blocks < blocks ? piece->end_slab * slab_blocks : blocks;   \
        __syncthreads();                                                                                               \
        if (threadIdx.x < nk_dots_tile_simt_k)                                                                         \
            nk_dots_rebase_rows_mxfp8e5m2_##vendor##_(arguments->a, arguments->a_stride, arguments->a_scales,          \
                                                      arguments->a_scales_stride, first_row, arguments->rows_end,      \
                                                      arguments->depth, first_block, end_block, normalized,            \
                                                      NUMKONG_NULL, bases[0], spreads[0], norms[0]);                   \
        else if (threadIdx.x < 2 * nk_dots_tile_simt_k)                                                                \
            nk_dots_rebase_rows_mxfp8e5m2_##vendor##_(                                                                 \
                arguments->b, arguments->b_stride, arguments->b_scales, arguments->b_scales_stride, first_column,      \
                arguments->column_count, arguments->depth, first_block, end_block, normalized,                         \
                (nk_dot_wide_sum_t const *)arguments->b_norms, bases[1], spreads[1], norms[1]);                        \
        __syncthreads();                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Writes this thread's outputs of one block-scaled tile from its rebased F32 @p totals, both                      \
     *  bases and the tensor factors applied once, and answers the cells whose spreads leave the                       \
     *  rebased window, bit <tt>row_step × 4 + column_step</tt>, for the format's exact sums. */                      \
    NUMKONG_DEVICE unsigned nk_dots_store_tile_rebased_##vendor##_(                                                    \
        nk_dots_metric_t metric, nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,                   \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k],                  \
        nk_f32_t const norms[2][nk_dots_tile_simt_k]) {                                                                \
        unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;                                         \
        unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;                                            \
        int const normalized = metric != nk_dots_metric_dot_k, packed = !nk_dots_symmetric_simt_(band);                \
        unsigned exact = 0;                                                                                            \
        _Pragma("unroll nk_dots_thread_tile_simt_k") for (unsigned row_step = 0;                                       \
                                                          row_step != nk_dots_thread_tile_simt_k; ++row_step) {        \
            unsigned const tile_row = thread_row + nk_dots_grid_side_simt_k * row_step;                                \
            nk_size_t const row = first_row + tile_row;                                                                \
            if (row >= arguments->rows_end) continue;                                                                  \
            nk_size_t column_begin, column_end;                                                                        \
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin,              \
                                             &column_end);                                                             \
            nk_f32_t *output = (nk_f32_t *)nk_advance_bytes_(arguments->c, row * arguments->c_stride);                 \
            _Pragma("unroll nk_dots_thread_tile_simt_k") for (unsigned column_step = 0;                                \
                                                              column_step != nk_dots_thread_tile_simt_k;               \
                                                              ++column_step) {                                         \
                unsigned const tile_column = thread_column + nk_dots_grid_side_simt_k * column_step;                   \
                nk_size_t const column = first_column + tile_column;                                                   \
                if (column < column_begin || column >= column_end) continue;                                           \
                if (!packed && normalized && column == row) {                                                          \
                    output[column] = 0;                                                                                \
                    continue;                                                                                          \
                }                                                                                                      \
                if (nk_dots_scaled_exceeds_simt_(spreads[0][tile_row], spreads[1][tile_column], normalized)) {         \
                    exact |= 1u << (row_step * nk_dots_thread_tile_simt_k + column_step);                              \
                    continue;                                                                                          \
                }                                                                                                      \
                nk_dot_wide_sum_t dot, a_sumsq, b_sumsq;                                                               \
                nk_dots_scaled_wide_simt_(totals[row_step][column_step], bases[0][tile_row], bases[1][tile_column],    \
                                          norms[0][tile_row], norms[1][tile_column], factors, &dot, &a_sumsq,          \
                                          &b_sumsq);                                                                   \
                output[column] = nk_dots_wide_metric_##vendor##_(metric, dot, a_sumsq, b_sumsq);                       \
            }                                                                                                          \
        }                                                                                                              \
        return exact;                                                                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* Writes output @p row, @p column of the @p metric from exact wide sums and the tensor                            \
     *  factors. */                                                                                                    \
    NUMKONG_DEVICE void nk_dots_store_recomputed_##vendor##_(                                                          \
        nk_dots_metric_t metric, nk_dots_tile_arguments_t const *arguments,                                            \
        nk_dots_scaled_factors_simt_t const *factors, nk_size_t row, nk_size_t column, nk_dot_wide_sum_t dot,          \
        nk_dot_wide_sum_t a_sumsq, nk_dot_wide_sum_t b_sumsq) {                                                        \
        nk_dots_apply_factors_##vendor##_(factors, &dot, &a_sumsq, &b_sumsq);                                          \
        nk_dots_store_scaled_##vendor##_((nk_byte_t *)arguments->c + row * arguments->c_stride, column, metric, dot,   \
                                         a_sumsq, b_sumsq);                                                            \
    }                                                                                                                  \
                                                                                                                       \
    /* Writes this thread's outputs of one mxfp4 tile through                                                          \
     *  @c nk_dots_store_tile_rebased_<vendor>_, and exact sums where spreads leave the rebased                        \
     *  window. */                                                                                                     \
    NUMKONG_DEVICE void nk_dots_store_tile_mxfp4_##vendor##_(                                                          \
        nk_dots_metric_t metric, nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,                   \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k],                  \
        nk_f32_t const norms[2][nk_dots_tile_simt_k]) {                                                                \
        unsigned const exact = nk_dots_store_tile_rebased_##vendor##_(                                                 \
            metric, band, arguments, first_row, first_column, factors, totals, bases, spreads, norms);                 \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp4_##vendor##_(                                         \
                arguments->a + row * arguments->a_stride, arguments->a_scales + row * arguments->a_scales_stride,      \
                arguments->b + column * arguments->b_stride,                                                           \
                arguments->b_scales + column * arguments->b_scales_stride, arguments->depth, &a_sumsq, &b_sumsq);      \
            nk_dots_store_recomputed_##vendor##_(metric, arguments, factors, row, column, dot, a_sumsq, b_sumsq);      \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @copydoc nk_dots_store_tile_mxfp4_<vendor>_ */                                                                  \
    NUMKONG_DEVICE void nk_dots_store_tile_mxfp6e2m3_##vendor##_(                                                      \
        nk_dots_metric_t metric, nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,                   \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k],                  \
        nk_f32_t const norms[2][nk_dots_tile_simt_k]) {                                                                \
        unsigned const exact = nk_dots_store_tile_rebased_##vendor##_(                                                 \
            metric, band, arguments, first_row, first_column, factors, totals, bases, spreads, norms);                 \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp6e2m3_##vendor##_(                                     \
                arguments->a + row * arguments->a_stride, arguments->a_scales + row * arguments->a_scales_stride,      \
                arguments->b + column * arguments->b_stride,                                                           \
                arguments->b_scales + column * arguments->b_scales_stride, arguments->depth, &a_sumsq, &b_sumsq);      \
            nk_dots_store_recomputed_##vendor##_(metric, arguments, factors, row, column, dot, a_sumsq, b_sumsq);      \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @copydoc nk_dots_store_tile_mxfp4_<vendor>_ */                                                                  \
    NUMKONG_DEVICE void nk_dots_store_tile_mxfp6e3m2_##vendor##_(                                                      \
        nk_dots_metric_t metric, nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,                   \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k],                  \
        nk_f32_t const norms[2][nk_dots_tile_simt_k]) {                                                                \
        unsigned const exact = nk_dots_store_tile_rebased_##vendor##_(                                                 \
            metric, band, arguments, first_row, first_column, factors, totals, bases, spreads, norms);                 \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp6e3m2_##vendor##_(                                     \
                arguments->a + row * arguments->a_stride, arguments->a_scales + row * arguments->a_scales_stride,      \
                arguments->b + column * arguments->b_stride,                                                           \
                arguments->b_scales + column * arguments->b_scales_stride, arguments->depth, &a_sumsq, &b_sumsq);      \
            nk_dots_store_recomputed_##vendor##_(metric, arguments, factors, row, column, dot, a_sumsq, b_sumsq);      \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @copydoc nk_dots_store_tile_mxfp4_<vendor>_ */                                                                  \
    NUMKONG_DEVICE void nk_dots_store_tile_mxfp8e4m3_##vendor##_(                                                      \
        nk_dots_metric_t metric, nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,                   \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k],                  \
        nk_f32_t const norms[2][nk_dots_tile_simt_k]) {                                                                \
        unsigned const exact = nk_dots_store_tile_rebased_##vendor##_(                                                 \
            metric, band, arguments, first_row, first_column, factors, totals, bases, spreads, norms);                 \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp8e4m3_##vendor##_(                                     \
                arguments->a + row * arguments->a_stride, arguments->a_scales + row * arguments->a_scales_stride,      \
                arguments->b + column * arguments->b_stride,                                                           \
                arguments->b_scales + column * arguments->b_scales_stride, arguments->depth, &a_sumsq, &b_sumsq);      \
            nk_dots_store_recomputed_##vendor##_(metric, arguments, factors, row, column, dot, a_sumsq, b_sumsq);      \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @copydoc nk_dots_store_tile_mxfp4_<vendor>_ */                                                                  \
    NUMKONG_DEVICE void nk_dots_store_tile_mxfp8e5m2_##vendor##_(                                                      \
        nk_dots_metric_t metric, nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,                   \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k],                  \
        nk_f32_t const norms[2][nk_dots_tile_simt_k]) {                                                                \
        unsigned const exact = nk_dots_store_tile_rebased_##vendor##_(                                                 \
            metric, band, arguments, first_row, first_column, factors, totals, bases, spreads, norms);                 \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t const dot = nk_dots_recompute_mxfp8e5m2_##vendor##_(                                     \
                arguments->a + row * arguments->a_stride, arguments->a_scales + row * arguments->a_scales_stride,      \
                arguments->b + column * arguments->b_stride,                                                           \
                arguments->b_scales + column * arguments->b_scales_stride, arguments->depth, &a_sumsq, &b_sumsq);      \
            nk_dots_store_recomputed_##vendor##_(metric, arguments, factors, row, column, dot, a_sumsq, b_sumsq);      \
        }                                                                                                              \
    }                                                                                                                  \
    /* Writes this thread's wide dots of a cut mxfp4 piece into its @p slot through                                    \
     *  @c nk_dots_store_slot_rebased_simt_, then the exact dots over its blocks @p first_block to                     \
     *  @p end_block of the cells whose spreads leave the rebased window. */                                           \
    NUMKONG_DEVICE void nk_dots_store_slot_mxfp4_##vendor##_(                                                          \
        nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block, nk_dots_tile_arguments_t const *arguments,        \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k]) {                \
        nk_dot_wide_sum_t *partials = (nk_dot_wide_sum_t *)slot;                                                       \
        unsigned const exact = nk_dots_store_slot_rebased_simt_(slot, 1, arguments, first_row, first_column, totals,   \
                                                                bases, spreads);                                       \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t dot = nk_dots_recompute_mxfp4_##vendor##_(                                               \
                arguments->a + row * arguments->a_stride + first_block * 16,                                           \
                arguments->a_scales + row * arguments->a_scales_stride + first_block,                                  \
                arguments->b + column * arguments->b_stride + first_block * 16,                                        \
                arguments->b_scales + column * arguments->b_scales_stride + first_block,                               \
                (end_block - first_block) * 32, &a_sumsq, &b_sumsq);                                                   \
            nk_dots_apply_factors_##vendor##_(factors, &dot, &a_sumsq, &b_sumsq);                                      \
            partials[(row - first_row) * nk_dots_tile_simt_k + column - first_column] = dot;                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @copydoc nk_dots_store_slot_mxfp4_<vendor>_ */                                                                  \
    NUMKONG_DEVICE void nk_dots_store_slot_mxfp6e2m3_##vendor##_(                                                      \
        nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block, nk_dots_tile_arguments_t const *arguments,        \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k]) {                \
        nk_dot_wide_sum_t *partials = (nk_dot_wide_sum_t *)slot;                                                       \
        unsigned const exact = nk_dots_store_slot_rebased_simt_(slot, 1, arguments, first_row, first_column, totals,   \
                                                                bases, spreads);                                       \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t dot = nk_dots_recompute_mxfp6e2m3_##vendor##_(                                           \
                arguments->a + row * arguments->a_stride + first_block * 32,                                           \
                arguments->a_scales + row * arguments->a_scales_stride + first_block,                                  \
                arguments->b + column * arguments->b_stride + first_block * 32,                                        \
                arguments->b_scales + column * arguments->b_scales_stride + first_block,                               \
                (end_block - first_block) * 32, &a_sumsq, &b_sumsq);                                                   \
            nk_dots_apply_factors_##vendor##_(factors, &dot, &a_sumsq, &b_sumsq);                                      \
            partials[(row - first_row) * nk_dots_tile_simt_k + column - first_column] = dot;                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @copydoc nk_dots_store_slot_mxfp4_<vendor>_ */                                                                  \
    NUMKONG_DEVICE void nk_dots_store_slot_mxfp6e3m2_##vendor##_(                                                      \
        nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block, nk_dots_tile_arguments_t const *arguments,        \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k]) {                \
        nk_dot_wide_sum_t *partials = (nk_dot_wide_sum_t *)slot;                                                       \
        unsigned const exact = nk_dots_store_slot_rebased_simt_(slot, 1, arguments, first_row, first_column, totals,   \
                                                                bases, spreads);                                       \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t dot = nk_dots_recompute_mxfp6e3m2_##vendor##_(                                           \
                arguments->a + row * arguments->a_stride + first_block * 32,                                           \
                arguments->a_scales + row * arguments->a_scales_stride + first_block,                                  \
                arguments->b + column * arguments->b_stride + first_block * 32,                                        \
                arguments->b_scales + column * arguments->b_scales_stride + first_block,                               \
                (end_block - first_block) * 32, &a_sumsq, &b_sumsq);                                                   \
            nk_dots_apply_factors_##vendor##_(factors, &dot, &a_sumsq, &b_sumsq);                                      \
            partials[(row - first_row) * nk_dots_tile_simt_k + column - first_column] = dot;                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @copydoc nk_dots_store_slot_mxfp4_<vendor>_ */                                                                  \
    NUMKONG_DEVICE void nk_dots_store_slot_mxfp8e4m3_##vendor##_(                                                      \
        nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block, nk_dots_tile_arguments_t const *arguments,        \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k]) {                \
        nk_dot_wide_sum_t *partials = (nk_dot_wide_sum_t *)slot;                                                       \
        unsigned const exact = nk_dots_store_slot_rebased_simt_(slot, 1, arguments, first_row, first_column, totals,   \
                                                                bases, spreads);                                       \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t dot = nk_dots_recompute_mxfp8e4m3_##vendor##_(                                           \
                arguments->a + row * arguments->a_stride + first_block * 32,                                           \
                arguments->a_scales + row * arguments->a_scales_stride + first_block,                                  \
                arguments->b + column * arguments->b_stride + first_block * 32,                                        \
                arguments->b_scales + column * arguments->b_scales_stride + first_block,                               \
                (end_block - first_block) * 32, &a_sumsq, &b_sumsq);                                                   \
            nk_dots_apply_factors_##vendor##_(factors, &dot, &a_sumsq, &b_sumsq);                                      \
            partials[(row - first_row) * nk_dots_tile_simt_k + column - first_column] = dot;                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @copydoc nk_dots_store_slot_mxfp4_<vendor>_ */                                                                  \
    NUMKONG_DEVICE void nk_dots_store_slot_mxfp8e5m2_##vendor##_(                                                      \
        nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block, nk_dots_tile_arguments_t const *arguments,        \
        nk_size_t first_row, nk_size_t first_column, nk_dots_scaled_factors_simt_t const *factors,                     \
        nk_f32_t const totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],                                 \
        nk_i32_t const bases[2][nk_dots_tile_simt_k], nk_i32_t const spreads[2][nk_dots_tile_simt_k]) {                \
        nk_dot_wide_sum_t *partials = (nk_dot_wide_sum_t *)slot;                                                       \
        unsigned const exact = nk_dots_store_slot_rebased_simt_(slot, 1, arguments, first_row, first_column, totals,   \
                                                                bases, spreads);                                       \
        for (unsigned cell = 0; exact >> cell; ++cell) {                                                               \
            if (!(exact >> cell & 1u)) continue;                                                                       \
            nk_size_t row, column;                                                                                     \
            nk_dots_exact_cell_simt_(first_row, first_column, cell, &row, &column);                                    \
            nk_dot_wide_sum_t a_sumsq, b_sumsq;                                                                        \
            nk_dot_wide_sum_t dot = nk_dots_recompute_mxfp8e5m2_##vendor##_(                                           \
                arguments->a + row * arguments->a_stride + first_block * 32,                                           \
                arguments->a_scales + row * arguments->a_scales_stride + first_block,                                  \
                arguments->b + column * arguments->b_stride + first_block * 32,                                        \
                arguments->b_scales + column * arguments->b_scales_stride + first_block,                               \
                (end_block - first_block) * 32, &a_sumsq, &b_sumsq);                                                   \
            nk_dots_apply_factors_##vendor##_(factors, &dot, &a_sumsq, &b_sumsq);                                      \
            partials[(row - first_row) * nk_dots_tile_simt_k + column - first_column] = dot;                           \
        }                                                                                                              \
    }

#pragma endregion Block Scales

#pragma region Depth Slices

/** A run of a block's piece of one output tile: the tile's first row and column, the slabs the
 *  piece takes, the slabs this run walks, and whether it opens and closes the piece. */
typedef struct {
    nk_size_t first_row, first_column, first_slab, end_slab, walk_first, walk_end;
    int opens, closes;
} nk_dots_piece_t;

/** What a tile's main loop hands its store: the tile's first row and column, the running squared
 *  norms of its rows and columns, as F32 or as wrapping integers, the factor that turns the
 *  accumulators into the products, and the factor that turns the running norms into theirs.
 *  Block-scaled tiles keep their norms in shared memory, so theirs stay zero at factors of 1. */
typedef struct {
    nk_size_t first_row, first_column;
    nk_fui32_t row_norm, column_norm;
    nk_f32_t output_scale, norm_scale;
} nk_dots_tile_position_t;

/** The rows of tiles before row tile @p row_tile of a Gram matrix from row @p rows_begin on: each
 *  starts at the column tile holding its first row, so it holds the @p column_tiles less those. */
NUMKONG_DEVICE nk_size_t nk_dots_band_tiles_before_simt_(nk_size_t row_tile, nk_size_t rows_begin, nk_size_t tile_rows,
                                                         nk_size_t tile_columns, nk_size_t column_tiles) {
    // Sums floor((rows_begin + k · tile_rows) / tile_columns) over k below row_tile, Euclid-style.
    nk_size_t skipped = 0, count = row_tile, slope = tile_rows, offset = rows_begin, modulus = tile_columns;
    while (count) {
        skipped += count * (count - 1) / 2 * (slope / modulus) + count * (offset / modulus);
        slope %= modulus, offset %= modulus;
        nk_size_t const top = slope * count + offset;
        if (top < modulus) break;
        count = top / modulus, offset = top % modulus;
        nk_size_t const swapped = modulus;
        modulus = slope, slope = swapped;
    }
    return row_tile * column_tiles - skipped;
}

/** The first row and column of tile @p index of the tiles inside @p band , each @c tile_rows by
 *  @c tile_columns : down groups of @c group_rows row tiles, then right, or for a Gram matrix row
 *  by row, each row of tiles starting at the column tile holding its first row. */
NUMKONG_DEVICE void nk_dots_band_tile_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                            nk_size_t index, nk_dots_piece_t *piece) {
    nk_size_t const tile_rows = arguments->tile_rows, tile_columns = arguments->tile_columns;
    nk_size_t const rows_begin = arguments->rows_begin, column_tiles = arguments->column_tiles;
    if (!nk_dots_symmetric_simt_(band)) {
        nk_size_t const group_rows = arguments->group_rows, group_tiles = group_rows * column_tiles;
        nk_size_t const row_tiles = nk_size_divide_round_up_(arguments->rows_end - rows_begin, tile_rows);
        nk_size_t const group_first = index / group_tiles * group_rows, within = index % group_tiles;
        nk_size_t const rows = row_tiles - group_first < group_rows ? row_tiles - group_first : group_rows;
        piece->first_row = rows_begin + (group_first + within % rows) * tile_rows;
        piece->first_column = within / rows * tile_columns;
        return;
    }
    nk_size_t row_tile = 0;
    if (tile_rows == tile_columns) {
        nk_size_t const below = rows_begin / tile_rows, width = column_tiles - below;
        // Row r starts at r · width − r · (r − 1) / 2: a root estimates r, steps settle it.
        nk_size_t const doubled = 2 * width + 1;
        nk_f32_t const root = sqrtf((nk_f32_t)(doubled * doubled - 8 * index));
        row_tile = root < (nk_f32_t)doubled ? (nk_size_t)(((nk_f32_t)doubled - root) * 0.5f) : 0;
        while (row_tile && row_tile * width - row_tile * (row_tile - 1) / 2 > index) --row_tile;
        while ((row_tile + 1) * width - (row_tile + 1) * row_tile / 2 <= index) ++row_tile;
    }
    else {
        nk_size_t high = nk_size_divide_round_up_(arguments->rows_end - rows_begin, tile_rows);
        while (high - row_tile > 1) {
            nk_size_t const middle = (row_tile + high) / 2;
            if (nk_dots_band_tiles_before_simt_(middle, rows_begin, tile_rows, tile_columns, column_tiles) <= index)
                row_tile = middle;
            else high = middle;
        }
    }
    nk_size_t const row_start = nk_dots_band_tiles_before_simt_(row_tile, rows_begin, tile_rows, tile_columns,
                                                                column_tiles);
    piece->first_row = rows_begin + row_tile * tile_rows;
    piece->first_column = (piece->first_row / tile_columns + index - row_start) * tile_columns;
}

/** The runs of the spread piece over slabs @p first to @p end of the line, inside spread tile
 *  @p tile , setting @p piece to its run @p run when it has one. A piece starts at its first slab a
 *  whole number of shares into the tile, then wraps to its own start, so the pieces of the tiles
 *  sharing a row or column read each slab together. */
NUMKONG_DEVICE nk_size_t nk_dots_spread_piece_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_size_t tile, nk_size_t first, nk_size_t end, nk_size_t run,
                                                    nk_dots_piece_t *piece) {
    nk_size_t const spread_blocks = arguments->spread_blocks, depth_slabs = arguments->depth_slabs;
    nk_size_t const spread_slabs = (arguments->tiles - arguments->whole_tiles) * depth_slabs;
    nk_size_t const tile_first = tile * depth_slabs, share = spread_slabs / spread_blocks;
    nk_size_t const first_slab = first - tile_first, end_slab = end - tile_first;
    nk_size_t const rounded = nk_size_round_up_to_multiple_(first_slab, share);
    nk_size_t const turn_slab = rounded < end_slab ? rounded : first_slab, runs = turn_slab == first_slab ? 1 : 2;
    if (run >= runs) return runs;
    piece->first_slab = first_slab, piece->end_slab = end_slab;
    piece->walk_first = run ? first_slab : turn_slab, piece->walk_end = run ? turn_slab : end_slab;
    piece->opens = run == 0, piece->closes = run + 1 == runs;
    nk_dots_band_tile_simt_(band, arguments, arguments->whole_tiles + tile, piece);
    return runs;
}

/** The run block @p block of @p blocks takes at its step @p step over the launch's tiles, or zero
 *  past its last. Past the whole tiles, a grid stride apart, the rest lie on one line of slabs, cut
 *  into a share per spreading block, which reaches into at most two tiles: the later piece first,
 *  then the whole tiles, then the piece ending a tile. */
NUMKONG_DEVICE int nk_dots_piece_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                       nk_size_t block, nk_size_t blocks, nk_size_t step, nk_dots_piece_t *piece) {
    nk_size_t const depth_slabs = arguments->depth_slabs, spread_blocks = arguments->spread_blocks;
    nk_size_t const spread_slabs = (arguments->tiles - arguments->whole_tiles) * depth_slabs;
    nk_size_t const low = block < spread_blocks ? block * spread_slabs / spread_blocks : 0;
    nk_size_t const high = block < spread_blocks ? (block + 1) * spread_slabs / spread_blocks : 0;
    nk_size_t const last_tile = high > low ? (high - 1) / depth_slabs : 0, last_first = last_tile * depth_slabs;
    int const head = high > low && high - last_first != depth_slabs;
    nk_size_t index = step;
    if (head) {
        nk_size_t const runs = nk_dots_spread_piece_simt_(band, arguments, last_tile,
                                                          low > last_first ? low : last_first, high, index, piece);
        if (index < runs) return 1;
        index -= runs;
    }
    nk_size_t const whole_tile = block + index * blocks;
    if (whole_tile < arguments->whole_tiles) {
        piece->first_slab = 0, piece->end_slab = depth_slabs;
        piece->walk_first = 0, piece->walk_end = depth_slabs, piece->opens = 1, piece->closes = 1;
        nk_dots_band_tile_simt_(band, arguments, whole_tile, piece);
        return 1;
    }
    if (low >= high || (head && low >= last_first)) return 0;
    nk_size_t const tile = last_tile - head, tile_first = tile * depth_slabs;
    index -= arguments->whole_tiles / blocks;
    return index < nk_dots_spread_piece_simt_(band, arguments, tile, low > tile_first ? low : tile_first,
                                              tile_first + depth_slabs, index, piece);
}

/** The slot block @p block leaves its cut @p piece in, its second for the piece ending the tile,
 *  in slots of @p slot_bytes ; or NULL for a whole tile, which stores into C. */
NUMKONG_DEVICE nk_byte_t *nk_dots_piece_slot_simt_(nk_dots_tile_arguments_t const *arguments,
                                                   nk_dots_piece_t const *piece, nk_size_t block,
                                                   nk_size_t slot_bytes) {
    int const ends = piece->end_slab == arguments->depth_slabs;
    if (ends && !piece->first_slab) return NUMKONG_NULL;
    return arguments->slots + (2 * block + ends) * slot_bytes;
}

/** The output tiles of @p tile_rows by @p tile_columns that a launch over rows @p rows_begin to
 *  @p rows_end of @p column_count columns visits: all of them, or for a @p symmetric Gram matrix
 *  those reaching its upper triangle, as @c nk_dots_tile_origin_simt_ keeps them. */
NUMKONG_INLINE nk_status_t nk_dots_output_tiles_simt_(nk_size_t rows_begin, nk_size_t rows_end, nk_size_t column_count,
                                                      nk_size_t tile_rows, nk_size_t tile_columns, int symmetric,
                                                      nk_size_t *tiles) {
    *tiles = 0;
    if (rows_end <= rows_begin || !column_count) return nk_success_k;
    if (rows_end > NUMKONG_SIZE_MAX - (tile_rows - 1) || column_count > NUMKONG_SIZE_MAX - (tile_columns - 1))
        return nk_unexpected_dimensions_k;
    nk_size_t const row_tiles = nk_size_divide_round_up_(rows_end - rows_begin, tile_rows);
    nk_size_t const column_tiles = nk_size_divide_round_up_(column_count, tile_columns);
    if (!symmetric)
        return nk_size_mul_checked_(row_tiles, column_tiles, tiles) ? nk_success_k : nk_unexpected_dimensions_k;
    for (nk_size_t row_tile = 0; row_tile != row_tiles; ++row_tile) {
        nk_size_t const below = (rows_begin + row_tile * tile_rows) / tile_columns;
        *tiles += below < column_tiles ? column_tiles - below : 0;
    }
    return nk_success_k;
}

/** The band of a @c packed launch, every column of every row. */
NUMKONG_INLINE nk_diagonal_band_t nk_diagonal_band_packed_simt_(void) {
    nk_diagonal_band_t const band = {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX};
    return band;
}

/** The band of a @c symmetric launch, the upper triangle with its diagonal. */
NUMKONG_INLINE nk_diagonal_band_t nk_diagonal_band_symmetric_simt_(void) {
    nk_diagonal_band_t const band = {0, NUMKONG_SIZE_MAX};
    return band;
}

/** Whether a launch may split its depth: its tiles walk slabs of @p slab_bytes, its outputs take
 *  @p result_bytes of 32 bits, and a @p metric's norms are plain 32-bit sums, which those of a
 *  dtype of @p block_size, wide sums over the whole depth, are not. */
NUMKONG_INLINE int nk_dots_splits_simt_(nk_dots_metric_t metric, nk_size_t block_size, nk_size_t slab_bytes,
                                        nk_size_t result_bytes) {
    return slab_bytes && result_bytes == sizeof(nk_f32_t) && (metric == nk_dots_metric_dot_k || !block_size);
}

/** The bytes of a slot for a cut piece of a tile of @p tile_rows by @p tile_columns : its partial
 *  sums of @p partial_bytes each, in rows of the tile, then its partial norms of the rows and of
 *  the columns, 32 bits each. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_slot_bytes_simt_(nk_size_t tile_rows, nk_size_t tile_columns,
                                                     nk_size_t partial_bytes) {
    return tile_rows * tile_columns * partial_bytes + (tile_rows + tile_columns) * sizeof(nk_u32_t);
}

/** The grid of a launch of @p tiles tiles of @p tile_rows by @p tile_columns and @p depth_slabs
 *  deep, at most the @p resident blocks, which walks @p whole_tiles whole, a whole number of grid
 *  strides, then spreads the rest over its first @p spread_blocks blocks, as
 *  @c nk_dots_piece_simt_ does. A piece must move at least as many operand bytes, a slab of
 *  @p slab_bytes per row and column of its tile, as its partial sums of @p partial_bytes cost to
 *  write and fold back. So the grid spreads the rest over as many blocks as that leaves room for,
 *  every resident block at most, and walks them whole when each spread tile would get fewer than
 *  two pieces from it. */
NUMKONG_INLINE nk_size_t nk_dots_spread_simt_(nk_size_t tiles, nk_size_t depth_slabs, nk_size_t resident,
                                              nk_size_t tile_rows, nk_size_t tile_columns, nk_size_t slab_bytes,
                                              nk_size_t partial_bytes, nk_size_t *whole_tiles,
                                              nk_size_t *spread_blocks) {
    *whole_tiles = tiles, *spread_blocks = 0;
    if (!slab_bytes || !resident) return tiles < resident ? tiles : resident;
    nk_size_t const share_slabs_min = nk_size_divide_round_up_(2 * tile_rows * tile_columns * partial_bytes,
                                                               slab_bytes * (tile_rows + tile_columns));
    nk_size_t const whole = tiles / resident * resident, spread_tiles = tiles - whole;
    nk_size_t const cuts = depth_slabs / share_slabs_min;
    nk_size_t const spreading = spread_tiles * cuts < resident ? spread_tiles * cuts : resident;
    if (!spread_tiles || spreading < 2 * spread_tiles) return tiles < resident ? tiles : resident;
    *whole_tiles = whole, *spread_blocks = spreading;
    return whole ? resident : spreading;
}

/** The bytes of one partial output of a dtype of @p block_size, or zero: block-scaled dtypes keep
 *  wide sums, whose slices may cancel past F32's range, and others 32 bits. */
NUMKONG_INLINE nk_size_t nk_dots_partial_bytes_simt_(nk_size_t block_size) {
    return block_size ? sizeof(nk_dot_wide_sum_t) : sizeof(nk_f32_t);
}

/** The outputs @p index of a join of the launch of @p arguments walks at once, 16 bytes of partials
 *  of @p partial_bytes each: the @p row and first @p column , the @p lanes of them before the last
 *  column, the columns @p column_begin to @p column_end inside @p band , and the parts
 *  @p first_part to @p last_part holding their partials, the blocks whose pieces cut the tile,
 *  whose slot holds the first output at @p cell . Returns whether the row exists. */
NUMKONG_DEVICE int nk_dots_join_unit_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                           nk_size_t partial_bytes, nk_size_t index, nk_size_t *row, nk_size_t *column,
                                           unsigned *lanes, nk_size_t *cell, nk_size_t *column_begin,
                                           nk_size_t *column_end, nk_size_t *first_part, nk_size_t *last_part) {
    nk_size_t const depth_slabs = arguments->depth_slabs, spread_blocks = arguments->spread_blocks;
    unsigned const cells = (unsigned)(16 / partial_bytes);
    // Cut tiles number fewer than the blocks, so their outputs count in 32 bits.
    nk_u32_t const tile_columns = (nk_u32_t)arguments->tile_columns;
    nk_u32_t const units = (nk_u32_t)(arguments->tile_rows * tile_columns / cells), tile = (nk_u32_t)index / units;
    nk_u32_t const quad_cell = (nk_u32_t)index % units * cells;
    nk_size_t const spread_slabs = (arguments->tiles - arguments->whole_tiles) * depth_slabs;
    nk_size_t const tile_first = tile * depth_slabs;
    nk_dots_piece_t piece;
    nk_dots_band_tile_simt_(band, arguments, arguments->whole_tiles + tile, &piece);
    *cell = quad_cell, *row = piece.first_row + quad_cell / tile_columns;
    *column = piece.first_column + quad_cell % tile_columns;
    *first_part = ((tile_first + 1) * spread_blocks - 1) / spread_slabs;
    *last_part = ((tile_first + depth_slabs) * spread_blocks - 1) / spread_slabs;
    if (*row >= arguments->rows_end || *column >= arguments->column_count) return 0;
    *lanes = arguments->column_count - *column < cells ? (unsigned)(arguments->column_count - *column) : cells;
    nk_diagonal_band_row_range_simt_(band, (nk_i64_t)*row, arguments->column_count, column_begin, column_end);
    return 1;
}

/** The groups of outputs, 16 bytes of partials of @p partial_bytes each, a join of the launch of
 *  @p arguments walks with a stride of its grid: of the cut tiles. */
NUMKONG_DEVICE nk_size_t nk_dots_join_units_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t partial_bytes) {
    nk_size_t const cells = 16 / partial_bytes;
    return (arguments->tiles - arguments->whole_tiles) * arguments->tile_rows * arguments->tile_columns / cells;
}

/** Where part @p part of the parts up to @p last_part keeps the partial outputs of @p partial_bytes
 *  from @p cell on: the slot @c nk_dots_piece_slot_simt_ picked for a block's piece, only the last
 *  of which ends the tile. */
NUMKONG_DEVICE nk_byte_t const *nk_dots_join_partials_simt_(nk_dots_tile_arguments_t const *arguments,
                                                            nk_size_t partial_bytes, nk_size_t part,
                                                            nk_size_t last_part, nk_size_t cell) {
    nk_size_t const slot = 2 * part + (part == last_part);
    return arguments->slots +
           slot * nk_dots_slot_bytes_simt_(arguments->tile_rows, arguments->tile_columns, partial_bytes) +
           cell * partial_bytes;
}

/** Part @p part 's partial squared norm of the row, or for @p which 1 of the column, which sits at
 *  @p place in a cut tile, as @c nk_dots_join_partials_simt_ finds its sums. */
NUMKONG_DEVICE nk_fui32_t nk_dots_join_norm_simt_(nk_dots_tile_arguments_t const *arguments, nk_size_t part,
                                                  nk_size_t last_part, unsigned which, nk_size_t place) {
    nk_size_t const tile_rows = arguments->tile_rows;
    nk_fui32_t const *norms = (nk_fui32_t const *)nk_dots_join_partials_simt_(
        arguments, sizeof(nk_u32_t), part, last_part, tile_rows * arguments->tile_columns);
    return norms[which * tile_rows + place];
}

/** Loads the four 32-bit partials at @p partials , 16-byte aligned, as one access. */
NUMKONG_DEVICE void nk_dots_join_load_simt_(nk_byte_t const *partials, nk_fui32_t words[4]) {
    uint4 const loaded = *(uint4 const *)partials;
    words[0].u = loaded.x, words[1].u = loaded.y, words[2].u = loaded.z, words[3].u = loaded.w;
}

/** Stores the first @p lanes of the four 32-bit @p sums into row @p results from @p column on,
 *  those inside @p column_begin to @p column_end , as one access when all four are and align. */
NUMKONG_DEVICE void nk_dots_join_store_simt_(nk_byte_t *results, nk_size_t column, unsigned lanes,
                                             nk_size_t column_begin, nk_size_t column_end, nk_fui32_t const sums[4]) {
    nk_u32_t *words = (nk_u32_t *)results + column;
    if (lanes == 4 && column >= column_begin && column + 4 <= column_end && !((nk_size_t)words & 15)) {
        *(uint4 *)words = make_uint4(sums[0].u, sums[1].u, sums[2].u, sums[3].u);
        return;
    }
    // Unrolled with constant lanes, so the sums stay in registers.
    for (unsigned lane = 0; lane != 4; ++lane)
        if (lane < lanes && column + lane >= column_begin && column + lane < column_end) words[lane] = sums[lane].u;
}

/** Adds the 32-bit @p partial to @p total : as F32 when @p real , else wrapping. */
NUMKONG_DEVICE void nk_dots_join_add_simt_(nk_fui32_t *total, nk_fui32_t partial, int real) {
    if (real) total->f += partial.f;
    else total->u += partial.u;
}

/** The @p metric of a summed @p dot and squared norms stored as @p norm says. */
NUMKONG_DEVICE nk_f32_t nk_dots_join_finalize_simt_(nk_dots_metric_t metric, nk_dots_norm_t norm, nk_fui32_t dot,
                                                    nk_fui32_t row_norm, nk_fui32_t column_norm) {
    if (norm != nk_dots_norm_f32_k) return nk_dots_integer_metric_simt_(metric, norm, dot.u, row_norm.u, column_norm.u);
    if (metric == nk_dots_metric_angular_k) return nk_f32_angular_simt_(dot.f, row_norm.f, column_norm.f);
    return nk_f32_euclidean_simt_(dot.f, row_norm.f, column_norm.f);
}

/** Adds part after part the partial outputs inside @p band that a launch of @p arguments left in
 *  its workspace, into its F32 output, so every run adds the same terms in the same order. */
NUMKONG_DEVICE void nk_dots_join_f32_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments) {
    nk_size_t const outputs = nk_dots_join_units_simt_(arguments, sizeof(nk_u32_t));
    for (nk_size_t index = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; index < outputs;
         index += gridDim.x * (nk_size_t)blockDim.x) {
        nk_size_t row, column, cell, column_begin, column_end, first_part, last_part;
        unsigned lanes;
        if (!nk_dots_join_unit_simt_(band, arguments, sizeof(nk_u32_t), index, &row, &column, &lanes, &cell,
                                     &column_begin, &column_end, &first_part, &last_part))
            continue;
        nk_fui32_t sums[4];
        sums[0].u = 0, sums[1].u = 0, sums[2].u = 0, sums[3].u = 0;
        for (nk_size_t part = first_part; part <= last_part; ++part) {
            nk_fui32_t words[4];
            // Rows of partials stay padded to 16 bytes, so all four read even past the last column.
            nk_dots_join_load_simt_(nk_dots_join_partials_simt_(arguments, sizeof(nk_f32_t), part, last_part, cell),
                                    words);
            for (unsigned lane = 0; lane != 4; ++lane) sums[lane].f += words[lane].f;
        }
        nk_dots_join_store_simt_((nk_byte_t *)arguments->c + row * arguments->c_stride, column, lanes, column_begin,
                                 column_end, sums);
    }
}

/** Adds the partial outputs as @c nk_dots_join_f32_simt_ does, into an I32 or U32 output, wrapping
 *  as their tiles do. */
NUMKONG_DEVICE void nk_dots_join_u32_simt_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments) {
    nk_size_t const outputs = nk_dots_join_units_simt_(arguments, sizeof(nk_u32_t));
    for (nk_size_t index = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; index < outputs;
         index += gridDim.x * (nk_size_t)blockDim.x) {
        nk_size_t row, column, cell, column_begin, column_end, first_part, last_part;
        unsigned lanes;
        if (!nk_dots_join_unit_simt_(band, arguments, sizeof(nk_u32_t), index, &row, &column, &lanes, &cell,
                                     &column_begin, &column_end, &first_part, &last_part))
            continue;
        nk_fui32_t sums[4];
        sums[0].u = 0, sums[1].u = 0, sums[2].u = 0, sums[3].u = 0;
        for (nk_size_t part = first_part; part <= last_part; ++part) {
            nk_fui32_t words[4];
            // Rows of partials stay padded to 16 bytes, so all four read even past the last column.
            nk_dots_join_load_simt_(nk_dots_join_partials_simt_(arguments, sizeof(nk_u32_t), part, last_part, cell),
                                    words);
            for (unsigned lane = 0; lane != 4; ++lane) sums[lane].u += words[lane].u;
        }
        nk_dots_join_store_simt_((nk_byte_t *)arguments->c + row * arguments->c_stride, column, lanes, column_begin,
                                 column_end, sums);
    }
}

#pragma endregion Depth Slices

/** A sum of products over two to the power of @c exponent, the largest exponent added so far. */
typedef struct {
    nk_f32_t value;
    nk_i32_t exponent;
} nk_dots_rebased_sum_t;

/** Adds @p value times two to the power of @p exponent to @p sum, rebasing both to the larger
 *  exponent. A power under F32's smallest stays there, which leaves a product of two mantissas
 *  under 2⁻¹²³ of the larger power and keeps an infinity from meeting a zero. */
NUMKONG_DEVICE void nk_dots_rebased_add_simt_(nk_dots_rebased_sum_t *sum, nk_f32_t value, nk_i32_t exponent) {
    nk_i32_t const base = sum->exponent > exponent ? sum->exponent : exponent;
    nk_i32_t const sum_shift = sum->exponent - base, value_shift = exponent - base;
    nk_f32_t const sum_power = __uint_as_float((nk_u32_t)(sum_shift < -126 ? 1 : sum_shift + 127) << 23);
    nk_f32_t const value_power = __uint_as_float((nk_u32_t)(value_shift < -126 ? 1 : value_shift + 127) << 23);
    sum->value = fmaf(value, value_power, sum->value * sum_power), sum->exponent = base;
}

#pragma region Gradients

/** The arguments of one gradients launch: C's gradient, A and B's gradient, at any byte strides. */
typedef struct {
    nk_byte_t const *c_gradient, *a;
    nk_byte_t *b_gradient;
    nk_size_t rows, columns, depth;
    nk_size_t c_gradient_stride, a_stride, b_gradient_stride;
} nk_dots_gradients_arguments_t;

/** One slab of rows of both inputs over a tile, widened to F32, in shared memory. */
typedef struct {
    __align__(16) nk_f32_t c_gradient[nk_dots_slab_simt_k][nk_dots_tile_simt_k];
    __align__(16) nk_f32_t a[nk_dots_slab_simt_k][nk_dots_tile_simt_k];
} nk_dots_gradients_slab_t;

/** The F32 at @p source , at any byte. */
NUMKONG_DEVICE nk_f32_t nk_dots_gradients_load_f32_simt_(nk_byte_t const *source) {
    return __uint_as_float(nk_dots_pack_word_simt_(source, sizeof(nk_f32_t), ((nk_size_t)source & 3) == 0));
}

/** The BF16 at @p source , at any byte, widened to F32. */
NUMKONG_DEVICE nk_f32_t nk_dots_gradients_load_bf16_simt_(nk_byte_t const *source) {
    unsigned short const *const word = (unsigned short const *)source;
    unsigned short const code = ((nk_size_t)source & 1) == 0 ? *word
                                                             : (unsigned short)nk_dots_pack_word_simt_(source, 2, 0);
    nk_f32_t value;
    nk_bf16_to_f32_simt_((nk_bf16_t const *)&code, &value);
    return value;
}

/** The F16 at @p source , at any byte, widened to F32. */
NUMKONG_DEVICE nk_f32_t nk_dots_gradients_load_f16_simt_(nk_byte_t const *source) {
    unsigned short const *const word = (unsigned short const *)source;
    unsigned short const code = ((nk_size_t)source & 1) == 0 ? *word
                                                             : (unsigned short)nk_dots_pack_word_simt_(source, 2, 0);
    nk_f32_t value;
    nk_f16_to_f32_simt_((nk_f16_t const *)&code, &value);
    return value;
}

/** Stores @p value at @p target , at any byte. */
NUMKONG_DEVICE void nk_dots_gradients_store_f32_simt_(nk_byte_t *target, nk_f32_t value) {
    nk_u32_t const bits = __float_as_uint(value);
    nk_u32_t *const word = (nk_u32_t *)target;
    if (((nk_size_t)target & 3) == 0) *word = bits;
    else
        for (unsigned byte = 0; byte != 4; ++byte) target[byte] = (nk_byte_t)(bits >> (8 * byte));
}

/** Stages the @p rows rows of C's gradient from @p first_row on, over the tile's columns from
 *  @p first_column on, with zeros past the last one. */
NUMKONG_DEVICE void nk_dots_gradients_stage_f32_simt_(nk_dots_gradients_arguments_t const *arguments,
                                                      nk_size_t first_row, unsigned rows, nk_size_t first_column,
                                                      nk_dots_gradients_slab_t *slab) {
    for (unsigned index = threadIdx.x; index < rows * nk_dots_tile_simt_k; index += blockDim.x) {
        unsigned const row = index / nk_dots_tile_simt_k, offset = index % nk_dots_tile_simt_k;
        nk_size_t const column = first_column + offset;
        nk_byte_t const *const source = arguments->c_gradient + (first_row + row) * arguments->c_gradient_stride;
        slab->c_gradient[row][offset] = column < arguments->columns
                                            ? nk_dots_gradients_load_f32_simt_(source + column * sizeof(nk_f32_t))
                                            : 0;
    }
}

/** Stages the BF16 A as @c nk_dots_gradients_stage_f32_simt_ stages C's gradient. */
NUMKONG_DEVICE void nk_dots_gradients_stage_bf16_simt_(nk_dots_gradients_arguments_t const *arguments,
                                                       nk_size_t first_row, unsigned rows, nk_size_t first_depth,
                                                       nk_dots_gradients_slab_t *slab) {
    for (unsigned index = threadIdx.x; index < rows * nk_dots_tile_simt_k; index += blockDim.x) {
        unsigned const row = index / nk_dots_tile_simt_k, offset = index % nk_dots_tile_simt_k;
        nk_size_t const depth = first_depth + offset;
        nk_byte_t const *const source = arguments->a + (first_row + row) * arguments->a_stride;
        slab->a[row][offset] = depth < arguments->depth
                                   ? nk_dots_gradients_load_bf16_simt_(source + depth * sizeof(nk_bf16_t))
                                   : 0;
    }
}

/** Stages the F16 A as @c nk_dots_gradients_stage_f32_simt_ stages C's gradient. */
NUMKONG_DEVICE void nk_dots_gradients_stage_f16_simt_(nk_dots_gradients_arguments_t const *arguments,
                                                      nk_size_t first_row, unsigned rows, nk_size_t first_depth,
                                                      nk_dots_gradients_slab_t *slab) {
    for (unsigned index = threadIdx.x; index < rows * nk_dots_tile_simt_k; index += blockDim.x) {
        unsigned const row = index / nk_dots_tile_simt_k, offset = index % nk_dots_tile_simt_k;
        nk_size_t const depth = first_depth + offset;
        nk_byte_t const *const source = arguments->a + (first_row + row) * arguments->a_stride;
        slab->a[row][offset] = depth < arguments->depth
                                   ? nk_dots_gradients_load_f16_simt_(source + depth * sizeof(nk_f16_t))
                                   : 0;
    }
}

/** Adds the products of @p rows staged rows, in order, to this thread's 4 × 4 @p sums . */
NUMKONG_DEVICE void nk_dots_gradients_update_simt_(nk_dots_gradients_slab_t const *slab, unsigned rows,
                                                   nk_f32_t sums[16]) {
    unsigned const column = threadIdx.x / 16 * 4, depth = threadIdx.x % 16 * 4;
    for (unsigned row = 0; row != rows; ++row) {
        nk_f32_t const *const c = slab->c_gradient[row] + column, *const a = slab->a[row] + depth;
#pragma unroll 16
        for (unsigned index = 0; index != 16; ++index) sums[index] = fmaf(c[index / 4], a[index % 4], sums[index]);
    }
}

/** Adds the product of @p c and @p a to @p sum under both exponents. A zero rebases nothing. */
NUMKONG_DEVICE void nk_dots_gradients_rebased_add_simt_(nk_dots_rebased_sum_t *sum, nk_f32_t c, nk_f32_t a) {
    nk_i32_t c_exponent, a_exponent;
    nk_f32_t const c_mantissa = nk_f32_split_simt_(c, &c_exponent), a_mantissa = nk_f32_split_simt_(a, &a_exponent);
    nk_f32_t const product = c_mantissa * a_mantissa;
    if (product != 0) nk_dots_rebased_add_simt_(sum, product, c_exponent + a_exponent);
}

/** The F32 of @p sum , rounded once, a finite one saturating at F32's largest value. */
NUMKONG_DEVICE nk_f32_t nk_dots_gradients_rebased_f32_simt_(nk_dots_rebased_sum_t const *sum) {
    nk_f32_t const result = nk_f32_scale_simt_(sum->value, sum->exponent);
    return isinf(result) && isfinite(sum->value) ? copysignf(3.40282347e+38f, result) : result;
}

/** Sums again, with an exponent of its own so nothing leaves F32's range on the way, each of this
 *  thread's @p sums over a BF16 A that is not finite. */
NUMKONG_DEVICE void nk_dots_gradients_rebase_bf16_simt_(nk_dots_gradients_arguments_t const *arguments,
                                                        nk_size_t first_column, nk_size_t first_depth,
                                                        nk_f32_t sums[16]) {
    for (unsigned index = 0; index != 16; ++index) {
        if (isfinite(sums[index])) continue;
        nk_byte_t const *const c = arguments->c_gradient +
                                   (first_column + threadIdx.x / 16 * 4 + index / 4) * sizeof(nk_f32_t);
        nk_byte_t const *const a = arguments->a + (first_depth + threadIdx.x % 16 * 4 + index % 4) * sizeof(nk_bf16_t);
        nk_dots_rebased_sum_t sum = {0, 2 * -126};
        for (nk_size_t row = 0; row != arguments->rows; ++row)
            nk_dots_gradients_rebased_add_simt_(
                &sum, nk_dots_gradients_load_f32_simt_(c + row * arguments->c_gradient_stride),
                nk_dots_gradients_load_bf16_simt_(a + row * arguments->a_stride));
        sums[index] = nk_dots_gradients_rebased_f32_simt_(&sum);
    }
}

/** Sums again, with an exponent of its own so nothing leaves F32's range on the way, each of this
 *  thread's @p sums over an F16 A that is not finite. */
NUMKONG_DEVICE void nk_dots_gradients_rebase_f16_simt_(nk_dots_gradients_arguments_t const *arguments,
                                                       nk_size_t first_column, nk_size_t first_depth,
                                                       nk_f32_t sums[16]) {
    for (unsigned index = 0; index != 16; ++index) {
        if (isfinite(sums[index])) continue;
        nk_byte_t const *const c = arguments->c_gradient +
                                   (first_column + threadIdx.x / 16 * 4 + index / 4) * sizeof(nk_f32_t);
        nk_byte_t const *const a = arguments->a + (first_depth + threadIdx.x % 16 * 4 + index % 4) * sizeof(nk_f16_t);
        nk_dots_rebased_sum_t sum = {0, 2 * -126};
        for (nk_size_t row = 0; row != arguments->rows; ++row)
            nk_dots_gradients_rebased_add_simt_(
                &sum, nk_dots_gradients_load_f32_simt_(c + row * arguments->c_gradient_stride),
                nk_dots_gradients_load_f16_simt_(a + row * arguments->a_stride));
        sums[index] = nk_dots_gradients_rebased_f32_simt_(&sum);
    }
}

/** Stores this thread's 4 × 4 @p sums of the tile at @p first_column and @p first_depth . */
NUMKONG_DEVICE void nk_dots_gradients_store_simt_(nk_dots_gradients_arguments_t const *arguments,
                                                  nk_size_t first_column, nk_size_t first_depth,
                                                  nk_f32_t const sums[16]) {
    for (unsigned index = 0; index != 16; ++index) {
        nk_size_t const column = first_column + threadIdx.x / 16 * 4 + index / 4;
        nk_size_t const depth = first_depth + threadIdx.x % 16 * 4 + index % 4;
        if (column >= arguments->columns || depth >= arguments->depth) continue;
        nk_dots_gradients_store_f32_simt_(
            arguments->b_gradient + column * arguments->b_gradient_stride + depth * sizeof(nk_f32_t), sums[index]);
    }
}

/** The F32 gradient of B, dCᵀ × A for a BF16 A, as @c nk_dots_packed_gradients_bf16_best defines
 *  it. Each block sums every row into one square tile of outputs, 4 × 4 of them for each of its 256
 *  threads, from slabs of both inputs staged in shared memory, so each output adds its rows in
 *  order on every grid. */
NUMKONG_DEVICE void nk_dots_packed_gradients_bf16_simt_(nk_dots_gradients_arguments_t const *arguments) {
    __shared__ nk_dots_gradients_slab_t slab;
    nk_size_t const rows = arguments->rows;
    nk_size_t const column_tiles = nk_size_divide_round_up_(arguments->columns, nk_dots_tile_simt_k);
    nk_size_t const tiles = column_tiles * nk_size_divide_round_up_(arguments->depth, nk_dots_tile_simt_k);
    for (nk_size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        nk_size_t const first_column = tile % column_tiles * nk_dots_tile_simt_k;
        nk_size_t const first_depth = tile / column_tiles * nk_dots_tile_simt_k;
        nk_f32_t sums[16] = {0};
        for (nk_size_t row = 0; row < rows; row += nk_dots_slab_simt_k) {
            unsigned const slab_rows = rows - row < nk_dots_slab_simt_k ? (unsigned)(rows - row) : nk_dots_slab_simt_k;
            nk_dots_gradients_stage_f32_simt_(arguments, row, slab_rows, first_column, &slab);
            nk_dots_gradients_stage_bf16_simt_(arguments, row, slab_rows, first_depth, &slab);
            __syncthreads();
            nk_dots_gradients_update_simt_(&slab, slab_rows, sums);
            __syncthreads();
        }
        nk_dots_gradients_rebase_bf16_simt_(arguments, first_column, first_depth, sums);
        nk_dots_gradients_store_simt_(arguments, first_column, first_depth, sums);
    }
}

/** The gradient @c nk_dots_packed_gradients_bf16_simt_ sums, for an F16 A. */
NUMKONG_DEVICE void nk_dots_packed_gradients_f16_simt_(nk_dots_gradients_arguments_t const *arguments) {
    __shared__ nk_dots_gradients_slab_t slab;
    nk_size_t const rows = arguments->rows;
    nk_size_t const column_tiles = nk_size_divide_round_up_(arguments->columns, nk_dots_tile_simt_k);
    nk_size_t const tiles = column_tiles * nk_size_divide_round_up_(arguments->depth, nk_dots_tile_simt_k);
    for (nk_size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        nk_size_t const first_column = tile % column_tiles * nk_dots_tile_simt_k;
        nk_size_t const first_depth = tile / column_tiles * nk_dots_tile_simt_k;
        nk_f32_t sums[16] = {0};
        for (nk_size_t row = 0; row < rows; row += nk_dots_slab_simt_k) {
            unsigned const slab_rows = rows - row < nk_dots_slab_simt_k ? (unsigned)(rows - row) : nk_dots_slab_simt_k;
            nk_dots_gradients_stage_f32_simt_(arguments, row, slab_rows, first_column, &slab);
            nk_dots_gradients_stage_f16_simt_(arguments, row, slab_rows, first_depth, &slab);
            __syncthreads();
            nk_dots_gradients_update_simt_(&slab, slab_rows, sums);
            __syncthreads();
        }
        nk_dots_gradients_rebase_f16_simt_(arguments, first_column, first_depth, sums);
        nk_dots_gradients_store_simt_(arguments, first_column, first_depth, sums);
    }
}

#pragma endregion Gradients

/*  Every tile, baseline or tensor, takes the metric, the band and the launch arguments, so one
 *  generator serves them all. */
#pragma region Entry Macros

/** The bytes of the two slots a spreading block leaves its partials in. */
NUMKONG_INLINE nk_size_t nk_dots_slots_bytes_simt_(nk_size_t block_size, nk_dots_tile_arguments_t const *arguments) {
    return 2 * nk_dots_slot_bytes_simt_(arguments->tile_rows, arguments->tile_columns,
                                        nk_dots_partial_bytes_simt_(block_size));
}

/** Points the pieces of a scheduled launch at the @p workspace , or walks every tile whole in one
 *  too small for two slots per spreading block. */
NUMKONG_INLINE nk_status_t nk_dots_slots_simt_(nk_size_t block_size, void *workspace, nk_size_t workspace_bytes,
                                               nk_dots_tile_arguments_t *arguments, nk_size_t *blocks) {
    if (workspace_bytes < arguments->spread_blocks * nk_dots_slots_bytes_simt_(block_size, arguments)) {
        arguments->whole_tiles = arguments->tiles, arguments->spread_blocks = 0;
        *blocks = nk_min_of_two(*blocks, arguments->tiles);
    }
    if (arguments->spread_blocks && ((nk_size_t)workspace & 15)) return nk_misaligned_k;
    arguments->slots = arguments->spread_blocks ? (nk_byte_t *)workspace : NUMKONG_NULL;
    return nk_success_k;
}

/** The blocks that join the pieces of a launch, a thread per 16 bytes of partials, up to a grid of
 *  1024. */
NUMKONG_INLINE nk_size_t nk_dots_join_blocks_simt_(nk_size_t block_size, nk_dots_tile_arguments_t const *arguments) {
    nk_size_t const cells = 16 / nk_dots_partial_bytes_simt_(block_size);
    nk_size_t const units = (arguments->tiles - arguments->whole_tiles) * arguments->tile_rows *
                            arguments->tile_columns / cells;
    return nk_min_of_two(nk_size_divide_round_up_(units, nk_dots_threads_simt_k), 1024);
}

/** The arguments of a launch over the rows of @p a , all but its schedule: B's rows of
 *  @p row_bytes , scales and norms from its pack, or when @p symmetric A again and no norms. */
NUMKONG_INLINE nk_dots_tile_arguments_t nk_dots_tile_arguments_simt_(nk_size_t block_size, int symmetric,
                                                                     nk_dots_operand_t a, void const *b_packed,
                                                                     nk_size_t row_bytes, void *c, nk_size_t rows_begin,
                                                                     nk_size_t rows_end, nk_size_t column_count,
                                                                     nk_size_t depth, nk_size_t depth_bytes,
                                                                     nk_size_t a_stride, nk_size_t c_stride) {
    nk_dots_tile_arguments_t arguments = {0};
    arguments.a = (nk_byte_t const *)a.elements, arguments.a_stride = a_stride, arguments.a_scales = a.scales;
    arguments.a_scales_stride = a.scales_stride, arguments.a_tensor_scale = a.tensor_scale;
    arguments.b = arguments.a, arguments.b_stride = a_stride, arguments.b_scales = a.scales;
    arguments.b_scales_stride = a.scales_stride, arguments.b_tensor_scale = a.tensor_scale;
    arguments.c = c, arguments.c_stride = c_stride, arguments.rows_begin = rows_begin, arguments.rows_end = rows_end;
    arguments.column_count = column_count, arguments.depth = depth, arguments.group_rows = 1;
    arguments.depth_bytes = depth_bytes;
    if (symmetric) return arguments;
    nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;
    arguments.b = (nk_byte_t const *)(header + 1), arguments.b_stride = row_bytes;
    arguments.b_scales_stride = block_size ? nk_size_round_up_to_multiple_(depth / block_size, 16) : 0;
    arguments.b_scales = arguments.b_scales_stride ? arguments.b + column_count * row_bytes : NUMKONG_NULL;
    arguments.b_norms = arguments.b + column_count * (row_bytes + arguments.b_scales_stride);
    arguments.b_tensor_scale = &header->tensor_scale;
    return arguments;
}

/** Whether a launch keeps the contract: depths of whole blocks with scales unless empty, codes in
 *  16-byte rows, and outputs of @p result_bytes aligned. Scales may sit at any byte. */
NUMKONG_INLINE nk_status_t nk_dots_contract_simt_(nk_size_t block_size, nk_dots_tile_arguments_t const *arguments,
                                                  nk_size_t result_bytes) {
    nk_size_t const depth = arguments->depth;
    if (block_size && (depth % block_size || (depth && (!arguments->a_scales || !arguments->b_scales))))
        return nk_unexpected_dimensions_k;
    if (((nk_size_t)arguments->a | arguments->a_stride | (nk_size_t)arguments->b | arguments->b_stride) & 15 ||
        ((nk_size_t)arguments->c | arguments->c_stride) & (result_bytes - 1))
        return nk_misaligned_k;
    return nk_success_k;
}

/**
 *  @brief Generates the public functions of one metric, each with its kernel: C = A × Bᵀ, or its
 *      angular or euclidean distances, over a packed B, the Gram matrix C = A × Aᵀ, or its
 *      distances, over rows [rows_begin, rows_end), and their workspaces.
 *  @param[in] metric @c dot, @c angular or @c euclidean, naming both the entries and the epilogue.
 *  @param[in] packed_tile,symmetric_tile Take the metric, the band and the launch arguments.
 *  @param[in] join_kernel Adds the partial sums of tiles split along the depth, or is null where
 *      @c nk_dots_splits_simt_ never splits them.
 *  @param[in] shape Names the launch constants @c nk_dots_threads_<shape>_k and
 *      @c nk_dots_shared_bytes_<shape>_k .
 *  @param[in] tile_columns,slab_bytes The side of a tile, and the depth bytes its pieces cut at.
 *  @param[in] vendor Names @c nk_dots_workspace_<vendor>_ and @c nk_dots_launch_<vendor>_ .
 *  @sa nk_define_dots_entries_ for the host original.
 *
 *  The kernels' blocks stride the grid over the tiles, skipping those wholly below the diagonal of
 *  a Gram matrix.
 */
#define nk_define_dots_entries_simt_(metric, input_type_name, capability, result_value_type, packed_tile,              \
                                     symmetric_tile, join_kernel, shape, tile_columns, slab_bytes, arguments_type,     \
                                     vendor)                                                                           \
    static __global__ void __launch_bounds__(nk_dots_threads_##shape##_k, nk_dots_blocks_##capability##_k)             \
        nk_##metric##s_packed_##input_type_name##_##capability##_kernel_(arguments_type arguments) {                   \
        nk_diagonal_band_t const band = {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX};                                          \
        packed_tile(nk_dots_metric_##metric##_k, band, &arguments);                                                    \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_dots_threads_##shape##_k, nk_dots_blocks_##capability##_k)             \
        nk_##metric##s_symmetric_##input_type_name##_##capability##_kernel_(arguments_type arguments) {                \
        nk_diagonal_band_t const band = {0, NUMKONG_SIZE_MAX};                                                         \
        symmetric_tile(nk_dots_metric_##metric##_k, band, &arguments);                                                 \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_packed_workspace_##input_type_name##_##capability(                          \
        nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace, nk_stream_t stream) {      \
        return nk_dots_workspace_##vendor##_(                                                                          \
            (void const *)nk_##metric##s_packed_##input_type_name##_##capability##_kernel_, tile_columns,              \
            nk_dots_threads_##shape##_k, nk_dots_shared_bytes_##shape##_k, slab_bytes, nk_dots_metric_##metric##_k,    \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size, sizeof(nk_##result_value_type##_t),  \
            0, rows, column_count, 0, nk_dots_depth_bytes_simt_(nk_##input_type_name##_k, depth), stream, workspace);  \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_packed_##input_type_name##_##capability(                                    \
        nk_dots_operand_##input_type_name##_t const *a, void const *b_packed, nk_##result_value_type##_t *c,           \
        nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,               \
        void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                                              \
        return nk_dots_launch_##vendor##_(                                                                             \
            (void const *)nk_##metric##s_packed_##input_type_name##_##capability##_kernel_, (void const *)join_kernel, \
            tile_columns, nk_dots_threads_##shape##_k, nk_dots_shared_bytes_##shape##_k, slab_bytes,                   \
            nk_dots_metric_##metric##_k, nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size,         \
            nk_diagonal_band_packed_simt_(),                                                                           \
            nk_dots_operand_serial_(nk_block_scaled_format_of_dtype(nk_##input_type_name##_k), a, a_stride), b_packed, \
            c, sizeof(*c), 0, rows, column_count, depth, nk_dots_depth_bytes_simt_(nk_##input_type_name##_k, depth),   \
            a_stride, c_stride, workspace, workspace_bytes, stream);                                                   \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_symmetric_workspace_##input_type_name##_##capability(                       \
        nk_size_t vector_count, nk_size_t depth, nk_size_t rows_begin, nk_size_t rows_end, nk_workspace_t *workspace,  \
        nk_stream_t stream) {                                                                                          \
        return nk_dots_workspace_##vendor##_(                                                                          \
            (void const *)nk_##metric##s_symmetric_##input_type_name##_##capability##_kernel_, tile_columns,           \
            nk_dots_threads_##shape##_k, nk_dots_shared_bytes_##shape##_k, slab_bytes, nk_dots_metric_##metric##_k,    \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size, sizeof(nk_##result_value_type##_t),  \
            rows_begin, nk_min_of_two(rows_end, vector_count), vector_count, 1,                                        \
            nk_dots_depth_bytes_simt_(nk_##input_type_name##_k, depth), stream, workspace);                            \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_symmetric_##input_type_name##_##capability(                                 \
        nk_dots_operand_##input_type_name##_t const *vectors, nk_size_t vector_count, nk_size_t depth,                 \
        nk_size_t stride, nk_##result_value_type##_t *result, nk_size_t result_stride, nk_size_t rows_begin,           \
        nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                          \
        return nk_dots_launch_##vendor##_(                                                                             \
            (void const *)nk_##metric##s_symmetric_##input_type_name##_##capability##_kernel_,                         \
            (void const *)join_kernel, tile_columns, nk_dots_threads_##shape##_k, nk_dots_shared_bytes_##shape##_k,    \
            slab_bytes, nk_dots_metric_##metric##_k,                                                                   \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size, nk_diagonal_band_symmetric_simt_(),  \
            nk_dots_operand_serial_(nk_block_scaled_format_of_dtype(nk_##input_type_name##_k), vectors, stride),       \
            NUMKONG_NULL, result, sizeof(*result), rows_begin, nk_min_of_two(rows_end, vector_count), vector_count,    \
            depth, nk_dots_depth_bytes_simt_(nk_##input_type_name##_k, depth), stride, result_stride, workspace,       \
            workspace_bytes, stream);                                                                                  \
    }

/** Generates the public pack of B from its transpose, which @p transpose_kernel moves into the rows
 *  @p pack_kernel and @p finalize_kernel , or null, then write the header and the norms of. */
#define nk_define_dots_pack_transposed_entries_simt_(input_type_name, capability, transpose_kernel, pack_kernel,  \
                                                     finalize_kernel, vendor)                                     \
    NUMKONG_API nk_status_t nk_dots_pack_transposed_##input_type_name##_##capability(                             \
        nk_##input_type_name##_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t b_stride,           \
        void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {                     \
        return nk_dots_pack_transposed_##vendor##_(                                                               \
            (void const *)transpose_kernel, (void const *)pack_kernel, (void const *)finalize_kernel, sizeof(*b), \
            nk_dots_packed_bytes_simt_(nk_##input_type_name##_k, column_count, depth,                             \
                                       nk_size_round_up_to_multiple_(depth * sizeof(*b), 16)),                    \
            b, column_count, depth, b_stride, b_packed, columns_begin, columns_end, stream);                      \
    }

#pragma endregion Entry Macros

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_DOTS_SIMT_CUH
