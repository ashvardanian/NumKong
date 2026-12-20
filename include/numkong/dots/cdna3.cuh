/**
 *  @file include/numkong/dots/cdna3.cuh
 *  @author Ash Vardanian
 *  @date October 7, 2026
 *  @brief SIMD-accelerated Batched Dot Products for AMD Instinct MI300, gfx942.
 *
 *  @sa c/numkong/dots.h
 *  @sa include/numkong/dots/rocm.cuh
 *
 *  Four wavefronts own a @b [128,128] output tile, 64 × 64 each, streaming 128-byte depth slabs
 *  through registers into two swizzled shared-memory stages, all 64 KiB of MI300's LDS. Every lane
 *  reads the 32 bytes of one quarter of its row's slab and folds them in four 16 × 16 MFMAs: BF16
 *  and F16 through @c v_mfma_f32_16x16x16 and I8 through @c v_mfma_i32_16x16x32_i8 . U8 is offset
 *  into I8 and restored from the row and column byte sums, and I4 and U4 widen into I8 at twice
 *  the MFMAs. MI300's Float8 MFMA reads the FNUZ encodings rather than OCP's, so the Float8, Float6
 *  and Float4 codes widen into F16 pairs on the @c rocm B32 tile, folded through
 *  @c v_dot2_f32_f16 . Packs keep rows as they are, as on the @c rocm capability. The staging, the
 *  epilogue and the integer norms serve the CDNA4 and CDNA5 tiles too.
 */
#ifndef NUMKONG_DOTS_CDNA3_CUH
#define NUMKONG_DOTS_CDNA3_CUH

#if NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_ROCM_CDNA3_

#include "numkong/dots/rocm.cuh" // `nk_define_cross_pack_rocm_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Configuration

enum {
    nk_cross_threads_cdna3_k = 256,
    nk_cross_blocks_cdna3_k = 1,
    nk_cross_tile_cdna3_k = 128,
    nk_cross_slab_bytes_cdna3_k = 128,
    nk_cross_shared_bytes_cdna3_k = 0,
    nk_cross_stage_bytes_cdna3_k = nk_cross_tile_cdna3_k * nk_cross_slab_bytes_cdna3_k,
    nk_cross_loads_cdna3_k = nk_cross_stage_bytes_cdna3_k / 16 / nk_cross_threads_cdna3_k,
};

/** Shared memory of a tile: two stages, A then B in each, whose first holds the row norms, column
 *  norms, row byte sums and column byte sums, a tile's worth each, once every product is done. */
typedef union {
    unsigned char stages[2][2][nk_cross_stage_bytes_cdna3_k];
    nk_fui32_t statistics[4 * nk_cross_tile_cdna3_k];
} nk_cross_shared_cdna3_t;

/** What a tensor tile carries from one run of a piece to the next: the fragment sums of its
 *  products, and the running squared norms and byte sums of the lines its threads stage. */
typedef struct {
    nk_fui32_t sums[4][4][4];
    nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k], byte_sums[2][nk_cross_loads_cdna3_k];
    nk_f32_t real_norms[2][nk_cross_loads_cdna3_k];
} nk_cross_accumulators_cdna3_t;

#pragma endregion Configuration

#pragma region Instructions

/** Adds the four signed byte products of @p a and @p b to @p sum with CDNA3's @c v_dot4_i32_i8 . */
NUMKONG_DEVICE nk_i32_t nk_dot_i8x4_cdna3_(nk_u32_t a, nk_u32_t b, nk_i32_t sum) {
    return __builtin_amdgcn_sdot4((int)a, (int)b, sum, 0);
}

/** Adds both F16 products of @p a and @p b to @p sum with CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE nk_f32_t nk_dot_f16x2_cdna3_(nk_u32_t a, nk_u32_t b, nk_f32_t sum) {
    union {
        nk_u32_t bits;
        _Float16_2 halves;
    } const a_pair = {a}, b_pair = {b};
    return __builtin_amdgcn_fdot2(a_pair.halves, b_pair.halves, sum, 0);
}

typedef float nk_f32x4_cdna3_t __attribute__((vector_size(16)));
typedef int nk_i32x4_cdna3_t __attribute__((vector_size(16)));
typedef short nk_i16x4_cdna3_t __attribute__((vector_size(8)));
typedef _Float16 nk_f16x4_cdna3_t __attribute__((vector_size(8)));

NUMKONG_DEVICE nk_f32x4_cdna3_t nk_f32x4_load_cdna3_(nk_fui32_t const accumulator[4]) {
    nk_f32x4_cdna3_t const sum = {accumulator[0].f, accumulator[1].f, accumulator[2].f, accumulator[3].f};
    return sum;
}

NUMKONG_DEVICE void nk_f32x4_store_cdna3_(nk_fui32_t accumulator[4], nk_f32x4_cdna3_t sum) {
    accumulator[0].f = sum[0], accumulator[1].f = sum[1], accumulator[2].f = sum[2], accumulator[3].f = sum[3];
}

/** The 8 bytes of a lane's MFMA operand, from its 2 words. */
NUMKONG_DEVICE nk_u64_t nk_b64_load_cdna3_(nk_u32_t const words[2]) {
    return (nk_u64_t)words[0] | ((nk_u64_t)words[1] << 32);
}

/*  One 16 × 16 step each, every lane holding 4 BF16 or F16 values or 8 I8 values of its row of A
 *  and its column of B. */

NUMKONG_DEVICE void nk_mfma_bf16_cdna3_(nk_fui32_t accumulator[4], nk_u32_t const a[2], nk_u32_t const b[2]) {
    nk_f32x4_store_cdna3_(accumulator, __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                                           __builtin_bit_cast(nk_i16x4_cdna3_t, nk_b64_load_cdna3_(a)),
                                           __builtin_bit_cast(nk_i16x4_cdna3_t, nk_b64_load_cdna3_(b)),
                                           nk_f32x4_load_cdna3_(accumulator), 0, 0, 0));
}

NUMKONG_DEVICE void nk_mfma_f16_cdna3_(nk_fui32_t accumulator[4], nk_u32_t const a[2], nk_u32_t const b[2]) {
    nk_f32x4_store_cdna3_(
        accumulator, __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(nk_f16x4_cdna3_t, nk_b64_load_cdna3_(a)),
                                                           __builtin_bit_cast(nk_f16x4_cdna3_t, nk_b64_load_cdna3_(b)),
                                                           nk_f32x4_load_cdna3_(accumulator), 0, 0, 0));
}

NUMKONG_DEVICE void nk_mfma_i8_cdna3_(nk_fui32_t accumulator[4], nk_u32_t const a[2], nk_u32_t const b[2]) {
    nk_i32x4_cdna3_t const sum = {accumulator[0].i, accumulator[1].i, accumulator[2].i, accumulator[3].i};
    nk_i32x4_cdna3_t const result = __builtin_amdgcn_mfma_i32_16x16x32_i8((long)nk_b64_load_cdna3_(a),
                                                                          (long)nk_b64_load_cdna3_(b), sum, 0, 0, 0);
    accumulator[0].i = result[0], accumulator[1].i = result[1], accumulator[2].i = result[2];
    accumulator[3].i = result[3];
}

/** Eight E2M1 codes of @p codes as four F16 pairs, elements (0, 2), (4, 6), (1, 3) and (5, 7): an
 *  E2M1 value's F16 has a zero low byte, so one @c v_perm_b32 picks the high bytes of four
 *  magnitudes, the nibbles' bit 3 their signs, and two more spread them into halves. Every ROCm
 *  device has @c v_perm_b32 . */
NUMKONG_DEVICE void nk_e2m1x8_to_f16x8_cdna3_(nk_u32_t codes, nk_u32_t pairs[4]) {
    nk_u32_t const even = codes & 0x0F0F0F0Fu, odd = (codes >> 4) & 0x0F0F0F0Fu;
    nk_u32_t const even_high = nk_byte_permute_rocm_(0x46444240u, 0x3E3C3800u, even & 0x07070707u) |
                               ((even & 0x08080808u) << 4);
    nk_u32_t const odd_high = nk_byte_permute_rocm_(0x46444240u, 0x3E3C3800u, odd & 0x07070707u) |
                              ((odd & 0x08080808u) << 4);
    // Selector byte 0x0C reads zero, the low byte of every half.
    pairs[0] = nk_byte_permute_rocm_(even_high, 0, 0x050C040Cu);
    pairs[1] = nk_byte_permute_rocm_(even_high, 0, 0x070C060Cu);
    pairs[2] = nk_byte_permute_rocm_(odd_high, 0, 0x050C040Cu);
    pairs[3] = nk_byte_permute_rocm_(odd_high, 0, 0x070C060Cu);
}

#pragma endregion Instructions

/*  Each adds the exact squares of one 16-byte chunk of a staged row through the byte dots. */
#pragma region Norms

NUMKONG_DEVICE void nk_i8_norm_update_cdna3_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word)
        *integer_sum = (nk_u32_t)nk_dot_i8x4_cdna3_(words[word], words[word], (nk_i32_t)*integer_sum);
}

NUMKONG_DEVICE void nk_u8_norm_update_cdna3_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word) *integer_sum = nk_dot_u8x4_rocm_(words[word], words[word], *integer_sum);
}

NUMKONG_DEVICE void nk_i4_norm_update_cdna3_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word) {
        nk_u32_t low, high;
        nk_i4x8_to_i8x8_simt_(words[word], &low, &high);
        *integer_sum = (nk_u32_t)nk_dot_i8x4_cdna3_(low, low, (nk_i32_t)*integer_sum);
        *integer_sum = (nk_u32_t)nk_dot_i8x4_cdna3_(high, high, (nk_i32_t)*integer_sum);
    }
}

NUMKONG_DEVICE void nk_u4_norm_update_cdna3_(nk_u32_t const words[4], nk_u32_t *integer_sum, nk_f32_t *real_sum) {
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word) {
        nk_u32_t low, high;
        nk_u4x8_to_u8x8_simt_(words[word], &low, &high);
        *integer_sum = nk_dot_u8x4_rocm_(low, low, *integer_sum);
        *integer_sum = nk_dot_u8x4_rocm_(high, high, *integer_sum);
    }
}

/** Adds the running squares of the staged chunks of each operand, for the dtype in the name. */
NUMKONG_DEVICE void nk_cross_stage_norms_bf16_cdna3_(int row_squares, int column_squares,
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
            nk_bf16_norm_update_rocm_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

/** Rescans the BF16 norms of a tile's rows, and of its columns for a Gram matrix, whose F32 sums
 *  near F32's range, before the 8 threads staging each line merge them: when the shares, merged as
 *  @c nk_cross_write_statistics_cdna3_ merges them, near either end, the first thread takes the
 *  fixed-point norm of the whole line and the others none. */
NUMKONG_DEVICE void nk_cross_rescan_norms_bf16_cdna3_(int row_squares, int column_squares,
                                                      nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                      nk_size_t first_column,
                                                      nk_f32_t real_norms[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            if (!(operand ? column_squares : row_squares)) continue;
            nk_f32_t merged_norm = real_norms[operand][step];
#pragma unroll 3
            for (unsigned level = 0; level != 3; ++level)
                merged_norm += nk_shuffle_xor_f32_rocm_(merged_norm, 1u << level);
            if (nk_reduce_moments_in_range_bf16_serial_(merged_norm, arguments->depth)) continue;
            nk_size_t const line = (operand ? first_column : first_row) + (threadIdx.x >> 3) +
                                   step * (nk_cross_threads_cdna3_k / 8);
            nk_size_t const count = operand ? arguments->column_count : arguments->rows_end;
            nk_byte_t const *lines = operand ? arguments->b : arguments->a;
            nk_size_t const stride = operand ? arguments->b_stride : arguments->a_stride;
            real_norms[operand][step] = (threadIdx.x & 7) || line >= count
                                            ? 0
                                            : nk_bf16_sumsq_fixed_simt_(lines + line * stride, arguments->depth);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_f16_cdna3_(int row_squares, int column_squares,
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
            nk_f16_norm_update_rocm_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_i8_cdna3_(int row_squares, int column_squares,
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
            nk_i8_norm_update_cdna3_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_u8_cdna3_(int row_squares, int column_squares,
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
            nk_u8_norm_update_cdna3_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_i4_cdna3_(int row_squares, int column_squares,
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
            nk_i4_norm_update_cdna3_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

NUMKONG_DEVICE void nk_cross_stage_norms_u4_cdna3_(int row_squares, int column_squares,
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
            nk_u4_norm_update_cdna3_(words, &integer_norms[operand][step], &real_norms[operand][step]);
        }
}

#pragma endregion Norms

#pragma region Staging

/** Loads the 16 bytes of @p row from @p byte, as zeros past @p depth_bytes, never reading past
 *  them, since A's stride padding may hold anything. */
NUMKONG_DEVICE uint4 nk_cross_load_chunk_cdna3_(unsigned char const *row, nk_size_t byte, nk_size_t depth_bytes) {
    if (byte + 16 <= depth_bytes) return *(uint4 const *)(row + byte);
    nk_u32_t words[4] = {0, 0, 0, 0};
#pragma unroll 16
    for (unsigned index = 0; index != 16; ++index)
        if (byte + index < depth_bytes) words[index / 4] |= (nk_u32_t)row[byte + index] << (index % 4 * 8);
    return make_uint4(words[0], words[1], words[2], words[3]);
}

/*  A tile stages both operands the same way, A at index 0 and B at index 1: each thread moves one
 *  16-byte chunk of rows threadIdx.x / 8 + 32 × i, chunk threadIdx.x % 8, and keeps the running
 *  squared norms and byte sums of those rows. */

/** Loads this thread's chunks of slab @p slab, A's rows from @p first_row and B's from
 *  @p first_column, as zeros past each operand's last row. */
NUMKONG_DEVICE void nk_cross_load_slab_cdna3_(uint4 chunks[2][nk_cross_loads_cdna3_k],
                                              nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                              nk_size_t first_column, nk_size_t slab) {
    nk_size_t const byte = slab * nk_cross_slab_bytes_cdna3_k + (threadIdx.x & 7) * 16;
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand) {
        unsigned char const *rows = operand ? arguments->b : arguments->a;
        nk_size_t const stride = operand ? arguments->b_stride : arguments->a_stride;
        nk_size_t const first = operand ? first_column : first_row;
        nk_size_t const end = operand ? arguments->column_count : arguments->rows_end;
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            nk_size_t const row = first + (threadIdx.x >> 3) + step * (nk_cross_threads_cdna3_k / 8);
            chunks[operand][step] = row < end && byte < arguments->depth_bytes
                                        ? nk_cross_load_chunk_cdna3_(rows + row * stride, byte, arguments->depth_bytes)
                                        : make_uint4(0, 0, 0, 0);
        }
    }
}

/** Stores this thread's chunks into @p stage, one swizzled slab per operand. */
NUMKONG_DEVICE void nk_cross_store_slab_cdna3_(unsigned char stage[2][nk_cross_stage_bytes_cdna3_k],
                                               uint4 const chunks[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step)
            *(uint4 *)(stage[operand] + nk_swizzled_offset_xor_folded_row_simt_(
                                            (threadIdx.x >> 3) + step * (nk_cross_threads_cdna3_k / 8),
                                            (threadIdx.x & 7) << 4,
                                            nk_cross_slab_bytes_cdna3_k)) = chunks[operand][step];
}

/** Adds both operands' byte sums of this thread's staged chunks into @p sums. */
NUMKONG_DEVICE void nk_cross_stage_byte_sums_cdna3_(uint4 const chunks[2][nk_cross_loads_cdna3_k],
                                                    nk_u32_t sums[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            uint4 const chunk = chunks[operand][step];
            nk_u32_t const words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
#pragma unroll 4
            for (unsigned word = 0; word != 4; ++word)
                sums[operand][step] = nk_dot_u8x4_rocm_(words[word], 0x01010101u, sums[operand][step]);
        }
}

/** Merges the running sums of the 8 threads staging each row, then writes them from its first
 *  thread into @p statistics, a tile's worth each: row norms, column norms, row byte sums and
 *  column byte sums. Without @p column_squares, a metric reads its column norms from @c b_norms. */
NUMKONG_DEVICE void nk_cross_write_statistics_cdna3_(nk_cross_norm_t norm, nk_f32_t norm_scale, int row_squares,
                                                     int column_squares, int offsets,
                                                     nk_cross_tile_arguments_t const *arguments, nk_size_t first_column,
                                                     nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k],
                                                     nk_f32_t real_norms[2][nk_cross_loads_cdna3_k],
                                                     nk_u32_t sums[2][nk_cross_loads_cdna3_k], nk_fui32_t *statistics) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step) {
            int const squares = operand ? column_squares : row_squares;
#pragma unroll 3
            for (unsigned level = 0; level != 3; ++level) {
                unsigned const offset = 1u << level;
                if (squares)
                    integer_norms[operand][step] += nk_shuffle_xor_u32_rocm_(integer_norms[operand][step], offset),
                        real_norms[operand][step] += nk_shuffle_xor_f32_rocm_(real_norms[operand][step], offset);
                if (offsets) sums[operand][step] += nk_shuffle_xor_u32_rocm_(sums[operand][step], offset);
            }
            if ((threadIdx.x & 7) != 0) continue;
            unsigned const tile_row = (threadIdx.x >> 3) + step * (nk_cross_threads_cdna3_k / 8);
            if (squares)
                statistics[operand * nk_cross_tile_cdna3_k + tile_row] = nk_cross_norm_finalize_simt_(
                    norm, integer_norms[operand][step], real_norms[operand][step], norm_scale);
            if (offsets) statistics[(2 + operand) * nk_cross_tile_cdna3_k + tile_row].u = sums[operand][step];
        }
    if (!row_squares || column_squares || threadIdx.x >= nk_cross_tile_cdna3_k) return;
    nk_size_t const column = first_column + threadIdx.x;
    nk_u32_t const *column_norms = (nk_u32_t const *)arguments->b_norms;
    statistics[nk_cross_tile_cdna3_k + threadIdx.x].u = column < arguments->column_count ? column_norms[column] : 0;
}

/** The 32 bits a dot product's accumulated @p sum stores, as @p epilogue and @p output_scale say,
 *  restored from its U8 offset by the byte sums in @p statistics and @p offset_correction where it
 *  has one: an integer, or an F32 that the normalized metrics read. */
NUMKONG_DEVICE nk_fui32_t nk_cross_tile_value_cdna3_(nk_cross_epilogue_t epilogue, nk_f32_t output_scale,
                                                     nk_fui32_t sum, nk_fui32_t const *statistics,
                                                     nk_u32_t offset_correction, unsigned tile_row,
                                                     unsigned tile_column) {
    nk_fui32_t value = sum;
    if (epilogue == nk_cross_epilogue_offset_u32_k)
        value.u += 128u * (statistics[2 * nk_cross_tile_cdna3_k + tile_row].u +
                           statistics[3 * nk_cross_tile_cdna3_k + tile_column].u) -
                   offset_correction;
    else if (epilogue != nk_cross_epilogue_i32_k) value.f = nk_cross_dot_to_f32_simt_(sum, epilogue, output_scale);
    return value;
}

/** Writes one output of a tile: the dot product, restored from its U8 offset where it has one, or
 *  the metric from it and both squared norms, with zeros on a Gram matrix's diagonal. @p statistics
 *  holds the row norms, column norms, row byte sums and column byte sums, a tile's worth each. */
NUMKONG_DEVICE void nk_cross_store_cdna3_(nk_cross_epilogue_t epilogue, nk_f32_t output_scale, nk_diagonal_band_t band,
                                          nk_cross_metric_t metric, nk_cross_norm_t norm, nk_fui32_t sum,
                                          nk_fui32_t const *statistics, nk_u32_t offset_correction, unsigned tile_row,
                                          unsigned tile_column, nk_size_t row, nk_size_t column,
                                          unsigned char *output) {
    nk_f32_t *output_f32 = (nk_f32_t *)output;
    nk_fui32_t const value = nk_cross_tile_value_cdna3_(epilogue, output_scale, sum, statistics, offset_correction,
                                                        tile_row, tile_column);
    if (metric == nk_cross_metric_dot_k) {
        nk_fui32_t *output_words = (nk_fui32_t *)output;
        output_words[column] = value;
        return;
    }
    if (nk_cross_symmetric_simt_(band) && column == row) {
        output_f32[column] = 0.0f;
        return;
    }
    nk_fui32_t const row_norm = statistics[tile_row], column_norm = statistics[nk_cross_tile_cdna3_k + tile_column];
    if (norm != nk_cross_norm_f32_k)
        output_f32[column] = nk_cross_integer_metric_simt_(metric, norm, value.u, row_norm.u, column_norm.u);
    else if (metric == nk_cross_metric_angular_k)
        output_f32[column] = nk_f32_angular_simt_(value.f, row_norm.f, column_norm.f);
    else output_f32[column] = nk_f32_euclidean_simt_(value.f, row_norm.f, column_norm.f);
}

#pragma endregion Staging

#pragma region Tile

/** The 32 bytes of quarter @p quarter of staged row @p row: an MFMA operand for its lane. */
NUMKONG_DEVICE void nk_cross_load_fragment_cdna3_(unsigned char const *stage, unsigned row, unsigned quarter,
                                                  nk_u32_t fragment[8]) {
    uint4 const first = *(uint4 const *)(stage + nk_swizzled_offset_xor_folded_row_simt_(row, quarter * 2 << 4,
                                                                                         nk_cross_slab_bytes_cdna3_k));
    uint4 const second = *(uint4 const *)(stage + nk_swizzled_offset_xor_folded_row_simt_(row, (quarter * 2 + 1) << 4,
                                                                                          nk_cross_slab_bytes_cdna3_k));
    fragment[0] = first.x, fragment[1] = first.y, fragment[2] = first.z, fragment[3] = first.w;
    fragment[4] = second.x, fragment[5] = second.y, fragment[6] = second.z, fragment[7] = second.w;
}

NUMKONG_DEVICE void nk_cross_accumulators_clear_cdna3_(nk_fui32_t accumulators[4][4][4]) {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element) accumulators[row_tile][column_tile][element].u = 0;
}

/** Loads the next slab's chunks while this one multiplies, then waits for every store of
 *  this one and every read of the stage the next refills, and loads this wavefront's
 *  fragments of @p stage. */
NUMKONG_DEVICE void nk_cross_advance_slab_cdna3_(nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                 nk_size_t first_column, nk_size_t slab, nk_size_t slabs,
                                                 unsigned char (*stage)[nk_cross_stage_bytes_cdna3_k],
                                                 uint4 chunks[2][nk_cross_loads_cdna3_k], nk_u32_t a_fragments[4][8],
                                                 nk_u32_t b_fragments[4][8]) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64;
    unsigned const lane_row = lane & 15, quarter = lane >> 4;
    if (slab + 1 < slabs) nk_cross_load_slab_cdna3_(chunks, arguments, first_row, first_column, slab + 1);
    __syncthreads();
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
        nk_cross_load_fragment_cdna3_(stage[0], wave_row + row_tile * 16 + lane_row, quarter, a_fragments[row_tile]);
#pragma unroll 4
    for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
        nk_cross_load_fragment_cdna3_(stage[1], wave_column + column_tile * 16 + lane_row, quarter,
                                      b_fragments[column_tile]);
}

/** Zeros the running squared norms and byte sums of this thread's staged lines. */
NUMKONG_DEVICE void nk_cross_line_sums_clear_cdna3_(nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k],
                                                    nk_f32_t real_norms[2][nk_cross_loads_cdna3_k],
                                                    nk_u32_t sums[2][nk_cross_loads_cdna3_k]) {
#pragma unroll 2
    for (unsigned operand = 0; operand != 2; ++operand)
#pragma unroll nk_cross_loads_cdna3_k
        for (unsigned step = 0; step != nk_cross_loads_cdna3_k; ++step)
            integer_norms[operand][step] = 0, real_norms[operand][step] = 0, sums[operand][step] = 0;
}

/** Transposes the 4 × 4 block whose columns the 4 lanes of an aligned quad hold, 4 rows each, so
 *  that each lane holds the row of its place in the quad. Every lane of the quad must reach it. */
NUMKONG_DEVICE void nk_cross_transpose_quad_cdna3_(nk_fui32_t values[4]) {
    unsigned const place = threadIdx.x & 3;
#pragma unroll 2
    for (unsigned level = 0; level != 2; ++level)
#pragma unroll 2
        for (unsigned pair = 0; pair != 2; ++pair) {
            unsigned const mask = 1u << level, low = level ? pair : pair * 2, high = low | mask;
            int const upper = (place & mask) != 0;
            nk_u32_t const received = nk_shuffle_xor_u32_rocm_(upper ? values[low].u : values[high].u, mask);
            if (upper) values[low].u = received;
            else values[high].u = received;
        }
}

/** Writes the sums of a cut piece into its @p slot , in rows of the tile, as
 *  @c nk_cross_tile_value_cdna3_ restores a dot product's, each quad of lanes transposing its 4 × 4
 *  blocks to store 4 columns at once. */
NUMKONG_DEVICE void nk_cross_tile_store_slot_cdna3_(nk_byte_t *slot, nk_fui32_t accumulators[4][4][4],
                                                    nk_cross_epilogue_t epilogue, nk_f32_t output_scale,
                                                    nk_fui32_t const *statistics, nk_u32_t offset_correction) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64;
    unsigned const lane_row = lane & 15, quarter = lane >> 4;
    nk_fui32_t *sums = (nk_fui32_t *)slot;
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned column_tile = 0; column_tile != 4; ++column_tile) {
            unsigned const tile_row = wave_row + row_tile * 16 + quarter * 4;
            unsigned const tile_column = wave_column + column_tile * 16 + lane_row;
            nk_fui32_t values[4];
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                values[element] = nk_cross_tile_value_cdna3_(epilogue, output_scale,
                                                             accumulators[row_tile][column_tile][element], statistics,
                                                             offset_correction, tile_row + element, tile_column);
            nk_cross_transpose_quad_cdna3_(values);
            *(uint4 *)&sums[(tile_row + (lane_row & 3)) * nk_cross_tile_cdna3_k + tile_column - (lane_row & 3)] =
                make_uint4(values[0].u, values[1].u, values[2].u, values[3].u);
        }
}

/**
 *  @brief Writes the statistics of one 128 × 128 output tile and its outputs after every slab.
 *  @param[in] epilogue What the accumulators hold and how they reach the output.
 *  @param[in] output_scale Undoes the power of two a widening introduced, or 1.
 *  @param[in] norm How the squared norms are stored and the metric is computed; unused for dots.
 *  @param[in] norm_scale Undoes the power of two the norm update's widening introduced, or 1.
 *
 *  Row norms, and for a Gram matrix the column norms, accumulate from the staged chunks, 8 threads
 *  per row; a packed product reads its column norms from @c b_norms. Lane l of each 16 × 16 MFMA
 *  output holds its column l % 16 in rows 4 × (l / 16) + e. A cut piece of @p slabs leaves its sums
 *  and statistics in its @p slot , as @c nk_cross_tile_store_slot_cdna3_ writes them, instead.
 */
NUMKONG_DEVICE void nk_cross_finish_tile_cdna3_(
    nk_cross_epilogue_t epilogue, nk_f32_t output_scale, nk_cross_norm_t norm, nk_f32_t norm_scale,
    nk_cross_metric_t metric, nk_diagonal_band_t band, nk_cross_tile_arguments_t const *arguments,
    nk_cross_shared_cdna3_t *shared, nk_size_t first_row, nk_size_t first_column, nk_size_t slabs, nk_byte_t *slot,
    nk_fui32_t accumulators[4][4][4], nk_u32_t integer_norms[2][nk_cross_loads_cdna3_k],
    nk_f32_t real_norms[2][nk_cross_loads_cdna3_k], nk_u32_t sums[2][nk_cross_loads_cdna3_k]) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    unsigned const wave_row = (wave >> 1) * 64, wave_column = (wave & 1) * 64;
    unsigned const lane_row = lane & 15, quarter = lane >> 4;
    int const offsets = epilogue == nk_cross_epilogue_offset_u32_k, row_squares = metric != nk_cross_metric_dot_k;
    int const column_squares = row_squares && nk_cross_symmetric_simt_(band);

    // Row, then column, norms and byte sums go to the first stage once fragment reads retire.
    nk_fui32_t *statistics = shared->statistics;
    if (row_squares || offsets) {
        __syncthreads();
        nk_cross_write_statistics_cdna3_(norm, norm_scale, row_squares, column_squares, offsets, arguments,
                                         first_column, integer_norms, real_norms, sums, statistics);
        __syncthreads();
    }
    // Every multiplied position of a U8 offset product adds 128² beyond the codes' own product.
    nk_u32_t const offset_correction = (nk_u32_t)(slabs * nk_cross_slab_bytes_cdna3_k * 16384u);
    if (slot) {
        nk_cross_tile_store_slot_cdna3_(slot, accumulators, epilogue, output_scale, statistics, offset_correction);
        if (row_squares) {
            nk_fui32_t *norms = (nk_fui32_t *)slot + nk_cross_tile_cdna3_k * nk_cross_tile_cdna3_k;
            norms[threadIdx.x] = statistics[threadIdx.x];
        }
        return;
    }

#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            unsigned const tile_row = wave_row + row_tile * 16 + quarter * 4 + element;
            nk_size_t const row = first_row + tile_row;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            nk_byte_t *output = (nk_byte_t *)arguments->c + row * arguments->c_stride;
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile) {
                unsigned const tile_column = wave_column + column_tile * 16 + lane_row;
                nk_size_t const column = first_column + tile_column;
                if (column < column_begin || column >= column_end) continue;
                nk_cross_store_cdna3_(epilogue, output_scale, band, metric, norm,
                                      accumulators[row_tile][column_tile][element], statistics, offset_correction,
                                      tile_row, tile_column, row, column, output);
            }
        }
}

/** @c nk_cross_rescan_cells_bf16_rocm_ for a BF16 tile of @p shared statistics, whose stages fill
 *  the 64 KiB of LDS that @c __syncthreads_or would take more of: every wavefront votes on every
 *  norm, so all reach one verdict before the barrier. Every thread must reach it. */
NUMKONG_DEVICE void nk_cross_rescan_cells_bf16_cdna3_(nk_diagonal_band_t band, nk_cross_metric_t metric,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_shared_cdna3_t const *shared, nk_size_t first_row,
                                                      nk_size_t first_column) {
    nk_fui32_t const *row_norms = shared->statistics, *column_norms = shared->statistics + nk_cross_tile_cdna3_k;
    int outside = 0;
    for (unsigned line = threadIdx.x % nk_warp_lanes_rocm_(); line < nk_cross_tile_cdna3_k;
         line += nk_warp_lanes_rocm_())
        outside |= !nk_cross_norms_in_range_bf16_serial_(row_norms[line].f, column_norms[line].f, arguments->depth);
    if (!__any(outside)) return;
    // The barrier orders the store's writes before any recount overwrites them
    __syncthreads();
    nk_cross_recount_cells_bf16_rocm_(band, metric, arguments, first_row, first_column, nk_cross_tile_cdna3_k,
                                      row_norms, column_norms);
}

#pragma endregion Tile

/*  The @c rocm B32 tile over the F16 pairs that the Float8, Float6 and Float4 codes widen into. */
#pragma region F16 Pair Tile

enum {
    nk_cross_threads_e5m2_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_e5m2_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_e5m2_cdna3_k = 0,
    nk_cross_slab_bytes_e5m2_cdna3_k = 64,
    nk_cross_threads_e4m3_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_e4m3_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_e4m3_cdna3_k = 0,
    nk_cross_slab_bytes_e4m3_cdna3_k = 64,
    nk_cross_threads_e3m2_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_e3m2_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_e3m2_cdna3_k = 0,
    nk_cross_slab_bytes_e3m2_cdna3_k = 64,
    nk_cross_threads_e2m3_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_e2m3_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_e2m3_cdna3_k = 0,
    nk_cross_slab_bytes_e2m3_cdna3_k = 64,
    nk_cross_threads_e2m1_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_e2m1_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_e2m1_cdna3_k = 0,
    nk_cross_slab_bytes_e2m1_cdna3_k = 64,
    nk_cross_threads_nvfp4_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_nvfp4_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_nvfp4_cdna3_k = 0,
    nk_cross_slab_bytes_nvfp4_cdna3_k = 64,
    nk_cross_threads_mxfp4_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_mxfp4_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_mxfp4_cdna3_k = 0,
    nk_cross_slab_bytes_mxfp4_cdna3_k = 64,
    nk_cross_threads_mxfp6e2m3_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_mxfp6e2m3_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_mxfp6e2m3_cdna3_k = 0,
    nk_cross_slab_bytes_mxfp6e2m3_cdna3_k = 64,
    nk_cross_threads_mxfp6e3m2_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_mxfp6e3m2_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_mxfp6e3m2_cdna3_k = 0,
    nk_cross_slab_bytes_mxfp6e3m2_cdna3_k = 64,
    nk_cross_threads_mxfp8e4m3_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_mxfp8e4m3_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_mxfp8e4m3_cdna3_k = 0,
    nk_cross_slab_bytes_mxfp8e4m3_cdna3_k = 64,
    nk_cross_threads_mxfp8e5m2_cdna3_k = nk_cross_threads_simt_k,
    nk_cross_tile_mxfp8e5m2_cdna3_k = nk_cross_tile_simt_k,
    nk_cross_shared_bytes_mxfp8e5m2_cdna3_k = 0,
    nk_cross_slab_bytes_mxfp8e5m2_cdna3_k = 64,
};

/** Adds the squares of the staged F16 pairs into the running norms of this thread's rows of A, and
 *  for a Gram matrix of B, through CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE void nk_cross_stage_norms_f16x2_cdna3_(nk_diagonal_band_t band,
                                                      nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                      nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                      nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                      nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        a_norms[step].f = nk_dot_f16x2_cdna3_(a_words[step], a_words[step], a_norms[step].f);
        if (nk_cross_symmetric_simt_(band))
            b_norms[step].f = nk_dot_f16x2_cdna3_(b_words[step], b_words[step], b_norms[step].f);
    }
}

/** Folds one staged slab of F16 pairs into this thread's grid of F32 sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_f16x2_cdna3_(
    nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k]) {
#pragma unroll nk_cross_slab_simt_k
    for (unsigned offset = 0; offset != nk_cross_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_cross_thread_tile_simt_k], b_words[nk_cross_thread_tile_simt_k];
        nk_cross_load_words_b32_rocm_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step].f = nk_dot_f16x2_cdna3_(a_words[row_step], b_words[column_step],
                                                                    sums[row_step][column_step].f);
    }
}

/** Walks @p piece of a E5M2 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e5m2_cdna3_(nk_cross_shared_rocm_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_rocm_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e5m2_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_cross_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e5m2_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_stage_norms_f16x2_cdna3_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_cross_fold_slab_f16x2_cdna3_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** @c nk_cross_tile_e5m2_rocm_ folding F16 pairs through CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE void nk_cross_tile_e5m2_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_shared_rocm_t shared;
    nk_cross_accumulators_rocm_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_e5m2_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_cross_metric_dot_k)
            nk_cross_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                             shared.norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums,
                                      shared.norms);
    }
}

/** Walks @p piece of a E4M3 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e4m3_cdna3_(nk_cross_shared_rocm_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_rocm_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e4m3_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_cross_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e4m3_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_stage_norms_f16x2_cdna3_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_cross_fold_slab_f16x2_cdna3_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** @c nk_cross_tile_e4m3_rocm_ folding F16 pairs through CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE void nk_cross_tile_e4m3_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_shared_rocm_t shared;
    nk_cross_accumulators_rocm_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_e4m3_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_cross_metric_dot_k)
            nk_cross_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                             shared.norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums,
                                      shared.norms);
    }
}

/** Walks @p piece of a E3M2 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e3m2_cdna3_(nk_cross_shared_rocm_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_rocm_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e3m2_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_cross_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e3m2_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_stage_norms_f16x2_cdna3_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_cross_fold_slab_f16x2_cdna3_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** @c nk_cross_tile_e3m2_rocm_ folding F16 pairs through CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE void nk_cross_tile_e3m2_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_shared_rocm_t shared;
    nk_cross_accumulators_rocm_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_e3m2_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_cross_metric_dot_k)
            nk_cross_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                             shared.norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums,
                                      shared.norms);
    }
}

/** Walks @p piece of a E2M3 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e2m3_cdna3_(nk_cross_shared_rocm_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_rocm_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e2m3_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_cross_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e2m3_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_stage_norms_f16x2_cdna3_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_cross_fold_slab_f16x2_cdna3_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** @c nk_cross_tile_e2m3_rocm_ folding F16 pairs through CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE void nk_cross_tile_e2m3_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_shared_rocm_t shared;
    nk_cross_accumulators_rocm_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_e2m3_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_cross_metric_dot_k)
            nk_cross_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                             shared.norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums,
                                      shared.norms);
    }
}

/** Walks @p piece of a E2M1 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e2m1_cdna3_(nk_cross_shared_rocm_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece,
                                                      nk_cross_accumulators_rocm_t *accumulators,
                                                      nk_cross_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_e2m1x2_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_cross_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_stage_norms_f16x2_cdna3_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_cross_fold_slab_f16x2_cdna3_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** @c nk_cross_tile_e2m1_rocm_ folding F16 pairs through CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE void nk_cross_tile_e2m1_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_shared_rocm_t shared;
    nk_cross_accumulators_rocm_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_e2m1_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_cross_metric_dot_k)
            nk_cross_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                             shared.norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums,
                                      shared.norms);
    }
}

/** @c nk_cross_fold_block_f16x2_rocm_ through CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE void nk_cross_fold_block_f16x2_cdna3_(
    nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1], unsigned block,
    nk_f32_t const a_scales[nk_cross_tile_simt_k], nk_f32_t const b_scales[nk_cross_tile_simt_k],
    nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
    nk_f32_t partials[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
#pragma unroll 8
    for (unsigned word = 0; word != 8; ++word) {
        nk_u32_t a_words[nk_cross_thread_tile_simt_k], b_words[nk_cross_thread_tile_simt_k];
        nk_cross_load_words_b32_rocm_(a_slab, b_slab, block * 8 + word, a_words, b_words);
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                partials[row_step][column_step] = nk_dot_f16x2_cdna3_(a_words[row_step], b_words[column_step],
                                                                      partials[row_step][column_step]);
    }
#pragma unroll nk_cross_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
            // Scales multiply first: a block sum times one edge scale alone can underflow
            totals[row_step][column_step] += partials[row_step][column_step] *
                                             (a_scales[thread_row + nk_cross_grid_side_simt_k * row_step] *
                                              b_scales[thread_column + nk_cross_grid_side_simt_k * column_step]);
}

/** Walks @p piece of a NVFP4 tile into the totals of @p accumulators and the first row and column
 *  of @p position , clearing the totals and rebasing the tile's rows and columns in @p shared when
 *  the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_nvfp4_cdna3_(nk_cross_scaled_shared_rocm_t *shared, nk_cross_metric_t metric,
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
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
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

/** @c nk_cross_tile_nvfp4_rocm_ folding F16 pairs through CDNA3's @c v_dot2_f32_f16 . */
NUMKONG_DEVICE void nk_cross_tile_nvfp4_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_scaled_shared_rocm_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);
    nk_cross_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_nvfp4_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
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

/** Walks @p piece of a MXFP4 tile into the totals of @p accumulators and the first row and column
 *  of @p position , clearing the totals and rebasing the tile's rows and columns in @p shared when
 *  the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp4_cdna3_(nk_cross_scaled_shared_rocm_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece,
                                                       nk_cross_scaled_accumulators_rocm_t *accumulators,
                                                       nk_cross_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_e2m1x2_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_rebase_tile_mxfp4_rocm_(metric, arguments, first_row, first_column, &piece, 4, shared->bases,
                                         shared->spreads, shared->norms);
        nk_cross_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k,
                                          shared->bases, shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp4, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through CDNA3's @c v_dot2_f32_f16. */
NUMKONG_DEVICE void nk_cross_tile_mxfp4_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_scaled_shared_rocm_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);
    nk_cross_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_mxfp4_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 4;
        nk_size_t const end_block = piece.end_slab * 4 < depth_blocks ? piece.end_slab * 4 : depth_blocks;
        if (slot) {
            nk_cross_store_slot_mxfp4_rocm_(slot, first_block, end_block, arguments, first_row, first_column, &factors,
                                            accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_cross_store_tile_mxfp4_rocm_(metric, band, arguments, first_row, first_column, &factors, accumulators.totals,
                                        shared.bases, shared.spreads, shared.norms);
    }
}

/** Walks @p piece of a MXFP6E2M3 tile into the totals of @p accumulators and the first row and
 *  column of @p position , clearing the totals and rebasing the tile's rows and columns in
 *  @p shared when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp6e2m3_cdna3_(nk_cross_scaled_shared_rocm_t *shared,
                                                           nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_piece_t piece,
                                                           nk_cross_scaled_accumulators_rocm_t *accumulators,
                                                           nk_cross_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e2m3_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_rebase_tile_mxfp6e2m3_rocm_(metric, arguments, first_row, first_column, &piece, 2, shared->bases,
                                             shared->spreads, shared->norms);
        nk_cross_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e2m3_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k,
                                          shared->bases, shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp6e2m3, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through CDNA3's @c v_dot2_f32_f16. */
NUMKONG_DEVICE void nk_cross_tile_mxfp6e2m3_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                   nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_scaled_shared_rocm_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);
    nk_cross_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_mxfp6e2m3_cdna3_(&shared, metric, band, arguments, piece, &accumulators,
                                                     &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        if (slot) {
            nk_cross_store_slot_mxfp6e2m3_rocm_(slot, first_block, end_block, arguments, first_row, first_column,
                                                &factors, accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_cross_store_tile_mxfp6e2m3_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                            accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

/** Walks @p piece of a MXFP6E3M2 tile into the totals of @p accumulators and the first row and
 *  column of @p position , clearing the totals and rebasing the tile's rows and columns in
 *  @p shared when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp6e3m2_cdna3_(nk_cross_scaled_shared_rocm_t *shared,
                                                           nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_piece_t piece,
                                                           nk_cross_scaled_accumulators_rocm_t *accumulators,
                                                           nk_cross_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e3m2_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_rebase_tile_mxfp6e3m2_rocm_(metric, arguments, first_row, first_column, &piece, 2, shared->bases,
                                             shared->spreads, shared->norms);
        nk_cross_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e3m2_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k,
                                          shared->bases, shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp6e3m2, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through CDNA3's @c v_dot2_f32_f16. */
NUMKONG_DEVICE void nk_cross_tile_mxfp6e3m2_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                   nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_scaled_shared_rocm_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);
    nk_cross_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_mxfp6e3m2_cdna3_(&shared, metric, band, arguments, piece, &accumulators,
                                                     &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        if (slot) {
            nk_cross_store_slot_mxfp6e3m2_rocm_(slot, first_block, end_block, arguments, first_row, first_column,
                                                &factors, accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_cross_store_tile_mxfp6e3m2_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                            accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

/** Walks @p piece of a MXFP8E4M3 tile into the totals of @p accumulators and the first row and
 *  column of @p position , clearing the totals and rebasing the tile's rows and columns in
 *  @p shared when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp8e4m3_cdna3_(nk_cross_scaled_shared_rocm_t *shared,
                                                           nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_piece_t piece,
                                                           nk_cross_scaled_accumulators_rocm_t *accumulators,
                                                           nk_cross_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e4m3_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_rebase_tile_mxfp8e4m3_rocm_(metric, arguments, first_row, first_column, &piece, 2, shared->bases,
                                             shared->spreads, shared->norms);
        nk_cross_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e4m3_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k,
                                          shared->bases, shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp8e4m3, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through CDNA3's @c v_dot2_f32_f16. */
NUMKONG_DEVICE void nk_cross_tile_mxfp8e4m3_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                   nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_scaled_shared_rocm_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);
    nk_cross_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_mxfp8e4m3_cdna3_(&shared, metric, band, arguments, piece, &accumulators,
                                                     &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        if (slot) {
            nk_cross_store_slot_mxfp8e4m3_rocm_(slot, first_block, end_block, arguments, first_row, first_column,
                                                &factors, accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_cross_store_tile_mxfp8e4m3_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                            accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

/** Walks @p piece of a MXFP8E5M2 tile into the totals of @p accumulators and the first row and
 *  column of @p position , clearing the totals and rebasing the tile's rows and columns in
 *  @p shared when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp8e5m2_cdna3_(nk_cross_scaled_shared_rocm_t *shared,
                                                           nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                           nk_cross_tile_arguments_t const *arguments,
                                                           nk_cross_piece_t piece,
                                                           nk_cross_scaled_accumulators_rocm_t *accumulators,
                                                           nk_cross_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e5m2_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_rebase_tile_mxfp8e5m2_rocm_(metric, arguments, first_row, first_column, &piece, 2, shared->bases,
                                             shared->spreads, shared->norms);
        nk_cross_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_cross_slab_simt_k) {
        nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
        nk_cross_stage_slab_e5m2_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                             shared->b_slab, a_words, b_words);
        nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k,
                                          shared->bases, shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_cross_fold_block_f16x2_cdna3_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp8e5m2, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through CDNA3's @c v_dot2_f32_f16. */
NUMKONG_DEVICE void nk_cross_tile_mxfp8e5m2_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                   nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_cross_scaled_shared_rocm_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);
    nk_cross_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_cross_tile_mainloop_mxfp8e5m2_cdna3_(&shared, metric, band, arguments, piece, &accumulators,
                                                     &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_simt_k, nk_cross_tile_simt_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        if (slot) {
            nk_cross_store_slot_mxfp8e5m2_rocm_(slot, first_block, end_block, arguments, first_row, first_column,
                                                &factors, accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_cross_store_tile_mxfp8e5m2_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                            accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

#pragma endregion F16 Pair Tile

/*  Each folds one 128-byte slab in four 16 × 16 MFMAs per output tile, each reading the next 8
 *  bytes of every fragment, since A and B share each lane's depth mapping; the outer loop over
 *  those steps keeps dependent MFMAs 16 apart. */
#pragma region Multiplies

NUMKONG_DEVICE void nk_dots_bf16_multiply_cdna3_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                 nk_u32_t const b[4][8]) {
#pragma unroll 4
    for (unsigned step = 0; step != 4; ++step)
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_bf16_cdna3_(accumulators[row_tile][column_tile], a[row_tile] + step * 2,
                                    b[column_tile] + step * 2);
}

NUMKONG_DEVICE void nk_dots_f16_multiply_cdna3_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                                nk_u32_t const b[4][8]) {
#pragma unroll 4
    for (unsigned step = 0; step != 4; ++step)
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_f16_cdna3_(accumulators[row_tile][column_tile], a[row_tile] + step * 2,
                                   b[column_tile] + step * 2);
}

NUMKONG_DEVICE void nk_dots_i8_multiply_cdna3_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                               nk_u32_t const b[4][8]) {
#pragma unroll 4
    for (unsigned step = 0; step != 4; ++step)
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_i8_cdna3_(accumulators[row_tile][column_tile], a[row_tile] + step * 2,
                                  b[column_tile] + step * 2);
}

/** U8 codes offset by −128 into I8 by flipping each byte's top bit, which the epilogue undoes. */
NUMKONG_DEVICE void nk_dots_u8_multiply_cdna3_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                               nk_u32_t const b[4][8]) {
#pragma unroll 4
    for (unsigned step = 0; step != 4; ++step) {
        nk_u32_t a_offset[4][2], b_offset[4][2];
#pragma unroll 4
        for (unsigned tile = 0; tile != 4; ++tile)
#pragma unroll 2
            for (unsigned word = 0; word != 2; ++word)
                a_offset[tile][word] = a[tile][step * 2 + word] ^ 0x80808080u,
                b_offset[tile][word] = b[tile][step * 2 + word] ^ 0x80808080u;
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_i8_cdna3_(accumulators[row_tile][column_tile], a_offset[row_tile], b_offset[column_tile]);
    }
}

/** Widens nibble fragments into I8, each word of nibbles becoming the 2 words of one MFMA. */
NUMKONG_DEVICE void nk_dots_i4_multiply_cdna3_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                               nk_u32_t const b[4][8]) {
#pragma unroll 8
    for (unsigned step = 0; step != 8; ++step) {
        nk_u32_t a_widened[4][2], b_widened[4][2];
#pragma unroll 4
        for (unsigned tile = 0; tile != 4; ++tile)
            nk_i4x8_to_i8x8_simt_(a[tile][step], &a_widened[tile][0], &a_widened[tile][1]),
                nk_i4x8_to_i8x8_simt_(b[tile][step], &b_widened[tile][0], &b_widened[tile][1]);
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_i8_cdna3_(accumulators[row_tile][column_tile], a_widened[row_tile], b_widened[column_tile]);
    }
}

/** Widens nibble fragments into I8, each word of nibbles becoming the 2 words of one MFMA. */
NUMKONG_DEVICE void nk_dots_u4_multiply_cdna3_(nk_fui32_t accumulators[4][4][4], nk_u32_t const a[4][8],
                                               nk_u32_t const b[4][8]) {
#pragma unroll 8
    for (unsigned step = 0; step != 8; ++step) {
        nk_u32_t a_widened[4][2], b_widened[4][2];
#pragma unroll 4
        for (unsigned tile = 0; tile != 4; ++tile)
            nk_u4x8_to_u8x8_simt_(a[tile][step], &a_widened[tile][0], &a_widened[tile][1]),
                nk_u4x8_to_u8x8_simt_(b[tile][step], &b_widened[tile][0], &b_widened[tile][1]);
#pragma unroll 4
        for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 4
            for (unsigned column_tile = 0; column_tile != 4; ++column_tile)
                nk_mfma_i8_cdna3_(accumulators[row_tile][column_tile], a_widened[row_tile], b_widened[column_tile]);
    }
}

#pragma endregion Multiplies

#pragma region Tiles

/** Walks @p piece of a BF16 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_bf16_cdna3_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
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
        nk_dots_bf16_multiply_cdna3_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of BF16 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_bf16_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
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
        if (!nk_cross_tile_mainloop_bf16_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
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
NUMKONG_DEVICE int nk_cross_tile_mainloop_f16_cdna3_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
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
        nk_dots_f16_multiply_cdna3_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of F16 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_f16_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_f16_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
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

/** Walks @p piece of a I8 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_i8_cdna3_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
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
        nk_dots_i8_multiply_cdna3_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of I8 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_i8_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_i8_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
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
NUMKONG_DEVICE int nk_cross_tile_mainloop_u8_cdna3_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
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
        nk_dots_u8_multiply_cdna3_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of U8 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_u8_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_u8_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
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

/** Walks @p piece of a I4 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_i4_cdna3_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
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
        nk_dots_i4_multiply_cdna3_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of I4 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_i4_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_i4_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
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

/** Walks @p piece of a U4 tile into @p accumulators and the running squared norms and byte
 *  sums of its staged lines, clearing them when the piece opens its tile. @return Whether the
 *  piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_u4_cdna3_(nk_cross_shared_cdna3_t *shared, nk_cross_metric_t metric,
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
        nk_dots_u4_multiply_cdna3_(accumulators->sums, a_fragments, b_fragments);
    }
    return 1;
}

/** The GEMM of one 128 × 128 output tile of U4 inputs on 64-lane wavefronts, streaming
 *  128-byte slabs through two swizzled stages: each slab's global loads land in registers
 *  while the previous slab multiplies, then go to the stage no wavefront is reading, so one
 *  barrier a slab suffices. */
NUMKONG_DEVICE void nk_cross_tile_u4_cdna3_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    __shared__ __attribute__((aligned(16))) nk_cross_shared_cdna3_t shared;

    nk_cross_accumulators_cdna3_t accumulators;
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The last run's epilogue or slab still reads the stages this run's first slab refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_u4_cdna3_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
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

#pragma endregion Tiles

#if NUMKONG_TARGET_CDNA3
#if NUMKONG_FAMILY_DOTS

#pragma region BF16

#if NUMKONG_DTYPE_BF16
/** Rescans the norms of a BF16 pack near F32's range, after the pack kernel wrote them. */
static __global__ void __launch_bounds__(nk_cross_pack_threads_simt_k, 1)
    nk_dots_pack_bf16_cdna3_finish_kernel_(nk_byte_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t,
                                           nk_size_t b_stride, nk_byte_t *b_packed, nk_size_t columns_begin,
                                           nk_size_t columns_end, nk_size_t depth_values_padded) {
    nk_cross_pack_finish_bf16_simt_(b, column_count, depth, b_stride, b_packed, columns_begin, columns_end,
                                    depth_values_padded);
}
nk_define_cross_pack_rocm_(bf16, cdna3, bf16, bf16, nk_load_b8_simt_, /*norm_value_type=*/f32, nk_bf16_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1,
                           (void const *)nk_dots_pack_bf16_cdna3_finish_kernel_)
nk_define_cross_pack_transposed_simt_(bf16, cdna3, /*depth_simd_dimensions=*/8,
                                      (void const *)nk_dots_pack_bf16_cdna3_finish_kernel_, rocm)
nk_define_cross_rocm_(dot, bf16, cdna3, cdna3, bf16, bf16, f32, /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_cross_pack_rocm_(f16, cdna3, f16, f16, nk_load_b8_simt_, /*norm_value_type=*/f32, nk_f16_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_pack_transposed_simt_(f16, cdna3, /*depth_simd_dimensions=*/8, NUMKONG_NULL, rocm)
nk_define_cross_rocm_(dot, f16, cdna3, cdna3, f16, f16, f32, /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

#pragma endregion F16

#pragma region Float8, Float6 and Float4

#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_rocm_(e5m2, cdna3, e5m2, e5m2, nk_load_b8_simt_, f32, nk_e5m2_lane_sumsq_rocm_, 16, 1,
                           NUMKONG_NULL)
nk_define_cross_rocm_(dot, e5m2, cdna3, e5m2_cdna3, e5m2, e5m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_rocm_(e4m3, cdna3, e4m3, e4m3, nk_load_b8_simt_, f32, nk_e4m3_lane_sumsq_rocm_, 16, 1,
                           NUMKONG_NULL)
nk_define_cross_rocm_(dot, e4m3, cdna3, e4m3_cdna3, e4m3, e4m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_rocm_(e3m2, cdna3, e3m2, e3m2, nk_load_b8_simt_, f32, nk_e3m2_lane_sumsq_rocm_, 16, 1,
                           NUMKONG_NULL)
nk_define_cross_rocm_(dot, e3m2, cdna3, e3m2_cdna3, e3m2, e3m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_rocm_(e2m3, cdna3, e2m3, e2m3, nk_load_b8_simt_, f32, nk_e2m3_lane_sumsq_rocm_, 16, 1,
                           NUMKONG_NULL)
nk_define_cross_rocm_(dot, e2m3, cdna3, e2m3_cdna3, e2m3, e2m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_cross_pack_rocm_(e2m1, cdna3, e2m1x2, e2m1x2, nk_load_b8_simt_, f32, nk_e2m1_lane_sumsq_rocm_, 32, 2,
                           NUMKONG_NULL)
nk_define_cross_rocm_(dot, e2m1, cdna3, e2m1_cdna3, e2m1x2, e2m1x2, f32, 32, 2)
#endif

#pragma endregion Float8, Float6 and Float4

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_cross_pack_rocm_(i8, cdna3, i8, i8, nk_load_b8_simt_, /*norm_value_type=*/u32, nk_i8_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, i8, cdna3, cdna3, i8, i8, i32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion I8

#pragma region I4

#if NUMKONG_DTYPE_I4
nk_define_cross_pack_rocm_(i4, cdna3, i4x2, i4x2, nk_load_b8_simt_, /*norm_value_type=*/u32, nk_i4_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, i4, cdna3, cdna3, i4x2, i4x2, i32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion I4

#pragma region U8

#if NUMKONG_DTYPE_U8
nk_define_cross_pack_rocm_(u8, cdna3, u8, u8, nk_load_b8_simt_, /*norm_value_type=*/u32, nk_u8_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, u8, cdna3, cdna3, u8, u8, u32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion U8

#pragma region U4

#if NUMKONG_DTYPE_U4
nk_define_cross_pack_rocm_(u4, cdna3, u4x2, u4x2, nk_load_b8_simt_, /*norm_value_type=*/u32, nk_u4_lane_sumsq_rocm_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, u4, cdna3, cdna3, u4x2, u4x2, u32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion U4

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_rocm_(nvfp4, cdna3, e2m1x2, e2m1x2, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_nvfp4_rocm_, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, nvfp4, cdna3, nvfp4_cdna3, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion NVFP4

#pragma region MX

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_rocm_(mxfp4, cdna3, e2m1x2, e2m1x2, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp4_rocm_, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp4, cdna3, mxfp4_cdna3, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_rocm_(mxfp6e2m3, cdna3, e2m3, e2m3, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp6e2m3_rocm_, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp6e2m3, cdna3, mxfp6e2m3_cdna3, e2m3, e2m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_rocm_(mxfp6e3m2, cdna3, e3m2, e3m2, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp6e3m2_rocm_, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp6e3m2, cdna3, mxfp6e3m2_cdna3, e3m2, e3m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_rocm_(mxfp8e4m3, cdna3, e4m3, e4m3, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp8e4m3_rocm_, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp8e4m3, cdna3, mxfp8e4m3_cdna3, e4m3, e4m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_rocm_(mxfp8e5m2, cdna3, e5m2, e5m2, nk_load_b8_simt_, /*norm_value_type=*/cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp8e5m2_rocm_, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp8e5m2, cdna3, mxfp8e5m2_cdna3, e5m2, e5m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MX
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_CDNA3

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_CDNA3_
#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_DOTS_CDNA3_CUH
