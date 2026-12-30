/**
 *  @file include/numkong/dots/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief The @c rocm baseline of batched dot products: its F64 and B32 tiles over the portable
 *      stages of <tt>dots/simt.cuh</tt>, the pack and tile launches, the generators every ROCm capability
 *      instantiates its exports with, and the baseline exports.
 *
 *  AMD stages depth in F16 pairs and nibbles as packed. Every ROCm device runs @c v_dot4_u32_u8,
 *  @c v_dot8_u32_u4 and @c v_perm_b32, but MI400 lacks CDNA's F16 pair dot and spells the signed
 *  byte dots differently, so the baseline folds those portably and <tt>cdna3.cuh</tt> adds CDNA's.
 *
 *  @sa include/numkong/dots/simt.cuh
 *  @sa include/numkong/dots/cuda.cuh
 *  @sa include/numkong/dots/cdna3.cuh
 */
#ifndef NUMKONG_DOTS_ROCM_CUH
#define NUMKONG_DOTS_ROCM_CUH

#if NUMKONG_ARCH_ROCM_

#include "numkong/rocm.cuh"      // `nk_memory_accessible_rocm_`
#include "numkong/dots/simt.cuh" // `nk_dots_tile_arguments_t`

#if defined(__cplusplus)
extern "C" {
#endif

/** Adds both F16 products of @p a and @p b to @p sum, each exact in F32, low pair first. */
NUMKONG_DEVICE nk_f32_t nk_dot_f16x2_rocm_(nk_u32_t a, nk_u32_t b, nk_f32_t sum) {
    nk_f32_t const a_low = __half2float(__ushort_as_half((unsigned short)(a & 0xFFFFu)));
    nk_f32_t const b_low = __half2float(__ushort_as_half((unsigned short)(b & 0xFFFFu)));
    nk_f32_t const a_high = __half2float(__ushort_as_half((unsigned short)(a >> 16)));
    nk_f32_t const b_high = __half2float(__ushort_as_half((unsigned short)(b >> 16)));
    return __fmaf_rn(a_high, b_high, __fmaf_rn(a_low, b_low, sum));
}

/** A column's F32 norm from each of 32 lanes' F32 shares. */
NUMKONG_DEVICE nk_f32_t nk_dots_pack_merge_f32_rocm_(nk_f32_t share) {
    for (unsigned offset = 16; offset != 0; offset >>= 1) share += nk_shuffle_xor_f32_rocm_(share, offset);
    return share;
}

/** A column's U32 norm from each of 32 lanes' exact shares, truncated like the serial backends'. */
NUMKONG_DEVICE nk_u32_t nk_dots_pack_merge_u32_rocm_(nk_u64_t share) {
    for (unsigned offset = 16; offset != 0; offset >>= 1) share += nk_shuffle_xor_u64_rocm_(share, offset);
    return (nk_u32_t)share;
}

nk_define_dots_norms_simt_(rocm)
nk_define_dots_tile_baseline_simt_(rocm)
nk_define_dots_block_scaled_simt_(rocm)

#pragma region Instructions

/** Adds the four unsigned byte products of @p a and @p b to @p sum with @c v_dot4_u32_u8 . */
NUMKONG_DEVICE nk_u32_t nk_dot_u8x4_rocm_(nk_u32_t a, nk_u32_t b, nk_u32_t sum) {
    return __builtin_amdgcn_udot4(a, b, sum, 0);
}

/** Adds the eight unsigned nibble products of @p a and @p b to @p sum with @c v_dot8_u32_u4 . */
NUMKONG_DEVICE nk_u32_t nk_dot_u4x8_rocm_(nk_u32_t a, nk_u32_t b, nk_u32_t sum) {
    return __builtin_amdgcn_udot8(a, b, sum, 0);
}

/** Adds the four signed byte products of @p a and @p b to @p sum through the portable fold, as CDNA
 *  and MI400 spell the signed dot differently. */
NUMKONG_DEVICE nk_i32_t nk_dot_i8x4_rocm_(nk_u32_t a, nk_u32_t b, nk_i32_t sum) { return nk_dot_i8x4_simt_(a, b, sum); }

/** Adds the eight signed nibble products of @p a and @p b to @p sum through the portable fold, as
 *  CDNA and MI400 spell the signed dot differently. */
NUMKONG_DEVICE nk_i32_t nk_dot_i4x8_rocm_(nk_u32_t a, nk_u32_t b, nk_i32_t sum) { return nk_dot_i4x8_simt_(a, b, sum); }

/** Byte @c i of the result is byte @c selector.u8[i] of the 8 bytes @p high : @p low, as
 *  @c v_perm_b32 picks them. */
NUMKONG_DEVICE nk_u32_t nk_byte_permute_rocm_(nk_u32_t high, nk_u32_t low, nk_u32_t selector) {
    return __builtin_amdgcn_perm(high, low, selector);
}

#pragma endregion Instructions

/*  The baseline tiles over the portable stages, which fold, merge and round through AMD's
 *  instructions. */
#pragma region Baseline Tiles

/** Restores the two resident blocks per compute unit of the baseline before the piece loop. */
enum { nk_dots_blocks_rocm_k = 2 };

/** Merges the running sum of lane <tt>lane ^ offset</tt> into this one, through TwoSum. */
NUMKONG_DEVICE void nk_dots_merge_lanes_f64_rocm_(unsigned offset, nk_f64_t *sum, nk_f64_t *compensation) {
    nk_f64_t const other_sum = nk_shuffle_xor_f64_rocm_(*sum, offset);
    nk_f64_t const other_compensation = nk_shuffle_xor_f64_rocm_(*compensation, offset);
    nk_f64_t const total = nk_f64_add_rn_rocm_(*sum, other_sum), virtual_addend = nk_f64_sub_rn_rocm_(total, *sum);
    nk_f64_t const augend_error = nk_f64_sub_rn_rocm_(*sum, nk_f64_sub_rn_rocm_(total, virtual_addend));
    nk_f64_t const sum_error = nk_f64_add_rn_rocm_(augend_error, nk_f64_sub_rn_rocm_(other_sum, virtual_addend));
    *sum = total;
    *compensation = nk_f64_add_rn_rocm_(nk_f64_add_rn_rocm_(*compensation, other_compensation), sum_error);
}

/** Loads this thread's 4 rows of A and 4 columns of B at slab position @p offset. */
NUMKONG_DEVICE void nk_dots_load_values_f64_rocm_(nk_f64_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                  nk_f64_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                  unsigned offset, nk_f64_t a_values[nk_dots_thread_tile_simt_k],
                                                  nk_f64_t b_values[nk_dots_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned step = 0; step != nk_dots_thread_tile_simt_k; ++step)
        a_values[step] = a_slab[offset][thread_row + nk_dots_grid_side_simt_k * step],
        b_values[step] = b_slab[offset][thread_column + nk_dots_grid_side_simt_k * step];
}

/** Folds one staged slab into this thread's F64 sums and their compensations, through Dot2. */
NUMKONG_DEVICE void nk_dots_update_slab_f64_rocm_(
    nk_f64_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_f64_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_f64_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
    nk_f64_t compensations[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
#pragma unroll nk_dots_slab_simt_k
    for (unsigned offset = 0; offset != nk_dots_slab_simt_k; ++offset) {
        nk_f64_t a_values[nk_dots_thread_tile_simt_k], b_values[nk_dots_thread_tile_simt_k];
        nk_dots_load_values_f64_rocm_(a_slab, b_slab, offset, a_values, b_values);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                nk_dot2_f64_rocm_(&sums[row_step][column_step], &compensations[row_step][column_step],
                                  a_values[row_step], b_values[column_step]);
    }
}

/** Adds the squares of the values this thread staged into the running Dot2 norms of its rows of A,
 *  and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_dots_stage_norms_f64_rocm_(nk_diagonal_band_t band,
                                                  nk_f64_t const a_values[nk_dots_loads_simt_k],
                                                  nk_f64_t const b_values[nk_dots_loads_simt_k],
                                                  nk_f64_t a_norms[nk_dots_loads_simt_k][2],
                                                  nk_f64_t b_norms[nk_dots_loads_simt_k][2]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        nk_dot2_f64_rocm_(&a_norms[step][0], &a_norms[step][1], a_values[step], a_values[step]);
        if (nk_dots_symmetric_simt_(band))
            nk_dot2_f64_rocm_(&b_norms[step][0], &b_norms[step][1], b_values[step], b_values[step]);
    }
}

/** Merges the Dot2 norms of the threads staging each row, rounds them and publishes them. */
NUMKONG_DEVICE void nk_dots_publish_norms_f64_rocm_(nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_size_t first_column, nk_f64_t a_norms[nk_dots_loads_simt_k][2],
                                                    nk_f64_t b_norms[nk_dots_loads_simt_k][2],
                                                    nk_f64_t norms[2][nk_dots_tile_simt_k]) {
    nk_f64_t a_rounded[nk_dots_loads_simt_k], b_rounded[nk_dots_loads_simt_k];
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
#pragma unroll nk_dots_slab_log2_simt_k
        for (unsigned level = 0; level != nk_dots_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_dots_slab_simt_k >> (level + 1);
            nk_dots_merge_lanes_f64_rocm_(offset, &a_norms[step][0], &a_norms[step][1]);
            if (nk_dots_symmetric_simt_(band))
                nk_dots_merge_lanes_f64_rocm_(offset, &b_norms[step][0], &b_norms[step][1]);
        }
        a_rounded[step] = nk_f64_compensated_sum_rocm_(a_norms[step][0], a_norms[step][1]);
        b_rounded[step] = nk_f64_compensated_sum_rocm_(b_norms[step][0], b_norms[step][1]);
    }
    nk_dots_publish_norms_f64_simt_(band, arguments, first_column, a_rounded, b_rounded, norms);
}

/** Shared memory of an F64 baseline tile: one staged slab of A and of B, and the tile's published
 *  norms of its rows and columns. */
typedef struct {
    // One extra column breaks the 64-element stride that would put a slab's stores on one bank.
    nk_f64_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1];
    nk_f64_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1];
    nk_f64_t norms[2][nk_dots_tile_simt_k];
} nk_dots_shared_f64_rocm_t;

/** An F64 baseline thread's Dot2 sums with their compensations, and the Dot2 norms of the rows and
 *  columns it stages. */
typedef struct {
    nk_f64_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k];
    nk_f64_t compensations[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k];
    nk_f64_t a_norms[nk_dots_loads_simt_k][2], b_norms[nk_dots_loads_simt_k][2];
} nk_dots_accumulators_f64_rocm_t;

/** Walks @p piece of an F64 tile into the rounded sums of @p accumulators , always a whole tile,
 *  with the squared norms a metric takes into @p shared , and the first row and column into
 *  @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_f64_rocm_(nk_dots_shared_f64_rocm_t *shared, nk_dots_metric_t metric,
                                                   nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                   nk_dots_piece_t piece, nk_dots_accumulators_f64_rocm_t *accumulators,
                                                   nk_dots_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    nk_dots_accumulators_f64_rocm_t const cleared = {{{0}}};
    *accumulators = cleared;
    for (nk_size_t slab = 0; slab < arguments->depth; slab += nk_dots_slab_simt_k) {
        nk_f64_t a_values[nk_dots_loads_simt_k], b_values[nk_dots_loads_simt_k];
        nk_dots_stage_slab_f64_simt_(arguments, first_row, first_column, slab, shared->a_slab, shared->b_slab, a_values,
                                     b_values);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_f64_rocm_(band, a_values, b_values, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_f64_rocm_(shared->a_slab, shared->b_slab, accumulators->sums, accumulators->compensations);
        __syncthreads();
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_f64_rocm_(band, arguments, first_column, accumulators->a_norms, accumulators->b_norms,
                                        shared->norms);
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
            accumulators->sums[row_step][column_step] = nk_f64_compensated_sum_rocm_(
                accumulators->sums[row_step][column_step], accumulators->compensations[row_step][column_step]);
    return 1;
}

/** The GEMM of one 64 × 64 output tile of F64 inputs, summed in Dot2. */
NUMKONG_DEVICE void nk_dots_tile_f64_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                           nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_f64_rocm_t shared;
    nk_dots_accumulators_f64_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_f64_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position))
            continue;
        nk_dots_store_tile_f64_simt_(band, metric, arguments, position.first_row, position.first_column,
                                     accumulators.sums, shared.norms);
    }
}

/** Merges the F64 norms of the threads staging each row across its lanes. */
NUMKONG_DEVICE void nk_dots_merge_norms_f64_rocm_(nk_diagonal_band_t band, nk_f64_t a_norms[nk_dots_loads_simt_k],
                                                  nk_f64_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step)
#pragma unroll nk_dots_slab_log2_simt_k
        for (unsigned level = 0; level != nk_dots_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_dots_slab_simt_k >> (level + 1);
            a_norms[step] = nk_f64_add_rn_rocm_(a_norms[step], nk_shuffle_xor_f64_rocm_(a_norms[step], offset));
            if (nk_dots_symmetric_simt_(band))
                b_norms[step] = nk_f64_add_rn_rocm_(b_norms[step], nk_shuffle_xor_f64_rocm_(b_norms[step], offset));
        }
}

/** Shared memory of an F32 baseline tile: one staged slab of A and of B split into mantissas and
 *  exponents, and the tile's published norms of its rows and columns. */
typedef struct {
    // One extra column breaks the 64-element stride that would put a slab's stores on one bank.
    nk_dots_parts_f32_simt_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1];
    nk_dots_parts_f32_simt_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1];
    nk_f64_t norms[2][nk_dots_tile_simt_k];
} nk_dots_shared_f32_rocm_t;

/** An F32 baseline thread's anchored I64 sums and norms, and the F64 ones they flush into. */
typedef struct {
    nk_dots_anchored_i64_simt_t anchored[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k];
    nk_dots_anchored_i64_simt_t a_anchored_norms[nk_dots_loads_simt_k], b_anchored_norms[nk_dots_loads_simt_k];
    nk_f64_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k];
    nk_f64_t a_norms[nk_dots_loads_simt_k], b_norms[nk_dots_loads_simt_k];
} nk_dots_accumulators_f32_rocm_t;

/** Walks @p piece of an F32 tile into the F64 sums of @p accumulators , always a whole tile, with
 *  the squared norms a metric takes into @p shared , and the first row and column into
 *  @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_f32_rocm_(nk_dots_shared_f32_rocm_t *shared, nk_dots_metric_t metric,
                                                   nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                   nk_dots_piece_t piece, nk_dots_accumulators_f32_rocm_t *accumulators,
                                                   nk_dots_tile_position_t *position) {
    nk_size_t const flush_slabs = (nk_size_t)nk_dots_anchored_flush_terms_simt_k / nk_dots_slab_simt_k;
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    nk_dots_accumulators_f32_rocm_t const cleared = {{{{0}}}};
    *accumulators = cleared;
    int nonfinite = 0;
    for (nk_size_t slab = 0; slab < arguments->depth; slab += nk_dots_slab_simt_k) {
        nk_dots_parts_f32_simt_t a_parts[nk_dots_loads_simt_k], b_parts[nk_dots_loads_simt_k];
        nk_dots_stage_slab_parts_f32_simt_(arguments, first_row, first_column, slab, shared->a_slab, shared->b_slab,
                                           a_parts, b_parts, &nonfinite);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_update_norms_anchored_f32_simt_(band, a_parts, b_parts, accumulators->a_anchored_norms,
                                                    accumulators->b_anchored_norms);
        __syncthreads();
        nk_dots_update_slab_anchored_f32_simt_(shared->a_slab, shared->b_slab, accumulators->anchored);
        __syncthreads();
        if (slab / nk_dots_slab_simt_k % flush_slabs == flush_slabs - 1)
            nk_dots_flush_tile_anchored_i64_simt_(accumulators->anchored, accumulators->sums,
                                                  accumulators->a_anchored_norms, accumulators->b_anchored_norms,
                                                  accumulators->a_norms, accumulators->b_norms);
    }
    nk_dots_flush_tile_anchored_i64_simt_(accumulators->anchored, accumulators->sums, accumulators->a_anchored_norms,
                                          accumulators->b_anchored_norms, accumulators->a_norms, accumulators->b_norms);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_merge_norms_f64_rocm_(band, accumulators->a_norms, accumulators->b_norms);
    if (__syncthreads_or(nonfinite))
        nk_dots_refold_tile_f32_simt_(band, arguments, first_row, first_column, accumulators->sums,
                                      accumulators->a_norms, accumulators->b_norms);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_f64_simt_(band, arguments, first_column, accumulators->a_norms, accumulators->b_norms,
                                        shared->norms);
    return 1;
}

/** The GEMM of one 64 × 64 output tile of F32 inputs: exact mantissa products summed in anchored
 *  I64 and flushed into F64 every 128 terms, norms alike, while a tile holding Inf or NaN refolds
 *  in plain F64. */
NUMKONG_DEVICE void nk_dots_tile_f32_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                           nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_f32_rocm_t shared;
    nk_dots_accumulators_f32_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_f32_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position))
            continue;
        nk_dots_store_tile_f64_simt_(band, metric, arguments, position.first_row, position.first_column,
                                     accumulators.sums, shared.norms);
    }
}

/** Loads this thread's 4 words of A and 4 of B at slab position @p offset. */
NUMKONG_DEVICE void nk_dots_load_words_b32_rocm_(nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                 nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
                                                 unsigned offset, nk_u32_t a_words[nk_dots_thread_tile_simt_k],
                                                 nk_u32_t b_words[nk_dots_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned step = 0; step != nk_dots_thread_tile_simt_k; ++step)
        a_words[step] = a_slab[offset][thread_row + nk_dots_grid_side_simt_k * step],
        b_words[step] = b_slab[offset][thread_column + nk_dots_grid_side_simt_k * step];
}

/** Adds lane <tt>lane ^ offset</tt>'s sums of the norms into this one in F32. */
NUMKONG_DEVICE void nk_dots_merge_norms_f32_rocm_(nk_diagonal_band_t band, nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                  nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step)
#pragma unroll nk_dots_slab_log2_simt_k
        for (unsigned level = 0; level != nk_dots_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_dots_slab_simt_k >> (level + 1);
            a_norms[step].f += nk_shuffle_xor_f32_rocm_(a_norms[step].f, offset);
            if (nk_dots_symmetric_simt_(band)) b_norms[step].f += nk_shuffle_xor_f32_rocm_(b_norms[step].f, offset);
        }
}

/** Adds lane <tt>lane ^ offset</tt>'s sums of the norms into this one, wrapping. */
NUMKONG_DEVICE void nk_dots_merge_norms_u32_rocm_(nk_diagonal_band_t band, nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                  nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step)
#pragma unroll nk_dots_slab_log2_simt_k
        for (unsigned level = 0; level != nk_dots_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_dots_slab_simt_k >> (level + 1);
            a_norms[step].u += nk_shuffle_xor_u32_rocm_(a_norms[step].u, offset);
            if (nk_dots_symmetric_simt_(band)) b_norms[step].u += nk_shuffle_xor_u32_rocm_(b_norms[step].u, offset);
        }
}

/** Zeroes this thread's 32-bit sums and the norms of the lines it stages, as a tile opens. */
NUMKONG_DEVICE void nk_dots_tile_clear_rocm_(nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
                                             nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                             nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
            sums[row_step][column_step].u = 0;
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) a_norms[step].u = 0, b_norms[step].u = 0;
}

/** Zeroes this thread's F32 totals of a block-scaled tile, as a tile opens. */
NUMKONG_DEVICE void nk_dots_tile_clear_totals_rocm_(
    nk_f32_t totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
            totals[row_step][column_step] = 0;
}

/** Writes the 32-bit sums of a cut piece into its @p slot , in rows of the tile, then the merged
 *  norms of the rows, and of the columns, that this thread publishes, for a join to add up. */
NUMKONG_DEVICE void nk_dots_tile_store_slot_rocm_(
    nk_byte_t *slot, nk_fui32_t const sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k],
    nk_fui32_t const a_norms[nk_dots_loads_simt_k], nk_fui32_t const b_norms[nk_dots_loads_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
    nk_fui32_t *partials = (nk_fui32_t *)slot, *norms = partials + nk_dots_tile_simt_k * nk_dots_tile_simt_k;
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
            partials[(thread_row + nk_dots_grid_side_simt_k * row_step) * nk_dots_tile_simt_k + thread_column +
                     nk_dots_grid_side_simt_k * column_step] = sums[row_step][column_step];
    if (threadIdx.x % nk_dots_slab_simt_k) return;
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        unsigned const tile_row = threadIdx.x / nk_dots_slab_simt_k +
                                  step * (nk_dots_threads_simt_k / nk_dots_slab_simt_k);
        norms[tile_row] = a_norms[step], norms[nk_dots_tile_simt_k + tile_row] = b_norms[step];
    }
}

/** Adds the squares of the staged F32 words, one FMA each into the running norms of this thread's
 *  rows of A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_dots_stage_norms_f32x1_rocm_(nk_diagonal_band_t band,
                                                    nk_u32_t const a_words[nk_dots_loads_simt_k],
                                                    nk_u32_t const b_words[nk_dots_loads_simt_k],
                                                    nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                    nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        a_norms[step].f = __fmaf_rn(__uint_as_float(a_words[step]), __uint_as_float(a_words[step]), a_norms[step].f);
        if (nk_dots_symmetric_simt_(band))
            b_norms[step].f = __fmaf_rn(__uint_as_float(b_words[step]), __uint_as_float(b_words[step]),
                                        b_norms[step].f);
    }
}

/** Folds one staged slab of F32 words, one FMA each into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_dots_update_slab_f32x1_rocm_(
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
#pragma unroll nk_dots_slab_simt_k
    for (unsigned offset = 0; offset != nk_dots_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_dots_thread_tile_simt_k], b_words[nk_dots_thread_tile_simt_k];
        nk_dots_load_words_b32_rocm_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step].f = __fmaf_rn(__uint_as_float(a_words[row_step]),
                                                          __uint_as_float(b_words[column_step]),
                                                          sums[row_step][column_step].f);
    }
}

/** Adds the squares of the staged F16 pairs, one portable dot2 each, as MI400 has no
 * @c v_dot2_f32_f16, into the running norms of this thread's rows of A, and for a Gram
 * matrix of B. */
NUMKONG_DEVICE void nk_dots_stage_norms_f16x2_rocm_(nk_diagonal_band_t band,
                                                    nk_u32_t const a_words[nk_dots_loads_simt_k],
                                                    nk_u32_t const b_words[nk_dots_loads_simt_k],
                                                    nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                    nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        a_norms[step].f = nk_dot_f16x2_rocm_(a_words[step], a_words[step], a_norms[step].f);
        if (nk_dots_symmetric_simt_(band))
            b_norms[step].f = nk_dot_f16x2_rocm_(b_words[step], b_words[step], b_norms[step].f);
    }
}

/** Folds one staged slab of F16 pairs, one portable dot2 each, as MI400 has no @c v_dot2_f32_f16,
 * into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_dots_update_slab_f16x2_rocm_(
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
#pragma unroll nk_dots_slab_simt_k
    for (unsigned offset = 0; offset != nk_dots_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_dots_thread_tile_simt_k], b_words[nk_dots_thread_tile_simt_k];
        nk_dots_load_words_b32_rocm_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step].f = nk_dot_f16x2_rocm_(a_words[row_step], b_words[column_step],
                                                                   sums[row_step][column_step].f);
    }
}

/** Adds the squares of the staged signed byte quads into the running norms of this thread's rows of
 *  A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_dots_stage_norms_i8x4_rocm_(nk_diagonal_band_t band,
                                                   nk_u32_t const a_words[nk_dots_loads_simt_k],
                                                   nk_u32_t const b_words[nk_dots_loads_simt_k],
                                                   nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                   nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        a_norms[step].i = nk_dot_i8x4_rocm_(a_words[step], a_words[step], a_norms[step].i);
        if (nk_dots_symmetric_simt_(band))
            b_norms[step].i = nk_dot_i8x4_rocm_(b_words[step], b_words[step], b_norms[step].i);
    }
}

/** Folds one staged slab of signed byte quads into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_dots_update_slab_i8x4_rocm_(
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
#pragma unroll nk_dots_slab_simt_k
    for (unsigned offset = 0; offset != nk_dots_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_dots_thread_tile_simt_k], b_words[nk_dots_thread_tile_simt_k];
        nk_dots_load_words_b32_rocm_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step].i = nk_dot_i8x4_rocm_(a_words[row_step], b_words[column_step],
                                                                  sums[row_step][column_step].i);
    }
}

/** Adds the squares of the staged unsigned byte quads into the running norms of this thread's rows
 *  of A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_dots_stage_norms_u8x4_rocm_(nk_diagonal_band_t band,
                                                   nk_u32_t const a_words[nk_dots_loads_simt_k],
                                                   nk_u32_t const b_words[nk_dots_loads_simt_k],
                                                   nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                   nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        a_norms[step].u = nk_dot_u8x4_rocm_(a_words[step], a_words[step], a_norms[step].u);
        if (nk_dots_symmetric_simt_(band))
            b_norms[step].u = nk_dot_u8x4_rocm_(b_words[step], b_words[step], b_norms[step].u);
    }
}

/** Folds one staged slab of unsigned byte quads into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_dots_update_slab_u8x4_rocm_(
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
#pragma unroll nk_dots_slab_simt_k
    for (unsigned offset = 0; offset != nk_dots_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_dots_thread_tile_simt_k], b_words[nk_dots_thread_tile_simt_k];
        nk_dots_load_words_b32_rocm_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step].u = nk_dot_u8x4_rocm_(a_words[row_step], b_words[column_step],
                                                                  sums[row_step][column_step].u);
    }
}

/** Adds the squares of the staged signed nibble octets into the running norms of this thread's rows
 *  of A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_dots_stage_norms_i4x8_rocm_(nk_diagonal_band_t band,
                                                   nk_u32_t const a_words[nk_dots_loads_simt_k],
                                                   nk_u32_t const b_words[nk_dots_loads_simt_k],
                                                   nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                   nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        a_norms[step].i = nk_dot_i4x8_rocm_(a_words[step], a_words[step], a_norms[step].i);
        if (nk_dots_symmetric_simt_(band))
            b_norms[step].i = nk_dot_i4x8_rocm_(b_words[step], b_words[step], b_norms[step].i);
    }
}

/** Folds one staged slab of signed nibble octets into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_dots_update_slab_i4x8_rocm_(
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
#pragma unroll nk_dots_slab_simt_k
    for (unsigned offset = 0; offset != nk_dots_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_dots_thread_tile_simt_k], b_words[nk_dots_thread_tile_simt_k];
        nk_dots_load_words_b32_rocm_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step].i = nk_dot_i4x8_rocm_(a_words[row_step], b_words[column_step],
                                                                  sums[row_step][column_step].i);
    }
}

/** Adds the squares of the staged unsigned nibble octets into the running norms of this thread's
 *  rows of A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_dots_stage_norms_u4x8_rocm_(nk_diagonal_band_t band,
                                                   nk_u32_t const a_words[nk_dots_loads_simt_k],
                                                   nk_u32_t const b_words[nk_dots_loads_simt_k],
                                                   nk_fui32_t a_norms[nk_dots_loads_simt_k],
                                                   nk_fui32_t b_norms[nk_dots_loads_simt_k]) {
#pragma unroll nk_dots_loads_simt_k
    for (unsigned step = 0; step != nk_dots_loads_simt_k; ++step) {
        a_norms[step].u = nk_dot_u4x8_rocm_(a_words[step], a_words[step], a_norms[step].u);
        if (nk_dots_symmetric_simt_(band))
            b_norms[step].u = nk_dot_u4x8_rocm_(b_words[step], b_words[step], b_norms[step].u);
    }
}

/** Folds one staged slab of unsigned nibble octets into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_dots_update_slab_u4x8_rocm_(
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
#pragma unroll nk_dots_slab_simt_k
    for (unsigned offset = 0; offset != nk_dots_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_dots_thread_tile_simt_k], b_words[nk_dots_thread_tile_simt_k];
        nk_dots_load_words_b32_rocm_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step].u = nk_dot_u4x8_rocm_(a_words[row_step], b_words[column_step],
                                                                  sums[row_step][column_step].u);
    }
}

/** Shared memory of a baseline tile of 32-bit words: one staged slab of A and of B, and the tile's
 *  published norms of its rows and columns. */
typedef struct {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1];
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1];
    nk_fui32_t norms[2][nk_dots_tile_simt_k];
} nk_dots_shared_rocm_t;

/** A baseline thread's 32-bit sums and the running norms of the rows and columns it stages. */
typedef struct {
    nk_fui32_t sums[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k];
    nk_fui32_t a_norms[nk_dots_loads_simt_k], b_norms[nk_dots_loads_simt_k];
} nk_dots_accumulators_rocm_t;

/** Walks @p piece of a BF16 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_bf16_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                    nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                    nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_f32x1_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_bf16_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_bf16_f32x1_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_f32x1_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_f32x1_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of BF16 inputs, folding f32x1 words. */
NUMKONG_DEVICE void nk_dots_tile_bf16_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                            nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_bf16_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_recompute_norms_bf16_simt_(band, arguments, first_row, first_column, accumulators.a_norms,
                                               accumulators.b_norms);
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums, shared.norms);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_recompute_tile_bf16_rocm_(band, metric, arguments, first_row, first_column, nk_dots_tile_simt_k,
                                              shared.norms[0], shared.norms[1]);
    }
}

/** Walks @p piece of a F16 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_f16_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                   nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                   nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                   nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_u32_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_f16_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                           shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_f16x2_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_f16x2_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of F16 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_dots_tile_f16_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                           nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_f16_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a E5M2 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_e5m2_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                    nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                    nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e5m2_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e5m2_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_f16x2_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_f16x2_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of E5M2 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_dots_tile_e5m2_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                            nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_e5m2_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a E4M3 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_e4m3_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                    nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                    nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e4m3_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e4m3_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_f16x2_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_f16x2_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of E4M3 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_dots_tile_e4m3_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                            nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_e4m3_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a E3M2 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_e3m2_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                    nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                    nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e3m2_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e3m2_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_f16x2_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_f16x2_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of E3M2 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_dots_tile_e3m2_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                            nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_e3m2_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a E2M3 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_e2m3_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                    nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                    nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e2m3_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e2m3_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_f16x2_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_f16x2_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of E2M3 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_dots_tile_e2m3_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                            nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_e2m3_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a E2M1 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_e2m1_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                    nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                    nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                    nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_f16x2_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_e2m1x2_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_f16x2_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_f16x2_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of E2M1 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_dots_tile_e2m1_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                            nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_e2m1_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_f32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a I8 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_i8_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                  nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                  nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                  nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_b8x4_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_u32_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_i8_b8x4_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                         shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_i8x4_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_i8x4_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of I8 inputs, folding i8x4 words. */
NUMKONG_DEVICE void nk_dots_tile_i8_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                          nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_i8_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_u32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_integer_simt_(nk_dots_norm_i32_k, band, metric, arguments, first_row, first_column,
                                         accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a U8 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_u8_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                  nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                  nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                  nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_b8x4_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_u32_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_u8_b8x4_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                         shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_u8x4_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_u8x4_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of U8 inputs, folding u8x4 words. */
NUMKONG_DEVICE void nk_dots_tile_u8_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                          nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_u8_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_u32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_integer_simt_(nk_dots_norm_u32_k, band, metric, arguments, first_row, first_column,
                                         accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a I4 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_i4_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                  nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                  nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                  nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_b4x8_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_u32_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_i4_b4x8_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                         shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_i4x8_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_i4x8_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of I4 inputs, folding i4x8 words. */
NUMKONG_DEVICE void nk_dots_tile_i4_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                          nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_i4_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_u32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_integer_simt_(nk_dots_norm_i32_k, band, metric, arguments, first_row, first_column,
                                         accumulators.sums, shared.norms);
    }
}

/** Walks @p piece of a U4 tile into the sums of @p accumulators and the running norms of the rows
 *  and columns this thread stages, clearing both when the piece opens its tile, and the first row
 *  and column into @p position . @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_u4_rocm_(nk_dots_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                  nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                  nk_dots_piece_t piece, nk_dots_accumulators_rocm_t *accumulators,
                                                  nk_dots_tile_position_t *position) {
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_dots_dimensions_b4x8_simt_k);
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_u32_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) nk_dots_tile_clear_rocm_(accumulators->sums, accumulators->a_norms, accumulators->b_norms);
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_u4_b4x8_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                         shared->b_slab, a_words, b_words);
        if (metric != nk_dots_metric_dot_k)
            nk_dots_stage_norms_u4x8_rocm_(band, a_words, b_words, accumulators->a_norms, accumulators->b_norms);
        __syncthreads();
        nk_dots_update_slab_u4x8_rocm_(shared->a_slab, shared->b_slab, accumulators->sums);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of U4 inputs, folding u4x8 words. */
NUMKONG_DEVICE void nk_dots_tile_u4_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                          nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_shared_rocm_t shared;
    nk_dots_accumulators_rocm_t accumulators;
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_u4_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        if (metric != nk_dots_metric_dot_k)
            nk_dots_merge_norms_u32_rocm_(band, accumulators.a_norms, accumulators.b_norms);
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_dots_tile_store_slot_rocm_(slot, accumulators.sums, accumulators.a_norms, accumulators.b_norms);
            continue;
        }
        if (metric != nk_dots_metric_dot_k) {
            nk_dots_publish_norms_b32_simt_(band, arguments, first_column, accumulators.a_norms, accumulators.b_norms,
                                            shared.norms);
        }
        nk_dots_store_tile_integer_simt_(nk_dots_norm_u32_k, band, metric, arguments, first_row, first_column,
                                         accumulators.sums, shared.norms);
    }
}

#pragma endregion Baseline Tiles

/*  NVFP4 in the rebased F32 of the serial backends, as the @c cuda tile computes it, with its codes
 *  staged as F16 pairs: a 16-word slab holds two 16-element blocks, each folded into partial sums
 *  that take both relative scales once, and every product and block sum is exact in F32. Each
 *  capability supplies its own fold and the epilogue is shared. */
#pragma region NVFP4 Tiles

/** Folds block @p block of a staged slab of F16 pairs, one portable dot2 each, as MI400 has no
 *  @c v_dot2_f32_f16, and adds the block sums times both relative scales into @p totals . */
NUMKONG_DEVICE void nk_dots_update_block_f16x2_rocm_(
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1],
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1], unsigned block,
    nk_f32_t const a_scales[nk_dots_tile_simt_k], nk_f32_t const b_scales[nk_dots_tile_simt_k],
    nk_f32_t totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_dots_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_dots_grid_side_simt_k;
    nk_f32_t partials[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k] = {{0}};
#pragma unroll 8
    for (unsigned word = 0; word != 8; ++word) {
        nk_u32_t a_words[nk_dots_thread_tile_simt_k], b_words[nk_dots_thread_tile_simt_k];
        nk_dots_load_words_b32_rocm_(a_slab, b_slab, block * 8 + word, a_words, b_words);
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
                partials[row_step][column_step] = nk_dot_f16x2_rocm_(a_words[row_step], b_words[column_step],
                                                                     partials[row_step][column_step]);
    }
#pragma unroll nk_dots_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_dots_thread_tile_simt_k; ++row_step)
#pragma unroll nk_dots_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_dots_thread_tile_simt_k; ++column_step)
            // Scales multiply first: a block sum times one edge scale alone can underflow
            totals[row_step][column_step] += partials[row_step][column_step] *
                                             (a_scales[thread_row + nk_dots_grid_side_simt_k * row_step] *
                                              b_scales[thread_column + nk_dots_grid_side_simt_k * column_step]);
}

/** Stages the relative scales of the two blocks of the slab starting at block @p block, the second
 *  only when @p blocks has it, and answers how many the slab holds. */
NUMKONG_DEVICE unsigned nk_dots_stage_scales_nvfp4_rocm_(nk_dots_tile_arguments_t const *arguments, nk_size_t first_row,
                                                         nk_size_t first_column, nk_size_t block, nk_size_t blocks,
                                                         nk_i32_t const bases[2][nk_dots_tile_simt_k],
                                                         nk_f32_t a_scales[2][nk_dots_tile_simt_k],
                                                         nk_f32_t b_scales[2][nk_dots_tile_simt_k]) {
    nk_dots_stage_scales_ue4m3_rocm_(arguments, first_row, first_column, block, bases, a_scales[0], b_scales[0]);
    if (block + 1 == blocks) return 1;
    nk_dots_stage_scales_ue4m3_rocm_(arguments, first_row, first_column, block + 1, bases, a_scales[1], b_scales[1]);
    return 2;
}

/** Shared memory of a block-scaled baseline tile: one staged slab of A and of B as F16 pairs,
 *  the relative scales of the slab's one or two blocks, and the norms, bases and spreads of its
 *  rows and columns. */
typedef struct {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    nk_u32_t a_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1];
    nk_u32_t b_slab[nk_dots_slab_simt_k][nk_dots_tile_simt_k + 1];
    nk_f32_t a_scales[2][nk_dots_tile_simt_k], b_scales[2][nk_dots_tile_simt_k];
    nk_f32_t norms[2][nk_dots_tile_simt_k];
    nk_i32_t bases[2][nk_dots_tile_simt_k], spreads[2][nk_dots_tile_simt_k];
} nk_dots_scaled_shared_rocm_t;

/** A block-scaled baseline thread's rebased totals, which every block's fold adds into. */
typedef struct {
    nk_f32_t totals[nk_dots_thread_tile_simt_k][nk_dots_thread_tile_simt_k];
} nk_dots_scaled_accumulators_rocm_t;

/** Walks @p piece of a NVFP4 tile into the totals of @p accumulators and the first row and column
 *  of @p position , clearing the totals and rebasing the tile's rows and columns in @p shared when
 *  the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_nvfp4_rocm_(nk_dots_scaled_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                     nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                     nk_dots_piece_t piece,
                                                     nk_dots_scaled_accumulators_rocm_t *accumulators,
                                                     nk_dots_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_dots_dimensions_f16x2_simt_k;
    nk_size_t const blocks = arguments->depth / 16;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_e2m1x2_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_dots_rebase_tile_nvfp4_rocm_(metric, arguments, first_row, first_column, shared->bases, shared->spreads,
                                        shared->norms);
        nk_dots_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        unsigned const slab_blocks = nk_dots_stage_scales_nvfp4_rocm_(
            arguments, first_row, first_column, slab / 8, blocks, shared->bases, shared->a_scales, shared->b_scales);
        __syncthreads();
        for (unsigned block = 0; block != slab_blocks; ++block)
            nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, block, shared->a_scales[block],
                                             shared->b_scales[block], accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of nvfp4, folding F16 pairs through the portable dot2. */
NUMKONG_DEVICE void nk_dots_tile_nvfp4_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                             nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_scaled_shared_rocm_t shared;
    nk_dots_scaled_factors_simt_t const factors = nk_dots_tensor_factors_rocm_(arguments);
    nk_dots_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_nvfp4_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_dot_wide_sum_t)));
        if (slot) {
            nk_dots_store_slot_rebased_simt_(slot, !piece.first_slab, arguments, first_row, first_column,
                                             accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_dots_store_tile_rebased_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                         accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

#pragma endregion NVFP4 Tiles

/*  MX in the rebased F32 of the serial backends, as the @c cuda tiles compute it, with codes staged
 *  as F16 pairs, which hold every MX element exactly, NaN and infinity included: each block's
 *  partial sums take both relative scales once, so a zero scale keeps a NaN or an infinite product
 *  as NaN. Each capability supplies its own fold and shares the rebase and epilogue. */
#pragma region MX Tiles

/** Walks @p piece of a MXFP4 tile into the totals of @p accumulators and the first row and column
 *  of @p position , clearing the totals and rebasing the tile's rows and columns in @p shared when
 *  the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_mxfp4_rocm_(nk_dots_scaled_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                     nk_diagonal_band_t band, nk_dots_tile_arguments_t const *arguments,
                                                     nk_dots_piece_t piece,
                                                     nk_dots_scaled_accumulators_rocm_t *accumulators,
                                                     nk_dots_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_dots_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / sizeof(nk_e2m1x2_t);
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_dots_rebase_tile_mxfp4_rocm_(metric, arguments, first_row, first_column, &piece, 4, shared->bases,
                                        shared->spreads, shared->norms);
        nk_dots_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        nk_dots_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_dots_slab_simt_k, shared->bases,
                                         shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp4, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_dots_tile_mxfp4_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                             nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_scaled_shared_rocm_t shared;
    nk_dots_scaled_factors_simt_t const factors = nk_dots_tensor_factors_rocm_(arguments);
    nk_dots_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_mxfp4_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_dot_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 4;
        nk_size_t const end_block = piece.end_slab * 4 < depth_blocks ? piece.end_slab * 4 : depth_blocks;
        if (slot) {
            nk_dots_store_slot_mxfp4_rocm_(slot, first_block, end_block, arguments, first_row, first_column, &factors,
                                           accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_dots_store_tile_mxfp4_rocm_(metric, band, arguments, first_row, first_column, &factors, accumulators.totals,
                                       shared.bases, shared.spreads, shared.norms);
    }
}

/** Walks @p piece of a MXFP6E2M3 tile into the totals of @p accumulators and the first row and
 *  column of @p position , clearing the totals and rebasing the tile's rows and columns in
 *  @p shared when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_mxfp6e2m3_rocm_(nk_dots_scaled_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                         nk_diagonal_band_t band,
                                                         nk_dots_tile_arguments_t const *arguments,
                                                         nk_dots_piece_t piece,
                                                         nk_dots_scaled_accumulators_rocm_t *accumulators,
                                                         nk_dots_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_dots_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e2m3_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_dots_rebase_tile_mxfp6e2m3_rocm_(metric, arguments, first_row, first_column, &piece, 2, shared->bases,
                                            shared->spreads, shared->norms);
        nk_dots_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e2m3_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        nk_dots_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_dots_slab_simt_k, shared->bases,
                                         shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp6e2m3, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_dots_tile_mxfp6e2m3_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                                 nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_scaled_shared_rocm_t shared;
    nk_dots_scaled_factors_simt_t const factors = nk_dots_tensor_factors_rocm_(arguments);
    nk_dots_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_mxfp6e2m3_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_dot_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        if (slot) {
            nk_dots_store_slot_mxfp6e2m3_rocm_(slot, first_block, end_block, arguments, first_row, first_column,
                                               &factors, accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_dots_store_tile_mxfp6e2m3_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                           accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

/** Walks @p piece of a MXFP6E3M2 tile into the totals of @p accumulators and the first row and
 *  column of @p position , clearing the totals and rebasing the tile's rows and columns in
 *  @p shared when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_mxfp6e3m2_rocm_(nk_dots_scaled_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                         nk_diagonal_band_t band,
                                                         nk_dots_tile_arguments_t const *arguments,
                                                         nk_dots_piece_t piece,
                                                         nk_dots_scaled_accumulators_rocm_t *accumulators,
                                                         nk_dots_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_dots_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e3m2_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_dots_rebase_tile_mxfp6e3m2_rocm_(metric, arguments, first_row, first_column, &piece, 2, shared->bases,
                                            shared->spreads, shared->norms);
        nk_dots_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e3m2_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        nk_dots_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_dots_slab_simt_k, shared->bases,
                                         shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp6e3m2, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_dots_tile_mxfp6e3m2_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                                 nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_scaled_shared_rocm_t shared;
    nk_dots_scaled_factors_simt_t const factors = nk_dots_tensor_factors_rocm_(arguments);
    nk_dots_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_mxfp6e3m2_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_dot_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        if (slot) {
            nk_dots_store_slot_mxfp6e3m2_rocm_(slot, first_block, end_block, arguments, first_row, first_column,
                                               &factors, accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_dots_store_tile_mxfp6e3m2_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                           accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

/** Walks @p piece of a MXFP8E4M3 tile into the totals of @p accumulators and the first row and
 *  column of @p position , clearing the totals and rebasing the tile's rows and columns in
 *  @p shared when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_mxfp8e4m3_rocm_(nk_dots_scaled_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                         nk_diagonal_band_t band,
                                                         nk_dots_tile_arguments_t const *arguments,
                                                         nk_dots_piece_t piece,
                                                         nk_dots_scaled_accumulators_rocm_t *accumulators,
                                                         nk_dots_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_dots_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e4m3_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_dots_rebase_tile_mxfp8e4m3_rocm_(metric, arguments, first_row, first_column, &piece, 2, shared->bases,
                                            shared->spreads, shared->norms);
        nk_dots_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e4m3_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        nk_dots_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_dots_slab_simt_k, shared->bases,
                                         shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp8e4m3, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_dots_tile_mxfp8e4m3_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                                 nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_scaled_shared_rocm_t shared;
    nk_dots_scaled_factors_simt_t const factors = nk_dots_tensor_factors_rocm_(arguments);
    nk_dots_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_mxfp8e4m3_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_dot_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        if (slot) {
            nk_dots_store_slot_mxfp8e4m3_rocm_(slot, first_block, end_block, arguments, first_row, first_column,
                                               &factors, accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_dots_store_tile_mxfp8e4m3_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                           accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

/** Walks @p piece of a MXFP8E5M2 tile into the totals of @p accumulators and the first row and
 *  column of @p position , clearing the totals and rebasing the tile's rows and columns in
 *  @p shared when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_dots_tile_mainloop_mxfp8e5m2_rocm_(nk_dots_scaled_shared_rocm_t *shared, nk_dots_metric_t metric,
                                                         nk_diagonal_band_t band,
                                                         nk_dots_tile_arguments_t const *arguments,
                                                         nk_dots_piece_t piece,
                                                         nk_dots_scaled_accumulators_rocm_t *accumulators,
                                                         nk_dots_tile_position_t *position) {
    nk_size_t const words = arguments->depth / nk_dots_dimensions_f16x2_simt_k;
    // Pieces count 64-byte units of depth, each this many words.
    nk_size_t const unit_words = 64 / (2 * sizeof(nk_e5m2_t));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_dots_rebase_tile_mxfp8e5m2_rocm_(metric, arguments, first_row, first_column, &piece, 2, shared->bases,
                                            shared->spreads, shared->norms);
        nk_dots_tile_clear_totals_rocm_(accumulators->totals);
    }
    nk_size_t const end_word = piece.walk_end * unit_words < words ? piece.walk_end * unit_words : words;
    for (nk_size_t slab = piece.walk_first * unit_words; slab < end_word; slab += nk_dots_slab_simt_k) {
        nk_u32_t a_words[nk_dots_loads_simt_k], b_words[nk_dots_loads_simt_k];
        nk_dots_stage_slab_e5m2_f16x2_simt_(arguments, first_row, first_column, slab, words, shared->a_slab,
                                            shared->b_slab, a_words, b_words);
        nk_dots_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_dots_slab_simt_k, shared->bases,
                                         shared->a_scales[0], shared->b_scales[0]);
        __syncthreads();
        // Both halves of the slab are one block, so they share its scales
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 0, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        nk_dots_update_block_f16x2_rocm_(shared->a_slab, shared->b_slab, 1, shared->a_scales[0], shared->b_scales[0],
                                         accumulators->totals);
        __syncthreads();
    }
    return 1;
}

/** The GEMM of one 64 × 64 output tile of mxfp8e5m2, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_dots_tile_mxfp8e5m2_rocm_(nk_dots_metric_t metric, nk_diagonal_band_t band,
                                                 nk_dots_tile_arguments_t const *arguments) {
    __shared__ nk_dots_scaled_shared_rocm_t shared;
    nk_dots_scaled_factors_simt_t const factors = nk_dots_tensor_factors_rocm_(arguments);
    nk_dots_scaled_accumulators_rocm_t accumulators = {{{0}}};
    nk_dots_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_dots_piece_t piece;
    for (nk_size_t step = 0; nk_dots_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        if (!nk_dots_tile_mainloop_mxfp8e5m2_rocm_(&shared, metric, band, arguments, piece, &accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_dots_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_dots_slot_bytes_simt_(nk_dots_tile_simt_k, nk_dots_tile_simt_k, sizeof(nk_dot_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        if (slot) {
            nk_dots_store_slot_mxfp8e5m2_rocm_(slot, first_block, end_block, arguments, first_row, first_column,
                                               &factors, accumulators.totals, shared.bases, shared.spreads);
            continue;
        }
        nk_dots_store_tile_mxfp8e5m2_rocm_(metric, band, arguments, first_row, first_column, &factors,
                                           accumulators.totals, shared.bases, shared.spreads, shared.norms);
    }
}

#pragma endregion MX Tiles

/*  A lane's Dot2-compensated share of an F64 or F32 column's sum of squares, and the merges of 32
 *  lanes' shares into one packed norm, which the pack generator calls for every ROCm capability. */
#pragma region Pack Norms

/** A column's norm from each of 32 lanes' F64 shares, merged through TwoSum and rounded once. */
NUMKONG_DEVICE nk_f64_t nk_dots_pack_merge_f64_rocm_(nk_f64_t share) {
    nk_f64_t compensation = 0;
    for (unsigned offset = 16; offset != 0; offset >>= 1) nk_dots_merge_lanes_f64_rocm_(offset, &share, &compensation);
    return nk_f64_compensated_sum_rocm_(share, compensation);
}

NUMKONG_DEVICE nk_f64_t nk_dots_sumsq_lane_f64_rocm_(nk_byte_t const *row, nk_size_t depth, unsigned lane,
                                                     nk_byte_t const *, nk_f32_t) {
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t index = lane; index < depth; index += 32) {
        unsigned long long bits = 0;
        for (unsigned byte = 0; byte < 8; ++byte) bits |= (unsigned long long)row[index * 8 + byte] << (byte * 8);
        nk_f64_t const value = __longlong_as_double((long long)bits);
        nk_dot2_f64_rocm_(&sum, &compensation, value, value);
    }
    return nk_dots_pack_merge_f64_rocm_(nk_f64_compensated_sum_rocm_(sum, compensation));
}

NUMKONG_DEVICE nk_f64_t nk_dots_sumsq_lane_f32_rocm_(nk_byte_t const *row, nk_size_t depth, unsigned lane,
                                                     nk_byte_t const *, nk_f32_t) {
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t index = lane; index < depth; index += 32) {
        nk_u32_t bits = 0;
        for (unsigned byte = 0; byte < 4; ++byte) bits |= (nk_u32_t)row[index * 4 + byte] << (byte * 8);
        nk_f64_t const value = (nk_f64_t)__uint_as_float(bits);
        nk_dot2_f64_rocm_(&sum, &compensation, value, value);
    }
    return nk_dots_pack_merge_f64_rocm_(nk_f64_compensated_sum_rocm_(sum, compensation));
}

#pragma endregion Pack Norms

#pragma region Launchers

/** Whether the device of @p stream reaches the @p a_rows rows of @p a, their @p depth_bytes codes
 *  and @p scale_blocks scales, the @p packed_bytes of @p b_packed, the @p c_rows rows of
 *  @p c_row_bytes at @p c, and the workspace. A row count of zero reaches nothing. */
NUMKONG_INLINE nk_status_t nk_dots_accessible_rocm_(nk_dots_operand_t const *a, nk_size_t a_rows, nk_size_t a_stride,
                                                    nk_size_t depth_bytes, nk_size_t scale_blocks, void const *b_packed,
                                                    nk_size_t packed_bytes, void const *c, nk_size_t c_rows,
                                                    nk_size_t c_stride, nk_size_t c_row_bytes, void const *workspace,
                                                    nk_size_t workspace_bytes, nk_stream_t stream) {
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    nk_size_t const a_last = a_rows ? a_rows - 1 : 0;
    nk_size_t const scales_bytes = a_rows && a->scales ? a_last * a->scales_stride + scale_blocks : 0;
    int const reached = nk_memory_accessible_rocm_(a->elements, a_rows ? a_last * a_stride + depth_bytes : 0) &&
                        nk_memory_accessible_rocm_(a->scales, scales_bytes) &&
                        nk_memory_accessible_rocm_(a->tensor_scale, a_rows && a->tensor_scale ? sizeof(nk_f32_t) : 0) &&
                        nk_memory_accessible_rocm_(b_packed, packed_bytes) &&
                        nk_memory_accessible_rocm_(c, c_rows ? (c_rows - 1) * c_stride + c_row_bytes : 0) &&
                        nk_memory_accessible_rocm_(workspace, workspace_bytes);
    nk_device_leave_rocm_(caller);
    return reached ? nk_success_k : nk_device_memory_mismatch_k;
}

/** Schedules a launch of @p kernel over square tiles into its @p arguments , of the upper triangle
 *  when @p symmetric , and its @p blocks : the grid @c nk_dots_spread_simt_ picks among the blocks
 *  that stay resident, cutting depths at @p slab_bytes where @c nk_dots_splits_simt_ lets it. */
NUMKONG_INLINE nk_status_t nk_dots_schedule_rocm_(void const *kernel, nk_size_t tile_side, unsigned threads,
                                                  nk_size_t shared_bytes, nk_size_t slab_bytes, nk_dots_metric_t metric,
                                                  nk_size_t block_size, nk_size_t result_bytes, int symmetric,
                                                  nk_dots_tile_arguments_t *arguments, nk_size_t *blocks,
                                                  nk_stream_t stream) {
    nk_status_t status = nk_dots_output_tiles_simt_(arguments->rows_begin, arguments->rows_end, arguments->column_count,
                                                    tile_side, tile_side, symmetric, &arguments->tiles);
    if (status != nk_success_k || !arguments->tiles) return status;
    status = shared_bytes ? nk_kernel_shared_ceiling_rocm_(kernel, stream) : nk_success_k;
    if (status != nk_success_k) return status;
    int caller = 0;
    status = nk_device_enter_rocm_(stream, &caller);
    if (status != nk_success_k) return status;
    nk_size_t resident = 0;
    status = nk_resident_blocks_rocm_(kernel, threads, shared_bytes, &resident);
    nk_device_leave_rocm_(caller);
    if (status != nk_success_k || !resident) return nk_device_code_mismatch_k;
    int const splits = nk_dots_splits_simt_(metric, block_size, slab_bytes, result_bytes);
    arguments->tile_rows = tile_side, arguments->tile_columns = tile_side;
    arguments->column_tiles = nk_size_divide_round_up_(arguments->column_count, tile_side);
    arguments->depth_slabs = nk_size_divide_round_up_(arguments->depth_bytes, slab_bytes);
    *blocks = nk_dots_spread_simt_(arguments->tiles, arguments->depth_slabs, resident, tile_side, tile_side,
                                   splits ? slab_bytes : 0, nk_dots_partial_bytes_simt_(block_size),
                                   &arguments->whole_tiles, &arguments->spread_blocks);
    return nk_success_k;
}

/** The workspace a launch @c nk_dots_schedule_rocm_ schedules takes: none for whole tiles, else two
 *  slots for every block it spreads over. */
NUMKONG_INLINE nk_status_t nk_dots_workspace_rocm_(void const *kernel, nk_size_t tile_side, unsigned threads,
                                                   nk_size_t shared_bytes, nk_size_t slab_bytes,
                                                   nk_dots_metric_t metric, nk_size_t block_size,
                                                   nk_size_t result_bytes, nk_size_t rows_begin, nk_size_t rows_end,
                                                   nk_size_t column_count, int symmetric, nk_size_t depth_bytes,
                                                   nk_stream_t stream, nk_workspace_t *workspace) {
    nk_size_t blocks = 0;
    nk_dots_tile_arguments_t arguments = {0};
    arguments.rows_begin = rows_begin, arguments.rows_end = rows_end, arguments.column_count = column_count;
    arguments.depth_bytes = depth_bytes;
    nk_status_t const status = nk_dots_schedule_rocm_(kernel, tile_side, threads, shared_bytes, slab_bytes, metric,
                                                      block_size, result_bytes, symmetric, &arguments, &blocks, stream);
    nk_size_t const slots_bytes = nk_dots_slots_bytes_simt_(block_size, &arguments);
    nk_workspace_fill_device_(workspace, arguments.spread_blocks * slots_bytes, 0,
                              arguments.spread_blocks ? slots_bytes : 0);
    return status;
}

/** Validates the contract and launches @p kernel as @c nk_dots_workspace_rocm_ sizes it, cutting
 *  the tiles past the whole ones into pieces whose partials land in the @p workspace , which
 *  @p join_kernel then adds inside @p band into @p c . A @p workspace short of two slots per
 *  spreading block runs every tile whole. A Gram matrix has no pack @p b_packed . */
NUMKONG_INLINE nk_status_t nk_dots_launch_rocm_(void const *kernel, void const *join_kernel, nk_size_t tile_side,
                                                unsigned threads, nk_size_t shared_bytes, nk_size_t slab_bytes,
                                                nk_dots_metric_t metric, nk_size_t block_size, nk_diagonal_band_t band,
                                                nk_dots_operand_t a, void const *b_packed, void *c,
                                                nk_size_t result_bytes, nk_size_t rows_begin, nk_size_t rows_end,
                                                nk_size_t column_count, nk_size_t depth, nk_size_t depth_bytes,
                                                nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    int const symmetric = band.subdiagonals != NUMKONG_SIZE_MAX;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth_bytes, 16);
    nk_size_t blocks = 0;
    nk_dots_tile_arguments_t arguments = nk_dots_tile_arguments_simt_(block_size, symmetric, a, b_packed, row_bytes, c,
                                                                      rows_begin, rows_end, column_count, depth,
                                                                      depth_bytes, a_stride, c_stride);
    nk_size_t const norm_bytes = block_size ? sizeof(nk_dot_wide_sum_t) : result_bytes;
    nk_size_t const packed_bytes = symmetric
                                       ? 0
                                       : (nk_size_t)arguments.b_norms - (nk_size_t)b_packed + column_count * norm_bytes;
    nk_status_t status = nk_dots_accessible_rocm_(&a, symmetric ? column_count : rows_end, a_stride, depth_bytes,
                                                  block_size ? depth / block_size : 0, b_packed, packed_bytes, c,
                                                  rows_end > rows_begin ? rows_end : 0, c_stride,
                                                  column_count * result_bytes, workspace, workspace_bytes, stream);
    if (status == nk_success_k) status = nk_dots_contract_simt_(block_size, &arguments, result_bytes);
    if (status != nk_success_k || rows_end <= rows_begin || !column_count) return status;
    status = nk_dots_schedule_rocm_(kernel, tile_side, threads, shared_bytes, slab_bytes, metric, block_size,
                                    result_bytes, symmetric, &arguments, &blocks, stream);
    if (status == nk_success_k)
        status = nk_dots_slots_simt_(block_size, workspace, workspace_bytes, &arguments, &blocks);
    if (status != nk_success_k || !arguments.tiles) return status;
    void *launch_arguments[2] = {&arguments, &band};
    status = nk_launch_rocm_(kernel, blocks, threads, launch_arguments, shared_bytes, stream);
    if (status != nk_success_k || !arguments.spread_blocks) return status;
    return nk_launch_rocm_(join_kernel, nk_dots_join_blocks_simt_(block_size, &arguments), nk_dots_threads_simt_k,
                           launch_arguments, 0, stream);
}

/** Launches @p kernel with one 32-lane group per packed column, walked with a grid stride, which
 *  records the tensor scale of @p b. */
NUMKONG_INLINE nk_status_t nk_dots_pack_launch_rocm_(void const *kernel, void const *finalize_kernel,
                                                     nk_dots_operand_t const *b, nk_size_t column_count,
                                                     nk_size_t depth, nk_size_t depth_bytes, nk_size_t b_stride,
                                                     void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                                     nk_size_t depth_values_padded, nk_size_t scales_stride,
                                                     nk_stream_t stream) {
    nk_size_t const columns = columns_end > columns_begin ? columns_end - columns_begin : 0;
    nk_size_t const needed = nk_size_divide_round_up_(columns, nk_dots_pack_groups_k);
    nk_size_t const blocks = needed == 0 ? 1 : needed < 65535 ? needed : 65535;
    void const *elements = b->elements;
    nk_u8_t const *scale_values = b->scales;
    nk_size_t scale_values_stride = b->scales_stride;
    nk_f32_t const *tensor_scale = b->tensor_scale;
    void *arguments[13];
    arguments[0] = &elements, arguments[1] = &column_count, arguments[2] = &depth, arguments[3] = &depth_bytes;
    arguments[4] = &b_stride, arguments[5] = &b_packed, arguments[6] = &columns_begin, arguments[7] = &columns_end;
    arguments[8] = &depth_values_padded, arguments[9] = &scale_values, arguments[10] = &scale_values_stride;
    arguments[11] = &tensor_scale, arguments[12] = &scales_stride;
    nk_status_t const status = nk_launch_rocm_(kernel, blocks, nk_dots_pack_threads_simt_k, arguments, 0, stream);
    if (status != nk_success_k || !finalize_kernel || !columns) return status;
    nk_size_t const finalize_needed = nk_size_divide_round_up_(columns, nk_dots_pack_threads_simt_k);
    return nk_launch_rocm_(finalize_kernel, finalize_needed < 65535 ? finalize_needed : 65535,
                           nk_dots_pack_threads_simt_k, arguments, 0, stream);
}

/** Launches a pack of @p b by @p kernel and @p finalize_kernel once the device reaches it and the
 *  @p packed_bytes of the pack. */
NUMKONG_INLINE nk_status_t nk_dots_pack_rocm_(void const *kernel, void const *finalize_kernel, nk_size_t block_size,
                                              nk_size_t value_bytes, nk_size_t packed_bytes, nk_dots_operand_t b,
                                              nk_size_t column_count, nk_size_t depth, nk_size_t depth_bytes,
                                              nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                              nk_size_t columns_end, nk_stream_t stream) {
    if (block_size && (depth % block_size || (depth && !b.scales))) return nk_unexpected_dimensions_k;
    nk_size_t const scale_blocks = block_size ? depth / block_size : 0;
    nk_status_t const status = nk_dots_accessible_rocm_(&b, columns_end, b_stride, depth_bytes, scale_blocks, b_packed,
                                                        packed_bytes, NUMKONG_NULL, 0, 0, 0, NUMKONG_NULL, 0, stream);
    if (status != nk_success_k) return status;
    return nk_dots_pack_launch_rocm_(kernel, finalize_kernel, &b, column_count, depth, depth_bytes, b_stride, b_packed,
                                     columns_begin, columns_end,
                                     nk_size_round_up_to_multiple_(depth_bytes, 16) / value_bytes,
                                     nk_size_round_up_to_multiple_(scale_blocks, 16), stream);
}

/** Copies the shape in the header of the device-resident @p b_packed back. */
NUMKONG_INLINE nk_status_t nk_dots_packed_shape_rocm_(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_stream_t stream) {
    if ((nk_size_t)b_packed & 15) return nk_misaligned_k;
    nk_dots_packed_buffer_header_t header;
    nk_status_t const status = nk_read_rocm_(&header, b_packed, sizeof(header), stream);
    if (status != nk_success_k) return status;
    *columns = header.column_count, *depth = header.depth_dimensions;
    return nk_success_k;
}

/** Packs B of unscaled values from its transpose: @p transpose_kernel moves it into the packed
 *  rows, then @p pack_kernel and @p finalize_kernel over those rows write the header and the norms.
 *  Its bytes are those of the pack of B itself, so either multiplies alike. */
NUMKONG_INLINE nk_status_t nk_dots_pack_transposed_rocm_(void const *transpose_kernel, void const *pack_kernel,
                                                         void const *finalize_kernel, nk_size_t value_bytes,
                                                         nk_size_t packed_bytes, void const *b, nk_size_t column_count,
                                                         nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                         nk_size_t columns_begin, nk_size_t columns_end,
                                                         nk_stream_t stream) {
    if ((nk_size_t)b_packed & 15) return nk_misaligned_k;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth * value_bytes, 16);
    nk_size_t row_values = row_bytes / value_bytes;
    nk_dots_operand_t const source = {b, NUMKONG_NULL, 0, NUMKONG_NULL};
    nk_status_t status = nk_dots_accessible_rocm_(&source, depth, b_stride, columns_end * value_bytes, 0, b_packed,
                                                  packed_bytes, NUMKONG_NULL, 0, 0, 0, NUMKONG_NULL, 0, stream);
    nk_byte_t *rows = (nk_byte_t *)b_packed + sizeof(nk_dots_packed_buffer_header_t);
    nk_size_t const tiles = columns_end > columns_begin
                                ? nk_size_divide_round_up_((columns_end - columns_begin) * value_bytes, 128) *
                                      nk_size_divide_round_up_(row_values, nk_dots_pack_transpose_depth_k)
                                : 0;
    void *arguments[7] = {&b, &depth, &b_stride, &rows, &row_values, &columns_begin, &columns_end};
    if (status == nk_success_k && tiles)
        status = nk_launch_rocm_(transpose_kernel, tiles < 65535 ? tiles : 65535, nk_dots_pack_threads_simt_k,
                                 arguments, 0, stream);
    if (status != nk_success_k) return status;
    nk_dots_operand_t const packed_rows = {rows, NUMKONG_NULL, 0, NUMKONG_NULL};
    return nk_dots_pack_launch_rocm_(pack_kernel, finalize_kernel, &packed_rows, column_count, depth,
                                     depth * value_bytes, row_bytes, b_packed, columns_begin, columns_end, row_values,
                                     0, stream);
}

/** Launches the gradient of a packed B by @p kernel, one block per tile of outputs, once the device
 *  of @p stream reaches both inputs, the A of 16-bit values, and the output. */
NUMKONG_INLINE nk_status_t nk_dots_packed_gradients_launch_rocm_(void const *kernel, void const *c_gradient,
                                                                 void const *a, void *b_gradient, nk_size_t rows,
                                                                 nk_size_t columns, nk_size_t depth,
                                                                 nk_size_t c_gradient_stride, nk_size_t a_stride,
                                                                 nk_size_t b_gradient_stride, nk_stream_t stream) {
    if (!columns || !depth) return nk_success_k;
    nk_dots_operand_t const source = {a, NUMKONG_NULL, 0, NUMKONG_NULL};
    nk_size_t const c_gradient_bytes = rows ? (rows - 1) * c_gradient_stride + columns * sizeof(nk_f32_t) : 0;
    nk_status_t const status = nk_dots_accessible_rocm_(
        &source, rows, a_stride, depth * sizeof(nk_u16_t), 0, c_gradient, c_gradient_bytes, b_gradient, columns,
        b_gradient_stride, depth * sizeof(nk_f32_t), NUMKONG_NULL, 0, stream);
    if (status != nk_success_k) return status;
    nk_size_t const tiles = nk_size_divide_round_up_(columns, nk_dots_tile_simt_k) *
                            nk_size_divide_round_up_(depth, nk_dots_tile_simt_k);
    nk_dots_gradients_arguments_t record = {(nk_byte_t const *)c_gradient,
                                            (nk_byte_t const *)a,
                                            (nk_byte_t *)b_gradient,
                                            rows,
                                            columns,
                                            depth,
                                            c_gradient_stride,
                                            a_stride,
                                            b_gradient_stride};
    void *arguments[1] = {&record};
    return nk_launch_rocm_(kernel, tiles < 65535 ? tiles : 65535, nk_dots_threads_simt_k, arguments, 0, stream);
}

#pragma endregion Launchers

#pragma region Entry Macros

/** Generates the public functions of a pack into the serial layout on the device, as
 *  @c nk_define_dots_pack_entries_cuda_ does, but one 32-lane group copies and norms each column
 *  through @p sumsq_fn . */
#define nk_define_dots_pack_entries_rocm_(input_type_name, capability, norm_type, sumsq_fn, finalize_kernel)          \
    static __global__ void __launch_bounds__(nk_dots_pack_threads_simt_k, 1)                                          \
        nk_dots_pack_##input_type_name##_##capability##_kernel_(                                                      \
            nk_byte_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t depth_bytes, nk_size_t b_stride,   \
            nk_byte_t *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_size_t depth_values_padded,       \
            nk_byte_t const *b_scales, nk_size_t b_scales_stride, nk_f32_t const *b_tensor_scale,                     \
            nk_size_t scales_stride) {                                                                                \
        nk_size_t const row_bytes = depth_values_padded * nk_dots_value_bytes_simt_(nk_##input_type_name##_k);        \
        nk_f32_t const tensor_scale = b_tensor_scale ? *b_tensor_scale : 1;                                           \
        if (columns_begin == 0 && blockIdx.x == 0 && threadIdx.x == 0)                                                \
            nk_dots_pack_header_simt_(b_packed, column_count, depth, depth_values_padded, row_bytes, scales_stride,   \
                                      tensor_scale);                                                                  \
        nk_byte_t *rows = b_packed + sizeof(nk_dots_packed_buffer_header_t);                                          \
        nk_byte_t *scales = rows + column_count * row_bytes;                                                          \
        norm_type *norms = (norm_type *)(scales + column_count * scales_stride);                                      \
        unsigned const lane = threadIdx.x & 31;                                                                       \
        nk_size_t const groups = (nk_size_t)gridDim.x * (blockDim.x >> 5);                                            \
        for (nk_size_t column = columns_begin + (nk_size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);       \
             column < columns_end; column += groups) {                                                                \
            nk_byte_t const *source = b + column * b_stride;                                                          \
            nk_byte_t *destination = rows + column * row_bytes;                                                       \
            for (nk_size_t byte = lane; byte < row_bytes && source != destination; byte += 32)                        \
                destination[byte] = byte < depth_bytes ? source[byte] : 0;                                            \
            nk_byte_t const *source_scales = b_scales + column * b_scales_stride;                                     \
            for (nk_size_t byte = lane; byte < scales_stride; byte += 32)                                             \
                scales[column * scales_stride + byte] =                                                               \
                    byte < nk_dots_scale_blocks_serial_(nk_##input_type_name##_k, depth) ? source_scales[byte] : 0;   \
            norm_type const norm = sumsq_fn(source, depth, lane, source_scales, tensor_scale);                        \
            if (lane == 0) norms[column] = norm;                                                                      \
        }                                                                                                             \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_dots_pack_size_##input_type_name##_##capability(                                       \
        nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace) {                                         \
        nk_size_t const row_bytes = nk_size_round_up_to_multiple_(                                                    \
            nk_dots_depth_bytes_simt_(nk_##input_type_name##_k, depth), 16);                                          \
        nk_size_t const bytes = nk_dots_packed_bytes_simt_(nk_##input_type_name##_k, column_count, depth, row_bytes); \
        return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);                                              \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_dots_packed_shape_##input_type_name##_##capability(                                    \
        void const *b_packed, nk_size_t *columns, nk_size_t *depth, nk_stream_t stream) {                             \
        return nk_dots_packed_shape_rocm_(b_packed, columns, depth, stream);                                          \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_dots_pack_##input_type_name##_##capability(                                            \
        nk_dots_operand_##input_type_name##_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t b_stride,  \
        void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {                         \
        nk_size_t const depth_bytes = nk_dots_depth_bytes_simt_(nk_##input_type_name##_k, depth);                     \
        return nk_dots_pack_rocm_(                                                                                    \
            (void const *)nk_dots_pack_##input_type_name##_##capability##_kernel_, (void const *)finalize_kernel,     \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size,                                     \
            nk_dots_value_bytes_simt_(nk_##input_type_name##_k),                                                      \
            nk_dots_packed_bytes_simt_(nk_##input_type_name##_k, column_count, depth,                                 \
                                       nk_size_round_up_to_multiple_(depth_bytes, 16)),                               \
            nk_dots_operand_serial_(nk_block_scaled_format_of_dtype(nk_##input_type_name##_k), b, b_stride),          \
            column_count, depth, depth_bytes, b_stride, b_packed, columns_begin, columns_end, stream);                \
    }

/** Generates one metric's entries over the ROCm launch, both on @p tile_fn , with the
 *  launch constants of @p shape . */
#define nk_define_dots_entries_rocm_(metric, input_type_name, capability, result_value_type, tile_fn, join_kernel, \
                                     shape)                                                                        \
    nk_define_dots_entries_simt_(metric, input_type_name, capability, result_value_type, tile_fn, tile_fn,         \
                                 join_kernel, shape, nk_dots_tile_##shape##_k, nk_dots_slab_bytes_##shape##_k,     \
                                 nk_dots_tile_arguments_t, rocm)

#pragma endregion Entry Macros

#pragma region Baseline Kernels

#if NUMKONG_TARGET_ROCM
#if NUMKONG_FAMILY_DOTS

/*  Kernels several dtypes launch, which move transposed values into rows or join split depths. */
#if NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_F16
static __global__ void __launch_bounds__(nk_dots_pack_threads_simt_k, 1)
    nk_dots_pack_transposed_b16_rocm_kernel_(nk_byte_t const *b, nk_size_t depth, nk_size_t b_stride, nk_byte_t *rows,
                                             nk_size_t row_values, nk_size_t columns_begin, nk_size_t columns_end) {
    nk_dots_pack_transpose_simt_(b, 2, depth, b_stride, rows, row_values, columns_begin, columns_end);
}
#endif
#if NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E3M2 || \
    NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E2M1
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_dots_join_f32_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_f32_simt_(band, &arguments);
}
#endif
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_I4 || NUMKONG_DTYPE_U4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_dots_join_u32_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_u32_simt_(band, &arguments);
}
#endif
#if NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || \
    NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_dots_join_wide_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_wide_rocm_(band, &arguments);
}
#endif
#if NUMKONG_DTYPE_F64
nk_define_dots_pack_entries_rocm_(f64, rocm, nk_f64_t, nk_dots_sumsq_lane_f64_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, f64, rocm, f64, nk_dots_tile_f64_rocm_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_F32
nk_define_dots_pack_entries_rocm_(f32, rocm, nk_f64_t, nk_dots_sumsq_lane_f32_rocm_, NUMKONG_NULL)
static __global__ void __launch_bounds__(nk_dots_pack_threads_simt_k, 1)
    nk_dots_pack_transposed_b32_rocm_kernel_(nk_byte_t const *b, nk_size_t depth, nk_size_t b_stride, nk_byte_t *rows,
                                             nk_size_t row_values, nk_size_t columns_begin, nk_size_t columns_end) {
    nk_dots_pack_transpose_simt_(b, 4, depth, b_stride, rows, row_values, columns_begin, columns_end);
}
nk_define_dots_pack_transposed_entries_simt_(f32, rocm, nk_dots_pack_transposed_b32_rocm_kernel_,
                                             nk_dots_pack_f32_rocm_kernel_, NUMKONG_NULL, rocm)
nk_define_dots_entries_rocm_(dot, f32, rocm, f64, nk_dots_tile_f32_rocm_, NUMKONG_NULL, simt)
#endif

#if NUMKONG_DTYPE_BF16
/** Rescans the norms of a BF16 pack near F32's range, after the pack kernel wrote them. */
static __global__ void __launch_bounds__(nk_dots_pack_threads_simt_k, 1)
    nk_dots_pack_finalize_bf16_rocm_kernel_(nk_byte_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t,
                                            nk_size_t b_stride, nk_byte_t *b_packed, nk_size_t columns_begin,
                                            nk_size_t columns_end, nk_size_t depth_values_padded) {
    nk_dots_pack_finalize_bf16_simt_(b, column_count, depth, b_stride, b_packed, columns_begin, columns_end,
                                     depth_values_padded);
}
nk_define_dots_pack_entries_rocm_(bf16, rocm, nk_f32_t, nk_dots_sumsq_lane_bf16_rocm_,
                                  nk_dots_pack_finalize_bf16_rocm_kernel_)
nk_define_dots_pack_transposed_entries_simt_(bf16, rocm, nk_dots_pack_transposed_b16_rocm_kernel_,
                                             nk_dots_pack_bf16_rocm_kernel_, nk_dots_pack_finalize_bf16_rocm_kernel_,
                                             rocm)
nk_define_dots_entries_rocm_(dot, bf16, rocm, f32, nk_dots_tile_bf16_rocm_, nk_dots_join_f32_rocm_kernel_, simt)

/** Runs @c nk_dots_packed_gradients_bf16_simt_ on every block. */
static __global__ void __launch_bounds__(nk_dots_threads_simt_k)
    nk_dots_packed_gradients_bf16_rocm_kernel_(nk_dots_gradients_arguments_t arguments) {
    nk_dots_packed_gradients_bf16_simt_(&arguments);
}
NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_bf16_rocm(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}
NUMKONG_API nk_status_t nk_dots_packed_gradients_bf16_rocm(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                           nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t depth, nk_size_t c_gradient_stride,
                                                           nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                           void *workspace, nk_size_t workspace_bytes,
                                                           nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_dots_packed_gradients_launch_rocm_((void const *)nk_dots_packed_gradients_bf16_rocm_kernel_, c_gradient,
                                                 a, b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                                                 b_gradient_stride, stream);
}
#endif
#if NUMKONG_DTYPE_F16
nk_define_dots_pack_entries_rocm_(f16, rocm, nk_f32_t, nk_dots_sumsq_lane_f16_rocm_, NUMKONG_NULL)
nk_define_dots_pack_transposed_entries_simt_(f16, rocm, nk_dots_pack_transposed_b16_rocm_kernel_,
                                             nk_dots_pack_f16_rocm_kernel_, NUMKONG_NULL, rocm)
nk_define_dots_entries_rocm_(dot, f16, rocm, f32, nk_dots_tile_f16_rocm_, nk_dots_join_f32_rocm_kernel_, simt)

/** Runs @c nk_dots_packed_gradients_f16_simt_ on every block. */
static __global__ void __launch_bounds__(nk_dots_threads_simt_k)
    nk_dots_packed_gradients_f16_rocm_kernel_(nk_dots_gradients_arguments_t arguments) {
    nk_dots_packed_gradients_f16_simt_(&arguments);
}
NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_f16_rocm(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                    nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}
NUMKONG_API nk_status_t nk_dots_packed_gradients_f16_rocm(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                          nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t depth, nk_size_t c_gradient_stride,
                                                          nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                          void *workspace, nk_size_t workspace_bytes,
                                                          nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_dots_packed_gradients_launch_rocm_((void const *)nk_dots_packed_gradients_f16_rocm_kernel_, c_gradient, a,
                                                 b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                                                 b_gradient_stride, stream);
}
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_entries_rocm_(e5m2, rocm, nk_f32_t, nk_dots_sumsq_lane_e5m2_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, e5m2, rocm, f32, nk_dots_tile_e5m2_rocm_, nk_dots_join_f32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_entries_rocm_(e4m3, rocm, nk_f32_t, nk_dots_sumsq_lane_e4m3_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, e4m3, rocm, f32, nk_dots_tile_e4m3_rocm_, nk_dots_join_f32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_entries_rocm_(e3m2, rocm, nk_f32_t, nk_dots_sumsq_lane_e3m2_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, e3m2, rocm, f32, nk_dots_tile_e3m2_rocm_, nk_dots_join_f32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_entries_rocm_(e2m3, rocm, nk_f32_t, nk_dots_sumsq_lane_e2m3_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, e2m3, rocm, f32, nk_dots_tile_e2m3_rocm_, nk_dots_join_f32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_entries_rocm_(e2m1, rocm, nk_f32_t, nk_dots_sumsq_lane_e2m1_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, e2m1, rocm, f32, nk_dots_tile_e2m1_rocm_, nk_dots_join_f32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_I8
nk_define_dots_pack_entries_rocm_(i8, rocm, nk_u32_t, nk_dots_sumsq_lane_i8_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, i8, rocm, i32, nk_dots_tile_i8_rocm_, nk_dots_join_u32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_U8
nk_define_dots_pack_entries_rocm_(u8, rocm, nk_u32_t, nk_dots_sumsq_lane_u8_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, u8, rocm, u32, nk_dots_tile_u8_rocm_, nk_dots_join_u32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_I4
nk_define_dots_pack_entries_rocm_(i4, rocm, nk_u32_t, nk_dots_sumsq_lane_i4_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, i4, rocm, i32, nk_dots_tile_i4_rocm_, nk_dots_join_u32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_U4
nk_define_dots_pack_entries_rocm_(u4, rocm, nk_u32_t, nk_dots_sumsq_lane_u4_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, u4, rocm, u32, nk_dots_tile_u4_rocm_, nk_dots_join_u32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_entries_rocm_(nvfp4, rocm, nk_dot_wide_sum_t, nk_dots_sumsq_lane_nvfp4_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, nvfp4, rocm, f32, nk_dots_tile_nvfp4_rocm_, nk_dots_join_wide_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_rocm_(mxfp4, rocm, nk_dot_wide_sum_t, nk_dots_sumsq_lane_mxfp4_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, mxfp4, rocm, f32, nk_dots_tile_mxfp4_rocm_, nk_dots_join_wide_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_rocm_(mxfp6e2m3, rocm, nk_dot_wide_sum_t, nk_dots_sumsq_lane_mxfp6e2m3_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, mxfp6e2m3, rocm, f32, nk_dots_tile_mxfp6e2m3_rocm_, nk_dots_join_wide_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_entries_rocm_(mxfp6e3m2, rocm, nk_dot_wide_sum_t, nk_dots_sumsq_lane_mxfp6e3m2_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, mxfp6e3m2, rocm, f32, nk_dots_tile_mxfp6e3m2_rocm_, nk_dots_join_wide_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_entries_rocm_(mxfp8e4m3, rocm, nk_dot_wide_sum_t, nk_dots_sumsq_lane_mxfp8e4m3_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, mxfp8e4m3, rocm, f32, nk_dots_tile_mxfp8e4m3_rocm_, nk_dots_join_wide_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_rocm_(mxfp8e5m2, rocm, nk_dot_wide_sum_t, nk_dots_sumsq_lane_mxfp8e5m2_rocm_, NUMKONG_NULL)
nk_define_dots_entries_rocm_(dot, mxfp8e5m2, rocm, f32, nk_dots_tile_mxfp8e5m2_rocm_, nk_dots_join_wide_rocm_kernel_,
                             simt)
#endif
#endif // NUMKONG_FAMILY_DOTS
#endif // NUMKONG_TARGET_ROCM

#pragma endregion Baseline Kernels

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_DOTS_ROCM_CUH
