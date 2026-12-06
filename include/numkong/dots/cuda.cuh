/**
 *  @file include/numkong/dots/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief The @c cuda baseline of batched dot products: its F64, B32 and block-scaled tiles over
 *      the portable stages of <tt>dots/simt.cuh</tt>, the pack and tile launches, the generators every
 *      CUDA capability instantiates its exports with, and the baseline exports.
 *
 *  NVIDIA stages depth in F32 words for its FMA, and folds bytes and nibbles widened to bytes
 *  through @c dp4a, which every device since Pascal runs.
 *
 *  @sa include/numkong/dots/simt.cuh
 *  @sa include/numkong/dots/rocm.cuh
 */
#ifndef NUMKONG_DOTS_CUDA_CUH
#define NUMKONG_DOTS_CUDA_CUH

#if NUMKONG_ARCH_CUDA_

#include "numkong/cuda.cuh"
#include "numkong/dots/simt.cuh"

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Instructions

/** Adds the four signed byte products of @p a and @p b to @p sum with Pascal's @c dp4a . */
NUMKONG_DEVICE nk_i32_t nk_dot_i8x4_cuda_(nk_u32_t a, nk_u32_t b, nk_i32_t sum) { return __dp4a((int)a, (int)b, sum); }

/** Adds the four unsigned byte products of @p a and @p b to @p sum with Pascal's @c dp4a . */
NUMKONG_DEVICE nk_u32_t nk_dot_u8x4_cuda_(nk_u32_t a, nk_u32_t b, nk_u32_t sum) { return __dp4a(a, b, sum); }

#pragma endregion Instructions

/*  The baseline tiles over the portable stages: each launches the SIMT shape under its own stem, so
 *  the generators paste it, and folds, merges and rounds through NVIDIA's instructions. */
#pragma region Baseline Tiles

enum {
    nk_cross_threads_f64_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_f64_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_f32_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_f32_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_bf16_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_bf16_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_f16_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_f16_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_e5m2_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_e5m2_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_e4m3_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_e4m3_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_e3m2_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_e3m2_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_e2m3_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_e2m3_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_e2m1_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_e2m1_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_i8_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_i8_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_u8_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_u8_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_i4_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_i4_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_u4_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_u4_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_nvfp4_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_nvfp4_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_mxfp4_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_mxfp4_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_mxfp8e4m3_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_mxfp8e4m3_cuda_k = nk_cross_tile_simt_k,
    nk_cross_threads_mxfp8e5m2_cuda_k = nk_cross_threads_simt_k,
    nk_cross_tile_mxfp8e5m2_cuda_k = nk_cross_tile_simt_k,
};

/** Adds a × b into a running sum through Dot2's TwoProd and TwoSum, with both errors kept apart. */
NUMKONG_DEVICE void nk_cross_step_dot2_f64_cuda_(nk_f64_t a, nk_f64_t b, nk_f64_t *sum, nk_f64_t *compensation) {
    nk_f64_t const product = nk_f64_mul_rn_cuda_(a, b), product_error = __fma_rn(a, b, -product);
    nk_f64_t const total = nk_f64_add_rn_cuda_(*sum, product), virtual_addend = nk_f64_sub_rn_cuda_(total, *sum);
    nk_f64_t const augend_error = nk_f64_sub_rn_cuda_(*sum, nk_f64_sub_rn_cuda_(total, virtual_addend));
    nk_f64_t const sum_error = nk_f64_add_rn_cuda_(augend_error, nk_f64_sub_rn_cuda_(product, virtual_addend));
    *sum = total;
    *compensation = nk_f64_add_rn_cuda_(*compensation, nk_f64_add_rn_cuda_(sum_error, product_error));
}

/** Merges the running sum of lane <tt>lane ^ offset</tt> into this one, through TwoSum. */
NUMKONG_DEVICE void nk_cross_merge_lanes_dot2_f64_cuda_(unsigned offset, nk_f64_t *sum, nk_f64_t *compensation) {
    nk_f64_t const other_sum = nk_shuffle_xor_f64_cuda_(*sum, offset);
    nk_f64_t const other_compensation = nk_shuffle_xor_f64_cuda_(*compensation, offset);
    nk_f64_t const total = nk_f64_add_rn_cuda_(*sum, other_sum), virtual_addend = nk_f64_sub_rn_cuda_(total, *sum);
    nk_f64_t const augend_error = nk_f64_sub_rn_cuda_(*sum, nk_f64_sub_rn_cuda_(total, virtual_addend));
    nk_f64_t const sum_error = nk_f64_add_rn_cuda_(augend_error, nk_f64_sub_rn_cuda_(other_sum, virtual_addend));
    *sum = total;
    *compensation = nk_f64_add_rn_cuda_(nk_f64_add_rn_cuda_(*compensation, other_compensation), sum_error);
}

/** Folds one staged slab into this thread's grid of F64 sums and their Dot2 compensations. */
NUMKONG_DEVICE void nk_cross_fold_slab_dot2_f64_cuda_(
    nk_f64_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_f64_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_f64_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k],
    nk_f64_t compensations[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
#pragma unroll nk_cross_slab_simt_k
    for (unsigned offset = 0; offset != nk_cross_slab_simt_k; ++offset) {
        nk_f64_t a_values[nk_cross_thread_tile_simt_k], b_values[nk_cross_thread_tile_simt_k];
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned step = 0; step != nk_cross_thread_tile_simt_k; ++step)
            a_values[step] = a_slab[offset][thread_row + nk_cross_grid_side_simt_k * step],
            b_values[step] = b_slab[offset][thread_column + nk_cross_grid_side_simt_k * step];
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                nk_cross_step_dot2_f64_cuda_(a_values[row_step], b_values[column_step], &sums[row_step][column_step],
                                             &compensations[row_step][column_step]);
    }
}

/** Squares the values this thread staged into the Dot2 norms of its rows, and for a Gram matrix of
 *  its columns too. */
NUMKONG_DEVICE void nk_cross_accumulate_norms_f64_cuda_(nk_diagonal_band_t band,
                                                        nk_f64_t const a_values[nk_cross_loads_simt_k],
                                                        nk_f64_t const b_values[nk_cross_loads_simt_k],
                                                        nk_f64_t a_norms[nk_cross_loads_simt_k][2],
                                                        nk_f64_t b_norms[nk_cross_loads_simt_k][2]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_cross_step_dot2_f64_cuda_(a_values[step], a_values[step], &a_norms[step][0], &a_norms[step][1]);
        if (nk_cross_symmetric_simt_(band))
            nk_cross_step_dot2_f64_cuda_(b_values[step], b_values[step], &b_norms[step][0], &b_norms[step][1]);
    }
}

/** Merges the Dot2 norms of the threads staging each row across its lanes, rounding each once. */
NUMKONG_DEVICE void nk_cross_round_norms_f64_cuda_(nk_diagonal_band_t band, nk_f64_t a_norms[nk_cross_loads_simt_k][2],
                                                   nk_f64_t b_norms[nk_cross_loads_simt_k][2],
                                                   nk_f64_t a_rounded[nk_cross_loads_simt_k],
                                                   nk_f64_t b_rounded[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
#pragma unroll nk_cross_slab_log2_simt_k
        for (unsigned level = 0; level != nk_cross_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_cross_slab_simt_k >> (level + 1);
            nk_cross_merge_lanes_dot2_f64_cuda_(offset, &a_norms[step][0], &a_norms[step][1]);
            if (nk_cross_symmetric_simt_(band))
                nk_cross_merge_lanes_dot2_f64_cuda_(offset, &b_norms[step][0], &b_norms[step][1]);
        }
        a_rounded[step] = nk_f64_compensated_sum_cuda_(a_norms[step][0], a_norms[step][1]);
        b_rounded[step] = nk_f64_compensated_sum_cuda_(b_norms[step][0], b_norms[step][1]);
    }
}

/** Merges the F64 norms of the threads staging each row across its lanes. */
NUMKONG_DEVICE void nk_cross_merge_norms_f64_cuda_(nk_diagonal_band_t band, nk_f64_t a_norms[nk_cross_loads_simt_k],
                                                   nk_f64_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step)
#pragma unroll nk_cross_slab_log2_simt_k
        for (unsigned level = 0; level != nk_cross_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_cross_slab_simt_k >> (level + 1);
            a_norms[step] = nk_f64_add_rn_cuda_(a_norms[step], nk_shuffle_xor_f64_cuda_(a_norms[step], offset));
            if (nk_cross_symmetric_simt_(band))
                b_norms[step] = nk_f64_add_rn_cuda_(b_norms[step], nk_shuffle_xor_f64_cuda_(b_norms[step], offset));
        }
}

/**
 *  @brief The GEMM of one 64 × 64 output tile of F64 inputs, in Dot2.
 *
 *  Tensor-core F64 MMA never exposes a product's rounding error, which Dot2 needs, and outside the
 *  8.0 and 9.0 datacenter parts it runs no faster than these FMAs.
 */
NUMKONG_DEVICE void nk_cross_tile_f64_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-element stride that would put a slab's stores on one bank.
    __shared__ nk_f64_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f64_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f64_t norms[2][nk_cross_tile_simt_k];

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_f64_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        nk_f64_t compensations[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        nk_f64_t a_norms[nk_cross_loads_simt_k][2] = {{0}}, b_norms[nk_cross_loads_simt_k][2] = {{0}};
        for (nk_size_t slab = 0; slab < arguments->depth; slab += nk_cross_slab_simt_k) {
            nk_f64_t a_values[nk_cross_loads_simt_k], b_values[nk_cross_loads_simt_k];
            nk_cross_stage_slab_f64_simt_(arguments, first_row, first_column, slab, a_slab, b_slab, a_values, b_values);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_f64_cuda_(band, a_values, b_values, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_dot2_f64_cuda_(a_slab, b_slab, sums, compensations);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_f64_t a_rounded[nk_cross_loads_simt_k], b_rounded[nk_cross_loads_simt_k];
            nk_cross_round_norms_f64_cuda_(band, a_norms, b_norms, a_rounded, b_rounded);
            nk_cross_publish_norms_f64_simt_(band, arguments, first_column, a_rounded, b_rounded, norms);
        }
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step] = nk_f64_compensated_sum_cuda_(sums[row_step][column_step],
                                                                           compensations[row_step][column_step]);
        nk_cross_store_tile_f64_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of F32 inputs: exact mantissa products summed in anchored
 *  I64 and flushed into F64 every 128 terms, norms alike, while a tile holding Inf or NaN refolds
 *  in plain F64. */
NUMKONG_DEVICE void nk_cross_tile_f32_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-element stride that would put a slab's stores on one bank.
    __shared__ nk_cross_f32_parts_simt_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_cross_f32_parts_simt_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f64_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const flush_slabs = (nk_size_t)nk_cross_anchored_flush_terms_simt_k / nk_cross_slab_simt_k;

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_cross_anchored_i64_simt_t anchored[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_cross_anchored_i64_simt_t a_anchored_norms[nk_cross_loads_simt_k] = {{0}};
        nk_cross_anchored_i64_simt_t b_anchored_norms[nk_cross_loads_simt_k] = {{0}};
        nk_f64_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        nk_f64_t a_norms[nk_cross_loads_simt_k] = {0}, b_norms[nk_cross_loads_simt_k] = {0};
        int nonfinite = 0;
        for (nk_size_t slab = 0; slab < arguments->depth; slab += nk_cross_slab_simt_k) {
            nk_cross_f32_parts_simt_t a_parts[nk_cross_loads_simt_k], b_parts[nk_cross_loads_simt_k];
            nk_cross_stage_slab_f32_parts_simt_(arguments, first_row, first_column, slab, a_slab, b_slab, a_parts,
                                                b_parts, &nonfinite);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_anchored_f32_simt_(band, a_parts, b_parts, a_anchored_norms,
                                                             b_anchored_norms);
            __syncthreads();
            nk_cross_fold_slab_anchored_f32_simt_(a_slab, b_slab, anchored);
            __syncthreads();
            if (slab / nk_cross_slab_simt_k % flush_slabs == flush_slabs - 1)
                nk_cross_flush_tile_anchored_i64_simt_(anchored, sums, a_anchored_norms, b_anchored_norms, a_norms,
                                                       b_norms);
        }
        nk_cross_flush_tile_anchored_i64_simt_(anchored, sums, a_anchored_norms, b_anchored_norms, a_norms, b_norms);
        if (metric != nk_cross_metric_dot_k) nk_cross_merge_norms_f64_cuda_(band, a_norms, b_norms);
        if (__syncthreads_or(nonfinite))
            nk_cross_refold_tile_f32_simt_(band, arguments, first_row, first_column, sums, a_norms, b_norms);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_publish_norms_f64_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        nk_cross_store_tile_f64_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** Reads the words of this thread's rows and columns of a staged slab at @p offset. */
NUMKONG_DEVICE void nk_cross_slab_words_cuda_(nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
                                              nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
                                              unsigned offset, nk_u32_t a_words[nk_cross_thread_tile_simt_k],
                                              nk_u32_t b_words[nk_cross_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
#pragma unroll nk_cross_thread_tile_simt_k
    for (unsigned step = 0; step != nk_cross_thread_tile_simt_k; ++step)
        a_words[step] = a_slab[offset][thread_row + nk_cross_grid_side_simt_k * step],
        b_words[step] = b_slab[offset][thread_column + nk_cross_grid_side_simt_k * step];
}

/** Folds one word of each operand into @p sum as F32 words, by one FMA. */
NUMKONG_DEVICE void nk_cross_fold_f32_cuda_(nk_fui32_t *sum, nk_u32_t a, nk_u32_t b) {
    sum->f = __fmaf_rn(__uint_as_float(a), __uint_as_float(b), sum->f);
}

/** Folds one staged slab of F32 words into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_f32_cuda_(
    nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k]) {
#pragma unroll nk_cross_slab_simt_k
    for (unsigned offset = 0; offset != nk_cross_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_cross_thread_tile_simt_k], b_words[nk_cross_thread_tile_simt_k];
        nk_cross_slab_words_cuda_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                nk_cross_fold_f32_cuda_(&sums[row_step][column_step], a_words[row_step], b_words[column_step]);
    }
}

/** Squares the words this thread staged into the norms of its rows, and for a Gram matrix of its
 *  columns too. */
NUMKONG_DEVICE void nk_cross_accumulate_norms_f32_cuda_(nk_diagonal_band_t band,
                                                        nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                        nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                        nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                        nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_cross_fold_f32_cuda_(&a_norms[step], a_words[step], a_words[step]);
        if (nk_cross_symmetric_simt_(band)) nk_cross_fold_f32_cuda_(&b_norms[step], b_words[step], b_words[step]);
    }
}

/** Folds one word of each operand into @p sum as signed bytes, by @c dp4a. */
NUMKONG_DEVICE void nk_cross_fold_i8x4_cuda_(nk_fui32_t *sum, nk_u32_t a, nk_u32_t b) {
    sum->i = nk_dot_i8x4_cuda_(a, b, sum->i);
}

/** Folds one staged slab of signed bytes into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_i8x4_cuda_(
    nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k]) {
#pragma unroll nk_cross_slab_simt_k
    for (unsigned offset = 0; offset != nk_cross_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_cross_thread_tile_simt_k], b_words[nk_cross_thread_tile_simt_k];
        nk_cross_slab_words_cuda_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                nk_cross_fold_i8x4_cuda_(&sums[row_step][column_step], a_words[row_step], b_words[column_step]);
    }
}

/** Squares the words this thread staged into the norms of its rows, and for a Gram matrix of its
 *  columns too. */
NUMKONG_DEVICE void nk_cross_accumulate_norms_i8x4_cuda_(nk_diagonal_band_t band,
                                                         nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                         nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                         nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                         nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_cross_fold_i8x4_cuda_(&a_norms[step], a_words[step], a_words[step]);
        if (nk_cross_symmetric_simt_(band)) nk_cross_fold_i8x4_cuda_(&b_norms[step], b_words[step], b_words[step]);
    }
}

/** Folds one word of each operand into @p sum as unsigned bytes, by @c dp4a. */
NUMKONG_DEVICE void nk_cross_fold_u8x4_cuda_(nk_fui32_t *sum, nk_u32_t a, nk_u32_t b) {
    sum->u = nk_dot_u8x4_cuda_(a, b, sum->u);
}

/** Folds one staged slab of unsigned bytes into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_u8x4_cuda_(
    nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k]) {
#pragma unroll nk_cross_slab_simt_k
    for (unsigned offset = 0; offset != nk_cross_slab_simt_k; ++offset) {
        nk_u32_t a_words[nk_cross_thread_tile_simt_k], b_words[nk_cross_thread_tile_simt_k];
        nk_cross_slab_words_cuda_(a_slab, b_slab, offset, a_words, b_words);
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                nk_cross_fold_u8x4_cuda_(&sums[row_step][column_step], a_words[row_step], b_words[column_step]);
    }
}

/** Squares the words this thread staged into the norms of its rows, and for a Gram matrix of its
 *  columns too. */
NUMKONG_DEVICE void nk_cross_accumulate_norms_u8x4_cuda_(nk_diagonal_band_t band,
                                                         nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                         nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                         nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                         nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_cross_fold_u8x4_cuda_(&a_norms[step], a_words[step], a_words[step]);
        if (nk_cross_symmetric_simt_(band)) nk_cross_fold_u8x4_cuda_(&b_norms[step], b_words[step], b_words[step]);
    }
}

/** Adds lane <tt>lane ^ offset</tt>'s F32 sum into @p sum. */
NUMKONG_DEVICE nk_fui32_t nk_cross_merge_lanes_f32_cuda_(unsigned offset, nk_fui32_t sum) {
    nk_fui32_t other;
    other.u = nk_shuffle_xor_u32_cuda_(sum.u, offset);
    sum.f += other.f;
    return sum;
}

/** Adds lane <tt>lane ^ offset</tt>'s integer sum into @p sum, wrapping. */
NUMKONG_DEVICE nk_fui32_t nk_cross_merge_lanes_u32_cuda_(unsigned offset, nk_fui32_t sum) {
    nk_fui32_t other;
    other.u = nk_shuffle_xor_u32_cuda_(sum.u, offset);
    sum.u += other.u;
    return sum;
}

/** Merges the F32 norms of the threads staging each row across its lanes. */
NUMKONG_DEVICE void nk_cross_merge_norms_f32_cuda_(nk_diagonal_band_t band, nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                   nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step)
#pragma unroll nk_cross_slab_log2_simt_k
        for (unsigned level = 0; level != nk_cross_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_cross_slab_simt_k >> (level + 1);
            a_norms[step] = nk_cross_merge_lanes_f32_cuda_(offset, a_norms[step]);
            if (nk_cross_symmetric_simt_(band)) b_norms[step] = nk_cross_merge_lanes_f32_cuda_(offset, b_norms[step]);
        }
}

/** Merges the integer norms of the threads staging each row across its lanes. */
NUMKONG_DEVICE void nk_cross_merge_norms_u32_cuda_(nk_diagonal_band_t band, nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                   nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step)
#pragma unroll nk_cross_slab_log2_simt_k
        for (unsigned level = 0; level != nk_cross_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_cross_slab_simt_k >> (level + 1);
            a_norms[step] = nk_cross_merge_lanes_u32_cuda_(offset, a_norms[step]);
            if (nk_cross_symmetric_simt_(band)) b_norms[step] = nk_cross_merge_lanes_u32_cuda_(offset, b_norms[step]);
        }
}

/** The GEMM of one 64 × 64 output tile of BF16 words, folded in F32. */
NUMKONG_DEVICE void nk_cross_tile_bf16_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f32x1_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_bf16_f32x1_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_f32_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_cuda_(band, a_norms, b_norms);
            nk_cross_rescan_norms_bf16_simt_(band, arguments, first_row, first_column, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_rescan_cells_bf16_simt_(band, metric, arguments, first_row, first_column, nk_cross_tile_simt_k,
                                             norms[0], norms[1]);
    }
}

/** The GEMM of one 64 × 64 output tile of F16 words, folded in F32. */
NUMKONG_DEVICE void nk_cross_tile_f16_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f32x1_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_f16_f32x1_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_f32_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E5M2 words, folded in F32. */
NUMKONG_DEVICE void nk_cross_tile_e5m2_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f32x1_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e5m2_f32x1_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_f32_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E4M3 words, folded in F32. */
NUMKONG_DEVICE void nk_cross_tile_e4m3_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f32x1_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e4m3_f32x1_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_f32_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E3M2 words, folded in F32. */
NUMKONG_DEVICE void nk_cross_tile_e3m2_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f32x1_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e3m2_f32x1_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_f32_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E2M3 words, folded in F32. */
NUMKONG_DEVICE void nk_cross_tile_e2m3_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f32x1_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e2m3_f32x1_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_f32_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E2M1 words, folded in F32. */
NUMKONG_DEVICE void nk_cross_tile_e2m1_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f32x1_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e2m1_f32x1_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_f32_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of I8 words, folded by dp4a. */
NUMKONG_DEVICE void nk_cross_tile_i8_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                           nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_b8x4_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_i8_b8x4_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab, a_words,
                                              b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_i8x4_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_i8x4_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_u32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_integer_simt_(nk_cross_norm_i32_k, band, metric, arguments, first_row, first_column, sums,
                                          norms);
    }
}

/** The GEMM of one 64 × 64 output tile of U8 words, folded by dp4a. */
NUMKONG_DEVICE void nk_cross_tile_u8_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                           nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_b8x4_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_u8_b8x4_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab, a_words,
                                              b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_u8x4_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_u8x4_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_u32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_integer_simt_(nk_cross_norm_u32_k, band, metric, arguments, first_row, first_column, sums,
                                          norms);
    }
}

/** The GEMM of one 64 × 64 output tile of I4 words widened to bytes, folded by dp4a. */
NUMKONG_DEVICE void nk_cross_tile_i4_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                           nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_b8x4_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_i4_i4x4_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab, a_words,
                                              b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_i8x4_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_i8x4_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_u32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_integer_simt_(nk_cross_norm_i32_k, band, metric, arguments, first_row, first_column, sums,
                                          norms);
    }
}

/** The GEMM of one 64 × 64 output tile of U4 words widened to bytes, folded by dp4a. */
NUMKONG_DEVICE void nk_cross_tile_u4_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                           nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_b8x4_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_u4_u4x4_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab, a_words,
                                              b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_accumulate_norms_u8x4_cuda_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_u8x4_cuda_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_u32_cuda_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_integer_simt_(nk_cross_norm_u32_k, band, metric, arguments, first_row, first_column, sums,
                                          norms);
    }
}

/** Stages one slab of E2M1 codes of A and B as F32 bits, zeros past the rows. */
NUMKONG_DEVICE void nk_cross_stage_scaled_slab_e2m1_cuda_(
    nk_cross_tile_arguments_t const *arguments, nk_size_t first_row, nk_size_t first_column, nk_size_t slab,
    nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_cross_cell_simt_t const cell = nk_cross_cell_simt_(arguments, first_row, first_column, slab,
                                                              arguments->depth, step);
        a_slab[cell.offset][cell.tile_row] = cell.a_row ? __float_as_uint(nk_e2m1_load_f32_simt_(cell.a_row, cell.word))
                                                        : 0;
        b_slab[cell.offset][cell.tile_row] = cell.b_row ? __float_as_uint(nk_e2m1_load_f32_simt_(cell.b_row, cell.word))
                                                        : 0;
    }
}

/** Stages one slab of E4M3 codes of A and B as F32 bits, zeros past the rows. */
NUMKONG_DEVICE void nk_cross_stage_scaled_slab_e4m3_cuda_(
    nk_cross_tile_arguments_t const *arguments, nk_size_t first_row, nk_size_t first_column, nk_size_t slab,
    nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_cross_cell_simt_t const cell = nk_cross_cell_simt_(arguments, first_row, first_column, slab,
                                                              arguments->depth, step);
        a_slab[cell.offset][cell.tile_row] = cell.a_row ? __float_as_uint(nk_e4m3_load_f32_simt_(cell.a_row, cell.word))
                                                        : 0;
        b_slab[cell.offset][cell.tile_row] = cell.b_row ? __float_as_uint(nk_e4m3_load_f32_simt_(cell.b_row, cell.word))
                                                        : 0;
    }
}

/** Stages one slab of E5M2 codes of A and B as F32 bits, zeros past the rows. */
NUMKONG_DEVICE void nk_cross_stage_scaled_slab_e5m2_cuda_(
    nk_cross_tile_arguments_t const *arguments, nk_size_t first_row, nk_size_t first_column, nk_size_t slab,
    nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_cross_cell_simt_t const cell = nk_cross_cell_simt_(arguments, first_row, first_column, slab,
                                                              arguments->depth, step);
        a_slab[cell.offset][cell.tile_row] = cell.a_row ? __float_as_uint(nk_e5m2_load_f32_simt_(cell.a_row, cell.word))
                                                        : 0;
        b_slab[cell.offset][cell.tile_row] = cell.b_row ? __float_as_uint(nk_e5m2_load_f32_simt_(cell.b_row, cell.word))
                                                        : 0;
    }
}

/** Stages the UE8M0 scales of block @p block of the first 64 rows and columns relative to their
 *  bases, zeros past the rows. */
NUMKONG_DEVICE void nk_cross_stage_scales_ue8m0_cuda_(nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                      nk_size_t first_column, nk_size_t block,
                                                      nk_i32_t const bases[2][nk_cross_tile_simt_k],
                                                      nk_f32_t a_scales[nk_cross_tile_simt_k],
                                                      nk_f32_t b_scales[nk_cross_tile_simt_k]) {
    if (threadIdx.x >= nk_cross_tile_simt_k) return;
    nk_size_t const row = first_row + threadIdx.x, column = first_column + threadIdx.x;
    a_scales[threadIdx.x] = row < arguments->rows_end
                                ? nk_cross_relative_scale_ue8m0_simt_(
                                      arguments->a_scales[row * arguments->a_scales_stride + block],
                                      bases[0][threadIdx.x])
                                : 0;
    b_scales[threadIdx.x] = column < arguments->column_count
                                ? nk_cross_relative_scale_ue8m0_simt_(
                                      arguments->b_scales[column * arguments->b_scales_stride + block],
                                      bases[1][threadIdx.x])
                                : 0;
}

/** Stages the UE4M3 scales of block @p block of the first 64 rows and columns relative to their
 *  bases, zeros past the rows. */
NUMKONG_DEVICE void nk_cross_stage_scales_ue4m3_cuda_(nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                      nk_size_t first_column, nk_size_t block,
                                                      nk_i32_t const bases[2][nk_cross_tile_simt_k],
                                                      nk_f32_t a_scales[nk_cross_tile_simt_k],
                                                      nk_f32_t b_scales[nk_cross_tile_simt_k]) {
    if (threadIdx.x >= nk_cross_tile_simt_k) return;
    nk_size_t const row = first_row + threadIdx.x, column = first_column + threadIdx.x;
    a_scales[threadIdx.x] = row < arguments->rows_end
                                ? nk_cross_relative_scale_ue4m3_simt_(
                                      arguments->a_scales[row * arguments->a_scales_stride + block],
                                      bases[0][threadIdx.x])
                                : 0;
    b_scales[threadIdx.x] = column < arguments->column_count
                                ? nk_cross_relative_scale_ue4m3_simt_(
                                      arguments->b_scales[column * arguments->b_scales_stride + block],
                                      bases[1][threadIdx.x])
                                : 0;
}

/** Rebases row <tt>first + threadIdx.x</tt> of @p count rows of nvfp4 codes and its scale row into its
 *  slot of @p bases and @p spreads and, for a @p normalized metric, its squared norm relative to
 *  the base into @p norms, read from @p packed_norms unless it is null; zeros past the rows. */
NUMKONG_DEVICE void nk_cross_rebase_rows_nvfp4_cuda_(unsigned char const *rows, nk_size_t stride,
                                                     unsigned char const *scales, nk_size_t scales_stride,
                                                     nk_size_t first, nk_size_t count, nk_size_t depth, int normalized,
                                                     nk_cross_wide_sum_t const *packed_norms, nk_i32_t *bases,
                                                     nk_i32_t *spreads, nk_f32_t *norms) {
    unsigned const slot = threadIdx.x % nk_cross_tile_simt_k;
    nk_size_t const row = first + slot;
    if (row >= count) {
        bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;
        return;
    }
    nk_i32_t const base = nk_cross_scaled_base_ue4m3_simt_(scales + row * scales_stride, depth / 16, &spreads[slot]);
    bases[slot] = base;
    if (!normalized) norms[slot] = 0;
    else if (packed_norms) norms[slot] = packed_norms[row].sum;
    else norms[slot] = nk_cross_scaled_norm_nvfp4_simt_(rows + row * stride, scales + row * scales_stride, depth, base);
}

/** Rebases row <tt>first + threadIdx.x</tt> of @p count rows of mxfp4 codes and its scale row into its
 *  slot of @p bases and @p spreads and, for a @p normalized metric, its squared norm relative to
 *  the base into @p norms, read from @p packed_norms unless it is null; zeros past the rows. */
NUMKONG_DEVICE void nk_cross_rebase_rows_mxfp4_cuda_(unsigned char const *rows, nk_size_t stride,
                                                     unsigned char const *scales, nk_size_t scales_stride,
                                                     nk_size_t first, nk_size_t count, nk_size_t depth, int normalized,
                                                     nk_cross_wide_sum_t const *packed_norms, nk_i32_t *bases,
                                                     nk_i32_t *spreads, nk_f32_t *norms) {
    unsigned const slot = threadIdx.x % nk_cross_tile_simt_k;
    nk_size_t const row = first + slot;
    if (row >= count) {
        bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;
        return;
    }
    nk_i32_t const base = nk_cross_scaled_base_ue8m0_simt_(scales + row * scales_stride, depth / 32, &spreads[slot]);
    bases[slot] = base;
    if (!normalized) norms[slot] = 0;
    else if (packed_norms) norms[slot] = packed_norms[row].sum;
    else norms[slot] = nk_cross_scaled_norm_mxfp4_simt_(rows + row * stride, scales + row * scales_stride, depth, base);
}

/** Rebases row <tt>first + threadIdx.x</tt> of @p count rows of mxfp8e4m3 codes and its scale row into its
 *  slot of @p bases and @p spreads and, for a @p normalized metric, its squared norm relative to
 *  the base into @p norms, read from @p packed_norms unless it is null; zeros past the rows. */
NUMKONG_DEVICE void nk_cross_rebase_rows_mxfp8e4m3_cuda_(unsigned char const *rows, nk_size_t stride,
                                                         unsigned char const *scales, nk_size_t scales_stride,
                                                         nk_size_t first, nk_size_t count, nk_size_t depth,
                                                         int normalized, nk_cross_wide_sum_t const *packed_norms,
                                                         nk_i32_t *bases, nk_i32_t *spreads, nk_f32_t *norms) {
    unsigned const slot = threadIdx.x % nk_cross_tile_simt_k;
    nk_size_t const row = first + slot;
    if (row >= count) {
        bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;
        return;
    }
    nk_i32_t const base = nk_cross_scaled_base_ue8m0_simt_(scales + row * scales_stride, depth / 32, &spreads[slot]);
    bases[slot] = base;
    if (!normalized) norms[slot] = 0;
    else if (packed_norms) norms[slot] = packed_norms[row].sum;
    else
        norms[slot] = nk_cross_scaled_norm_mxfp8e4m3_simt_(rows + row * stride, scales + row * scales_stride, depth,
                                                           base);
}

/** Rebases row <tt>first + threadIdx.x</tt> of @p count rows of mxfp8e5m2 codes and its scale row into its
 *  slot of @p bases and @p spreads and, for a @p normalized metric, its squared norm relative to
 *  the base into @p norms, read from @p packed_norms unless it is null; zeros past the rows. */
NUMKONG_DEVICE void nk_cross_rebase_rows_mxfp8e5m2_cuda_(unsigned char const *rows, nk_size_t stride,
                                                         unsigned char const *scales, nk_size_t scales_stride,
                                                         nk_size_t first, nk_size_t count, nk_size_t depth,
                                                         int normalized, nk_cross_wide_sum_t const *packed_norms,
                                                         nk_i32_t *bases, nk_i32_t *spreads, nk_f32_t *norms) {
    unsigned const slot = threadIdx.x % nk_cross_tile_simt_k;
    nk_size_t const row = first + slot;
    if (row >= count) {
        bases[slot] = 0, spreads[slot] = 0, norms[slot] = 0;
        return;
    }
    nk_i32_t const base = nk_cross_scaled_base_ue8m0_simt_(scales + row * scales_stride, depth / 32, &spreads[slot]);
    bases[slot] = base;
    if (!normalized) norms[slot] = 0;
    else if (packed_norms) norms[slot] = packed_norms[row].sum;
    else
        norms[slot] = nk_cross_scaled_norm_mxfp8e5m2_simt_(rows + row * stride, scales + row * scales_stride, depth,
                                                           base);
}

/** The tensor scales' products as mantissas and powers of two: A with B, A with A, and B with B. */
typedef struct {
    nk_cross_tensor_factor_t dot, a_squares, b_squares;
} nk_cross_scaled_factors_cuda_t;

NUMKONG_DEVICE nk_cross_scaled_factors_cuda_t
nk_cross_scaled_factors_cuda_(nk_cross_tile_arguments_t const *arguments) {
    nk_f32_t const a_tensor_scale = arguments->a_tensor_scale ? *arguments->a_tensor_scale : 1;
    nk_f32_t const b_tensor_scale = arguments->b_tensor_scale ? *arguments->b_tensor_scale : 1;
    nk_cross_scaled_factors_cuda_t factors;
    factors.dot = nk_cross_tensor_factor_simt_(a_tensor_scale, b_tensor_scale);
    factors.a_squares = nk_cross_tensor_factor_simt_(a_tensor_scale, a_tensor_scale);
    factors.b_squares = nk_cross_tensor_factor_simt_(b_tensor_scale, b_tensor_scale);
    return factors;
}

/** Packs row, column and tensor-factor products into the wide dot and squared norms of one output
 *  from its F32 @p total, rebased by both bases. */
NUMKONG_DEVICE void nk_cross_scaled_wide_cuda_(nk_f32_t total, nk_i32_t row_base, nk_i32_t column_base,
                                               nk_f32_t row_norm, nk_f32_t column_norm,
                                               nk_cross_scaled_factors_cuda_t const *factors, nk_cross_wide_sum_t *dot,
                                               nk_cross_wide_sum_t *a_sumsq, nk_cross_wide_sum_t *b_sumsq) {
    dot->sum = total * factors->dot.mantissa, dot->exponent = row_base + column_base + factors->dot.exponent;
    a_sumsq->sum = row_norm * factors->a_squares.mantissa,
    a_sumsq->exponent = 2 * row_base + factors->a_squares.exponent;
    b_sumsq->sum = column_norm * factors->b_squares.mantissa,
    b_sumsq->exponent = 2 * column_base + factors->b_squares.exponent;
}

/** Applies the tensor factors to wide sums that were computed exactly. */
NUMKONG_DEVICE void nk_cross_scaled_apply_factors_cuda_(nk_cross_scaled_factors_cuda_t const *factors,
                                                        nk_cross_wide_sum_t *dot, nk_cross_wide_sum_t *a_sumsq,
                                                        nk_cross_wide_sum_t *b_sumsq) {
    *dot = nk_cross_wide_times_simt_(*dot, factors->dot);
    *a_sumsq = nk_cross_wide_times_simt_(*a_sumsq, factors->a_squares);
    *b_sumsq = nk_cross_wide_times_simt_(*b_sumsq, factors->b_squares);
}

/** Adds the F32 partial sums of a block into the totals, times both relative scales, once the
 *  block ends or the depth does. */
NUMKONG_DEVICE void nk_cross_accumulate_scaled_cuda_(
    nk_size_t slab, nk_size_t depth, nk_size_t block_size, nk_f32_t const a_scales[nk_cross_tile_simt_k],
    nk_f32_t const b_scales[nk_cross_tile_simt_k],
    nk_fui32_t partials[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k],
    nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
    if ((slab + nk_cross_slab_simt_k) % block_size != 0 && slab + nk_cross_slab_simt_k < depth) return;
#pragma unroll nk_cross_thread_tile_simt_k
    for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step) {
            // Scales multiply first: a partial times one edge scale alone can underflow
            totals[row_step][column_step] += partials[row_step][column_step].f *
                                             (a_scales[thread_row + nk_cross_grid_side_simt_k * row_step] *
                                              b_scales[thread_column + nk_cross_grid_side_simt_k * column_step]);
            partials[row_step][column_step].f = 0;
        }
}

/**
 *  @brief The GEMM of nvfp4 in the rebased F32 of the serial backends, each block walking 64 × 64
 *      output tiles with a stride of the grid.
 *
 *  Rows and columns rebase to their largest scale exponent. Every 16-element slab lies inside one
 *  block, so its products gather in F32 partial sums that take both relative scales once the
 *  block ends, and the epilogue applies both bases and the tensor factor once. Outputs whose
 *  spreads leave the rebased window take exact wide sums instead, and packed columns read their
 *  rebased norms from the pack.
 */
NUMKONG_DEVICE void nk_cross_tile_nvfp4_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
    nk_size_t const depth = arguments->depth;
    nk_cross_scaled_factors_cuda_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        // The first barrier retires the previous tile's epilogue reads, the second publishes these.
        __syncthreads();
        if (threadIdx.x < nk_cross_tile_simt_k)
            nk_cross_rebase_rows_nvfp4_cuda_(arguments->a, arguments->a_stride, arguments->a_scales,
                                             arguments->a_scales_stride, first_row, arguments->rows_end, depth,
                                             normalized, NUMKONG_NULL, bases[0], spreads[0], norms[0]);
        else if (threadIdx.x < 2 * nk_cross_tile_simt_k)
            nk_cross_rebase_rows_nvfp4_cuda_(arguments->b, arguments->b_stride, arguments->b_scales,
                                             arguments->b_scales_stride, first_column, arguments->column_count, depth,
                                             normalized, (nk_cross_wide_sum_t const *)arguments->b_norms, bases[1],
                                             spreads[1], norms[1]);
        __syncthreads();
        nk_fui32_t partials[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < depth; slab += nk_cross_slab_simt_k) {
            nk_cross_stage_scaled_slab_e2m1_cuda_(arguments, first_row, first_column, slab, a_slab, b_slab);
            nk_cross_stage_scales_ue4m3_cuda_(arguments, first_row, first_column, slab / 16, bases, a_scales, b_scales);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, partials);
            nk_cross_accumulate_scaled_cuda_(slab, depth, 16, a_scales, b_scales, partials, totals);
            __syncthreads();
        }
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step) {
            unsigned const tile_row = thread_row + nk_cross_grid_side_simt_k * row_step;
            nk_size_t const row = first_row + tile_row;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            nk_f32_t *output = (nk_f32_t *)((unsigned char *)arguments->c + row * arguments->c_stride);
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step) {
                unsigned const tile_column = thread_column + nk_cross_grid_side_simt_k * column_step;
                nk_size_t const column = first_column + tile_column;
                if (column < column_begin || column >= column_end) continue;
                if (!packed && normalized && column == row) {
                    output[column] = 0;
                    continue;
                }
                nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
                nk_cross_scaled_wide_cuda_(totals[row_step][column_step], bases[0][tile_row], bases[1][tile_column],
                                           norms[0][tile_row], norms[1][tile_column], &factors, &dot, &a_sumsq,
                                           &b_sumsq);
                if (nk_cross_scaled_exceeds_simt_(spreads[0][tile_row], spreads[1][tile_column], normalized)) {
                    dot = nk_cross_scaled_exact_wide_nvfp4_simt_(
                        arguments->a + row * arguments->a_stride,
                        arguments->a_scales + row * arguments->a_scales_stride,
                        arguments->b + column * arguments->b_stride,
                        arguments->b_scales + column * arguments->b_scales_stride, depth, &a_sumsq, &b_sumsq);
                    nk_cross_scaled_apply_factors_cuda_(&factors, &dot, &a_sumsq, &b_sumsq);
                }
                output[column] = nk_cross_scaled_metric_simt_(metric, dot, a_sumsq, b_sumsq);
            }
        }
    }
}

/**
 *  @brief The GEMM of mxfp4 in the rebased F32 of the serial backends, each block walking 64 × 64
 *      output tiles with a stride of the grid.
 *
 *  Rows and columns rebase to their largest scale exponent. Every 16-element slab lies inside one
 *  block, so its products gather in F32 partial sums that take both relative scales once the
 *  block ends, and the epilogue applies both bases and the tensor factor once. Outputs whose
 *  spreads leave the rebased window take exact wide sums instead, and packed columns read their
 *  rebased norms from the pack.
 */
NUMKONG_DEVICE void nk_cross_tile_mxfp4_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
    nk_size_t const depth = arguments->depth;
    nk_cross_scaled_factors_cuda_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        // The first barrier retires the previous tile's epilogue reads, the second publishes these.
        __syncthreads();
        if (threadIdx.x < nk_cross_tile_simt_k)
            nk_cross_rebase_rows_mxfp4_cuda_(arguments->a, arguments->a_stride, arguments->a_scales,
                                             arguments->a_scales_stride, first_row, arguments->rows_end, depth,
                                             normalized, NUMKONG_NULL, bases[0], spreads[0], norms[0]);
        else if (threadIdx.x < 2 * nk_cross_tile_simt_k)
            nk_cross_rebase_rows_mxfp4_cuda_(arguments->b, arguments->b_stride, arguments->b_scales,
                                             arguments->b_scales_stride, first_column, arguments->column_count, depth,
                                             normalized, (nk_cross_wide_sum_t const *)arguments->b_norms, bases[1],
                                             spreads[1], norms[1]);
        __syncthreads();
        nk_fui32_t partials[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < depth; slab += nk_cross_slab_simt_k) {
            nk_cross_stage_scaled_slab_e2m1_cuda_(arguments, first_row, first_column, slab, a_slab, b_slab);
            nk_cross_stage_scales_ue8m0_cuda_(arguments, first_row, first_column, slab / 32, bases, a_scales, b_scales);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, partials);
            nk_cross_accumulate_scaled_cuda_(slab, depth, 32, a_scales, b_scales, partials, totals);
            __syncthreads();
        }
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step) {
            unsigned const tile_row = thread_row + nk_cross_grid_side_simt_k * row_step;
            nk_size_t const row = first_row + tile_row;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            nk_f32_t *output = (nk_f32_t *)((unsigned char *)arguments->c + row * arguments->c_stride);
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step) {
                unsigned const tile_column = thread_column + nk_cross_grid_side_simt_k * column_step;
                nk_size_t const column = first_column + tile_column;
                if (column < column_begin || column >= column_end) continue;
                if (!packed && normalized && column == row) {
                    output[column] = 0;
                    continue;
                }
                nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
                nk_cross_scaled_wide_cuda_(totals[row_step][column_step], bases[0][tile_row], bases[1][tile_column],
                                           norms[0][tile_row], norms[1][tile_column], &factors, &dot, &a_sumsq,
                                           &b_sumsq);
                if (nk_cross_scaled_exceeds_simt_(spreads[0][tile_row], spreads[1][tile_column], normalized)) {
                    dot = nk_cross_scaled_exact_wide_mxfp4_simt_(
                        arguments->a + row * arguments->a_stride,
                        arguments->a_scales + row * arguments->a_scales_stride,
                        arguments->b + column * arguments->b_stride,
                        arguments->b_scales + column * arguments->b_scales_stride, depth, &a_sumsq, &b_sumsq);
                    nk_cross_scaled_apply_factors_cuda_(&factors, &dot, &a_sumsq, &b_sumsq);
                }
                output[column] = nk_cross_scaled_metric_simt_(metric, dot, a_sumsq, b_sumsq);
            }
        }
    }
}

/**
 *  @brief The GEMM of mxfp8e4m3 in the rebased F32 of the serial backends, each block walking
 *      64 × 64 output tiles with a stride of the grid.
 *
 *  Rows and columns rebase to their largest scale exponent. Every 16-element slab lies inside one
 *  block, so its products gather in F32 partial sums that take both relative scales once the
 *  block ends, and the epilogue applies both bases and the tensor factor once. Outputs whose
 *  spreads leave the rebased window take exact wide sums instead, and packed columns read their
 *  rebased norms from the pack.
 */
NUMKONG_DEVICE void nk_cross_tile_mxfp8e4m3_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                  nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
    nk_size_t const depth = arguments->depth;
    nk_cross_scaled_factors_cuda_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        // The first barrier retires the previous tile's epilogue reads, the second publishes these.
        __syncthreads();
        if (threadIdx.x < nk_cross_tile_simt_k)
            nk_cross_rebase_rows_mxfp8e4m3_cuda_(arguments->a, arguments->a_stride, arguments->a_scales,
                                                 arguments->a_scales_stride, first_row, arguments->rows_end, depth,
                                                 normalized, NUMKONG_NULL, bases[0], spreads[0], norms[0]);
        else if (threadIdx.x < 2 * nk_cross_tile_simt_k)
            nk_cross_rebase_rows_mxfp8e4m3_cuda_(arguments->b, arguments->b_stride, arguments->b_scales,
                                                 arguments->b_scales_stride, first_column, arguments->column_count,
                                                 depth, normalized, (nk_cross_wide_sum_t const *)arguments->b_norms,
                                                 bases[1], spreads[1], norms[1]);
        __syncthreads();
        nk_fui32_t partials[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < depth; slab += nk_cross_slab_simt_k) {
            nk_cross_stage_scaled_slab_e4m3_cuda_(arguments, first_row, first_column, slab, a_slab, b_slab);
            nk_cross_stage_scales_ue8m0_cuda_(arguments, first_row, first_column, slab / 32, bases, a_scales, b_scales);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, partials);
            nk_cross_accumulate_scaled_cuda_(slab, depth, 32, a_scales, b_scales, partials, totals);
            __syncthreads();
        }
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step) {
            unsigned const tile_row = thread_row + nk_cross_grid_side_simt_k * row_step;
            nk_size_t const row = first_row + tile_row;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            nk_f32_t *output = (nk_f32_t *)((unsigned char *)arguments->c + row * arguments->c_stride);
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step) {
                unsigned const tile_column = thread_column + nk_cross_grid_side_simt_k * column_step;
                nk_size_t const column = first_column + tile_column;
                if (column < column_begin || column >= column_end) continue;
                if (!packed && normalized && column == row) {
                    output[column] = 0;
                    continue;
                }
                nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
                nk_cross_scaled_wide_cuda_(totals[row_step][column_step], bases[0][tile_row], bases[1][tile_column],
                                           norms[0][tile_row], norms[1][tile_column], &factors, &dot, &a_sumsq,
                                           &b_sumsq);
                if (nk_cross_scaled_exceeds_simt_(spreads[0][tile_row], spreads[1][tile_column], normalized)) {
                    dot = nk_cross_scaled_exact_wide_mxfp8e4m3_simt_(
                        arguments->a + row * arguments->a_stride,
                        arguments->a_scales + row * arguments->a_scales_stride,
                        arguments->b + column * arguments->b_stride,
                        arguments->b_scales + column * arguments->b_scales_stride, depth, &a_sumsq, &b_sumsq);
                    nk_cross_scaled_apply_factors_cuda_(&factors, &dot, &a_sumsq, &b_sumsq);
                }
                output[column] = nk_cross_scaled_metric_simt_(metric, dot, a_sumsq, b_sumsq);
            }
        }
    }
}

/**
 *  @brief The GEMM of mxfp8e5m2 in the rebased F32 of the serial backends, each block walking 64 ×
 *      64 output tiles with a stride of the grid.
 *
 *  Rows and columns rebase to their largest scale exponent. Every 16-element slab lies inside one
 *  block, so its products gather in F32 partial sums that take both relative scales once the
 *  block ends, and the epilogue applies both bases and the tensor factor once. Outputs whose
 *  spreads leave the rebased window take exact wide sums instead, and packed columns read their
 *  rebased norms from the pack.
 */
NUMKONG_DEVICE void nk_cross_tile_mxfp8e5m2_cuda_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                  nk_cross_tile_arguments_t const *arguments) {
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
    int const normalized = metric != nk_cross_metric_dot_k, packed = !nk_cross_symmetric_simt_(band);
    nk_size_t const depth = arguments->depth;
    nk_cross_scaled_factors_cuda_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t const first_row = arguments->rows_begin + tile / arguments->column_tiles * nk_cross_tile_simt_k;
        nk_size_t const first_column = tile % arguments->column_tiles * nk_cross_tile_simt_k;
        if (nk_diagonal_band_tile_coverage_simt_(band, (nk_i64_t)first_row, nk_cross_tile_simt_k, first_column,
                                                 nk_cross_tile_simt_k) == nk_diagonal_band_outside_k)
            continue;
        // The first barrier retires the previous tile's epilogue reads, the second publishes these.
        __syncthreads();
        if (threadIdx.x < nk_cross_tile_simt_k)
            nk_cross_rebase_rows_mxfp8e5m2_cuda_(arguments->a, arguments->a_stride, arguments->a_scales,
                                                 arguments->a_scales_stride, first_row, arguments->rows_end, depth,
                                                 normalized, NUMKONG_NULL, bases[0], spreads[0], norms[0]);
        else if (threadIdx.x < 2 * nk_cross_tile_simt_k)
            nk_cross_rebase_rows_mxfp8e5m2_cuda_(arguments->b, arguments->b_stride, arguments->b_scales,
                                                 arguments->b_scales_stride, first_column, arguments->column_count,
                                                 depth, normalized, (nk_cross_wide_sum_t const *)arguments->b_norms,
                                                 bases[1], spreads[1], norms[1]);
        __syncthreads();
        nk_fui32_t partials[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < depth; slab += nk_cross_slab_simt_k) {
            nk_cross_stage_scaled_slab_e5m2_cuda_(arguments, first_row, first_column, slab, a_slab, b_slab);
            nk_cross_stage_scales_ue8m0_cuda_(arguments, first_row, first_column, slab / 32, bases, a_scales, b_scales);
            __syncthreads();
            nk_cross_fold_slab_f32_cuda_(a_slab, b_slab, partials);
            nk_cross_accumulate_scaled_cuda_(slab, depth, 32, a_scales, b_scales, partials, totals);
            __syncthreads();
        }
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step) {
            unsigned const tile_row = thread_row + nk_cross_grid_side_simt_k * row_step;
            nk_size_t const row = first_row + tile_row;
            if (row >= arguments->rows_end) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            nk_f32_t *output = (nk_f32_t *)((unsigned char *)arguments->c + row * arguments->c_stride);
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step) {
                unsigned const tile_column = thread_column + nk_cross_grid_side_simt_k * column_step;
                nk_size_t const column = first_column + tile_column;
                if (column < column_begin || column >= column_end) continue;
                if (!packed && normalized && column == row) {
                    output[column] = 0;
                    continue;
                }
                nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
                nk_cross_scaled_wide_cuda_(totals[row_step][column_step], bases[0][tile_row], bases[1][tile_column],
                                           norms[0][tile_row], norms[1][tile_column], &factors, &dot, &a_sumsq,
                                           &b_sumsq);
                if (nk_cross_scaled_exceeds_simt_(spreads[0][tile_row], spreads[1][tile_column], normalized)) {
                    dot = nk_cross_scaled_exact_wide_mxfp8e5m2_simt_(
                        arguments->a + row * arguments->a_stride,
                        arguments->a_scales + row * arguments->a_scales_stride,
                        arguments->b + column * arguments->b_stride,
                        arguments->b_scales + column * arguments->b_scales_stride, depth, &a_sumsq, &b_sumsq);
                    nk_cross_scaled_apply_factors_cuda_(&factors, &dot, &a_sumsq, &b_sumsq);
                }
                output[column] = nk_cross_scaled_metric_simt_(metric, dot, a_sumsq, b_sumsq);
            }
        }
    }
}

#pragma endregion Baseline Tiles

/*  A lane's Dot2-compensated share of an F64 or F32 column's sum of squares, and the merges of 32
 *  lanes' shares into one packed norm, which the pack generators call for every CUDA capability. */
#pragma region Pack Norms

NUMKONG_DEVICE nk_f64_t nk_f64_lane_sumsq_cuda_(unsigned char const *row, nk_size_t depth, unsigned lane,
                                                unsigned char const *, nk_f32_t) {
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t index = lane; index < depth; index += 32) {
        unsigned long long bits = 0;
        for (unsigned byte = 0; byte < 8; ++byte) bits |= (unsigned long long)row[index * 8 + byte] << (byte * 8);
        nk_f64_t const value = __longlong_as_double((long long)bits);
        nk_cross_step_dot2_f64_cuda_(value, value, &sum, &compensation);
    }
    return nk_f64_compensated_sum_cuda_(sum, compensation);
}

NUMKONG_DEVICE nk_f64_t nk_f32_lane_sumsq_cuda_(unsigned char const *row, nk_size_t depth, unsigned lane,
                                                unsigned char const *, nk_f32_t) {
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t index = lane; index < depth; index += 32) {
        nk_u32_t bits = 0;
        for (unsigned byte = 0; byte < 4; ++byte) bits |= (nk_u32_t)row[index * 4 + byte] << (byte * 8);
        nk_f64_t const value = (nk_f64_t)__uint_as_float(bits);
        nk_cross_step_dot2_f64_cuda_(value, value, &sum, &compensation);
    }
    return nk_f64_compensated_sum_cuda_(sum, compensation);
}

/** A column's norm from each of 32 lanes' F64 shares, merged through TwoSum and rounded once. */
NUMKONG_DEVICE nk_f64_t nk_cross_pack_norm_f64_cuda_(nk_f64_t share) {
    nk_f64_t compensation = 0;
    for (unsigned offset = 16; offset != 0; offset >>= 1)
        nk_cross_merge_lanes_dot2_f64_cuda_(offset, &share, &compensation);
    return nk_f64_compensated_sum_cuda_(share, compensation);
}

/** A column's F32 norm from each of 32 lanes' F32 shares. */
NUMKONG_DEVICE nk_f32_t nk_cross_pack_norm_f32_cuda_(nk_f32_t share) {
    for (unsigned offset = 16; offset != 0; offset >>= 1) share += nk_shuffle_xor_f32_cuda_(share, offset);
    return share;
}

/** A block-scaled column's rebased norm, which lane 0 computes whole and alone stores. */
NUMKONG_DEVICE nk_cross_wide_sum_t nk_cross_pack_norm_cross_wide_sum_cuda_(nk_cross_wide_sum_t norm) { return norm; }

/** A column's U32 norm from each of 32 lanes' exact shares, truncated like the serial backends'. */
NUMKONG_DEVICE nk_u32_t nk_cross_pack_norm_u32_cuda_(nk_u64_t share) {
    for (unsigned offset = 16; offset != 0; offset >>= 1) share += nk_shuffle_xor_u64_cuda_(share, offset);
    return (nk_u32_t)share;
}

/** The warps of a device pack's block, all on one column, the threads they make, and the bytes of
 *  a column one warp copies and norms at a time: enough spans to fill the device on a few hundred
 *  columns of a long depth, each small enough that its norm rereads the copied bytes from the
 *  warp's cache. */
enum {
    nk_cross_pack_warps_k = 32,
    nk_cross_pack_threads_cuda_k = nk_cross_pack_warps_k * 32,
    nk_cross_pack_span_bytes_k = 16384,
};

/*  A device pack splits each column's depth into spans of @c nk_cross_pack_span_bytes_k , which the
 *  warps of the column's block take in turn: each span's norm merges its 32 lanes as above, each
 *  warp adds its spans in their order, and the warps then add in warp order, so the sum depends on
 *  the shape alone. A block-scaled column's norm reads the whole row and its scales at once, so it
 *  is one span. */

NUMKONG_DEVICE nk_size_t nk_cross_pack_norm_spans_f64_cuda_(nk_size_t depth_bytes) {
    return nk_size_divide_round_up_(depth_bytes, nk_cross_pack_span_bytes_k);
}
NUMKONG_DEVICE nk_size_t nk_cross_pack_norm_spans_f32_cuda_(nk_size_t depth_bytes) {
    return nk_size_divide_round_up_(depth_bytes, nk_cross_pack_span_bytes_k);
}
NUMKONG_DEVICE nk_size_t nk_cross_pack_norm_spans_u32_cuda_(nk_size_t depth_bytes) {
    return nk_size_divide_round_up_(depth_bytes, nk_cross_pack_span_bytes_k);
}
NUMKONG_DEVICE nk_size_t nk_cross_pack_norm_spans_cross_wide_sum_cuda_(nk_size_t depth_bytes) {
    return depth_bytes != 0;
}

/** Adds a column's next span norm to the norms of its earlier spans. */
NUMKONG_DEVICE nk_f64_t nk_cross_pack_fold_f64_cuda_(nk_f64_t total, nk_f64_t span) { return total + span; }
NUMKONG_DEVICE nk_f32_t nk_cross_pack_fold_f32_cuda_(nk_f32_t total, nk_f32_t span) { return total + span; }
NUMKONG_DEVICE nk_u32_t nk_cross_pack_fold_u32_cuda_(nk_u32_t total, nk_u32_t span) { return total + span; }
NUMKONG_DEVICE nk_cross_wide_sum_t nk_cross_pack_fold_cross_wide_sum_cuda_(nk_cross_wide_sum_t,
                                                                           nk_cross_wide_sum_t span) {
    return span;
}

#pragma endregion Pack Norms

#pragma region Launchers

/** Whether the device of @p stream reaches the @p a_rows rows of @p a, their @p depth_bytes codes
 *  and @p scale_blocks scales, the @p packed_bytes of @p b_packed, the @p c_rows rows of
 *  @p c_row_bytes at @p c, and the workspace. A row count of zero reaches nothing. */
NUMKONG_INLINE nk_status_t nk_cross_accessible_cuda_(nk_cross_operand_t const *a, nk_size_t a_rows, nk_size_t a_stride,
                                                     nk_size_t depth_bytes, nk_size_t scale_blocks,
                                                     void const *b_packed, nk_size_t packed_bytes, void const *c,
                                                     nk_size_t c_rows, nk_size_t c_stride, nk_size_t c_row_bytes,
                                                     void const *workspace, nk_size_t workspace_bytes,
                                                     nk_stream_t stream) {
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    nk_size_t const a_last = a_rows ? a_rows - 1 : 0;
    nk_size_t const scales_bytes = a_rows && a->scales ? a_last * a->scales_stride + scale_blocks : 0;
    int const reached = nk_memory_accessible_cuda_(a->elements, a_rows ? a_last * a_stride + depth_bytes : 0) &&
                        nk_memory_accessible_cuda_(a->scales, scales_bytes) &&
                        nk_memory_accessible_cuda_(a->tensor_scale, a_rows && a->tensor_scale ? sizeof(nk_f32_t) : 0) &&
                        nk_memory_accessible_cuda_(b_packed, packed_bytes) &&
                        nk_memory_accessible_cuda_(c, c_rows ? (c_rows - 1) * c_stride + c_row_bytes : 0) &&
                        nk_memory_accessible_cuda_(workspace, workspace_bytes);
    nk_device_leave_cuda_(caller);
    return reached ? nk_success_k : nk_device_memory_mismatch_k;
}

/** Validates the contract and launches as many blocks of @p kernel as stay resident, each walking
 *  @p tile × @p tile output tiles with a stride of the grid. @p b_norms holds the packed column
 *  norms a @c packed metric reads, or is null. @p block_size is the block of a block-scaled dtype,
 *  whose @p depth it must divide and whose operands must carry scales unless it is empty, or zero
 *  for plain dtypes. Codes need 16-byte rows, while scales may sit at any byte. */
NUMKONG_INLINE nk_status_t nk_cross_launch_cuda_(void const *kernel, unsigned tile, unsigned threads,
                                                 nk_cross_operand_t const *a, nk_cross_operand_t const *b,
                                                 void const *b_norms, void *c, nk_size_t result_bytes,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_size_t column_count,
                                                 nk_size_t depth, nk_size_t block_size, nk_size_t depth_bytes,
                                                 nk_size_t a_stride, nk_size_t b_stride, nk_size_t c_stride,
                                                 nk_stream_t stream) {
    if (block_size && (depth % block_size || (depth && (!a->scales || !b->scales)))) return nk_unexpected_dimensions_k;
    if ((((nk_size_t)a->elements) | a_stride | ((nk_size_t)b->elements) | b_stride) & 15 ||
        (((nk_size_t)c) | c_stride) & (result_bytes - 1))
        return nk_misaligned_k;
    if (rows_end <= rows_begin || column_count == 0) return nk_success_k;
    nk_size_t const column_tiles = nk_size_divide_round_up_(column_count, tile);
    nk_size_t const tiles = nk_size_divide_round_up_(rows_end - rows_begin, tile) * column_tiles;
    nk_cross_tile_arguments_t arguments;
    arguments.a = (unsigned char const *)a->elements, arguments.b = (unsigned char const *)b->elements;
    arguments.c = c;
    arguments.rows_begin = rows_begin, arguments.rows_end = rows_end, arguments.column_count = column_count;
    arguments.depth = depth, arguments.depth_bytes = depth_bytes, arguments.a_stride = a_stride;
    arguments.b_stride = b_stride;
    arguments.c_stride = c_stride, arguments.column_tiles = column_tiles, arguments.tiles = tiles;
    arguments.depth_slabs = nk_size_divide_round_up_(depth_bytes, 64);
    arguments.b_norms = b_norms;
    arguments.a_scales = a->scales, arguments.b_scales = b->scales;
    arguments.a_scales_stride = a->scales_stride, arguments.b_scales_stride = b->scales_stride;
    arguments.a_tensor_scale = a->tensor_scale, arguments.b_tensor_scale = b->tensor_scale;
    return nk_launch_resident_cuda_(kernel, threads, 0, 0, tiles, &arguments, stream);
}

/** Launches @p kernel with one block of @c nk_cross_pack_warps_k warps per packed column, walked
 *  with a grid stride, which records the packing @p capability and the tensor scale of @p b. */
NUMKONG_INLINE nk_status_t nk_cross_pack_launch_cuda_(void const *kernel, void const *finish_kernel,
                                                      nk_cross_operand_t const *b, nk_size_t column_count,
                                                      nk_size_t depth, nk_size_t depth_bytes, nk_size_t b_stride,
                                                      void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                                      nk_size_t depth_values_padded, nk_capability_t capability,
                                                      nk_size_t scales_stride, nk_stream_t stream) {
    nk_size_t const columns = columns_end > columns_begin ? columns_end - columns_begin : 0;
    nk_size_t const blocks = columns == 0 ? 1 : columns < 65535 ? columns : 65535;
    void const *elements = b->elements;
    nk_u8_t const *scale_values = b->scales;
    nk_size_t scale_values_stride = b->scales_stride;
    nk_f32_t const *tensor_scale = b->tensor_scale;
    void *arguments[14];
    arguments[0] = &elements, arguments[1] = &column_count, arguments[2] = &depth, arguments[3] = &depth_bytes;
    arguments[4] = &b_stride, arguments[5] = &b_packed, arguments[6] = &columns_begin, arguments[7] = &columns_end;
    arguments[8] = &depth_values_padded, arguments[9] = &capability, arguments[10] = &scale_values;
    arguments[11] = &scale_values_stride, arguments[12] = &tensor_scale, arguments[13] = &scales_stride;
    nk_status_t const status = nk_launch_cuda_(kernel, blocks, nk_cross_pack_threads_cuda_k, arguments, 0, stream);
    if (status != nk_success_k || !finish_kernel || !columns) return status;
    nk_size_t const finish_needed = nk_size_divide_round_up_(columns, nk_cross_pack_threads_cuda_k);
    return nk_launch_cuda_(finish_kernel, finish_needed < 65535 ? finish_needed : 65535, nk_cross_pack_threads_cuda_k,
                           arguments, 0, stream);
}

#pragma endregion Launchers

#pragma region Cross Macros

/**
 *  @brief Generates a packed-shape accessor copying a device-resident packed buffer's header back.
 *  @sa nk_define_cross_packed_shape_ for the host-resident original.
 */
#define nk_define_cross_packed_shape_cuda_(input_type_name, isa_suffix)                      \
    NUMKONG_API nk_status_t nk_dots_packed_shape_##input_type_name##_##isa_suffix(           \
        void const *b_packed, nk_size_t *columns, nk_size_t *depth, nk_stream_t stream) {    \
        if ((nk_size_t)b_packed & 15) return nk_misaligned_k;                                \
        nk_cross_packed_buffer_header_t header;                                              \
        nk_status_t const status = nk_read_cuda_(&header, b_packed, sizeof(header), stream); \
        if (status != nk_success_k) return status;                                           \
        if (header.capability != nk_cap_##isa_suffix##_k) return nk_pack_mismatch_k;         \
        *columns = header.column_count, *depth = header.depth_dimensions;                    \
        return nk_success_k;                                                                 \
    }

/**
 *  @brief Generates a pack into the serial layout on the device: its kernel, which gives one
 *      32-lane group to each column, and the launching entry.
 *
 *  The header is written only when @p columns_begin is zero, and each packed column gets its row
 *  and its norm, so disjoint column ranges may be packed by separate calls, exactly as with
 *  @c nk_define_cross_pack_.
 *
 *  @param[in] load_fn Device map from an input byte to its packed byte, the identity unless the
 *      multiply wants a remap.
 *  @param[in] norm_value_type The serial backends' norm type: @c f64, @c f32 or @c u32, or
 *      @c cross_wide_sum for block-scaled columns, rebased to F32 with their base beside.
 *  @param[in] compute_norm_fn Device share of a column's sum of squares for one lane of 32, which
 *      @c nk_cross_pack_norm_f64_cuda_, @c nk_cross_pack_norm_f32_cuda_,
 *      @c nk_cross_pack_norm_u32_cuda_ or @c nk_cross_pack_norm_cross_wide_sum_cuda_ merges.
 *  @sa nk_define_cross_pack_ for the host original.
 */
#define nk_define_cross_pack_rows_cuda_(input_type_name, isa_suffix, input_value_type, packed_value_type, load_fn,     \
                                        norm_value_type, compute_norm_fn, depth_simd_dimensions, dimensions_per_value, \
                                        finish_kernel)                                                                 \
    static __global__ void __launch_bounds__(nk_cross_pack_threads_cuda_k, 1)                                          \
        nk_dots_pack_##input_type_name##_##isa_suffix##_kernel_(                                                       \
            unsigned char const *b, nk_size_t column_count, nk_size_t depth, nk_size_t depth_bytes,                    \
            nk_size_t b_stride, unsigned char *b_packed, nk_size_t columns_begin, nk_size_t columns_end,               \
            nk_size_t depth_values_padded, nk_capability_t capability, unsigned char const *b_scales,                  \
            nk_size_t b_scales_stride, nk_f32_t const *b_tensor_scale, nk_size_t scales_stride) {                      \
        nk_size_t const row_bytes = depth_values_padded * sizeof(nk_##packed_value_type##_t);                          \
        nk_f32_t const tensor_scale = b_tensor_scale ? *b_tensor_scale : 1;                                            \
        if (columns_begin == 0 && blockIdx.x == 0 && threadIdx.x == 0) {                                               \
            nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;                     \
            header->column_count = (nk_u32_t)column_count;                                                             \
            header->depth_dimensions = (nk_u32_t)depth;                                                                \
            header->depth_padded_values = (nk_u32_t)depth_values_padded;                                               \
            header->scales_stride = (nk_u32_t)scales_stride;                                                           \
            header->tensor_scale = tensor_scale;                                                                       \
            header->norms_offset = (nk_u32_t)(sizeof(nk_cross_packed_buffer_header_t) +                                \
                                              column_count * (row_bytes + scales_stride));                             \
            header->capability = capability;                                                                           \
            for (unsigned reserved_index = 0; reserved_index < 8; ++reserved_index)                                    \
                header->reserved[reserved_index] = 0;                                                                  \
        }                                                                                                              \
        unsigned char *rows = b_packed + sizeof(nk_cross_packed_buffer_header_t);                                      \
        unsigned char *scales = rows + column_count * row_bytes;                                                       \
        nk_##norm_value_type##_t *norms = (nk_##norm_value_type##_t *)(scales + column_count * scales_stride);         \
        __shared__ nk_##norm_value_type##_t warp_norms[nk_cross_pack_warps_k];                                         \
        unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;                      \
        nk_size_t const span_values = nk_cross_pack_span_bytes_k / sizeof(nk_##input_value_type##_t) *                 \
                                      dimensions_per_value;                                                            \
        nk_size_t const copy_spans = nk_size_divide_round_up_(row_bytes, nk_cross_pack_span_bytes_k);                  \
        nk_size_t const norm_spans = nk_cross_pack_norm_spans_##norm_value_type##_cuda_(depth_bytes);                  \
        nk_size_t const spans = copy_spans > norm_spans ? copy_spans : norm_spans;                                     \
        for (nk_size_t column = columns_begin + blockIdx.x; column < columns_end; column += gridDim.x) {               \
            unsigned char const *source = b + column * b_stride;                                                       \
            unsigned char *destination = rows + column * row_bytes;                                                    \
            unsigned char const *source_scales = b_scales + column * b_scales_stride;                                  \
            int const aligned = (((nk_size_t)source | (nk_size_t)destination) & 15) == 0;                              \
            for (nk_size_t byte = threadIdx.x; byte < scales_stride; byte += blockDim.x)                               \
                scales[column * scales_stride + byte] =                                                                \
                    byte < nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, depth) ? source_scales[byte] : 0;   \
            nk_##norm_value_type##_t warp_norm = {0};                                                                  \
            for (nk_size_t span = warp; span < spans; span += warps) {                                                 \
                nk_size_t const span_first = span * nk_cross_pack_span_bytes_k;                                        \
                nk_size_t const span_end = span_first + nk_cross_pack_span_bytes_k < row_bytes                         \
                                               ? span_first + nk_cross_pack_span_bytes_k                               \
                                               : row_bytes;                                                            \
                if (aligned)                                                                                           \
                    for (nk_size_t first = span_first + (nk_size_t)lane * 16; first < span_end; first += 32 * 16) {    \
                        nk_b128_vec_t chunk;                                                                           \
                        if (first + 16 <= depth_bytes) {                                                               \
                            uint4 const words = *(uint4 const *)(source + first);                                      \
                            chunk.u32s[0] = words.x, chunk.u32s[1] = words.y;                                          \
                            chunk.u32s[2] = words.z, chunk.u32s[3] = words.w;                                          \
                            for (unsigned byte = 0; byte < 16; ++byte) chunk.u8s[byte] = load_fn(chunk.u8s[byte]);     \
                        }                                                                                              \
                        else                                                                                           \
                            for (unsigned byte = 0; byte < 16; ++byte)                                                 \
                                chunk.u8s[byte] = first + byte < depth_bytes ? load_fn(source[first + byte]) : 0;      \
                        *(uint4 *)(destination + first) = make_uint4(chunk.u32s[0], chunk.u32s[1], chunk.u32s[2],      \
                                                                     chunk.u32s[3]);                                   \
                    }                                                                                                  \
                else                                                                                                   \
                    for (nk_size_t byte = span_first + lane; byte < span_end; byte += 32)                              \
                        destination[byte] = byte < depth_bytes ? load_fn(source[byte]) : 0;                            \
                if (span >= norm_spans) continue;                                                                      \
                int const whole = norm_spans == 1;                                                                     \
                nk_size_t const span_depth = whole                    ? depth                                          \
                                             : span + 1 == norm_spans ? depth - span * span_values                     \
                                                                      : span_values;                                   \
                nk_##norm_value_type##_t const span_norm = nk_cross_pack_norm_##norm_value_type##_cuda_(               \
                    compute_norm_fn(source + (whole ? 0 : span_first), span_depth, lane, source_scales,                \
                                    tensor_scale));                                                                    \
                warp_norm = nk_cross_pack_fold_##norm_value_type##_cuda_(warp_norm, span_norm);                        \
            }                                                                                                          \
            if (lane == 0) warp_norms[warp] = warp_norm;                                                               \
            __syncthreads();                                                                                           \
            if (threadIdx.x == 0) {                                                                                    \
                nk_##norm_value_type##_t norm = warp_norms[0];                                                         \
                for (unsigned other = 1; other < warps && other < norm_spans; ++other)                                 \
                    norm = nk_cross_pack_fold_##norm_value_type##_cuda_(norm, warp_norms[other]);                      \
                norms[column] = norm;                                                                                  \
            }                                                                                                          \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_dots_pack_##input_type_name##_##isa_suffix(                                             \
        nk_cross_##input_type_name##_operand_t const *b_operand, nk_size_t column_count, nk_size_t depth,              \
        nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {      \
        nk_cross_operand_t const b = nk_cross_operand_serial_(nk_##input_type_name##_k, b_operand, b_stride);          \
        nk_size_t const depth_values_padded = nk_cross_padded_values_simt_(                                            \
            depth, depth_simd_dimensions, dimensions_per_value, sizeof(nk_##packed_value_type##_t));                   \
        nk_size_t const depth_bytes = depth / dimensions_per_value * sizeof(nk_##input_value_type##_t);                \
        nk_size_t const scales_stride = nk_cross_scales_stride_serial_(nk_##input_type_name##_k, depth);               \
        if (!nk_cross_whole_blocks_serial_(nk_##input_type_name##_k, depth) || (scales_stride && !b.scales))           \
            return nk_unexpected_dimensions_k;                                                                         \
        nk_size_t packed_bytes = 0;                                                                                    \
        nk_status_t status = nk_dots_pack_size_##input_type_name##_##isa_suffix(column_count, depth, &packed_bytes);   \
        if (status == nk_success_k)                                                                                    \
            status = nk_cross_accessible_cuda_(&b, columns_end, b_stride, depth_bytes,                                 \
                                               nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, depth),         \
                                               b_packed, packed_bytes, NUMKONG_NULL, 0, 0, 0, NUMKONG_NULL, 0,         \
                                               stream);                                                                \
        if (status != nk_success_k) return status;                                                                     \
        return nk_cross_pack_launch_cuda_((void const *)nk_dots_pack_##input_type_name##_##isa_suffix##_kernel_,       \
                                          finish_kernel, &b, column_count, depth, depth_bytes, b_stride, b_packed,     \
                                          columns_begin, columns_end, depth_values_padded, nk_cap_##isa_suffix##_k,    \
                                          scales_stride, stream);                                                      \
    }

/** The pack's size, shape reader and kernel, which always ship together, with the norm share of
 *  the input type, @c nk_<input_type_name>_lane_sumsq_simt_. */
#define nk_define_cross_pack_cuda_(input_type_name, isa_suffix, input_value_type, packed_value_type, load_fn,        \
                                   norm_value_type, depth_simd_dimensions, dimensions_per_value, finish_kernel)      \
    nk_define_cross_pack_size_simt_(input_type_name, isa_suffix, packed_value_type, norm_value_type,                 \
                                    depth_simd_dimensions, dimensions_per_value)                                     \
    nk_define_cross_packed_shape_cuda_(input_type_name, isa_suffix)                                                  \
    nk_define_cross_pack_rows_cuda_(input_type_name, isa_suffix, input_value_type, packed_value_type, load_fn,       \
                                    norm_value_type, nk_##input_type_name##_lane_sumsq_simt_, depth_simd_dimensions, \
                                    dimensions_per_value, finish_kernel)

/**
 *  @brief Generates C = A × Bᵀ, or its angular or euclidean distances, on @p tile over a B packed
 *      by @c nk_define_cross_pack_cuda_, with a kernel whose blocks stride the grid over tiles.
 *  @param[in] metric @c dot, @c angular or @c euclidean, naming both the entry and the epilogue.
 *  @param[in] tile The stem of the tile's function and launch shape, like @c b32_cuda or @c ampere.
 *  @sa nk_define_cross_packed_ for the host original.
 */
#define nk_define_cross_packed_cuda_(metric, input_type_name, isa_suffix, tile, input_value_type, packed_value_type,  \
                                     result_value_type, depth_simd_dimensions, dimensions_per_value)                  \
    static __global__ void __launch_bounds__(nk_cross_threads_##tile##_k, 1)                                          \
        nk_##metric##s_packed_##input_type_name##_##isa_suffix##_kernel_(nk_cross_tile_arguments_t arguments) {       \
        nk_diagonal_band_t const band = {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX};                                         \
        nk_cross_tile_##tile##_(nk_cross_metric_##metric##_k, band, &arguments);                                      \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_##metric##s_packed_workspace_##input_type_name##_##isa_suffix(                         \
        nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace, nk_stream_t stream) {     \
        nk_unused_(rows), nk_unused_(column_count), nk_unused_(depth), nk_unused_(stream);                            \
        workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;                   \
        return nk_success_k;                                                                                          \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_##metric##s_packed_##input_type_name##_##isa_suffix(                                   \
        nk_cross_##input_type_name##_operand_t const *a_operand, void const *b_packed_buffer,                         \
        nk_##result_value_type##_t *c_matrix, nk_size_t rows, nk_size_t column_count, nk_size_t depth,                \
        nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {     \
        nk_unused_(workspace), nk_unused_(workspace_bytes);                                                           \
        nk_size_t const row_bytes = nk_cross_padded_values_simt_(depth, depth_simd_dimensions, dimensions_per_value,  \
                                                                 sizeof(nk_##packed_value_type##_t)) *                \
                                    sizeof(nk_##packed_value_type##_t);                                               \
        nk_size_t const scales_stride = nk_cross_scales_stride_serial_(nk_##input_type_name##_k, depth);              \
        nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;     \
        nk_u8_t const *b_rows = (nk_u8_t const *)(header + 1);                                                        \
        nk_cross_operand_t const a = nk_cross_operand_serial_(nk_##input_type_name##_k, a_operand, a_stride);         \
        nk_cross_operand_t const b = {b_rows, scales_stride ? b_rows + column_count * row_bytes : NUMKONG_NULL,       \
                                      scales_stride, &header->tensor_scale};                                          \
        nk_size_t const results_bytes = column_count * sizeof(nk_##result_value_type##_t);                            \
        nk_size_t packed_bytes = 0;                                                                                   \
        nk_status_t status = nk_dots_pack_size_##input_type_name##_##isa_suffix(column_count, depth, &packed_bytes);  \
        if (status == nk_success_k)                                                                                   \
            status = nk_cross_accessible_cuda_(                                                                       \
                &a, rows, a_stride, depth / dimensions_per_value * sizeof(nk_##input_value_type##_t),                 \
                nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, depth), b_packed_buffer, packed_bytes,        \
                c_matrix, rows, c_stride, results_bytes, NUMKONG_NULL, 0, stream);                                    \
        if (status != nk_success_k) return status;                                                                    \
        return nk_cross_launch_cuda_(                                                                                 \
            (void const *)nk_##metric##s_packed_##input_type_name##_##isa_suffix##_kernel_, nk_cross_tile_##tile##_k, \
            nk_cross_threads_##tile##_k, &a, &b, b_rows + column_count * (row_bytes + scales_stride), c_matrix,       \
            sizeof(nk_##result_value_type##_t), 0, rows, column_count, depth,                                         \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size,                                     \
            depth / dimensions_per_value * sizeof(nk_##input_value_type##_t), a_stride, row_bytes, c_stride, stream); \
    }

/**
 *  @brief Generates the Gram matrix C = A × Aᵀ, or its angular or euclidean distances, on @p tile
 *      over rows [rows_begin, rows_end), with its kernel, which walks the upper triangle and skips
 *      tiles wholly below it.
 *
 *  Takes the parameters of @c nk_define_cross_packed_cuda_, so one bundle feeds both.
 *
 *  @sa nk_define_cross_symmetric_ for the host original.
 */
#define nk_define_cross_symmetric_cuda_(metric, input_type_name, isa_suffix, tile, input_value_type,                   \
                                        packed_value_type, result_value_type, depth_simd_dimensions,                   \
                                        dimensions_per_value)                                                          \
    static __global__ void __launch_bounds__(nk_cross_threads_##tile##_k, 1)                                           \
        nk_##metric##s_symmetric_##input_type_name##_##isa_suffix##_kernel_(nk_cross_tile_arguments_t arguments) {     \
        nk_diagonal_band_t const band = {0, NUMKONG_SIZE_MAX};                                                         \
        nk_cross_tile_##tile##_(nk_cross_metric_##metric##_k, band, &arguments);                                       \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_symmetric_workspace_##input_type_name##_##isa_suffix(                       \
        nk_size_t vector_count, nk_size_t depth, nk_size_t rows_begin, nk_size_t rows_end, nk_workspace_t *workspace,  \
        nk_stream_t stream) {                                                                                          \
        nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream); \
        workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;                    \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_symmetric_##input_type_name##_##isa_suffix(                                 \
        nk_cross_##input_type_name##_operand_t const *vectors_operand, nk_size_t vector_count, nk_size_t depth,        \
        nk_size_t stride, nk_##result_value_type##_t *result, nk_size_t result_stride, nk_size_t rows_begin,           \
        nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                          \
        nk_unused_(workspace), nk_unused_(workspace_bytes);                                                            \
        rows_end = nk_min_of_two(rows_end, vector_count);                                                              \
        nk_cross_operand_t const vectors = nk_cross_operand_serial_(nk_##input_type_name##_k, vectors_operand,         \
                                                                    stride);                                           \
        nk_status_t const reached = nk_cross_accessible_cuda_(                                                         \
            &vectors, vector_count, stride, depth / dimensions_per_value * sizeof(nk_##input_value_type##_t),          \
            nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, depth), NUMKONG_NULL, 0, result,                   \
            rows_end > rows_begin ? rows_end : 0, result_stride, vector_count * sizeof(nk_##result_value_type##_t),    \
            NUMKONG_NULL, 0, stream);                                                                                  \
        if (reached != nk_success_k) return reached;                                                                   \
        return nk_cross_launch_cuda_(                                                                                  \
            (void const *)nk_##metric##s_symmetric_##input_type_name##_##isa_suffix##_kernel_,                         \
            nk_cross_tile_##tile##_k, nk_cross_threads_##tile##_k, &vectors, &vectors, 0, result,                      \
            sizeof(nk_##result_value_type##_t), rows_begin, rows_end, vector_count, depth,                             \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size,                                      \
            depth / dimensions_per_value * sizeof(nk_##input_value_type##_t), stride, stride, result_stride, stream);  \
    }

/** Both shapes of one metric on @p tile, packed and symmetric. */
#define nk_define_cross_cuda_(metric, input_type_name, isa_suffix, tile, input_value_type, packed_value_type,       \
                              result_value_type, depth_simd_dimensions, dimensions_per_value)                       \
    nk_define_cross_packed_cuda_(metric, input_type_name, isa_suffix, tile, input_value_type, packed_value_type,    \
                                 result_value_type, depth_simd_dimensions, dimensions_per_value)                    \
    nk_define_cross_symmetric_cuda_(metric, input_type_name, isa_suffix, tile, input_value_type, packed_value_type, \
                                    result_value_type, depth_simd_dimensions, dimensions_per_value)

#pragma endregion Cross Macros

#pragma region Baseline Kernels

#if NUMKONG_TARGET_CUDA
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F64
nk_define_cross_pack_size_simt_(f64, cuda, f64, f64, 2, 1)
nk_define_cross_packed_shape_cuda_(f64, cuda)
nk_define_cross_pack_rows_cuda_(f64, cuda, f64, f64, nk_load_b8_simt_, f64, nk_f64_lane_sumsq_cuda_, 2, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, f64, cuda, f64_cuda, f64, f64, f64, 2, 1)
#endif
#if NUMKONG_DTYPE_F32
nk_define_cross_pack_size_simt_(f32, cuda, f32, f64, 4, 1)
nk_define_cross_packed_shape_cuda_(f32, cuda)
nk_define_cross_pack_rows_cuda_(f32, cuda, f32, f32, nk_load_b8_simt_, f64, nk_f32_lane_sumsq_cuda_, 4, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, f32, cuda, f32_cuda, f32, f32, f64, 4, 1)
#endif

#if NUMKONG_DTYPE_BF16
/** Rescans the norms of a BF16 pack near F32's range, after the pack kernel wrote them. */
static __global__ void __launch_bounds__(nk_cross_pack_threads_cuda_k, 1)
    nk_dots_pack_bf16_cuda_finish_kernel_(nk_byte_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t,
                                          nk_size_t b_stride, nk_byte_t *b_packed, nk_size_t columns_begin,
                                          nk_size_t columns_end, nk_size_t depth_values_padded) {
    nk_cross_pack_finish_bf16_simt_(b, column_count, depth, b_stride, b_packed, columns_begin, columns_end,
                                    depth_values_padded);
}
nk_define_cross_pack_cuda_(bf16, cuda, bf16, bf16, nk_load_b8_simt_, f32, 8, 1,
                           (void const *)nk_dots_pack_bf16_cuda_finish_kernel_)
nk_define_cross_cuda_(dot, bf16, cuda, bf16_cuda, bf16, bf16, f32, 8, 1)
#endif
#if NUMKONG_DTYPE_F16
nk_define_cross_pack_cuda_(f16, cuda, f16, f16, nk_load_b8_simt_, f32, 8, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, f16, cuda, f16_cuda, f16, f16, f32, 8, 1)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_cuda_(e5m2, cuda, e5m2, e5m2, nk_load_b8_simt_, f32, 16, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e5m2, cuda, e5m2_cuda, e5m2, e5m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_cuda_(e4m3, cuda, e4m3, e4m3, nk_load_b8_simt_, f32, 16, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e4m3, cuda, e4m3_cuda, e4m3, e4m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_cuda_(e3m2, cuda, e3m2, e3m2, nk_load_b8_simt_, f32, 16, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e3m2, cuda, e3m2_cuda, e3m2, e3m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_cuda_(e2m3, cuda, e2m3, e2m3, nk_load_b8_simt_, f32, 16, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e2m3, cuda, e2m3_cuda, e2m3, e2m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_cross_pack_cuda_(e2m1, cuda, e2m1x2, e2m1x2, nk_load_b8_simt_, f32, 32, 2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e2m1, cuda, e2m1_cuda, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_I8
nk_define_cross_pack_cuda_(i8, cuda, i8, i8, nk_load_b8_simt_, u32, 16, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, i8, cuda, i8_cuda, i8, i8, i32, 16, 1)
#endif
#if NUMKONG_DTYPE_U8
nk_define_cross_pack_cuda_(u8, cuda, u8, u8, nk_load_b8_simt_, u32, 16, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, u8, cuda, u8_cuda, u8, u8, u32, 16, 1)
#endif
#if NUMKONG_DTYPE_I4
nk_define_cross_pack_cuda_(i4, cuda, i4x2, i4x2, nk_load_b8_simt_, u32, 32, 2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, i4, cuda, i4_cuda, i4x2, i4x2, i32, 32, 2)
#endif
#if NUMKONG_DTYPE_U4
nk_define_cross_pack_cuda_(u4, cuda, u4x2, u4x2, nk_load_b8_simt_, u32, 32, 2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, u4, cuda, u4_cuda, u4x2, u4x2, u32, 32, 2)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_size_simt_(nvfp4, cuda, e2m1x2, cross_wide_sum, 32, 2)
nk_define_cross_packed_shape_cuda_(nvfp4, cuda)
nk_define_cross_pack_rows_cuda_(nvfp4, cuda, e2m1x2, e2m1x2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_nvfp4_simt_, 32, 2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, nvfp4, cuda, nvfp4_cuda, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_size_simt_(mxfp4, cuda, e2m1x2, cross_wide_sum, 32, 2)
nk_define_cross_packed_shape_cuda_(mxfp4, cuda)
nk_define_cross_pack_rows_cuda_(mxfp4, cuda, e2m1x2, e2m1x2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp4_simt_, 32, 2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp4, cuda, mxfp4_cuda, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_size_simt_(mxfp8e4m3, cuda, e4m3, cross_wide_sum, 16, 1)
nk_define_cross_packed_shape_cuda_(mxfp8e4m3, cuda)
nk_define_cross_pack_rows_cuda_(mxfp8e4m3, cuda, e4m3, e4m3, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp8e4m3_simt_, 16, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp8e4m3, cuda, mxfp8e4m3_cuda, e4m3, e4m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_size_simt_(mxfp8e5m2, cuda, e5m2, cross_wide_sum, 16, 1)
nk_define_cross_packed_shape_cuda_(mxfp8e5m2, cuda)
nk_define_cross_pack_rows_cuda_(mxfp8e5m2, cuda, e5m2, e5m2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp8e5m2_simt_, 16, 1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp8e5m2, cuda, mxfp8e5m2_cuda, e5m2, e5m2, f32, 16, 1)
#endif
#endif // NUMKONG_FAMILY_DOTS
#endif // NUMKONG_TARGET_CUDA

#pragma endregion Baseline Kernels

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_DOTS_CUDA_CUH
