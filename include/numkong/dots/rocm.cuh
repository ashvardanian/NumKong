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
#include "numkong/dots/simt.cuh" // `nk_cross_tile_arguments_t`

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
nk_define_dots_norms_simt_(rocm)
nk_define_dots_baseline_tile_simt_(rocm)
nk_define_dots_block_scales_simt_(rocm)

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

/*  The baseline tiles over the portable stages: each launches the SIMT shape under its own stem, so
 *  the generators paste it, and folds, merges and rounds through AMD's instructions. */
#pragma region Baseline Tiles

enum {
    nk_cross_threads_f64_rocm_k = nk_cross_threads_simt_k,
    nk_cross_tile_f64_rocm_k = nk_cross_tile_simt_k,
    nk_cross_threads_b32_rocm_k = nk_cross_threads_simt_k,
    nk_cross_tile_b32_rocm_k = nk_cross_tile_simt_k,
    nk_cross_slab_bytes_f64_rocm_k = 0,
    nk_cross_slab_bytes_b32_rocm_k = 0,
};

/** Merges the running sum of lane <tt>lane ^ offset</tt> into this one, through TwoSum. */
NUMKONG_DEVICE void nk_cross_merge_lanes_f64_rocm_(unsigned offset, nk_f64_t *sum, nk_f64_t *compensation) {
    nk_f64_t const other_sum = nk_shuffle_xor_f64_rocm_(*sum, offset);
    nk_f64_t const other_compensation = nk_shuffle_xor_f64_rocm_(*compensation, offset);
    nk_f64_t const total = nk_f64_add_rn_rocm_(*sum, other_sum), virtual_addend = nk_f64_sub_rn_rocm_(total, *sum);
    nk_f64_t const augend_error = nk_f64_sub_rn_rocm_(*sum, nk_f64_sub_rn_rocm_(total, virtual_addend));
    nk_f64_t const sum_error = nk_f64_add_rn_rocm_(augend_error, nk_f64_sub_rn_rocm_(other_sum, virtual_addend));
    *sum = total;
    *compensation = nk_f64_add_rn_rocm_(nk_f64_add_rn_rocm_(*compensation, other_compensation), sum_error);
}

/** Loads this thread's 4 rows of A and 4 columns of B at slab position @p offset. */
NUMKONG_DEVICE void nk_cross_load_values_f64_rocm_(nk_f64_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
                                                   nk_f64_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
                                                   unsigned offset, nk_f64_t a_values[nk_cross_thread_tile_simt_k],
                                                   nk_f64_t b_values[nk_cross_thread_tile_simt_k]) {
    unsigned const thread_column = threadIdx.x % nk_cross_grid_side_simt_k;
    unsigned const thread_row = threadIdx.x / nk_cross_grid_side_simt_k;
#pragma unroll nk_cross_thread_tile_simt_k
    for (unsigned step = 0; step != nk_cross_thread_tile_simt_k; ++step)
        a_values[step] = a_slab[offset][thread_row + nk_cross_grid_side_simt_k * step],
        b_values[step] = b_slab[offset][thread_column + nk_cross_grid_side_simt_k * step];
}

/** Folds one staged slab into this thread's F64 sums and their compensations, through Dot2. */
NUMKONG_DEVICE void nk_cross_fold_slab_f64_rocm_(
    nk_f64_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_f64_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
    nk_f64_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k],
    nk_f64_t compensations[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k]) {
#pragma unroll nk_cross_slab_simt_k
    for (unsigned offset = 0; offset != nk_cross_slab_simt_k; ++offset) {
        nk_f64_t a_values[nk_cross_thread_tile_simt_k], b_values[nk_cross_thread_tile_simt_k];
        nk_cross_load_values_f64_rocm_(a_slab, b_slab, offset, a_values, b_values);
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                nk_dot2_f64_rocm_(&sums[row_step][column_step], &compensations[row_step][column_step],
                                  a_values[row_step], b_values[column_step]);
    }
}

/** Adds the squares of the values this thread staged into the running Dot2 norms of its rows of A,
 *  and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_cross_stage_norms_f64_rocm_(nk_diagonal_band_t band,
                                                   nk_f64_t const a_values[nk_cross_loads_simt_k],
                                                   nk_f64_t const b_values[nk_cross_loads_simt_k],
                                                   nk_f64_t a_norms[nk_cross_loads_simt_k][2],
                                                   nk_f64_t b_norms[nk_cross_loads_simt_k][2]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        nk_dot2_f64_rocm_(&a_norms[step][0], &a_norms[step][1], a_values[step], a_values[step]);
        if (nk_cross_symmetric_simt_(band))
            nk_dot2_f64_rocm_(&b_norms[step][0], &b_norms[step][1], b_values[step], b_values[step]);
    }
}

/** Merges the Dot2 norms of the threads staging each row, rounds them and publishes them. */
NUMKONG_DEVICE void nk_cross_publish_norms_f64_rocm_(nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments, nk_size_t first_column,
                                                     nk_f64_t a_norms[nk_cross_loads_simt_k][2],
                                                     nk_f64_t b_norms[nk_cross_loads_simt_k][2],
                                                     nk_f64_t norms[2][nk_cross_tile_simt_k]) {
    nk_f64_t a_rounded[nk_cross_loads_simt_k], b_rounded[nk_cross_loads_simt_k];
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
#pragma unroll nk_cross_slab_log2_simt_k
        for (unsigned level = 0; level != nk_cross_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_cross_slab_simt_k >> (level + 1);
            nk_cross_merge_lanes_f64_rocm_(offset, &a_norms[step][0], &a_norms[step][1]);
            if (nk_cross_symmetric_simt_(band))
                nk_cross_merge_lanes_f64_rocm_(offset, &b_norms[step][0], &b_norms[step][1]);
        }
        a_rounded[step] = nk_f64_compensated_sum_rocm_(a_norms[step][0], a_norms[step][1]);
        b_rounded[step] = nk_f64_compensated_sum_rocm_(b_norms[step][0], b_norms[step][1]);
    }
    nk_cross_publish_norms_f64_simt_(band, arguments, first_column, a_rounded, b_rounded, norms);
}

/** The GEMM of one 64 × 64 output tile of F64 inputs, summed in Dot2. */
NUMKONG_DEVICE void nk_cross_tile_f64_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-element stride that would put a slab's stores on one bank.
    __shared__ nk_f64_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f64_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f64_t norms[2][nk_cross_tile_simt_k];

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_f64_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        nk_f64_t compensations[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        nk_f64_t a_norms[nk_cross_loads_simt_k][2] = {{0}}, b_norms[nk_cross_loads_simt_k][2] = {{0}};
        for (nk_size_t slab = 0; slab < arguments->depth; slab += nk_cross_slab_simt_k) {
            nk_f64_t a_values[nk_cross_loads_simt_k], b_values[nk_cross_loads_simt_k];
            nk_cross_stage_slab_f64_simt_(arguments, first_row, first_column, slab, a_slab, b_slab, a_values, b_values);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_f64_rocm_(band, a_values, b_values, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f64_rocm_(a_slab, b_slab, sums, compensations);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k)
            nk_cross_publish_norms_f64_rocm_(band, arguments, first_column, a_norms, b_norms, norms);
#pragma unroll nk_cross_thread_tile_simt_k
        for (unsigned row_step = 0; row_step != nk_cross_thread_tile_simt_k; ++row_step)
#pragma unroll nk_cross_thread_tile_simt_k
            for (unsigned column_step = 0; column_step != nk_cross_thread_tile_simt_k; ++column_step)
                sums[row_step][column_step] = nk_f64_compensated_sum_rocm_(sums[row_step][column_step],
                                                                           compensations[row_step][column_step]);
        nk_cross_store_tile_f64_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** Merges the F64 norms of the threads staging each row across its lanes. */
NUMKONG_DEVICE void nk_cross_merge_norms_f64_rocm_(nk_diagonal_band_t band, nk_f64_t a_norms[nk_cross_loads_simt_k],
                                                   nk_f64_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step)
#pragma unroll nk_cross_slab_log2_simt_k
        for (unsigned level = 0; level != nk_cross_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_cross_slab_simt_k >> (level + 1);
            a_norms[step] = nk_f64_add_rn_rocm_(a_norms[step], nk_shuffle_xor_f64_rocm_(a_norms[step], offset));
            if (nk_cross_symmetric_simt_(band))
                b_norms[step] = nk_f64_add_rn_rocm_(b_norms[step], nk_shuffle_xor_f64_rocm_(b_norms[step], offset));
        }
}

/** The GEMM of one 64 × 64 output tile of F32 inputs: exact mantissa products summed in anchored
 *  I64 and flushed into F64 every 128 terms, norms alike, while a tile holding Inf or NaN refolds
 *  in plain F64. */
NUMKONG_DEVICE void nk_cross_tile_f32_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-element stride that would put a slab's stores on one bank.
    __shared__ nk_cross_f32_parts_simt_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_cross_f32_parts_simt_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f64_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const flush_slabs = (nk_size_t)nk_cross_anchored_flush_terms_simt_k / nk_cross_slab_simt_k;

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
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
        if (metric != nk_cross_metric_dot_k) nk_cross_merge_norms_f64_rocm_(band, a_norms, b_norms);
        if (__syncthreads_or(nonfinite))
            nk_cross_refold_tile_f32_simt_(band, arguments, first_row, first_column, sums, a_norms, b_norms);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_publish_norms_f64_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        nk_cross_store_tile_f64_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** Loads this thread's 4 words of A and 4 of B at slab position @p offset. */
NUMKONG_DEVICE void nk_cross_load_words_b32_rocm_(nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1],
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

/** Adds lane <tt>lane ^ offset</tt>'s sums of the norms into this one in F32. */
NUMKONG_DEVICE void nk_cross_merge_norms_f32_rocm_(nk_diagonal_band_t band, nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                   nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step)
#pragma unroll nk_cross_slab_log2_simt_k
        for (unsigned level = 0; level != nk_cross_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_cross_slab_simt_k >> (level + 1);
            a_norms[step].f += nk_shuffle_xor_f32_rocm_(a_norms[step].f, offset);
            if (nk_cross_symmetric_simt_(band)) b_norms[step].f += nk_shuffle_xor_f32_rocm_(b_norms[step].f, offset);
        }
}

/** Adds lane <tt>lane ^ offset</tt>'s sums of the norms into this one, wrapping. */
NUMKONG_DEVICE void nk_cross_merge_norms_u32_rocm_(nk_diagonal_band_t band, nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                   nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step)
#pragma unroll nk_cross_slab_log2_simt_k
        for (unsigned level = 0; level != nk_cross_slab_log2_simt_k; ++level) {
            unsigned const offset = nk_cross_slab_simt_k >> (level + 1);
            a_norms[step].u += nk_shuffle_xor_u32_rocm_(a_norms[step].u, offset);
            if (nk_cross_symmetric_simt_(band)) b_norms[step].u += nk_shuffle_xor_u32_rocm_(b_norms[step].u, offset);
        }
}

/** Adds the squares of the staged F32 words, one FMA each into the running norms of this thread's
 *  rows of A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_cross_stage_norms_f32x1_rocm_(nk_diagonal_band_t band,
                                                     nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                     nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                     nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                     nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        a_norms[step].f = __fmaf_rn(__uint_as_float(a_words[step]), __uint_as_float(a_words[step]), a_norms[step].f);
        if (nk_cross_symmetric_simt_(band))
            b_norms[step].f = __fmaf_rn(__uint_as_float(b_words[step]), __uint_as_float(b_words[step]),
                                        b_norms[step].f);
    }
}

/** Folds one staged slab of F32 words, one FMA each into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_f32x1_rocm_(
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
                sums[row_step][column_step].f = __fmaf_rn(__uint_as_float(a_words[row_step]),
                                                          __uint_as_float(b_words[column_step]),
                                                          sums[row_step][column_step].f);
    }
}

/** Adds the squares of the staged F16 pairs, one portable dot2 each, as MI400 has no
 * @c v_dot2_f32_f16, into the running norms of this thread's rows of A, and for a Gram
 * matrix of B. */
NUMKONG_DEVICE void nk_cross_stage_norms_f16x2_rocm_(nk_diagonal_band_t band,
                                                     nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                     nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                     nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                     nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        a_norms[step].f = nk_dot_f16x2_rocm_(a_words[step], a_words[step], a_norms[step].f);
        if (nk_cross_symmetric_simt_(band))
            b_norms[step].f = nk_dot_f16x2_rocm_(b_words[step], b_words[step], b_norms[step].f);
    }
}

/** Folds one staged slab of F16 pairs, one portable dot2 each, as MI400 has no @c v_dot2_f32_f16,
 * into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_f16x2_rocm_(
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
                sums[row_step][column_step].f = nk_dot_f16x2_rocm_(a_words[row_step], b_words[column_step],
                                                                   sums[row_step][column_step].f);
    }
}

/** Adds the squares of the staged signed byte quads into the running norms of this thread's rows of
 *  A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_cross_stage_norms_i8x4_rocm_(nk_diagonal_band_t band,
                                                    nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                    nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                    nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                    nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        a_norms[step].i = nk_dot_i8x4_rocm_(a_words[step], a_words[step], a_norms[step].i);
        if (nk_cross_symmetric_simt_(band))
            b_norms[step].i = nk_dot_i8x4_rocm_(b_words[step], b_words[step], b_norms[step].i);
    }
}

/** Folds one staged slab of signed byte quads into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_i8x4_rocm_(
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
                sums[row_step][column_step].i = nk_dot_i8x4_rocm_(a_words[row_step], b_words[column_step],
                                                                  sums[row_step][column_step].i);
    }
}

/** Adds the squares of the staged unsigned byte quads into the running norms of this thread's rows
 *  of A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_cross_stage_norms_u8x4_rocm_(nk_diagonal_band_t band,
                                                    nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                    nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                    nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                    nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        a_norms[step].u = nk_dot_u8x4_rocm_(a_words[step], a_words[step], a_norms[step].u);
        if (nk_cross_symmetric_simt_(band))
            b_norms[step].u = nk_dot_u8x4_rocm_(b_words[step], b_words[step], b_norms[step].u);
    }
}

/** Folds one staged slab of unsigned byte quads into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_u8x4_rocm_(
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
                sums[row_step][column_step].u = nk_dot_u8x4_rocm_(a_words[row_step], b_words[column_step],
                                                                  sums[row_step][column_step].u);
    }
}

/** Adds the squares of the staged signed nibble octets into the running norms of this thread's rows
 *  of A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_cross_stage_norms_i4x8_rocm_(nk_diagonal_band_t band,
                                                    nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                    nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                    nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                    nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        a_norms[step].i = nk_dot_i4x8_rocm_(a_words[step], a_words[step], a_norms[step].i);
        if (nk_cross_symmetric_simt_(band))
            b_norms[step].i = nk_dot_i4x8_rocm_(b_words[step], b_words[step], b_norms[step].i);
    }
}

/** Folds one staged slab of signed nibble octets into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_i4x8_rocm_(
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
                sums[row_step][column_step].i = nk_dot_i4x8_rocm_(a_words[row_step], b_words[column_step],
                                                                  sums[row_step][column_step].i);
    }
}

/** Adds the squares of the staged unsigned nibble octets into the running norms of this thread's
 *  rows of A, and for a Gram matrix of B. */
NUMKONG_DEVICE void nk_cross_stage_norms_u4x8_rocm_(nk_diagonal_band_t band,
                                                    nk_u32_t const a_words[nk_cross_loads_simt_k],
                                                    nk_u32_t const b_words[nk_cross_loads_simt_k],
                                                    nk_fui32_t a_norms[nk_cross_loads_simt_k],
                                                    nk_fui32_t b_norms[nk_cross_loads_simt_k]) {
#pragma unroll nk_cross_loads_simt_k
    for (unsigned step = 0; step != nk_cross_loads_simt_k; ++step) {
        a_norms[step].u = nk_dot_u4x8_rocm_(a_words[step], a_words[step], a_norms[step].u);
        if (nk_cross_symmetric_simt_(band))
            b_norms[step].u = nk_dot_u4x8_rocm_(b_words[step], b_words[step], b_norms[step].u);
    }
}

/** Folds one staged slab of unsigned nibble octets into this thread's grid of 32-bit sums. */
NUMKONG_DEVICE void nk_cross_fold_slab_u4x8_rocm_(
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
                sums[row_step][column_step].u = nk_dot_u4x8_rocm_(a_words[row_step], b_words[column_step],
                                                                  sums[row_step][column_step].u);
    }
}

/** The GEMM of one 64 × 64 output tile of BF16 inputs, folding f32x1 words. */
NUMKONG_DEVICE void nk_cross_tile_bf16_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f32x1_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_bf16_f32x1_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_f32x1_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f32x1_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_rocm_(band, a_norms, b_norms);
            nk_cross_rescan_norms_bf16_simt_(band, arguments, first_row, first_column, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_rescan_cells_bf16_rocm_(band, metric, arguments, first_row, first_column, nk_cross_tile_simt_k,
                                             norms[0], norms[1]);
    }
}

/** The GEMM of one 64 × 64 output tile of F16 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_cross_tile_f16_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                            nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_f16_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_f16x2_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f16x2_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E5M2 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_cross_tile_e5m2_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e5m2_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_f16x2_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f16x2_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E4M3 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_cross_tile_e4m3_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e4m3_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_f16x2_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f16x2_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E3M2 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_cross_tile_e3m2_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e3m2_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_f16x2_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f16x2_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E2M3 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_cross_tile_e2m3_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e2m3_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_f16x2_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f16x2_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of E2M1 inputs, folding f16x2 words. */
NUMKONG_DEVICE void nk_cross_tile_e2m1_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_f16x2_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_f16x2_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_f16x2_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_f32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_f32_simt_(band, metric, arguments, first_row, first_column, sums, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of I8 inputs, folding i8x4 words. */
NUMKONG_DEVICE void nk_cross_tile_i8_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                           nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_b8x4_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_i8_b8x4_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab, a_words,
                                              b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_i8x4_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_i8x4_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_u32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_integer_simt_(nk_cross_norm_i32_k, band, metric, arguments, first_row, first_column, sums,
                                          norms);
    }
}

/** The GEMM of one 64 × 64 output tile of U8 inputs, folding u8x4 words. */
NUMKONG_DEVICE void nk_cross_tile_u8_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                           nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_b8x4_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_u8_b8x4_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab, a_words,
                                              b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_u8x4_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_u8x4_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_u32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_integer_simt_(nk_cross_norm_u32_k, band, metric, arguments, first_row, first_column, sums,
                                          norms);
    }
}

/** The GEMM of one 64 × 64 output tile of I4 inputs, folding i4x8 words. */
NUMKONG_DEVICE void nk_cross_tile_i4_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                           nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_b4x8_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_i4_b4x8_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab, a_words,
                                              b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_i4x8_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_i4x8_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_u32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_integer_simt_(nk_cross_norm_i32_k, band, metric, arguments, first_row, first_column, sums,
                                          norms);
    }
}

/** The GEMM of one 64 × 64 output tile of U4 inputs, folding u4x8 words. */
NUMKONG_DEVICE void nk_cross_tile_u4_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                           nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_fui32_t norms[2][nk_cross_tile_simt_k];
    nk_size_t const words = nk_size_divide_round_up_(arguments->depth, nk_cross_dimensions_b4x8_simt_k);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_fui32_t sums[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{{0}}};
        nk_fui32_t a_norms[nk_cross_loads_simt_k] = {{0}}, b_norms[nk_cross_loads_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_u4_b4x8_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab, a_words,
                                              b_words);
            if (metric != nk_cross_metric_dot_k)
                nk_cross_stage_norms_u4x8_rocm_(band, a_words, b_words, a_norms, b_norms);
            __syncthreads();
            nk_cross_fold_slab_u4x8_rocm_(a_slab, b_slab, sums);
            __syncthreads();
        }
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_merge_norms_u32_rocm_(band, a_norms, b_norms);
            nk_cross_publish_norms_b32_simt_(band, arguments, first_column, a_norms, b_norms, norms);
        }
        nk_cross_store_tile_integer_simt_(nk_cross_norm_u32_k, band, metric, arguments, first_row, first_column, sums,
                                          norms);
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
NUMKONG_DEVICE void nk_cross_fold_block_f16x2_rocm_(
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
                partials[row_step][column_step] = nk_dot_f16x2_rocm_(a_words[row_step], b_words[column_step],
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

/** Stages the relative scales of the two blocks of the slab starting at block @p block, the second
 *  only when @p blocks has it, and answers how many the slab holds. */
NUMKONG_DEVICE unsigned nk_cross_stage_scales_nvfp4_rocm_(nk_cross_tile_arguments_t const *arguments,
                                                          nk_size_t first_row, nk_size_t first_column, nk_size_t block,
                                                          nk_size_t blocks,
                                                          nk_i32_t const bases[2][nk_cross_tile_simt_k],
                                                          nk_f32_t a_scales[2][nk_cross_tile_simt_k],
                                                          nk_f32_t b_scales[2][nk_cross_tile_simt_k]) {
    nk_cross_stage_scales_ue4m3_rocm_(arguments, first_row, first_column, block, bases, a_scales[0], b_scales[0]);
    if (block + 1 == blocks) return 1;
    nk_cross_stage_scales_ue4m3_rocm_(arguments, first_row, first_column, block + 1, bases, a_scales[1], b_scales[1]);
    return 2;
}

/** The GEMM of one 64 × 64 output tile of nvfp4, folding F16 pairs through the portable dot2. */
NUMKONG_DEVICE void nk_cross_tile_nvfp4_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[2][nk_cross_tile_simt_k], b_scales[2][nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k, blocks = arguments->depth / 16;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_cross_rebase_tile_nvfp4_rocm_(metric, arguments, first_row, first_column, bases, spreads, norms);
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            unsigned const slab_blocks = nk_cross_stage_scales_nvfp4_rocm_(arguments, first_row, first_column, slab / 8,
                                                                           blocks, bases, a_scales, b_scales);
            __syncthreads();
            for (unsigned block = 0; block != slab_blocks; ++block)
                nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, block, a_scales[block], b_scales[block], totals);
            __syncthreads();
        }
        nk_cross_store_tile_rebased_rocm_(metric, band, arguments, first_row, first_column, &factors, totals, bases,
                                          spreads, norms);
    }
}

#pragma endregion NVFP4 Tiles

/*  MX in the rebased F32 of the serial backends, as the @c cuda tiles compute it, with codes staged
 *  as F16 pairs, which hold every MX element exactly, NaN and infinity included: each block's
 *  partial sums take both relative scales once, so a zero scale keeps a NaN or an infinite product
 *  as NaN. Each capability supplies its own fold and shares the rebase and epilogue. */
#pragma region MX Tiles

/** The GEMM of one 64 × 64 output tile of mxfp4, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_cross_tile_mxfp4_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_cross_rebase_tile_mxfp4_rocm_(metric, arguments, first_row, first_column, bases, spreads, norms);
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e2m1_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k, bases,
                                              a_scales, b_scales);
            __syncthreads();
            // Both halves of the slab are one block, so they share its scales
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 0, a_scales, b_scales, totals);
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 1, a_scales, b_scales, totals);
            __syncthreads();
        }
        nk_cross_store_tile_mxfp4_rocm_(metric, band, arguments, first_row, first_column, &factors, totals, bases,
                                        spreads, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of mxfp6e2m3, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_cross_tile_mxfp6e2m3_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                  nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_cross_rebase_tile_mxfp6e2m3_rocm_(metric, arguments, first_row, first_column, bases, spreads, norms);
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e2m3_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k, bases,
                                              a_scales, b_scales);
            __syncthreads();
            // Both halves of the slab are one block, so they share its scales
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 0, a_scales, b_scales, totals);
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 1, a_scales, b_scales, totals);
            __syncthreads();
        }
        nk_cross_store_tile_mxfp6e2m3_rocm_(metric, band, arguments, first_row, first_column, &factors, totals, bases,
                                            spreads, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of mxfp6e3m2, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_cross_tile_mxfp6e3m2_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                  nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_cross_rebase_tile_mxfp6e3m2_rocm_(metric, arguments, first_row, first_column, bases, spreads, norms);
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e3m2_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k, bases,
                                              a_scales, b_scales);
            __syncthreads();
            // Both halves of the slab are one block, so they share its scales
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 0, a_scales, b_scales, totals);
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 1, a_scales, b_scales, totals);
            __syncthreads();
        }
        nk_cross_store_tile_mxfp6e3m2_rocm_(metric, band, arguments, first_row, first_column, &factors, totals, bases,
                                            spreads, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of mxfp8e4m3, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_cross_tile_mxfp8e4m3_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                  nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_cross_rebase_tile_mxfp8e4m3_rocm_(metric, arguments, first_row, first_column, bases, spreads, norms);
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e4m3_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k, bases,
                                              a_scales, b_scales);
            __syncthreads();
            // Both halves of the slab are one block, so they share its scales
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 0, a_scales, b_scales, totals);
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 1, a_scales, b_scales, totals);
            __syncthreads();
        }
        nk_cross_store_tile_mxfp8e4m3_rocm_(metric, band, arguments, first_row, first_column, &factors, totals, bases,
                                            spreads, norms);
    }
}

/** The GEMM of one 64 × 64 output tile of mxfp8e5m2, its codes staged as F16 pairs, a slab of 16
 *  words per block of 32, folded through the portable dot2. */
NUMKONG_DEVICE void nk_cross_tile_mxfp8e5m2_rocm_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                  nk_cross_tile_arguments_t const *arguments) {
    // One extra column breaks the 64-word stride that would put a slab's stores on one bank.
    __shared__ nk_u32_t a_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_u32_t b_slab[nk_cross_slab_simt_k][nk_cross_tile_simt_k + 1];
    __shared__ nk_f32_t a_scales[nk_cross_tile_simt_k], b_scales[nk_cross_tile_simt_k];
    __shared__ nk_f32_t norms[2][nk_cross_tile_simt_k];
    __shared__ nk_i32_t bases[2][nk_cross_tile_simt_k], spreads[2][nk_cross_tile_simt_k];
    nk_size_t const words = arguments->depth / nk_cross_dimensions_f16x2_simt_k;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_rocm_(arguments);

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_simt_(band, arguments, tile, nk_cross_tile_simt_k, &first_row, &first_column))
            continue;
        nk_cross_rebase_tile_mxfp8e5m2_rocm_(metric, arguments, first_row, first_column, bases, spreads, norms);
        nk_f32_t totals[nk_cross_thread_tile_simt_k][nk_cross_thread_tile_simt_k] = {{0}};
        for (nk_size_t slab = 0; slab < words; slab += nk_cross_slab_simt_k) {
            nk_u32_t a_words[nk_cross_loads_simt_k], b_words[nk_cross_loads_simt_k];
            nk_cross_stage_slab_e5m2_f16x2_simt_(arguments, first_row, first_column, slab, words, a_slab, b_slab,
                                                 a_words, b_words);
            nk_cross_stage_scales_ue8m0_rocm_(arguments, first_row, first_column, slab / nk_cross_slab_simt_k, bases,
                                              a_scales, b_scales);
            __syncthreads();
            // Both halves of the slab are one block, so they share its scales
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 0, a_scales, b_scales, totals);
            nk_cross_fold_block_f16x2_rocm_(a_slab, b_slab, 1, a_scales, b_scales, totals);
            __syncthreads();
        }
        nk_cross_store_tile_mxfp8e5m2_rocm_(metric, band, arguments, first_row, first_column, &factors, totals, bases,
                                            spreads, norms);
    }
}

#pragma endregion MX Tiles

/*  A lane's Dot2-compensated share of an F64 or F32 column's sum of squares, and the merges of 32
 *  lanes' shares into one packed norm, which the pack generator calls for every ROCm capability. */
#pragma region Pack Norms

NUMKONG_DEVICE nk_f64_t nk_f64_lane_sumsq_rocm_(unsigned char const *row, nk_size_t depth, unsigned lane,
                                                unsigned char const *, nk_f32_t) {
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t index = lane; index < depth; index += 32) {
        unsigned long long bits = 0;
        for (unsigned byte = 0; byte < 8; ++byte) bits |= (unsigned long long)row[index * 8 + byte] << (byte * 8);
        nk_f64_t const value = __longlong_as_double((long long)bits);
        nk_dot2_f64_rocm_(&sum, &compensation, value, value);
    }
    return nk_f64_compensated_sum_rocm_(sum, compensation);
}

NUMKONG_DEVICE nk_f64_t nk_f32_lane_sumsq_rocm_(unsigned char const *row, nk_size_t depth, unsigned lane,
                                                unsigned char const *, nk_f32_t) {
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t index = lane; index < depth; index += 32) {
        nk_u32_t bits = 0;
        for (unsigned byte = 0; byte < 4; ++byte) bits |= (nk_u32_t)row[index * 4 + byte] << (byte * 8);
        nk_f64_t const value = (nk_f64_t)__uint_as_float(bits);
        nk_dot2_f64_rocm_(&sum, &compensation, value, value);
    }
    return nk_f64_compensated_sum_rocm_(sum, compensation);
}

/** A column's norm from each of 32 lanes' F64 shares, merged through TwoSum and rounded once. */
NUMKONG_DEVICE nk_f64_t nk_cross_pack_norm_f64_rocm_(nk_f64_t share) {
    nk_f64_t compensation = 0;
    for (unsigned offset = 16; offset != 0; offset >>= 1) nk_cross_merge_lanes_f64_rocm_(offset, &share, &compensation);
    return nk_f64_compensated_sum_rocm_(share, compensation);
}

/** A column's F32 norm from each of 32 lanes' F32 shares. */
NUMKONG_DEVICE nk_f32_t nk_cross_pack_norm_f32_rocm_(nk_f32_t share) {
    for (unsigned offset = 16; offset != 0; offset >>= 1) share += nk_shuffle_xor_f32_rocm_(share, offset);
    return share;
}

/** A column's U32 norm from each of 32 lanes' exact shares, truncated like the serial backends'. */
NUMKONG_DEVICE nk_u32_t nk_cross_pack_norm_u32_rocm_(nk_u64_t share) {
    for (unsigned offset = 16; offset != 0; offset >>= 1) share += nk_shuffle_xor_u64_rocm_(share, offset);
    return (nk_u32_t)share;
}

/** A block-scaled column's rebased norm, which lane 0 sums whole, as the tiles do. */
NUMKONG_DEVICE nk_cross_wide_sum_t nk_cross_pack_norm_cross_wide_sum_rocm_(nk_cross_wide_sum_t norm) { return norm; }

#pragma endregion Pack Norms

#pragma region Launchers

/** Whether the device of @p stream reaches the @p a_rows rows of @p a, their @p depth_bytes codes
 *  and @p scale_blocks scales, the @p packed_bytes of @p b_packed, the @p c_rows rows of
 *  @p c_row_bytes at @p c, and the workspace. A row count of zero reaches nothing. */
NUMKONG_INLINE nk_status_t nk_cross_accessible_rocm_(nk_cross_operand_t const *a, nk_size_t a_rows, nk_size_t a_stride,
                                                     nk_size_t depth_bytes, nk_size_t scale_blocks,
                                                     void const *b_packed, nk_size_t packed_bytes, void const *c,
                                                     nk_size_t c_rows, nk_size_t c_stride, nk_size_t c_row_bytes,
                                                     void const *workspace, nk_size_t workspace_bytes,
                                                     nk_stream_t stream) {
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

/** Dense 16-bit matrix multiply-adds per clock of one compute unit of gfx major @p major, minor
 *  @p minor, or zero where unknown. */
NUMKONG_INLINE nk_u32_t nk_multiply_adds_per_clock_rocm_(int major, int minor) {
    if (major != 9) return 0;
    switch (minor) {
    case 4: return 1024; // MI300X datasheet: 1307.4 dense FP16 TFLOPS over 304 CUs at 2.1 GHz
    case 5: return 2048; // CDNA4 whitepaper: twice CDNA3's dense 16-bit matrix rate per CU per clock
    default: return 0;
    }
}

/** The multiply-adds one compute unit of @p device issues while its memory moves a byte, or zero
 *  where unknown, read once per device: each clock attribute costs the driver about 0.3 ms. */
NUMKONG_INLINE nk_f32_t nk_multiply_adds_per_byte_rocm_(int device) {
    static nk_u64_t known[64];
    if (device < 0 || device >= 64) return 0;
    nk_fui32_t cached;
    cached.u = (nk_u32_t)nk_load_relaxed_u64_rocm_(&known[device]);
    if (cached.u) return cached.f;
    int major = 0, minor = 0, clock = 0, memory_clock = 0, bus = 0;
    if (hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, device) != hipSuccess ||
        hipDeviceGetAttribute(&minor, hipDeviceAttributeComputeCapabilityMinor, device) != hipSuccess)
        return 0;
    nk_u32_t const rate = nk_multiply_adds_per_clock_rocm_(major, minor);
    if (!rate || hipDeviceGetAttribute(&clock, hipDeviceAttributeClockRate, device) != hipSuccess ||
        hipDeviceGetAttribute(&memory_clock, hipDeviceAttributeMemoryClockRate, device) != hipSuccess ||
        hipDeviceGetAttribute(&bus, hipDeviceAttributeMemoryBusWidth, device) != hipSuccess || !clock ||
        !memory_clock || bus < 8)
        return 0;
    // Double data rate memory moves the bus twice per memory clock, both clocks in kilohertz.
    cached.f = (nk_f32_t)rate * (nk_f32_t)clock / (2.0f * (nk_f32_t)memory_clock * (nk_f32_t)(bus / 8));
    nk_store_relaxed_u64_rocm_(&known[device], cached.u);
    return cached.f;
}

/** @c nk_cross_depth_slices_simt_ on the stream's device for the tiles a launch over rows
 *  @p rows_begin to @p rows_end of @p column_count columns visits, of a Gram matrix's upper
 *  triangle when @p symmetric, @p multiprocessors_per_tile to each tile. */
NUMKONG_INLINE nk_status_t nk_cross_depth_slices_rocm_(nk_size_t rows_begin, nk_size_t rows_end, nk_size_t column_count,
                                                       int symmetric, nk_size_t depth_bytes, nk_size_t tile_rows,
                                                       nk_size_t tile_columns, nk_size_t slab_bytes,
                                                       nk_size_t partial_bytes, unsigned multiprocessors_per_tile,
                                                       nk_size_t slices_max, nk_stream_t stream, nk_size_t *slices) {
    *slices = 1;
    nk_size_t output_tiles = 0;
    nk_status_t status = nk_cross_output_tiles_simt_(rows_begin, rows_end, column_count, tile_rows, tile_columns,
                                                     symmetric, &output_tiles);
    if (status != nk_success_k || !output_tiles || !depth_bytes) return status;
    int device = 0, multiprocessors = 0;
    if (nk_stream_device_rocm_(stream, &device) != hipSuccess ||
        hipDeviceGetAttribute(&multiprocessors, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess)
        return nk_device_code_mismatch_k;
    return nk_cross_depth_slices_simt_(output_tiles, depth_bytes, tile_rows, tile_columns, slab_bytes, partial_bytes,
                                       (nk_size_t)multiprocessors / multiprocessors_per_tile,
                                       multiprocessors_per_tile * nk_multiply_adds_per_byte_rocm_(device), slices_max,
                                       slices);
}

/** Sums with @p kernel, a fold kernel of the entry that split its depth, the partial outputs inside
 *  @p band its launch of @p arguments, over tiles of @p tile_rows, left in the workspace, into the
 *  output @p c. */
NUMKONG_INLINE nk_status_t nk_cross_fold_slices_rocm_(void const *kernel, nk_cross_tile_arguments_t *arguments,
                                                      nk_diagonal_band_t band, nk_size_t tile_rows, void *c,
                                                      nk_size_t c_stride, nk_stream_t stream) {
    nk_size_t const outputs_blocks = nk_size_divide_round_up_(
        (arguments->rows_end - arguments->rows_begin) * arguments->column_count, nk_cross_threads_simt_k);
    void *launch_arguments[5] = {arguments, &band, &tile_rows, &c, &c_stride};
    return nk_launch_rocm_(kernel, outputs_blocks < 1024 ? outputs_blocks : 1024, nk_cross_threads_simt_k,
                           launch_arguments, 0, stream);
}

/** Validates the contract and launches as many blocks of @p kernel as stay resident, each walking
 *  @p tile × @p tile output tiles with a stride of the grid. @p b_norms holds the packed column
 *  norms a @c packed metric reads, or is null. @p block_size is the block of a block-scaled dtype,
 *  whose @p depth it must divide and whose operands must carry scales, or zero for plain dtypes.
 *  Codes need 16-byte rows, while scales may sit at any byte, as dense rows of them do. More than
 *  one of @p slices splits the depth into slabs of @p slab_bytes: unless the @p workspace is empty,
 *  each slice's partials land there, and the @p fold kernel sums them inside @p band into @p c. */
NUMKONG_INLINE nk_status_t nk_cross_launch_rocm_(
    void const *kernel, unsigned tile, unsigned threads, nk_cross_operand_t const *a, nk_cross_operand_t const *b,
    void const *b_norms, void *c, nk_size_t result_bytes, nk_size_t rows_begin, nk_size_t rows_end,
    nk_size_t column_count, nk_size_t depth, nk_size_t block_size, nk_size_t depth_bytes, nk_size_t a_stride,
    nk_size_t b_stride, nk_size_t c_stride, nk_size_t slab_bytes, nk_diagonal_band_t band, nk_size_t slices,
    void const *fold, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (block_size && (depth % block_size || !a->scales || !b->scales)) return nk_unexpected_dimensions_k;
    if ((((nk_size_t)a->elements) | a_stride | ((nk_size_t)b->elements) | b_stride) & 15 ||
        (((nk_size_t)c) | c_stride) & (result_bytes - 1))
        return nk_misaligned_k;
    if (rows_end <= rows_begin || column_count == 0) return nk_success_k;
    // A split depth stores each slice's partials into the workspace, and an empty one runs whole.
    nk_size_t const partial_bytes = nk_cross_partial_bytes_simt_(block_size);
    nk_size_t const partials_bytes = nk_cross_slices_bytes_simt_(slices, rows_end - rows_begin, column_count, tile,
                                                                 partial_bytes);
    if (!workspace_bytes) slices = 1;
    else if (workspace_bytes < partials_bytes) return nk_unexpected_dimensions_k;
    else if (slices > 1 && ((nk_size_t)workspace & 15)) return nk_misaligned_k;
    nk_size_t const column_tiles = nk_size_divide_round_up_(column_count, tile);
    nk_size_t const tiles = nk_size_divide_round_up_(rows_end - rows_begin, tile) * column_tiles;
    nk_cross_tile_arguments_t arguments;
    arguments.a = (unsigned char const *)a->elements, arguments.b = (unsigned char const *)b->elements;
    arguments.c = slices > 1 ? workspace : c;
    arguments.rows_begin = rows_begin, arguments.rows_end = rows_end, arguments.column_count = column_count;
    arguments.depth = depth, arguments.depth_bytes = depth_bytes, arguments.a_stride = a_stride;
    arguments.b_stride = b_stride;
    arguments.c_stride = slices > 1 ? nk_size_round_up_to_multiple_(column_count * partial_bytes, 16) : c_stride;
    arguments.column_tiles = column_tiles, arguments.tiles = tiles * slices, arguments.slice_tiles = tiles;
    arguments.depth_slabs = slab_bytes ? nk_size_divide_round_up_(depth_bytes, slab_bytes) : 0;
    arguments.slice_slabs = nk_size_divide_round_up_(arguments.depth_slabs, slices);
    arguments.b_norms = b_norms;
    arguments.norms = NUMKONG_NULL;
    arguments.a_scales = a->scales, arguments.b_scales = b->scales;
    arguments.a_scales_stride = a->scales_stride, arguments.b_scales_stride = b->scales_stride;
    arguments.a_tensor_scale = a->tensor_scale, arguments.b_tensor_scale = b->tensor_scale;
    nk_status_t const launched = nk_launch_resident_rocm_(kernel, threads, 0, arguments.tiles, &arguments, stream);
    if (launched != nk_success_k || slices == 1) return launched;
    return nk_cross_fold_slices_rocm_(fold, &arguments, band, tile, c, c_stride, stream);
}

/** Launches @p kernel with one 32-lane group per packed column, walked with a grid stride, which
 *  records the packing @p capability and the tensor scale of @p b. */
NUMKONG_INLINE nk_status_t nk_cross_pack_launch_rocm_(void const *kernel, void const *finish_kernel,
                                                      nk_cross_operand_t const *b, nk_size_t column_count,
                                                      nk_size_t depth, nk_size_t depth_bytes, nk_size_t b_stride,
                                                      void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                                      nk_size_t depth_values_padded, nk_capability_t capability,
                                                      nk_size_t scales_stride, nk_stream_t stream) {
    nk_size_t const columns = columns_end > columns_begin ? columns_end - columns_begin : 0;
    nk_size_t const needed = nk_size_divide_round_up_(columns, nk_cross_pack_groups_k);
    nk_size_t const blocks = needed == 0 ? 1 : needed < 65535 ? needed : 65535;
    void const *elements = b->elements;
    nk_u8_t const *scale_values = b->scales;
    nk_size_t scale_values_stride = b->scales_stride;
    nk_f32_t const *tensor_scale = b->tensor_scale;
    void *arguments[14];
    arguments[0] = &elements, arguments[1] = &column_count, arguments[2] = &depth, arguments[3] = &depth_bytes;
    arguments[4] = &b_stride, arguments[5] = &b_packed, arguments[6] = &columns_begin, arguments[7] = &columns_end;
    arguments[8] = &depth_values_padded, arguments[9] = &capability, arguments[10] = &scale_values;
    arguments[11] = &scale_values_stride, arguments[12] = &tensor_scale, arguments[13] = &scales_stride;
    nk_status_t const status = nk_launch_rocm_(kernel, blocks, nk_cross_pack_threads_simt_k, arguments, 0, stream);
    if (status != nk_success_k || !finish_kernel || !columns) return status;
    nk_size_t const finish_needed = nk_size_divide_round_up_(columns, nk_cross_pack_threads_simt_k);
    return nk_launch_rocm_(finish_kernel, finish_needed < 65535 ? finish_needed : 65535, nk_cross_pack_threads_simt_k,
                           arguments, 0, stream);
}

#pragma endregion Launchers

#pragma region Cross Macros

/**
 *  @brief Generates a pack into the serial layout on the device: its size, the shape accessor
 *      copying a device-resident packed buffer's header back, its kernel and the launching entry.
 *
 *  The kernel gives one 32-lane group to each column. The header is written only when
 *  @p columns_begin is zero, and each packed column gets its row and its norm, so disjoint column
 *  ranges may be packed by separate calls, exactly as with @c nk_define_cross_pack_. Rows already
 *  in place, as a pack from the transpose leaves them, only get their norms.
 *
 *  @param[in] load_fn Device map from an input byte to its packed byte, the identity unless the
 *      multiply wants a remap.
 *  @param[in] norm_value_type The serial backends' norm type: @c f64, @c f32 or @c u32.
 *  @param[in] compute_norm_fn Device share of a column's sum of squares for one lane of 32, which
 *      @c nk_cross_pack_norm_f64_rocm_, @c nk_cross_pack_norm_f32_rocm_ or
 *      @c nk_cross_pack_norm_u32_rocm_ merges.
 *  @sa nk_define_cross_pack_ and nk_define_cross_packed_shape_ for the host originals.
 */
#define nk_define_cross_pack_rocm_(input_type_name, isa_suffix, input_value_type, packed_value_type, load_fn,        \
                                   norm_value_type, compute_norm_fn, depth_simd_dimensions, dimensions_per_value,    \
                                   finish_kernel)                                                                    \
    nk_define_cross_pack_size_simt_(input_type_name, isa_suffix, packed_value_type, norm_value_type,                 \
                                    depth_simd_dimensions, dimensions_per_value)                                     \
    NUMKONG_API nk_status_t nk_dots_packed_shape_##input_type_name##_##isa_suffix(                                   \
        void const *b_packed, nk_size_t *columns, nk_size_t *depth, nk_stream_t stream) {                            \
        if ((nk_size_t)b_packed & 15) return nk_misaligned_k;                                                        \
        nk_cross_packed_buffer_header_t header;                                                                      \
        nk_status_t const status = nk_read_rocm_(&header, b_packed, sizeof(header), stream);                         \
        if (status != nk_success_k) return status;                                                                   \
        if (header.capability != nk_cap_##isa_suffix##_k) return nk_pack_mismatch_k;                                 \
        *columns = header.column_count, *depth = header.depth_dimensions;                                            \
        return nk_success_k;                                                                                         \
    }                                                                                                                \
    static __global__ void __launch_bounds__(nk_cross_pack_threads_simt_k, 1)                                        \
        nk_dots_pack_##input_type_name##_##isa_suffix##_kernel_(                                                     \
            unsigned char const *b, nk_size_t column_count, nk_size_t depth, nk_size_t depth_bytes,                  \
            nk_size_t b_stride, unsigned char *b_packed, nk_size_t columns_begin, nk_size_t columns_end,             \
            nk_size_t depth_values_padded, nk_capability_t capability, nk_byte_t const *b_scales,                    \
            nk_size_t b_scales_stride, nk_f32_t const *b_tensor_scale, nk_size_t scales_stride) {                    \
        nk_size_t const row_bytes = depth_values_padded * sizeof(nk_##packed_value_type##_t);                        \
        nk_f32_t const tensor_scale = b_tensor_scale ? *b_tensor_scale : 1;                                          \
        if (columns_begin == 0 && blockIdx.x == 0 && threadIdx.x == 0) {                                             \
            nk_cross_packed_buffer_header_t *header = (nk_cross_packed_buffer_header_t *)b_packed;                   \
            header->column_count = (nk_u32_t)column_count;                                                           \
            header->depth_dimensions = (nk_u32_t)depth;                                                              \
            header->depth_padded_values = (nk_u32_t)depth_values_padded;                                             \
            header->scales_stride = (nk_u32_t)scales_stride;                                                         \
            header->tensor_scale = tensor_scale;                                                                     \
            header->norms_offset = (nk_u32_t)(sizeof(nk_cross_packed_buffer_header_t) +                              \
                                              column_count * (row_bytes + scales_stride));                           \
            header->capability = capability;                                                                         \
            for (unsigned reserved_index = 0; reserved_index < 8; ++reserved_index)                                  \
                header->reserved[reserved_index] = 0;                                                                \
        }                                                                                                            \
        unsigned char *rows = b_packed + sizeof(nk_cross_packed_buffer_header_t);                                    \
        unsigned char *scales = rows + column_count * row_bytes;                                                     \
        nk_##norm_value_type##_t *norms = (nk_##norm_value_type##_t *)(scales + column_count * scales_stride);       \
        unsigned const lane = threadIdx.x & 31;                                                                      \
        nk_size_t const groups = (nk_size_t)gridDim.x * (blockDim.x >> 5);                                           \
        for (nk_size_t column = columns_begin + (nk_size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);      \
             column < columns_end; column += groups) {                                                               \
            unsigned char const *source = b + column * b_stride;                                                     \
            unsigned char *destination = rows + column * row_bytes;                                                  \
            for (nk_size_t byte = lane; byte < row_bytes && source != destination; byte += 32)                       \
                destination[byte] = byte < depth_bytes ? load_fn(source[byte]) : 0;                                  \
            unsigned char const *source_scales = b_scales + column * b_scales_stride;                                \
            for (nk_size_t byte = lane; byte < scales_stride; byte += 32)                                            \
                scales[column * scales_stride + byte] =                                                              \
                    byte < nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, depth) ? source_scales[byte] : 0; \
            nk_##norm_value_type##_t const norm = nk_cross_pack_norm_##norm_value_type##_rocm_(                      \
                compute_norm_fn(source, depth, lane, source_scales, tensor_scale));                                  \
            if (lane == 0) norms[column] = norm;                                                                     \
        }                                                                                                            \
    }                                                                                                                \
    NUMKONG_API nk_status_t nk_dots_pack_##input_type_name##_##isa_suffix(                                           \
        nk_cross_##input_type_name##_operand_t const *b_operand, nk_size_t column_count, nk_size_t depth,            \
        nk_size_t b_stride, void *b_packed, nk_size_t columns_begin, nk_size_t columns_end, nk_stream_t stream) {    \
        nk_cross_operand_t const b = nk_cross_operand_serial_(nk_##input_type_name##_k, b_operand, b_stride);        \
        nk_size_t const depth_values_padded = nk_cross_padded_values_simt_(                                          \
            depth, depth_simd_dimensions, dimensions_per_value, sizeof(nk_##packed_value_type##_t));                 \
        nk_size_t const depth_bytes = depth / dimensions_per_value * sizeof(nk_##input_value_type##_t);              \
        nk_size_t const scales_stride = nk_cross_scales_stride_serial_(nk_##input_type_name##_k, depth);             \
        if (!nk_cross_whole_blocks_serial_(nk_##input_type_name##_k, depth) || (scales_stride && !b.scales))         \
            return nk_unexpected_dimensions_k;                                                                       \
        nk_size_t packed_bytes = 0;                                                                                  \
        nk_status_t status = nk_dots_pack_size_##input_type_name##_##isa_suffix(column_count, depth, &packed_bytes); \
        if (status == nk_success_k)                                                                                  \
            status = nk_cross_accessible_rocm_(&b, columns_end, b_stride, depth_bytes,                               \
                                               nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, depth),       \
                                               b_packed, packed_bytes, NUMKONG_NULL, 0, 0, 0, NUMKONG_NULL, 0,       \
                                               stream);                                                              \
        if (status != nk_success_k) return status;                                                                   \
        void const *kernel = (void const *)nk_dots_pack_##input_type_name##_##isa_suffix##_kernel_;                  \
        return nk_cross_pack_launch_rocm_(kernel, finish_kernel, &b, column_count, depth, depth_bytes, b_stride,     \
                                          b_packed, columns_begin, columns_end, depth_values_padded,                 \
                                          nk_cap_##isa_suffix##_k, scales_stride, stream);                           \
    }

/**
 *  @brief Generates both shapes of one metric on @p tile: C = A × Bᵀ, or its angular or euclidean
 *      distances, over a B packed by @c nk_define_cross_pack_rocm_, and the Gram matrix C = A × Aᵀ,
 *      or its distances, over rows [rows_begin, rows_end), each with its kernel.
 *  @param[in] metric @c dot, @c angular or @c euclidean, naming both the entry and the epilogue.
 *  @param[in] tile The stem of the launch shape, like @c b32_rocm. The tile function itself is
 *      @c nk_cross_tile_<input_type_name>_<isa_suffix>_, taking the metric, the band and the
 *      launch arguments. The symmetric kernel skips the tiles wholly outside its band.
 *  @sa nk_define_cross_packed_ and nk_define_cross_symmetric_ for the host originals.
 */
#define nk_define_cross_rocm_(metric, input_type_name, isa_suffix, tile, input_value_type, packed_value_type,          \
                              result_value_type, depth_simd_dimensions, dimensions_per_value)                          \
    static __global__ void __launch_bounds__(nk_cross_threads_##tile##_k, 1)                                           \
        nk_##metric##s_packed_##input_type_name##_##isa_suffix##_kernel_(nk_cross_tile_arguments_t arguments) {        \
        nk_diagonal_band_t const band = {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX};                                          \
        nk_cross_tile_##input_type_name##_##isa_suffix##_(nk_cross_metric_##metric##_k, band, &arguments);             \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_cross_threads_simt_k, 1)                                               \
        nk_##metric##s_fold_##input_type_name##_##isa_suffix##_kernel_(nk_cross_tile_arguments_t arguments,            \
                                                                       nk_diagonal_band_t band, nk_size_t tile_rows,   \
                                                                       void *c, nk_size_t c_stride) {                  \
        if (nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size)                                      \
            nk_cross_fold_slices_wide_rocm_(band, &arguments, tile_rows, (nk_f32_t *)c, c_stride);                     \
        else if (nk_##result_value_type##_k == nk_f32_k)                                                               \
            nk_cross_fold_slices_f32_simt_(band, &arguments, tile_rows, (nk_f32_t *)c, c_stride);                      \
        else if (sizeof(nk_##result_value_type##_t) == sizeof(nk_u32_t))                                               \
            nk_cross_fold_slices_u32_simt_(band, &arguments, tile_rows, (nk_u32_t *)c, c_stride);                      \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_##metric##s_packed_slices_##input_type_name##_##isa_suffix##_(                       \
        nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_size_t workspace_bytes, nk_stream_t stream,        \
        nk_size_t *slices, nk_size_t *slice_bytes) {                                                                   \
        nk_size_t const block_size = nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size;             \
        *slices = 1, *slice_bytes = 0;                                                                                 \
        if (nk_cross_metric_##metric##_k != nk_cross_metric_dot_k ||                                                   \
            !nk_cross_splits_simt_(nk_cross_metric_##metric##_k, block_size, nk_cross_slab_bytes_##tile##_k,           \
                                   sizeof(nk_##result_value_type##_t)))                                                \
            return nk_success_k;                                                                                       \
        *slice_bytes = nk_cross_slice_bytes_simt_(nk_cross_metric_##metric##_k, 0, rows, column_count,                 \
                                                  nk_cross_tile_##tile##_k, nk_cross_partial_bytes_simt_(block_size)); \
        return nk_cross_depth_slices_rocm_(0, rows, column_count, 0,                                                   \
                                           depth / dimensions_per_value * sizeof(nk_##input_value_type##_t),           \
                                           nk_cross_tile_##tile##_k, nk_cross_tile_##tile##_k,                         \
                                           nk_cross_slab_bytes_##tile##_k, nk_cross_partial_bytes_simt_(block_size),   \
                                           1, *slice_bytes ? workspace_bytes / *slice_bytes : 0, stream, slices);      \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_packed_workspace_##input_type_name##_##isa_suffix(                          \
        nk_size_t rows, nk_size_t column_count, nk_size_t depth, nk_workspace_t *workspace, nk_stream_t stream) {      \
        nk_size_t slices = 1, slice_bytes = 0;                                                                         \
        nk_status_t const status = nk_##metric##s_packed_slices_##input_type_name##_##isa_suffix##_(                   \
            rows, column_count, depth, NUMKONG_SIZE_MAX, stream, &slices, &slice_bytes);                               \
        workspace->bytes_per_slot = slices > 1 ? slice_bytes : 0;                                                      \
        workspace->fastest_bytes = slices * workspace->bytes_per_slot, workspace->smallest_bytes = 0;                  \
        return status;                                                                                                 \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_packed_##input_type_name##_##isa_suffix(                                    \
        nk_cross_##input_type_name##_operand_t const *a_operand, void const *b_packed_buffer,                          \
        nk_##result_value_type##_t *c_matrix, nk_size_t rows, nk_size_t column_count, nk_size_t depth,                 \
        nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {      \
        nk_size_t slices = 1, slice_bytes = 0;                                                                         \
        nk_status_t status = nk_##metric##s_packed_slices_##input_type_name##_##isa_suffix##_(                         \
            rows, column_count, depth, workspace_bytes, stream, &slices, &slice_bytes);                                \
        if (status != nk_success_k) return status;                                                                     \
        nk_size_t const row_bytes = nk_cross_padded_values_simt_(depth, depth_simd_dimensions, dimensions_per_value,   \
                                                                 sizeof(nk_##packed_value_type##_t)) *                 \
                                    sizeof(nk_##packed_value_type##_t);                                                \
        nk_size_t const scales_stride = nk_cross_scales_stride_serial_(nk_##input_type_name##_k, depth);               \
        nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed_buffer;      \
        nk_u8_t const *b_rows = (nk_u8_t const *)(header + 1);                                                         \
        nk_cross_operand_t const a = nk_cross_operand_serial_(nk_##input_type_name##_k, a_operand, a_stride);          \
        nk_cross_operand_t const b = {b_rows, scales_stride ? b_rows + column_count * row_bytes : NUMKONG_NULL,        \
                                      scales_stride, &header->tensor_scale};                                           \
        nk_size_t const results_bytes = column_count * sizeof(nk_##result_value_type##_t);                             \
        nk_size_t packed_bytes = 0;                                                                                    \
        status = nk_dots_pack_size_##input_type_name##_##isa_suffix(column_count, depth, &packed_bytes);               \
        if (status == nk_success_k)                                                                                    \
            status = nk_cross_accessible_rocm_(                                                                        \
                &a, rows, a_stride, depth / dimensions_per_value * sizeof(nk_##input_value_type##_t),                  \
                nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, depth), b_packed_buffer, packed_bytes,         \
                c_matrix, rows, c_stride, results_bytes, workspace, workspace_bytes, stream);                          \
        if (status != nk_success_k) return status;                                                                     \
        return nk_cross_launch_rocm_(                                                                                  \
            (void const *)nk_##metric##s_packed_##input_type_name##_##isa_suffix##_kernel_, nk_cross_tile_##tile##_k,  \
            nk_cross_threads_##tile##_k, &a, &b, b_rows + column_count * (row_bytes + scales_stride), c_matrix,        \
            sizeof(nk_##result_value_type##_t), 0, rows, column_count, depth,                                          \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size,                                      \
            depth / dimensions_per_value * sizeof(nk_##input_value_type##_t), a_stride, row_bytes, c_stride,           \
            nk_cross_slab_bytes_##tile##_k, nk_diagonal_band_packed_simt_(), slices,                                   \
            (void const *)nk_##metric##s_fold_##input_type_name##_##isa_suffix##_kernel_, workspace, workspace_bytes,  \
            stream);                                                                                                   \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_cross_threads_##tile##_k, 1)                                           \
        nk_##metric##s_symmetric_##input_type_name##_##isa_suffix##_kernel_(nk_cross_tile_arguments_t arguments) {     \
        nk_diagonal_band_t const band = {0, NUMKONG_SIZE_MAX};                                                         \
        nk_cross_tile_##input_type_name##_##isa_suffix##_(nk_cross_metric_##metric##_k, band, &arguments);             \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_##metric##s_symmetric_slices_##input_type_name##_##isa_suffix##_(                    \
        nk_size_t vector_count, nk_size_t depth, nk_size_t rows_begin, nk_size_t rows_end, nk_size_t workspace_bytes,  \
        nk_stream_t stream, nk_size_t *slices, nk_size_t *slice_bytes) {                                               \
        nk_size_t const block_size = nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size;             \
        *slices = 1, *slice_bytes = 0;                                                                                 \
        if (nk_cross_metric_##metric##_k != nk_cross_metric_dot_k ||                                                   \
            !nk_cross_splits_simt_(nk_cross_metric_##metric##_k, block_size, nk_cross_slab_bytes_##tile##_k,           \
                                   sizeof(nk_##result_value_type##_t)))                                                \
            return nk_success_k;                                                                                       \
        rows_end = nk_min_of_two(rows_end, vector_count);                                                              \
        *slice_bytes = nk_cross_slice_bytes_simt_(nk_cross_metric_##metric##_k, 1,                                     \
                                                  rows_end > rows_begin ? rows_end - rows_begin : 0, vector_count,     \
                                                  nk_cross_tile_##tile##_k, nk_cross_partial_bytes_simt_(block_size)); \
        return nk_cross_depth_slices_rocm_(rows_begin, rows_end, vector_count, 1,                                      \
                                           depth / dimensions_per_value * sizeof(nk_##input_value_type##_t),           \
                                           nk_cross_tile_##tile##_k, nk_cross_tile_##tile##_k,                         \
                                           nk_cross_slab_bytes_##tile##_k, nk_cross_partial_bytes_simt_(block_size),   \
                                           1, *slice_bytes ? workspace_bytes / *slice_bytes : 0, stream, slices);      \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_symmetric_workspace_##input_type_name##_##isa_suffix(                       \
        nk_size_t vector_count, nk_size_t depth, nk_size_t rows_begin, nk_size_t rows_end, nk_workspace_t *workspace,  \
        nk_stream_t stream) {                                                                                          \
        nk_size_t slices = 1, slice_bytes = 0;                                                                         \
        nk_status_t const status = nk_##metric##s_symmetric_slices_##input_type_name##_##isa_suffix##_(                \
            vector_count, depth, rows_begin, rows_end, NUMKONG_SIZE_MAX, stream, &slices, &slice_bytes);               \
        workspace->bytes_per_slot = slices > 1 ? slice_bytes : 0;                                                      \
        workspace->fastest_bytes = slices * workspace->bytes_per_slot, workspace->smallest_bytes = 0;                  \
        return status;                                                                                                 \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_##metric##s_symmetric_##input_type_name##_##isa_suffix(                                 \
        nk_cross_##input_type_name##_operand_t const *vectors_operand, nk_size_t vector_count, nk_size_t depth,        \
        nk_size_t stride, nk_##result_value_type##_t *result, nk_size_t result_stride, nk_size_t rows_begin,           \
        nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                          \
        nk_size_t slices = 1, slice_bytes = 0;                                                                         \
        nk_status_t const sliced = nk_##metric##s_symmetric_slices_##input_type_name##_##isa_suffix##_(                \
            vector_count, depth, rows_begin, rows_end, workspace_bytes, stream, &slices, &slice_bytes);                \
        if (sliced != nk_success_k) return sliced;                                                                     \
        rows_end = nk_min_of_two(rows_end, vector_count);                                                              \
        nk_cross_operand_t const vectors = nk_cross_operand_serial_(nk_##input_type_name##_k, vectors_operand,         \
                                                                    stride);                                           \
        nk_status_t const reached = nk_cross_accessible_rocm_(                                                         \
            &vectors, vector_count, stride, depth / dimensions_per_value * sizeof(nk_##input_value_type##_t),          \
            nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, depth), NUMKONG_NULL, 0, result,                   \
            rows_end > rows_begin ? rows_end : 0, result_stride, vector_count * sizeof(nk_##result_value_type##_t),    \
            workspace, workspace_bytes, stream);                                                                       \
        if (reached != nk_success_k) return reached;                                                                   \
        return nk_cross_launch_rocm_(                                                                                  \
            (void const *)nk_##metric##s_symmetric_##input_type_name##_##isa_suffix##_kernel_,                         \
            nk_cross_tile_##tile##_k, nk_cross_threads_##tile##_k, &vectors, &vectors, 0, result,                      \
            sizeof(nk_##result_value_type##_t), rows_begin, rows_end, vector_count, depth,                             \
            nk_block_scaled_format_of_dtype(nk_##input_type_name##_k).block_size,                                      \
            depth / dimensions_per_value * sizeof(nk_##input_value_type##_t), stride, stride, result_stride,           \
            nk_cross_slab_bytes_##tile##_k, nk_diagonal_band_symmetric_simt_(), slices,                                \
            (void const *)nk_##metric##s_fold_##input_type_name##_##isa_suffix##_kernel_, workspace, workspace_bytes,  \
            stream);                                                                                                   \
    }

#pragma endregion Cross Macros

#pragma region Baseline Kernels

#if NUMKONG_TARGET_ROCM
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F64
nk_define_cross_pack_rocm_(f64, rocm, f64, f64, nk_load_b8_simt_, f64, nk_f64_lane_sumsq_rocm_, 2, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, f64, rocm, f64_rocm, f64, f64, f64, 2, 1)
#endif
#if NUMKONG_DTYPE_F32
nk_define_cross_pack_rocm_(f32, rocm, f32, f32, nk_load_b8_simt_, f64, nk_f32_lane_sumsq_rocm_, 4, 1, NUMKONG_NULL)
nk_define_cross_pack_transposed_simt_(f32, rocm, 4, NUMKONG_NULL, rocm)
nk_define_cross_rocm_(dot, f32, rocm, f64_rocm, f32, f32, f64, 4, 1)
#endif

#if NUMKONG_DTYPE_BF16
/** Rescans the norms of a BF16 pack near F32's range, after the pack kernel wrote them. */
static __global__ void __launch_bounds__(nk_cross_pack_threads_simt_k, 1)
    nk_dots_pack_bf16_rocm_finish_kernel_(nk_byte_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t,
                                          nk_size_t b_stride, nk_byte_t *b_packed, nk_size_t columns_begin,
                                          nk_size_t columns_end, nk_size_t depth_values_padded) {
    nk_cross_pack_finish_bf16_simt_(b, column_count, depth, b_stride, b_packed, columns_begin, columns_end,
                                    depth_values_padded);
}
nk_define_cross_pack_rocm_(bf16, rocm, bf16, bf16, nk_load_b8_simt_, f32, nk_bf16_lane_sumsq_rocm_, 8, 1,
                           (void const *)nk_dots_pack_bf16_rocm_finish_kernel_)
nk_define_cross_pack_transposed_simt_(bf16, rocm, 8, (void const *)nk_dots_pack_bf16_rocm_finish_kernel_, rocm)
nk_define_cross_rocm_(dot, bf16, rocm, b32_rocm, bf16, bf16, f32, 8, 1)
#endif
#if NUMKONG_DTYPE_F16
nk_define_cross_pack_rocm_(f16, rocm, f16, f16, nk_load_b8_simt_, f32, nk_f16_lane_sumsq_rocm_, 8, 1, NUMKONG_NULL)
nk_define_cross_pack_transposed_simt_(f16, rocm, 8, NUMKONG_NULL, rocm)
nk_define_cross_rocm_(dot, f16, rocm, b32_rocm, f16, f16, f32, 8, 1)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_rocm_(e5m2, rocm, e5m2, e5m2, nk_load_b8_simt_, f32, nk_e5m2_lane_sumsq_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e5m2, rocm, b32_rocm, e5m2, e5m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_rocm_(e4m3, rocm, e4m3, e4m3, nk_load_b8_simt_, f32, nk_e4m3_lane_sumsq_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e4m3, rocm, b32_rocm, e4m3, e4m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_rocm_(e3m2, rocm, e3m2, e3m2, nk_load_b8_simt_, f32, nk_e3m2_lane_sumsq_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e3m2, rocm, b32_rocm, e3m2, e3m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_rocm_(e2m3, rocm, e2m3, e2m3, nk_load_b8_simt_, f32, nk_e2m3_lane_sumsq_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, e2m3, rocm, b32_rocm, e2m3, e2m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_cross_pack_rocm_(e2m1, rocm, e2m1x2, e2m1x2, nk_load_b8_simt_, f32, nk_e2m1_lane_sumsq_rocm_, 32, 2,
                           NUMKONG_NULL)
nk_define_cross_rocm_(dot, e2m1, rocm, b32_rocm, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_I8
nk_define_cross_pack_rocm_(i8, rocm, i8, i8, nk_load_b8_simt_, u32, nk_i8_lane_sumsq_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, i8, rocm, b32_rocm, i8, i8, i32, 16, 1)
#endif
#if NUMKONG_DTYPE_U8
nk_define_cross_pack_rocm_(u8, rocm, u8, u8, nk_load_b8_simt_, u32, nk_u8_lane_sumsq_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, u8, rocm, b32_rocm, u8, u8, u32, 16, 1)
#endif
#if NUMKONG_DTYPE_I4
nk_define_cross_pack_rocm_(i4, rocm, i4x2, i4x2, nk_load_b8_simt_, u32, nk_i4_lane_sumsq_rocm_, 32, 2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, i4, rocm, b32_rocm, i4x2, i4x2, i32, 32, 2)
#endif
#if NUMKONG_DTYPE_U4
nk_define_cross_pack_rocm_(u4, rocm, u4x2, u4x2, nk_load_b8_simt_, u32, nk_u4_lane_sumsq_rocm_, 32, 2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, u4, rocm, b32_rocm, u4x2, u4x2, u32, 32, 2)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_rocm_(nvfp4, rocm, e2m1x2, e2m1x2, nk_load_b8_simt_, cross_wide_sum,
                           nk_cross_scaled_pack_norm_nvfp4_rocm_, 32, 2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, nvfp4, rocm, b32_rocm, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_rocm_(mxfp4, rocm, e2m1x2, e2m1x2, nk_load_b8_simt_, cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp4_rocm_, 32, 2, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp4, rocm, b32_rocm, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_rocm_(mxfp6e2m3, rocm, e2m3, e2m3, nk_load_b8_simt_, cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp6e2m3_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp6e2m3, rocm, b32_rocm, e2m3, e2m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_rocm_(mxfp6e3m2, rocm, e3m2, e3m2, nk_load_b8_simt_, cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp6e3m2_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp6e3m2, rocm, b32_rocm, e3m2, e3m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_rocm_(mxfp8e4m3, rocm, e4m3, e4m3, nk_load_b8_simt_, cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp8e4m3_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp8e4m3, rocm, b32_rocm, e4m3, e4m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_rocm_(mxfp8e5m2, rocm, e5m2, e5m2, nk_load_b8_simt_, cross_wide_sum,
                           nk_cross_scaled_pack_norm_mxfp8e5m2_rocm_, 16, 1, NUMKONG_NULL)
nk_define_cross_rocm_(dot, mxfp8e5m2, rocm, b32_rocm, e5m2, e5m2, f32, 16, 1)
#endif
#endif // NUMKONG_FAMILY_DOTS
#endif // NUMKONG_TARGET_ROCM

#pragma endregion Baseline Kernels

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_DOTS_ROCM_CUH
