/**
 *  @file include/numkong/attention/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief CUDA baseline of packed attention: the block scan, fallback and backward loops over warp
 *      shuffles, the pack, attention and RoPE launches, the generators every CUDA capability
 *      instantiates its exports with, and the baseline @c cuda exports.
 *
 *  @sa include/numkong/attention/simt.cuh
 *  @sa include/numkong/attention/rocm.cuh
 */
#ifndef NUMKONG_ATTENTION_CUDA_CUH
#define NUMKONG_ATTENTION_CUDA_CUH

#if NUMKONG_ARCH_CUDA_

#include <float.h> // `FLT_MAX_EXP`

#include "numkong/cuda.cuh"           // `nk_memory_accessible_cuda_`
#include "numkong/attention/simt.cuh" // `nk_attention_backward_arguments_t`
#include "numkong/cast/simt.cuh"      // `nk_bf16_to_f32_simt_`, `nk_e4m3_to_f32_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Schedule

/** Inclusive block-wide prefix sum of one value per thread; the block total lands in @p total. */
NUMKONG_DEVICE nk_u64_t nk_attention_block_scan_cuda_(nk_u64_t value, nk_u64_t *warp_totals, nk_u64_t *total) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
#pragma unroll nk_warp_lanes_log2_cuda_k
    for (unsigned step = 0; step != nk_warp_lanes_log2_cuda_k; ++step) {
        unsigned const offset = 1u << step;
        nk_u64_t const other = nk_shuffle_up_u64_cuda_(value, offset);
        if (lane >= offset) value += other;
    }
    if (lane == 31) warp_totals[warp] = value;
    __syncthreads();
    nk_u64_t before = 0, sum = 0;
    for (unsigned other_warp = 0; other_warp < warps; ++other_warp) {
        nk_u64_t const warp_total = warp_totals[other_warp];
        before += other_warp < warp ? warp_total : 0, sum += warp_total;
    }
    // Every thread reads the totals before a following scan rewrites them.
    __syncthreads();
    *total = sum;
    return value + before;
}

/** Fills @p prefix with the running item counts of the 128 segments from
 *  @c schedule->chunk_first. */
NUMKONG_DEVICE void nk_attention_schedule_chunk_cuda_(nk_attention_schedule_t const *schedule, nk_u64_t *prefix,
                                                      nk_u64_t *warp_totals) {
    nk_u64_t const items = nk_attention_segment_items_simt_(schedule, schedule->chunk_first + threadIdx.x,
                                                            nk_attention_block_rows_k);
    nk_u64_t total;
    nk_u64_t const inclusive = nk_attention_block_scan_cuda_(items, warp_totals, &total);
    prefix[threadIdx.x + 1] = inclusive;
    if (threadIdx.x == 0) prefix[0] = 0;
    __syncthreads();
}

/** Finds work item @p item, returning 0 once the window has no more; every thread of the block
 *  calls it in step. */
NUMKONG_DEVICE int nk_attention_schedule_next_cuda_(nk_attention_schedule_t *schedule, nk_u64_t *prefix,
                                                    nk_u64_t *warp_totals, nk_size_t item, nk_attention_work_t *work) {
    while (item >= schedule->items_before + prefix[nk_attention_threads_k]) {
        if (schedule->chunk_first + nk_attention_threads_k >= schedule->segment_end) return 0;
        schedule->items_before += prefix[nk_attention_threads_k];
        schedule->chunk_first += nk_attention_threads_k;
        __syncthreads();
        nk_attention_schedule_chunk_cuda_(schedule, prefix, warp_totals);
    }
    nk_u64_t const local = item - schedule->items_before;
    unsigned low = 0, high = nk_attention_threads_k;
    while (high - low > 1) {
        unsigned const middle = (low + high) >> 1;
        if (prefix[middle] <= local) low = middle;
        else high = middle;
    }
    nk_attention_segment_work_simt_(schedule, schedule->chunk_first + low, (nk_size_t)(local - prefix[low]),
                                    nk_attention_block_rows_k, work);
    return 1;
}

/** @c nk_attention_schedule_init_simt_, then primes the schedule's first chunk; every thread of the
 *  block calls it in step. */
NUMKONG_DEVICE int nk_attention_schedule_start_cuda_(nk_attention_arguments_t const *arguments,
                                                     nk_attention_schedule_t *schedule, nk_u64_t *prefix,
                                                     nk_u64_t *warp_totals) {
    if (!nk_attention_schedule_init_simt_(arguments, schedule)) return 0;
    nk_attention_schedule_chunk_cuda_(schedule, prefix, warp_totals);
    return 1;
}

#pragma endregion Schedule

#pragma region Tile

/** The dot product of @p query_row and @p key_row of BF16 elements, shared by @p lanes lanes and
 *  returned in each: F32 FMAs. */
NUMKONG_DEVICE nk_f32_t nk_attention_score_bf16_cuda_(unsigned char const *query_row, unsigned char const *key_row,
                                                      nk_size_t depth, unsigned lane, unsigned lanes) {
    nk_f32_t sum = 0;
    for (nk_size_t element = lane; element < depth; element += lanes)
        sum = fmaf(nk_attention_decode_bf16_simt_(query_row, element), nk_attention_decode_bf16_simt_(key_row, element),
                   sum);
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1) sum += nk_shuffle_xor_f32_cuda_(sum, offset);
    return sum;
}

/** The dot product of @p query_row and @p key_row of F16 elements, shared by @p lanes lanes and
 *  returned in each: F32 FMAs. */
NUMKONG_DEVICE nk_f32_t nk_attention_score_f16_cuda_(unsigned char const *query_row, unsigned char const *key_row,
                                                     nk_size_t depth, unsigned lane, unsigned lanes) {
    nk_f32_t sum = 0;
    for (nk_size_t element = lane; element < depth; element += lanes)
        sum = fmaf(nk_attention_decode_f16_simt_(query_row, element), nk_attention_decode_f16_simt_(key_row, element),
                   sum);
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1) sum += nk_shuffle_xor_f32_cuda_(sum, offset);
    return sum;
}

/** The dot product of @p query_row and @p key_row of E4M3 elements, shared by @p lanes lanes and
 *  returned in each: F32 FMAs. */
NUMKONG_DEVICE nk_f32_t nk_attention_score_e4m3_cuda_(unsigned char const *query_row, unsigned char const *key_row,
                                                      nk_size_t depth, unsigned lane, unsigned lanes) {
    nk_f32_t sum = 0;
    for (nk_size_t element = lane; element < depth; element += lanes)
        sum = fmaf(nk_attention_decode_e4m3_simt_(query_row, element), nk_attention_decode_e4m3_simt_(key_row, element),
                   sum);
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1) sum += nk_shuffle_xor_f32_cuda_(sum, offset);
    return sum;
}

/** The dot product of @p query_row and @p key_row of I8 elements, shared by @p lanes lanes and
 *  returned in each: an exact I32 sum like the serial backend's, converted once. */
NUMKONG_DEVICE nk_f32_t nk_attention_score_i8_cuda_(unsigned char const *query_row, unsigned char const *key_row,
                                                    nk_size_t depth, unsigned lane, unsigned lanes) {
    nk_u32_t sum = 0;
    for (nk_size_t element = lane; element < depth; element += lanes)
        sum += (nk_u32_t)((nk_i32_t)(signed char)query_row[element] * (nk_i32_t)(signed char)key_row[element]);
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1) sum += nk_shuffle_xor_u32_cuda_(sum, offset);
    return (nk_f32_t)(nk_i32_t)sum;
}

/** The U8 weight the I8 contract gives a softmax weight in [0, 1]: ⌊255 · w + ½⌋, as F32. */
NUMKONG_DEVICE nk_f32_t nk_attention_quantize_weight_cuda_(nk_f32_t weight) {
    // A round-down add of 2²³ truncates at the full F32 rate, where sm_103 converts at 2 per clock.
    return __fadd_rd(weight * 255.0f + 0.5f, 8388608.0f) - 8388608.0f;
}

/** The whole BF16 baseline kernel, and the tensor-core capabilities' kernel past depth 256: one
 *  warp per row attending to its keys in the serial backend's two sweeps, the largest score first,
 *  then the weighted V rows summed into the output row, so that every depth fits. */
NUMKONG_DEVICE void nk_attention_fallback_bf16_cuda_(nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    unsigned const lanes = nk_warp_lanes_cuda_(), lane = threadIdx.x % lanes, group = threadIdx.x / lanes;
    unsigned const groups = nk_attention_threads_k / lanes;
    nk_size_t const element_bytes = 2, depth = arguments->depth;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k);
    nk_f32_t const scale2 = arguments->scale2;
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        nk_size_t length, plane_bytes;
        unsigned char const *keys_plane = nk_attention_keys_plane_simt_(arguments, &work, row_bytes, &length,
                                                                        &plane_bytes);
        unsigned char const *values_plane = keys_plane + arguments->key_value_head_count * plane_bytes;
        nk_size_t const value_stride = 1;
        for (nk_size_t local = group; local < work.row_count; local += groups) {
            unsigned char const *query_row = nk_attention_query_row_simt_(arguments, &work, local, element_bytes);
            nk_f32_t *output_row = nk_attention_output_row_simt_(arguments, &work, local);
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_simt_(arguments->band, nk_attention_row_position_simt_(&work, local, length),
                                             length, &key_begin, &key_end);
            nk_f32_t row_max = nk_attention_negative_infinity_simt_(), weights_sum = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                unsigned char const *key_row = keys_plane + position * row_bytes;
                row_max = fmaxf(row_max,
                                nk_attention_score_bf16_cuda_(query_row, key_row, depth, lane, lanes) * scale2);
            }
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                nk_f32_t const score = nk_attention_score_bf16_cuda_(query_row, keys_plane + position * row_bytes,
                                                                     depth, lane, lanes);
                nk_f32_t weight = exp2f(score * scale2 - row_max);
                weights_sum += weight;
                unsigned char const *value_row = values_plane + position * row_bytes;
                for (nk_size_t element = lane; element < depth; element += lanes)
                    output_row[element] = fmaf(
                        weight, nk_attention_decode_bf16_simt_(value_row, element * value_stride), output_row[element]);
            }
            nk_f32_t const inverse = weights_sum > 0 ? 1.0f / weights_sum : 0.0f;
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] *= inverse;
            nk_f32_t *const log_sum_exp_slot = nk_attention_log_sum_exp_slot_simt_(arguments, &work, local);
            if (log_sum_exp_slot && lane == 0)
                *log_sum_exp_slot = nk_attention_log_sum_exp_simt_(row_max, weights_sum, 1.0f);
        }
    }
}

/** The whole F16 baseline kernel, and the tensor-core capabilities' kernel past depth 256: one warp
 *  per row attending to its keys in the serial backend's two sweeps, the largest score first, then
 *  the weighted V rows summed into the output row, so that every depth fits. */
NUMKONG_DEVICE void nk_attention_fallback_f16_cuda_(nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    unsigned const lanes = nk_warp_lanes_cuda_(), lane = threadIdx.x % lanes, group = threadIdx.x / lanes;
    unsigned const groups = nk_attention_threads_k / lanes;
    nk_size_t const element_bytes = 2, depth = arguments->depth;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k);
    nk_f32_t const scale2 = arguments->scale2;
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        nk_size_t length, plane_bytes;
        unsigned char const *keys_plane = nk_attention_keys_plane_simt_(arguments, &work, row_bytes, &length,
                                                                        &plane_bytes);
        unsigned char const *values_plane = keys_plane + arguments->key_value_head_count * plane_bytes;
        nk_size_t const value_stride = 1;
        for (nk_size_t local = group; local < work.row_count; local += groups) {
            unsigned char const *query_row = nk_attention_query_row_simt_(arguments, &work, local, element_bytes);
            nk_f32_t *output_row = nk_attention_output_row_simt_(arguments, &work, local);
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_simt_(arguments->band, nk_attention_row_position_simt_(&work, local, length),
                                             length, &key_begin, &key_end);
            nk_f32_t row_max = nk_attention_negative_infinity_simt_(), weights_sum = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                unsigned char const *key_row = keys_plane + position * row_bytes;
                row_max = fmaxf(row_max, nk_attention_score_f16_cuda_(query_row, key_row, depth, lane, lanes) * scale2);
            }
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                nk_f32_t const score = nk_attention_score_f16_cuda_(query_row, keys_plane + position * row_bytes, depth,
                                                                    lane, lanes);
                nk_f32_t weight = exp2f(score * scale2 - row_max);
                weights_sum += weight;
                unsigned char const *value_row = values_plane + position * row_bytes;
                for (nk_size_t element = lane; element < depth; element += lanes)
                    output_row[element] = fmaf(weight, nk_attention_decode_f16_simt_(value_row, element * value_stride),
                                               output_row[element]);
            }
            nk_f32_t const inverse = weights_sum > 0 ? 1.0f / weights_sum : 0.0f;
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] *= inverse;
            nk_f32_t *const log_sum_exp_slot = nk_attention_log_sum_exp_slot_simt_(arguments, &work, local);
            if (log_sum_exp_slot && lane == 0)
                *log_sum_exp_slot = nk_attention_log_sum_exp_simt_(row_max, weights_sum, 1.0f);
        }
    }
}

/** The whole E4M3 baseline kernel, and the tensor-core capabilities' kernel past depth 256: one
 *  warp per row attending to its keys in the serial backend's two sweeps, the largest score first,
 *  then the weighted V rows summed into the output row, so that every depth fits. */
NUMKONG_DEVICE void nk_attention_fallback_e4m3_cuda_(nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    unsigned const lanes = nk_warp_lanes_cuda_(), lane = threadIdx.x % lanes, group = threadIdx.x / lanes;
    unsigned const groups = nk_attention_threads_k / lanes;
    nk_size_t const element_bytes = 1, depth = arguments->depth;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k);
    nk_f32_t const scale2 = arguments->scale2;
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        nk_size_t length, plane_bytes;
        unsigned char const *keys_plane = nk_attention_keys_plane_simt_(arguments, &work, row_bytes, &length,
                                                                        &plane_bytes);
        unsigned char const *values_plane = keys_plane + arguments->key_value_head_count * plane_bytes;
        nk_size_t const value_stride = plane_bytes / row_bytes;
        for (nk_size_t local = group; local < work.row_count; local += groups) {
            unsigned char const *query_row = nk_attention_query_row_simt_(arguments, &work, local, element_bytes);
            nk_f32_t *output_row = nk_attention_output_row_simt_(arguments, &work, local);
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_simt_(arguments->band, nk_attention_row_position_simt_(&work, local, length),
                                             length, &key_begin, &key_end);
            nk_f32_t row_max = nk_attention_negative_infinity_simt_(), weights_sum = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                unsigned char const *key_row = keys_plane + position * row_bytes;
                row_max = fmaxf(row_max,
                                nk_attention_score_e4m3_cuda_(query_row, key_row, depth, lane, lanes) * scale2);
            }
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                nk_f32_t const score = nk_attention_score_e4m3_cuda_(query_row, keys_plane + position * row_bytes,
                                                                     depth, lane, lanes);
                nk_f32_t weight = exp2f(score * scale2 - row_max);
                weights_sum += weight;
                // 1-byte V is transposed, a depth row of positions per element.
                unsigned char const *value_row = values_plane + nk_attention_slot_simt_(position);
                for (nk_size_t element = lane; element < depth; element += lanes)
                    output_row[element] = fmaf(
                        weight, nk_attention_decode_e4m3_simt_(value_row, element * value_stride), output_row[element]);
            }
            nk_f32_t const inverse = weights_sum > 0 ? 1.0f / weights_sum : 0.0f;
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] *= inverse;
            nk_f32_t *const log_sum_exp_slot = nk_attention_log_sum_exp_slot_simt_(arguments, &work, local);
            if (log_sum_exp_slot && lane == 0)
                *log_sum_exp_slot = nk_attention_log_sum_exp_simt_(row_max, weights_sum, 1.0f);
        }
    }
}

/** The whole I8 baseline kernel, and the tensor-core capabilities' kernel past depth 256: one warp
 *  per row attending to its keys in the serial backend's two sweeps, the largest score first, then
 *  the weighted V rows summed into the output row, so that every depth fits. */
NUMKONG_DEVICE void nk_attention_fallback_i8_cuda_(nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    unsigned const lanes = nk_warp_lanes_cuda_(), lane = threadIdx.x % lanes, group = threadIdx.x / lanes;
    unsigned const groups = nk_attention_threads_k / lanes;
    nk_size_t const element_bytes = 1, depth = arguments->depth;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k);
    nk_f32_t const scale2 = arguments->scale2;
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        nk_size_t length, plane_bytes;
        unsigned char const *keys_plane = nk_attention_keys_plane_simt_(arguments, &work, row_bytes, &length,
                                                                        &plane_bytes);
        unsigned char const *values_plane = keys_plane + arguments->key_value_head_count * plane_bytes;
        nk_size_t const value_stride = plane_bytes / row_bytes;
        for (nk_size_t local = group; local < work.row_count; local += groups) {
            unsigned char const *query_row = nk_attention_query_row_simt_(arguments, &work, local, element_bytes);
            nk_f32_t *output_row = nk_attention_output_row_simt_(arguments, &work, local);
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_simt_(arguments->band, nk_attention_row_position_simt_(&work, local, length),
                                             length, &key_begin, &key_end);
            nk_f32_t row_max = nk_attention_negative_infinity_simt_(), weights_sum = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                unsigned char const *key_row = keys_plane + position * row_bytes;
                row_max = fmaxf(row_max, nk_attention_score_i8_cuda_(query_row, key_row, depth, lane, lanes) * scale2);
            }
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                nk_f32_t const score = nk_attention_score_i8_cuda_(query_row, keys_plane + position * row_bytes, depth,
                                                                   lane, lanes);
                nk_f32_t weight = exp2f(score * scale2 - row_max);
                weight = nk_attention_quantize_weight_cuda_(weight);
                weights_sum += weight;
                // 1-byte V is transposed, a depth row of positions per element.
                unsigned char const *value_row = values_plane + nk_attention_slot_simt_(position);
                for (nk_size_t element = lane; element < depth; element += lanes)
                    output_row[element] = fmaf(weight, nk_attention_decode_i8_simt_(value_row, element * value_stride),
                                               output_row[element]);
            }
            nk_f32_t const inverse = weights_sum > 0 ? 1.0f / weights_sum : 0.0f;
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] *= inverse;
            nk_f32_t *const log_sum_exp_slot = nk_attention_log_sum_exp_slot_simt_(arguments, &work, local);
            if (log_sum_exp_slot && lane == 0)
                *log_sum_exp_slot = nk_attention_log_sum_exp_simt_(row_max, weights_sum, 255.0f);
        }
    }
}

/** The dot product of NVFP4 @p query_row and @p key_row, each its E2M1 codes then its blocks'
 *  UE4M3 scales, shared by @p lanes lanes and returned in each: F32 FMAs of exact products. */
NUMKONG_DEVICE nk_f32_t nk_attention_score_nvfp4_cuda_(nk_byte_t const *query_row, nk_byte_t const *query_scales,
                                                       nk_byte_t const *key_row, nk_size_t depth, unsigned lane,
                                                       unsigned lanes) {
    nk_f32_t sum = 0;
    for (nk_size_t element = lane; element < depth; element += lanes)
        sum = fmaf(nk_attention_decode_nvfp4_simt_(query_row, query_scales, element),
                   nk_attention_decode_nvfp4_simt_(key_row, key_row + depth / 2, element), sum);
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1) sum += nk_shuffle_xor_f32_cuda_(sum, offset);
    return sum;
}

/** The whole NVFP4 kernel of every CUDA capability: one warp per row attending to its keys in the
 *  serial backend's two sweeps, the largest score first, then the weighted V elements summed into
 *  the output row, every element decoded exactly to F32. The query and key tensor scales enter the
 *  scores as an F32 mantissa product and 3 powers of two, and the value tensor scale multiplies
 *  each output once the partition divides it. */
NUMKONG_DEVICE void nk_attention_fallback_nvfp4_cuda_(nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    unsigned const lanes = nk_warp_lanes_cuda_(), lane = threadIdx.x % lanes, group = threadIdx.x / lanes;
    unsigned const groups = nk_attention_threads_k / lanes;
    nk_size_t const depth = arguments->depth, row_bytes = nk_attention_row_bytes_simt_(nk_nvfp4_k, depth);
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)arguments->packed;
    nk_f32_t const query_tensor_scale = arguments->query_tensor_scale ? *arguments->query_tensor_scale : 1.0f;
    nk_i32_t query_exponent, key_exponent;
    nk_f32_t const query_mantissa = nk_f32_split_simt_(query_tensor_scale, &query_exponent);
    nk_f32_t const scale2 = arguments->scale2 * query_mantissa *
                            nk_f32_split_simt_(header->key_tensor_scale, &key_exponent);
    nk_f32_t score_powers[3];
    nk_f32_split_powers_simt_(query_exponent + key_exponent, score_powers);
    nk_f32_t const value_tensor_scale = header->value_tensor_scale;
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        nk_size_t length, plane_bytes;
        nk_byte_t const *keys_plane = nk_attention_keys_plane_simt_(arguments, &work, row_bytes, &length, &plane_bytes);
        nk_byte_t const *values_plane = keys_plane + arguments->key_value_head_count * plane_bytes;
        nk_size_t const positions_padded = plane_bytes / row_bytes;
        for (nk_size_t local = group; local < work.row_count; local += groups) {
            nk_size_t const row = work.row_first + local;
            nk_size_t const token = work.query_first + row / work.heads_selected;
            nk_size_t const head = work.head_first + row % work.heads_selected;
            nk_byte_t const *query_row = arguments->queries + token * arguments->query_stride + head * depth / 2;
            nk_byte_t const *query_scales = arguments->query_scales + token * arguments->query_scales_stride +
                                            head * depth / 16;
            nk_f32_t *output_row = nk_attention_output_row_simt_(arguments, &work, local);
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_simt_(arguments->band, nk_attention_row_position_simt_(&work, local, length),
                                             length, &key_begin, &key_end);
            nk_f32_t row_max = nk_attention_negative_infinity_simt_(), weights_sum = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                nk_f32_t const score = nk_attention_score_nvfp4_cuda_(
                    query_row, query_scales, keys_plane + position * row_bytes, depth, lane, lanes);
                row_max = fmaxf(row_max, nk_f32_scale_powers_simt_(score * scale2, score_powers));
            }
            for (nk_size_t element = lane; element < depth; element += lanes) output_row[element] = 0;
            for (nk_size_t position = key_begin; position < key_end; ++position) {
                nk_f32_t const score = nk_attention_score_nvfp4_cuda_(
                    query_row, query_scales, keys_plane + position * row_bytes, depth, lane, lanes);
                nk_f32_t const weight = exp2f(nk_f32_scale_powers_simt_(score * scale2, score_powers) - row_max);
                weights_sum += weight;
                nk_attention_add_values_nvfp4_simt_(output_row, weight, values_plane, positions_padded, depth, position,
                                                    lane, lanes);
            }
            // The partition divides first, so a tensor scale near F32's smallest keeps its outputs
            nk_f32_t const inverse = weights_sum > 0 ? 1.0f / weights_sum : 0.0f;
            for (nk_size_t element = lane; element < depth; element += lanes)
                output_row[element] = output_row[element] * inverse * value_tensor_scale;
            nk_f32_t *const log_sum_exp_slot = nk_attention_log_sum_exp_slot_simt_(arguments, &work, local);
            if (log_sum_exp_slot && lane == 0)
                *log_sum_exp_slot = nk_attention_log_sum_exp_simt_(row_max, weights_sum, 1.0f);
        }
    }
}

#pragma endregion Tile

#pragma region Backward

/** Finds work item @p item past the cursor at @p segment_first, @p items_before items in, moving it
 *  to the item's segment, 32 segments at a time with every lane of the calling warp. Each task
 *  splits into items of @p rows keys, or of @p rows folded query rows unless @p keys. Writes the
 *  item's @p task and its @p task_item, returning 0 once the window has no more, which items asked
 *  for in increasing order reach only at the end. */
NUMKONG_DEVICE int nk_attention_backward_next_cuda_(nk_attention_backward_arguments_t const *arguments, int keys,
                                                    nk_size_t rows, nk_size_t *segment_first, nk_size_t *items_before,
                                                    nk_size_t item, nk_size_t *task, nk_size_t *task_item) {
    unsigned const lane = threadIdx.x & 31;
    nk_size_t const heads = arguments->key_value_head_count, group = arguments->head_count / heads;
    nk_size_t const segments = ((nk_attention_packed_header_t const *)arguments->packed)->segments;
    nk_u32_t const *lengths = nk_attention_packed_key_lengths_(arguments->packed, segments);
    nk_size_t const tasks_end = nk_attention_backward_task_end_simt_(arguments);
    nk_size_t const segment_end = nk_size_divide_round_up_(tasks_end, heads);
    while (*segment_first < segment_end) {
        nk_size_t const segment = *segment_first + lane, segment_task = segment * heads;
        nk_u64_t const tasks_begin = arguments->tasks_begin > segment_task ? arguments->tasks_begin : segment_task;
        nk_u64_t const task_stop = tasks_end < segment_task + heads ? tasks_end : segment_task + heads;
        nk_u64_t task_items = 0, items = 0;
        if (tasks_begin < task_stop) {
            nk_size_t const count = keys ? lengths[segment]
                                         : group * (arguments->query_offsets[segment + 1] -
                                                    arguments->query_offsets[segment]);
            task_items = nk_size_divide_round_up_(count, rows);
            items = (task_stop - tasks_begin) * task_items;
        }
        nk_u64_t inclusive = items;
#pragma unroll nk_warp_lanes_log2_cuda_k
        for (unsigned step = 0; step != nk_warp_lanes_log2_cuda_k; ++step) {
            unsigned const offset = 1u << step;
            nk_u64_t const other = nk_shuffle_up_u64_cuda_(inclusive, offset);
            if (lane >= offset) inclusive += other;
        }
        nk_u64_t const total = __shfl_sync(0xFFFFFFFFu, inclusive, 31);
        if (item < *items_before + total) {
            unsigned const found = __ffs(__ballot_sync(0xFFFFFFFFu, *items_before + inclusive > item)) - 1;
            *items_before += __shfl_sync(0xFFFFFFFFu, inclusive - items, found);
            *segment_first += found;
            nk_size_t const local = item - *items_before;
            nk_size_t const found_items = __shfl_sync(0xFFFFFFFFu, task_items, found);
            *task = __shfl_sync(0xFFFFFFFFu, tasks_begin, found) + local / found_items;
            *task_item = local % found_items;
            return 1;
        }
        *items_before += total, *segment_first += 32;
    }
    return 0;
}

/** dS of one query row against one key whose dP or D overflowed, as the CPU tiers rebuild it:
 *  where dO, V and O are finite, dO · (V − O) again as mantissa products under their largest
 *  exponent, then P and the scale joining as mantissas and exponents; where any of them is not
 *  finite, the IEEE @p score_gradient. */
NUMKONG_DEVICE nk_f32_t nk_attention_backward_recenter_cuda_(nk_attention_backward_arguments_t const *arguments,
                                                             nk_size_t token, nk_size_t head,
                                                             nk_byte_t const *value_row, nk_f32_t score_gradient,
                                                             nk_f32_t weight, unsigned lane, unsigned lanes) {
    nk_size_t const depth = arguments->depth, row_offset = token * arguments->output_stride;
    nk_f32_t const *output_row = (nk_f32_t const *)nk_advance_bytes_const_(arguments->output, row_offset) +
                                 head * depth;
    nk_f32_t const *output_gradient_row =
        (nk_f32_t const *)nk_advance_bytes_const_(arguments->output_gradient, row_offset) + head * depth;
    // Exponents and the non-finite flag travel as F32, exact for these small integers
    nk_f32_t largest = -(1 << 30), special = 0;
    for (nk_size_t element = lane; element < depth; element += lanes) {
        nk_f32_t const gradient = output_gradient_row[element];
        nk_f32_t const difference = 0.5f * nk_attention_decode_bf16_simt_(value_row, element) -
                                    0.5f * output_row[element];
        if (!isfinite(gradient) || !isfinite(difference)) special = 1;
        if (gradient == 0 || difference == 0) continue;
        int gradient_exponent, difference_exponent;
        frexpf(gradient, &gradient_exponent), frexpf(difference, &difference_exponent);
        largest = fmaxf(largest, (nk_f32_t)(gradient_exponent + difference_exponent + 1));
    }
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1)
        largest = fmaxf(largest, nk_shuffle_xor_f32_cuda_(largest, offset)),
        special = fmaxf(special, nk_shuffle_xor_f32_cuda_(special, offset));
    // GPUs flush subnormals, so the largest term sums at half the exponent range rather than 1
    int const base = (int)largest - FLT_MAX_EXP / 2;
    if (special != 0 || !isfinite(weight) || !isfinite(arguments->scale)) return score_gradient;
    nk_f32_t centered = 0, compensation = 0;
    for (nk_size_t element = lane; element < depth; element += lanes) {
        nk_f32_t const gradient = output_gradient_row[element];
        nk_f32_t const difference = 0.5f * nk_attention_decode_bf16_simt_(value_row, element) -
                                    0.5f * output_row[element];
        if (gradient == 0 || difference == 0) continue;
        int gradient_exponent, difference_exponent;
        nk_f32_t const gradient_mantissa = frexpf(gradient, &gradient_exponent);
        nk_f32_t const difference_mantissa = frexpf(difference, &difference_exponent);
        nk_f32_t const term = ldexpf(gradient_mantissa * difference_mantissa,
                                     gradient_exponent + difference_exponent + 1 - base);
        nk_f32_t const running = centered + term, recovered = running - centered;
        compensation += (centered - (running - recovered)) + (term - recovered);
        centered = running;
    }
    // Lanes join by TwoSum too, so a residual outlives cancelling lanes and every lane agrees
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1) {
        nk_f32_t const other = nk_shuffle_xor_f32_cuda_(centered, offset), running = centered + other,
                       recovered = running - centered;
        compensation = (compensation + nk_shuffle_xor_f32_cuda_(compensation, offset)) +
                       ((centered - (running - recovered)) + (other - recovered));
        centered = running;
    }
    centered += compensation;
    if (centered == 0 || weight == 0 || arguments->scale == 0) return centered * weight * arguments->scale;
    int centered_exponent, weight_exponent, scale_exponent;
    nk_f32_t const centered_mantissa = frexpf(centered, &centered_exponent);
    nk_f32_t const weight_mantissa = frexpf(weight, &weight_exponent);
    nk_f32_t const scale_mantissa = frexpf(arguments->scale, &scale_exponent);
    return ldexpf(centered_mantissa * weight_mantissa * scale_mantissa,
                  centered_exponent + base + weight_exponent + scale_exponent);
}

/** Accumulates the gradients of one query row, of @p head at @p row of the task, against one key at
 *  @p position: dV += P · dO and dK += dS · Q, or with @p query_gradient non-null, dQ += dS · K,
 *  where P = 2^(score₂ − lse₂) and dS = P · (dO · V − D) · scale, D being the row's @p row_dot. */
NUMKONG_DEVICE void nk_attention_backward_pair_bf16_cuda_(nk_attention_backward_arguments_t const *arguments,
                                                          nk_attention_backward_task_t const *task, nk_size_t row_bytes,
                                                          nk_size_t head, nk_size_t row, nk_size_t position,
                                                          nk_f32_t row_dot, nk_f32_t *key_gradient,
                                                          nk_f32_t *value_gradient, nk_f32_t *query_gradient,
                                                          unsigned lane, unsigned lanes) {
    nk_size_t const depth = arguments->depth, element_bytes = 2;
    nk_size_t const token = arguments->query_offsets[task->segment] + row;
    unsigned char const *query_row = arguments->queries + token * arguments->query_stride +
                                     head * depth * element_bytes;
    nk_f32_t const *output_gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(arguments->output_gradient,
                                                                                    token * arguments->output_stride) +
                                          head * depth;
    unsigned char const *key_row = task->keys_plane + position * row_bytes;
    nk_f32_t const score = nk_attention_score_bf16_cuda_(query_row, key_row, depth, lane, lanes);
    nk_f32_t const log_sum_exp2 = arguments->log_sum_exp[token * arguments->head_count + head] * NUMKONG_F32_LOG2E_;
    nk_f32_t const weight = exp2f(score * arguments->scale2 - log_sum_exp2);
    unsigned char const *value_row = task->values_plane + position * row_bytes;
    nk_f32_t weight_gradient = 0;
    for (nk_size_t element = lane; element < depth; element += lanes)
        weight_gradient = fmaf(output_gradient_row[element], nk_attention_decode_bf16_simt_(value_row, element),
                               weight_gradient);
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1)
        weight_gradient += nk_shuffle_xor_f32_cuda_(weight_gradient, offset);
    nk_f32_t score_gradient = weight * (weight_gradient - row_dot) * arguments->scale;
    // dP and D of finite operands can each overflow F32 while dO · (V − O) stays finite
    if (!isfinite(score_gradient))
        score_gradient = nk_attention_backward_recenter_cuda_(arguments, token, head, value_row, score_gradient, weight,
                                                              lane, lanes);
    if (query_gradient) {
        for (nk_size_t element = lane; element < depth; element += lanes)
            query_gradient[element] = fmaf(score_gradient, nk_attention_decode_bf16_simt_(key_row, element),
                                           query_gradient[element]);
        return;
    }
    for (nk_size_t element = lane; element < depth; element += lanes) {
        value_gradient[element] = fmaf(weight, output_gradient_row[element], value_gradient[element]);
        key_gradient[element] = fmaf(score_gradient, nk_attention_decode_bf16_simt_(query_row, element),
                                     key_gradient[element]);
    }
}

/** The row's D = dO · O, for @p head at @p row of the task. */
NUMKONG_DEVICE nk_f32_t nk_attention_backward_row_dot_cuda_(nk_attention_backward_arguments_t const *arguments,
                                                            nk_attention_backward_task_t const *task, nk_size_t head,
                                                            nk_size_t row, unsigned lane, unsigned lanes) {
    nk_size_t const token = arguments->query_offsets[task->segment] + row, depth = arguments->depth;
    nk_size_t const row_offset = token * arguments->output_stride;
    nk_f32_t const *output_row = (nk_f32_t const *)nk_advance_bytes_const_(arguments->output, row_offset) +
                                 head * depth;
    nk_f32_t const *output_gradient_row =
        (nk_f32_t const *)nk_advance_bytes_const_(arguments->output_gradient, row_offset) + head * depth;
    nk_f32_t sum = 0;
    for (nk_size_t element = lane; element < depth; element += lanes)
        sum = fmaf(output_gradient_row[element], output_row[element], sum);
    for (unsigned offset = lanes / 2; offset != 0; offset >>= 1) sum += nk_shuffle_xor_f32_cuda_(sum, offset);
    return sum;
}

/** The key and value gradients of the key at @p position of @p task, a warp of @p lanes summing
 *  over the query heads sharing the key-value head and the rows of each whose band shows the key,
 *  in order, straight into its gradient rows. */
NUMKONG_DEVICE void nk_attention_backward_key_bf16_cuda_(nk_attention_backward_arguments_t const *arguments,
                                                         nk_attention_backward_task_t const *task, nk_size_t row_bytes,
                                                         nk_size_t position, unsigned lane, unsigned lanes) {
    nk_size_t const depth = arguments->depth, group = arguments->head_count / arguments->key_value_head_count;
    nk_size_t const gradient_floats = arguments->key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first = (task->key_first + position) * gradient_floats + task->key_value_head * depth;
    nk_f32_t *key_gradient = arguments->key_gradient + first, *value_gradient = arguments->value_gradient + first;
    for (nk_size_t element = lane; element < depth; element += lanes)
        key_gradient[element] = 0, value_gradient[element] = 0;
    for (nk_size_t head = task->key_value_head * group; head < (task->key_value_head + 1) * group; ++head)
        for (nk_size_t row = 0; row < task->rows; ++row) {
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_simt_(arguments->band, task->first_band_row + (nk_i64_t)row, task->length,
                                             &key_begin, &key_end);
            if (position < key_begin || position >= key_end) continue;
            nk_f32_t const row_dot = nk_attention_backward_row_dot_cuda_(arguments, task, head, row, lane, lanes);
            nk_attention_backward_pair_bf16_cuda_(arguments, task, row_bytes, head, row, position, row_dot,
                                                  key_gradient, value_gradient, NUMKONG_NULL, lane, lanes);
        }
}

/** The query gradient of @p head at @p row of @p task, a warp of @p lanes summing over the keys
 *  the row's band shows, in order, straight into its gradient row. */
NUMKONG_DEVICE void nk_attention_backward_query_bf16_cuda_(nk_attention_backward_arguments_t const *arguments,
                                                           nk_attention_backward_task_t const *task,
                                                           nk_size_t row_bytes, nk_size_t head, nk_size_t row,
                                                           unsigned lane, unsigned lanes) {
    nk_size_t const depth = arguments->depth, token = arguments->query_offsets[task->segment] + row;
    nk_f32_t *query_gradient = (nk_f32_t *)nk_advance_bytes_(arguments->query_gradient,
                                                             token * arguments->query_gradient_stride) +
                               head * depth;
    for (nk_size_t element = lane; element < depth; element += lanes) query_gradient[element] = 0;
    nk_size_t key_begin, key_end;
    nk_diagonal_band_row_range_simt_(arguments->band, task->first_band_row + (nk_i64_t)row, task->length, &key_begin,
                                     &key_end);
    if (key_begin == key_end) return;
    nk_f32_t const row_dot = nk_attention_backward_row_dot_cuda_(arguments, task, head, row, lane, lanes);
    for (nk_size_t position = key_begin; position < key_end; ++position)
        nk_attention_backward_pair_bf16_cuda_(arguments, task, row_bytes, head, row, position, row_dot, NUMKONG_NULL,
                                              NUMKONG_NULL, query_gradient, lane, lanes);
}

/** The key and value gradients of every task of the window, a warp per key, summed over the query
 *  heads sharing the key-value head and their rows in order, straight into the gradient rows. */
NUMKONG_DEVICE void nk_attention_backward_keys_bf16_cuda_(nk_attention_backward_arguments_t const *arguments) {
    unsigned const lanes = nk_warp_lanes_cuda_(), lane = threadIdx.x % lanes, warps = blockDim.x / lanes;
    nk_size_t const depth = arguments->depth, element_bytes = 2;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k);
    nk_size_t const tasks_end = nk_attention_backward_task_end_simt_(arguments);
    for (nk_size_t task_index = arguments->tasks_begin + blockIdx.x; task_index < tasks_end; task_index += gridDim.x) {
        nk_attention_backward_task_t const task = nk_attention_backward_task_simt_(arguments, task_index, row_bytes);
        for (nk_size_t position = threadIdx.x / lanes; position < task.length; position += warps)
            nk_attention_backward_key_bf16_cuda_(arguments, &task, row_bytes, position, lane, lanes);
    }
}

/** The query gradients of every task of the window, a warp per query row of every head of the
 *  group, summed over the row's keys in order straight into the gradient rows. */
NUMKONG_DEVICE void nk_attention_backward_queries_bf16_cuda_(nk_attention_backward_arguments_t const *arguments) {
    unsigned const lanes = nk_warp_lanes_cuda_(), lane = threadIdx.x % lanes, warps = blockDim.x / lanes;
    nk_size_t const depth = arguments->depth, element_bytes = 2;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k);
    nk_size_t const group = arguments->head_count / arguments->key_value_head_count;
    nk_size_t const tasks_end = nk_attention_backward_task_end_simt_(arguments);
    for (nk_size_t task_index = arguments->tasks_begin + blockIdx.x; task_index < tasks_end; task_index += gridDim.x) {
        nk_attention_backward_task_t const task = nk_attention_backward_task_simt_(arguments, task_index, row_bytes);
        for (nk_size_t local = threadIdx.x / lanes; local < group * task.rows; local += warps)
            nk_attention_backward_query_bf16_cuda_(arguments, &task, row_bytes,
                                                   task.key_value_head * group + local / task.rows, local % task.rows,
                                                   lane, lanes);
    }
}

#pragma endregion Backward

#pragma region Launchers

/** Whether the device of @p stream reaches the @p query_token_count rows of @p queries, each of
 *  @p query_bytes of codes and @p query_blocks block scales, the F32 rows of @p output and any
 *  @p log_sum_exp, and the first query offset and pack byte, as only the pack's device header
 *  knows the segment count and the pack's extent. */
NUMKONG_INLINE nk_status_t nk_attention_accessible_cuda_(nk_size_t head_count, nk_size_t depth,
                                                         nk_u32_t const *query_offsets, nk_size_t query_token_count,
                                                         nk_cross_operand_t const *queries, nk_size_t query_stride,
                                                         nk_size_t query_bytes, nk_size_t query_blocks,
                                                         void const *key_value_packed, void const *output,
                                                         nk_size_t output_stride, void const *log_sum_exp,
                                                         nk_stream_t stream) {
    if (!query_token_count) return nk_success_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    nk_size_t const row_values = head_count * depth, last_row = query_token_count - 1;
    int const reached =
        nk_memory_accessible_cuda_(queries->elements, last_row * query_stride + query_bytes) &&
        nk_memory_accessible_cuda_(queries->scales,
                                   query_blocks ? last_row * queries->scales_stride + query_blocks : 0) &&
        nk_memory_accessible_cuda_(queries->tensor_scale, queries->tensor_scale ? sizeof(nk_f32_t) : 0) &&
        nk_memory_accessible_cuda_(output, last_row * output_stride + row_values * sizeof(nk_f32_t)) &&
        nk_memory_accessible_cuda_(log_sum_exp, log_sum_exp ? query_token_count * head_count * sizeof(nk_f32_t) : 0) &&
        nk_memory_accessible_cuda_(query_offsets, sizeof(nk_u32_t)) && nk_memory_accessible_cuda_(key_value_packed, 1);
    nk_device_leave_cuda_(caller);
    return reached ? nk_success_k : nk_device_memory_mismatch_k;
}

/** Whether the device of @p stream reaches every operand of a backward pass, as
 *  @ref nk_attention_accessible_cuda_ reads them, plus the gradients of the queries and the output,
 *  the first key and value gradient, and the workspace. */
NUMKONG_INLINE nk_status_t nk_attention_backward_accessible_cuda_(nk_attention_backward_arguments_t const *arguments,
                                                                  nk_size_t element_bytes, void const *workspace,
                                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!arguments->query_token_count) return nk_success_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    nk_size_t const row_values = arguments->head_count * arguments->depth;
    nk_size_t const last_row = arguments->query_token_count - 1;
    nk_size_t const output_bytes = last_row * arguments->output_stride + row_values * sizeof(nk_f32_t);
    int const reached =
        nk_memory_accessible_cuda_(arguments->queries,
                                   last_row * arguments->query_stride + row_values * element_bytes) &&
        nk_memory_accessible_cuda_(arguments->output, output_bytes) &&
        nk_memory_accessible_cuda_(arguments->output_gradient, output_bytes) &&
        nk_memory_accessible_cuda_(arguments->log_sum_exp,
                                   arguments->query_token_count * arguments->head_count * sizeof(nk_f32_t)) &&
        nk_memory_accessible_cuda_(arguments->query_gradient,
                                   last_row * arguments->query_gradient_stride + row_values * sizeof(nk_f32_t)) &&
        nk_memory_accessible_cuda_(arguments->key_gradient, sizeof(nk_f32_t)) &&
        nk_memory_accessible_cuda_(arguments->value_gradient, sizeof(nk_f32_t)) &&
        nk_memory_accessible_cuda_(arguments->query_offsets, sizeof(nk_u32_t)) &&
        nk_memory_accessible_cuda_(arguments->packed, 1) && nk_memory_accessible_cuda_(workspace, workspace_bytes);
    nk_device_leave_cuda_(caller);
    return reached ? nk_success_k : nk_device_memory_mismatch_k;
}

/** Validates the contract and launches @p kernel with as many blocks as stay resident. */
NUMKONG_INLINE nk_status_t nk_attention_launch_cuda_(
    void const *kernel, nk_cross_operand_t const *queries, void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before,
    nk_size_t keys_after, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (((nk_size_t)packed & 15) || (((nk_size_t)output | output_stride) & 3)) return nk_misaligned_k;
    if (key_value_head_count == 0 || head_count % key_value_head_count != 0) return nk_unexpected_dimensions_k;
    if (tasks_begin >= tasks_end || depth == 0) return nk_success_k;
    nk_attention_arguments_t arguments = nk_attention_arguments_init_simt_(
        queries->elements, packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets,
        query_token_count, query_stride, output_stride, scale, 1, 1, keys_before, keys_after, tasks_begin, tasks_end);
    arguments.query_scales = queries->scales, arguments.query_scales_stride = queries->scales_stride;
    arguments.query_tensor_scale = queries->tensor_scale;
    return nk_launch_resident_cuda_(kernel, nk_attention_threads_k, 0, NUMKONG_SIZE_MAX, &arguments, stream);
}

/** The contract of every backward launch: 16-byte packs, 4-byte outputs and strides, and K/V
 *  heads that divide the query heads. */
NUMKONG_INLINE nk_status_t nk_attention_backward_validate_cuda_(nk_attention_backward_arguments_t const *arguments) {
    if (((nk_size_t)arguments->packed & 15) ||
        (((nk_size_t)arguments->output | (nk_size_t)arguments->output_gradient | (nk_size_t)arguments->query_gradient |
          (nk_size_t)arguments->key_gradient | (nk_size_t)arguments->value_gradient | arguments->output_stride |
          arguments->query_gradient_stride | arguments->key_value_gradient_stride) &
         3))
        return nk_misaligned_k;
    if (arguments->key_value_head_count == 0 || arguments->head_count % arguments->key_value_head_count != 0)
        return nk_unexpected_dimensions_k;
    return nk_success_k;
}

/**
 *  @brief Validates the contract and launches the kernels of a backward pass.
 *
 *  Runs @p prepare_kernel unless it is null, then @p keys_kernel for the key-value gradients and
 *  @p queries_kernel for the query ones, each launched with as many blocks as stay resident, though
 *  never more than @p blocks_wanted.
 *
 *  @sa nk_launch_resident_cuda_ for @p shared_bytes.
 */
NUMKONG_INLINE nk_status_t nk_attention_backward_launch_kernels_cuda_(
    void const *prepare_kernel, void const *keys_kernel, void const *queries_kernel, unsigned threads,
    nk_size_t shared_bytes, nk_size_t blocks_wanted, nk_attention_backward_arguments_t arguments, nk_stream_t stream) {
    nk_status_t status = nk_attention_backward_validate_cuda_(&arguments);
    if (status != nk_success_k) return status;
    if (arguments.tasks_begin >= arguments.tasks_end || arguments.depth == 0) return nk_success_k;
    if (prepare_kernel)
        status = nk_launch_resident_cuda_(prepare_kernel, nk_attention_threads_k, 0, NUMKONG_SIZE_MAX, &arguments,
                                          stream);
    if (status == nk_success_k)
        status = nk_launch_resident_cuda_(keys_kernel, threads, shared_bytes, blocks_wanted, &arguments, stream);
    if (status == nk_success_k)
        status = nk_launch_resident_cuda_(queries_kernel, threads, shared_bytes, blocks_wanted, &arguments, stream);
    return status;
}

/** The two-pass backward needs no workspace. */
NUMKONG_INLINE nk_size_t nk_attention_backward_workspace_size_cuda_(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count);
    return 0;
}

/** Launches the backward kernels, keys and values first, at most a block per task. */
NUMKONG_INLINE nk_status_t nk_attention_backward_launch_cuda_(void const *keys_kernel, void const *queries_kernel,
                                                              nk_attention_backward_arguments_t arguments,
                                                              void *workspace, nk_size_t workspace_bytes,
                                                              nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_attention_backward_launch_kernels_cuda_(NUMKONG_NULL, keys_kernel, queries_kernel, nk_attention_threads_k,
                                                      0, arguments.tasks_end - arguments.tasks_begin, arguments,
                                                      stream);
}

/** Validates the contract and launches @p kernel with a warp per head of every row, at most 2²⁰
 *  blocks of them. */
NUMKONG_INLINE nk_status_t nk_attention_rope_launch_cuda_(void const *kernel, nk_size_t value_bytes, void const *x,
                                                          nk_f32_t const *cos, nk_f32_t const *sin, void *y,
                                                          nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                          nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream) {
    if (depth % 2) return nk_unexpected_dimensions_k;
    if ((((nk_size_t)x) | x_stride | ((nk_size_t)y) | y_stride) & (value_bytes - 1) ||
        (((nk_size_t)cos) | ((nk_size_t)sin)) & 3)
        return nk_misaligned_k;
    nk_attention_rope_arguments_t arguments;
    arguments.x = (unsigned char const *)x, arguments.cos = cos, arguments.sin = sin, arguments.y = (unsigned char *)y;
    arguments.head_count = head_count, arguments.half_depth = depth / 2, arguments.heads = rows * head_count;
    arguments.x_stride = x_stride, arguments.y_stride = y_stride;
    if (arguments.heads == 0 || depth == 0) return nk_success_k;
    nk_size_t const row_bytes = head_count * depth * value_bytes, last_row = rows - 1;
    nk_size_t const angles_bytes = rows * arguments.half_depth * sizeof(nk_f32_t);
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    int const reached = nk_memory_accessible_cuda_(x, last_row * x_stride + row_bytes) &&
                        nk_memory_accessible_cuda_(y, last_row * y_stride + row_bytes) &&
                        nk_memory_accessible_cuda_(cos, angles_bytes) && nk_memory_accessible_cuda_(sin, angles_bytes);
    nk_device_leave_cuda_(caller);
    if (!reached) return nk_device_memory_mismatch_k;
    nk_size_t const blocks = nk_size_divide_round_up_(arguments.heads, nk_attention_threads_k / 32),
                    blocks_limit = (nk_size_t)1 << 20;
    void *launch_arguments[1];
    launch_arguments[0] = &arguments;
    return nk_launch_cuda_(kernel, blocks < blocks_limit ? blocks : blocks_limit, nk_attention_threads_k,
                           launch_arguments, 0, stream);
}

#pragma endregion Launchers

#pragma region Attention Macros

/** Generates a shape accessor that copies a device pack's header back, checks its capability and
 *  reports its flags, and locates the slots and key counts in device memory. */
#define nk_define_attention_packed_shape_cuda_(input_type_name, isa_suffix)                                   \
    NUMKONG_API nk_status_t nk_attention_packed_shape_##input_type_name##_##isa_suffix(                       \
        void const *key_value_packed, nk_size_t *key_value_head_count, nk_size_t *depth, nk_size_t *segments, \
        nk_u32_t const **key_offsets, nk_u32_t const **key_lengths, nk_stream_t stream) {                     \
        nk_attention_packed_header_t header;                                                                  \
        nk_status_t const status = nk_read_cuda_(&header, key_value_packed, sizeof(header), stream);          \
        if (status != nk_success_k) return status;                                                            \
        if (header.capability != nk_cap_##isa_suffix##_k) return nk_pack_mismatch_k;                          \
        return nk_attention_packed_shape_(&header, key_value_packed, key_value_head_count, depth, segments,   \
                                          key_offsets, key_lengths);                                          \
    }

/**
 *  @brief Generates a device pack: the kernel, one block per task, and the entry point, which
 *      writes the directory, recording the packing @p isa_suffix, when the window starts at task 0.
 *
 *  V keeps position rows for BF16 and takes σ-ordered depth rows for 1-byte dtypes and NVFP4.
 */
#define nk_define_attention_pack_cuda_(input_type_name, isa_suffix, input_value_type)                                 \
    static __global__ void __launch_bounds__(nk_attention_pack_threads_k, 1)                                          \
        nk_attention_pack_##input_type_name##_##isa_suffix##_kernel_(                                                 \
            nk_cross_operand_t keys, nk_cross_operand_t values, nk_size_t key_value_head_count, nk_size_t depth,      \
            nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, nk_size_t key_stride,  \
            nk_size_t value_stride, nk_byte_t *packed, nk_size_t tasks_begin, nk_size_t tasks_end) {                  \
        nk_attention_pack_payload_##input_value_type##_simt_(keys, values, key_value_head_count, depth, key_offsets,  \
                                                             key_lengths, segment_count, key_stride, value_stride,    \
                                                             packed, tasks_begin, tasks_end);                         \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_attention_pack_##input_type_name##_##isa_suffix(                                       \
        nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,    \
        nk_size_t segment_count, nk_cross_##input_type_name##_operand_t const *keys, nk_size_t key_stride,            \
        nk_cross_##input_type_name##_operand_t const *values, nk_size_t value_stride, void *key_value_packed,         \
        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {                                             \
        if (!nk_cross_whole_blocks_serial_(nk_##input_type_name##_k, depth)) return nk_unexpected_dimensions_k;       \
        nk_cross_operand_t const key = nk_cross_operand_serial_(nk_##input_type_name##_k, keys, key_stride);          \
        nk_cross_operand_t const value = nk_cross_operand_serial_(nk_##input_type_name##_k, values, value_stride);    \
        return nk_attention_pack_launch_cuda_(                                                                        \
            (void const *)nk_attention_pack_directory_##isa_suffix##_kernel_,                                         \
            (void const *)nk_attention_pack_##input_type_name##_##isa_suffix##_kernel_, nk_cap_##isa_suffix##_k,      \
            nk_attention_row_bytes_simt_(nk_##input_type_name##_k, depth), &key, &value, key_value_head_count, depth, \
            key_offsets, key_lengths, segment_count, key_stride, value_stride, key_value_packed, tasks_begin,         \
            tasks_end, stream);                                                                                       \
    }

/** Generates a device append: the kernel, one block per task, whose last block to finish advances
 *  the lengths, and the entry point, writing the rows with
 *  @c nk_attention_append_payload_<type>_simt_ as @c nk_define_attention_pack_cuda_ lays them. */
#define nk_define_attention_append_cuda_(input_type_name, isa_suffix, input_value_type)                                \
    static __global__ void __launch_bounds__(nk_attention_pack_threads_k, 1)                                           \
        nk_attention_append_##input_type_name##_##isa_suffix##_kernel_(                                                \
            nk_cross_operand_t keys, nk_cross_operand_t values, nk_size_t key_value_head_count, nk_size_t depth,       \
            nk_u32_t const *append_counts, nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,      \
            nk_byte_t *packed, nk_size_t tasks_begin, nk_size_t tasks_end) {                                           \
        nk_attention_append_payload_##input_value_type##_simt_(keys, values, key_value_head_count, depth,              \
                                                               append_counts, segment_count, key_stride, value_stride, \
                                                               packed, tasks_begin, tasks_end);                        \
        nk_attention_append_finish_simt_(append_counts, key_value_head_count, segment_count, packed, tasks_begin,      \
                                         tasks_end);                                                                   \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_attention_append_##input_type_name##_##isa_suffix(                                      \
        nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,       \
        nk_cross_##input_type_name##_operand_t const *keys, nk_size_t key_stride,                                      \
        nk_cross_##input_type_name##_operand_t const *values, nk_size_t value_stride, void *key_value_packed,          \
        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {                                              \
        if (!nk_cross_whole_blocks_serial_(nk_##input_type_name##_k, depth)) return nk_unexpected_dimensions_k;        \
        nk_cross_operand_t const key = nk_cross_operand_serial_(nk_##input_type_name##_k, keys, key_stride);           \
        nk_cross_operand_t const value = nk_cross_operand_serial_(nk_##input_type_name##_k, values, value_stride);     \
        return nk_attention_append_launch_cuda_(                                                                       \
            (void const *)nk_attention_append_##input_type_name##_##isa_suffix##_kernel_, &key, &value,                \
            key_value_head_count, depth, append_counts, segment_count, key_stride, value_stride, key_value_packed,     \
            tasks_begin, tasks_end, stream);                                                                           \
    }

/**
 *  @brief Generates every attention entry of one dtype on @p isa_suffix, with its own pack, and the
 *      public attention entry point over the fallback kernel, which the vendor baselines run for
 *      every dtype and the other capabilities for NVFP4.
 *
 *  The entry point trusts the pack, as reading its header would wait on the stream.
 */
#define nk_define_attention_baseline_cuda_(input_type_name, isa_suffix, input_value_type)                             \
    nk_define_attention_pack_size_simt_(input_type_name, isa_suffix)                                                  \
    nk_define_attention_packed_shape_cuda_(input_type_name, isa_suffix)                                               \
    nk_define_attention_pack_cuda_(input_type_name, isa_suffix, input_value_type)                                     \
    nk_define_attention_append_cuda_(input_type_name, isa_suffix, input_value_type)                                   \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type_name##_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {          \
        nk_attention_fallback_##input_value_type##_cuda_(&arguments);                                                 \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_attention_packed_workspace_##input_type_name##_##isa_suffix(                           \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,           \
        nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {                 \
        nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),   \
            nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);                                      \
        nk_workspace_fill_device_(workspace, 0, 0, 0);                                                                \
        return nk_success_k;                                                                                          \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_attention_packed_##input_type_name##_##isa_suffix(                                     \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,         \
        nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,                     \
        nk_cross_##input_type_name##_operand_t const *queries, nk_size_t query_stride, void const *key_value_packed,  \
        nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, \
        void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                                             \
        nk_unused_(workspace), nk_unused_(workspace_bytes);                                                           \
        if (!nk_cross_whole_blocks_serial_(nk_##input_type_name##_k, depth)) return nk_unexpected_dimensions_k;       \
        nk_cross_operand_t const query = nk_cross_operand_serial_(nk_##input_type_name##_k, queries, query_stride);   \
        nk_status_t const reached = nk_attention_accessible_cuda_(                                                    \
            head_count, depth, query_offsets, query_token_count, &query, query_stride,                                \
            nk_attention_codes_bytes_simt_(nk_##input_type_name##_k, head_count * depth),                             \
            nk_cross_scale_blocks_serial_(nk_##input_type_name##_k, head_count * depth), key_value_packed, output,    \
            output_stride, log_sum_exp, stream);                                                                      \
        if (reached != nk_success_k) return reached;                                                                  \
        return nk_attention_launch_cuda_(                                                                             \
            (void const *)nk_attention_packed_##input_type_name##_##isa_suffix##_kernel_, &query, key_value_packed,   \
            output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,           \
            query_stride, output_stride, scale, keys_before, keys_after, tasks_begin, tasks_end, stream);             \
    }

/** Generates the gradients entry point of one dtype over the capability's
 *  @c nk_attention_backward_keys_<type>_<capability>_kernel_ and its queries twin, which @p launch
 *  starts, as @c nk_attention_backward_launch_cuda_ does, and its size query, which answers what
 *  @p workspace_size does, as @c nk_attention_backward_workspace_size_cuda_ answers. */
#define nk_define_attention_backward_cuda_(input_type_name, isa_suffix, input_value_type, launch, workspace_size)      \
    NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_##input_type_name##_##isa_suffix(                  \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,            \
        nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {                  \
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);                                           \
        nk_workspace_fill_device_(workspace,                                                                           \
                                  workspace_size(head_count, key_value_head_count, depth, query_token_count), 0, 0);   \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_attention_packed_gradients_##input_type_name##_##isa_suffix(                            \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,          \
        nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,                      \
        nk_##input_value_type##_t const *queries, nk_size_t query_stride, void const *key_value_packed,                \
        nk_f32_t const *output, nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, \
        nk_f32_t *query_gradient, nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,   \
        nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,              \
        nk_size_t workspace_bytes, nk_stream_t stream) {                                                               \
        nk_attention_backward_arguments_t const arguments = nk_attention_backward_arguments_init_simt_(                \
            queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient,             \
            value_gradient, head_count, key_value_head_count, depth, query_offsets, query_token_count, query_stride,   \
            output_stride, query_gradient_stride, key_value_gradient_stride, scale, keys_before, keys_after,           \
            tasks_begin, tasks_end);                                                                                   \
        nk_status_t const reached = nk_attention_backward_accessible_cuda_(                                            \
            &arguments, sizeof(nk_##input_value_type##_t), workspace, workspace_bytes, stream);                        \
        if (reached != nk_success_k) return reached;                                                                   \
        return launch((void const *)nk_attention_backward_keys_##input_type_name##_##isa_suffix##_kernel_,             \
                      (void const *)nk_attention_backward_queries_##input_type_name##_##isa_suffix##_kernel_,          \
                      arguments, workspace, workspace_bytes, stream);                                                  \
    }

/** Generates the RoPE kernel of @p input_type for @p isa_suffix, after @c nk_define_attention_rope_
 *  of the serial backend, and its entry point: each warp rotates one head of one row, so the row
 *  and head divisions happen once per head rather than once per pair. */
#define nk_define_attention_rope_cuda_(input_type, isa_suffix, load_and_convert, convert_and_store)                   \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_rope_##input_type##_##isa_suffix##_kernel_(nk_attention_rope_arguments_t arguments) {            \
        unsigned const lanes = nk_warp_lanes_cuda_(), lane = threadIdx.x % lanes;                                     \
        nk_size_t const groups = blockDim.x / lanes;                                                                  \
        for (nk_size_t head = (nk_size_t)blockIdx.x * groups + threadIdx.x / lanes; head < arguments.heads;           \
             head += (nk_size_t)gridDim.x * groups) {                                                                 \
            nk_size_t const row = head / arguments.head_count;                                                        \
            nk_size_t const first = (head - row * arguments.head_count) * 2 * arguments.half_depth;                   \
            nk_f32_t const *cos_row = arguments.cos + row * arguments.half_depth;                                     \
            nk_f32_t const *sin_row = arguments.sin + row * arguments.half_depth;                                     \
            nk_##input_type##_t const *x = (nk_##input_type##_t const *)(arguments.x + row * arguments.x_stride) +    \
                                           first;                                                                     \
            nk_##input_type##_t *y = (nk_##input_type##_t *)(arguments.y + row * arguments.y_stride) + first;         \
            for (nk_size_t pair = lane; pair < arguments.half_depth; pair += lanes) {                                 \
                nk_f32_t low, high;                                                                                   \
                load_and_convert(x + pair, &low);                                                                     \
                load_and_convert(x + pair + arguments.half_depth, &high);                                             \
                nk_f32_t const cosine = cos_row[pair], sine = sin_row[pair];                                          \
                nk_f32_t const rotated_low = low * cosine - high * sine;                                              \
                nk_f32_t const rotated_high = low * sine + high * cosine;                                             \
                convert_and_store(&rotated_low, y + pair);                                                            \
                convert_and_store(&rotated_high, y + pair + arguments.half_depth);                                    \
            }                                                                                                         \
        }                                                                                                             \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_attention_rope_##input_type##_##isa_suffix(                                            \
        nk_##input_type##_t const *x, nk_f32_t const *cos, nk_f32_t const *sin, nk_##input_type##_t *y,               \
        nk_size_t rows, nk_size_t head_count, nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,                \
        nk_stream_t stream) {                                                                                         \
        return nk_attention_rope_launch_cuda_((void const *)&nk_attention_rope_##input_type##_##isa_suffix##_kernel_, \
                                              sizeof(nk_##input_type##_t), x, cos, sin, y, rows, head_count, depth,   \
                                              x_stride, y_stride, stream);                                            \
    }

#pragma endregion Attention Macros

#pragma region Pack

/** Writes the header, recording the packing @p capability, and the directory, one block walking the
 *  segments 128 at a time. */
NUMKONG_DEVICE void nk_attention_pack_directory_cuda_(unsigned char *packed, nk_size_t key_value_head_count,
                                                      nk_size_t depth, nk_u32_t const *key_offsets,
                                                      nk_u32_t const *key_lengths, nk_size_t segment_count,
                                                      nk_size_t row_bytes, nk_size_t directory_bytes,
                                                      nk_capability_t capability) {
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)packed;
    if (threadIdx.x == 0) {
        header->key_value_head_count = (nk_u32_t)key_value_head_count;
        header->depth = (nk_u32_t)depth;
        header->segments = (nk_u32_t)segment_count;
        header->key_tensor_scale = 0, header->value_tensor_scale = 0;
        header->overflowed = 0, header->append_ticket = 0, header->mismatched = 0, header->append_refused = 0;
        header->capability = capability;
        for (unsigned reserved_index = 0; reserved_index < sizeof(header->reserved) / sizeof(header->reserved[0]);
             ++reserved_index)
            header->reserved[reserved_index] = 0;
    }
    nk_u64_t *payload_offsets = (nk_u64_t *)(packed + sizeof(nk_attention_packed_header_t));
    nk_u32_t *offsets_copy = (nk_u32_t *)(payload_offsets + segment_count);
    nk_u32_t *lengths_copy = offsets_copy + segment_count + 1;
    nk_u64_t running = 0;
    for (nk_size_t chunk = 0; chunk < segment_count; chunk += blockDim.x) {
        nk_size_t const segment = chunk + threadIdx.x;
        nk_u32_t const length = segment < segment_count
                                    ? nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment)
                                    : 0;
        nk_u64_t const bytes = nk_attention_pack_segment_bytes_serial_(
            segment < segment_count ? nk_attention_pack_slot_serial_(key_offsets, segment) : 0, key_value_head_count,
            nk_attention_panel_k, row_bytes);
        nk_u64_t total;
        nk_u64_t const inclusive = nk_attention_block_scan_cuda_(bytes, warp_totals, &total);
        if (segment < segment_count) {
            payload_offsets[segment] = running + inclusive - bytes;
            offsets_copy[segment] = key_offsets[segment];
            lengths_copy[segment] = length;
        }
        running += total;
    }
    if (threadIdx.x == 0) offsets_copy[segment_count] = key_offsets[segment_count];
    for (nk_size_t byte = segment_count * sizeof(nk_u64_t) + (2 * segment_count + 1) * sizeof(nk_u32_t) + threadIdx.x;
         byte < directory_bytes; byte += blockDim.x)
        packed[sizeof(nk_attention_packed_header_t) + byte] = 0;
}

/** Whether the current device reaches the first codes, block scales and tensor scales of @p keys
 *  and @p values, as only the device arrays give their extents; nothing for no segments. */
NUMKONG_INLINE int nk_attention_operands_accessible_cuda_(nk_cross_operand_t const *keys,
                                                          nk_cross_operand_t const *values, nk_size_t segment_count) {
    nk_size_t const first = segment_count ? 1 : 0;
    return nk_memory_accessible_cuda_(keys->elements, first) && nk_memory_accessible_cuda_(values->elements, first) &&
           nk_memory_accessible_cuda_(keys->scales, keys->scales ? first : 0) &&
           nk_memory_accessible_cuda_(values->scales, values->scales ? first : 0) &&
           nk_memory_accessible_cuda_(keys->tensor_scale, keys->tensor_scale ? sizeof(nk_f32_t) : 0) &&
           nk_memory_accessible_cuda_(values->tensor_scale, values->tensor_scale ? sizeof(nk_f32_t) : 0);
}

/** Launches the directory writer, recording the packing @p capability, for a window starting at
 *  task 0, then @p payload_kernel over the window; @p directory_kernel is the tier's own
 *  @ref nk_attention_pack_directory_cuda_ . */
NUMKONG_INLINE nk_status_t nk_attention_pack_launch_cuda_(
    void const *directory_kernel, void const *payload_kernel, nk_capability_t capability, nk_size_t row_bytes,
    nk_cross_operand_t const *keys, nk_cross_operand_t const *values, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, nk_size_t key_stride,
    nk_size_t value_stride, void *packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if ((nk_size_t)packed & 15) return nk_misaligned_k;
    if (key_value_head_count > NUMKONG_U32_MAX || depth > NUMKONG_U32_MAX || segment_count > NUMKONG_U32_MAX)
        return nk_unexpected_dimensions_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    // Token counts live in device memory, so the keys, values and pack reach by their first bytes
    int const reached = nk_memory_accessible_cuda_(key_offsets, (segment_count + 1) * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_cuda_(key_lengths, key_lengths ? segment_count * sizeof(nk_u32_t) : 0) &&
                        nk_attention_operands_accessible_cuda_(keys, values, segment_count) &&
                        nk_memory_accessible_cuda_(packed, 1);
    nk_device_leave_cuda_(caller);
    if (!reached) return nk_device_memory_mismatch_k;
    // Zero the gap between the directory and the payload, so the pack depends on its inputs alone
    nk_size_t const directory_bytes = nk_attention_payload_offset_simt_(segment_count, row_bytes) -
                                      sizeof(nk_attention_packed_header_t);
    if (tasks_begin == 0) {
        void *directory_arguments[9] = {&packed,
                                        &key_value_head_count,
                                        &depth,
                                        &key_offsets,
                                        &key_lengths,
                                        &segment_count,
                                        (void *)&row_bytes,
                                        (void *)&directory_bytes,
                                        (void *)&capability};
        nk_status_t const status = nk_launch_cuda_(directory_kernel, 1, nk_attention_threads_k, directory_arguments, 0,
                                                   stream);
        if (status != nk_success_k) return status;
    }
    nk_size_t const total_tasks = segment_count * key_value_head_count;
    nk_size_t const end = tasks_end < total_tasks ? tasks_end : total_tasks;
    // A block-scaled window from task 0 runs even without tasks, as it writes the tensor scales
    if (tasks_begin >= end && (tasks_begin != 0 || !keys->scales)) return nk_success_k;
    void *payload_arguments[12] = {(void *)keys,  (void *)values, &key_value_head_count, &depth,
                                   &key_offsets,  &key_lengths,   &segment_count,        &key_stride,
                                   &value_stride, &packed,        &tasks_begin,          (void *)&end};
    // With fewer tasks than twice the SMs, blocks split each task's rows.
    int multiprocessors = 0;
    nk_status_t const status = nk_device_attribute_cuda_(cudaDevAttrMultiProcessorCount, &multiprocessors, stream);
    if (status != nk_success_k) return status;
    nk_size_t const tasks = end > tasks_begin ? end - tasks_begin : 0, wanted = 2 * (nk_size_t)multiprocessors;
    nk_size_t const blocks = tasks >= wanted ? (tasks < 65535 ? tasks : 65535)
                             : tasks         ? nk_size_divide_round_up_(wanted, tasks) * tasks
                                             : 1;
    return nk_launch_cuda_(payload_kernel, blocks, nk_attention_pack_threads_k, payload_arguments, 0, stream);
}

/** Launches @p kernel over an append's window of whole segments, a block per task up to 65535, the
 *  block count its @ref nk_attention_append_finish_simt_ counts tickets to. Appends into one pack
 *  share the header's ticket, so they run one after another on a stream. */
NUMKONG_INLINE nk_status_t nk_attention_append_launch_cuda_(void const *kernel, nk_cross_operand_t const *keys,
                                                            nk_cross_operand_t const *values,
                                                            nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_size_t key_stride, nk_size_t value_stride, void *packed,
                                                            nk_size_t tasks_begin, nk_size_t tasks_end,
                                                            nk_stream_t stream) {
    if ((nk_size_t)packed & 15) return nk_misaligned_k;
    if (key_value_head_count == 0 || key_value_head_count > NUMKONG_U32_MAX || depth > NUMKONG_U32_MAX ||
        segment_count > NUMKONG_U32_MAX)
        return nk_unexpected_dimensions_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    int const reached = nk_memory_accessible_cuda_(append_counts, segment_count * sizeof(nk_u32_t)) &&
                        nk_attention_operands_accessible_cuda_(keys, values, segment_count) &&
                        nk_memory_accessible_cuda_(packed, 1);
    nk_device_leave_cuda_(caller);
    if (!reached) return nk_device_memory_mismatch_k;
    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if ((tasks_begin < total_tasks && tasks_begin % key_value_head_count != 0) ||
        (tasks_end < total_tasks && tasks_end % key_value_head_count != 0))
        return nk_unexpected_dimensions_k;
    nk_size_t const end = tasks_end < total_tasks ? tasks_end : total_tasks;
    if (tasks_begin >= end) return nk_success_k;
    void *kernel_arguments[11] = {(void *)keys,   (void *)values, &key_value_head_count, &depth,
                                  &append_counts, &segment_count, &key_stride,           &value_stride,
                                  &packed,        &tasks_begin,   (void *)&end};
    return nk_launch_cuda_(kernel, end - tasks_begin < 65535 ? end - tasks_begin : 65535, nk_attention_pack_threads_k,
                           kernel_arguments, 0, stream);
}

#pragma endregion Pack

#pragma region Instantiations

#if NUMKONG_TARGET_CUDA
#if NUMKONG_FAMILY_ATTENTION

/** @ref nk_attention_pack_directory_cuda_ as the CUDA baseline's kernel, which its packs launch. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_pack_directory_cuda_kernel_(unsigned char *packed, nk_size_t key_value_head_count, nk_size_t depth,
                                             nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                             nk_size_t segment_count, nk_size_t row_bytes, nk_size_t directory_bytes,
                                             nk_capability_t capability) {
    nk_attention_pack_directory_cuda_(packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                      row_bytes, directory_bytes, capability);
}
#if NUMKONG_DTYPE_BF16
nk_define_attention_baseline_cuda_(bf16, cuda, bf16)
#endif
#if NUMKONG_DTYPE_BF16
/** The two backward kernels of BF16 on the CUDA baseline, keys and values first. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_backward_keys_bf16_cuda_kernel_(nk_attention_backward_arguments_t arguments) {
    nk_attention_backward_keys_bf16_cuda_(&arguments);
}
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_backward_queries_bf16_cuda_kernel_(nk_attention_backward_arguments_t arguments) {
    nk_attention_backward_queries_bf16_cuda_(&arguments);
}
nk_define_attention_backward_cuda_(bf16, cuda, bf16, nk_attention_backward_launch_cuda_,
                                   nk_attention_backward_workspace_size_cuda_)
#endif
#if NUMKONG_DTYPE_F16
nk_define_attention_baseline_cuda_(f16, cuda, f16)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_attention_baseline_cuda_(e4m3, cuda, e4m3)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_attention_baseline_cuda_(nvfp4, cuda, nvfp4)
#endif
#if NUMKONG_DTYPE_I8
nk_define_attention_baseline_cuda_(i8, cuda, i8)
#endif
#if NUMKONG_DTYPE_F32
nk_define_attention_rope_cuda_(f32, cuda, nk_assign_from_to_, nk_assign_from_to_)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_attention_rope_cuda_(bf16, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_simt_)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_attention_rope_cuda_(e4m3, cuda, nk_e4m3_to_f32_simt_, nk_f32_to_e4m3_simt_)
#endif
#endif // NUMKONG_FAMILY_ATTENTION
#endif // NUMKONG_TARGET_CUDA

#pragma endregion Instantiations

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_ATTENTION_CUDA_CUH
