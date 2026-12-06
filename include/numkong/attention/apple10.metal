/**
 *  @file include/numkong/attention/apple10.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Tiled ragged attention on the tensor operations of Apple family 10 GPUs.
 *
 *  @sa include/numkong/attention/apple10.h, which embeds this source after <tt>metal.metal</tt>
 *
 *  @c matmul2d runs Q · K of a 32-row tile against a 64-key panel and P · V against 32 channels of
 *  its values, four simdgroups cooperating. F16 and BF16 read Q, K and V where they lie, over the
 *  whole depth at once, when their rows are whole 16-byte chunks at 16-byte addresses, and up to
 *  depth 128 keep the tile's outputs in one cooperative tensor's registers across its panels; the
 *  other formats, and those rows otherwise, stage in @c half, or @c bfloat for BF16 and the MX
 *  formats. NVFP4 and MX planes hold F16 and BF16 elements, so their values read in place too. I8
 *  stages its codes and U8 weights offset by −128 as @c int8_t, accumulates in @c int, and adds the
 *  offset back as 128 times each channel's value sum. The BF16 gradients sum each 32-row by
 *  128-column gradient slice in one cooperative tensor of the four simdgroups.
 */
#include <metal_tensor>

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

/** Whether F16 and BF16 rows read in place: whole 16-byte chunks at 16-byte addresses, the K and V
 *  planes following from the pack's alignment, with in-tile offsets that @c int32_t holds. */
inline bool nk_attention_in_place_apple10_(constant nk_attention_arguments_metal_t &a) {
    return a.depth % 8 == 0 && (a.queries | a.query_stride) % 16 == 0 && a.query_stride <= INT_MAX / 32 &&
           a.depth <= INT_MAX / 64;
}

/*  The Q · K steps of tiles staged in each stage type: zeroing the cooperative sums, multiplying a
 *  slab of channels into them, and storing them to the panel's scores, I8 64 channels at a time and
 *  exactly in @c int. */

using nk_attention_qk_multiply_apple10_t =
    matmul2d<matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>;

using nk_attention_qk_queries_f16_apple10_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
using nk_attention_qk_keys_f16_apple10_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
using nk_attention_qk_f16_apple10_t =
    nk_attention_qk_multiply_apple10_t::cooperative_tensor_destination_t<nk_attention_qk_queries_f16_apple10_t,
                                                                         nk_attention_qk_keys_f16_apple10_t, float>;

inline nk_attention_qk_f16_apple10_t nk_attention_qk_begin_f16_apple10_() {
    nk_attention_qk_f16_apple10_t tile =
        nk_attention_qk_multiply_apple10_t {}
            .get_destination_cooperative_tensor<nk_attention_qk_queries_f16_apple10_t,
                                                nk_attention_qk_keys_f16_apple10_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    // Block-scaled values read in place, so the last panel's P · V may still read the weights
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tile;
}

inline void nk_attention_qk_step_f16_apple10_(thread nk_attention_qk_f16_apple10_t &tile, threadgroup half *left,
                                              threadgroup half *right, uint) {
    nk_attention_qk_multiply_apple10_t multiply;
    nk_attention_qk_queries_f16_apple10_t query(left, extents<int32_t, 32, 32>());
    nk_attention_qk_keys_f16_apple10_t key(right, extents<int32_t, 32, 64>());
    multiply.run(query, key, tile);
}

inline void nk_attention_qk_end_f16_apple10_(thread nk_attention_qk_f16_apple10_t &tile, threadgroup float *scores,
                                             uint) {
    tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline> scores_tile(scores, extents<int32_t, 64, 32>());
    tile.store(scores_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** P · V of the staged weights against a panel of values staged in @c half, 32 channels,
 *  into @p scores. */
inline void nk_attention_pv_f16_apple10_(threadgroup half *left, threadgroup half *right, threadgroup float *scores) {
    using weights_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    using values_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 32, 64, false, false, false), execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, values_t, float>;
    multiply_t multiply;
    weights_t weights(left, extents<int32_t, 64, 32>());
    values_t values(right, extents<int32_t, 32, 64>());
    tile_t tile = multiply.get_destination_cooperative_tensor<weights_t, values_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    multiply.run(weights, values, tile);
    tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> output_tile(scores, extents<int32_t, 32, 32>());
    tile.store(output_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

using nk_attention_qk_queries_bf16_apple10_t = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>;
using nk_attention_qk_keys_bf16_apple10_t = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>;
using nk_attention_qk_bf16_apple10_t =
    nk_attention_qk_multiply_apple10_t::cooperative_tensor_destination_t<nk_attention_qk_queries_bf16_apple10_t,
                                                                         nk_attention_qk_keys_bf16_apple10_t, float>;

inline nk_attention_qk_bf16_apple10_t nk_attention_qk_begin_bf16_apple10_() {
    nk_attention_qk_bf16_apple10_t tile =
        nk_attention_qk_multiply_apple10_t {}
            .get_destination_cooperative_tensor<nk_attention_qk_queries_bf16_apple10_t,
                                                nk_attention_qk_keys_bf16_apple10_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    // Block-scaled values read in place, so the last panel's P · V may still read the weights
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tile;
}

inline void nk_attention_qk_step_bf16_apple10_(thread nk_attention_qk_bf16_apple10_t &tile, threadgroup bfloat *left,
                                               threadgroup bfloat *right, uint) {
    nk_attention_qk_multiply_apple10_t multiply;
    nk_attention_qk_queries_bf16_apple10_t query(left, extents<int32_t, 32, 32>());
    nk_attention_qk_keys_bf16_apple10_t key(right, extents<int32_t, 32, 64>());
    multiply.run(query, key, tile);
}

inline void nk_attention_qk_end_bf16_apple10_(thread nk_attention_qk_bf16_apple10_t &tile, threadgroup float *scores,
                                              uint) {
    tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline> scores_tile(scores, extents<int32_t, 64, 32>());
    tile.store(scores_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** P · V of the staged weights against a panel of values staged in @c bfloat, 32 channels,
 *  into @p scores. */
inline void nk_attention_pv_bf16_apple10_(threadgroup bfloat *left, threadgroup bfloat *right,
                                          threadgroup float *scores) {
    using weights_t = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>;
    using values_t = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 32, 64, false, false, false), execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, values_t, float>;
    multiply_t multiply;
    weights_t weights(left, extents<int32_t, 64, 32>());
    values_t values(right, extents<int32_t, 32, 64>());
    tile_t tile = multiply.get_destination_cooperative_tensor<weights_t, values_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    multiply.run(weights, values, tile);
    tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> output_tile(scores, extents<int32_t, 32, 32>());
    tile.store(output_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

using nk_attention_qk_multiply_i8_apple10_t =
    matmul2d<matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>;
using nk_attention_qk_queries_i8_apple10_t = tensor<threadgroup int8_t, extents<int32_t, 64, 32>, tensor_inline>;
using nk_attention_qk_keys_i8_apple10_t = tensor<threadgroup int8_t, extents<int32_t, 64, 64>, tensor_inline>;
using nk_attention_qk_i8_apple10_t =
    nk_attention_qk_multiply_i8_apple10_t::cooperative_tensor_destination_t<nk_attention_qk_queries_i8_apple10_t,
                                                                            nk_attention_qk_keys_i8_apple10_t, int>;

inline nk_attention_qk_i8_apple10_t nk_attention_qk_begin_i8_apple10_() {
    nk_attention_qk_i8_apple10_t tile =
        nk_attention_qk_multiply_i8_apple10_t {}
            .get_destination_cooperative_tensor<nk_attention_qk_queries_i8_apple10_t, nk_attention_qk_keys_i8_apple10_t,
                                                int>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    return tile;
}

inline void nk_attention_qk_step_i8_apple10_(thread nk_attention_qk_i8_apple10_t &tile, threadgroup int8_t *left,
                                             threadgroup int8_t *right, uint) {
    nk_attention_qk_multiply_i8_apple10_t multiply;
    nk_attention_qk_queries_i8_apple10_t query(left, extents<int32_t, 64, 32>());
    nk_attention_qk_keys_i8_apple10_t key(right, extents<int32_t, 64, 64>());
    multiply.run(query, key, tile);
}

inline void nk_attention_qk_end_i8_apple10_(thread nk_attention_qk_i8_apple10_t &tile, threadgroup float *scores,
                                            uint) {
    for (uint16_t i = 0; i < tile.get_capacity(); ++i) {
        if (!tile.is_valid_element(i)) continue;
        array<int, 2> const cell = tile.get_multidimensional_index(i);
        scores[cell[1] * 64 + cell[0]] = float(tile[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/*  The stamped staged Q · K of plain F16 and BF16, which their in-place one falls back to. */

inline void nk_attention_scores_f16_apple10_(device uchar const *queries, thread nk_attention_work_metal_t const &work,
                                             constant nk_attention_arguments_metal_t &a, uint head, uint row_first,
                                             uint key_first, threadgroup half *left, threadgroup half *right,
                                             threadgroup float *scores, threadgroup int const *bases, uint thread_index,
                                             uint warp);
inline void nk_attention_scores_bf16_apple10_(device uchar const *queries, thread nk_attention_work_metal_t const &work,
                                              constant nk_attention_arguments_metal_t &a, uint head, uint row_first,
                                              uint key_first, threadgroup bfloat *left, threadgroup bfloat *right,
                                              threadgroup float *scores, threadgroup int const *bases,
                                              uint thread_index, uint warp);

/** Q · K of F16 rows, read in place over the whole depth: the tile's queries and the panel's keys
 *  clipped to the segment, past which @c matmul2d reads zeros. */
inline void nk_attention_scores_in_place_f16_apple10_(device uchar const *queries,
                                                      thread nk_attention_work_metal_t const &work,
                                                      constant nk_attention_arguments_metal_t &a, uint head,
                                                      uint row_first, uint key_first, threadgroup half *left,
                                                      threadgroup half *right, threadgroup float *scores,
                                                      threadgroup int const *bases, uint thread_index, uint warp) {
    if (!nk_attention_in_place_apple10_(a))
        return nk_attention_scores_f16_apple10_(queries, work, a, head, row_first, key_first, left, right, scores,
                                                bases, thread_index, warp);
    using rows_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false),
                                execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<rows_t, rows_t, float>;
    device half *query_elements = (device half *)(queries + (work.query_first + row_first) * a.query_stride) +
                                  head * a.depth;
    device half *key_elements = (device half *)work.keys + ulong(key_first) * a.depth;
    rows_t query_rows(query_elements,
                      dextents<int32_t, 2>(int32_t(a.depth), int32_t(min(work.queries - row_first, 32ul))),
                      array<int32_t, 2> {1, int32_t(a.query_stride / sizeof(half))});
    rows_t key_rows(key_elements, dextents<int32_t, 2>(int32_t(a.depth), int32_t(min(work.length - key_first, 64ul))),
                    array<int32_t, 2> {1, int32_t(a.depth)});
    multiply_t multiply;
    tile_t tile = multiply.get_destination_cooperative_tensor<rows_t, rows_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    multiply.run(query_rows, key_rows, tile);
    tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline> scores_tile(scores, extents<int32_t, 64, 32>());
    tile.store(scores_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Q · K of BF16 rows, read in place as @c nk_attention_scores_in_place_f16_apple10_
 *  reads F16 ones. */
inline void nk_attention_scores_in_place_bf16_apple10_(device uchar const *queries,
                                                       thread nk_attention_work_metal_t const &work,
                                                       constant nk_attention_arguments_metal_t &a, uint head,
                                                       uint row_first, uint key_first, threadgroup bfloat *left,
                                                       threadgroup bfloat *right, threadgroup float *scores,
                                                       threadgroup int const *bases, uint thread_index, uint warp) {
    if (!nk_attention_in_place_apple10_(a))
        return nk_attention_scores_bf16_apple10_(queries, work, a, head, row_first, key_first, left, right, scores,
                                                 bases, thread_index, warp);
    using rows_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false),
                                execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<rows_t, rows_t, float>;
    device bfloat *query_elements = (device bfloat *)(queries + (work.query_first + row_first) * a.query_stride) +
                                    head * a.depth;
    device bfloat *key_elements = (device bfloat *)work.keys + ulong(key_first) * a.depth;
    rows_t query_rows(query_elements,
                      dextents<int32_t, 2>(int32_t(a.depth), int32_t(min(work.queries - row_first, 32ul))),
                      array<int32_t, 2> {1, int32_t(a.query_stride / sizeof(bfloat))});
    rows_t key_rows(key_elements, dextents<int32_t, 2>(int32_t(a.depth), int32_t(min(work.length - key_first, 64ul))),
                    array<int32_t, 2> {1, int32_t(a.depth)});
    multiply_t multiply;
    tile_t tile = multiply.get_destination_cooperative_tensor<rows_t, rows_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    multiply.run(query_rows, key_rows, tile);
    tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline> scores_tile(scores, extents<int32_t, 64, 32>());
    tile.store(scores_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/*  Each plane's P · V of a panel's values 32 channels from @p depth_first: staged for E4M3, and for
 *  F16 or BF16 planes that do not read in place. */

inline void nk_attention_values_staged_f16_apple10_(thread nk_attention_work_metal_t const &work,
                                                    constant nk_attention_arguments_metal_t &a, uint key_first,
                                                    uint depth_first, threadgroup half *left, threadgroup half *right,
                                                    threadgroup float *scores, uint thread_index) {
    nk_attention_stage_v_f16_metal_(work, a, key_first, depth_first, right, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_attention_pv_f16_apple10_(left, right, scores);
}

inline void nk_attention_values_staged_bf16_apple10_(thread nk_attention_work_metal_t const &work,
                                                     constant nk_attention_arguments_metal_t &a, uint key_first,
                                                     uint depth_first, threadgroup bfloat *left,
                                                     threadgroup bfloat *right, threadgroup float *scores,
                                                     uint thread_index) {
    nk_attention_stage_v_bf16_metal_(work, a, key_first, depth_first, right, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_attention_pv_bf16_apple10_(left, right, scores);
}

inline void nk_attention_values_e4m3_apple10_(thread nk_attention_work_metal_t const &work,
                                              constant nk_attention_arguments_metal_t &a, uint key_first,
                                              uint depth_first, threadgroup half *left, threadgroup half *right,
                                              threadgroup float *scores, uint thread_index, uint) {
    nk_attention_stage_v_e4m3_metal_(work, a, key_first, depth_first, right, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_attention_pv_f16_apple10_(left, right, scores);
}

/** P · V of the staged weights against F16 values read in place, 32 channels from @p depth_first
 *  and the panel's keys, clipped to the segment and the depth. */
inline void nk_attention_values_f16_apple10_(thread nk_attention_work_metal_t const &work,
                                             constant nk_attention_arguments_metal_t &a, uint key_first,
                                             uint depth_first, threadgroup half *left, threadgroup half *right,
                                             threadgroup float *scores, uint thread_index, uint) {
    if (!nk_attention_in_place_apple10_(a))
        return nk_attention_values_staged_f16_apple10_(work, a, key_first, depth_first, left, right, scores,
                                                       thread_index);
    using weights_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    using rows_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 32, 64, false, false, false), execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, rows_t, float>;
    device half *value_elements = (device half *)work.values + ulong(key_first) * a.depth + depth_first;
    weights_t weights(left, extents<int32_t, 64, 32>());
    rows_t values(
        value_elements,
        dextents<int32_t, 2>(int32_t(min(a.depth - depth_first, 32ul)), int32_t(min(work.length - key_first, 64ul))),
        array<int32_t, 2> {1, int32_t(a.depth)});
    multiply_t multiply;
    tile_t tile = multiply.get_destination_cooperative_tensor<weights_t, rows_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    multiply.run(weights, values, tile);
    tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> output_tile(scores, extents<int32_t, 32, 32>());
    tile.store(output_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** P · V against BF16 values read in place, as @c nk_attention_values_f16_apple10_ reads F16. */
inline void nk_attention_values_bf16_apple10_(thread nk_attention_work_metal_t const &work,
                                              constant nk_attention_arguments_metal_t &a, uint key_first,
                                              uint depth_first, threadgroup bfloat *left, threadgroup bfloat *right,
                                              threadgroup float *scores, uint thread_index, uint) {
    if (!nk_attention_in_place_apple10_(a))
        return nk_attention_values_staged_bf16_apple10_(work, a, key_first, depth_first, left, right, scores,
                                                        thread_index);
    using weights_t = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>;
    using rows_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 32, 64, false, false, false), execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, rows_t, float>;
    device bfloat *value_elements = (device bfloat *)work.values + ulong(key_first) * a.depth + depth_first;
    weights_t weights(left, extents<int32_t, 64, 32>());
    rows_t values(
        value_elements,
        dextents<int32_t, 2>(int32_t(min(a.depth - depth_first, 32ul)), int32_t(min(work.length - key_first, 64ul))),
        array<int32_t, 2> {1, int32_t(a.depth)});
    multiply_t multiply;
    tile_t tile = multiply.get_destination_cooperative_tensor<weights_t, rows_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    multiply.run(weights, values, tile);
    tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> output_tile(scores, extents<int32_t, 32, 32>());
    tile.store(output_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Rescales a tile's outputs by each row's correction and adds the staged weights' P · V against
 *  F16 values when they read in place, returning whether they did, every channel up to depth 128 in
 *  one @c matmul2d with no stage or barrier, slot @c i of each thread holding element @c i of its
 *  32 × 128 cooperative tensor. */
inline bool nk_attention_outputs_f16_apple10_(thread float *output, thread nk_attention_work_metal_t const &work,
                                              constant nk_attention_arguments_metal_t &a, uint key_first,
                                              threadgroup half *left, threadgroup float const *corrections) {
    if (!nk_attention_in_place_apple10_(a)) return false;
    using weights_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    using rows_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using multiply_t =
        matmul2d<matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, rows_t, float>;
    multiply_t multiply;
    weights_t weights(left, extents<int32_t, 64, 32>());
    rows_t values((device half *)work.values + ulong(key_first) * a.depth,
                  dextents<int32_t, 2>(int32_t(a.depth), int32_t(min(work.length - key_first, 64ul))),
                  array<int32_t, 2> {1, int32_t(a.depth)});
    tile_t tile = multiply.get_destination_cooperative_tensor<weights_t, rows_t, float>();
#pragma unroll 32
    for (uint16_t i = 0; i != 32; ++i) {
        if (!tile.is_valid_element(i)) continue;
        array<int, 2> const cell = tile.get_multidimensional_index(i);
        tile[i] = output[i] * corrections[cell[1]];
    }
    multiply.run(weights, values, tile);
#pragma unroll 32
    for (uint16_t i = 0; i != 32; ++i)
        if (tile.is_valid_element(i)) output[i] = tile[i];
    return true;
}

/** Where @c nk_attention_outputs_f16_apple10_ lays output slot @p slot when values read in place:
 *  its row and channel. */
inline bool nk_attention_cell_f16_apple10_(constant nk_attention_arguments_metal_t &a, uint slot, uint thread_index,
                                           thread uint &row, thread uint &channel) {
    if (!nk_attention_in_place_apple10_(a)) return nk_attention_cell_metal_(slot, thread_index, row, channel);
    using weights_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    using rows_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using multiply_t =
        matmul2d<matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, rows_t, float>;
    tile_t const tile = multiply_t {}.get_destination_cooperative_tensor<weights_t, rows_t, float>();
    if (!tile.is_valid_element(int16_t(slot))) return false;
    array<int, 2> const cell = tile.get_multidimensional_index(int16_t(slot));
    row = uint(cell[1]), channel = uint(cell[0]);
    return true;
}

/** @c nk_attention_outputs_f16_apple10_ against BF16 values read in place. */
inline bool nk_attention_outputs_bf16_apple10_(thread float *output, thread nk_attention_work_metal_t const &work,
                                               constant nk_attention_arguments_metal_t &a, uint key_first,
                                               threadgroup bfloat *left, threadgroup float const *corrections) {
    if (!nk_attention_in_place_apple10_(a)) return false;
    using weights_t = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>;
    using rows_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using multiply_t =
        matmul2d<matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, rows_t, float>;
    multiply_t multiply;
    weights_t weights(left, extents<int32_t, 64, 32>());
    rows_t values((device bfloat *)work.values + ulong(key_first) * a.depth,
                  dextents<int32_t, 2>(int32_t(a.depth), int32_t(min(work.length - key_first, 64ul))),
                  array<int32_t, 2> {1, int32_t(a.depth)});
    tile_t tile = multiply.get_destination_cooperative_tensor<weights_t, rows_t, float>();
#pragma unroll 32
    for (uint16_t i = 0; i != 32; ++i) {
        if (!tile.is_valid_element(i)) continue;
        array<int, 2> const cell = tile.get_multidimensional_index(i);
        tile[i] = output[i] * corrections[cell[1]];
    }
    multiply.run(weights, values, tile);
#pragma unroll 32
    for (uint16_t i = 0; i != 32; ++i)
        if (tile.is_valid_element(i)) output[i] = tile[i];
    return true;
}

/** Where @c nk_attention_outputs_bf16_apple10_ lays output slot @p slot when values read in place:
 *  its row and channel. */
inline bool nk_attention_cell_bf16_apple10_(constant nk_attention_arguments_metal_t &a, uint slot, uint thread_index,
                                            thread uint &row, thread uint &channel) {
    if (!nk_attention_in_place_apple10_(a)) return nk_attention_cell_metal_(slot, thread_index, row, channel);
    using weights_t = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>;
    using rows_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using multiply_t =
        matmul2d<matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, rows_t, float>;
    tile_t const tile = multiply_t {}.get_destination_cooperative_tensor<weights_t, rows_t, float>();
    if (!tile.is_valid_element(int16_t(slot))) return false;
    array<int, 2> const cell = tile.get_multidimensional_index(int16_t(slot));
    row = uint(cell[1]), channel = uint(cell[0]);
    return true;
}

/** P · V of U8 weights offset by −128 against staged I8 values, summed in @c int, with the offset
 *  added back as 128 times each channel's value sum. */
inline void nk_attention_values_i8_apple10_(thread nk_attention_work_metal_t const &work,
                                            constant nk_attention_arguments_metal_t &a, uint key_first,
                                            uint depth_first, threadgroup int8_t *left, threadgroup int8_t *right,
                                            threadgroup float *scores, uint thread_index, uint) {
    using weights_t = tensor<threadgroup int8_t, extents<int32_t, 64, 32>, tensor_inline>;
    using values_t = tensor<threadgroup int8_t, extents<int32_t, 32, 64>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 32, 64, false, false, false), execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, values_t, int>;
    nk_attention_stage_v_i8_metal_(work, a, key_first, depth_first, right, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup int *bias = (threadgroup int *)(scores + 1024);
    if (thread_index < 32) {
        int sum = 0;
        for (uint key = 0; key < 64; ++key) sum += int(right[key * 32 + thread_index]);
        bias[thread_index] = 128 * sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    multiply_t multiply;
    weights_t weights(left, extents<int32_t, 64, 32>());
    values_t values(right, extents<int32_t, 32, 64>());
    tile_t tile = multiply.get_destination_cooperative_tensor<weights_t, values_t, int>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    multiply.run(weights, values, tile);
    for (uint16_t i = 0; i < tile.get_capacity(); ++i) {
        if (!tile.is_valid_element(i)) continue;
        array<int, 2> const cell = tile.get_multidimensional_index(i);
        scores[cell[1] * 32 + cell[0]] = float(tile[i] + bias[cell[0]]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/*  The E4M3 and I8 planes always stage, so their outputs never skip the stage, and each output slot
 *  lies where @c nk_attention_cell_metal_ lays it out. */

inline bool nk_attention_outputs_e4m3_apple10_(thread float *, thread nk_attention_work_metal_t const &,
                                               constant nk_attention_arguments_metal_t &, uint, threadgroup half *,
                                               threadgroup float const *) {
    return false;
}
inline bool nk_attention_outputs_i8_apple10_(thread float *, thread nk_attention_work_metal_t const &,
                                             constant nk_attention_arguments_metal_t &, uint, threadgroup int8_t *,
                                             threadgroup float const *) {
    return false;
}
inline bool nk_attention_cell_e4m3_apple10_(constant nk_attention_arguments_metal_t &, uint slot, uint thread_index,
                                            thread uint &row, thread uint &channel) {
    return nk_attention_cell_metal_(slot, thread_index, row, channel);
}
inline bool nk_attention_cell_i8_apple10_(constant nk_attention_arguments_metal_t &, uint slot, uint thread_index,
                                          thread uint &row, thread uint &channel) {
    return nk_attention_cell_metal_(slot, thread_index, row, channel);
}

nk_define_attention_packed_metal_(bf16, apple10, bf16, plain, f32, bf16, 2, nk_attention_scores_in_place_bf16_apple10_)
nk_define_attention_packed_metal_(f16, apple10, f16, plain, f32, f16, 2, nk_attention_scores_in_place_f16_apple10_)
nk_define_attention_packed_metal_(e4m3, apple10, f16, plain, f32, e4m3, 1, nk_attention_scores_e4m3_apple10_)
nk_define_attention_packed_metal_(i8, apple10, i8, plain, u8, i8, 1, nk_attention_scores_i8_apple10_)
nk_define_attention_packed_metal_(nvfp4, apple10, f16, ue4m3, f32, f16, 2, nk_attention_scores_nvfp4_apple10_)
nk_define_attention_packed_metal_(mxfp4, apple10, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp4_apple10_)
nk_define_attention_packed_metal_(mxfp6e2m3, apple10, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp6e2m3_apple10_)
nk_define_attention_packed_metal_(mxfp6e3m2, apple10, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp6e3m2_apple10_)
nk_define_attention_packed_metal_(mxfp8e4m3, apple10, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp8e4m3_apple10_)
nk_define_attention_packed_metal_(mxfp8e5m2, apple10, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp8e5m2_apple10_)

/** The @c matmul2d the gradients sum in, four simdgroups cooperating on 32 rows by 128 columns, and
 *  the BF16 tiles and slices it multiplies. */
using nk_attention_backward_multiply_apple10_t =
    matmul2d<matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>;
using nk_attention_backward_tile_apple10_t = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>;
using nk_attention_backward_slice_apple10_t = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>;

/** The gradients of a tile's 32 rows by 128 columns, summing in a cooperative tensor
 *  across its panels. */
using nk_attention_backward_gradient_apple10_t =
    nk_attention_backward_multiply_apple10_t::cooperative_tensor_destination_t<
        nk_attention_backward_tile_apple10_t, nk_attention_backward_slice_apple10_t, float>;

inline void nk_attention_backward_zero_apple10_(thread nk_attention_backward_gradient_apple10_t &gradient) {
    for (uint16_t i = 0; i < gradient.get_capacity(); ++i)
        if (gradient.is_valid_element(i)) gradient[i] = 0;
}

/** S = Q · Kᵀ and dP = dO · Vᵀ of the 32 folded rows from @p first against the 32
 *  keys from @p key_first, staged 32 channels at a time into @p stage, into @p scores
 *  and @p weight_gradients. */
inline void nk_attention_backward_scores_apple10_(device uchar const *queries, device uchar const *output_gradient,
                                                  thread nk_attention_work_metal_t const &work,
                                                  constant nk_attention_arguments_metal_t &a, ulong key_value_head,
                                                  ulong first, ulong key_first, threadgroup bfloat *stage,
                                                  threadgroup float *scores, threadgroup float *weight_gradients,
                                                  uint thread_index, uint) {
    using tile_t = nk_attention_backward_tile_apple10_t;
    using multiply_t =
        matmul2d<matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>>;
    using sums_t = multiply_t::cooperative_tensor_destination_t<tile_t, tile_t, float>;
    multiply_t multiply;
    tile_t query(stage, extents<int32_t, 32, 32>()), gradient(stage + 1024, extents<int32_t, 32, 32>());
    tile_t key(stage + 2048, extents<int32_t, 32, 32>()), value(stage + 3072, extents<int32_t, 32, 32>());
    sums_t score_sums = multiply.get_destination_cooperative_tensor<tile_t, tile_t, float>();
    sums_t gradient_sums = multiply.get_destination_cooperative_tensor<tile_t, tile_t, float>();
    for (uint16_t i = 0; i < score_sums.get_capacity(); ++i)
        if (score_sums.is_valid_element(i)) score_sums[i] = 0, gradient_sums[i] = 0;
    for (ulong depth_first = 0; depth_first < a.depth; depth_first += 32) {
        nk_attention_backward_stage_rows_metal_(queries, output_gradient, work, a, key_value_head, first, depth_first,
                                                32, stage, stage + 1024, thread_index);
        nk_attention_backward_stage_plane_metal_(work.keys, work, a, key_first, depth_first, 32, stage + 2048,
                                                 thread_index);
        nk_attention_backward_stage_plane_metal_(work.values, work, a, key_first, depth_first, 32, stage + 3072,
                                                 thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(query, key, score_sums);
        multiply.run(gradient, value, gradient_sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < score_sums.get_capacity(); ++i) {
        if (!score_sums.is_valid_element(i)) continue;
        array<int, 2> const coordinate = score_sums.get_multidimensional_index(i);
        scores[coordinate[1] * 32 + coordinate[0]] = score_sums[i];
        weight_gradients[coordinate[1] * 32 + coordinate[0]] = gradient_sums[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Adds the 32 rows of @p weights times the 32 rows of 128 columns of @p values
 *  into @p gradient. */
inline void nk_attention_backward_accumulate_apple10_(thread nk_attention_backward_gradient_apple10_t &gradient,
                                                      threadgroup bfloat *weights, threadgroup bfloat *values, uint) {
    nk_attention_backward_multiply_apple10_t multiply;
    nk_attention_backward_tile_apple10_t weight(weights, extents<int32_t, 32, 32>());
    nk_attention_backward_slice_apple10_t value(values, extents<int32_t, 128, 32>());
    multiply.run(weight, value, gradient);
}

/** Stores @p gradient into the 32 by 128 @p tile. */
inline void nk_attention_backward_store_apple10_(thread nk_attention_backward_gradient_apple10_t &gradient,
                                                 threadgroup float *tile, uint) {
    for (uint16_t i = 0; i < gradient.get_capacity(); ++i) {
        if (!gradient.is_valid_element(i)) continue;
        array<int, 2> const coordinate = gradient.get_multidimensional_index(i);
        tile[coordinate[1] * 128 + coordinate[0]] = gradient[i];
    }
}

nk_define_attention_backward_metal_(bf16, apple10)
