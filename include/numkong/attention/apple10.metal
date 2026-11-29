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

/** Q · K of a tile and a panel staged in @p stage_type_ 32 channels at a time, summed in @c float:
 *  E4M3, block-scaled queries, and F16 or BF16 rows that do not read in place. */
template <typename stage_type_, typename element_type_, typename queries_type_>
void nk_attention_scores_staged_apple10_(queries_type_ queries, thread nk_attention_work_metal_t const &work,
                                         constant nk_attention_arguments_metal_t &a, uint head, uint row_first,
                                         uint key_first, threadgroup stage_type_ *left, threadgroup stage_type_ *right,
                                         threadgroup float *scores, threadgroup int const *bases, uint thread_index) {
    using query_t = tensor<threadgroup stage_type_, extents<int32_t, 32, 32>, tensor_inline>;
    using key_t = tensor<threadgroup stage_type_, extents<int32_t, 32, 64>, tensor_inline>;
    using multiply_t =
        matmul2d<matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>>;
    using tile_t = typename multiply_t::template cooperative_tensor_destination_t<query_t, key_t, float>;
    multiply_t multiply;
    query_t query(left, extents<int32_t, 32, 32>());
    key_t key(right, extents<int32_t, 32, 64>());
    tile_t tile = multiply.template get_destination_cooperative_tensor<query_t, key_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    // Block-scaled values read in place, so the last panel's P · V may still read the weights
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint depth_first = 0; depth_first < a.depth; depth_first += 32) {
        nk_attention_stage_qk_metal_<stage_type_, 32, element_type_>(queries, work, a, head, row_first, key_first,
                                                                     depth_first, left, right, bases, thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(query, key, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline> scores_tile(scores, extents<int32_t, 64, 32>());
    tile.store(scores_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Q · K of F16 rows, read in place over the whole depth: the tile's queries and the panel's keys
 *  clipped to the segment, past which @c matmul2d reads zeros. */
void nk_attention_scores_f16_apple10_(device uchar const *queries, thread nk_attention_work_metal_t const &work,
                                      constant nk_attention_arguments_metal_t &a, uint head, uint row_first,
                                      uint key_first, threadgroup half *left, threadgroup half *right,
                                      threadgroup float *scores, threadgroup int const *bases, uint thread_index) {
    if (!nk_attention_in_place_apple10_(a))
        return nk_attention_scores_staged_apple10_<half, nk::f16_t>(queries, work, a, head, row_first, key_first, left,
                                                                    right, scores, bases, thread_index);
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

/** Q · K of BF16 rows, read in place as @c nk_attention_scores_f16_apple10_ reads F16 ones. */
void nk_attention_scores_bf16_apple10_(device uchar const *queries, thread nk_attention_work_metal_t const &work,
                                       constant nk_attention_arguments_metal_t &a, uint head, uint row_first,
                                       uint key_first, threadgroup bfloat *left, threadgroup bfloat *right,
                                       threadgroup float *scores, threadgroup int const *bases, uint thread_index) {
    if (!nk_attention_in_place_apple10_(a))
        return nk_attention_scores_staged_apple10_<bfloat, nk::bf16_t>(queries, work, a, head, row_first, key_first,
                                                                       left, right, scores, bases, thread_index);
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

/** Q · K of I8 rows, staged as @c int8_t 64 channels at a time and summed exactly in @c int. */
void nk_attention_scores_i8_apple10_(device uchar const *queries, thread nk_attention_work_metal_t const &work,
                                     constant nk_attention_arguments_metal_t &a, uint head, uint row_first,
                                     uint key_first, threadgroup int8_t *left, threadgroup int8_t *right,
                                     threadgroup float *scores, threadgroup int const *bases, uint thread_index) {
    using query_t = tensor<threadgroup int8_t, extents<int32_t, 64, 32>, tensor_inline>;
    using key_t = tensor<threadgroup int8_t, extents<int32_t, 64, 64>, tensor_inline>;
    using multiply_t =
        matmul2d<matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<query_t, key_t, int>;
    multiply_t multiply;
    query_t query(left, extents<int32_t, 64, 32>());
    key_t key(right, extents<int32_t, 64, 64>());
    tile_t tile = multiply.get_destination_cooperative_tensor<query_t, key_t, int>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    for (uint depth_first = 0; depth_first < a.depth; depth_first += 64) {
        nk_attention_stage_qk_metal_<int8_t, 64, nk::i8_t>(queries, work, a, head, row_first, key_first, depth_first,
                                                           left, right, bases, thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(query, key, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < tile.get_capacity(); ++i) {
        if (!tile.is_valid_element(i)) continue;
        array<int, 2> const cell = tile.get_multidimensional_index(i);
        scores[cell[1] * 64 + cell[0]] = float(tile[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** P · V of the staged weights against a panel's values staged in @p stage_type_, 32 channels from
 *  @p depth_first, into @p scores: E4M3, and F16 or BF16 planes that do not read in place. */
template <typename stage_type_, typename element_type_>
void nk_attention_values_staged_apple10_(thread nk_attention_work_metal_t const &work,
                                         constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                                         threadgroup stage_type_ *left, threadgroup stage_type_ *right,
                                         threadgroup float *scores, uint thread_index) {
    using weights_t = tensor<threadgroup stage_type_, extents<int32_t, 64, 32>, tensor_inline>;
    using values_t = tensor<threadgroup stage_type_, extents<int32_t, 32, 64>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 32, 64, false, false, false), execution_simdgroups<4>>;
    using tile_t = typename multiply_t::template cooperative_tensor_destination_t<weights_t, values_t, float>;
    nk_attention_stage_v_metal_<stage_type_, element_type_>(work, a, key_first, depth_first, right, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    multiply_t multiply;
    weights_t weights(left, extents<int32_t, 64, 32>());
    values_t values(right, extents<int32_t, 32, 64>());
    tile_t tile = multiply.template get_destination_cooperative_tensor<weights_t, values_t, float>();
    for (uint16_t i = 0; i < tile.get_capacity(); ++i)
        if (tile.is_valid_element(i)) tile[i] = 0;
    multiply.run(weights, values, tile);
    tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> output_tile(scores, extents<int32_t, 32, 32>());
    tile.store(output_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** P · V of the staged weights against F16 values read in place, 32 channels from @p depth_first
 *  and the panel's keys, clipped to the segment and the depth. */
void nk_attention_values_f16_apple10_(thread nk_attention_work_metal_t const &work,
                                      constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                                      threadgroup half *left, threadgroup half *right, threadgroup float *scores,
                                      uint thread_index) {
    if (!nk_attention_in_place_apple10_(a))
        return nk_attention_values_staged_apple10_<half, nk::f16_t>(work, a, key_first, depth_first, left, right,
                                                                    scores, thread_index);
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
void nk_attention_values_bf16_apple10_(thread nk_attention_work_metal_t const &work,
                                       constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                                       threadgroup bfloat *left, threadgroup bfloat *right, threadgroup float *scores,
                                       uint thread_index) {
    if (!nk_attention_in_place_apple10_(a))
        return nk_attention_values_staged_apple10_<bfloat, nk::bf16_t>(work, a, key_first, depth_first, left, right,
                                                                       scores, thread_index);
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
 *  F16 values read in place, every channel up to depth 128 in one @c matmul2d with no stage or
 *  barrier, slot @c i of each thread holding element @c i of its 32 × 128 cooperative tensor. */
void nk_attention_outputs_f16_apple10_(thread float *output, thread nk_attention_work_metal_t const &work,
                                       constant nk_attention_arguments_metal_t &a, uint key_first,
                                       threadgroup half *left, threadgroup float const *corrections) {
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
#pragma unroll
    for (uint16_t i = 0; i < 32; ++i) {
        if (!tile.is_valid_element(i)) continue;
        array<int, 2> const cell = tile.get_multidimensional_index(i);
        tile[i] = output[i] * corrections[cell[1]];
    }
    multiply.run(weights, values, tile);
#pragma unroll
    for (uint16_t i = 0; i < 32; ++i)
        if (tile.is_valid_element(i)) output[i] = tile[i];
}

/** Where @c nk_attention_outputs_f16_apple10_ lays output slot @p slot: its row and channel. */
bool nk_attention_cell_f16_apple10_(uint slot, thread uint &row, thread uint &channel) {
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
void nk_attention_outputs_bf16_apple10_(thread float *output, thread nk_attention_work_metal_t const &work,
                                        constant nk_attention_arguments_metal_t &a, uint key_first,
                                        threadgroup bfloat *left, threadgroup float const *corrections) {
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
#pragma unroll
    for (uint16_t i = 0; i < 32; ++i) {
        if (!tile.is_valid_element(i)) continue;
        array<int, 2> const cell = tile.get_multidimensional_index(i);
        tile[i] = output[i] * corrections[cell[1]];
    }
    multiply.run(weights, values, tile);
#pragma unroll
    for (uint16_t i = 0; i < 32; ++i)
        if (tile.is_valid_element(i)) output[i] = tile[i];
}

/** Where @c nk_attention_outputs_bf16_apple10_ lays output slot @p slot: its row and channel. */
bool nk_attention_cell_bf16_apple10_(uint slot, thread uint &row, thread uint &channel) {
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
void nk_attention_values_i8_apple10_(thread nk_attention_work_metal_t const &work,
                                     constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                                     threadgroup int8_t *left, threadgroup int8_t *right, threadgroup float *scores,
                                     uint thread_index) {
    using weights_t = tensor<threadgroup int8_t, extents<int32_t, 64, 32>, tensor_inline>;
    using values_t = tensor<threadgroup int8_t, extents<int32_t, 32, 64>, tensor_inline>;
    using multiply_t = matmul2d<matmul2d_descriptor(32, 32, 64, false, false, false), execution_simdgroups<4>>;
    using tile_t = multiply_t::cooperative_tensor_destination_t<weights_t, values_t, int>;
    nk_attention_stage_v_metal_<int8_t, nk::i8_t>(work, a, key_first, depth_first, right, thread_index);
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

/** The Q · K and P · V tiles of @c nk_attention_matrix_metal_ on @c matmul2d, each dtype's own:
 *  the element type's tag picks F16, BF16 and I8, and every other dtype stages. */
struct nk_attention_operations_apple10_t {
    template <typename element_type_, typename queries_type_, typename stage_type_>
    static inline void qk(element_type_, queries_type_ queries, thread nk_attention_work_metal_t const &work,
                          constant nk_attention_arguments_metal_t &a, uint head, uint row_first, uint key_first,
                          threadgroup stage_type_ *left, threadgroup stage_type_ *right, threadgroup float *scores,
                          threadgroup int const *bases, uint thread_index, uint) {
        nk_attention_scores_staged_apple10_<stage_type_, element_type_>(queries, work, a, head, row_first, key_first,
                                                                        left, right, scores, bases, thread_index);
    }
    static inline void qk(nk::f16_t, device uchar const *queries, thread nk_attention_work_metal_t const &work,
                          constant nk_attention_arguments_metal_t &a, uint head, uint row_first, uint key_first,
                          threadgroup half *left, threadgroup half *right, threadgroup float *scores,
                          threadgroup int const *bases, uint thread_index, uint) {
        nk_attention_scores_f16_apple10_(queries, work, a, head, row_first, key_first, left, right, scores, bases,
                                         thread_index);
    }
    static inline void qk(nk::bf16_t, device uchar const *queries, thread nk_attention_work_metal_t const &work,
                          constant nk_attention_arguments_metal_t &a, uint head, uint row_first, uint key_first,
                          threadgroup bfloat *left, threadgroup bfloat *right, threadgroup float *scores,
                          threadgroup int const *bases, uint thread_index, uint) {
        nk_attention_scores_bf16_apple10_(queries, work, a, head, row_first, key_first, left, right, scores, bases,
                                          thread_index);
    }
    static inline void qk(nk::i8_t, device uchar const *queries, thread nk_attention_work_metal_t const &work,
                          constant nk_attention_arguments_metal_t &a, uint head, uint row_first, uint key_first,
                          threadgroup int8_t *left, threadgroup int8_t *right, threadgroup float *scores,
                          threadgroup int const *bases, uint thread_index, uint) {
        nk_attention_scores_i8_apple10_(queries, work, a, head, row_first, key_first, left, right, scores, bases,
                                        thread_index);
    }

    template <typename element_type_, typename stage_type_>
    static inline void pv(element_type_, thread nk_attention_work_metal_t const &work,
                          constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                          threadgroup stage_type_ *left, threadgroup stage_type_ *right, threadgroup float *scores,
                          uint thread_index, uint) {
        nk_attention_values_staged_apple10_<stage_type_, element_type_>(work, a, key_first, depth_first, left, right,
                                                                        scores, thread_index);
    }
    static inline void pv(nk::f16_t, thread nk_attention_work_metal_t const &work,
                          constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                          threadgroup half *left, threadgroup half *right, threadgroup float *scores, uint thread_index,
                          uint) {
        nk_attention_values_f16_apple10_(work, a, key_first, depth_first, left, right, scores, thread_index);
    }
    static inline void pv(nk::bf16_t, thread nk_attention_work_metal_t const &work,
                          constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                          threadgroup bfloat *left, threadgroup bfloat *right, threadgroup float *scores,
                          uint thread_index, uint) {
        nk_attention_values_bf16_apple10_(work, a, key_first, depth_first, left, right, scores, thread_index);
    }
    static inline void pv(nk::i8_t, thread nk_attention_work_metal_t const &work,
                          constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                          threadgroup int8_t *left, threadgroup int8_t *right, threadgroup float *scores,
                          uint thread_index, uint) {
        nk_attention_values_i8_apple10_(work, a, key_first, depth_first, left, right, scores, thread_index);
    }

    template <typename element_type_, typename stage_type_>
    static inline void accumulate(element_type_, thread float *output, thread nk_attention_work_metal_t const &work,
                                  constant nk_attention_arguments_metal_t &a, uint key_first,
                                  threadgroup stage_type_ *left, threadgroup stage_type_ *right,
                                  threadgroup float *scores, threadgroup float const *corrections, uint thread_index,
                                  uint warp) {
        nk_attention_accumulate_metal_<nk_attention_operations_apple10_t, element_type_>(
            output, work, a, key_first, left, right, scores, corrections, thread_index, warp);
    }
    static inline void accumulate(nk::f16_t, thread float *output, thread nk_attention_work_metal_t const &work,
                                  constant nk_attention_arguments_metal_t &a, uint key_first, threadgroup half *left,
                                  threadgroup half *right, threadgroup float *scores,
                                  threadgroup float const *corrections, uint thread_index, uint warp) {
        if (nk_attention_in_place_apple10_(a))
            nk_attention_outputs_f16_apple10_(output, work, a, key_first, left, corrections);
        else
            nk_attention_accumulate_metal_<nk_attention_operations_apple10_t, nk::f16_t>(
                output, work, a, key_first, left, right, scores, corrections, thread_index, warp);
    }
    static inline void accumulate(nk::bf16_t, thread float *output, thread nk_attention_work_metal_t const &work,
                                  constant nk_attention_arguments_metal_t &a, uint key_first, threadgroup bfloat *left,
                                  threadgroup bfloat *right, threadgroup float *scores,
                                  threadgroup float const *corrections, uint thread_index, uint warp) {
        if (nk_attention_in_place_apple10_(a))
            nk_attention_outputs_bf16_apple10_(output, work, a, key_first, left, corrections);
        else
            nk_attention_accumulate_metal_<nk_attention_operations_apple10_t, nk::bf16_t>(
                output, work, a, key_first, left, right, scores, corrections, thread_index, warp);
    }

    template <typename element_type_>
    static inline bool cell(element_type_, constant nk_attention_arguments_metal_t &, uint slot, uint thread_index,
                            thread uint &row, thread uint &channel) {
        return nk_attention_cell_metal_(slot, thread_index, row, channel);
    }
    static inline bool cell(nk::f16_t, constant nk_attention_arguments_metal_t &a, uint slot, uint thread_index,
                            thread uint &row, thread uint &channel) {
        return nk_attention_in_place_apple10_(a) ? nk_attention_cell_f16_apple10_(slot, row, channel)
                                                 : nk_attention_cell_metal_(slot, thread_index, row, channel);
    }
    static inline bool cell(nk::bf16_t, constant nk_attention_arguments_metal_t &a, uint slot, uint thread_index,
                            thread uint &row, thread uint &channel) {
        return nk_attention_in_place_apple10_(a) ? nk_attention_cell_bf16_apple10_(slot, row, channel)
                                                 : nk_attention_cell_metal_(slot, thread_index, row, channel);
    }
};

/** The @c apple10 attention of one dtype, staged in @p stage_type_: tiles accumulated in registers
 *  up to depth 128, in the output rows past it. */
template <typename stage_type_, typename element_type_, typename queries_type_>
inline void nk_attention_tiles_apple10_(queries_type_ queries, device uchar const *packed, device uchar *output,
                                        device uint const *query_offsets, device float *log_sum_exp,
                                        constant nk_attention_arguments_metal_t &a, uint2 group, uint2 groups,
                                        uint thread_index, uint warp, threadgroup stage_type_ *left,
                                        threadgroup stage_type_ *right, threadgroup float *scores,
                                        threadgroup float *maximum, threadgroup float *corrections,
                                        threadgroup float *sums, threadgroup float *multipliers,
                                        threadgroup int *bases) {
    if (a.depth <= 128)
        nk_attention_matrix_metal_<stage_type_, nk_attention_operations_apple10_t, element_type_,
                                   nk_attention_accumulate_registers_metal_k>(
            queries, packed, output, query_offsets, log_sum_exp, a, group, groups, thread_index, warp, left, right,
            scores, maximum, corrections, sums, multipliers, bases);
    else
        nk_attention_matrix_metal_<stage_type_, nk_attention_operations_apple10_t, element_type_,
                                   nk_attention_accumulate_device_metal_k>(
            queries, packed, output, query_offsets, log_sum_exp, a, group, groups, thread_index, warp, left, right,
            scores, maximum, corrections, sums, multipliers, bases);
}

nk_define_attention_packed_metal_(bf16, apple10, bfloat, 64 * 32, nk::bf16_t, queries)
nk_define_attention_packed_metal_(f16, apple10, half, 64 * 32, nk::f16_t, queries)
nk_define_attention_packed_metal_(e4m3, apple10, half, 64 * 32, nk::e4m3_t, queries)
nk_define_attention_packed_metal_(i8, apple10, int8_t, 64 * 64, nk::i8_t, queries)
nk_define_attention_packed_metal_(nvfp4, apple10, half, 64 * 32, nk::f16_t,
                                  nk_attention_scaled_queries_metal_<nk::e2m1x2_t, 16, nk_cross_scale_e4m3_metal_k>(
                                      queries, query_scales, query_tensor_scale, packed, arguments))
nk_define_attention_packed_metal_(mxfp4, apple10, bfloat, 64 * 32, nk::bf16_t,
                                  nk_attention_scaled_queries_metal_<nk::e2m1x2_t, 32, nk_cross_scale_e8m0_metal_k>(
                                      queries, query_scales, nullptr, packed, arguments))
nk_define_attention_packed_metal_(mxfp6e2m3, apple10, bfloat, 64 * 32, nk::bf16_t,
                                  nk_attention_scaled_queries_metal_<nk::e2m3_t, 32, nk_cross_scale_e8m0_metal_k>(
                                      queries, query_scales, nullptr, packed, arguments))
nk_define_attention_packed_metal_(mxfp6e3m2, apple10, bfloat, 64 * 32, nk::bf16_t,
                                  nk_attention_scaled_queries_metal_<nk::e3m2_t, 32, nk_cross_scale_e8m0_metal_k>(
                                      queries, query_scales, nullptr, packed, arguments))
nk_define_attention_packed_metal_(mxfp8e4m3, apple10, bfloat, 64 * 32, nk::bf16_t,
                                  nk_attention_scaled_queries_metal_<nk::e4m3_t, 32, nk_cross_scale_e8m0_metal_k>(
                                      queries, query_scales, nullptr, packed, arguments))
nk_define_attention_packed_metal_(mxfp8e5m2, apple10, bfloat, 64 * 32, nk::bf16_t,
                                  nk_attention_scaled_queries_metal_<nk::e5m2_t, 32, nk_cross_scale_e8m0_metal_k>(
                                      queries, query_scales, nullptr, packed, arguments))

/** The S, dP and gradient products of @c nk_attention_backward_keys_matrix_metal_ and
 *  @c nk_attention_backward_queries_matrix_metal_ on @c matmul2d, four simdgroups cooperating on
 *  each, the gradients summing in cooperative tensors across a tile's panels. */
struct nk_attention_backward_operations_apple10_t {
    using multiply_t =
        matmul2d<matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>>;
    using tile_t = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>;
    using slice_t = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>;
    using gradient_t = typename multiply_t::template cooperative_tensor_destination_t<tile_t, slice_t, float>;

    static inline void zero(thread gradient_t &gradient) {
        for (uint16_t i = 0; i < gradient.get_capacity(); ++i)
            if (gradient.is_valid_element(i)) gradient[i] = 0;
    }

    static inline void scores(device uchar const *queries, device uchar const *output_gradient,
                              thread nk_attention_work_metal_t const &work, constant nk_attention_arguments_metal_t &a,
                              ulong key_value_head, ulong first, ulong key_first, threadgroup bfloat *stage,
                              threadgroup float *scores, threadgroup float *weight_gradients, uint thread_index,
                              [[maybe_unused]] uint warp) {
        constexpr auto descriptor = matmul2d_descriptor(32, 32, 32, false, true, false,
                                                        matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<descriptor, execution_simdgroups<4>> multiply;
        tile_t query(stage, extents<int32_t, 32, 32>()), gradient(stage + 1024, extents<int32_t, 32, 32>());
        tile_t key(stage + 2048, extents<int32_t, 32, 32>()), value(stage + 3072, extents<int32_t, 32, 32>());
        auto score_sums = multiply.template get_destination_cooperative_tensor<tile_t, tile_t, float>();
        auto gradient_sums = multiply.template get_destination_cooperative_tensor<tile_t, tile_t, float>();
        for (uint16_t i = 0; i < score_sums.get_capacity(); ++i)
            if (score_sums.is_valid_element(i)) score_sums[i] = 0, gradient_sums[i] = 0;
        for (ulong depth_first = 0; depth_first < a.depth; depth_first += 32) {
            nk_attention_backward_stage_rows_metal_(queries, output_gradient, work, a, key_value_head, first,
                                                    depth_first, 32, stage, stage + 1024, thread_index);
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
            auto const coordinate = score_sums.get_multidimensional_index(i);
            scores[coordinate[1] * 32 + coordinate[0]] = score_sums[i];
            weight_gradients[coordinate[1] * 32 + coordinate[0]] = gradient_sums[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    static inline void accumulate(thread gradient_t &gradient, threadgroup bfloat *weights, threadgroup bfloat *values,
                                  [[maybe_unused]] uint warp) {
        multiply_t multiply;
        tile_t weight(weights, extents<int32_t, 32, 32>());
        slice_t value(values, extents<int32_t, 128, 32>());
        multiply.run(weight, value, gradient);
    }

    static inline void store(thread gradient_t &gradient, threadgroup float *tile, [[maybe_unused]] uint thread_index,
                             [[maybe_unused]] uint warp) {
        for (uint16_t i = 0; i < gradient.get_capacity(); ++i) {
            if (!gradient.is_valid_element(i)) continue;
            auto const coordinate = gradient.get_multidimensional_index(i);
            tile[coordinate[1] * 128 + coordinate[0]] = gradient[i];
        }
    }
};

kernel void nk_attention_backward_keys_bf16_apple10_kernel_(constant nk_attention_backward_arguments_metal_t &arguments
                                                            [[buffer(0)]],
                                                            uint2 group [[threadgroup_position_in_grid]],
                                                            uint2 groups [[threadgroups_per_grid]],
                                                            uint thread_index [[thread_index_in_threadgroup]],
                                                            uint warp [[simdgroup_index_in_threadgroup]]) {
    device uchar const *queries = (device uchar const *)arguments.attention.queries;
    device uchar const *packed = (device uchar const *)arguments.attention.packed;
    device uchar const *output = (device uchar const *)arguments.attention.output;
    device uint const *query_offsets = (device uint const *)arguments.attention.query_offsets;
    device float const *log_sum_exp = (device float const *)arguments.attention.log_sum_exp;
    device uchar const *output_gradient = (device uchar const *)arguments.output_gradient;
    device uchar *key_gradient = (device uchar *)arguments.key_gradient;
    device uchar *value_gradient = (device uchar *)arguments.value_gradient;
    threadgroup float stage[32 * 128], scores[32 * 32], weight_gradients[32 * 32];
    threadgroup bfloat weights[32 * 32], score_gradients[32 * 32];
    threadgroup nk_attention_backward_panel_metal_t panel;
    nk_attention_backward_keys_matrix_metal_<nk_attention_backward_operations_apple10_t>(
        queries, packed, output, query_offsets, arguments, log_sum_exp, output_gradient, key_gradient, value_gradient,
        group, groups, thread_index, warp, (threadgroup bfloat *)stage, scores, weight_gradients, weights,
        score_gradients, panel);
}

kernel void nk_attention_backward_queries_bf16_apple10_kernel_(
    constant nk_attention_backward_arguments_metal_t &arguments [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]],
    uint thread_index [[thread_index_in_threadgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {
    device uchar const *queries = (device uchar const *)arguments.attention.queries;
    device uchar const *packed = (device uchar const *)arguments.attention.packed;
    device uchar const *output = (device uchar const *)arguments.attention.output;
    device uint const *query_offsets = (device uint const *)arguments.attention.query_offsets;
    device float const *log_sum_exp = (device float const *)arguments.attention.log_sum_exp;
    device uchar const *output_gradient = (device uchar const *)arguments.output_gradient;
    device uchar *query_gradient = (device uchar *)arguments.query_gradient;
    threadgroup float stage[32 * 128], scores[32 * 32], weight_gradients[32 * 32];
    threadgroup bfloat weights[32 * 32], score_gradients[32 * 32];
    threadgroup nk_attention_backward_panel_metal_t panel;
    nk_attention_backward_queries_matrix_metal_<nk_attention_backward_operations_apple10_t>(
        queries, packed, output, query_offsets, arguments, log_sum_exp, output_gradient, query_gradient, group, groups,
        thread_index, warp, (threadgroup bfloat *)stage, scores, weight_gradients, weights, score_gradients, panel);
}
