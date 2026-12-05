/**
 *  @file include/numkong/dots/apple10.metal
 *  @author Ash Vardanian
 *  @date September 24, 2026
 *  @brief Batched Dot Products for Apple GPUs of Metal family 10, on the Neural Accelerators.
 *
 *  @sa include/numkong/dots/apple10.h, which embeds and launches this source after <tt>metal.metal</tt>
 *  @sa include/numkong/dots/ampere.cuh, the CUDA sibling
 *
 *  @c matmul2d exposes the M5 GPU-core Neural Accelerators.
 *  Four simdgroups own a @b [64,64] output tile - the shape that reaches peak within 32 KB of
 *  threadgroup memory - accumulating in registers through a cooperative tensor, so a canary-filled
 *  C is never read and a symmetric tile stores only on and above the diagonal. Operand extents
 *  bound every edge tile, so no row reads past its depth and no store lands in a stride's padding.
 *
 *  The 8-, 6- and 4-bit floats are widened to @c half on the way in, as @c ampere widens them: each
 *  step of 64 dimensions is decoded into staged @b [64,64] tiles, zero-padded past every edge, and
 *  multiplied with accumulation. @c matmul2d takes FP8 and FP4 natively only from Metal 4.1, which
 *  macOS 26 cannot load, and every one of these values is exact in @c half, so the widened products
 *  match what the native formats would give.
 *
 *  A distance tile inside the band sums each of its rows' squares on one simdgroup, with the loop
 *  the pack runs, so a row's norm equals its packed norm bit for bit.
 */
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

/** Side of the output tile one threadgroup owns, and the depth one widened step stages. */
constant uint nk_cross_tile_apple10_k = 64;
static_assert(nk_cross_tile_apple10_k == nk_cross_tile_metal_k, "unscaled kernels share the launch tile size");

/** Simdgroups of one threadgroup, which every tile's @c matmul2d spans. */
constant uint nk_cross_simdgroups_apple10_k = 4;

constant uint nk_cross_scaled_tile_apple10_k = 32;

#if __HAVE_INT4B_FORMAT_TYPE__
using nk_i4_operand_apple10_t = int4b_format;
using nk_u4_operand_apple10_t = uint4b_format;
using nk_i4_storage_apple10_t = uchar;
using nk_u4_storage_apple10_t = uchar;
constant uint nk_cross_int4_pitch_apple10_k = 128;
constant bool nk_cross_int4_native_apple10_k = true;
#else
using nk_i4_operand_apple10_t = int8_t;
using nk_u4_operand_apple10_t = uchar;
using nk_i4_storage_apple10_t = int8_t;
using nk_u4_storage_apple10_t = uchar;
constant uint nk_cross_int4_pitch_apple10_k = 64;
constant bool nk_cross_int4_native_apple10_k = false;
#endif

/** Threadgroup memory of a tile @c matmul2d reads straight from device memory: its norms. */
struct nk_cross_shared_apple10_t {
    uint norms[2][nk_cross_tile_apple10_k];
};

/** Threadgroup memory of a widened tile: one step of A and of B as @c half, and the norms. */
struct nk_cross_widened_shared_apple10_t {
    alignas(16) half a_stage[nk_cross_tile_apple10_k][nk_cross_tile_apple10_k];
    alignas(16) half b_stage[nk_cross_tile_apple10_k][nk_cross_tile_apple10_k];
    uint norms[2][nk_cross_tile_apple10_k];
};

/** Threadgroup memory of a 4-bit tile: one step of A widened to bytes, of B as stored, and the
 *  tile's norms. */
struct nk_cross_int4_shared_apple10_t {
    uchar a_stage[nk_cross_tile_apple10_k][64];
    alignas(128) uchar b_stage[nk_cross_tile_apple10_k][nk_cross_int4_pitch_apple10_k];
    uint norms[2][nk_cross_tile_apple10_k];
};

/** Threadgroup memory of a 4-bit tile of side 32, which small outputs launch to fill the GPU. */
struct nk_cross_small_int4_shared_apple10_t {
    uchar a_stage[32][64];
    alignas(128) uchar b_stage[32][nk_cross_int4_pitch_apple10_k];
    uint norms[2][32];
};

/** Threadgroup memory of a block-scaled tile: a block of up to 32 values, the MX block size, of A
 *  and of B as @c half, and the norms. */
struct nk_cross_scaled_shared_apple10_t {
    half a_stage[nk_cross_scaled_tile_apple10_k][32];
    half b_stage[nk_cross_scaled_tile_apple10_k][32];
    float norms[2][nk_cross_scaled_tile_apple10_k];
};

/** The GPU address of norm line @p line of an in-band tile @p side on a side, its rows of A and
 *  then for a Gram matrix its columns of B, or 0 past the matrix. */
inline ulong nk_cross_norm_line_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row,
                                         uint first_column, uint side, uint line) {
    uint const operand = line / side, vector = (operand ? first_column : first_row) + line % side;
    if (vector >= (operand ? arguments.column_count : arguments.rows_end)) return 0;
    return operand ? arguments.b + vector * arguments.b_stride : arguments.a + vector * arguments.a_stride;
}

/** Copies a packed B's column norms, after its rows of codes, into the tile's flat @p norms. */
inline void nk_cross_packed_norms_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_column, uint side,
                                           threadgroup uint *norms, uint simdgroup, uint lane) {
    device uint const *packed_norms = (device uint const *)((device uchar const *)arguments.b +
                                                            arguments.column_count * arguments.b_stride);
    for (uint index = simdgroup * 32 + lane; index < side; index += nk_cross_simdgroups_apple10_k * 32)
        norms[side + index] = first_column + index < arguments.column_count ? packed_norms[first_column + index] : 0;
}

/*  Each dtype's norms of an in-band tile's rows of A, and for a Gram matrix of its columns of B,
 *  one simdgroup per line through its lane sum of squares, as the pack sums them, so they equal
 *  packed norms bit for bit, while a packed B's come from its pack. The caller's barrier then
 *  publishes them to the whole threadgroup. */

void nk_cross_row_norms_i8_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                    uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        uint const norm = address ? simd_sum(nk_i8_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1)) : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_u8_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                    uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        uint const norm = address ? simd_sum(nk_u8_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1)) : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_i4_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                    uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        uint const norm = address ? simd_sum(nk_i4_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1)) : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_u4_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                    uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        uint const norm = address ? simd_sum(nk_u4_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1)) : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_f16_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                     uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? simd_sum(nk_f16_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1)) : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_bf16_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                      uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? nk_bf16_sumsq_rescanned_metal_(address, arguments.depth, lane, nullptr, 1) : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_e4m3_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                      uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? simd_sum(nk_e4m3_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1))
                                   : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_e5m2_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                      uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? simd_sum(nk_e5m2_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1))
                                   : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_e3m2_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                      uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? simd_sum(nk_e3m2_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1))
                                   : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_e2m3_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                      uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? simd_sum(nk_e2m3_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1))
                                   : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_cross_row_norms_e2m1_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                      uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_cross_simdgroups_apple10_k) {
        ulong const address = nk_cross_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? simd_sum(nk_e2m1_lane_sumsq_metal_(address, arguments.depth, lane, nullptr, 1))
                                   : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle)
        nk_cross_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

/** Stores one tile of float sums: dots off the diagonal through the bounded tensor store,
 *  everything else cell by cell, distances from the tile's flat @p norms. A template only over the
 *  cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_cross_store_f32_apple10_(nk_cross_metric_metal_t metric, thread tile_type_ &tile,
                                 constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                 uint side, threadgroup float const *norms) {
    bool const on_diagonal = arguments.upper_triangle != 0 && first_row + side > first_column;
    if (metric == nk_cross_dot_metal_k && !on_diagonal) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> c_cells(
            (device float *)arguments.c, dextents<int32_t, 2>(arguments.column_count, arguments.rows_end),
            array<int32_t, 2> {1, (int32_t)arguments.c_stride});
        auto c_tile = c_cells.slice(first_column, first_row);
        tile.store(c_tile);
        return;
    }
    device uint *c = (device uint *)arguments.c;
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + (uint)cell[0], row = first_row + (uint)cell[1];
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        c[row * arguments.c_stride + column] = nk_cross_output_f32_metal_(
            metric, nk_cross_cell_metal_(arguments, row, column), float(tile[index]), norms[row - first_row],
            norms[side + column - first_column]);
    }
}

/** Stores one tile of int sums: dots off the diagonal through the bounded tensor store, everything
 *  else cell by cell, distances from the tile's flat @p norms. A template only over the cooperative
 *  tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_cross_store_i32_apple10_(nk_cross_metric_metal_t metric, thread tile_type_ &tile,
                                 constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                 uint side, threadgroup uint const *norms) {
    bool const on_diagonal = arguments.upper_triangle != 0 && first_row + side > first_column;
    if (metric == nk_cross_dot_metal_k && !on_diagonal) {
        tensor<device int, dextents<int32_t, 2>, tensor_inline> c_cells(
            (device int *)arguments.c, dextents<int32_t, 2>(arguments.column_count, arguments.rows_end),
            array<int32_t, 2> {1, (int32_t)arguments.c_stride});
        auto c_tile = c_cells.slice(first_column, first_row);
        tile.store(c_tile);
        return;
    }
    device uint *c = (device uint *)arguments.c;
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + (uint)cell[0], row = first_row + (uint)cell[1];
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        c[row * arguments.c_stride + column] = nk_cross_output_integer_metal_(
            metric, nk_cross_cell_metal_(arguments, row, column), long(int(tile[index])), norms[row - first_row],
            norms[side + column - first_column]);
    }
}

/** The 4-byte word of a widened @p line from @p first_dimension, with @p dimensions_per_value
 *  values per byte and @p chunk_values per 16 bytes: whole inside the depth, a byte at a time
 *  across its end so no load passes a row's bytes, and zero past the depth or for a null line. */
inline uint4 nk_cross_widened_word_apple10_(device uchar const *line, uint first_dimension, uint depth,
                                            uint dimensions_per_value, uint chunk_values) {
    if (!line) return uint4(0);
    uint const left = first_dimension < depth ? depth - first_dimension : 0;
    device uchar const *bytes = line + first_dimension / dimensions_per_value;
    return left >= 4 * dimensions_per_value ? uint4(*(device uint const *)bytes, 0, 0, 0)
                                            : nk_tail_load_metal_(bytes, left * 16 / chunk_values);
}

/*  Each dtype's Neural Accelerator tile, beside the threadgroup memory its entries declare.
 *
 *  I8, U8, F16 and BF16 tiles are @b [64,64] tiles of C = A × Bᵀ, with B given row-major as
 *  @b [columns,depth], read by @c matmul2d straight from device memory. */

using nk_cross_shared_i8_apple10_t = nk_cross_shared_apple10_t;
void nk_cross_tile_i8_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_i8_apple10_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_i8_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device int8_t *a = (device int8_t *)arguments.a;
    device int8_t *b = (device int8_t *)arguments.b;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(arguments.depth, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(int8_t))});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(arguments.depth, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(int8_t))});
    auto a_tile = a_rows.slice(0, first_row);
    auto b_tile = b_columns.slice(0, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), int>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;
    multiply.run(a_tile, b_tile, tile);
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_i32_apple10_(metric, tile, arguments, first_row, first_column, side,
                                (threadgroup uint const *)&shared.norms[0][0]);
}

using nk_cross_shared_u8_apple10_t = nk_cross_shared_apple10_t;
void nk_cross_tile_u8_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_u8_apple10_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_u8_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device uchar *a = (device uchar *)arguments.a;
    device uchar *b = (device uchar *)arguments.b;
    tensor<device uchar, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(arguments.depth, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(uchar))});
    tensor<device uchar, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(arguments.depth, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(uchar))});
    auto a_tile = a_rows.slice(0, first_row);
    auto b_tile = b_columns.slice(0, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), int>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;
    multiply.run(a_tile, b_tile, tile);
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_i32_apple10_(metric, tile, arguments, first_row, first_column, side,
                                (threadgroup uint const *)&shared.norms[0][0]);
}

using nk_cross_shared_f16_apple10_t = nk_cross_shared_apple10_t;
void nk_cross_tile_f16_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_f16_apple10_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_f16_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device half *a = (device half *)arguments.a;
    device half *b = (device half *)arguments.b;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(arguments.depth, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(half))});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(arguments.depth, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(half))});
    auto a_tile = a_rows.slice(0, first_row);
    auto b_tile = b_columns.slice(0, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;
    multiply.run(a_tile, b_tile, tile);
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_f32_apple10_(metric, tile, arguments, first_row, first_column, side,
                                (threadgroup float const *)&shared.norms[0][0]);
}

using nk_cross_shared_bf16_apple10_t = nk_cross_shared_apple10_t;
void nk_cross_tile_bf16_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_bf16_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_bf16_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup,
                                         lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device bfloat *a = (device bfloat *)arguments.a;
    device bfloat *b = (device bfloat *)arguments.b;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(arguments.depth, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(bfloat))});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(arguments.depth, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(bfloat))});
    auto a_tile = a_rows.slice(0, first_row);
    auto b_tile = b_columns.slice(0, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;
    multiply.run(a_tile, b_tile, tile);
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float const *norms = (threadgroup float const *)&shared.norms[0][0];
    nk_cross_store_f32_apple10_(metric, tile, arguments, first_row, first_column, side, norms);
    if (metric != nk_cross_dot_metal_k)
        nk_cross_rescan_cells_bf16_metal_(metric, arguments, norms, norms + side, side, first_row, first_column,
                                          thread_index, lane, nk_cross_simdgroups_apple10_k * 32);
}

/*  The 8-, 6- and 4-bit float tiles are @b [64,64] tiles over formats @c matmul2d cannot read,
 *  widened to @c half 64 dimensions at a time through staged threadgroup tiles, accumulated in
 *  @c float. Staging zero-pads past the last row, column and dimension, so every step multiplies
 *  full static tiles and @c matmul2d checks no bounds. Each thread widens aligned 4-byte words, and
 *  consecutive threads read consecutive words of one row. */

using nk_cross_shared_e4m3_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e4m3_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e4m3_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint per_value = nk::e4m3_t::dimensions_per_value, chunk_values = nk::e4m3_t::chunk_values;
    constexpr uint words_per_line = side / 4 / per_value;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal, group-uniform
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_e4m3_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup,
                                         lane);

    constexpr auto descriptor = matmul2d_descriptor(side, side, side, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, side, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, side, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, side, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;

    for (uint depth_start = 0; depth_start < arguments.depth; depth_start += side) {
        for (uint word = thread_index; word < side * words_per_line; word += threads) {
            uint const line = word / words_per_line,
                       first_dimension = depth_start + word % words_per_line * 4 * per_value;
            uint const row = first_row + line, column = first_column + line;
            uint4 const a_words = nk_cross_widened_word_apple10_(
                row < arguments.rows_end ? a + row * arguments.a_stride : nullptr, first_dimension, arguments.depth,
                per_value, chunk_values);
            uint4 const b_words = nk_cross_widened_word_apple10_(
                column < arguments.column_count ? b + column * arguments.b_stride : nullptr, first_dimension,
                arguments.depth, per_value, chunk_values);
            threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_dimension - depth_start];
            threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_dimension - depth_start];
            for (uint part = 0; part != per_value; ++part)
                a_quads[part] = nk::e4m3_t::quad(a_words, part), b_quads[part] = nk::e4m3_t::quad(b_words, part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_f32_apple10_(metric, tile, arguments, first_row, first_column, side,
                                (threadgroup float const *)&shared.norms[0][0]);
}

using nk_cross_shared_e5m2_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e5m2_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e5m2_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint per_value = nk::e5m2_t::dimensions_per_value, chunk_values = nk::e5m2_t::chunk_values;
    constexpr uint words_per_line = side / 4 / per_value;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal, group-uniform
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_e5m2_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup,
                                         lane);

    constexpr auto descriptor = matmul2d_descriptor(side, side, side, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, side, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, side, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, side, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;

    for (uint depth_start = 0; depth_start < arguments.depth; depth_start += side) {
        for (uint word = thread_index; word < side * words_per_line; word += threads) {
            uint const line = word / words_per_line,
                       first_dimension = depth_start + word % words_per_line * 4 * per_value;
            uint const row = first_row + line, column = first_column + line;
            uint4 const a_words = nk_cross_widened_word_apple10_(
                row < arguments.rows_end ? a + row * arguments.a_stride : nullptr, first_dimension, arguments.depth,
                per_value, chunk_values);
            uint4 const b_words = nk_cross_widened_word_apple10_(
                column < arguments.column_count ? b + column * arguments.b_stride : nullptr, first_dimension,
                arguments.depth, per_value, chunk_values);
            threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_dimension - depth_start];
            threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_dimension - depth_start];
            for (uint part = 0; part != per_value; ++part)
                a_quads[part] = nk::e5m2_t::quad(a_words, part), b_quads[part] = nk::e5m2_t::quad(b_words, part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_f32_apple10_(metric, tile, arguments, first_row, first_column, side,
                                (threadgroup float const *)&shared.norms[0][0]);
}

using nk_cross_shared_e3m2_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e3m2_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e3m2_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint per_value = nk::e3m2_t::dimensions_per_value, chunk_values = nk::e3m2_t::chunk_values;
    constexpr uint words_per_line = side / 4 / per_value;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal, group-uniform
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_e3m2_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup,
                                         lane);

    constexpr auto descriptor = matmul2d_descriptor(side, side, side, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, side, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, side, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, side, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;

    for (uint depth_start = 0; depth_start < arguments.depth; depth_start += side) {
        for (uint word = thread_index; word < side * words_per_line; word += threads) {
            uint const line = word / words_per_line,
                       first_dimension = depth_start + word % words_per_line * 4 * per_value;
            uint const row = first_row + line, column = first_column + line;
            uint4 const a_words = nk_cross_widened_word_apple10_(
                row < arguments.rows_end ? a + row * arguments.a_stride : nullptr, first_dimension, arguments.depth,
                per_value, chunk_values);
            uint4 const b_words = nk_cross_widened_word_apple10_(
                column < arguments.column_count ? b + column * arguments.b_stride : nullptr, first_dimension,
                arguments.depth, per_value, chunk_values);
            threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_dimension - depth_start];
            threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_dimension - depth_start];
            for (uint part = 0; part != per_value; ++part)
                a_quads[part] = nk::e3m2_t::quad(a_words, part), b_quads[part] = nk::e3m2_t::quad(b_words, part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_f32_apple10_(metric, tile, arguments, first_row, first_column, side,
                                (threadgroup float const *)&shared.norms[0][0]);
}

using nk_cross_shared_e2m3_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e2m3_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e2m3_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint per_value = nk::e2m3_t::dimensions_per_value, chunk_values = nk::e2m3_t::chunk_values;
    constexpr uint words_per_line = side / 4 / per_value;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal, group-uniform
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_e2m3_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup,
                                         lane);

    constexpr auto descriptor = matmul2d_descriptor(side, side, side, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, side, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, side, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, side, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;

    for (uint depth_start = 0; depth_start < arguments.depth; depth_start += side) {
        for (uint word = thread_index; word < side * words_per_line; word += threads) {
            uint const line = word / words_per_line,
                       first_dimension = depth_start + word % words_per_line * 4 * per_value;
            uint const row = first_row + line, column = first_column + line;
            uint4 const a_words = nk_cross_widened_word_apple10_(
                row < arguments.rows_end ? a + row * arguments.a_stride : nullptr, first_dimension, arguments.depth,
                per_value, chunk_values);
            uint4 const b_words = nk_cross_widened_word_apple10_(
                column < arguments.column_count ? b + column * arguments.b_stride : nullptr, first_dimension,
                arguments.depth, per_value, chunk_values);
            threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_dimension - depth_start];
            threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_dimension - depth_start];
            for (uint part = 0; part != per_value; ++part)
                a_quads[part] = nk::e2m3_t::quad(a_words, part), b_quads[part] = nk::e2m3_t::quad(b_words, part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_f32_apple10_(metric, tile, arguments, first_row, first_column, side,
                                (threadgroup float const *)&shared.norms[0][0]);
}

using nk_cross_shared_e2m1_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e2m1_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e2m1_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint per_value = nk::e2m1x2_t::dimensions_per_value, chunk_values = nk::e2m1x2_t::chunk_values;
    constexpr uint words_per_line = side / 4 / per_value;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal, group-uniform
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_e2m1_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup,
                                         lane);

    constexpr auto descriptor = matmul2d_descriptor(side, side, side, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, side, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, side, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, side, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;

    for (uint depth_start = 0; depth_start < arguments.depth; depth_start += side) {
        for (uint word = thread_index; word < side * words_per_line; word += threads) {
            uint const line = word / words_per_line,
                       first_dimension = depth_start + word % words_per_line * 4 * per_value;
            uint const row = first_row + line, column = first_column + line;
            uint4 const a_words = nk_cross_widened_word_apple10_(
                row < arguments.rows_end ? a + row * arguments.a_stride : nullptr, first_dimension, arguments.depth,
                per_value, chunk_values);
            uint4 const b_words = nk_cross_widened_word_apple10_(
                column < arguments.column_count ? b + column * arguments.b_stride : nullptr, first_dimension,
                arguments.depth, per_value, chunk_values);
            threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_dimension - depth_start];
            threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_dimension - depth_start];
            for (uint part = 0; part != per_value; ++part)
                a_quads[part] = nk::e2m1x2_t::quad(a_words, part), b_quads[part] = nk::e2m1x2_t::quad(b_words, part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_f32_apple10_(metric, tile, arguments, first_row, first_column, side,
                                (threadgroup float const *)&shared.norms[0][0]);
}

/*  The 4-bit integer tiles, @p side_ on a side, their only template parameter, as @c matmul2d
 *  takes tile extents at compile time: A widened to bytes 64 dimensions at a time, B staged as
 *  stored where @c matmul2d reads nibble pairs, and widened like A where it cannot. */

template <uint side_>
void nk_cross_i4_tile_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup uchar (*a_stage_bytes)[64],
                               threadgroup uchar (*b_stage_bytes)[nk_cross_int4_pitch_apple10_k],
                               threadgroup uint *norms, uint2 group, uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = side_, step = 64, threads = nk_cross_simdgroups_apple10_k * 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup int8_t (*a_stage)[step] = (threadgroup int8_t (*)[step])a_stage_bytes;
    threadgroup nk_i4_storage_apple10_t(*b_stage)[nk_cross_int4_pitch_apple10_k] =
        (threadgroup nk_i4_storage_apple10_t(*)[nk_cross_int4_pitch_apple10_k])b_stage_bytes;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_i4_apple10_(arguments, first_row, first_column, side, norms, simdgroup, lane);
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    tensor<threadgroup int8_t, extents<int32_t, step, side>, tensor_inline> a_tile(&a_stage[0][0],
                                                                                   extents<int32_t, step, side>());
    using packed_tensor_t = tensor<threadgroup nk_i4_operand_apple10_t, extents<int32_t, step, side>, tensor_inline>;
    packed_tensor_t b_tile(&b_stage[0][0], extents<int32_t, step, side>(),
                           array<int32_t, 2> {1, nk_cross_int4_native_apple10_k ? 2 * nk_cross_int4_pitch_apple10_k
                                                                                : nk_cross_int4_pitch_apple10_k});
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), int>();
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;
    for (uint depth_start = 0; depth_start < arguments.depth; depth_start += step) {
        for (uint cell = thread_index; cell < side * step; cell += threads) {
            uint const line = cell / step, offset = cell % step, dimension = depth_start + (offset ^ 1);
            uint const row = first_row + line;
            // Metal reads the low nibble first, so permute A's adjacent dimensions to match B.
            a_stage[line][offset] = row < arguments.rows_end && dimension < arguments.depth
                                        ? int8_t(nk_i4_load_i32_metal_(a + row * arguments.a_stride, dimension))
                                        : int8_t(0);
            if constexpr (!nk_cross_int4_native_apple10_k) {
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && dimension < arguments.depth
                                            ? int8_t(nk_i4_load_i32_metal_(b + column * arguments.b_stride, dimension))
                                            : int8_t(0);
            }
        }
        if constexpr (nk_cross_int4_native_apple10_k)
            for (uint cell = thread_index; cell < side * step / 2; cell += threads) {
                uint const line = cell / (step / 2), offset = cell % (step / 2), byte = depth_start / 2 + offset;
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && byte < arguments.depth / 2
                                            ? b[column * arguments.b_stride + byte]
                                            : uchar(0);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_i32_apple10_(metric, tile, arguments, first_row, first_column, side, norms);
}

template <uint side_>
void nk_cross_u4_tile_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup uchar (*a_stage_bytes)[64],
                               threadgroup uchar (*b_stage_bytes)[nk_cross_int4_pitch_apple10_k],
                               threadgroup uint *norms, uint2 group, uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = side_, step = 64, threads = nk_cross_simdgroups_apple10_k * 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup uchar(*a_stage)[step] = (threadgroup uchar(*)[step])a_stage_bytes;
    threadgroup nk_u4_storage_apple10_t(*b_stage)[nk_cross_int4_pitch_apple10_k] =
        (threadgroup nk_u4_storage_apple10_t(*)[nk_cross_int4_pitch_apple10_k])b_stage_bytes;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_u4_apple10_(arguments, first_row, first_column, side, norms, simdgroup, lane);
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    tensor<threadgroup uchar, extents<int32_t, step, side>, tensor_inline> a_tile(&a_stage[0][0],
                                                                                  extents<int32_t, step, side>());
    using packed_tensor_t = tensor<threadgroup nk_u4_operand_apple10_t, extents<int32_t, step, side>, tensor_inline>;
    packed_tensor_t b_tile(&b_stage[0][0], extents<int32_t, step, side>(),
                           array<int32_t, 2> {1, nk_cross_int4_native_apple10_k ? 2 * nk_cross_int4_pitch_apple10_k
                                                                                : nk_cross_int4_pitch_apple10_k});
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), int>();
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;
    for (uint depth_start = 0; depth_start < arguments.depth; depth_start += step) {
        for (uint cell = thread_index; cell < side * step; cell += threads) {
            uint const line = cell / step, offset = cell % step, dimension = depth_start + (offset ^ 1);
            uint const row = first_row + line;
            // Metal reads the low nibble first, so permute A's adjacent dimensions to match B.
            a_stage[line][offset] = row < arguments.rows_end && dimension < arguments.depth
                                        ? uchar(nk_u4_load_u32_metal_(a + row * arguments.a_stride, dimension))
                                        : uchar(0);
            if constexpr (!nk_cross_int4_native_apple10_k) {
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && dimension < arguments.depth
                                            ? uchar(nk_u4_load_u32_metal_(b + column * arguments.b_stride, dimension))
                                            : uchar(0);
            }
        }
        if constexpr (nk_cross_int4_native_apple10_k)
            for (uint cell = thread_index; cell < side * step / 2; cell += threads) {
                uint const line = cell / (step / 2), offset = cell % (step / 2), byte = depth_start / 2 + offset;
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && byte < arguments.depth / 2
                                            ? b[column * arguments.b_stride + byte]
                                            : uchar(0);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_i32_apple10_(metric, tile, arguments, first_row, first_column, side, norms);
}

using nk_cross_shared_i4_apple10_t = nk_cross_int4_shared_apple10_t;
void nk_cross_tile_i4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_i4_apple10_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_i4_tile_apple10_<nk_cross_tile_apple10_k>(metric, arguments, shared.a_stage, shared.b_stage,
                                                       &shared.norms[0][0], group, thread_index, simdgroup, lane);
}

using nk_cross_shared_u4_apple10_t = nk_cross_int4_shared_apple10_t;
void nk_cross_tile_u4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_u4_apple10_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_u4_tile_apple10_<nk_cross_tile_apple10_k>(metric, arguments, shared.a_stage, shared.b_stage,
                                                       &shared.norms[0][0], group, thread_index, simdgroup, lane);
}

using nk_cross_shared_small_i4_apple10_t = nk_cross_small_int4_shared_apple10_t;
void nk_cross_tile_small_i4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                     threadgroup nk_cross_shared_small_i4_apple10_t &shared, uint2 group,
                                     uint thread_index, uint simdgroup, uint lane) {
    nk_cross_i4_tile_apple10_<32>(metric, arguments, shared.a_stage, shared.b_stage, &shared.norms[0][0], group,
                                  thread_index, simdgroup, lane);
}

using nk_cross_shared_small_u4_apple10_t = nk_cross_small_int4_shared_apple10_t;
void nk_cross_tile_small_u4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                     threadgroup nk_cross_shared_small_u4_apple10_t &shared, uint2 group,
                                     uint thread_index, uint simdgroup, uint lane) {
    nk_cross_u4_tile_apple10_<32>(metric, arguments, shared.a_stage, shared.b_stage, &shared.norms[0][0], group,
                                  thread_index, simdgroup, lane);
}

/** Adds one block's tile of dots into a thread's @p sums, times their UE8M0 block scales. A
 *  template only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_cross_accumulate_scaled_ue8m0_apple10_(thread tile_type_ &tile, constant nk_cross_arguments_metal_t &arguments,
                                               uint first_row, uint first_column, uint block,
                                               thread nk_cross_scaled_sum_metal_t *sums) {
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + uint(cell[0]), row = first_row + uint(cell[1]);
        if (row < arguments.rows_end && column < arguments.column_count)
            nk_cross_scaled_block_add_ue8m0_metal_(sums[index], tile[index],
                                                   a_scales[row * arguments.a_scales_stride + block],
                                                   b_scales[column * arguments.b_scales_stride + block]);
    }
}

/** Adds one block's tile of dots into a thread's @p sums, their UE4M3 block scales applied as they
 *  staged. A template only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_cross_accumulate_scaled_ue4m3_apple10_(thread tile_type_ &tile, constant nk_cross_arguments_metal_t &arguments,
                                               uint first_row, uint first_column,
                                               thread nk_cross_scaled_sum_metal_t *sums) {
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + uint(cell[0]), row = first_row + uint(cell[1]);
        if (row < arguments.rows_end && column < arguments.column_count)
            nk_cross_scaled_block_add_ue4m3_metal_(sums[index], tile[index], 0x38, 0x38);
    }
}

/** Stores a thread's scaled @p sums times the tensor scales' @p tensor_product, or their
 *  distances from the tile's flat @p norms, as a template only over the cooperative tensor type
 *  that @c matmul2d returns. */
template <typename tile_type_>
void nk_cross_scaled_store_apple10_(nk_cross_metric_metal_t metric, thread tile_type_ &tile,
                                    constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                    thread nk_cross_scaled_sum_metal_t const *sums, uint tensor_product,
                                    threadgroup float const *norms) {
    constexpr uint side = nk_cross_scaled_tile_apple10_k;
    device uint *c = (device uint *)arguments.c;
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + uint(cell[0]), row = first_row + uint(cell[1]);
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        c[row * arguments.c_stride + column] = nk_cross_output_f32_metal_(
            metric, nk_cross_cell_metal_(arguments, row, column),
            nk_cross_scaled_dot_metal_(sums[index], tensor_product), norms[row - first_row],
            norms[side + column - first_column]);
    }
}

/*  Each block-scaled dtype's @b [32,32] tile, a block at a time; a distance tile's norms run
 *  sequentially per row, after the diagonal exit. */

using nk_cross_shared_mxfp8e4m3_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp8e4m3_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                      threadgroup nk_cross_shared_mxfp8e4m3_apple10_t &shared, uint2 group,
                                      uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_scaled_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint block_dimensions = 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    float const a_tensor = nk_cross_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_cross_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup half(*a_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.a_stage;
    threadgroup half(*b_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.b_stage;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_mxfp8e4m3_metal_(arguments, group, thread_index, a_tensor, b_tensor, side,
                                               &shared.norms[0][0]);
    constexpr auto descriptor = matmul2d_descriptor(side, side, block_dimensions, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, block_dimensions, side>, tensor_inline>;
    stage_tensor_t a_tile(&a_stage[0][0], extents<int32_t, block_dimensions, side>()),
        b_tile(&b_stage[0][0], extents<int32_t, block_dimensions, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
    nk_cross_scaled_sum_metal_t sums[side * side / threads];
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) sums[index] = {float2(0), 0};
    for (uint block = 0; block != arguments.depth / block_dimensions; ++block) {
        for (uint cell = thread_index; cell < side * block_dimensions; cell += threads) {
            uint const line = cell / block_dimensions, offset = cell % block_dimensions;
            uint const row = first_row + line, column = first_column + line;
            uint const dimension = block * block_dimensions + offset;
            a_stage[line][offset] = row < arguments.rows_end
                                        ? half(nk_e4m3_load_f32_metal_(a + row * arguments.a_stride, dimension))
                                        : half(0);
            b_stage[line][offset] = column < arguments.column_count
                                        ? half(nk_e4m3_load_f32_metal_(b + column * arguments.b_stride, dimension))
                                        : half(0);
        }
        for (uint16_t index = 0; index < tile.get_capacity(); ++index)
            if (tile.is_valid_element(index)) tile[index] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        nk_cross_accumulate_scaled_ue8m0_apple10_(tile, arguments, first_row, first_column, block, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    nk_cross_scaled_store_apple10_(metric, tile, arguments, first_row, first_column, sums,
                                   nk_cross_tensor_product_metal_(a_tensor, b_tensor), &shared.norms[0][0]);
}

using nk_cross_shared_mxfp8e5m2_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp8e5m2_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                      threadgroup nk_cross_shared_mxfp8e5m2_apple10_t &shared, uint2 group,
                                      uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_scaled_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint block_dimensions = 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    float const a_tensor = nk_cross_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_cross_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup half(*a_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.a_stage;
    threadgroup half(*b_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.b_stage;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_mxfp8e5m2_metal_(arguments, group, thread_index, a_tensor, b_tensor, side,
                                               &shared.norms[0][0]);
    constexpr auto descriptor = matmul2d_descriptor(side, side, block_dimensions, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, block_dimensions, side>, tensor_inline>;
    stage_tensor_t a_tile(&a_stage[0][0], extents<int32_t, block_dimensions, side>()),
        b_tile(&b_stage[0][0], extents<int32_t, block_dimensions, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
    nk_cross_scaled_sum_metal_t sums[side * side / threads];
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) sums[index] = {float2(0), 0};
    for (uint block = 0; block != arguments.depth / block_dimensions; ++block) {
        for (uint cell = thread_index; cell < side * block_dimensions; cell += threads) {
            uint const line = cell / block_dimensions, offset = cell % block_dimensions;
            uint const row = first_row + line, column = first_column + line;
            uint const dimension = block * block_dimensions + offset;
            a_stage[line][offset] = row < arguments.rows_end
                                        ? half(nk_e5m2_load_f32_metal_(a + row * arguments.a_stride, dimension))
                                        : half(0);
            b_stage[line][offset] = column < arguments.column_count
                                        ? half(nk_e5m2_load_f32_metal_(b + column * arguments.b_stride, dimension))
                                        : half(0);
        }
        for (uint16_t index = 0; index < tile.get_capacity(); ++index)
            if (tile.is_valid_element(index)) tile[index] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        nk_cross_accumulate_scaled_ue8m0_apple10_(tile, arguments, first_row, first_column, block, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    nk_cross_scaled_store_apple10_(metric, tile, arguments, first_row, first_column, sums,
                                   nk_cross_tensor_product_metal_(a_tensor, b_tensor), &shared.norms[0][0]);
}

using nk_cross_shared_mxfp6e2m3_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp6e2m3_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                      threadgroup nk_cross_shared_mxfp6e2m3_apple10_t &shared, uint2 group,
                                      uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_scaled_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint block_dimensions = 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    float const a_tensor = nk_cross_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_cross_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup half(*a_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.a_stage;
    threadgroup half(*b_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.b_stage;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_mxfp6e2m3_metal_(arguments, group, thread_index, a_tensor, b_tensor, side,
                                               &shared.norms[0][0]);
    constexpr auto descriptor = matmul2d_descriptor(side, side, block_dimensions, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, block_dimensions, side>, tensor_inline>;
    stage_tensor_t a_tile(&a_stage[0][0], extents<int32_t, block_dimensions, side>()),
        b_tile(&b_stage[0][0], extents<int32_t, block_dimensions, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
    nk_cross_scaled_sum_metal_t sums[side * side / threads];
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) sums[index] = {float2(0), 0};
    for (uint block = 0; block != arguments.depth / block_dimensions; ++block) {
        for (uint cell = thread_index; cell < side * block_dimensions; cell += threads) {
            uint const line = cell / block_dimensions, offset = cell % block_dimensions;
            uint const row = first_row + line, column = first_column + line;
            uint const dimension = block * block_dimensions + offset;
            a_stage[line][offset] = row < arguments.rows_end
                                        ? half(nk_e2m3_load_f32_metal_(a + row * arguments.a_stride, dimension))
                                        : half(0);
            b_stage[line][offset] = column < arguments.column_count
                                        ? half(nk_e2m3_load_f32_metal_(b + column * arguments.b_stride, dimension))
                                        : half(0);
        }
        for (uint16_t index = 0; index < tile.get_capacity(); ++index)
            if (tile.is_valid_element(index)) tile[index] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        nk_cross_accumulate_scaled_ue8m0_apple10_(tile, arguments, first_row, first_column, block, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    nk_cross_scaled_store_apple10_(metric, tile, arguments, first_row, first_column, sums,
                                   nk_cross_tensor_product_metal_(a_tensor, b_tensor), &shared.norms[0][0]);
}

using nk_cross_shared_mxfp6e3m2_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp6e3m2_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                      threadgroup nk_cross_shared_mxfp6e3m2_apple10_t &shared, uint2 group,
                                      uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_scaled_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint block_dimensions = 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    float const a_tensor = nk_cross_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_cross_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup half(*a_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.a_stage;
    threadgroup half(*b_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.b_stage;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_mxfp6e3m2_metal_(arguments, group, thread_index, a_tensor, b_tensor, side,
                                               &shared.norms[0][0]);
    constexpr auto descriptor = matmul2d_descriptor(side, side, block_dimensions, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, block_dimensions, side>, tensor_inline>;
    stage_tensor_t a_tile(&a_stage[0][0], extents<int32_t, block_dimensions, side>()),
        b_tile(&b_stage[0][0], extents<int32_t, block_dimensions, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
    nk_cross_scaled_sum_metal_t sums[side * side / threads];
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) sums[index] = {float2(0), 0};
    for (uint block = 0; block != arguments.depth / block_dimensions; ++block) {
        for (uint cell = thread_index; cell < side * block_dimensions; cell += threads) {
            uint const line = cell / block_dimensions, offset = cell % block_dimensions;
            uint const row = first_row + line, column = first_column + line;
            uint const dimension = block * block_dimensions + offset;
            a_stage[line][offset] = row < arguments.rows_end
                                        ? half(nk_e3m2_load_f32_metal_(a + row * arguments.a_stride, dimension))
                                        : half(0);
            b_stage[line][offset] = column < arguments.column_count
                                        ? half(nk_e3m2_load_f32_metal_(b + column * arguments.b_stride, dimension))
                                        : half(0);
        }
        for (uint16_t index = 0; index < tile.get_capacity(); ++index)
            if (tile.is_valid_element(index)) tile[index] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        nk_cross_accumulate_scaled_ue8m0_apple10_(tile, arguments, first_row, first_column, block, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    nk_cross_scaled_store_apple10_(metric, tile, arguments, first_row, first_column, sums,
                                   nk_cross_tensor_product_metal_(a_tensor, b_tensor), &shared.norms[0][0]);
}

using nk_cross_shared_mxfp4_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                  threadgroup nk_cross_shared_mxfp4_apple10_t &shared, uint2 group, uint thread_index,
                                  uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_scaled_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint block_dimensions = 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    float const a_tensor = nk_cross_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_cross_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup half(*a_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.a_stage;
    threadgroup half(*b_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.b_stage;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_mxfp4_metal_(arguments, group, thread_index, a_tensor, b_tensor, side,
                                           &shared.norms[0][0]);
    constexpr auto descriptor = matmul2d_descriptor(side, side, block_dimensions, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, block_dimensions, side>, tensor_inline>;
    stage_tensor_t a_tile(&a_stage[0][0], extents<int32_t, block_dimensions, side>()),
        b_tile(&b_stage[0][0], extents<int32_t, block_dimensions, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
    nk_cross_scaled_sum_metal_t sums[side * side / threads];
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) sums[index] = {float2(0), 0};
    for (uint block = 0; block != arguments.depth / block_dimensions; ++block) {
        for (uint cell = thread_index; cell < side * block_dimensions; cell += threads) {
            uint const line = cell / block_dimensions, offset = cell % block_dimensions;
            uint const row = first_row + line, column = first_column + line;
            uint const dimension = block * block_dimensions + offset;
            a_stage[line][offset] = row < arguments.rows_end
                                        ? half(nk_e2m1_load_f32_metal_(a + row * arguments.a_stride, dimension))
                                        : half(0);
            b_stage[line][offset] = column < arguments.column_count
                                        ? half(nk_e2m1_load_f32_metal_(b + column * arguments.b_stride, dimension))
                                        : half(0);
        }
        for (uint16_t index = 0; index < tile.get_capacity(); ++index)
            if (tile.is_valid_element(index)) tile[index] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        nk_cross_accumulate_scaled_ue8m0_apple10_(tile, arguments, first_row, first_column, block, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    nk_cross_scaled_store_apple10_(metric, tile, arguments, first_row, first_column, sums,
                                   nk_cross_tensor_product_metal_(a_tensor, b_tensor), &shared.norms[0][0]);
}

using nk_cross_shared_nvfp4_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_nvfp4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                  threadgroup nk_cross_shared_nvfp4_apple10_t &shared, uint2 group, uint thread_index,
                                  uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_scaled_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint block_dimensions = 16;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_cross_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_cross_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup half(*a_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.a_stage;
    threadgroup half(*b_stage)[block_dimensions] = (threadgroup half(*)[block_dimensions])shared.b_stage;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_nvfp4_metal_(arguments, group, thread_index, a_tensor, b_tensor, side,
                                           &shared.norms[0][0]);
    constexpr auto descriptor = matmul2d_descriptor(side, side, block_dimensions, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, block_dimensions, side>, tensor_inline>;
    stage_tensor_t a_tile(&a_stage[0][0], extents<int32_t, block_dimensions, side>()),
        b_tile(&b_stage[0][0], extents<int32_t, block_dimensions, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
    nk_cross_scaled_sum_metal_t sums[side * side / threads];
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) sums[index] = {float2(0), 0};
    for (uint block = 0; block != arguments.depth / block_dimensions; ++block) {
        for (uint cell = thread_index; cell < side * block_dimensions; cell += threads) {
            uint const line = cell / block_dimensions, offset = cell % block_dimensions;
            uint const row = first_row + line, column = first_column + line;
            uint const dimension = block * block_dimensions + offset;
            a_stage[line][offset] =
                row < arguments.rows_end
                    ? half(nk_e2m1_load_f32_metal_(a + row * arguments.a_stride, dimension)) *
                          half(as_type<float>(nk_e4m3_to_f32_metal_(a_scales[row * arguments.a_scales_stride + block])))
                    : half(0);
            b_stage[line][offset] = column < arguments.column_count
                                        ? half(nk_e2m1_load_f32_metal_(b + column * arguments.b_stride, dimension)) *
                                              half(as_type<float>(nk_e4m3_to_f32_metal_(
                                                  b_scales[column * arguments.b_scales_stride + block])))
                                        : half(0);
        }
        for (uint16_t index = 0; index < tile.get_capacity(); ++index)
            if (tile.is_valid_element(index)) tile[index] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        nk_cross_accumulate_scaled_ue4m3_apple10_(tile, arguments, first_row, first_column, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    nk_cross_scaled_store_apple10_(metric, tile, arguments, first_row, first_column, sums,
                                   nk_cross_tensor_product_metal_(a_tensor, b_tensor), &shared.norms[0][0]);
}

#pragma region Kernels

nk_define_cross_tile_metal_(dot, i8, apple10)
nk_define_cross_tile_metal_(dot, u8, apple10)
nk_define_cross_tile_metal_(dot, f16, apple10)
nk_define_cross_tile_metal_(dot, bf16, apple10)
nk_define_cross_tile_metal_(dot, e4m3, apple10)
nk_define_cross_tile_metal_(dot, e5m2, apple10)
nk_define_cross_tile_metal_(dot, e3m2, apple10)
nk_define_cross_tile_metal_(dot, e2m3, apple10)
nk_define_cross_tile_metal_(dot, e2m1, apple10)
nk_define_cross_tile_metal_(dot, mxfp8e4m3, apple10)
nk_define_cross_tile_metal_(dot, mxfp8e5m2, apple10)
nk_define_cross_tile_metal_(dot, mxfp6e2m3, apple10)
nk_define_cross_tile_metal_(dot, mxfp6e3m2, apple10)
nk_define_cross_tile_metal_(dot, mxfp4, apple10)
nk_define_cross_tile_metal_(dot, nvfp4, apple10)
nk_define_cross_tile_metal_(dot, i4, apple10)
nk_define_cross_tile_metal_(dot, u4, apple10)
nk_define_cross_tile_metal_(dot, small_i4, apple10)
nk_define_cross_tile_metal_(dot, small_u4, apple10)

#pragma endregion Kernels
