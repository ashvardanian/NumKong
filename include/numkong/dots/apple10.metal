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
 *  the pack runs.
 */
#include <metal_tensor> // `tensor`

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> // `mpp::tensor_ops`

using namespace mpp::tensor_ops;

/** Side of the output tile one threadgroup owns, and the depth one widened step stages. */
constant uint nk_dots_tile_apple10_k = 64;
static_assert(nk_dots_tile_apple10_k == nk_dots_tile_metal_k, "unscaled kernels share the launch tile size");

/** Simdgroups of one threadgroup, which every tile's @c matmul2d spans. */
constant uint nk_dots_simdgroups_apple10_k = 4;

#if __HAVE_INT4B_FORMAT_TYPE__
using nk_i4_operand_apple10_t = int4b_format;
using nk_u4_operand_apple10_t = uint4b_format;
using nk_i4_storage_apple10_t = uchar;
using nk_u4_storage_apple10_t = uchar;
constant uint nk_dots_int4_pitch_apple10_k = 128;
constant bool nk_dots_int4_native_apple10_k = true;
#else
using nk_i4_operand_apple10_t = int8_t;
using nk_u4_operand_apple10_t = uchar;
using nk_i4_storage_apple10_t = int8_t;
using nk_u4_storage_apple10_t = uchar;
constant uint nk_dots_int4_pitch_apple10_k = 64;
constant bool nk_dots_int4_native_apple10_k = false;
#endif

/** Bytes of a slab @c matmul2d reads straight from device memory, so a cut piece starts on one. */
constant uint nk_dots_direct_slab_bytes_apple10_k = 64;

/** Threadgroup memory of a tile @c matmul2d reads straight from device memory: its norms. */
struct nk_dots_shared_apple10_t {
    uint norms[2][nk_dots_tile_apple10_k];
};

/** Depth of one widened step: 32 keeps a tile's staging at 8 KB, so more tiles stay resident. */
constant uint nk_dots_widened_step_apple10_k = 32;

/** Threadgroup memory of a widened tile: one step of A and of B as @c half, and the norms. */
struct nk_dots_widened_shared_apple10_t {
    alignas(16) half a_stage[nk_dots_tile_apple10_k][nk_dots_widened_step_apple10_k];
    alignas(16) half b_stage[nk_dots_tile_apple10_k][nk_dots_widened_step_apple10_k];
    uint norms[2][nk_dots_tile_apple10_k];
};

/** Threadgroup memory of a 4-bit tile: one step of A widened to bytes, of B as stored, and the
 *  tile's norms. */
struct nk_dots_int4_shared_apple10_t {
    uchar a_stage[nk_dots_tile_apple10_k][64];
    alignas(128) uchar b_stage[nk_dots_tile_apple10_k][nk_dots_int4_pitch_apple10_k];
    uint norms[2][nk_dots_tile_apple10_k];
};

/** Threadgroup memory of a 4-bit tile of side 32, which small outputs launch to fill the GPU. */
struct nk_dots_small_int4_shared_apple10_t {
    uchar a_stage[32][64];
    alignas(128) uchar b_stage[32][nk_dots_int4_pitch_apple10_k];
    uint norms[2][32];
};

/** Threadgroup memory of an MX tile: one step of A and of B as @c bfloat, the norms, and the
 *  tile's rebasing. */
struct nk_dots_rebased_shared_apple10_t {
    alignas(16) bfloat a_stage[nk_dots_tile_apple10_k][nk_dots_widened_step_apple10_k];
    alignas(16) bfloat b_stage[nk_dots_tile_apple10_k][nk_dots_widened_step_apple10_k];
    uint norms[2][nk_dots_tile_apple10_k];
    nk_dots_rebase_metal_t rebase;
};

/** The GPU address of norm line @p line of an in-band tile @p side on a side, its rows of A and
 *  then for a Gram matrix its columns of B, or 0 past the matrix. */
inline ulong nk_dots_norm_line_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                        uint first_column, uint side, uint line) {
    uint const operand = line / side, vector = (operand ? first_column : first_row) + line % side;
    if (vector >= (operand ? arguments.column_count : arguments.rows_end)) return 0;
    return operand ? arguments.b + vector * arguments.b_stride : arguments.a + vector * arguments.a_stride;
}

/** Copies a packed B's column norms, after its rows of codes, into the tile's flat @p norms. */
inline void nk_dots_packed_norms_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_column,
                                          uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    device uint const *packed_norms = (device uint const *)((device uchar const *)arguments.b +
                                                            arguments.column_count * arguments.b_stride);
    for (uint index = simdgroup * 32 + lane; index < side; index += nk_dots_simdgroups_apple10_k * 32)
        norms[side + index] = first_column + index < arguments.column_count ? packed_norms[first_column + index] : 0;
}

/* Each dtype's norms of an in-band tile's rows of A, and for a Gram matrix of its columns of B, one
 *  simdgroup per line through its lane sum of squares, as the pack sums them, while a packed B's
 *  come from its pack. The caller's barrier then publishes them to the whole threadgroup. */

void nk_dots_row_norms_i8_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                   uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        uint const norm = address ? simd_sum(nk_dots_sumsq_lane_i8_metal_(address, arguments.depth, lane, nullptr, 1))
                                  : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_u8_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                   uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        uint const norm = address ? simd_sum(nk_dots_sumsq_lane_u8_metal_(address, arguments.depth, lane, nullptr, 1))
                                  : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_i4_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                   uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        uint const norm = address ? simd_sum(nk_dots_sumsq_lane_i4_metal_(address, arguments.depth, lane, nullptr, 1))
                                  : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_u4_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                   uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        uint const norm = address ? simd_sum(nk_dots_sumsq_lane_u4_metal_(address, arguments.depth, lane, nullptr, 1))
                                  : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_f16_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                    uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? simd_sum(nk_dots_sumsq_lane_f16_metal_(address, arguments.depth, lane, nullptr, 1))
                                   : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_bf16_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                     uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address ? nk_dots_sumsq_recomputed_bf16_metal_(address, arguments.depth, lane, nullptr, 1)
                                   : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_e4m3_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                     uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address
                               ? simd_sum(nk_dots_sumsq_lane_e4m3_metal_(address, arguments.depth, lane, nullptr, 1))
                               : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_e5m2_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                     uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address
                               ? simd_sum(nk_dots_sumsq_lane_e5m2_metal_(address, arguments.depth, lane, nullptr, 1))
                               : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_e3m2_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                     uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address
                               ? simd_sum(nk_dots_sumsq_lane_e3m2_metal_(address, arguments.depth, lane, nullptr, 1))
                               : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_e2m3_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                     uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address
                               ? simd_sum(nk_dots_sumsq_lane_e2m3_metal_(address, arguments.depth, lane, nullptr, 1))
                               : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

void nk_dots_row_norms_e2m1_apple10_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                     uint first_column, uint side, threadgroup uint *norms, uint simdgroup, uint lane) {
    for (uint line = simdgroup; line < (arguments.upper_triangle ? 2 * side : side);
         line += nk_dots_simdgroups_apple10_k) {
        ulong const address = nk_dots_norm_line_apple10_(arguments, first_row, first_column, side, line);
        float const norm = address
                               ? simd_sum(nk_dots_sumsq_lane_e2m1_metal_(address, arguments.depth, lane, nullptr, 1))
                               : 0;
        if (lane == 0) norms[line] = as_type<uint>(norm);
    }
    if (!arguments.upper_triangle) nk_dots_packed_norms_apple10_(arguments, first_column, side, norms, simdgroup, lane);
}

/** Stores one tile of float sums: dots off the diagonal through the bounded tensor store,
 *  everything else cell by cell, distances from the tile's flat @p norms. A template only over the
 *  cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_store_f32_apple10_(nk_dots_metric_t metric, thread tile_type_ &tile,
                                constant nk_dots_tile_arguments_metal_t &arguments, uint first_row, uint first_column,
                                uint side, threadgroup float const *norms) {
    bool const on_diagonal = arguments.upper_triangle != 0 && first_row + side > first_column;
    if (metric == nk_dots_metric_dot_k && !on_diagonal) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> c_cells(
            (device float *)arguments.c, dextents<int32_t, 2>(arguments.column_count, arguments.rows_end),
            array<int32_t, 2> {1, (int32_t)arguments.c_stride});
        auto c_tile = c_cells.slice(first_column, first_row);
        tile.store(c_tile);
        return;
    }
    device uint *c = (device uint *)arguments.c;
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + (uint)cell[0], row = first_row + (uint)cell[1];
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        c[row * arguments.c_stride + column] = nk_dots_output_f32_metal_(
            metric, nk_dots_cell_metal_(arguments, row, column), float(tile[index]), norms[row - first_row],
            norms[side + column - first_column]);
    }
}

/** Stores one tile of int sums: dots off the diagonal through the bounded tensor store, everything
 *  else cell by cell, distances from the tile's flat @p norms. A template only over the cooperative
 *  tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_store_i32_apple10_(nk_dots_metric_t metric, thread tile_type_ &tile,
                                constant nk_dots_tile_arguments_metal_t &arguments, uint first_row, uint first_column,
                                uint side, threadgroup uint const *norms) {
    bool const on_diagonal = arguments.upper_triangle != 0 && first_row + side > first_column;
    if (metric == nk_dots_metric_dot_k && !on_diagonal) {
        tensor<device int, dextents<int32_t, 2>, tensor_inline> c_cells(
            (device int *)arguments.c, dextents<int32_t, 2>(arguments.column_count, arguments.rows_end),
            array<int32_t, 2> {1, (int32_t)arguments.c_stride});
        auto c_tile = c_cells.slice(first_column, first_row);
        tile.store(c_tile);
        return;
    }
    device uint *c = (device uint *)arguments.c;
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + (uint)cell[0], row = first_row + (uint)cell[1];
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        c[row * arguments.c_stride + column] = nk_dots_output_integer_metal_(
            metric, nk_dots_cell_metal_(arguments, row, column), long(int(tile[index])), norms[row - first_row],
            norms[side + column - first_column]);
    }
}

/** Writes a tile of sums of a cut piece into its @p slot through the tensor store, in rows of the
 *  tile, then the tile's flat @p norms , or zeros from a piece that does not start the depth, for a
 *  fold to add up, as @c nk_dots_tile_store_slot_metal_ does. A template over the 32-bit
 *  @p value_type_ of the sums and the cooperative tensor type @c matmul2d returns. */
template <typename value_type_, typename tile_type_>
void nk_dots_tile_store_slot_apple10_(thread tile_type_ &tile, device uchar *slot, uint side, uint thread_index,
                                      threadgroup uint const *norms) {
    tensor<device value_type_, dextents<int32_t, 2>, tensor_inline> slot_cells(
        (device value_type_ *)slot, dextents<int32_t, 2>(side, side), array<int32_t, 2> {1, (int32_t)side});
    tile.store(slot_cells);
    if (norms) threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *slot_norms = (device uint *)slot + side * side;
    for (uint index = thread_index; index < 2 * side; index += nk_dots_simdgroups_apple10_k * 32)
        slot_norms[index] = norms ? norms[index] : 0;
}

/** The 4-byte word of a widened @p line from @p first_dimension, with @p dimensions_per_value
 *  values per byte and @p chunk_values per 16 bytes: whole inside the depth, a byte at a time
 *  across its end so no load passes a row's bytes, and zero past the depth or for a null line. */
inline uint4 nk_dots_widened_word_apple10_(device uchar const *line, uint first_dimension, uint depth,
                                           uint dimensions_per_value, uint chunk_values) {
    if (!line) return uint4(0);
    uint const left = first_dimension < depth ? depth - first_dimension : 0;
    device uchar const *bytes = line + first_dimension / dimensions_per_value;
    return left >= 4 * dimensions_per_value ? uint4(*(device uint const *)bytes, 0, 0, 0)
                                            : nk_tail_load_metal_(bytes, left * 16 / chunk_values);
}

/** The 16-byte chunk of a widened @p line from @p first_dimension, with @p chunk_values values a
 *  chunk: whole inside the depth from an aligned address, and a byte at a time across its end or
 *  from a block-scaled row of unaligned stride, so no load passes a row's bytes; zero past the
 *  depth or for a null line, which every format widens to +0. */
inline uint4 nk_dots_widened_chunk_apple10_(device uchar const *line, uint first_dimension, uint depth,
                                            uint chunk_values) {
    if (!line || first_dimension >= depth) return uint4(0);
    device uchar const *bytes = line + first_dimension * 16 / chunk_values;
    uint const dimensions = min(depth - first_dimension, chunk_values);
    return dimensions == chunk_values && ((ulong)bytes & 15) == 0
               ? *(device uint4 const *)bytes
               : nk_tail_load_metal_(bytes, dimensions * 16 / chunk_values);
}

/** Line @p line of a tile, A's row for @p operand 0 and B's column otherwise, or null past it. */
inline device uchar const *nk_dots_widened_line_apple10_(constant nk_dots_tile_arguments_metal_t &arguments,
                                                         uint first_row, uint first_column, uint operand, uint line) {
    uint const vector = (operand ? first_column : first_row) + line;
    if (vector >= (operand ? arguments.column_count : arguments.rows_end)) return nullptr;
    return operand ? (device uchar const *)arguments.b + vector * arguments.b_stride
                   : (device uchar const *)arguments.a + vector * arguments.a_stride;
}

/*  Each dtype's Neural Accelerator tile, beside the threadgroup memory its entries declare.
 *
 *  I8, U8, F16 and BF16 tiles are @b [64,64] tiles of C = A × Bᵀ, with B given row-major as
 *  @b [columns,depth], read by @c matmul2d straight from device memory. */

using nk_dots_shared_i8_apple10_t = nk_dots_shared_apple10_t;

/** Walks @p piece of an I8 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_i8_apple10_(threadgroup nk_dots_shared_i8_apple10_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, slab_depth = nk_dots_direct_slab_bytes_apple10_k / sizeof(int8_t);
    uint const first_row = piece.first_row, first_column = piece.first_column;
    uint const depth_begin = piece.first_slab * slab_depth;
    uint const depth_end = min(piece.end_slab * slab_depth, arguments.depth);
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_i8_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device int8_t *a = (device int8_t *)arguments.a;
    device int8_t *b = (device int8_t *)arguments.b;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(depth_end, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(int8_t))});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(depth_end, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(int8_t))});
    auto a_tile = a_rows.slice(depth_begin, first_row);
    auto b_tile = b_columns.slice(depth_begin, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;
    multiply.run(a_tile, b_tile, accumulators);
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_i8_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_i8_apple10_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k;
    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using operand_tensor_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<operand_tensor_t, operand_tensor_t, int>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_i8_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<int>(accumulators, slot, side, thread_index,
                                              metric != nk_dots_metric_dot_k && !piece.first_slab
                                                  ? (threadgroup uint const *)&shared.norms[0][0]
                                                  : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_i32_apple10_(metric, accumulators, arguments, first_row, first_column, side,
                               (threadgroup uint const *)&shared.norms[0][0]);
}

using nk_dots_shared_u8_apple10_t = nk_dots_shared_apple10_t;

/** Walks @p piece of a U8 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_u8_apple10_(threadgroup nk_dots_shared_u8_apple10_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, slab_depth = nk_dots_direct_slab_bytes_apple10_k / sizeof(uchar);
    uint const first_row = piece.first_row, first_column = piece.first_column;
    uint const depth_begin = piece.first_slab * slab_depth;
    uint const depth_end = min(piece.end_slab * slab_depth, arguments.depth);
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_u8_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device uchar *a = (device uchar *)arguments.a;
    device uchar *b = (device uchar *)arguments.b;
    tensor<device uchar, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(depth_end, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(uchar))});
    tensor<device uchar, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(depth_end, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(uchar))});
    auto a_tile = a_rows.slice(depth_begin, first_row);
    auto b_tile = b_columns.slice(depth_begin, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;
    multiply.run(a_tile, b_tile, accumulators);
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_u8_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_u8_apple10_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k;
    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using operand_tensor_t = tensor<device uchar, dextents<int32_t, 2>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<operand_tensor_t, operand_tensor_t, int>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_u8_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<int>(accumulators, slot, side, thread_index,
                                              metric != nk_dots_metric_dot_k && !piece.first_slab
                                                  ? (threadgroup uint const *)&shared.norms[0][0]
                                                  : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_i32_apple10_(metric, accumulators, arguments, first_row, first_column, side,
                               (threadgroup uint const *)&shared.norms[0][0]);
}

using nk_dots_shared_f16_apple10_t = nk_dots_shared_apple10_t;

/** Walks @p piece of an F16 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_f16_apple10_(threadgroup nk_dots_shared_f16_apple10_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, slab_depth = nk_dots_direct_slab_bytes_apple10_k / sizeof(half);
    uint const first_row = piece.first_row, first_column = piece.first_column;
    uint const depth_begin = piece.first_slab * slab_depth;
    uint const depth_end = min(piece.end_slab * slab_depth, arguments.depth);
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_f16_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device half *a = (device half *)arguments.a;
    device half *b = (device half *)arguments.b;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(depth_end, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(half))});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(depth_end, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(half))});
    auto a_tile = a_rows.slice(depth_begin, first_row);
    auto b_tile = b_columns.slice(depth_begin, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;
    multiply.run(a_tile, b_tile, accumulators);
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_f16_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_f16_apple10_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k;
    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using operand_tensor_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto accumulators =
        multiply.template get_destination_cooperative_tensor<operand_tensor_t, operand_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_f16_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<float>(accumulators, slot, side, thread_index,
                                                metric != nk_dots_metric_dot_k && !piece.first_slab
                                                    ? (threadgroup uint const *)&shared.norms[0][0]
                                                    : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side,
                               (threadgroup float const *)&shared.norms[0][0]);
}

using nk_dots_shared_bf16_apple10_t = nk_dots_shared_apple10_t;

/** Walks @p piece of a BF16 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_bf16_apple10_(threadgroup nk_dots_shared_bf16_apple10_t &shared, nk_dots_metric_t metric,
                                         constant nk_dots_tile_arguments_metal_t &arguments,
                                         thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                         thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                         uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, slab_depth = nk_dots_direct_slab_bytes_apple10_k / sizeof(bfloat);
    uint const first_row = piece.first_row, first_column = piece.first_column;
    uint const depth_begin = piece.first_slab * slab_depth;
    uint const depth_end = min(piece.end_slab * slab_depth, arguments.depth);
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_bf16_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device bfloat *a = (device bfloat *)arguments.a;
    device bfloat *b = (device bfloat *)arguments.b;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(depth_end, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(bfloat))});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(depth_end, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(bfloat))});
    auto a_tile = a_rows.slice(depth_begin, first_row);
    auto b_tile = b_columns.slice(depth_begin, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;
    multiply.run(a_tile, b_tile, accumulators);
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_bf16_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_bf16_apple10_t &shared,
                                thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k;
    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using operand_tensor_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    auto accumulators =
        multiply.template get_destination_cooperative_tensor<operand_tensor_t, operand_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_bf16_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                        simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<float>(accumulators, slot, side, thread_index,
                                                metric != nk_dots_metric_dot_k && !piece.first_slab
                                                    ? (threadgroup uint const *)&shared.norms[0][0]
                                                    : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float const *norms = (threadgroup float const *)&shared.norms[0][0];
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_bf16_metal_(metric, arguments, norms, norms + side, side, first_row, first_column,
                                            thread_index, lane, nk_dots_simdgroups_apple10_k * 32);
}

/** Multiplies a tile of sums of shifted halves back by 2 to the power of @p exponent, exactly, as
 *  every nonzero sum is a normal F32 at least the format's smallest product, then by the tensor
 *  @p factor through the rounding-once epilogue, subnormal results included. A template only over
 *  the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_unshift_tile_apple10_(thread tile_type_ &tile, int exponent, nk_dots_tensor_factor_t factor) {
    float const power = as_type<float>(uint(127 + exponent) << 23);
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        float const dot = tile[index] * power;
        tile[index] = nk_dots_tensor_factor_unit_metal_(factor)
                          ? dot
                          : nk_dots_wide_times_metal_({float2(dot, 0), 0}, factor);
    }
}

/*  The 8-, 6- and 4-bit float tiles are @b [64,64] tiles over formats @c matmul2d cannot read,
 *  widened to @c half 32 dimensions at a time through staged threadgroup tiles, accumulated in
 *  @c float. Each thread owns one 16-byte chunk of a line for the whole depth and loads the next
 *  step's chunk while @c matmul2d multiplies the current one. Staging zero-pads past the last row,
 *  column and dimension, so every step multiplies full static tiles, unchecked by @c matmul2d. */

using nk_dots_shared_e4m3_apple10_t = nk_dots_widened_shared_apple10_t;

/** Walks @p piece of an E4M3 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_e4m3_apple10_(threadgroup nk_dots_shared_e4m3_apple10_t &shared, nk_dots_metric_t metric,
                                         constant nk_dots_tile_arguments_metal_t &arguments,
                                         thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                         thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                         uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr uint chunk_values = nk::e4m3_t::chunk_values, chunks_per_line = step / chunk_values;
    static_assert(side * chunks_per_line == nk_dots_simdgroups_apple10_k * 32, "a chunk of A and of B per thread");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_e4m3_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);
    uint const line = thread_index / chunks_per_line, first_offset = thread_index % chunks_per_line * chunk_values;
    device uchar const *a_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 0, line);
    device uchar const *b_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 1, line);
    threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_offset];
    threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_offset];

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 a_chunk = nk_dots_widened_chunk_apple10_(a_line, walk_start + first_offset, arguments.depth, chunk_values);
    uint4 b_chunk = nk_dots_widened_chunk_apple10_(b_line, walk_start + first_offset, arguments.depth, chunk_values);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            a_quads[quad] = nk_e4m3x4_to_f16x4_shifted_metal_(a_chunk[quad]),
            b_quads[quad] = nk_e4m3x4_to_f16x4_shifted_metal_(b_chunk[quad]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while `matmul2d` multiplies this one
        uint const next_offset = next_start + first_offset;
        a_chunk = nk_dots_widened_chunk_apple10_(a_line, next_offset, arguments.depth, chunk_values);
        b_chunk = nk_dots_widened_chunk_apple10_(b_line, next_offset, arguments.depth, chunk_values);
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 65536.0f, position.norm_scale = 1;
}

void nk_dots_tile_e4m3_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_e4m3_apple10_t &shared,
                                thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e4m3_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                        simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    nk_dots_unshift_tile_apple10_(accumulators, 16, nk_dots_tensor_factor_unit_metal_k);
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<float>(accumulators, slot, side, thread_index,
                                                metric != nk_dots_metric_dot_k && !piece.first_slab
                                                    ? (threadgroup uint const *)&shared.norms[0][0]
                                                    : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side,
                               (threadgroup float const *)&shared.norms[0][0]);
}

using nk_dots_shared_e5m2_apple10_t = nk_dots_widened_shared_apple10_t;

/** Walks @p piece of an E5M2 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_e5m2_apple10_(threadgroup nk_dots_shared_e5m2_apple10_t &shared, nk_dots_metric_t metric,
                                         constant nk_dots_tile_arguments_metal_t &arguments,
                                         thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                         thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                         uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr uint chunk_values = nk::e5m2_t::chunk_values, chunks_per_line = step / chunk_values;
    static_assert(side * chunks_per_line == nk_dots_simdgroups_apple10_k * 32, "a chunk of A and of B per thread");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_e5m2_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);
    uint const line = thread_index / chunks_per_line, first_offset = thread_index % chunks_per_line * chunk_values;
    device uchar const *a_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 0, line);
    device uchar const *b_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 1, line);
    threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_offset];
    threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_offset];

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 a_chunk = nk_dots_widened_chunk_apple10_(a_line, walk_start + first_offset, arguments.depth, chunk_values);
    uint4 b_chunk = nk_dots_widened_chunk_apple10_(b_line, walk_start + first_offset, arguments.depth, chunk_values);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            a_quads[quad] = nk::e5m2_t::quad(a_chunk, quad), b_quads[quad] = nk::e5m2_t::quad(b_chunk, quad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while `matmul2d` multiplies this one
        uint const next_offset = next_start + first_offset;
        a_chunk = nk_dots_widened_chunk_apple10_(a_line, next_offset, arguments.depth, chunk_values);
        b_chunk = nk_dots_widened_chunk_apple10_(b_line, next_offset, arguments.depth, chunk_values);
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_e5m2_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_e5m2_apple10_t &shared,
                                thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e5m2_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                        simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<float>(accumulators, slot, side, thread_index,
                                                metric != nk_dots_metric_dot_k && !piece.first_slab
                                                    ? (threadgroup uint const *)&shared.norms[0][0]
                                                    : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side,
                               (threadgroup float const *)&shared.norms[0][0]);
}

using nk_dots_shared_e3m2_apple10_t = nk_dots_widened_shared_apple10_t;

/** Walks @p piece of an E3M2 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_e3m2_apple10_(threadgroup nk_dots_shared_e3m2_apple10_t &shared, nk_dots_metric_t metric,
                                         constant nk_dots_tile_arguments_metal_t &arguments,
                                         thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                         thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                         uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr uint chunk_values = nk::e3m2_t::chunk_values, chunks_per_line = step / chunk_values;
    static_assert(side * chunks_per_line == nk_dots_simdgroups_apple10_k * 32, "a chunk of A and of B per thread");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_e3m2_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);
    uint const line = thread_index / chunks_per_line, first_offset = thread_index % chunks_per_line * chunk_values;
    device uchar const *a_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 0, line);
    device uchar const *b_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 1, line);
    threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_offset];
    threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_offset];

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 a_chunk = nk_dots_widened_chunk_apple10_(a_line, walk_start + first_offset, arguments.depth, chunk_values);
    uint4 b_chunk = nk_dots_widened_chunk_apple10_(b_line, walk_start + first_offset, arguments.depth, chunk_values);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            a_quads[quad] = nk_e3m2x4_to_f16x4_shifted_metal_(a_chunk[quad]),
            b_quads[quad] = nk_e3m2x4_to_f16x4_shifted_metal_(b_chunk[quad]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while `matmul2d` multiplies this one
        uint const next_offset = next_start + first_offset;
        a_chunk = nk_dots_widened_chunk_apple10_(a_line, next_offset, arguments.depth, chunk_values);
        b_chunk = nk_dots_widened_chunk_apple10_(b_line, next_offset, arguments.depth, chunk_values);
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 16777216.0f, position.norm_scale = 1;
}

void nk_dots_tile_e3m2_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_e3m2_apple10_t &shared,
                                thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e3m2_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                        simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    nk_dots_unshift_tile_apple10_(accumulators, 24, nk_dots_tensor_factor_unit_metal_k);
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<float>(accumulators, slot, side, thread_index,
                                                metric != nk_dots_metric_dot_k && !piece.first_slab
                                                    ? (threadgroup uint const *)&shared.norms[0][0]
                                                    : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side,
                               (threadgroup float const *)&shared.norms[0][0]);
}

using nk_dots_shared_e2m3_apple10_t = nk_dots_widened_shared_apple10_t;

/** Walks @p piece of an E2M3 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_e2m3_apple10_(threadgroup nk_dots_shared_e2m3_apple10_t &shared, nk_dots_metric_t metric,
                                         constant nk_dots_tile_arguments_metal_t &arguments,
                                         thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                         thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                         uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr uint chunk_values = nk::e2m3_t::chunk_values, chunks_per_line = step / chunk_values;
    static_assert(side * chunks_per_line == nk_dots_simdgroups_apple10_k * 32, "a chunk of A and of B per thread");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_e2m3_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);
    uint const line = thread_index / chunks_per_line, first_offset = thread_index % chunks_per_line * chunk_values;
    device uchar const *a_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 0, line);
    device uchar const *b_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 1, line);
    threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_offset];
    threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_offset];

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 a_chunk = nk_dots_widened_chunk_apple10_(a_line, walk_start + first_offset, arguments.depth, chunk_values);
    uint4 b_chunk = nk_dots_widened_chunk_apple10_(b_line, walk_start + first_offset, arguments.depth, chunk_values);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            a_quads[quad] = nk_e2m3x4_to_f16x4_shifted_metal_(a_chunk[quad]),
            b_quads[quad] = nk_e2m3x4_to_f16x4_shifted_metal_(b_chunk[quad]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while `matmul2d` multiplies this one
        uint const next_offset = next_start + first_offset;
        a_chunk = nk_dots_widened_chunk_apple10_(a_line, next_offset, arguments.depth, chunk_values);
        b_chunk = nk_dots_widened_chunk_apple10_(b_line, next_offset, arguments.depth, chunk_values);
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 268435456.0f, position.norm_scale = 1;
}

void nk_dots_tile_e2m3_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_e2m3_apple10_t &shared,
                                thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e2m3_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                        simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    nk_dots_unshift_tile_apple10_(accumulators, 28, nk_dots_tensor_factor_unit_metal_k);
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<float>(accumulators, slot, side, thread_index,
                                                metric != nk_dots_metric_dot_k && !piece.first_slab
                                                    ? (threadgroup uint const *)&shared.norms[0][0]
                                                    : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side,
                               (threadgroup float const *)&shared.norms[0][0]);
}

using nk_dots_shared_e2m1_apple10_t = nk_dots_widened_shared_apple10_t;

/** Walks @p piece of an E2M1 tile into @p accumulators , zeroed first, and its first row and column
 *  into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A template
 *  only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_e2m1_apple10_(threadgroup nk_dots_shared_e2m1_apple10_t &shared, nk_dots_metric_t metric,
                                         constant nk_dots_tile_arguments_metal_t &arguments,
                                         thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                         thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                         uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr uint chunk_values = nk::e2m1x2_t::chunk_values;
    static_assert(chunk_values == step && 2 * side == nk_dots_simdgroups_apple10_k * 32, "a line per thread");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_e2m1_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);
    uint const operand = thread_index / side, line = thread_index % side;
    device uchar const *codes = nk_dots_widened_line_apple10_(arguments, first_row, first_column, operand, line);
    threadgroup half4 *stage_quads = (threadgroup half4 *)(operand ? shared.b_stage[line] : shared.a_stage[line]);

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunk = nk_dots_widened_chunk_apple10_(codes, walk_start, arguments.depth, chunk_values);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            stage_quads[quad] = nk_e2m1x4_to_f16x4_shifted_metal_(chunk[quad / 2] >> (quad % 2 * 16));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunk loads while `matmul2d` multiplies this one
        chunk = nk_dots_widened_chunk_apple10_(codes, next_start, arguments.depth, chunk_values);
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 268435456.0f, position.norm_scale = 1;
}

void nk_dots_tile_e2m1_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_e2m1_apple10_t &shared,
                                thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e2m1_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                        simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    nk_dots_unshift_tile_apple10_(accumulators, 28, nk_dots_tensor_factor_unit_metal_k);
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<float>(
            accumulators, slot, side, thread_index,
            metric != nk_dots_metric_dot_k && !piece.first_slab ? (threadgroup uint const *)norms : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
}

/*  The 4-bit integer tiles, @p side_ on a side, their only template parameter, as @c matmul2d
 *  takes tile extents at compile time: A widened to bytes 64 dimensions at a time, B staged as
 *  stored where @c matmul2d reads nibble pairs, and widened like A where it cannot. */

/** Walks @p piece of an I4 tile @p side_ on a side into @p accumulators , zeroed first, and its
 *  first row and column into @p position , as the other helpers do; its norms stay in @p shared . A
 *  template over the side, the threadgroup memory and the cooperative tensor type. */
template <uint side_, typename shared_type_, typename tile_type_>
void nk_dots_tile_mainloop_i4_apple10_(threadgroup shared_type_ &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = side_, step = 64, threads = nk_dots_simdgroups_apple10_k * 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup int8_t (*a_stage)[step] = (threadgroup int8_t (*)[step])shared.a_stage;
    threadgroup nk_i4_storage_apple10_t(*b_stage)[nk_dots_int4_pitch_apple10_k] =
        (threadgroup nk_i4_storage_apple10_t(*)[nk_dots_int4_pitch_apple10_k])shared.b_stage;
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_i4_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    tensor<threadgroup int8_t, extents<int32_t, step, side>, tensor_inline> a_tile(&a_stage[0][0],
                                                                                   extents<int32_t, step, side>());
    using packed_tensor_t = tensor<threadgroup nk_i4_operand_apple10_t, extents<int32_t, step, side>, tensor_inline>;
    packed_tensor_t b_tile(&b_stage[0][0], extents<int32_t, step, side>(),
                           array<int32_t, 2> {1, nk_dots_int4_native_apple10_k ? 2 * nk_dots_int4_pitch_apple10_k
                                                                               : nk_dots_int4_pitch_apple10_k});
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const depth_start = nk_dots_piece_slab_metal_(piece, walked) * step;
        for (uint cell = thread_index; cell < side * step; cell += threads) {
            uint const line = cell / step, offset = cell % step, dimension = depth_start + offset;
            uint const row = first_row + line;
            a_stage[line][offset] = row < arguments.rows_end && dimension < arguments.depth
                                        ? int8_t(nk_i4_load_i32_metal_(a + row * arguments.a_stride, dimension))
                                        : int8_t(0);
            if constexpr (!nk_dots_int4_native_apple10_k) {
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && dimension < arguments.depth
                                            ? int8_t(nk_i4_load_i32_metal_(b + column * arguments.b_stride, dimension))
                                            : int8_t(0);
            }
        }
        if constexpr (nk_dots_int4_native_apple10_k)
            for (uint cell = thread_index; cell < side * step / 2; cell += threads) {
                uint const line = cell / (step / 2), offset = cell % (step / 2), byte = depth_start / 2 + offset;
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && byte < arguments.depth / 2
                                            ? b[column * arguments.b_stride + byte]
                                            : uchar(0);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

template <uint side_, typename shared_type_>
void nk_dots_tile_sized_i4_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup shared_type_ &shared, thread nk_dots_piece_metal_t const &piece,
                                    uint group, uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = side_, step = 64;
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup int8_t, extents<int32_t, step, side>, tensor_inline>;
    using packed_tensor_t = tensor<threadgroup nk_i4_operand_apple10_t, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, packed_tensor_t, int>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_i4_apple10_<side_>(shared, metric, arguments, piece, accumulators, position, thread_index,
                                             simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    threadgroup uint *norms = &shared.norms[0][0];
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<int>(
            accumulators, slot, side, thread_index,
            metric != nk_dots_metric_dot_k && !piece.first_slab ? (threadgroup uint const *)norms : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_i32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
}

/** Walks @p piece of a U4 tile @p side_ on a side into @p accumulators , zeroed first, and its
 *  first row and column into @p position , as the other helpers do; its norms stay in @p shared . A
 *  template over the side, the threadgroup memory and the cooperative tensor type. */
template <uint side_, typename shared_type_, typename tile_type_>
void nk_dots_tile_mainloop_u4_apple10_(threadgroup shared_type_ &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = side_, step = 64, threads = nk_dots_simdgroups_apple10_k * 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup uchar(*a_stage)[step] = (threadgroup uchar(*)[step])shared.a_stage;
    threadgroup nk_u4_storage_apple10_t(*b_stage)[nk_dots_int4_pitch_apple10_k] =
        (threadgroup nk_u4_storage_apple10_t(*)[nk_dots_int4_pitch_apple10_k])shared.b_stage;
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_row_norms_u4_apple10_(arguments, first_row, first_column, side, &shared.norms[0][0], simdgroup, lane);
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    tensor<threadgroup uchar, extents<int32_t, step, side>, tensor_inline> a_tile(&a_stage[0][0],
                                                                                  extents<int32_t, step, side>());
    using packed_tensor_t = tensor<threadgroup nk_u4_operand_apple10_t, extents<int32_t, step, side>, tensor_inline>;
    packed_tensor_t b_tile(&b_stage[0][0], extents<int32_t, step, side>(),
                           array<int32_t, 2> {1, nk_dots_int4_native_apple10_k ? 2 * nk_dots_int4_pitch_apple10_k
                                                                               : nk_dots_int4_pitch_apple10_k});
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const depth_start = nk_dots_piece_slab_metal_(piece, walked) * step;
        for (uint cell = thread_index; cell < side * step; cell += threads) {
            uint const line = cell / step, offset = cell % step, dimension = depth_start + offset;
            uint const row = first_row + line;
            a_stage[line][offset] = row < arguments.rows_end && dimension < arguments.depth
                                        ? uchar(nk_u4_load_u32_metal_(a + row * arguments.a_stride, dimension))
                                        : uchar(0);
            if constexpr (!nk_dots_int4_native_apple10_k) {
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && dimension < arguments.depth
                                            ? uchar(nk_u4_load_u32_metal_(b + column * arguments.b_stride, dimension))
                                            : uchar(0);
            }
        }
        if constexpr (nk_dots_int4_native_apple10_k)
            for (uint cell = thread_index; cell < side * step / 2; cell += threads) {
                uint const line = cell / (step / 2), offset = cell % (step / 2), byte = depth_start / 2 + offset;
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && byte < arguments.depth / 2
                                            ? b[column * arguments.b_stride + byte]
                                            : uchar(0);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

template <uint side_, typename shared_type_>
void nk_dots_tile_sized_u4_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup shared_type_ &shared, thread nk_dots_piece_metal_t const &piece,
                                    uint group, uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = side_, step = 64;
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup uchar, extents<int32_t, step, side>, tensor_inline>;
    using packed_tensor_t = tensor<threadgroup nk_u4_operand_apple10_t, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, packed_tensor_t, int>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_u4_apple10_<side_>(shared, metric, arguments, piece, accumulators, position, thread_index,
                                             simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    threadgroup uint *norms = &shared.norms[0][0];
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple10_<int>(
            accumulators, slot, side, thread_index,
            metric != nk_dots_metric_dot_k && !piece.first_slab ? (threadgroup uint const *)norms : nullptr);
        return;
    }
    if (metric != nk_dots_metric_dot_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_dots_store_i32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
}

using nk_dots_shared_i4_apple10_t = nk_dots_int4_shared_apple10_t;
void nk_dots_tile_i4_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_i4_apple10_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    nk_dots_tile_sized_i4_apple10_<nk_dots_tile_apple10_k>(metric, arguments, shared, piece, group, thread_index,
                                                           simdgroup, lane);
}

using nk_dots_shared_u4_apple10_t = nk_dots_int4_shared_apple10_t;
void nk_dots_tile_u4_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_u4_apple10_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    nk_dots_tile_sized_u4_apple10_<nk_dots_tile_apple10_k>(metric, arguments, shared, piece, group, thread_index,
                                                           simdgroup, lane);
}

using nk_dots_shared_small_i4_apple10_t = nk_dots_small_int4_shared_apple10_t;
void nk_dots_tile_small_i4_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup nk_dots_shared_small_i4_apple10_t &shared,
                                    thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                    uint simdgroup, uint lane) {
    nk_dots_tile_sized_i4_apple10_<32>(metric, arguments, shared, piece, group, thread_index, simdgroup, lane);
}

using nk_dots_shared_small_u4_apple10_t = nk_dots_small_int4_shared_apple10_t;
void nk_dots_tile_small_u4_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup nk_dots_shared_small_u4_apple10_t &shared,
                                    thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                    uint simdgroup, uint lane) {
    nk_dots_tile_sized_u4_apple10_<32>(metric, arguments, shared, piece, group, thread_index, simdgroup, lane);
}

/** Turns a tile's rebased sums into dots in place, as @c nk_dots_rebased_dot_ue8m0_metal_ finds
 *  each, past the matrix and below a Gram matrix's diagonal left as they are. A template over the
 *  element type and the cooperative tensor type @c matmul2d returns. */
template <typename element_type_, typename tile_type_>
void nk_dots_rebased_dots_apple10_(thread tile_type_ &tile, constant nk_dots_tile_arguments_metal_t &arguments,
                                   threadgroup nk_dots_rebase_metal_t const &rebase, uint first_row, uint first_column,
                                   nk_dots_tensor_factor_t factor) {
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + uint(cell[0]), row = first_row + uint(cell[1]);
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        tile[index] = nk_dots_rebased_dot_ue8m0_metal_<element_type_>(arguments, rebase, first_row, first_column, row,
                                                                      column, tile[index], factor);
    }
}

/** Writes a tile's sums of cut @p piece , times two to the power @p exponent , into its @p slot as
 *  wide partials, in rows of the tile, as @c nk_dots_wide_partial_metal_ finds each. A template
 *  over the element type and the cooperative tensor type @c matmul2d returns. */
template <typename element_type_, typename tile_type_>
void nk_dots_tile_store_slot_wide_apple10_(thread tile_type_ &tile, device uchar *slot,
                                           constant nk_dots_tile_arguments_metal_t &arguments,
                                           threadgroup nk_dots_rebase_metal_t const *rebase,
                                           thread nk_dots_piece_metal_t const &piece, uint first_row, uint first_column,
                                           int exponent) {
    uint first_dimension, end_dimension;
    nk_dots_piece_dimensions_metal_(arguments, piece, nk_dots_widened_step_apple10_k, first_dimension, end_dimension);
    device uint2 *partials = (device uint2 *)slot;
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const tile_column = uint(cell[0]), tile_row = uint(cell[1]);
        partials[tile_row * nk_dots_tile_apple10_k + tile_column] = nk_dots_wide_partial_metal_<element_type_>(
            arguments, rebase, first_row, first_column, first_row + tile_row, first_column + tile_column, tile[index],
            exponent, first_dimension, end_dimension);
    }
}

/*  Each MX tile is its element format's tile with every code times its UE8M0 scale relative to its
 *  line's base as it stages, as @c bfloat: those values and their products are exact while a row
 *  and a column spread at most 141 binades together, so @c matmul2d sums the whole depth into one
 *  tile, zeroed once and drained once. Codes widen through the shifted @c half decoders, whose
 *  power of two folds into the scale, and each 32-deep step is one block, so a line reads one scale
 *  per step. The next step's codes and scales load while @c matmul2d multiplies the current one.
 *  The epilogue applies both bases, and cells past the window take exact block sums. */

using nk_dots_shared_mxfp8e4m3_apple10_t = nk_dots_rebased_shared_apple10_t;

/** Walks @p piece of an MXFP8 E4M3 tile into @p accumulators , zeroed first, and its first row and
 *  column into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A
 *  template only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_mxfp8e4m3_apple10_(threadgroup nk_dots_shared_mxfp8e4m3_apple10_t &shared,
                                              nk_dots_metric_t metric,
                                              constant nk_dots_tile_arguments_metal_t &arguments,
                                              thread nk_dots_piece_metal_t const &piece,
                                              thread tile_type_ &accumulators, thread nk_dots_tile_position_t &position,
                                              uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k, block_dimensions = 32;
    constexpr uint chunk_values = nk::e4m3_t::chunk_values, chunks_per_line = step / chunk_values;
    static_assert(side * chunks_per_line == nk_dots_simdgroups_apple10_k * 32, "a chunk of A and of B per thread");
    static_assert(step == block_dimensions, "a line reads one block scale per step");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_scaled_norms_mxfp8e4m3_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor,
                                              side, norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    uint const line = thread_index / chunks_per_line, first_offset = thread_index % chunks_per_line * chunk_values;
    device uchar const *a_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 0, line);
    device uchar const *b_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 1, line);
    device uchar const *a_scales =
        a_line ? (device uchar const *)arguments.a_scales + (first_row + line) * arguments.a_scales_stride : nullptr;
    device uchar const *b_scales =
        b_line ? (device uchar const *)arguments.b_scales + (first_column + line) * arguments.b_scales_stride : nullptr;
    // The decoders' powers of two fold into the relative scales
    int const a_base = shared.rebase.bases[0][line] - 8, b_base = shared.rebase.bases[1][line] - 8;
    threadgroup bfloat4 *a_quads = (threadgroup bfloat4 *)&shared.a_stage[line][first_offset];
    threadgroup bfloat4 *b_quads = (threadgroup bfloat4 *)&shared.b_stage[line][first_offset];

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 a_chunk = nk_dots_widened_chunk_apple10_(a_line, walk_start + first_offset, arguments.depth, chunk_values);
    uint4 b_chunk = nk_dots_widened_chunk_apple10_(b_line, walk_start + first_offset, arguments.depth, chunk_values);
    uchar a_code = a_scales ? a_scales[walk_start / block_dimensions] : 0,
          b_code = b_scales ? b_scales[walk_start / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        float const a_scale = nk_dots_relative_scale_ue8m0_metal_(a_code, a_base);
        float const b_scale = nk_dots_relative_scale_ue8m0_metal_(b_code, b_base);
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            a_quads[quad] = bfloat4(float4(nk_e4m3x4_to_f16x4_shifted_metal_(a_chunk[quad])) * a_scale),
            b_quads[quad] = bfloat4(float4(nk_e4m3x4_to_f16x4_shifted_metal_(b_chunk[quad])) * b_scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while `matmul2d` multiplies this one
        a_chunk = nk_dots_widened_chunk_apple10_(a_line, next_start + first_offset, arguments.depth, chunk_values);
        b_chunk = nk_dots_widened_chunk_apple10_(b_line, next_start + first_offset, arguments.depth, chunk_values);
        a_code = a_scales && next_start < arguments.depth ? a_scales[next_start / block_dimensions] : 0;
        b_code = b_scales && next_start < arguments.depth ? b_scales[next_start / block_dimensions] : 0;
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_mxfp8e4m3_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                     threadgroup nk_dots_shared_mxfp8e4m3_apple10_t &shared,
                                     thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                     uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp8e4m3_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                             simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple10_<nk::e4m3_t>(accumulators, slot, arguments, &shared.rebase, piece,
                                                          first_row, first_column, 0);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple10_<nk::e4m3_t>(accumulators, arguments, shared.rebase, first_row, first_column, factor);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e4m3_t>(metric, arguments, norms, norms + side, side, first_row,
                                                         first_column, thread_index, lane,
                                                         nk_dots_simdgroups_apple10_k * 32);
}

using nk_dots_shared_mxfp8e5m2_apple10_t = nk_dots_rebased_shared_apple10_t;

/** Walks @p piece of an MXFP8 E5M2 tile into @p accumulators , zeroed first, and its first row and
 *  column into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A
 *  template only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_mxfp8e5m2_apple10_(threadgroup nk_dots_shared_mxfp8e5m2_apple10_t &shared,
                                              nk_dots_metric_t metric,
                                              constant nk_dots_tile_arguments_metal_t &arguments,
                                              thread nk_dots_piece_metal_t const &piece,
                                              thread tile_type_ &accumulators, thread nk_dots_tile_position_t &position,
                                              uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k, block_dimensions = 32;
    constexpr uint chunk_values = nk::e5m2_t::chunk_values, chunks_per_line = step / chunk_values;
    static_assert(side * chunks_per_line == nk_dots_simdgroups_apple10_k * 32, "a chunk of A and of B per thread");
    static_assert(step == block_dimensions, "a line reads one block scale per step");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_scaled_norms_mxfp8e5m2_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor,
                                              side, norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    uint const line = thread_index / chunks_per_line, first_offset = thread_index % chunks_per_line * chunk_values;
    device uchar const *a_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 0, line);
    device uchar const *b_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 1, line);
    device uchar const *a_scales =
        a_line ? (device uchar const *)arguments.a_scales + (first_row + line) * arguments.a_scales_stride : nullptr;
    device uchar const *b_scales =
        b_line ? (device uchar const *)arguments.b_scales + (first_column + line) * arguments.b_scales_stride : nullptr;
    // The decoders' powers of two fold into the relative scales
    int const a_base = shared.rebase.bases[0][line] - 0, b_base = shared.rebase.bases[1][line] - 0;
    threadgroup bfloat4 *a_quads = (threadgroup bfloat4 *)&shared.a_stage[line][first_offset];
    threadgroup bfloat4 *b_quads = (threadgroup bfloat4 *)&shared.b_stage[line][first_offset];

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 a_chunk = nk_dots_widened_chunk_apple10_(a_line, walk_start + first_offset, arguments.depth, chunk_values);
    uint4 b_chunk = nk_dots_widened_chunk_apple10_(b_line, walk_start + first_offset, arguments.depth, chunk_values);
    uchar a_code = a_scales ? a_scales[walk_start / block_dimensions] : 0,
          b_code = b_scales ? b_scales[walk_start / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        float const a_scale = nk_dots_relative_scale_ue8m0_metal_(a_code, a_base);
        float const b_scale = nk_dots_relative_scale_ue8m0_metal_(b_code, b_base);
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            a_quads[quad] = bfloat4(float4(nk::e5m2_t::quad(a_chunk, quad)) * a_scale),
            b_quads[quad] = bfloat4(float4(nk::e5m2_t::quad(b_chunk, quad)) * b_scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while `matmul2d` multiplies this one
        a_chunk = nk_dots_widened_chunk_apple10_(a_line, next_start + first_offset, arguments.depth, chunk_values);
        b_chunk = nk_dots_widened_chunk_apple10_(b_line, next_start + first_offset, arguments.depth, chunk_values);
        a_code = a_scales && next_start < arguments.depth ? a_scales[next_start / block_dimensions] : 0;
        b_code = b_scales && next_start < arguments.depth ? b_scales[next_start / block_dimensions] : 0;
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_mxfp8e5m2_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                     threadgroup nk_dots_shared_mxfp8e5m2_apple10_t &shared,
                                     thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                     uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp8e5m2_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                             simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple10_<nk::e5m2_t>(accumulators, slot, arguments, &shared.rebase, piece,
                                                          first_row, first_column, 0);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple10_<nk::e5m2_t>(accumulators, arguments, shared.rebase, first_row, first_column, factor);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e5m2_t>(metric, arguments, norms, norms + side, side, first_row,
                                                         first_column, thread_index, lane,
                                                         nk_dots_simdgroups_apple10_k * 32);
}

using nk_dots_shared_mxfp6e2m3_apple10_t = nk_dots_rebased_shared_apple10_t;

/** Walks @p piece of an MXFP6 E2M3 tile into @p accumulators , zeroed first, and its first row and
 *  column into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A
 *  template only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_mxfp6e2m3_apple10_(threadgroup nk_dots_shared_mxfp6e2m3_apple10_t &shared,
                                              nk_dots_metric_t metric,
                                              constant nk_dots_tile_arguments_metal_t &arguments,
                                              thread nk_dots_piece_metal_t const &piece,
                                              thread tile_type_ &accumulators, thread nk_dots_tile_position_t &position,
                                              uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k, block_dimensions = 32;
    constexpr uint chunk_values = nk::e2m3_t::chunk_values, chunks_per_line = step / chunk_values;
    static_assert(side * chunks_per_line == nk_dots_simdgroups_apple10_k * 32, "a chunk of A and of B per thread");
    static_assert(step == block_dimensions, "a line reads one block scale per step");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_scaled_norms_mxfp6e2m3_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor,
                                              side, norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    uint const line = thread_index / chunks_per_line, first_offset = thread_index % chunks_per_line * chunk_values;
    device uchar const *a_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 0, line);
    device uchar const *b_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 1, line);
    device uchar const *a_scales =
        a_line ? (device uchar const *)arguments.a_scales + (first_row + line) * arguments.a_scales_stride : nullptr;
    device uchar const *b_scales =
        b_line ? (device uchar const *)arguments.b_scales + (first_column + line) * arguments.b_scales_stride : nullptr;
    // The decoders' powers of two fold into the relative scales
    int const a_base = shared.rebase.bases[0][line] - 14, b_base = shared.rebase.bases[1][line] - 14;
    threadgroup bfloat4 *a_quads = (threadgroup bfloat4 *)&shared.a_stage[line][first_offset];
    threadgroup bfloat4 *b_quads = (threadgroup bfloat4 *)&shared.b_stage[line][first_offset];

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 a_chunk = nk_dots_widened_chunk_apple10_(a_line, walk_start + first_offset, arguments.depth, chunk_values);
    uint4 b_chunk = nk_dots_widened_chunk_apple10_(b_line, walk_start + first_offset, arguments.depth, chunk_values);
    uchar a_code = a_scales ? a_scales[walk_start / block_dimensions] : 0,
          b_code = b_scales ? b_scales[walk_start / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        float const a_scale = nk_dots_relative_scale_ue8m0_metal_(a_code, a_base);
        float const b_scale = nk_dots_relative_scale_ue8m0_metal_(b_code, b_base);
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            a_quads[quad] = bfloat4(float4(nk_e2m3x4_to_f16x4_shifted_metal_(a_chunk[quad])) * a_scale),
            b_quads[quad] = bfloat4(float4(nk_e2m3x4_to_f16x4_shifted_metal_(b_chunk[quad])) * b_scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while `matmul2d` multiplies this one
        a_chunk = nk_dots_widened_chunk_apple10_(a_line, next_start + first_offset, arguments.depth, chunk_values);
        b_chunk = nk_dots_widened_chunk_apple10_(b_line, next_start + first_offset, arguments.depth, chunk_values);
        a_code = a_scales && next_start < arguments.depth ? a_scales[next_start / block_dimensions] : 0;
        b_code = b_scales && next_start < arguments.depth ? b_scales[next_start / block_dimensions] : 0;
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_mxfp6e2m3_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                     threadgroup nk_dots_shared_mxfp6e2m3_apple10_t &shared,
                                     thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                     uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp6e2m3_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                             simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple10_<nk::e2m3_t>(accumulators, slot, arguments, &shared.rebase, piece,
                                                          first_row, first_column, 0);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple10_<nk::e2m3_t>(accumulators, arguments, shared.rebase, first_row, first_column, factor);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e2m3_t>(metric, arguments, norms, norms + side, side, first_row,
                                                         first_column, thread_index, lane,
                                                         nk_dots_simdgroups_apple10_k * 32);
}

using nk_dots_shared_mxfp6e3m2_apple10_t = nk_dots_rebased_shared_apple10_t;

/** Walks @p piece of an MXFP6 E3M2 tile into @p accumulators , zeroed first, and its first row and
 *  column into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A
 *  template only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_mxfp6e3m2_apple10_(threadgroup nk_dots_shared_mxfp6e3m2_apple10_t &shared,
                                              nk_dots_metric_t metric,
                                              constant nk_dots_tile_arguments_metal_t &arguments,
                                              thread nk_dots_piece_metal_t const &piece,
                                              thread tile_type_ &accumulators, thread nk_dots_tile_position_t &position,
                                              uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k, block_dimensions = 32;
    constexpr uint chunk_values = nk::e3m2_t::chunk_values, chunks_per_line = step / chunk_values;
    static_assert(side * chunks_per_line == nk_dots_simdgroups_apple10_k * 32, "a chunk of A and of B per thread");
    static_assert(step == block_dimensions, "a line reads one block scale per step");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_scaled_norms_mxfp6e3m2_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor,
                                              side, norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    uint const line = thread_index / chunks_per_line, first_offset = thread_index % chunks_per_line * chunk_values;
    device uchar const *a_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 0, line);
    device uchar const *b_line = nk_dots_widened_line_apple10_(arguments, first_row, first_column, 1, line);
    device uchar const *a_scales =
        a_line ? (device uchar const *)arguments.a_scales + (first_row + line) * arguments.a_scales_stride : nullptr;
    device uchar const *b_scales =
        b_line ? (device uchar const *)arguments.b_scales + (first_column + line) * arguments.b_scales_stride : nullptr;
    // The decoders' powers of two fold into the relative scales
    int const a_base = shared.rebase.bases[0][line] - 12, b_base = shared.rebase.bases[1][line] - 12;
    threadgroup bfloat4 *a_quads = (threadgroup bfloat4 *)&shared.a_stage[line][first_offset];
    threadgroup bfloat4 *b_quads = (threadgroup bfloat4 *)&shared.b_stage[line][first_offset];

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 a_chunk = nk_dots_widened_chunk_apple10_(a_line, walk_start + first_offset, arguments.depth, chunk_values);
    uint4 b_chunk = nk_dots_widened_chunk_apple10_(b_line, walk_start + first_offset, arguments.depth, chunk_values);
    uchar a_code = a_scales ? a_scales[walk_start / block_dimensions] : 0,
          b_code = b_scales ? b_scales[walk_start / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        float const a_scale = nk_dots_relative_scale_ue8m0_metal_(a_code, a_base);
        float const b_scale = nk_dots_relative_scale_ue8m0_metal_(b_code, b_base);
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            a_quads[quad] = bfloat4(float4(nk_e3m2x4_to_f16x4_shifted_metal_(a_chunk[quad])) * a_scale),
            b_quads[quad] = bfloat4(float4(nk_e3m2x4_to_f16x4_shifted_metal_(b_chunk[quad])) * b_scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while `matmul2d` multiplies this one
        a_chunk = nk_dots_widened_chunk_apple10_(a_line, next_start + first_offset, arguments.depth, chunk_values);
        b_chunk = nk_dots_widened_chunk_apple10_(b_line, next_start + first_offset, arguments.depth, chunk_values);
        a_code = a_scales && next_start < arguments.depth ? a_scales[next_start / block_dimensions] : 0;
        b_code = b_scales && next_start < arguments.depth ? b_scales[next_start / block_dimensions] : 0;
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_mxfp6e3m2_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                     threadgroup nk_dots_shared_mxfp6e3m2_apple10_t &shared,
                                     thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                     uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp6e3m2_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                             simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple10_<nk::e3m2_t>(accumulators, slot, arguments, &shared.rebase, piece,
                                                          first_row, first_column, 0);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple10_<nk::e3m2_t>(accumulators, arguments, shared.rebase, first_row, first_column, factor);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e3m2_t>(metric, arguments, norms, norms + side, side, first_row,
                                                         first_column, thread_index, lane,
                                                         nk_dots_simdgroups_apple10_k * 32);
}

using nk_dots_shared_mxfp4_apple10_t = nk_dots_rebased_shared_apple10_t;

/** Walks @p piece of an MXFP4 tile into @p accumulators , zeroed first, and its first row and
 *  column into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A
 *  template only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_mxfp4_apple10_(threadgroup nk_dots_shared_mxfp4_apple10_t &shared, nk_dots_metric_t metric,
                                          constant nk_dots_tile_arguments_metal_t &arguments,
                                          thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                          thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                          uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k, block_dimensions = 32;
    constexpr uint chunk_values = nk::e2m1x2_t::chunk_values;
    static_assert(chunk_values == step && 2 * side == nk_dots_simdgroups_apple10_k * 32, "a line per thread");
    static_assert(step == block_dimensions, "a line reads one block scale per step");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_scaled_norms_mxfp4_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor, side,
                                          norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    uint const operand = thread_index / side, line = thread_index % side;
    device uchar const *codes = nk_dots_widened_line_apple10_(arguments, first_row, first_column, operand, line);
    uint const vector = (operand ? first_column : first_row) + line;
    device uchar const *scales = !codes ? nullptr
                                 : operand
                                     ? (device uchar const *)arguments.b_scales + vector * arguments.b_scales_stride
                                     : (device uchar const *)arguments.a_scales + vector * arguments.a_scales_stride;
    // The decoder's 2⁻¹⁴ folds into the relative scales
    int const base = shared.rebase.bases[operand][line] - 14;
    threadgroup bfloat4 *stage_quads = (threadgroup bfloat4 *)(operand ? shared.b_stage[line] : shared.a_stage[line]);

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunk = nk_dots_widened_chunk_apple10_(codes, walk_start, arguments.depth, chunk_values);
    uchar code = scales ? scales[walk_start / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        float const scale = nk_dots_relative_scale_ue8m0_metal_(code, base);
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            stage_quads[quad] = bfloat4(float4(nk_e2m1x4_to_f16x4_shifted_metal_(chunk[quad / 2] >> (quad % 2 * 16))) *
                                        scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunk and scale load while `matmul2d` multiplies this one
        chunk = nk_dots_widened_chunk_apple10_(codes, next_start, arguments.depth, chunk_values);
        code = scales && next_start < arguments.depth ? scales[next_start / block_dimensions] : 0;
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 1, position.norm_scale = 1;
}

void nk_dots_tile_mxfp4_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                 threadgroup nk_dots_shared_mxfp4_apple10_t &shared,
                                 thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                 uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup bfloat, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp4_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                         simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple10_<nk::e2m1x2_t>(accumulators, slot, arguments, &shared.rebase, piece,
                                                            first_row, first_column, 0);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple10_<nk::e2m1x2_t>(accumulators, arguments, shared.rebase, first_row, first_column,
                                                factor);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e2m1x2_t>(metric, arguments, norms, norms + side, side, first_row,
                                                           first_column, thread_index, lane,
                                                           nk_dots_simdgroups_apple10_k * 32);
}

/*  The NVFP4 tile is the E2M1 one with each shifted code times its UE4M3 block scale as it stages:
 *  those halves are the exact products times 2⁻¹⁴, multiples of 2⁻²⁴, and their products exact in
 *  @c float, so @c matmul2d sums the whole depth into one tile, zeroed once and drained once, and
 *  only the sums round. Each block's scale decodes once per step. */

using nk_dots_shared_nvfp4_apple10_t = nk_dots_widened_shared_apple10_t;

/** Walks @p piece of an NVFP4 tile into @p accumulators , zeroed first, and its first row and
 *  column into @p position , as the CUDA tiers' main loops do; its norms stay in @p shared . A
 *  template only over the cooperative tensor type @c matmul2d returns. */
template <typename tile_type_>
void nk_dots_tile_mainloop_nvfp4_apple10_(threadgroup nk_dots_shared_nvfp4_apple10_t &shared, nk_dots_metric_t metric,
                                          constant nk_dots_tile_arguments_metal_t &arguments,
                                          thread nk_dots_piece_metal_t const &piece, thread tile_type_ &accumulators,
                                          thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                          uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    constexpr uint chunk_values = nk::e2m1x2_t::chunk_values;
    static_assert(chunk_values == step && 2 * side == nk_dots_simdgroups_apple10_k * 32, "a line per thread");
    uint const first_row = piece.first_row, first_column = piece.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    if (metric != nk_dots_metric_dot_k && !piece.first_slab)
        nk_dots_scaled_norms_nvfp4_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor, side,
                                          norms);
    uint const operand = thread_index / side, line = thread_index % side;
    device uchar const *codes = nk_dots_widened_line_apple10_(arguments, first_row, first_column, operand, line);
    uint const vector = (operand ? first_column : first_row) + line;
    device uchar const *scales = !codes ? nullptr
                                 : operand
                                     ? (device uchar const *)arguments.b_scales + vector * arguments.b_scales_stride
                                     : (device uchar const *)arguments.a_scales + vector * arguments.a_scales_stride;
    threadgroup half4 *stage_quads = (threadgroup half4 *)(operand ? shared.b_stage[line] : shared.a_stage[line]);

    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    stage_tensor_t a_tile(&shared.a_stage[0][0], extents<int32_t, step, side>()),
        b_tile(&shared.b_stage[0][0], extents<int32_t, step, side>());
    for (uint16_t index = 0; index < accumulators.get_capacity(); ++index)
        if (accumulators.is_valid_element(index)) accumulators[index] = 0;

    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunk = nk_dots_widened_chunk_apple10_(codes, walk_start, arguments.depth, chunk_values);
    uint scale_pair = nk_dots_scale_pair_ue4m3_metal_(scales, walk_start, arguments.depth);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        half const first_scale = half(as_type<float>(nk_ue4m3_to_f32_metal_(scale_pair & 0xFFu)));
        half const second_scale = half(as_type<float>(nk_ue4m3_to_f32_metal_(scale_pair >> 8)));
        for (uint quad = 0; quad != chunk_values / 4; ++quad)
            stage_quads[quad] = nk_e2m1x4_to_f16x4_shifted_metal_(chunk[quad / 2] >> (quad % 2 * 16)) *
                                (quad < 4 ? first_scale : second_scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunk loads while `matmul2d` multiplies this one
        chunk = nk_dots_widened_chunk_apple10_(codes, next_start, arguments.depth, chunk_values);
        scale_pair = nk_dots_scale_pair_ue4m3_metal_(scales, next_start, arguments.depth);
        multiply.run(a_tile, b_tile, accumulators);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.row_norm = 0, position.column_norm = 0, position.output_scale = 268435456.0f, position.norm_scale = 1;
}

void nk_dots_tile_nvfp4_apple10_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                 threadgroup nk_dots_shared_nvfp4_apple10_t &shared,
                                 thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                 uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple10_k, step = nk_dots_widened_step_apple10_k;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float *norms = (threadgroup float *)&shared.norms[0][0];
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_dots_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, step, side>, tensor_inline>;
    auto accumulators = multiply.template get_destination_cooperative_tensor<stage_tensor_t, stage_tensor_t, float>();
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_nvfp4_apple10_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                         simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple10_<nk::e2m1x2_t>(accumulators, slot, arguments, nullptr, piece, first_row,
                                                            first_column, 28);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_unshift_tile_apple10_(accumulators, 28, factor);
    nk_dots_store_f32_apple10_(metric, accumulators, arguments, first_row, first_column, side, norms);
}

#pragma region Kernels

nk_define_dots_tile_metal_(dot, i8, apple10, nk_dots_tile_i8_apple10_)
nk_define_dots_tile_metal_(dot, u8, apple10, nk_dots_tile_u8_apple10_)
nk_define_dots_tile_metal_(dot, f16, apple10, nk_dots_tile_f16_apple10_)
nk_define_dots_tile_metal_(dot, bf16, apple10, nk_dots_tile_bf16_apple10_)
nk_define_dots_tile_metal_(dot, e4m3, apple10, nk_dots_tile_e4m3_apple10_)
nk_define_dots_tile_metal_(dot, e5m2, apple10, nk_dots_tile_e5m2_apple10_)
nk_define_dots_tile_metal_(dot, e3m2, apple10, nk_dots_tile_e3m2_apple10_)
nk_define_dots_tile_metal_(dot, e2m3, apple10, nk_dots_tile_e2m3_apple10_)
nk_define_dots_tile_metal_(dot, e2m1, apple10, nk_dots_tile_e2m1_apple10_)
nk_define_dots_tile_metal_(dot, mxfp8e4m3, apple10, nk_dots_tile_mxfp8e4m3_apple10_)
nk_define_dots_tile_metal_(dot, mxfp8e5m2, apple10, nk_dots_tile_mxfp8e5m2_apple10_)
nk_define_dots_tile_metal_(dot, mxfp6e2m3, apple10, nk_dots_tile_mxfp6e2m3_apple10_)
nk_define_dots_tile_metal_(dot, mxfp6e3m2, apple10, nk_dots_tile_mxfp6e3m2_apple10_)
nk_define_dots_tile_metal_(dot, mxfp4, apple10, nk_dots_tile_mxfp4_apple10_)
nk_define_dots_tile_metal_(dot, nvfp4, apple10, nk_dots_tile_nvfp4_apple10_)
nk_define_dots_tile_metal_(dot, i4, apple10, nk_dots_tile_i4_apple10_)
nk_define_dots_tile_metal_(dot, u4, apple10, nk_dots_tile_u4_apple10_)
nk_define_dots_tile_metal_(dot, small_i4, apple10, nk_dots_tile_small_i4_apple10_)
nk_define_dots_tile_metal_(dot, small_u4, apple10, nk_dots_tile_small_u4_apple10_)

#pragma endregion Kernels
