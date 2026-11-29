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

/** The norms of an in-band tile's rows of A, and for a Gram matrix of its columns of B, one
 *  simdgroup per line through @c nk_lane_sumsq_metal_, as the pack sums them, so they equal packed
 *  norms bit for bit; a packed B's come from its pack. The caller's barrier publishes them. */
template <typename dtype_, uint side_>
void nk_cross_row_norms_apple10_(constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                                 threadgroup typename dtype_::norm_t (*norms)[side_], uint simdgroup, uint lane) {
    using norm_t = typename dtype_::norm_t;
    uint const lines = arguments.upper_triangle ? 2 * side_ : side_;
    for (uint line = simdgroup; line < lines; line += nk_cross_simdgroups_apple10_k) {
        uint const operand = line / side_, index = line % side_;
        uint const vector = (operand ? first_column : first_row) + index;
        bool const present = vector < (operand ? arguments.column_count : arguments.rows_end);
        ulong const address = operand ? arguments.b + vector * arguments.b_stride
                                      : arguments.a + vector * arguments.a_stride;
        norm_t const norm = present ? simd_sum(nk_lane_sumsq_metal_<dtype_>(address, arguments.depth, lane)) : 0;
        if (lane == 0) norms[operand][index] = norm;
    }
    if (arguments.upper_triangle) return;
    device norm_t const *packed_norms = (device norm_t const *)(arguments.b +
                                                                arguments.column_count * arguments.b_stride);
    for (uint index = simdgroup * 32 + lane; index < side_; index += nk_cross_simdgroups_apple10_k * 32)
        norms[1][index] = first_column + index < arguments.column_count ? packed_norms[first_column + index]
                                                                        : norm_t(0);
}

/** Stores one accumulated tile: dots off the diagonal through the bounded tensor store, everything
 *  else cell by cell, distances from the tile's norms. */
template <typename accumulator_type_, typename tile_type_, typename norm_type_, uint side_>
void nk_cross_store_apple10_(nk_cross_metric_metal_t metric, thread tile_type_ &tile,
                             constant nk_cross_arguments_metal_t &arguments, uint first_row, uint first_column,
                             threadgroup norm_type_ (*norms)[side_]) {
    bool const on_diagonal = arguments.upper_triangle != 0 && first_row + side_ > first_column;
    if (metric == nk_cross_dot_metal_k && !on_diagonal) {
        tensor<device accumulator_type_, dextents<int32_t, 2>, tensor_inline> c_cells(
            (device accumulator_type_ *)arguments.c, dextents<int32_t, 2>(arguments.column_count, arguments.rows_end),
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
        c[row * arguments.c_stride + column] = nk_cross_output_metal_(
            metric, nk_cross_cell_metal_(arguments, row, column), accumulator_type_(tile[index]),
            norms[0][row - first_row], norms[1][column - first_column]);
    }
}

/**
 *  @brief One @b [64,64] tile of C = A × Bᵀ, with B given row-major as @b [columns,depth], read
 *      by @c matmul2d straight from device memory.
 *  @tparam dtype_ The operands' dtype, whose @c raw_t is the element type @c matmul2d reads.
 *  @tparam accumulator_type_ The cooperative tensor's accumulator, which dots store bit for bit.
 */
template <typename dtype_, typename accumulator_type_>
void nk_cross_tile_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                            threadgroup nk_cross_shared_apple10_t &shared, uint2 group, uint simdgroup, uint lane) {
    using raw_t = typename dtype_::raw_t;
    using norm_t = typename dtype_::norm_t;
    constexpr uint side = nk_cross_tile_apple10_k;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal
    threadgroup norm_t(*norms)[side] = (threadgroup norm_t(*)[side])shared.norms;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_apple10_<dtype_>(arguments, first_row, first_column, norms, simdgroup, lane);

    // `matmul2d` rejects `const` element types, so the operands shed it; neither is ever written.
    device raw_t *a = (device raw_t *)arguments.a;
    device raw_t *b = (device raw_t *)arguments.b;
    tensor<device raw_t, dextents<int32_t, 2>, tensor_inline> a_rows(
        a, dextents<int32_t, 2>(arguments.depth, arguments.rows_end),
        array<int32_t, 2> {1, (int32_t)(arguments.a_stride / sizeof(raw_t))});
    tensor<device raw_t, dextents<int32_t, 2>, tensor_inline> b_columns(
        b, dextents<int32_t, 2>(arguments.depth, arguments.column_count),
        array<int32_t, 2> {1, (int32_t)(arguments.b_stride / sizeof(raw_t))});
    auto a_tile = a_rows.slice(0, first_row);
    auto b_tile = b_columns.slice(0, first_column);

    constexpr auto descriptor = matmul2d_descriptor(side, side, static_cast<int>(dynamic_extent),
                                                    /*transpose_left=*/false, /*transpose_right=*/true,
                                                    /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    auto tile =
        multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), accumulator_type_>();
#pragma unroll
    for (uint16_t index = 0; index < tile.get_capacity(); ++index)
        if (tile.is_valid_element(index)) tile[index] = 0;
    multiply.run(a_tile, b_tile, tile);
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_apple10_<accumulator_type_>(metric, tile, arguments, first_row, first_column, norms);
}

/**
 *  @brief One @b [64,64] tile of C = A × Bᵀ over a format @c matmul2d cannot read, widened to
 *      @c half 64 dimensions at a time through staged threadgroup tiles, accumulated in @c float.
 *
 *  Staging zero-pads past the last row, column and dimension, so every step multiplies full static
 *  tiles and @c matmul2d checks no bounds. Each thread widens aligned 4-byte words, a row's last
 *  one a byte at a time so no load passes a row's bytes, and consecutive threads read consecutive
 *  words of one row.
 */
template <typename dtype_>
void nk_cross_widened_tile_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                    threadgroup nk_cross_widened_shared_apple10_t &shared, uint2 group,
                                    uint thread_index, uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    constexpr uint per_value = dtype_::dimensions_per_value, words_per_line = side / 4 / per_value;
    uint const first_row = arguments.rows_begin + group.y * side;
    uint const first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal, group-uniform
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup float (*norms)[side] = (threadgroup float (*)[side])shared.norms;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_apple10_<dtype_>(arguments, first_row, first_column, norms, simdgroup, lane);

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
            uint const line = word / words_per_line, word_in_line = word % words_per_line;
            uint const first_dimension = depth_start + word_in_line * 4 * per_value;
            uint const row = first_row + line, column = first_column + line;
            ulong const byte = (depth_start / per_value) + word_in_line * 4;
            uint const left = first_dimension < arguments.depth ? arguments.depth - first_dimension : 0;
            uint const tail_bytes = left * 16 / dtype_::chunk_values;
            bool const whole = left >= 4 * per_value;
            device uchar const *a_bytes = a + row * arguments.a_stride + byte;
            device uchar const *b_bytes = b + column * arguments.b_stride + byte;
            device uint const *a_word = (device uint const *)a_bytes;
            device uint const *b_word = (device uint const *)b_bytes;
            uint4 a_words = uint4(0), b_words = uint4(0);
            if (row < arguments.rows_end)
                a_words = whole ? uint4(a_word[0], 0, 0, 0) : nk_tail_load_metal_(a_bytes, tail_bytes);
            if (column < arguments.column_count)
                b_words = whole ? uint4(b_word[0], 0, 0, 0) : nk_tail_load_metal_(b_bytes, tail_bytes);
            threadgroup half4 *a_quads = (threadgroup half4 *)&shared.a_stage[line][first_dimension - depth_start];
            threadgroup half4 *b_quads = (threadgroup half4 *)&shared.b_stage[line][first_dimension - depth_start];
            for (uint part = 0; part != per_value; ++part)
                a_quads[part] = dtype_::quad(a_words, part), b_quads[part] = dtype_::quad(b_words, part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (metric != nk_cross_dot_metal_k) threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_cross_store_apple10_<float>(metric, tile, arguments, first_row, first_column, norms);
}

/** One tile of 4-bit integers, @p side_ on a side: A widened to bytes 64 dimensions at a time, B
 *  staged as stored where @c matmul2d reads nibble pairs, and widened like A where it cannot. */
template <typename dtype_, typename input_type_, typename packed_type_, typename storage_type_, uint side_>
void nk_cross_int4_tile_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup uchar (*a_stage_bytes)[64],
                                 threadgroup uchar (*b_stage_bytes)[nk_cross_int4_pitch_apple10_k],
                                 threadgroup uint (*norm_words)[side_], uint2 group, uint thread_index, uint simdgroup,
                                 uint lane) {
    using norm_t = typename dtype_::norm_t;
    constexpr uint side = side_, step = 64, threads = nk_cross_simdgroups_apple10_k * 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup input_type_(*a_stage)[step] = (threadgroup input_type_(*)[step])a_stage_bytes;
    threadgroup storage_type_(*b_stage)[nk_cross_int4_pitch_apple10_k] =
        (threadgroup storage_type_(*)[nk_cross_int4_pitch_apple10_k])b_stage_bytes;
    threadgroup norm_t(*norms)[side] = (threadgroup norm_t(*)[side])norm_words;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_row_norms_apple10_<dtype_>(arguments, first_row, first_column, norms, simdgroup, lane);
    constexpr auto descriptor = matmul2d_descriptor(side, side, step, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    tensor<threadgroup input_type_, extents<int32_t, step, side>, tensor_inline> a_tile(&a_stage[0][0],
                                                                                        extents<int32_t, step, side>());
    using packed_tensor_t = tensor<threadgroup packed_type_, extents<int32_t, step, side>, tensor_inline>;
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
                                        ? input_type_(dtype_::load(a + row * arguments.a_stride, dimension))
                                        : input_type_(0);
            if constexpr (!nk_cross_int4_native_apple10_k) {
                uint const column = first_column + line;
                b_stage[line][offset] = column < arguments.column_count && dimension < arguments.depth
                                            ? input_type_(dtype_::load(b + column * arguments.b_stride, dimension))
                                            : input_type_(0);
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
    nk_cross_store_apple10_<int>(metric, tile, arguments, first_row, first_column, norms);
}

/** One @b [32,32] tile of block-scaled C = A × Bᵀ, a block at a time; a distance tile's norms run
 *  sequentially per row, after the diagonal exit. */
template <typename dtype_, uint block_size_, nk_cross_scale_metal_t scale_>
void nk_cross_scaled_tile_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                   threadgroup nk_cross_scaled_shared_apple10_t &shared, uint2 group,
                                   uint thread_index) {
    constexpr uint side = nk_cross_scaled_tile_apple10_k, threads = nk_cross_simdgroups_apple10_k * 32;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    device float const *a_tensor_pointer = (device float const *)arguments.a_tensor_scale;
    device float const *b_tensor_pointer = (device float const *)arguments.b_tensor_scale;
    float const a_tensor = arguments.a_tensor_present ? *a_tensor_pointer : 1;
    float const b_tensor = arguments.b_tensor_present ? *b_tensor_pointer : 1;
    threadgroup half(*a_stage)[block_size_] = (threadgroup half(*)[block_size_])shared.a_stage;
    threadgroup half(*b_stage)[block_size_] = (threadgroup half(*)[block_size_])shared.b_stage;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_metal_<dtype_, block_size_, scale_, side>(a, b, a_scales, b_scales, a_tensor, b_tensor,
                                                                        arguments, group, thread_index, shared.norms);
    constexpr auto descriptor = matmul2d_descriptor(side, side, block_size_, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<nk_cross_simdgroups_apple10_k>> multiply;
    using stage_tensor_t = tensor<threadgroup half, extents<int32_t, block_size_, side>, tensor_inline>;
    stage_tensor_t a_tile(&a_stage[0][0], extents<int32_t, block_size_, side>()),
        b_tile(&b_stage[0][0], extents<int32_t, block_size_, side>());
    auto tile = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
    nk_cross_scaled_sum_metal_t sums[side * side / threads];
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) sums[index] = {float2(0), 0};
    for (uint block = 0; block != arguments.depth / block_size_; ++block) {
        for (uint cell = thread_index; cell < side * block_size_; cell += threads) {
            uint const line = cell / block_size_, offset = cell % block_size_;
            uint const row = first_row + line, column = first_column + line;
            a_stage[line][offset] = row < arguments.rows_end
                                        ? half(dtype_::load(a + row * arguments.a_stride, block * block_size_ + offset))
                                        : half(0);
            b_stage[line][offset] = column < arguments.column_count ? half(dtype_::load(b + column * arguments.b_stride,
                                                                                        block * block_size_ + offset))
                                                                    : half(0);
            nk_cross_scaled_stage_metal_<scale_>(a_stage[line][offset], b_stage[line][offset], arguments, a_scales,
                                                 b_scales, row, column, block);
        }
        for (uint16_t index = 0; index < tile.get_capacity(); ++index)
            if (tile.is_valid_element(index)) tile[index] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, tile);
        for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
            if (!tile.is_valid_element(index)) continue;
            auto const cell = tile.get_multidimensional_index(index);
            uint const column = first_column + uint(cell[0]), row = first_row + uint(cell[1]);
            if (row < arguments.rows_end && column < arguments.column_count)
                nk_cross_scaled_block_add_metal_<scale_>(
                    sums[index], tile[index],
                    scale_ == nk_cross_scale_e4m3_metal_k ? 0x38 : a_scales[row * arguments.a_scales_stride + block],
                    scale_ == nk_cross_scale_e4m3_metal_k ? 0x38
                                                          : b_scales[column * arguments.b_scales_stride + block]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint const tensor_product = nk_cross_tensor_product_metal_(a_tensor, b_tensor);
    device uint *c = (device uint *)arguments.c;
    for (uint16_t index = 0; index < tile.get_capacity(); ++index) {
        if (!tile.is_valid_element(index)) continue;
        auto const cell = tile.get_multidimensional_index(index);
        uint const column = first_column + uint(cell[0]), row = first_row + uint(cell[1]);
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        c[row * arguments.c_stride + column] = nk_cross_output_metal_(
            metric, nk_cross_cell_metal_(arguments, row, column),
            nk_cross_scaled_dot_metal_(sums[index], tensor_product), shared.norms[0][row - first_row],
            shared.norms[1][column - first_column]);
    }
}

/*  Each dtype's Neural Accelerator tile, beside the threadgroup memory its entries declare. */

using nk_cross_shared_i8_apple10_t = nk_cross_shared_apple10_t;
void nk_cross_tile_i8_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_i8_apple10_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_apple10_<nk::i8_t, int>(metric, arguments, shared, group, simdgroup, lane);
}

using nk_cross_shared_u8_apple10_t = nk_cross_shared_apple10_t;
void nk_cross_tile_u8_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_u8_apple10_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_apple10_<nk::u8_t, int>(metric, arguments, shared, group, simdgroup, lane);
}

using nk_cross_shared_f16_apple10_t = nk_cross_shared_apple10_t;
void nk_cross_tile_f16_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_f16_apple10_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_tile_apple10_<nk::f16_t, float>(metric, arguments, shared, group, simdgroup, lane);
}

using nk_cross_shared_bf16_apple10_t = nk_cross_shared_apple10_t;
void nk_cross_tile_bf16_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_bf16_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    nk_cross_tile_apple10_<nk::bf16_t, float>(metric, arguments, shared, group, simdgroup, lane);
}

using nk_cross_shared_e4m3_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e4m3_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e4m3_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    nk_cross_widened_tile_apple10_<nk::e4m3_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e5m2_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e5m2_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e5m2_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    nk_cross_widened_tile_apple10_<nk::e5m2_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e3m2_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e3m2_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e3m2_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    nk_cross_widened_tile_apple10_<nk::e3m2_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e2m3_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e2m3_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e2m3_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    nk_cross_widened_tile_apple10_<nk::e2m3_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e2m1_apple10_t = nk_cross_widened_shared_apple10_t;
void nk_cross_tile_e2m1_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_e2m1_apple10_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    nk_cross_widened_tile_apple10_<nk::e2m1x2_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_i4_apple10_t = nk_cross_int4_shared_apple10_t;
void nk_cross_tile_i4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_i4_apple10_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_int4_tile_apple10_<nk::i4x2_t, int8_t, nk_i4_operand_apple10_t, nk_i4_storage_apple10_t>(
        metric, arguments, shared.a_stage, shared.b_stage, shared.norms, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_u4_apple10_t = nk_cross_int4_shared_apple10_t;
void nk_cross_tile_u4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_u4_apple10_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_int4_tile_apple10_<nk::u4x2_t, uchar, nk_u4_operand_apple10_t, nk_u4_storage_apple10_t>(
        metric, arguments, shared.a_stage, shared.b_stage, shared.norms, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_small_i4_apple10_t = nk_cross_small_int4_shared_apple10_t;
void nk_cross_tile_small_i4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                     threadgroup nk_cross_shared_small_i4_apple10_t &shared, uint2 group,
                                     uint thread_index, uint simdgroup, uint lane) {
    nk_cross_int4_tile_apple10_<nk::i4x2_t, int8_t, nk_i4_operand_apple10_t, nk_i4_storage_apple10_t>(
        metric, arguments, shared.a_stage, shared.b_stage, shared.norms, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_small_u4_apple10_t = nk_cross_small_int4_shared_apple10_t;
void nk_cross_tile_small_u4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                     threadgroup nk_cross_shared_small_u4_apple10_t &shared, uint2 group,
                                     uint thread_index, uint simdgroup, uint lane) {
    nk_cross_int4_tile_apple10_<nk::u4x2_t, uchar, nk_u4_operand_apple10_t, nk_u4_storage_apple10_t>(
        metric, arguments, shared.a_stage, shared.b_stage, shared.norms, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_mxfp8e4m3_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp8e4m3_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                      threadgroup nk_cross_shared_mxfp8e4m3_apple10_t &shared, uint2 group,
                                      uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple10_<nk::e4m3_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                               thread_index);
}

using nk_cross_shared_mxfp8e5m2_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp8e5m2_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                      threadgroup nk_cross_shared_mxfp8e5m2_apple10_t &shared, uint2 group,
                                      uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple10_<nk::e5m2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                               thread_index);
}

using nk_cross_shared_mxfp6e2m3_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp6e2m3_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                      threadgroup nk_cross_shared_mxfp6e2m3_apple10_t &shared, uint2 group,
                                      uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple10_<nk::e2m3_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                               thread_index);
}

using nk_cross_shared_mxfp6e3m2_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp6e3m2_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                      threadgroup nk_cross_shared_mxfp6e3m2_apple10_t &shared, uint2 group,
                                      uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple10_<nk::e3m2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                               thread_index);
}

using nk_cross_shared_mxfp4_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_mxfp4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                  threadgroup nk_cross_shared_mxfp4_apple10_t &shared, uint2 group, uint thread_index,
                                  uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple10_<nk::e2m1x2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                                 thread_index);
}

using nk_cross_shared_nvfp4_apple10_t = nk_cross_scaled_shared_apple10_t;
void nk_cross_tile_nvfp4_apple10_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                  threadgroup nk_cross_shared_nvfp4_apple10_t &shared, uint2 group, uint thread_index,
                                  uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple10_<nk::e2m1x2_t, 16, nk_cross_scale_e4m3_metal_k>(metric, arguments, shared, group,
                                                                                 thread_index);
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
