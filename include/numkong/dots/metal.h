/**
 *  @file include/numkong/dots/metal.h
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batched Dot Products on the SIMT cores of every Apple GPU, launched from C.
 *
 *  @sa c/numkong/dots.h
 *  @sa include/numkong/dots/metal.metal, the kernels this embeds
 *  @sa include/numkong/dots/simt.cuh, the CUDA and ROCm sibling
 *
 *  Every signature matches the @c cuda capability's, with an @c id<MTLCommandQueue> as the stream.
 *  The kernels travel as their own <tt>.metal</tt> source, embedded here and compiled on the device at
 *  first use under Metal 4.0, which every Apple GPU from family 7 runs from macOS 26.
 *  The pack, its shape reader and the launch core serve @c apple9 and @c apple10 too.
 *
 *  Each launcher writes its operands' GPU addresses into the kernel's launch record, the one buffer
 *  slot it binds, and keeps their allocations resident for the call through @c useResource.
 *
 *  Tiles are scheduled as @c nk_dots_launch_cuda_ schedules them, with the same helpers under
 *  @c _metal_ names: whole tiles a grid stride apart over the resident groups, the rest cut along
 *  the depth into equal pieces turned to a common clock, whose partials land in two slots per group
 *  of the caller's workspace for a join to sum in ascending group order. Where Metal differs:
 *
 *  - A slab is the tier's own step rather than CUDA's 64 bytes: 16 dimensions on @c metal, 32 on
 *    @c apple9, and on @c apple10 32 staged, 64 for 4-bit integers, or 64 bytes read in place.
 *  - The stamp walks a group's pieces and hands each tile function one, its two runs as one sweep
 *    from its turn, so a tile's sums, a cooperative tensor on @c apple10, live in a single call.
 *    A tile @c matmul2d reads in place takes its piece's slabs in one multiply.
 *  - Partials are 4 bytes wide for plain dtypes and 8 for block-scaled ones: no Apple GPU has F64.
 *  - Metal reports no resident group count, so the core count comes from the IORegistry, read
 *    once per device.
 *  - The join is a second dispatch of the same command buffer, after a buffer barrier.
 *  - On @c apple10 a metric's norms scan whole rows, so only the piece starting the depth keeps
 *    them, and the others leave zeros.
 *  - The 32-wide 4-bit tiles of small outputs on @c apple10 run whole.
 *  - A launch that cuts nothing runs a group per tile, each calling its tile once, as a loop
 *    around a tile slows every tile on Apple GPUs.
 */
#ifndef NUMKONG_DOTS_METAL_H
#define NUMKONG_DOTS_METAL_H

#if NUMKONG_ARCH_METAL_
#include "numkong/metal.h"       // `nk_metal_call_t`
#include "numkong/dots/serial.h" // `nk_dots_packed_buffer_header_t`, `nk_dots_padded_values_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_dots_source_metal_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/dots/metal.metal" suffix(, )
#embed "numkong/spatials/metal.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#pragma region Launchers

/** Side of the output tile one threadgroup owns, and the threads it runs, as in the kernels. */
enum { nk_dots_tile_metal_k = 64, nk_dots_threads_metal_k = 256 };

/** The launch record of a tile kernel, laid out as the kernels' record of the same name. It opens
 *  with the GPU addresses of A, B, C, both sides' block scales and both tensor scales, the scales 0
 *  when absent, as for every format without them, and a tensor scale 0 when absent, as its presence
 *  flag then says. */
typedef struct {
    nk_u64_t a, b, c, a_scales, b_scales, a_tensor_scale, b_tensor_scale;
    nk_u64_t a_stride, b_stride, c_stride;
    nk_u32_t rows_begin, rows_end, column_count, depth;
    nk_u32_t upper_triangle;
    nk_u64_t a_scales_stride, b_scales_stride;
    nk_u32_t a_tensor_present, b_tensor_present;
    nk_u64_t slots;
    nk_u32_t column_tiles, tile_rows, tile_columns, group_rows, tiles, whole_tiles, spread_blocks, depth_slabs, norm;
} nk_dots_tile_arguments_metal_t;

/** The launch record of a pack kernel, laid out as the kernels' record of the same name. It opens
 *  with the GPU addresses of B, the packed buffer, B's block scales and its tensor scale, the last
 *  two 0 when absent, as for every format without them. */
typedef struct {
    nk_u64_t b, b_packed, scales, tensor_scale;
    nk_u64_t b_stride, depth_bytes, row_bytes;
    nk_u32_t column_count, depth, depth_padded_values, columns_begin, columns_end;
    nk_u64_t scales_stride;
    nk_u32_t tensor_present;
} nk_dots_pack_arguments_metal_t;

nk_static_assert_(sizeof(nk_dots_tile_arguments_metal_t) == 176, nk_dots_tile_arguments_metal_must_be_176_bytes);
nk_static_assert_(sizeof(nk_dots_pack_arguments_metal_t) == 96, nk_dots_pack_arguments_metal_must_be_96_bytes);
nk_static_assert_(offsetof(nk_dots_tile_arguments_metal_t, a_stride) == 56,
                  nk_dots_tile_arguments_metal_must_open_with_7_addresses);
nk_static_assert_(offsetof(nk_dots_pack_arguments_metal_t, b_stride) == 32,
                  nk_dots_pack_arguments_metal_must_open_with_4_addresses);

/** The shortest side of a @p dtype tile: Apple10 alone compiles INT4 tiles of 32 beside 64s. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_shortest_side_metal_(nk_dtype_t dtype, nk_capability_t capability) {
    return capability == nk_cap_apple10_k && (dtype == nk_i4_k || dtype == nk_u4_k) ? 32 : 64;
}

/** The side of a launch's tiles: @p shortest_side while fewer than 32 tiles of 64 cover it. */
NUMKONG_INLINE nk_size_t nk_dots_tile_side_metal_(nk_size_t shortest_side, nk_size_t rows, nk_size_t columns) {
    nk_size_t const row_tiles = rows / 64 + (rows % 64 != 0), column_tiles = columns / 64 + (columns % 64 != 0);
    return row_tiles < 32 && column_tiles < 32 && row_tiles * column_tiles < 32 ? shortest_side : 64;
}

/** Bytes of a packed B: the header, padded code and scale rows, and one norm per column. */
NUMKONG_INLINE nk_size_t nk_dots_pack_size_metal_(nk_size_t columns, nk_size_t depth, nk_size_t depth_simd_dimensions,
                                                  nk_size_t value_bytes, nk_size_t norm_bytes,
                                                  nk_size_t dimensions_per_value, nk_size_t scales_stride) {
    if (columns > 0xFFFFFFFFu || depth > 0xFFFFFFFFu || !depth_simd_dimensions || !dimensions_per_value) return 0;
    nk_size_t const values = nk_dots_padded_values_serial_(depth, depth_simd_dimensions, dimensions_per_value,
                                                           value_bytes);
    if (values > 0xFFFFFFFFu) return 0;
    nk_size_t row_bytes, body_bytes, norms_bytes;
    if (!nk_size_mul_checked_(values, value_bytes, &row_bytes) || scales_stride > NUMKONG_SIZE_MAX - row_bytes ||
        !nk_size_mul_checked_(columns, row_bytes + scales_stride, &body_bytes) ||
        !nk_size_mul_checked_(columns, norm_bytes, &norms_bytes) ||
        body_bytes > NUMKONG_SIZE_MAX - sizeof(nk_dots_packed_buffer_header_t) ||
        norms_bytes > NUMKONG_SIZE_MAX - sizeof(nk_dots_packed_buffer_header_t) - body_bytes)
        return 0;
    return sizeof(nk_dots_packed_buffer_header_t) + body_bytes + norms_bytes;
}

/** Synchronizes, then reads the columns and depth out of a packed B's header. */
NUMKONG_INLINE nk_status_t nk_dots_packed_shape_metal_(void const *b_packed, nk_size_t *columns, nk_size_t *depth,
                                                       nk_stream_t stream) {
    if ((nk_size_t)b_packed & 15) return nk_misaligned_k;
    nk_status_t const status = nk_stream_synchronize_metal_(stream);
    if (status != nk_success_k) return status;
    nk_metal_call_t call;
    nk_status_t entered = nk_enter_metal_(stream, &call);
    if (entered != nk_success_k) return entered;
    nk_size_t offset;
    if (!nk_resolve_metal_(&call, b_packed, sizeof(nk_dots_packed_buffer_header_t), &offset))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    nk_dots_packed_buffer_header_t const *header = (nk_dots_packed_buffer_header_t const *)b_packed;
    *columns = header->column_count, *depth = header->depth_dimensions;
    return nk_abort_metal_(&call, nk_success_k);
}

/** Encodes one pack of columns [begin,end), one simdgroup per column. A @p transposed B holds
 *  depth rows of its columns, unscaled and one dimension per value. */
NUMKONG_INLINE nk_status_t nk_dots_pack_launch_metal_(char const *kernel, nk_dots_operand_t b, nk_size_t columns,
                                                      nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                      nk_size_t columns_begin, nk_size_t columns_end,
                                                      nk_size_t depth_simd_dimensions, nk_size_t value_bytes,
                                                      nk_size_t norm_bytes, nk_size_t dimensions_per_value,
                                                      nk_size_t scale_blocks, int transposed, nk_stream_t stream) {
    if ((nk_size_t)b_packed & 15) return nk_misaligned_k;
    if (columns > 0xFFFFFFFFu || depth > 0xFFFFFFFFu || !dimensions_per_value || depth % dimensions_per_value)
        return nk_unexpected_dimensions_k;
    if (columns_end > columns) columns_end = columns;
    if (columns_end <= columns_begin && columns_begin != 0) return nk_success_k;
    if (scale_blocks && columns_end > columns_begin && !b.scales) return nk_device_memory_mismatch_k;
    nk_metal_call_t call;
    nk_status_t status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t b_offset = 0, packed_offset = 0, scales_offset = 0, tensor_offset = 0;
    nk_size_t row_bytes, b_bytes;
    nk_size_t const scales_stride = scale_blocks ? nk_size_round_up_to_multiple_(scale_blocks, 16) : 0;
    if (scales_stride > 0xFFFFFFFFu) return nk_abort_metal_(&call, nk_unexpected_dimensions_k);
    nk_size_t const packed_bytes = nk_dots_pack_size_metal_(columns, depth, depth_simd_dimensions, value_bytes,
                                                            norm_bytes, dimensions_per_value, scales_stride);
    if (!packed_bytes || !nk_size_mul_checked_(depth / dimensions_per_value, value_bytes, &row_bytes) ||
        !nk_size_span_checked_(transposed || !depth ? depth : columns_end, b_stride,
                               transposed ? columns_end * value_bytes : row_bytes, &b_bytes))
        return nk_abort_metal_(&call, nk_unexpected_dimensions_k);
    nk_size_t scales_bytes;
    if (!nk_size_span_checked_(scale_blocks ? columns_end : 0, b.scales_stride, scale_blocks, &scales_bytes))
        return nk_abort_metal_(&call, nk_unexpected_dimensions_k);
    void *const b_buffer = b_bytes && columns_end > columns_begin
                               ? nk_resolve_metal_(&call, b.elements, b_bytes, &b_offset)
                               : NULL;
    void *const scales_buffer = b.scales && scales_bytes
                                    ? nk_resolve_metal_(&call, b.scales, scales_bytes, &scales_offset)
                                    : NULL;
    void *const tensor_buffer = b.tensor_scale
                                    ? nk_resolve_metal_(&call, b.tensor_scale, sizeof(nk_f32_t), &tensor_offset)
                                    : NULL;
    void *const packed_buffer = nk_resolve_metal_(&call, b_packed, packed_bytes, &packed_offset);
    if (!packed_buffer || (!b_buffer && b_bytes && columns_end > columns_begin) ||
        (b.scales && scales_bytes && !scales_buffer) || (b.tensor_scale && !tensor_buffer))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_dots_source_metal_, kernel);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);

    // An empty window reads no B, so B takes the pack's address, and absent scales take 0
    nk_dots_pack_arguments_metal_t arguments;
    arguments.b_packed = nk_count_metal_(packed_buffer, "gpuAddress") + packed_offset;
    arguments.b = b_buffer ? nk_count_metal_(b_buffer, "gpuAddress") + b_offset : arguments.b_packed;
    arguments.scales = scales_buffer ? nk_count_metal_(scales_buffer, "gpuAddress") + scales_offset : 0;
    arguments.tensor_scale = tensor_buffer ? nk_count_metal_(tensor_buffer, "gpuAddress") + tensor_offset : 0;
    nk_size_t const values = nk_dots_padded_values_serial_(depth, depth_simd_dimensions, dimensions_per_value,
                                                           value_bytes);
    arguments.b_stride = b_stride, arguments.depth_bytes = depth / dimensions_per_value * value_bytes;
    arguments.row_bytes = values * value_bytes;
    arguments.column_count = (nk_u32_t)columns, arguments.depth = (nk_u32_t)depth;
    arguments.depth_padded_values = (nk_u32_t)values;
    arguments.columns_begin = (nk_u32_t)columns_begin, arguments.columns_end = (nk_u32_t)columns_end;
    arguments.scales_stride = b.scales_stride;
    arguments.tensor_present = b.tensor_scale != NULL;

    // An empty window still writes the header when it starts at column zero, so one group runs.
    nk_size_t const simdgroups_per_group = 8;
    nk_size_t const columns_count = columns_end > columns_begin ? columns_end - columns_begin : 0;
    nk_size_t const groups = columns_count ? nk_size_divide_round_up_(columns_count, simdgroups_per_group) : 1;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_metal_size_t const grid = {groups, 1, 1}, threads = {simdgroups_per_group * 32, 1, 1};
    return nk_dispatch_metal_(&call, grid, threads);
}

/** Packs a 16-bit B from its transpose by @p kernel , into the bytes of the plain pack whose rows
 *  round up to @p depth_simd_dimensions . */
NUMKONG_INLINE nk_status_t nk_dots_pack_transposed_b16_metal_(char const *kernel, void const *b, nk_size_t columns,
                                                              nk_size_t depth, nk_size_t b_stride, void *b_packed,
                                                              nk_size_t columns_begin, nk_size_t columns_end,
                                                              nk_size_t depth_simd_dimensions, nk_stream_t stream) {
    nk_dots_operand_t const source = {b, NULL, 0, NULL};
    return nk_dots_pack_launch_metal_(kernel, source, columns, depth, b_stride, b_packed, columns_begin, columns_end,
                                      depth_simd_dimensions, sizeof(nk_u16_t), sizeof(nk_f32_t), 1, 0, 1, stream);
}

/** The launch record of a gradients kernel, laid out as the kernels' record of the same name. It
 *  opens with the GPU addresses of C's gradient, A and B's gradient. */
typedef struct {
    nk_u64_t c_gradient, a, b_gradient;
    nk_u64_t c_gradient_stride, a_stride, b_gradient_stride;
    nk_u32_t rows, columns, depth;
} nk_dots_gradients_arguments_metal_t;

nk_static_assert_(sizeof(nk_dots_gradients_arguments_metal_t) == 64,
                  nk_dots_gradients_arguments_metal_must_be_64_bytes);

/** Encodes B's gradient from C's and a 16-bit A by @p kernel , a group per output tile summing
 *  every row in order. */
NUMKONG_INLINE nk_status_t nk_dots_gradients_launch_metal_(char const *kernel, nk_f32_t const *c_gradient,
                                                           void const *a, nk_f32_t *b_gradient, nk_size_t rows,
                                                           nk_size_t columns, nk_size_t depth,
                                                           nk_size_t c_gradient_stride, nk_size_t a_stride,
                                                           nk_size_t b_gradient_stride, nk_stream_t stream) {
    if (!columns || !depth) return nk_success_k;
    if (rows > 0xFFFFFFFFu || columns > 0xFFFFFFFFu || depth > 0xFFFFFFFFu) return nk_unexpected_dimensions_k;
    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t c_offset = 0, a_offset = 0, b_offset = 0, c_bytes, a_bytes, b_bytes;
    if (!nk_size_span_checked_(rows, c_gradient_stride, columns * sizeof(nk_f32_t), &c_bytes) ||
        !nk_size_span_checked_(rows, a_stride, depth * sizeof(nk_u16_t), &a_bytes) ||
        !nk_size_span_checked_(columns, b_gradient_stride, depth * sizeof(nk_f32_t), &b_bytes))
        return nk_abort_metal_(&call, nk_unexpected_dimensions_k);
    void *const b_buffer = nk_resolve_metal_(&call, b_gradient, b_bytes, &b_offset);
    void *const c_buffer = rows ? nk_resolve_metal_(&call, c_gradient, c_bytes, &c_offset) : b_buffer;
    void *const a_buffer = rows ? nk_resolve_metal_(&call, a, a_bytes, &a_offset) : b_buffer;
    if (!b_buffer || !c_buffer || !a_buffer) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_dots_source_metal_, kernel);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
    nk_dots_gradients_arguments_metal_t arguments;
    arguments.c_gradient = nk_count_metal_(c_buffer, "gpuAddress") + c_offset;
    arguments.a = nk_count_metal_(a_buffer, "gpuAddress") + a_offset;
    arguments.b_gradient = nk_count_metal_(b_buffer, "gpuAddress") + b_offset;
    arguments.c_gradient_stride = c_gradient_stride, arguments.a_stride = a_stride;
    arguments.b_gradient_stride = b_gradient_stride;
    arguments.rows = (nk_u32_t)rows, arguments.columns = (nk_u32_t)columns, arguments.depth = (nk_u32_t)depth;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_metal_size_t const grid = {nk_size_divide_round_up_(columns, nk_dots_tile_metal_k),
                                  nk_size_divide_round_up_(depth, nk_dots_tile_metal_k), 1};
    nk_metal_size_t const threads = {nk_dots_threads_metal_k, 1, 1};
    return nk_dispatch_metal_(&call, grid, threads);
}

/** The tiles @p side square of the output rows from @p rows_begin up to @p rows_end, all of
 *  @p column_count columns, or a Gram matrix's upper triangle when @p symmetric , as
 *  @c nk_dots_output_tiles_simt_ counts them. */
NUMKONG_INLINE nk_status_t nk_dots_output_tiles_metal_(nk_size_t rows_begin, nk_size_t rows_end, nk_size_t column_count,
                                                       nk_size_t side, int symmetric, nk_size_t *tiles) {
    *tiles = 0;
    if (rows_end <= rows_begin || !column_count) return nk_success_k;
    if (rows_end > NUMKONG_SIZE_MAX - (side - 1) || column_count > NUMKONG_SIZE_MAX - (side - 1))
        return nk_unexpected_dimensions_k;
    nk_size_t const row_tiles = nk_size_divide_round_up_(rows_end - rows_begin, side);
    nk_size_t const column_tiles = nk_size_divide_round_up_(column_count, side);
    if (!symmetric)
        return nk_size_mul_checked_(row_tiles, column_tiles, tiles) ? nk_success_k : nk_unexpected_dimensions_k;
    for (nk_size_t row_tile = 0; row_tile != row_tiles; ++row_tile) {
        nk_size_t const below = (rows_begin + row_tile * side) / side;
        *tiles += below < column_tiles ? column_tiles - below : 0;
    }
    return nk_success_k;
}

/** Whether the depth of a @p dtype tile @p side square may split, for @p dots or for a metric, as
 *  @c nk_dots_splits_simt_ decides: only full-size tiles, and a block-scaled one only for dots. */
NUMKONG_CONSTEXPR int nk_dots_splits_metal_(int dots, nk_dtype_t dtype, nk_size_t side) {
    return side == nk_dots_tile_metal_k && (dots || !nk_block_scaled_format_of_dtype(dtype).block_size);
}

/** The bytes of one partial output of a dtype of @p block_size, as @c nk_dots_partial_bytes_simt_
 *  counts them: block-scaled dtypes keep wide sums, whose slices may cancel past F32's range, and
 *  others 32 bits. */
NUMKONG_INLINE nk_size_t nk_dots_partial_bytes_metal_(nk_size_t block_size) {
    return block_size ? sizeof(nk_dot_wide_sum_t) : sizeof(nk_u32_t);
}

/** The bytes of a slot for a cut piece of a tile of @p tile_rows by @p tile_columns , as
 *  @c nk_dots_slot_bytes_simt_ counts them: its partial sums of @p partial_bytes each, in rows of
 *  the tile, then its partial norms of the rows and of the columns, 32 bits each. */
NUMKONG_CONSTEXPR nk_size_t nk_dots_slot_bytes_metal_(nk_size_t tile_rows, nk_size_t tile_columns,
                                                      nk_size_t partial_bytes) {
    return tile_rows * tile_columns * partial_bytes + (tile_rows + tile_columns) * sizeof(nk_u32_t);
}

/** The grid of a launch of @p tiles tiles of @p tile_rows by @p tile_columns and @p depth_slabs
 *  deep, at most the @p resident groups, which walks @p whole_tiles whole, a whole number of grid
 *  strides, then spreads the rest over its first @p spread_blocks groups, line for line as
 *  @c nk_dots_spread_simt_ picks them on CUDA. */
NUMKONG_INLINE nk_size_t nk_dots_spread_metal_(nk_size_t tiles, nk_size_t depth_slabs, nk_size_t resident,
                                               nk_size_t tile_rows, nk_size_t tile_columns, nk_size_t slab_bytes,
                                               nk_size_t partial_bytes, nk_size_t *whole_tiles,
                                               nk_size_t *spread_blocks) {
    *whole_tiles = tiles, *spread_blocks = 0;
    if (!slab_bytes || !resident) return tiles < resident ? tiles : resident;
    nk_size_t const share_slabs_min = nk_size_divide_round_up_(2 * tile_rows * tile_columns * partial_bytes,
                                                               slab_bytes * (tile_rows + tile_columns));
    nk_size_t const whole = tiles / resident * resident, spread_tiles = tiles - whole;
    nk_size_t const cuts = depth_slabs / share_slabs_min;
    nk_size_t const spreading = spread_tiles * cuts < resident ? spread_tiles * cuts : resident;
    if (!spread_tiles || spreading < 2 * spread_tiles || spread_tiles * depth_slabs > 0xFFFFFFFFull ||
        spreading > 0xFFFFull)
        return tiles < resident ? tiles : resident;
    *whole_tiles = whole, *spread_blocks = spreading;
    return whole ? resident : spreading;
}

/** The @p tiles a launch of @p pipeline writes, the groups it runs and how it walks them, as
 *  @c nk_dots_schedule_cuda_ finds them, for tiles @p side square of slabs @p slab_bytes each,
 *  zero where the depth never splits. The @p group_rows of row tiles that sweep the columns
 *  together are, as @c nk_dots_grid_blackwell_ picks them, the side of a near-square block of the
 *  resident tiles, or 1 where that block holds every row tile and the walk turns column-major. */
NUMKONG_INLINE nk_status_t nk_dots_schedule_metal_(nk_metal_context_t const *context, void *pipeline, nk_size_t threads,
                                                   nk_size_t side, nk_size_t slab_bytes, nk_size_t partial_bytes,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_size_t column_count,
                                                   int symmetric, nk_size_t depth_slabs, nk_size_t *tiles,
                                                   nk_size_t *blocks, nk_size_t *whole_tiles, nk_size_t *spread_blocks,
                                                   nk_size_t *group_rows) {
    *tiles = 0, *blocks = 0, *whole_tiles = 0, *spread_blocks = 0, *group_rows = 1;
    nk_status_t const status = nk_dots_output_tiles_metal_(rows_begin, rows_end, column_count, side, symmetric, tiles);
    if (status != nk_success_k || !*tiles) return status;
    nk_size_t const resident = nk_resident_groups_metal_(context, threads);
    *blocks = nk_dots_spread_metal_(*tiles, depth_slabs, resident, side, side, slab_bytes, partial_bytes, whole_tiles,
                                    spread_blocks);
    if (!*spread_blocks) *blocks = *tiles;
    while (*group_rows * *group_rows < resident && *group_rows < 16) ++*group_rows;
    if (*group_rows >= nk_size_divide_round_up_(rows_end - rows_begin, side)) *group_rows = 1;
    return nk_success_k;
}

/** The workspace a launch of @p kernel from @p source takes, as @c nk_dots_workspace_cuda_ sizes
 *  it: none for whole tiles, else two slots for every group it spreads over, of partials as wide as
 *  a dtype of @p block_size keeps. */
NUMKONG_INLINE nk_status_t nk_dots_workspace_metal_(char const *source, nk_size_t threads, nk_size_t side,
                                                    char const *kernel, nk_size_t slab_dimensions, nk_size_t slab_bytes,
                                                    nk_size_t block_size, nk_size_t rows_begin, nk_size_t rows_end,
                                                    nk_size_t column_count, nk_size_t depth, int symmetric,
                                                    nk_stream_t stream, nk_workspace_t *workspace) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!slab_bytes) return nk_success_k;
    nk_metal_context_t *const context = nk_context_metal_(stream);
    if (!context) return nk_missing_gpu_k;
    void *const pipeline = nk_pipeline_metal_(context, source, kernel);
    if (!pipeline) return nk_device_code_mismatch_k;
    nk_size_t tiles, blocks, whole_tiles, spread_blocks, group_rows;
    nk_size_t const partial_bytes = nk_dots_partial_bytes_metal_(block_size);
    nk_status_t const status = nk_dots_schedule_metal_(
        context, pipeline, threads, side, slab_bytes, partial_bytes, rows_begin, rows_end, column_count, symmetric,
        nk_size_divide_round_up_(depth, slab_dimensions), &tiles, &blocks, &whole_tiles, &spread_blocks, &group_rows);
    workspace->device.bytes_per_slot = spread_blocks ? 2 * nk_dots_slot_bytes_metal_(side, side, partial_bytes) : 0;
    workspace->device.fastest_bytes = spread_blocks * workspace->device.bytes_per_slot;
    return status;
}

/** Validates the contract and encodes C = A × Bᵀ for the rows from @p rows_begin up to @p rows_end,
 *  in tiles of @p tile_side elements, with A and B strides in bytes, as @c nk_dots_launch_cuda_
 *  launches it: the groups walk their whole tiles, then cut the rest along the depth into pieces in
 *  slabs of @p slab_dimensions , zero @p slab_bytes where it never splits, whose partials land in
 *  the @p workspace for @p join_kernel , a second dispatch of the same command buffer, to sum into
 *  C, reading the norms as @p norm says. A @p workspace short of two slots per spreading group runs
 *  every tile whole. */
NUMKONG_INLINE nk_status_t nk_dots_launch_pieces_metal_(
    char const *source, nk_size_t threads, nk_size_t tile_side, char const *kernel, char const *join_kernel,
    nk_u32_t norm, nk_size_t slab_dimensions, nk_size_t slab_bytes, nk_dots_operand_t a, nk_dots_operand_t b,
    nk_size_t b_extra_offset, void *c, nk_size_t result_bytes, nk_size_t rows_begin, nk_size_t rows_end,
    nk_size_t column_count, nk_size_t depth, nk_size_t input_row_bytes, nk_size_t b_tail_bytes, nk_size_t a_stride,
    nk_size_t b_stride, nk_size_t c_stride, nk_u32_t upper_triangle, nk_size_t scale_blocks, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if ((input_row_bytes && !scale_blocks && ((((nk_size_t)a.elements) | a_stride) & 15)) ||
        ((((nk_size_t)c) | c_stride) & (result_bytes - 1)))
        return nk_misaligned_k;
    if (rows_end <= rows_begin || column_count == 0) return nk_success_k;
    if (scale_blocks && (!a.scales || !b.scales)) return nk_device_memory_mismatch_k;
    if (rows_end > 0xFFFFFFFFu || column_count > 0xFFFFFFFFu || depth > 0xFFFFFFFFu) return nk_unexpected_dimensions_k;
    nk_metal_call_t call;
    nk_status_t status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    void *const pipeline = nk_pipeline_metal_(call.context, source, kernel);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_size_t const depth_slabs = nk_size_divide_round_up_(depth, slab_dimensions);
    nk_size_t const partial_bytes = nk_dots_partial_bytes_metal_(scale_blocks);
    nk_size_t tiles, blocks, whole_tiles, spread_blocks, group_rows;
    status = nk_dots_schedule_metal_(call.context, pipeline, threads, tile_side, slab_bytes, partial_bytes, rows_begin,
                                     rows_end, column_count, upper_triangle, depth_slabs, &tiles, &blocks, &whole_tiles,
                                     &spread_blocks, &group_rows);
    if (status != nk_success_k) return nk_abort_metal_(&call, status);
    if (tiles > 0xFFFFFFFFu) return nk_abort_metal_(&call, nk_unexpected_dimensions_k);
    nk_size_t const slots_bytes = spread_blocks * 2 * nk_dots_slot_bytes_metal_(tile_side, tile_side, partial_bytes);
    if (spread_blocks && workspace_bytes < slots_bytes) whole_tiles = tiles, spread_blocks = 0, blocks = tiles;
    else if (spread_blocks && ((nk_size_t)workspace & 15)) return nk_abort_metal_(&call, nk_misaligned_k);
    nk_size_t a_offset = 0, b_offset = 0, c_offset = 0, slots_offset = 0;
    nk_size_t a_bytes, b_bytes, c_bytes, result_row_bytes;
    if (!nk_size_span_checked_(input_row_bytes ? rows_end : 0, a_stride, input_row_bytes, &a_bytes) ||
        !nk_size_span_checked_(input_row_bytes ? column_count : 0, b_stride,
                               b_extra_offset ? b_stride : input_row_bytes, &b_bytes) ||
        !nk_size_mul_checked_(column_count, result_bytes, &result_row_bytes) ||
        !nk_size_span_checked_(rows_end, c_stride, result_row_bytes, &c_bytes) ||
        b_bytes > NUMKONG_SIZE_MAX - b_extra_offset || b_tail_bytes > NUMKONG_SIZE_MAX - b_extra_offset - b_bytes)
        return nk_abort_metal_(&call, nk_unexpected_dimensions_k);
    b_bytes += b_extra_offset + b_tail_bytes;
    void *const c_buffer = nk_resolve_metal_(&call, c, c_bytes, &c_offset);
    void *const a_buffer = a_bytes ? nk_resolve_metal_(&call, a.elements, a_bytes, &a_offset) : c_buffer;
    void *const b_buffer = b_bytes ? nk_resolve_metal_(&call, b.elements, b_bytes, &b_offset) : c_buffer;
    void *const slots_buffer = spread_blocks ? nk_resolve_metal_(&call, workspace, slots_bytes, &slots_offset) : NULL;
    if (!a_bytes) a_offset = c_offset;
    if (!b_bytes) b_offset = c_offset;
    if (!a_buffer || !b_buffer || !c_buffer || (spread_blocks && !slots_buffer))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    nk_size_t a_scales_bytes, b_scales_bytes;
    if (!nk_size_span_checked_(scale_blocks ? rows_end : 0, a.scales_stride, scale_blocks, &a_scales_bytes) ||
        !nk_size_span_checked_(scale_blocks ? column_count : 0, b.scales_stride, scale_blocks, &b_scales_bytes))
        return nk_abort_metal_(&call, nk_unexpected_dimensions_k);
    nk_size_t a_scales_offset = 0, b_scales_offset = 0, a_tensor_offset = 0, b_tensor_offset = 0;
    void *const a_scales_buffer = a.scales && a_scales_bytes
                                      ? nk_resolve_metal_(&call, a.scales, a_scales_bytes, &a_scales_offset)
                                      : NULL;
    void *const b_scales_buffer = b.scales && b_scales_bytes
                                      ? nk_resolve_metal_(&call, b.scales, b_scales_bytes, &b_scales_offset)
                                      : NULL;
    void *const a_tensor_buffer = a.tensor_scale
                                      ? nk_resolve_metal_(&call, a.tensor_scale, sizeof(nk_f32_t), &a_tensor_offset)
                                      : NULL;
    void *const b_tensor_buffer = b.tensor_scale
                                      ? nk_resolve_metal_(&call, b.tensor_scale, sizeof(nk_f32_t), &b_tensor_offset)
                                      : NULL;
    if ((a.scales && a_scales_bytes && !a_scales_buffer) || (b.scales && b_scales_bytes && !b_scales_buffer) ||
        (a.tensor_scale && !a_tensor_buffer) || (b.tensor_scale && !b_tensor_buffer))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const join_pipeline = spread_blocks ? nk_pipeline_metal_(call.context, source, join_kernel) : NULL;
    if (spread_blocks && !join_pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);

    // A and B without bytes to read take C's address, and absent scales take 0
    nk_dots_tile_arguments_metal_t arguments;
    arguments.a = nk_count_metal_(a_buffer, "gpuAddress") + a_offset;
    arguments.b = nk_count_metal_(b_buffer, "gpuAddress") + b_offset + b_extra_offset;
    arguments.c = nk_count_metal_(c_buffer, "gpuAddress") + c_offset;
    arguments.a_scales = a_scales_buffer ? nk_count_metal_(a_scales_buffer, "gpuAddress") + a_scales_offset : 0;
    arguments.b_scales = b_scales_buffer ? nk_count_metal_(b_scales_buffer, "gpuAddress") + b_scales_offset : 0;
    arguments.a_tensor_scale = a_tensor_buffer ? nk_count_metal_(a_tensor_buffer, "gpuAddress") + a_tensor_offset : 0;
    arguments.b_tensor_scale = b_tensor_buffer ? nk_count_metal_(b_tensor_buffer, "gpuAddress") + b_tensor_offset : 0;
    arguments.a_stride = a_stride, arguments.b_stride = b_stride, arguments.c_stride = c_stride / result_bytes;
    arguments.rows_begin = (nk_u32_t)rows_begin, arguments.rows_end = (nk_u32_t)rows_end;
    arguments.column_count = (nk_u32_t)column_count, arguments.depth = (nk_u32_t)depth;
    arguments.upper_triangle = upper_triangle;
    arguments.a_scales_stride = a.scales_stride, arguments.b_scales_stride = b.scales_stride;
    arguments.a_tensor_present = a.tensor_scale != NULL, arguments.b_tensor_present = b.tensor_scale != NULL;
    arguments.slots = slots_buffer ? nk_count_metal_(slots_buffer, "gpuAddress") + slots_offset : 0;
    arguments.column_tiles = (nk_u32_t)nk_size_divide_round_up_(column_count, tile_side);
    arguments.tiles = (nk_u32_t)tiles, arguments.whole_tiles = (nk_u32_t)whole_tiles;
    arguments.spread_blocks = (nk_u32_t)spread_blocks, arguments.depth_slabs = (nk_u32_t)depth_slabs;
    arguments.tile_rows = (nk_u32_t)tile_side, arguments.tile_columns = (nk_u32_t)tile_side,
    arguments.group_rows = (nk_u32_t)group_rows;
    arguments.norm = norm;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_metal_size_t const grid = {blocks, 1, 1}, group = {threads, 1, 1};
    if (!spread_blocks) return nk_dispatch_metal_(&call, grid, group);
    nk_encode_dispatch_metal_(call.encoder, grid, group);

    // The join reads every slot the tiles wrote, so their stores land first
    ((void (*)(void *, SEL, nk_size_t))objc_msgSend)(call.encoder, sel_registerName("memoryBarrierWithScope:"), 1);
    nk_encoder_metal_(&call, join_pipeline);
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_size_t const join_groups = nk_size_divide_round_up_(
        (tiles - whole_tiles) * tile_side * tile_side / (16 / partial_bytes), nk_dots_threads_metal_k);
    nk_metal_size_t const join_grid = {join_groups < 1024 ? join_groups : 1024, 1, 1};
    nk_metal_size_t const join_group = {nk_dots_threads_metal_k, 1, 1};
    return nk_dispatch_metal_(&call, join_grid, join_group);
}

/** The squared norms a metric's slots hold for @p dtype , as the kernels' @c nk_dots_norm_t names
 *  them: F32, BF16's F32 rescanned near F32's range, or signed or unsigned 32-bit codes. */
NUMKONG_CONSTEXPR nk_u32_t nk_dots_norm_metal_(nk_dtype_t dtype) {
    if (dtype == nk_bf16_k) return 1;
    if (dtype == nk_i8_k || dtype == nk_i4_k) return 2;
    return dtype == nk_u8_k || dtype == nk_u4_k ? 3 : 0;
}

/** @ref nk_dots_launch_pieces_metal_ over the @c metal capability's kernels. */
NUMKONG_INLINE nk_status_t nk_dots_launch_metal_(
    char const *kernel, char const *join_kernel, nk_u32_t norm, nk_size_t slab_dimensions, nk_size_t slab_bytes,
    nk_dots_operand_t a, nk_dots_operand_t b, nk_size_t b_extra_offset, void *c, nk_size_t result_bytes,
    nk_size_t rows_begin, nk_size_t rows_end, nk_size_t column_count, nk_size_t depth, nk_size_t input_row_bytes,
    nk_size_t b_tail_bytes, nk_size_t a_stride, nk_size_t b_stride, nk_size_t c_stride, nk_u32_t upper_triangle,
    nk_size_t tile_side, nk_size_t scale_blocks, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_dots_launch_pieces_metal_(
        nk_dots_source_metal_, nk_dots_threads_metal_k, tile_side, kernel, join_kernel, norm, slab_dimensions,
        slab_bytes, a, b, b_extra_offset, c, result_bytes, rows_begin, rows_end, column_count, depth, input_row_bytes,
        b_tail_bytes, a_stride, b_stride, c_stride, upper_triangle, scale_blocks, workspace, workspace_bytes, stream);
}

#pragma endregion Launchers

#pragma region Cross Macros

/** Every entry of one dtype on the Metal capability @p isa: the @c metal pack kernel with rows
 *  padded to @p depth_width , and one tile kernel serving both the packed and the symmetric
 *  entries, whose pieces cut the depth in slabs of @p slab_width , each launched by @p launch_fn
 *  from the source of that capability. */
#define nk_define_dots_entries_metal_(dtype, isa, raw_type, result_type, norm_type, depth_width, slab_width,           \
                                      per_value, launch_fn)                                                            \
    NUMKONG_API nk_status_t nk_dots_pack_size_##dtype##_##isa(nk_size_t columns, nk_size_t depth,                      \
                                                              nk_workspace_t *workspace) {                             \
        nk_size_t bytes = 0;                                                                                           \
        if (!nk_dots_whole_blocks_serial_(nk_##dtype##_k, depth))                                                      \
            return nk_workspace_fill_pack_(workspace, &bytes, nk_unexpected_dimensions_k);                             \
        bytes = nk_dots_pack_size_metal_(columns, depth, depth_width, sizeof(nk_##raw_type##_t),                       \
                                         sizeof(nk_##norm_type##_t), per_value,                                        \
                                         nk_dots_scales_stride_serial_(nk_##dtype##_k, depth));                        \
        return nk_workspace_fill_pack_(workspace, &bytes, bytes ? nk_success_k : nk_unexpected_dimensions_k);          \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_dots_packed_shape_##dtype##_##isa(void const *b, nk_size_t *columns, nk_size_t *depth,  \
                                                                 nk_stream_t stream) {                                 \
        return nk_dots_packed_shape_metal_(b, columns, depth, stream);                                                 \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_dots_pack_##dtype##_##isa(nk_dots_operand_##dtype##_t const *b, nk_size_t columns,      \
                                                         nk_size_t depth, nk_size_t stride, void *packed,              \
                                                         nk_size_t begin, nk_size_t end, nk_stream_t stream) {         \
        if (!nk_dots_whole_blocks_serial_(nk_##dtype##_k, depth)) return nk_unexpected_dimensions_k;                   \
        return nk_dots_pack_launch_metal_(                                                                             \
            "nk_dots_pack_" #dtype "_metal_kernel_",                                                                   \
            nk_dots_operand_serial_(nk_block_scaled_format_of_dtype(nk_##dtype##_k), b, stride), columns, depth,       \
            stride, packed, begin, end, depth_width, sizeof(nk_##raw_type##_t), sizeof(nk_##norm_type##_t), per_value, \
            nk_dots_scale_blocks_serial_(nk_##dtype##_k, depth), 0, stream);                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_dots_packed_workspace_##dtype##_##isa(                                                  \
        nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_workspace_t *workspace, nk_stream_t stream) {           \
        nk_size_t const side = nk_dots_tile_side_metal_(                                                               \
            nk_dots_shortest_side_metal_(nk_##dtype##_k, nk_cap_##isa##_k), rows, columns);                            \
        return nk_dots_workspace_metal_(                                                                               \
            nk_dots_source_##isa##_, nk_dots_threads_##isa##_k, side, "nk_dots_" #dtype "_" #isa "_kernel_",           \
            slab_width,                                                                                                \
            nk_dots_splits_metal_(1, nk_##dtype##_k, side) ? slab_width / per_value * sizeof(nk_##raw_type##_t) : 0,   \
            nk_block_scaled_format_of_dtype(nk_##dtype##_k).block_size, 0, rows, columns, depth, 0, stream,            \
            workspace);                                                                                                \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_dots_packed_##dtype##_##isa(                                                            \
        nk_dots_operand_##dtype##_t const *a, void const *packed, nk_##result_type##_t *c, nk_size_t rows,             \
        nk_size_t columns, nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride, void *workspace,                   \
        nk_size_t workspace_bytes, nk_stream_t stream) {                                                               \
        nk_workspace_t pack_workspace;                                                                                 \
        nk_status_t const status = nk_dots_pack_size_##dtype##_##isa(columns, depth, &pack_workspace);                 \
        if (status != nk_success_k) return status;                                                                     \
        nk_size_t const bytes = pack_workspace.device.fastest_bytes;                                                   \
        if ((nk_size_t)packed & 15) return nk_misaligned_k;                                                            \
        if (bytes > NUMKONG_SIZE_MAX - (nk_size_t)packed) return nk_unexpected_dimensions_k;                           \
        nk_size_t const row_bytes = nk_dots_padded_values_serial_(depth, depth_width, per_value,                       \
                                                                  sizeof(nk_##raw_type##_t)) *                         \
                                    sizeof(nk_##raw_type##_t);                                                         \
        nk_size_t const scales_stride = nk_dots_scales_stride_serial_(nk_##dtype##_k, depth);                          \
        nk_dots_operand_t b = {packed, NULL, scales_stride, NULL};                                                     \
        if (nk_block_scaled_format_of_dtype(nk_##dtype##_k).block_size) {                                              \
            b.scales = (nk_u8_t const *)packed + sizeof(nk_dots_packed_buffer_header_t) + columns * row_bytes;         \
            b.tensor_scale = (nk_f32_t const *)nk_advance_bytes_const_(                                                \
                packed, offsetof(nk_dots_packed_buffer_header_t, tensor_scale));                                       \
        }                                                                                                              \
        nk_size_t const side = nk_dots_tile_side_metal_(                                                               \
            nk_dots_shortest_side_metal_(nk_##dtype##_k, nk_cap_##isa##_k), rows, columns);                            \
        return launch_fn(                                                                                              \
            side == 32 ? "nk_dots_small_" #dtype "_" #isa "_kernel_" : "nk_dots_" #dtype "_" #isa "_kernel_",          \
            nk_block_scaled_format_of_dtype(nk_##dtype##_k).block_size ? "nk_dots_join_wide_metal_kernel_"             \
            : nk_##result_type##_k == nk_f32_k                         ? "nk_dots_join_f32_metal_kernel_"              \
                                                                       : "nk_dots_join_u32_metal_kernel_",             \
            nk_dots_norm_metal_(nk_##dtype##_k), slab_width,                                                           \
            nk_dots_splits_metal_(1, nk_##dtype##_k, side) ? slab_width / per_value * sizeof(nk_##raw_type##_t) : 0,   \
            nk_dots_operand_serial_(nk_block_scaled_format_of_dtype(nk_##dtype##_k), a, a_stride), b,                  \
            sizeof(nk_dots_packed_buffer_header_t), c, sizeof(nk_##result_type##_t), 0, rows, columns, depth,          \
            depth / per_value * sizeof(nk_##raw_type##_t),                                                             \
            nk_block_scaled_format_of_dtype(nk_##dtype##_k).block_size                                                 \
                ? columns * (scales_stride + sizeof(nk_##norm_type##_t))                                               \
                : 0,                                                                                                   \
            a_stride, row_bytes, c_stride, 0, side, nk_dots_scale_blocks_serial_(nk_##dtype##_k, depth), workspace,    \
            workspace_bytes, stream);                                                                                  \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_dots_symmetric_workspace_##dtype##_##isa(                                               \
        nk_size_t vector_count, nk_size_t depth, nk_size_t rows_begin, nk_size_t rows_end, nk_workspace_t *workspace,  \
        nk_stream_t stream) {                                                                                          \
        rows_end = nk_min_of_two(rows_end, vector_count);                                                              \
        nk_size_t const window_rows = rows_end > rows_begin ? rows_end - rows_begin : 0;                               \
        nk_size_t const side = nk_dots_tile_side_metal_(                                                               \
            nk_dots_shortest_side_metal_(nk_##dtype##_k, nk_cap_##isa##_k), window_rows, vector_count);                \
        return nk_dots_workspace_metal_(                                                                               \
            nk_dots_source_##isa##_, nk_dots_threads_##isa##_k, side, "nk_dots_" #dtype "_" #isa "_kernel_",           \
            slab_width,                                                                                                \
            nk_dots_splits_metal_(1, nk_##dtype##_k, side) ? slab_width / per_value * sizeof(nk_##raw_type##_t) : 0,   \
            nk_block_scaled_format_of_dtype(nk_##dtype##_k).block_size, rows_begin, rows_end, vector_count, depth, 1,  \
            stream, workspace);                                                                                        \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_dots_symmetric_##dtype##_##isa(                                                         \
        nk_dots_operand_##dtype##_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride,         \
        nk_##result_type##_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end,               \
        void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                                              \
        if (!nk_dots_whole_blocks_serial_(nk_##dtype##_k, depth)) return nk_unexpected_dimensions_k;                   \
        rows_end = nk_min_of_two(rows_end, vector_count);                                                              \
        nk_size_t const window_rows = rows_end > rows_begin ? rows_end - rows_begin : 0;                               \
        nk_dots_operand_t const a = nk_dots_operand_serial_(nk_block_scaled_format_of_dtype(nk_##dtype##_k), vectors,  \
                                                            stride);                                                   \
        nk_size_t const side = nk_dots_tile_side_metal_(                                                               \
            nk_dots_shortest_side_metal_(nk_##dtype##_k, nk_cap_##isa##_k), window_rows, vector_count);                \
        return launch_fn(                                                                                              \
            side == 32 ? "nk_dots_small_" #dtype "_" #isa "_kernel_" : "nk_dots_" #dtype "_" #isa "_kernel_",          \
            nk_block_scaled_format_of_dtype(nk_##dtype##_k).block_size ? "nk_dots_join_wide_metal_kernel_"             \
            : nk_##result_type##_k == nk_f32_k                         ? "nk_dots_join_f32_metal_kernel_"              \
                                                                       : "nk_dots_join_u32_metal_kernel_",             \
            nk_dots_norm_metal_(nk_##dtype##_k), slab_width,                                                           \
            nk_dots_splits_metal_(1, nk_##dtype##_k, side) ? slab_width / per_value * sizeof(nk_##raw_type##_t) : 0,   \
            a, a, 0, result, sizeof(nk_##result_type##_t), rows_begin, rows_end, vector_count, depth,                  \
            depth / per_value * sizeof(nk_##raw_type##_t), 0, stride, stride, result_stride, 1, side,                  \
            nk_dots_scale_blocks_serial_(nk_##dtype##_k, depth), workspace, workspace_bytes, stream);                  \
    }

#pragma endregion Cross Macros

#if NUMKONG_TARGET_METAL
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_I8
nk_define_dots_entries_metal_(i8, metal, i8, i32, u32, 16, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_U8
nk_define_dots_entries_metal_(u8, metal, u8, u32, u32, 16, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_I4
nk_define_dots_entries_metal_(i4, metal, i4x2, i32, u32, 32, 16, 2, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_U4
nk_define_dots_entries_metal_(u4, metal, u4x2, u32, u32, 32, 16, 2, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_F16
nk_define_dots_entries_metal_(f16, metal, f16, f32, f32, 16, 16, 1, nk_dots_launch_metal_)
NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_metal(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                          nk_size_t columns_end, nk_stream_t stream) {
    return nk_dots_pack_transposed_b16_metal_("nk_dots_pack_transposed_f16_metal_kernel_", b, columns, depth, b_stride,
                                              b_packed, columns_begin, columns_end, 16, stream);
}
NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_f16_metal(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}
NUMKONG_API nk_status_t nk_dots_packed_gradients_f16_metal(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                           nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t depth, nk_size_t c_gradient_stride,
                                                           nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                           void *workspace, nk_size_t workspace_bytes,
                                                           nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_dots_gradients_launch_metal_("nk_dots_packed_gradients_f16_metal_kernel_", c_gradient, a, b_gradient,
                                           rows, columns, depth, c_gradient_stride, a_stride, b_gradient_stride,
                                           stream);
}
#endif
#if NUMKONG_DTYPE_BF16
nk_define_dots_entries_metal_(bf16, metal, bf16, f32, f32, 16, 16, 1, nk_dots_launch_metal_)
NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_metal(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                           nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                           nk_size_t columns_end, nk_stream_t stream) {
    return nk_dots_pack_transposed_b16_metal_("nk_dots_pack_transposed_bf16_metal_kernel_", b, columns, depth, b_stride,
                                              b_packed, columns_begin, columns_end, 16, stream);
}
NUMKONG_API nk_status_t nk_dots_packed_gradients_workspace_bf16_metal(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}
NUMKONG_API nk_status_t nk_dots_packed_gradients_bf16_metal(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                            nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                            nk_size_t depth, nk_size_t c_gradient_stride,
                                                            nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                            void *workspace, nk_size_t workspace_bytes,
                                                            nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_dots_gradients_launch_metal_("nk_dots_packed_gradients_bf16_metal_kernel_", c_gradient, a, b_gradient,
                                           rows, columns, depth, c_gradient_stride, a_stride, b_gradient_stride,
                                           stream);
}
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_dots_entries_metal_(e4m3, metal, e4m3, f32, f32, 16, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_dots_entries_metal_(e5m2, metal, e5m2, f32, f32, 16, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_dots_entries_metal_(e3m2, metal, e3m2, f32, f32, 16, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_dots_entries_metal_(e2m3, metal, e2m3, f32, f32, 16, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_dots_entries_metal_(e2m1, metal, e2m1x2, f32, f32, 32, 16, 2, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_entries_metal_(mxfp8e4m3, metal, e4m3, f32, f32, 32, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_entries_metal_(mxfp8e5m2, metal, e5m2, f32, f32, 32, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_metal_(mxfp6e2m3, metal, e2m3, f32, f32, 32, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_entries_metal_(mxfp6e3m2, metal, e3m2, f32, f32, 32, 16, 1, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_metal_(mxfp4, metal, e2m1x2, f32, f32, 32, 16, 2, nk_dots_launch_metal_)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_metal_(nvfp4, metal, e2m1x2, f32, f32, 32, 16, 2, nk_dots_launch_metal_)
#endif
#endif // NUMKONG_FAMILY_DOTS
#endif // NUMKONG_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_DOTS_METAL_H
