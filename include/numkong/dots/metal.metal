/**
 *  @file include/numkong/dots/metal.metal
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batched Dot Products on the SIMT cores of every Apple GPU, from Metal family 7 on.
 *
 *  @sa include/numkong/dots/metal.h, which embeds and launches this source
 *  @sa include/numkong/dots/simt.cuh, the CUDA and ROCm sibling
 *
 *  The baseline every Apple capability stands on, under Metal 4.0 but with no @c matmul2d and no
 *  @c simdgroup_matrix. Each of 256 threads owns a 4 × 4 grid of one 64 × 64 output tile, over
 *  16-deep slabs of A and B widened into threadgroup memory, accumulating in @c float, or exactly
 *  in @c int for integer codes, as the serial backends do; Apple GPUs have no F64. A tile below the
 *  diagonal of a Gram matrix exits before any load, and a distance tile sums its rows' squares out
 *  of the slabs it staged, as @c nk_cross_tile_f16_cuda_ does. The pack, the launch records and the
 *  stamp of every tile's entries live here too, for the other sources to build on, while the dtype
 *  classes and block-scale helpers they read live in <tt>types.metal</tt>.
 *
 *  Block-scaled tiles multiply each block's sum by its two scales and add it into a compensated
 *  @c float pair carrying its own exponent, so blocks of any spread round once, and the tensor
 *  scales multiply in the epilogue. Integer distances form ab − d² and a + b − 2d in 64-bit
 *  integers before a @c float tail, as the CPU finalizers do.
 *
 *  Every kernel binds only its launch record, at buffer slot 0, and reads its operands through the
 *  GPU addresses that open it, so a caller holding its own heaps may fill the record directly.
 */

/** The bytes at @p row up to @p bytes, at most a chunk of them, read one at a time so no load
 *  passes the row's end, and zero after. */
inline uint4 nk_tail_load_metal_(device uchar const *row, uint bytes) {
    uint4 words = uint4(0);
    for (uint byte = 0; byte != bytes; ++byte) words[byte / 4] |= uint(row[byte]) << (byte % 4 * 8);
    return words;
}

/** A lane's share of the sum of squares of the row at GPU address @p row_address, over its 16-byte
 *  chunks lane, lane + 32 and on, which @c simd_sum completes, as @c nk_f16_lane_sumsq_simt_
 *  shares out a CUDA pack's. Packs and the @c apple10 row norms both run it, so a row's norm and
 *  its packed norm agree bit for bit. A chunk loads whole from a 16-byte aligned row and bytewise
 *  otherwise, since a pack's source stride need not be value-aligned, and bytes past the depth
 *  read as zero. */
template <typename dtype_>
typename dtype_::norm_t nk_lane_sumsq_metal_(ulong row_address, uint depth, uint lane) {
    using norm_t = typename dtype_::norm_t;
    constexpr uint chunk_values = dtype_::chunk_values;
    device uchar const *row = (device uchar const *)row_address;
    device uint4 const *chunks = (device uint4 const *)row;
    bool const aligned = (row_address & 15) == 0;
    norm_t sum = 0;
    for (uint chunk_index = lane; chunk_index < nk::divide_round_up(depth, chunk_values); chunk_index += 32) {
        uint const dimensions = min(depth - chunk_index * chunk_values, chunk_values);
        uint4 const chunk = aligned && dimensions == chunk_values
                                ? chunks[chunk_index]
                                : nk_tail_load_metal_(row + chunk_index * 16, dimensions * 16 / chunk_values);
        for (uint quad = 0; quad != chunk_values / 4; ++quad) {
            vec<norm_t, 4> const values = vec<norm_t, 4>(dtype_::quad(chunk, quad));
            sum += values.x * values.x;
            sum += values.y * values.y;
            sum += values.z * values.z;
            sum += values.w * values.w;
        }
    }
    return sum;
}

/** The launch record of a pack, laid out as the C launcher's record of the same name. It opens
 *  with the GPU addresses of B, the packed buffer, B's block scales and its tensor scale, the last
 *  two 0 when absent, as for every format without them. */
struct nk_cross_pack_arguments_metal_t {
    ulong b, b_packed, scales, tensor_scale;
    ulong b_stride, depth_bytes, row_bytes, capability;
    uint column_count, depth, depth_padded_values, columns_begin, columns_end;
    ulong scales_stride;
    uint tensor_present;
};

/** The 64-byte header every packed buffer opens with, laid out as the C header of the same name. */
struct nk_cross_packed_buffer_header_t {
    uint column_count, depth_dimensions, depth_padded_values, scales_stride;
    float tensor_scale;
    uint norms_offset, reserved[8];
    ulong capability;
};

static_assert(sizeof(nk_cross_pack_arguments_metal_t) == 104, "mirrors the C record in dots/metal.h");
static_assert(sizeof(nk_cross_packed_buffer_header_t) == 64, "mirrors the C header in dots/serial.h");

/** Packs one column: the row zero-padded to its padded depth, then its sum of squares among the
 *  norms after every row. B's stride need not be value-aligned, so values come back from bytes. */
template <typename dtype_>
void nk_cross_pack_metal_(device uchar const *b, device uchar *b_packed,
                          constant nk_cross_pack_arguments_metal_t &arguments, uint column_first, uint lane) {
    using norm_t = typename dtype_::norm_t;
    if (arguments.columns_begin == 0 && column_first == 0 && lane == 0) {
        device nk_cross_packed_buffer_header_t *header = (device nk_cross_packed_buffer_header_t *)b_packed;
        header->column_count = arguments.column_count;
        header->depth_dimensions = arguments.depth;
        header->depth_padded_values = arguments.depth_padded_values;
        header->scales_stride = 0;
        header->tensor_scale = 1;
        header->norms_offset = (uint)(sizeof(nk_cross_packed_buffer_header_t) +
                                      arguments.column_count * arguments.row_bytes);
        header->capability = arguments.capability;
        for (uint reserved = 0; reserved != 8; ++reserved) header->reserved[reserved] = 0;
    }
    uint const column = arguments.columns_begin + column_first;
    if (column >= arguments.columns_end) return;
    device uchar *rows = b_packed + sizeof(nk_cross_packed_buffer_header_t);
    device uchar const *source = b + column * arguments.b_stride;
    device uchar *destination = rows + column * arguments.row_bytes;
    for (ulong byte = lane; byte < arguments.row_bytes; byte += 32)
        destination[byte] = byte < arguments.depth_bytes ? source[byte] : 0;
    norm_t const norm = simd_sum(
        nk_lane_sumsq_metal_<dtype_>(arguments.b + column * arguments.b_stride, arguments.depth, lane));
    device norm_t *norms = (device norm_t *)(rows + arguments.column_count * arguments.row_bytes);
    if (lane == 0) norms[column] = norm;
}

/** Side of the output tile a threadgroup owns, depth of one staged slab, and threads per group. */
constant uint nk_cross_tile_metal_k = 64, nk_cross_slab_metal_k = 16, nk_cross_threads_metal_k = 256;

/** The launch record of every capability's tile, A and B strides in bytes and C's in results. It
 *  opens with the GPU addresses of A, B, C, both sides' block scales and both tensor scales, the
 *  scales 0 when absent, as for every format without them, and a tensor scale 0 when absent, as
 *  its presence flag then says. */
struct nk_cross_arguments_metal_t {
    ulong a, b, c, a_scales, b_scales, a_tensor_scale, b_tensor_scale;
    ulong a_stride, b_stride, c_stride;
    uint rows_begin, rows_end, column_count, depth;

    /** Nonzero keeps only cells on and above the diagonal, the symmetric kernels' output. */
    uint upper_triangle;
    ulong a_scales_stride, b_scales_stride;
    uint a_tensor_present, b_tensor_present;
};

static_assert(sizeof(nk_cross_arguments_metal_t) == 128, "mirrors the C record in dots/metal.h");

/** What a tile stores, as @c nk_cross_metric_t says on CUDA: dots, or angular or Euclidean
 *  distances. */
enum nk_cross_metric_metal_t { nk_cross_dot_metal_k, nk_cross_angular_metal_k, nk_cross_euclidean_metal_k };

template <nk_cross_metric_metal_t metric_>
float nk_cross_subnormal_distance_metal_(float dot, float a_norm, float b_norm);

/** A distance from its dot and squared norms: a NaN dot gives NaN, and angular is 0 for two
 *  zero norms and 1 for one zero norm or a zero dot. Bit tests stand in for the comparisons
 *  fast math drops. */
template <nk_cross_metric_metal_t metric_>
float nk_cross_distance_metal_(float dot, float a_norm, float b_norm) {
    uint const dot_bits = as_type<uint>(dot), a_bits = as_type<uint>(a_norm), b_bits = as_type<uint>(b_norm);
    if ((dot_bits & 0x7fffffff) > 0x7f800000) return dot;
    if (metric_ == nk_cross_angular_metal_k) {
        bool const a_zero = (a_bits & 0x7fffffff) == 0, b_zero = (b_bits & 0x7fffffff) == 0;
        if (a_zero && b_zero) return 0.0f;
        if (a_zero || b_zero || (dot_bits & 0x7fffffff) == 0) return 1.0f;
    }
    if (((dot_bits & 0x7f800000) == 0 && (dot_bits & 0x7fffff)) ||
        ((a_bits & 0x7f800000) == 0 && (a_bits & 0x7fffff)) || ((b_bits & 0x7f800000) == 0 && (b_bits & 0x7fffff)))
        return nk_cross_subnormal_distance_metal_<metric_>(dot, a_norm, b_norm);
    if (metric_ == nk_cross_angular_metal_k) {
        float const distance = 1.0f - dot * rsqrt(a_norm) * rsqrt(b_norm);
        return distance > 0 ? distance : 0.0f;
    }
    float const squared = a_norm + b_norm - 2.0f * dot;
    return squared > 0 ? sqrt(squared) : 0.0f;
}

/** A distance from an exact integer dot and squared norms, as @c nk_cross_integer_metric_simt_ in
 *  <tt>dots/simt.cuh</tt>: ab − d² and a + b − 2d stay exact in 64 bits, so equal rows are exactly 0 apart
 *  and only the correctly rounded F32 tail rounds. */
template <nk_cross_metric_metal_t metric_>
float nk_cross_distance_metal_(long dot, uint a_norm, uint b_norm) {
    if (metric_ == nk_cross_euclidean_metal_k) {
        long const distance_squared = long(a_norm) + long(b_norm) - 2 * dot;
        return distance_squared > 0 ? precise::sqrt(float(distance_squared)) : 0.0f;
    }
    ulong const product = ulong(a_norm) * b_norm;
    if (product == 0) return (a_norm | b_norm) != 0 ? 1.0f : 0.0f;
    float const root = precise::sqrt(float(product));
    if (dot <= 0) return 1.0f - precise::divide(float(dot), root);
    ulong const dot_squared = ulong(dot) * ulong(dot);
    return precise::divide(float(product - dot_squared), float(product) + float(dot) * root);
}

/** Where an output cell sits: off the diagonal, or on the diagonal of a Gram matrix. */
enum nk_cross_cell_metal_t { nk_cross_cell_off_diagonal_metal_k, nk_cross_cell_diagonal_metal_k };

/** Where cell @p row, @p column of C sits, the diagonal counting only for a Gram matrix. */
inline nk_cross_cell_metal_t nk_cross_cell_metal_(constant nk_cross_arguments_metal_t &arguments, uint row,
                                                  uint column) {
    return arguments.upper_triangle && row == column ? nk_cross_cell_diagonal_metal_k
                                                     : nk_cross_cell_off_diagonal_metal_k;
}

/** The 32 bits one output cell stores, as @c nk_cross_store_tile_f32_simt_ writes them: the dot
 *  itself, or its distance with 0 on the diagonal of a Gram matrix. */
template <typename dot_type_, typename norm_type_>
uint nk_cross_output_metal_(nk_cross_metric_metal_t metric, nk_cross_cell_metal_t cell, dot_type_ dot,
                            norm_type_ a_norm, norm_type_ b_norm) {
    if (metric == nk_cross_dot_metal_k) return as_type<uint>(dot);
    if (cell == nk_cross_cell_diagonal_metal_k) return 0;
    return as_type<uint>(metric == nk_cross_angular_metal_k
                             ? nk_cross_distance_metal_<nk_cross_angular_metal_k>(dot, a_norm, b_norm)
                             : nk_cross_distance_metal_<nk_cross_euclidean_metal_k>(dot, a_norm, b_norm));
}

/** Threadgroup memory of a @c metal tile, as @c nk_cross_tile_f16_cuda_ declares its own: a slab of
 *  A and one of B as 32-bit values, one extra column breaking the 64-word stride that would put a
 *  slab's stores on one bank, and the tile's row and column norms. */
struct nk_cross_shared_metal_t {
    uint a_slab[nk_cross_slab_metal_k][nk_cross_tile_metal_k + 1];
    uint b_slab[nk_cross_slab_metal_k][nk_cross_tile_metal_k + 1];
    uint norms[2][nk_cross_tile_metal_k];
};

/** One @b [64,64] tile of C = A × Bᵀ, with B given row-major as @b [columns,depth], on the SIMT
 *  cores: each of 256 threads owns a 4 × 4 grid of outputs strided by 16, so threadgroup reads
 *  broadcast along one axis and sweep the banks along the other. For distances the first 64 threads
 *  sum the squares of A's rows out of each staged slab, in depth order, and for a Gram matrix the
 *  next 64 those of B's columns, as @c nk_cross_accumulate_norms_f32_cuda_ does. */
template <typename dtype_>
void nk_cross_tile_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                          threadgroup nk_cross_shared_metal_t &shared, uint2 group, uint thread_index) {
    using accumulator_t = typename dtype_::dot_result_t;
    using norm_t = typename dtype_::norm_t;
    constexpr uint side = nk_cross_tile_metal_k, slab_depth = nk_cross_slab_metal_k;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal, group-uniform
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup accumulator_t(*a_slab)[side + 1] = (threadgroup accumulator_t(*)[side + 1]) shared.a_slab;
    threadgroup accumulator_t(*b_slab)[side + 1] = (threadgroup accumulator_t(*)[side + 1]) shared.b_slab;
    threadgroup norm_t(*norms)[side] = (threadgroup norm_t(*)[side])shared.norms;
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4, norm_line = thread_index % side;
    threadgroup accumulator_t(*norm_slab)[side + 1] = thread_index < side ? a_slab : b_slab;
    bool const sums_norm = metric != nk_cross_dot_metal_k &&
                           (thread_index < side || (arguments.upper_triangle && thread_index < 2 * side));

    accumulator_t sums[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step) sums[row_step][column_step] = 0;
    norm_t norm = 0;

    for (uint slab = 0; slab < arguments.depth; slab += slab_depth) {
        for (uint element = thread_index; element < side * slab_depth; element += nk_cross_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            a_slab[offset][line] = inside && row < arguments.rows_end
                                       ? dtype_::load(a + row * arguments.a_stride, index)
                                       : accumulator_t(0);
            b_slab[offset][line] = inside && column < arguments.column_count
                                       ? dtype_::load(b + column * arguments.b_stride, index)
                                       : accumulator_t(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sums_norm)
            for (uint offset = 0; offset != slab_depth; ++offset) {
                accumulator_t const value = norm_slab[offset][norm_line];
                norm += norm_t(value * value);
            }
        for (uint offset = 0; offset != slab_depth; ++offset) {
            accumulator_t a_values[4], b_values[4];
            for (uint step = 0; step != 4; ++step)
                a_values[step] = a_slab[offset][thread_row + 16 * step],
                b_values[step] = b_slab[offset][thread_column + 16 * step];
            for (uint row_step = 0; row_step != 4; ++row_step)
                for (uint column_step = 0; column_step != 4; ++column_step)
                    sums[row_step][column_step] += a_values[row_step] * b_values[column_step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // A packed B's column norms come from its pack, after the rows of codes
    if (metric != nk_cross_dot_metal_k) {
        device norm_t const *packed_norms = (device norm_t const *)(b + arguments.column_count * arguments.b_stride);
        uint const column = first_column + norm_line;
        if (thread_index < side) norms[0][norm_line] = norm;
        else if (thread_index < 2 * side)
            norms[1][norm_line] = arguments.upper_triangle          ? norm
                                  : column < arguments.column_count ? packed_norms[column]
                                                                    : norm_t(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device uint *c = (device uint *)arguments.c;
    for (uint row_step = 0; row_step != 4; ++row_step) {
        uint const row = first_row + thread_row + 16 * row_step;
        if (row >= arguments.rows_end) continue;
        for (uint column_step = 0; column_step != 4; ++column_step) {
            uint const column = first_column + thread_column + 16 * column_step;
            if (column >= arguments.column_count || (arguments.upper_triangle && column < row)) continue;
            c[row * arguments.c_stride + column] = nk_cross_output_metal_(
                metric, nk_cross_cell_metal_(arguments, row, column), sums[row_step][column_step],
                norms[0][row - first_row], norms[1][column - first_column]);
        }
    }
}

/**
 *  @brief Stamps the @p metric entry of @p dtype on the Metal capability @p isa, as
 *      @c nk_define_cross_packed_cuda_ stamps CUDA's: one kernel serving both the packed and the
 *      symmetric calls, which declares its tile's threadgroup memory,
 *      @c nk_cross_shared_<dtype>_<isa>_t, and runs @c nk_cross_tile_<dtype>_<isa>_.
 *  @param[in] metric @c dot, @c angular or @c euclidean, naming both the entry and the epilogue.
 */
#define nk_define_cross_tile_metal_(metric, dtype, isa)                                                             \
    kernel void nk_##metric##s_##dtype##_##isa##_kernel_(                                                           \
        constant nk_cross_arguments_metal_t &arguments [[buffer(0)]], uint2 group [[threadgroup_position_in_grid]], \
        uint thread_index [[thread_index_in_threadgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]],       \
        uint lane [[thread_index_in_simdgroup]]) {                                                                  \
        threadgroup nk_cross_shared_##dtype##_##isa##_t shared;                                                     \
        nk_cross_tile_##dtype##_##isa##_(nk_cross_##metric##_metal_k, arguments, shared, group, thread_index,       \
                                         simdgroup, lane);                                                          \
    }

/*  Each dtype's tile on the SIMT cores, beside the threadgroup memory its entries declare. */

using nk_cross_shared_i8_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_i8_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                             threadgroup nk_cross_shared_i8_metal_t &shared, uint2 group, uint thread_index,
                             uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::i8_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_u8_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_u8_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                             threadgroup nk_cross_shared_u8_metal_t &shared, uint2 group, uint thread_index,
                             uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::u8_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_i4_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_i4_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                             threadgroup nk_cross_shared_i4_metal_t &shared, uint2 group, uint thread_index,
                             uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::i4x2_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_u4_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_u4_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                             threadgroup nk_cross_shared_u4_metal_t &shared, uint2 group, uint thread_index,
                             uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::u4x2_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_f16_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_f16_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                              threadgroup nk_cross_shared_f16_metal_t &shared, uint2 group, uint thread_index,
                              uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::f16_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_bf16_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_bf16_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_bf16_metal_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::bf16_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_e4m3_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_e4m3_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_e4m3_metal_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::e4m3_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_e5m2_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_e5m2_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_e5m2_metal_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::e5m2_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_e3m2_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_e3m2_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_e3m2_metal_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::e3m2_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_e2m3_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_e2m3_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_e2m3_metal_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::e2m3_t>(metric, arguments, shared, group, thread_index);
}

using nk_cross_shared_e2m1_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_e2m1_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_e2m1_metal_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_metal_<nk::e2m1x2_t>(metric, arguments, shared, group, thread_index);
}

#pragma region Kernels

kernel void nk_dots_pack_i8_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                                          uint simdgroups [[simdgroups_per_threadgroup]],
                                          uint group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::i8_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_u8_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                                          uint simdgroups [[simdgroups_per_threadgroup]],
                                          uint group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::u8_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_i4_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                                          uint simdgroups [[simdgroups_per_threadgroup]],
                                          uint group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::i4x2_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_u4_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                          uint simdgroup [[simdgroup_index_in_threadgroup]],
                                          uint simdgroups [[simdgroups_per_threadgroup]],
                                          uint group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::u4x2_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_f16_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                                           uint simdgroups [[simdgroups_per_threadgroup]],
                                           uint group [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::f16_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_bf16_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                                            uint simdgroups [[simdgroups_per_threadgroup]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::bf16_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_e4m3_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                                            uint simdgroups [[simdgroups_per_threadgroup]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::e4m3_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_e5m2_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                                            uint simdgroups [[simdgroups_per_threadgroup]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::e5m2_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_e3m2_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                                            uint simdgroups [[simdgroups_per_threadgroup]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::e3m2_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_e2m3_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                                            uint simdgroups [[simdgroups_per_threadgroup]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::e2m3_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}
kernel void nk_dots_pack_e2m1_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                                            uint simdgroups [[simdgroups_per_threadgroup]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    nk_cross_pack_metal_<nk::e2m1x2_t>(b, b_packed, arguments, group * simdgroups + simdgroup, lane);
}

nk_define_cross_tile_metal_(dot, i8, metal)
nk_define_cross_tile_metal_(dot, u8, metal)
nk_define_cross_tile_metal_(dot, i4, metal)
nk_define_cross_tile_metal_(dot, u4, metal)
nk_define_cross_tile_metal_(dot, f16, metal)
nk_define_cross_tile_metal_(dot, bf16, metal)
nk_define_cross_tile_metal_(dot, e4m3, metal)
nk_define_cross_tile_metal_(dot, e5m2, metal)
nk_define_cross_tile_metal_(dot, e3m2, metal)
nk_define_cross_tile_metal_(dot, e2m3, metal)
nk_define_cross_tile_metal_(dot, e2m1, metal)

#pragma endregion Kernels

#pragma clang fp contract(off) reassociate(off)

uint nk_cross_tensor_product_metal_(float a, float b) {
    int a_exponent, b_exponent;
    float const a_mantissa = nk_cross_float_mantissa_metal_(a, a_exponent);
    float const b_mantissa = nk_cross_float_mantissa_metal_(b, b_exponent);
    float const product = a_mantissa * b_mantissa;
    return nk_cross_scaled_bits_metal_(float2(product, isfinite(product) ? fma(a_mantissa, b_mantissa, -product) : 0),
                                       a_exponent + b_exponent);
}

template <nk_cross_metric_metal_t metric_>
float nk_cross_subnormal_distance_metal_(float dot, float a_norm, float b_norm) {
    uint const a_bits = as_type<uint>(a_norm), b_bits = as_type<uint>(b_norm);
    if (metric_ == nk_cross_angular_metal_k) {
        int a_exponent, b_exponent, dot_exponent;
        float const a_mantissa = nk_cross_float_mantissa_metal_(a_norm, a_exponent);
        float const b_mantissa = nk_cross_float_mantissa_metal_(b_norm, b_exponent);
        float const a_inverse = (a_bits & 0x7f800000) == 0 ? ldexp(rsqrt(ldexp(a_mantissa, a_exponent + 24)), 12)
                                                           : rsqrt(a_norm);
        float const b_inverse = (b_bits & 0x7f800000) == 0 ? ldexp(rsqrt(ldexp(b_mantissa, b_exponent + 24)), 12)
                                                           : rsqrt(b_norm);
        nk_cross_scaled_sum_metal_t state;
        state.sum = float2(nk_cross_float_mantissa_metal_(dot, dot_exponent), 0);
        state.exponent = dot_exponent;
        float const normalized = nk_cross_scaled_dot_metal_(state,
                                                            nk_cross_tensor_product_metal_(a_inverse, b_inverse));
        float const distance = 1 - normalized;
        return distance > 0 ? distance : 0;
    }
    int a_exponent, b_exponent;
    float const a_mantissa = nk_cross_float_mantissa_metal_(a_norm, a_exponent);
    float const b_mantissa = nk_cross_float_mantissa_metal_(b_norm, b_exponent);
    nk_cross_scaled_sum_metal_t state = {float2(0), 0};
    nk_cross_scaled_add_metal_(state, a_mantissa, a_exponent);
    nk_cross_scaled_add_metal_(state, b_mantissa, b_exponent);
    float const rounded_norms = as_type<float>(nk_cross_scaled_bits_metal_(state.sum, state.exponent));
    float const doubled_dot = as_type<float>(nk_cross_tensor_product_metal_(dot, 2));
    state = {float2(0), 0};
    float const rounded_mantissa = nk_cross_float_mantissa_metal_(rounded_norms, a_exponent);
    float const doubled_mantissa = nk_cross_float_mantissa_metal_(doubled_dot, b_exponent);
    nk_cross_scaled_add_metal_(state, rounded_mantissa, a_exponent);
    nk_cross_scaled_add_metal_(state, -doubled_mantissa, b_exponent);
    uint const squared_bits = nk_cross_scaled_bits_metal_(state.sum, state.exponent);
    float const squared = as_type<float>(squared_bits);
    if ((squared_bits & 0x80000000) || (squared_bits & 0x7fffffff) == 0 || isnan(squared)) return 0;
    if ((squared_bits & 0x7f800000) != 0) return sqrt(squared);
    int exponent;
    float const mantissa = nk_cross_float_mantissa_metal_(squared, exponent);
    return ldexp(sqrt(ldexp(mantissa, exponent & 1)), exponent >> 1);
}

template <typename dtype_, uint block_size_, nk_cross_scale_metal_t scale_>
float nk_cross_scaled_norm_metal_(device uchar const *row, device uchar const *scales, uint depth, float tensor) {
    nk_cross_scaled_sum_metal_t state = {float2(0), 0};
    for (uint block = 0; block != depth / block_size_; ++block) {
        float2 squares = float2(0);
        for (uint dimension = 0; dimension != block_size_; ++dimension) {
            float const value = dtype_::load(row, block * block_size_ + dimension);
            float const term = value * value, sum = squares.x + term, split = sum - squares.x;
            float const error = (squares.x - (sum - split)) + (term - split) + squares.y;
            squares = float2(sum + error, error - ((sum + error) - sum));
        }
        int exponent;
        float const scale = nk_cross_block_scale_metal_<scale_>(scales[block], scales[block], exponent);
        float const product = squares.x * scale;
        nk_cross_scaled_add_metal_(state, product, exponent);
        if (isfinite(product)) nk_cross_scaled_add_metal_(state, fma(squares.x, scale, -product), exponent);
        nk_cross_scaled_add_metal_(state, squares.y * scale, exponent);
    }
    int exponent;
    float const mantissa = nk_cross_float_mantissa_metal_(tensor, exponent);
    for (uint step = 0; step != 2; ++step) {
        float const product = state.sum.x * mantissa;
        float const error = isfinite(product) ? fma(state.sum.x, mantissa, -product) + state.sum.y * mantissa : 0;
        float const rounded = product + error;
        state.sum = float2(rounded, error - (rounded - product));
    }
    state.exponent += 2 * exponent;
    return as_type<float>(nk_cross_scaled_bits_metal_(state.sum, state.exponent));
}

template <typename dtype_, uint block_size_, nk_cross_scale_metal_t scale_>
void nk_cross_scaled_pack_metal_(device uchar const *b, device uchar *packed, device uchar const *scales,
                                 device float const *tensor_pointer,
                                 constant nk_cross_pack_arguments_metal_t &arguments, uint column_first, uint lane) {
    uint const blocks = arguments.depth / block_size_;
    uint const stride = nk::round_up_to_multiple(blocks, 16u);
    float const tensor = arguments.tensor_present ? *tensor_pointer : 1;
    if (arguments.columns_begin == 0 && column_first == 0 && lane == 0) {
        device nk_cross_packed_buffer_header_t *header = (device nk_cross_packed_buffer_header_t *)packed;
        header->column_count = arguments.column_count;
        header->depth_dimensions = arguments.depth;
        header->depth_padded_values = arguments.depth_padded_values;
        header->scales_stride = stride;
        header->tensor_scale = tensor;
        header->norms_offset = (uint)(sizeof(nk_cross_packed_buffer_header_t) +
                                      arguments.column_count * (arguments.row_bytes + stride));
        header->capability = arguments.capability;
        for (uint index = 0; index != 8; ++index) header->reserved[index] = 0;
    }
    uint const column = arguments.columns_begin + column_first;
    if (column >= arguments.columns_end) return;
    device uchar *rows = packed + sizeof(nk_cross_packed_buffer_header_t);
    device uchar const *source = b + column * arguments.b_stride;
    for (ulong byte = lane; byte < arguments.row_bytes; byte += 32)
        rows[column * arguments.row_bytes + byte] = byte < arguments.depth_bytes ? source[byte] : 0;
    device uchar *packed_scales = rows + arguments.column_count * arguments.row_bytes;
    for (uint byte = lane; byte < stride; byte += 32)
        packed_scales[column * stride + byte] = byte < blocks ? scales[column * arguments.scales_stride + byte] : 0;
    if (lane == 0) {
        device float *norms = (device float *)(packed_scales + arguments.column_count * stride);
        norms[column] = nk_cross_scaled_norm_metal_<dtype_, block_size_, scale_>(
            source, scales + column * arguments.scales_stride, arguments.depth, tensor);
    }
}

template <typename dtype_, uint block_size_, nk_cross_scale_metal_t scale_, uint side_ = nk_cross_tile_metal_k>
void nk_cross_scaled_norms_metal_(device uchar const *a, device uchar const *b, device uchar const *a_scales,
                                  device uchar const *b_scales, float a_tensor, float b_tensor,
                                  constant nk_cross_arguments_metal_t &arguments, uint2 group, uint thread_index,
                                  threadgroup float (*norms)[side_]) {
    if (thread_index < side_) {
        uint const row = arguments.rows_begin + group.y * side_ + thread_index;
        uint const column = group.x * side_ + thread_index;
        norms[0][thread_index] = row < arguments.rows_end
                                     ? nk_cross_scaled_norm_metal_<dtype_, block_size_, scale_>(
                                           a + row * arguments.a_stride, a_scales + row * arguments.a_scales_stride,
                                           arguments.depth, a_tensor)
                                     : 0;
        uint const blocks = arguments.depth / block_size_, stride = nk::round_up_to_multiple(blocks, 16u);
        norms[1][thread_index] =
            column >= arguments.column_count ? 0
            : arguments.upper_triangle
                ? nk_cross_scaled_norm_metal_<dtype_, block_size_, scale_>(
                      b + column * arguments.b_stride, b_scales + column * arguments.b_scales_stride, arguments.depth,
                      b_tensor)
                : ((device float const *)(b + arguments.column_count * (arguments.b_stride + stride)))[column];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Scales a staged value of A's row @p row and one of B's column @p column by their UE4M3 block
 *  scales, leaving the zeros past the matrices; UE8M0 scales apply to the block sums instead. */
template <nk_cross_scale_metal_t scale_, typename stage_type_>
inline void nk_cross_scaled_stage_metal_(threadgroup stage_type_ &a_value, threadgroup stage_type_ &b_value,
                                         constant nk_cross_arguments_metal_t &arguments, device uchar const *a_scales,
                                         device uchar const *b_scales, uint row, uint column, uint block) {
    if (scale_ != nk_cross_scale_e4m3_metal_k) return;
    if (row < arguments.rows_end)
        a_value *= stage_type_(
            as_type<float>(nk_e4m3_to_f32_metal_(a_scales[row * arguments.a_scales_stride + block])));
    if (column < arguments.column_count)
        b_value *= stage_type_(
            as_type<float>(nk_e4m3_to_f32_metal_(b_scales[column * arguments.b_scales_stride + block])));
}

/** One @b [64,64] tile of block-scaled C = A × Bᵀ on the SIMT cores, each block's sums scaled into
 *  compensated pairs; a distance tile's norms run sequentially per row, after the diagonal exit. */
template <typename dtype_, uint block_size_, nk_cross_scale_metal_t scale_>
void nk_cross_scaled_tile_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_metal_t &shared, uint2 group, uint thread_index) {
    constexpr uint side = nk_cross_tile_metal_k;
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
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    threadgroup float (*norms)[side] = (threadgroup float (*)[side])shared.norms;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_metal_<dtype_, block_size_, scale_>(a, b, a_scales, b_scales, a_tensor, b_tensor,
                                                                  arguments, group, thread_index, norms);
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4;
    nk_cross_scaled_sum_metal_t sums[4][4] = {};
    for (uint block = 0; block != arguments.depth / block_size_; ++block) {
        float dots[4][4] = {};
        for (uint slab = 0; slab != block_size_; slab += nk_cross_slab_metal_k) {
            for (uint element = thread_index; element < side * nk_cross_slab_metal_k;
                 element += nk_cross_threads_metal_k) {
                uint const line = element / nk_cross_slab_metal_k, offset = element % nk_cross_slab_metal_k;
                uint const row = first_row + line, column = first_column + line,
                           dimension = block * block_size_ + slab + offset;
                a_slab[offset][line] = row < arguments.rows_end ? dtype_::load(a + row * arguments.a_stride, dimension)
                                                                : 0;
                b_slab[offset][line] = column < arguments.column_count
                                           ? dtype_::load(b + column * arguments.b_stride, dimension)
                                           : 0;
                nk_cross_scaled_stage_metal_<scale_>(a_slab[offset][line], b_slab[offset][line], arguments, a_scales,
                                                     b_scales, row, column, block);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint offset = 0; offset != nk_cross_slab_metal_k; ++offset)
                for (uint row_step = 0; row_step != 4; ++row_step)
                    for (uint column_step = 0; column_step != 4; ++column_step)
                        dots[row_step][column_step] += a_slab[offset][thread_row + 16 * row_step] *
                                                       b_slab[offset][thread_column + 16 * column_step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint row_step = 0; row_step != 4; ++row_step)
            for (uint column_step = 0; column_step != 4; ++column_step) {
                uint const row = first_row + thread_row + 16 * row_step,
                           column = first_column + thread_column + 16 * column_step;
                if (row < arguments.rows_end && column < arguments.column_count)
                    nk_cross_scaled_block_add_metal_<scale_>(
                        sums[row_step][column_step], dots[row_step][column_step],
                        scale_ == nk_cross_scale_e4m3_metal_k ? 0x38
                                                              : a_scales[row * arguments.a_scales_stride + block],
                        scale_ == nk_cross_scale_e4m3_metal_k ? 0x38
                                                              : b_scales[column * arguments.b_scales_stride + block]);
            }
    }
    uint const tensor_product = nk_cross_tensor_product_metal_(a_tensor, b_tensor);
    device uint *c = (device uint *)arguments.c;
    for (uint output = 0; output != 16; ++output) {
        uint const row_step = output / 4, column_step = output % 4;
        uint const row = first_row + thread_row + 16 * row_step,
                   column = first_column + thread_column + 16 * column_step;
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        c[row * arguments.c_stride + column] = nk_cross_output_metal_(
            metric, nk_cross_cell_metal_(arguments, row, column),
            nk_cross_scaled_dot_metal_(sums[row_step][column_step], tensor_product), norms[0][row - first_row],
            norms[1][column - first_column]);
    }
}

kernel void nk_dots_pack_mxfp8e4m3_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                                 uint simdgroups [[simdgroups_per_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *packed = (device uchar *)arguments.b_packed;
    device uchar const *scales = (device uchar const *)arguments.scales;
    device float const *tensor = (device float const *)arguments.tensor_scale;
    nk_cross_scaled_pack_metal_<nk::e4m3_t, 32, nk_cross_scale_e8m0_metal_k>(b, packed, scales, tensor, arguments,
                                                                             group * simdgroups + simdgroup, lane);
}

kernel void nk_dots_pack_mxfp8e5m2_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                                 uint simdgroups [[simdgroups_per_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *packed = (device uchar *)arguments.b_packed;
    device uchar const *scales = (device uchar const *)arguments.scales;
    device float const *tensor = (device float const *)arguments.tensor_scale;
    nk_cross_scaled_pack_metal_<nk::e5m2_t, 32, nk_cross_scale_e8m0_metal_k>(b, packed, scales, tensor, arguments,
                                                                             group * simdgroups + simdgroup, lane);
}

kernel void nk_dots_pack_mxfp6e2m3_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                                 uint simdgroups [[simdgroups_per_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *packed = (device uchar *)arguments.b_packed;
    device uchar const *scales = (device uchar const *)arguments.scales;
    device float const *tensor = (device float const *)arguments.tensor_scale;
    nk_cross_scaled_pack_metal_<nk::e2m3_t, 32, nk_cross_scale_e8m0_metal_k>(b, packed, scales, tensor, arguments,
                                                                             group * simdgroups + simdgroup, lane);
}

kernel void nk_dots_pack_mxfp6e3m2_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                                 uint simdgroups [[simdgroups_per_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *packed = (device uchar *)arguments.b_packed;
    device uchar const *scales = (device uchar const *)arguments.scales;
    device float const *tensor = (device float const *)arguments.tensor_scale;
    nk_cross_scaled_pack_metal_<nk::e3m2_t, 32, nk_cross_scale_e8m0_metal_k>(b, packed, scales, tensor, arguments,
                                                                             group * simdgroups + simdgroup, lane);
}

kernel void nk_dots_pack_mxfp4_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                             uint group [[threadgroup_position_in_grid]],
                                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                                             uint simdgroups [[simdgroups_per_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *packed = (device uchar *)arguments.b_packed;
    device uchar const *scales = (device uchar const *)arguments.scales;
    device float const *tensor = (device float const *)arguments.tensor_scale;
    nk_cross_scaled_pack_metal_<nk::e2m1x2_t, 32, nk_cross_scale_e8m0_metal_k>(b, packed, scales, tensor, arguments,
                                                                               group * simdgroups + simdgroup, lane);
}

kernel void nk_dots_pack_nvfp4_metal_kernel_(constant nk_cross_pack_arguments_metal_t &arguments [[buffer(0)]],
                                             uint group [[threadgroup_position_in_grid]],
                                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                                             uint simdgroups [[simdgroups_per_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar *packed = (device uchar *)arguments.b_packed;
    device uchar const *scales = (device uchar const *)arguments.scales;
    device float const *tensor = (device float const *)arguments.tensor_scale;
    nk_cross_scaled_pack_metal_<nk::e2m1x2_t, 16, nk_cross_scale_e4m3_metal_k>(b, packed, scales, tensor, arguments,
                                                                               group * simdgroups + simdgroup, lane);
}

using nk_cross_shared_mxfp8e4m3_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_mxfp8e4m3_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                    threadgroup nk_cross_shared_mxfp8e4m3_metal_t &shared, uint2 group,
                                    uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_metal_<nk::e4m3_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                             thread_index);
}

using nk_cross_shared_mxfp8e5m2_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_mxfp8e5m2_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                    threadgroup nk_cross_shared_mxfp8e5m2_metal_t &shared, uint2 group,
                                    uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_metal_<nk::e5m2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                             thread_index);
}

using nk_cross_shared_mxfp6e2m3_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_mxfp6e2m3_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                    threadgroup nk_cross_shared_mxfp6e2m3_metal_t &shared, uint2 group,
                                    uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_metal_<nk::e2m3_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                             thread_index);
}

using nk_cross_shared_mxfp6e3m2_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_mxfp6e3m2_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                    threadgroup nk_cross_shared_mxfp6e3m2_metal_t &shared, uint2 group,
                                    uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_metal_<nk::e3m2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                             thread_index);
}

using nk_cross_shared_mxfp4_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_mxfp4_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_mxfp4_metal_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_scaled_tile_metal_<nk::e2m1x2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                               thread_index);
}

using nk_cross_shared_nvfp4_metal_t = nk_cross_shared_metal_t;
void nk_cross_tile_nvfp4_metal_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_nvfp4_metal_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_scaled_tile_metal_<nk::e2m1x2_t, 16, nk_cross_scale_e4m3_metal_k>(metric, arguments, shared, group,
                                                                               thread_index);
}

nk_define_cross_tile_metal_(dot, mxfp8e4m3, metal)
nk_define_cross_tile_metal_(dot, mxfp8e5m2, metal)
nk_define_cross_tile_metal_(dot, mxfp6e2m3, metal)
nk_define_cross_tile_metal_(dot, mxfp6e3m2, metal)
nk_define_cross_tile_metal_(dot, mxfp4, metal)
nk_define_cross_tile_metal_(dot, nvfp4, metal)
