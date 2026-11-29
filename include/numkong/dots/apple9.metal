/**
 *  @file include/numkong/dots/apple9.metal
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batched Dot Products for Apple GPUs of Metal family 9, on @c simdgroup_matrix products.
 *
 *  @sa include/numkong/dots/apple9.h, which embeds and launches this source after <tt>metal.metal</tt>
 *  @sa include/numkong/dots/apple10.metal, the M5 capability on the Neural Accelerators
 *
 *  Four simdgroups own a @b [64,64] output tile, each a @b [32,32] quadrant held as sixteen 8 × 8
 *  @c float accumulators, over steps of 32 dimensions staged into threadgroup tiles of @c half, or
 *  of @c bfloat for BF16. The 8-, 6- and 4-bit floats widen to @c half exactly on the way in, as
 *  <tt>metal.metal</tt> widens them, and every product of two staged values is exact in @c float, so only
 *  the sums round. A distance tile sums each staged line's squares on the thread that owns the
 *  line, as <tt>metal.metal</tt> does.
 */

/** Side of a threadgroup's output tile, dimensions per staged step, and threads per group. */
constant uint nk_cross_tile_apple9_k = 64, nk_cross_step_apple9_k = 32, nk_cross_threads_apple9_k = 128;
static_assert(nk_cross_tile_apple9_k == nk_cross_tile_metal_k, "unscaled kernels share the launch tile size");
static_assert(nk_cross_threads_apple9_k == 2 * nk_cross_tile_apple9_k, "one thread sums each staged line's norm");

constant uint nk_cross_scaled_tile_apple9_k = 32;

/** Staged values per line: one step, then 16 bytes that stagger consecutive lines across banks. */
constant uint nk_cross_pitch_apple9_k = nk_cross_step_apple9_k + 8;

/** Threadgroup memory of an @c apple9 tile, as @c nk_cross_shared_ampere_t is of an @c ampere one:
 *  the staged lines of A, then of B, as 16-bit values, each simdgroup's spill, and the norms. */
struct nk_cross_shared_apple9_t {
    alignas(16) ushort stage[2][nk_cross_tile_apple9_k][nk_cross_pitch_apple9_k];
    float spills[4][8][8];
    float norms[2][nk_cross_tile_apple9_k];
};

/** Threadgroup memory of a block-scaled @c apple9 tile: staged blocks of up to 32 values, the MX
 *  block size, as @c half, each simdgroup's spill, and the norms. */
struct nk_cross_scaled_shared_apple9_t {
    half stage[2][nk_cross_scaled_tile_apple9_k][32 + 8];
    float spills[4][8][8];
    float norms[2][nk_cross_scaled_tile_apple9_k];
};

/**
 *  @brief One @b [64,64] tile of C = A × Bᵀ, with B given row-major as @b [columns,depth], on
 *      @c simdgroup_matrix products accumulated in @c float.
 *
 *  Each thread streams the same aligned 16-byte chunks of the same lines through every step. A
 *  row's last chunk loads a byte at a time up to the depth, so no load passes a row's bytes, and
 *  its dimensions past the depth stage as the zeros every format widens to +0.
 */
template <typename dtype_>
void nk_cross_tile_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                           threadgroup nk_cross_shared_apple9_t &shared, uint2 group, uint thread_index, uint simdgroup,
                           uint lane) {
    using stage_t = typename dtype_::stage_t;
    constexpr uint side = nk_cross_tile_apple9_k, step = nk_cross_step_apple9_k, pitch = nk_cross_pitch_apple9_k;
    constexpr uint chunk_dimensions = dtype_::chunk_values;
    constexpr uint chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_cross_threads_apple9_k;
    uint const first_row = arguments.rows_begin + group.y * side, first_column = group.x * side;
    if (arguments.upper_triangle && first_column + side <= first_row) return; // below the diagonal, group-uniform
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup stage_t(*stage)[side][pitch] = (threadgroup stage_t(*)[side][pitch])shared.stage;

    device uint4 const *lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<stage_t, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_cross_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        uint const row = first_row + line, column = first_column + line;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<stage_t, 4> *)&stage[operand][line][line_dimensions[index]];
        device uchar const *start = operand ? b + column * arguments.b_stride : a + row * arguments.a_stride;
        bool const present = operand ? column < arguments.column_count : row < arguments.rows_end;
        lines[index] = present ? (device uint4 const *)start : nullptr;
    }

    // Each thread owns one staged line, a row of A and then a column of B, whose squares it sums
    uint const norm_operand = thread_index / side, norm_line = thread_index % side;
    threadgroup vec<stage_t, 4> const *norm_quads = (threadgroup vec<stage_t, 4> const *)stage[norm_operand][norm_line];
    bool const sums_norm = metric != nk_cross_dot_metal_k && (norm_operand == 0 || arguments.upper_triangle);
    float norm = 0;

    uint const quadrant_row = simdgroup / 2 * 32, quadrant_column = simdgroup % 2 * 32;
    threadgroup stage_t const(*a_quadrant)[pitch] = stage[0] + quadrant_row;
    threadgroup stage_t const(*b_quadrant)[pitch] = stage[1] + quadrant_column;
    simdgroup_matrix<float, 8, 8> sums[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            sums[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    for (uint depth_start = 0; depth_start < arguments.depth; depth_start += step) {
        for (uint index = 0; index != chunks_per_thread; ++index) {
            uint const dimension = depth_start + line_dimensions[index];
            uint4 chunk = uint4(0);
            if (lines[index] && dimension + chunk_dimensions <= arguments.depth)
                chunk = lines[index][dimension / chunk_dimensions];
            else if (lines[index] && dimension < arguments.depth)
                chunk = nk_tail_load_metal_((device uchar const *)(lines[index] + dimension / chunk_dimensions),
                                            (arguments.depth - dimension) * 16 / chunk_dimensions);
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = dtype_::quad(chunk, quad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sums_norm)
            for (uint quad = 0; quad != step / 4; ++quad) {
                float4 const values = float4(norm_quads[quad]);
                norm += values.x * values.x;
                norm += values.y * values.y;
                norm += values.z * values.z;
                norm += values.w * values.w;
            }
        for (uint offset = 0; offset != step; offset += 8) {
            simdgroup_matrix<stage_t, 8, 8> a_fragments[4], b_fragments[4];
            for (uint row_step = 0; row_step != 4; ++row_step)
                simdgroup_load(a_fragments[row_step], &a_quadrant[8 * row_step][offset], pitch);
            for (uint column_step = 0; column_step != 4; ++column_step)
                simdgroup_load(b_fragments[column_step], &b_quadrant[8 * column_step][offset], pitch, ulong2(0, 0),
                               true);
            for (uint row_step = 0; row_step != 4; ++row_step)
                for (uint column_step = 0; column_step != 4; ++column_step)
                    simdgroup_multiply_accumulate(sums[row_step][column_step], a_fragments[row_step],
                                                  b_fragments[column_step], sums[row_step][column_step]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // A packed B's column norms come from its pack, after the rows of codes
    if (metric != nk_cross_dot_metal_k) {
        device float const *packed_norms = (device float const *)(b + arguments.column_count * arguments.b_stride);
        uint const column = first_column + norm_line;
        shared.norms[norm_operand][norm_line] = norm_operand == 0 || arguments.upper_triangle ? norm
                                                : column < arguments.column_count             ? packed_norms[column]
                                                                                              : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fragments pass through the simdgroup's spill so each cell is stored only inside the output.
    device uint *c = (device uint *)arguments.c;
    threadgroup float (*spill)[8] = shared.spills[simdgroup];
    for (uint row_step = 0; row_step != 4; ++row_step) {
        for (uint column_step = 0; column_step != 4; ++column_step) {
            simdgroup_store(sums[row_step][column_step], &spill[0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint cell = lane; cell < 64; cell += 32) {
                uint const row = first_row + quadrant_row + 8 * row_step + cell / 8;
                uint const column = first_column + quadrant_column + 8 * column_step + cell % 8;
                if (row >= arguments.rows_end || column >= arguments.column_count) continue;
                if (arguments.upper_triangle && column < row) continue;
                c[row * arguments.c_stride + column] = nk_cross_output_metal_(
                    metric, nk_cross_cell_metal_(arguments, row, column), spill[cell / 8][cell % 8],
                    shared.norms[0][row - first_row], shared.norms[1][column - first_column]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/** One @b [32,32] tile of block-scaled C = A × Bᵀ, a block at a time; a distance tile's norms run
 *  sequentially per row, after the diagonal exit. */
template <typename dtype_, uint block_size_, nk_cross_scale_metal_t scale_>
void nk_cross_scaled_tile_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                  threadgroup nk_cross_scaled_shared_apple9_t &shared, uint2 group, uint thread_index,
                                  uint simdgroup, uint lane) {
    constexpr uint side = nk_cross_scaled_tile_apple9_k, pitch = block_size_ + 8;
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
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    if (metric != nk_cross_dot_metal_k)
        nk_cross_scaled_norms_metal_<dtype_, block_size_, scale_, side>(a, b, a_scales, b_scales, a_tensor, b_tensor,
                                                                        arguments, group, thread_index, shared.norms);
    uint const quadrant_row = simdgroup / 2 * 16, quadrant_column = simdgroup % 2 * 16;
    nk_cross_scaled_sum_metal_t sums[2][2][2] = {};
    threadgroup float (*spill)[8] = shared.spills[simdgroup];
    for (uint block = 0; block != arguments.depth / block_size_; ++block) {
        for (uint cell = thread_index; cell < side * block_size_; cell += nk_cross_threads_apple9_k) {
            uint const line = cell / block_size_, offset = cell % block_size_;
            uint const row = first_row + line, column = first_column + line;
            uint const dimension = block * block_size_ + offset;
            stage[0][line][offset] = row < arguments.rows_end
                                         ? half(dtype_::load(a + row * arguments.a_stride, dimension))
                                         : half(0);
            stage[1][line][offset] = column < arguments.column_count
                                         ? half(dtype_::load(b + column * arguments.b_stride, dimension))
                                         : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> dots[2][2];
        for (uint fragment_index = 0; fragment_index != 4; ++fragment_index) {
            uint const row_step = fragment_index / 2, column_step = fragment_index % 2;
            dots[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0);
        }
        for (uint offset = 0; offset != block_size_; offset += 8) {
            simdgroup_matrix<half, 8, 8> a_fragments[2], b_fragments[2];
            for (uint row_step = 0; row_step != 2; ++row_step)
                simdgroup_load(a_fragments[row_step], &stage[0][quadrant_row + 8 * row_step][offset], pitch);
            for (uint column_step = 0; column_step != 2; ++column_step)
                simdgroup_load(b_fragments[column_step], &stage[1][quadrant_column + 8 * column_step][offset], pitch,
                               ulong2(0), true);
            for (uint fragment_index = 0; fragment_index != 4; ++fragment_index) {
                uint const row_step = fragment_index / 2, column_step = fragment_index % 2;
                simdgroup_multiply_accumulate(dots[row_step][column_step], a_fragments[row_step],
                                              b_fragments[column_step], dots[row_step][column_step]);
            }
        }
        for (uint fragment_index = 0; fragment_index != 4; ++fragment_index) {
            uint const row_step = fragment_index / 2, column_step = fragment_index % 2;
            simdgroup_store(dots[row_step][column_step], &spill[0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint part = 0; part != 2; ++part) {
                uint const cell = lane + part * 32;
                uint const row = first_row + quadrant_row + 8 * row_step + cell / 8;
                uint const column = first_column + quadrant_column + 8 * column_step + cell % 8;
                if (row >= arguments.rows_end || column >= arguments.column_count) continue;
                nk_cross_scaled_block_add_metal_<scale_>(sums[row_step][column_step][part], spill[cell / 8][cell % 8],
                                                         a_scales[row * arguments.a_scales_stride + block],
                                                         b_scales[column * arguments.b_scales_stride + block]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint const tensor_product = nk_cross_tensor_product_metal_(a_tensor, b_tensor);
    device uint *c = (device uint *)arguments.c;
    for (uint output = 0; output != 8; ++output) {
        uint const row_step = output / 4, column_step = output / 2 % 2, part = output % 2;
        uint const cell = lane + part * 32;
        uint const row = first_row + quadrant_row + 8 * row_step + cell / 8;
        uint const column = first_column + quadrant_column + 8 * column_step + cell % 8;
        if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
            continue;
        c[row * arguments.c_stride + column] = nk_cross_output_metal_(
            metric, nk_cross_cell_metal_(arguments, row, column),
            nk_cross_scaled_dot_metal_(sums[row_step][column_step][part], tensor_product),
            shared.norms[0][row - first_row], shared.norms[1][column - first_column]);
    }
}

/*  Each dtype's @c simdgroup_matrix tile, beside the threadgroup memory its entries declare. */

using nk_cross_shared_f16_apple9_t = nk_cross_shared_apple9_t;
void nk_cross_tile_f16_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                               threadgroup nk_cross_shared_f16_apple9_t &shared, uint2 group, uint thread_index,
                               uint simdgroup, uint lane) {
    nk_cross_tile_apple9_<nk::f16_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_bf16_apple9_t = nk_cross_shared_apple9_t;
void nk_cross_tile_bf16_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_bf16_apple9_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_tile_apple9_<nk::bf16_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e4m3_apple9_t = nk_cross_shared_apple9_t;
void nk_cross_tile_e4m3_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_e4m3_apple9_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_tile_apple9_<nk::e4m3_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e5m2_apple9_t = nk_cross_shared_apple9_t;
void nk_cross_tile_e5m2_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_e5m2_apple9_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_tile_apple9_<nk::e5m2_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e3m2_apple9_t = nk_cross_shared_apple9_t;
void nk_cross_tile_e3m2_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_e3m2_apple9_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_tile_apple9_<nk::e3m2_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e2m3_apple9_t = nk_cross_shared_apple9_t;
void nk_cross_tile_e2m3_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_e2m3_apple9_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_tile_apple9_<nk::e2m3_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_e2m1_apple9_t = nk_cross_shared_apple9_t;
void nk_cross_tile_e2m1_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                threadgroup nk_cross_shared_e2m1_apple9_t &shared, uint2 group, uint thread_index,
                                uint simdgroup, uint lane) {
    nk_cross_tile_apple9_<nk::e2m1x2_t>(metric, arguments, shared, group, thread_index, simdgroup, lane);
}

using nk_cross_shared_mxfp8e4m3_apple9_t = nk_cross_scaled_shared_apple9_t;
void nk_cross_tile_mxfp8e4m3_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                     threadgroup nk_cross_shared_mxfp8e4m3_apple9_t &shared, uint2 group,
                                     uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple9_<nk::e4m3_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                              thread_index, simdgroup, lane);
}

using nk_cross_shared_mxfp8e5m2_apple9_t = nk_cross_scaled_shared_apple9_t;
void nk_cross_tile_mxfp8e5m2_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                     threadgroup nk_cross_shared_mxfp8e5m2_apple9_t &shared, uint2 group,
                                     uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple9_<nk::e5m2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                              thread_index, simdgroup, lane);
}

using nk_cross_shared_mxfp6e2m3_apple9_t = nk_cross_scaled_shared_apple9_t;
void nk_cross_tile_mxfp6e2m3_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                     threadgroup nk_cross_shared_mxfp6e2m3_apple9_t &shared, uint2 group,
                                     uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple9_<nk::e2m3_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                              thread_index, simdgroup, lane);
}

using nk_cross_shared_mxfp6e3m2_apple9_t = nk_cross_scaled_shared_apple9_t;
void nk_cross_tile_mxfp6e3m2_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                     threadgroup nk_cross_shared_mxfp6e3m2_apple9_t &shared, uint2 group,
                                     uint thread_index, uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple9_<nk::e3m2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                              thread_index, simdgroup, lane);
}

using nk_cross_shared_mxfp4_apple9_t = nk_cross_scaled_shared_apple9_t;
void nk_cross_tile_mxfp4_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_mxfp4_apple9_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple9_<nk::e2m1x2_t, 32, nk_cross_scale_e8m0_metal_k>(metric, arguments, shared, group,
                                                                                thread_index, simdgroup, lane);
}

using nk_cross_shared_nvfp4_apple9_t = nk_cross_scaled_shared_apple9_t;
void nk_cross_tile_nvfp4_apple9_(nk_cross_metric_metal_t metric, constant nk_cross_arguments_metal_t &arguments,
                                 threadgroup nk_cross_shared_nvfp4_apple9_t &shared, uint2 group, uint thread_index,
                                 uint simdgroup, uint lane) {
    nk_cross_scaled_tile_apple9_<nk::e2m1x2_t, 16, nk_cross_scale_e4m3_metal_k>(metric, arguments, shared, group,
                                                                                thread_index, simdgroup, lane);
}

#pragma region Kernels

nk_define_cross_tile_metal_(dot, f16, apple9)
nk_define_cross_tile_metal_(dot, bf16, apple9)
nk_define_cross_tile_metal_(dot, e4m3, apple9)
nk_define_cross_tile_metal_(dot, e5m2, apple9)
nk_define_cross_tile_metal_(dot, e3m2, apple9)
nk_define_cross_tile_metal_(dot, e2m3, apple9)
nk_define_cross_tile_metal_(dot, e2m1, apple9)
nk_define_cross_tile_metal_(dot, mxfp8e4m3, apple9)
nk_define_cross_tile_metal_(dot, mxfp8e5m2, apple9)
nk_define_cross_tile_metal_(dot, mxfp6e2m3, apple9)
nk_define_cross_tile_metal_(dot, mxfp6e3m2, apple9)
nk_define_cross_tile_metal_(dot, mxfp4, apple9)
nk_define_cross_tile_metal_(dot, nvfp4, apple9)

#pragma endregion Kernels
