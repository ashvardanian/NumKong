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
 *  of @c bfloat for BF16 and the MX formats. The 8-, 6- and 4-bit floats widen exactly on the way
 *  in, as the SIMT tiles widen them, and every product of two staged values is exact in @c float,
 *  so only the sums round. A distance tile sums each staged line's squares on the thread that owns
 *  the line, as <tt>metal.metal</tt> does.
 */

/** Side of a threadgroup's output tile, dimensions per staged step, and threads per group. */
constant uint nk_dots_tile_apple9_k = 64, nk_dots_step_apple9_k = 32, nk_dots_threads_apple9_k = 128;
static_assert(nk_dots_tile_apple9_k == nk_dots_tile_metal_k, "unscaled kernels share the launch tile size");
static_assert(nk_dots_threads_apple9_k == 2 * nk_dots_tile_apple9_k, "one thread sums each staged line's norm");

/** Staged values per line: one step, then 16 bytes that stagger consecutive lines across banks. */
constant uint nk_dots_pitch_apple9_k = nk_dots_step_apple9_k + 8;

/** Threadgroup memory of an @c apple9 tile, as @c nk_dots_shared_ampere_t is of an @c ampere one:
 *  the staged lines of A, then of B, as 16-bit values, each simdgroup's spill, and the norms. */
struct nk_dots_shared_apple9_t {
    alignas(16) ushort stage[2][nk_dots_tile_apple9_k][nk_dots_pitch_apple9_k];
    float spills[4][8][8];
    float norms[2][nk_dots_tile_apple9_k];
};

/** Threadgroup memory of an MX @c apple9 tile: the plain tile's, and the tile's rebasing. */
struct nk_dots_rebased_shared_apple9_t {
    nk_dots_shared_apple9_t tile;
    nk_dots_rebase_metal_t rebase;
};

/** The 16-byte chunks of line @p line of A, for @p operand 0, or of B, and null past the matrix. */
inline device uint4 const *nk_dots_line_apple9_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                                uint first_column, uint operand, uint line) {
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    uint const row = first_row + line, column = first_column + line;
    if (operand)
        return column < arguments.column_count ? (device uint4 const *)(b + column * arguments.b_stride) : nullptr;
    return row < arguments.rows_end ? (device uint4 const *)(a + row * arguments.a_stride) : nullptr;
}

/** The chunk of @p line from @p dimension, of @p chunk_dimensions values: whole inside the depth, a
 *  byte at a time across its end so no load passes a row's bytes, and zeros past it, which every
 *  format widens to +0. */
inline uint4 nk_dots_line_chunk_apple9_(device uint4 const *line, uint dimension, uint depth, uint chunk_dimensions) {
    if (line && dimension + chunk_dimensions <= depth) return line[dimension / chunk_dimensions];
    if (line && dimension < depth)
        return nk_tail_load_metal_((device uchar const *)(line + dimension / chunk_dimensions),
                                   (depth - dimension) * 16 / chunk_dimensions);
    return uint4(0);
}

/** Folds one staged step of half lines into a simdgroup's quadrant of sums and, for distances,
 *  the staged line a thread owns, a row of A and then a column of B, into its norm. */
void nk_dots_update_step_f16_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                     threadgroup nk_dots_shared_apple9_t &shared, uint thread_index, uint simdgroup,
                                     thread simdgroup_matrix<float, 8, 8> (&sums)[4][4], thread float &norm) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    uint const norm_operand = thread_index / side, norm_line = thread_index % side;
    if (metric != nk_dots_metric_dot_k && (norm_operand == 0 || arguments.upper_triangle)) {
        threadgroup vec<half, 4> const *norm_quads = (threadgroup vec<half, 4> const *)stage[norm_operand][norm_line];
        for (uint quad = 0; quad != step / 4; ++quad) {
            float4 const values = float4(norm_quads[quad]);
            norm += values.x * values.x;
            norm += values.y * values.y;
            norm += values.z * values.z;
            norm += values.w * values.w;
        }
    }
    threadgroup half const(*a_quadrant)[pitch] = stage[0] + simdgroup / 2 * 32;
    threadgroup half const(*b_quadrant)[pitch] = stage[1] + simdgroup % 2 * 32;
    for (uint offset = 0; offset != step; offset += 8) {
        simdgroup_matrix<half, 8, 8> a_fragments[4], b_fragments[4];
        for (uint row_step = 0; row_step != 4; ++row_step)
            simdgroup_load(a_fragments[row_step], &a_quadrant[8 * row_step][offset], pitch);
        for (uint column_step = 0; column_step != 4; ++column_step)
            simdgroup_load(b_fragments[column_step], &b_quadrant[8 * column_step][offset], pitch, ulong2(0, 0), true);
        for (uint row_step = 0; row_step != 4; ++row_step)
            for (uint column_step = 0; column_step != 4; ++column_step)
                simdgroup_multiply_accumulate(sums[row_step][column_step], a_fragments[row_step],
                                              b_fragments[column_step], sums[row_step][column_step]);
    }
}

/** Folds one staged step of bfloat lines into a simdgroup's quadrant of sums and, for distances,
 *  the staged line a thread owns, a row of A and then a column of B, into its norm. */
void nk_dots_update_step_bf16_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                      threadgroup nk_dots_shared_apple9_t &shared, uint thread_index, uint simdgroup,
                                      thread simdgroup_matrix<float, 8, 8> (&sums)[4][4], thread float &norm) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    threadgroup bfloat(*stage)[side][pitch] = (threadgroup bfloat(*)[side][pitch])shared.stage;
    uint const norm_operand = thread_index / side, norm_line = thread_index % side;
    if (metric != nk_dots_metric_dot_k && (norm_operand == 0 || arguments.upper_triangle)) {
        threadgroup vec<bfloat, 4> const *norm_quads =
            (threadgroup vec<bfloat, 4> const *)stage[norm_operand][norm_line];
        for (uint quad = 0; quad != step / 4; ++quad) {
            float4 const values = float4(norm_quads[quad]);
            norm += values.x * values.x;
            norm += values.y * values.y;
            norm += values.z * values.z;
            norm += values.w * values.w;
        }
    }
    threadgroup bfloat const(*a_quadrant)[pitch] = stage[0] + simdgroup / 2 * 32;
    threadgroup bfloat const(*b_quadrant)[pitch] = stage[1] + simdgroup % 2 * 32;
    for (uint offset = 0; offset != step; offset += 8) {
        simdgroup_matrix<bfloat, 8, 8> a_fragments[4], b_fragments[4];
        for (uint row_step = 0; row_step != 4; ++row_step)
            simdgroup_load(a_fragments[row_step], &a_quadrant[8 * row_step][offset], pitch);
        for (uint column_step = 0; column_step != 4; ++column_step)
            simdgroup_load(b_fragments[column_step], &b_quadrant[8 * column_step][offset], pitch, ulong2(0, 0), true);
        for (uint row_step = 0; row_step != 4; ++row_step)
            for (uint column_step = 0; column_step != 4; ++column_step)
                simdgroup_multiply_accumulate(sums[row_step][column_step], a_fragments[row_step],
                                              b_fragments[column_step], sums[row_step][column_step]);
    }
}

/** Publishes a distance tile's norms, a packed B's from its pack after its rows of codes and
 *  scales, then stores a simdgroup's quadrant of sums times the tensor @p factor, or their
 *  distances, through its spill, so each cell is stored only inside the output. */
void nk_dots_store_tile_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_apple9_t &shared, uint first_row, uint first_column,
                                uint thread_index, uint simdgroup, uint lane,
                                thread simdgroup_matrix<float, 8, 8> const (&sums)[4][4], float norm,
                                nk_dots_tensor_factor_t factor) {
    constexpr uint side = nk_dots_tile_apple9_k;
    if (metric != nk_dots_metric_dot_k) {
        device uchar const *b = (device uchar const *)arguments.b;
        device float const *packed_norms =
            (device float const *)(b + arguments.column_count * (arguments.b_stride + arguments.b_scales_stride));
        uint const norm_operand = thread_index / side, norm_line = thread_index % side;
        uint const column = first_column + norm_line;
        shared.norms[norm_operand][norm_line] = norm_operand == 0 || arguments.upper_triangle ? norm
                                                : column < arguments.column_count             ? packed_norms[column]
                                                                                              : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint const quadrant_row = simdgroup / 2 * 32, quadrant_column = simdgroup % 2 * 32;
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
                float const dot = nk_dots_tensor_factor_unit_metal_(factor)
                                      ? spill[cell / 8][cell % 8]
                                      : nk_dots_wide_times_metal_({float2(spill[cell / 8][cell % 8], 0), 0}, factor);
                c[row * arguments.c_stride + column] = nk_dots_output_f32_metal_(
                    metric, nk_dots_cell_metal_(arguments, row, column), dot, shared.norms[0][row - first_row],
                    shared.norms[1][column - first_column]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/** Writes a simdgroup's quadrant of sums of a cut piece into its @p slot , in rows of the tile,
 *  then the norm the thread sums, of a row and then of a column, for a join to add up, as
 *  @c nk_dots_tile_store_slot_metal_ does. */
void nk_dots_tile_store_slot_apple9_(device uchar *slot, uint thread_index, uint simdgroup,
                                     thread simdgroup_matrix<float, 8, 8> const (&sums)[4][4], float norm) {
    constexpr uint side = nk_dots_tile_apple9_k;
    device float *words = (device float *)slot;
    device float *quadrant = words + simdgroup / 2 * 32 * side + simdgroup % 2 * 32;
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            simdgroup_store(sums[row_step][column_step], quadrant + 8 * row_step * side + 8 * column_step, side);
    words[side * side + thread_index] = norm;
}

/** Turns a simdgroup's quadrant of rebased sums into dots in place through its spill, as
 *  @c nk_dots_rebased_dot_ue8m0_metal_ finds each, past the matrix and below a Gram matrix's
 *  diagonal left as they are. A template only over the element type. */
template <typename element_type_>
void nk_dots_rebased_dots_apple9_(constant nk_dots_tile_arguments_metal_t &arguments,
                                  threadgroup nk_dots_rebased_shared_apple9_t &shared, uint first_row,
                                  uint first_column, uint simdgroup, uint lane,
                                  thread simdgroup_matrix<float, 8, 8> (&sums)[4][4], nk_dots_tensor_factor_t factor) {
    uint const quadrant_row = simdgroup / 2 * 32, quadrant_column = simdgroup % 2 * 32;
    threadgroup float (*spill)[8] = shared.tile.spills[simdgroup];
    for (uint fragment_index = 0; fragment_index != 16; ++fragment_index) {
        uint const row_step = fragment_index / 4, column_step = fragment_index % 4;
        simdgroup_store(sums[row_step][column_step], &spill[0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cell = lane; cell < 64; cell += 32) {
            uint const row = first_row + quadrant_row + 8 * row_step + cell / 8;
            uint const column = first_column + quadrant_column + 8 * column_step + cell % 8;
            if (row >= arguments.rows_end || column >= arguments.column_count ||
                (arguments.upper_triangle && column < row))
                continue;
            spill[cell / 8][cell % 8] = nk_dots_rebased_dot_ue8m0_metal_<element_type_>(
                arguments, shared.rebase, first_row, first_column, row, column, spill[cell / 8][cell % 8], factor);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(sums[row_step][column_step], &spill[0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/** Writes a simdgroup's quadrant of sums of cut @p piece into its @p slot as wide partials through
 *  its spill, in rows of the tile, as @c nk_dots_wide_partial_metal_ finds each. */
template <typename element_type_>
void nk_dots_tile_store_slot_wide_apple9_(device uchar *slot, constant nk_dots_tile_arguments_metal_t &arguments,
                                          threadgroup nk_dots_shared_apple9_t &shared,
                                          threadgroup nk_dots_rebase_metal_t const *rebase,
                                          thread nk_dots_piece_metal_t const &piece, uint first_row, uint first_column,
                                          uint simdgroup, uint lane,
                                          thread simdgroup_matrix<float, 8, 8> const (&sums)[4][4]) {
    constexpr uint side = nk_dots_tile_apple9_k;
    uint first_dimension, end_dimension;
    nk_dots_piece_dimensions_metal_(arguments, piece, nk_dots_step_apple9_k, first_dimension, end_dimension);
    device uint2 *partials = (device uint2 *)slot;
    uint const quadrant_row = simdgroup / 2 * 32, quadrant_column = simdgroup % 2 * 32;
    threadgroup float (*spill)[8] = shared.spills[simdgroup];
    for (uint fragment_index = 0; fragment_index != 16; ++fragment_index) {
        uint const row_step = fragment_index / 4, column_step = fragment_index % 4;
        simdgroup_store(sums[row_step][column_step], &spill[0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cell = lane; cell < 64; cell += 32) {
            uint const tile_row = quadrant_row + 8 * row_step + cell / 8;
            uint const tile_column = quadrant_column + 8 * column_step + cell % 8;
            partials[tile_row * side + tile_column] = nk_dots_wide_partial_metal_<element_type_>(
                arguments, rebase, first_row, first_column, first_row + tile_row, first_column + tile_column,
                spill[cell / 8][cell % 8], 0, first_dimension, end_dimension);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/*  Each dtype's @b [64,64] tile of C = A × Bᵀ, with B given row-major as @b [columns,depth], on
 *  @c simdgroup_matrix products accumulated in @c float, beside the threadgroup memory its entries
 *  declare. Each thread streams the same aligned 16-byte chunks of the same lines through every
 *  step, widened by its dtype's @c quad. */

using nk_dots_shared_f16_apple9_t = nk_dots_shared_apple9_t;

/** Walks @p piece of an F16 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_f16_apple9_(threadgroup nk_dots_shared_f16_apple9_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece,
                                       thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::f16_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    device uint4 const *lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<half, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<half, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
    }
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const depth_start = nk_dots_piece_slab_metal_(piece, walked) * step;
        for (uint index = 0; index != chunks_per_thread; ++index) {
            uint4 const chunk = nk_dots_line_chunk_apple9_(lines[index], depth_start + line_dimensions[index],
                                                           arguments.depth, chunk_dimensions);
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = nk::f16_t::quad(chunk, quad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_step_f16_apple9_(metric, arguments, shared, thread_index, simdgroup, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_f16_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_f16_apple9_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_f16_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple9_(slot, thread_index, simdgroup, accumulators, norm);
        return;
    }
    nk_dots_store_tile_apple9_(metric, arguments, shared, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
}

using nk_dots_shared_bf16_apple9_t = nk_dots_shared_apple9_t;

/** Walks @p piece of a BF16 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_bf16_apple9_(threadgroup nk_dots_shared_bf16_apple9_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece,
                                        thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::bf16_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    threadgroup bfloat(*stage)[side][pitch] = (threadgroup bfloat(*)[side][pitch])shared.stage;
    device uint4 const *lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<bfloat, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<bfloat, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
    }
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const depth_start = nk_dots_piece_slab_metal_(piece, walked) * step;
        for (uint index = 0; index != chunks_per_thread; ++index) {
            uint4 const chunk = nk_dots_line_chunk_apple9_(lines[index], depth_start + line_dimensions[index],
                                                           arguments.depth, chunk_dimensions);
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = nk::bf16_t::quad(chunk, quad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_step_bf16_apple9_(metric, arguments, shared, thread_index, simdgroup, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_bf16_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_bf16_apple9_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_bf16_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    constexpr uint side = nk_dots_tile_apple9_k;
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple9_(slot, thread_index, simdgroup, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        norm = nk_dots_line_norm_bf16_metal_(arguments, first_row, first_column, thread_index / side,
                                             thread_index % side, norm);
    nk_dots_store_tile_apple9_(metric, arguments, shared, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_bf16_metal_(metric, arguments, shared.norms[0], shared.norms[1], side, first_row,
                                            first_column, thread_index, lane, nk_dots_threads_apple9_k);
}

using nk_dots_shared_e4m3_apple9_t = nk_dots_shared_apple9_t;

/** Walks @p piece of an E4M3 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e4m3_apple9_(threadgroup nk_dots_shared_e4m3_apple9_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece,
                                        thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e4m3_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    device uint4 const *lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<half, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<half, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
    }
    float norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index)
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = nk::e4m3_t::quad(chunks[index], quad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions);
        nk_dots_update_step_f16_apple9_(metric, arguments, shared, thread_index, simdgroup, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e4m3_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_e4m3_apple9_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e4m3_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple9_(slot, thread_index, simdgroup, accumulators, norm);
        return;
    }
    nk_dots_store_tile_apple9_(metric, arguments, shared, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
}

using nk_dots_shared_e5m2_apple9_t = nk_dots_shared_apple9_t;

/** Walks @p piece of an E5M2 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e5m2_apple9_(threadgroup nk_dots_shared_e5m2_apple9_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece,
                                        thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e5m2_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    device uint4 const *lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<half, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<half, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
    }
    float norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index)
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = nk::e5m2_t::quad(chunks[index], quad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions);
        nk_dots_update_step_f16_apple9_(metric, arguments, shared, thread_index, simdgroup, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e5m2_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_e5m2_apple9_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e5m2_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple9_(slot, thread_index, simdgroup, accumulators, norm);
        return;
    }
    nk_dots_store_tile_apple9_(metric, arguments, shared, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
}

using nk_dots_shared_e3m2_apple9_t = nk_dots_shared_apple9_t;

/** Walks @p piece of an E3M2 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e3m2_apple9_(threadgroup nk_dots_shared_e3m2_apple9_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece,
                                        thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e3m2_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    device uint4 const *lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<half, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<half, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
    }
    float norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index)
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = nk::e3m2_t::quad(chunks[index], quad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions);
        nk_dots_update_step_f16_apple9_(metric, arguments, shared, thread_index, simdgroup, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e3m2_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_e3m2_apple9_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e3m2_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple9_(slot, thread_index, simdgroup, accumulators, norm);
        return;
    }
    nk_dots_store_tile_apple9_(metric, arguments, shared, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
}

using nk_dots_shared_e2m3_apple9_t = nk_dots_shared_apple9_t;

/** Walks @p piece of an E2M3 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e2m3_apple9_(threadgroup nk_dots_shared_e2m3_apple9_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece,
                                        thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e2m3_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    device uint4 const *lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<half, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<half, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
    }
    float norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index)
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = nk::e2m3_t::quad(chunks[index], quad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions);
        nk_dots_update_step_f16_apple9_(metric, arguments, shared, thread_index, simdgroup, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e2m3_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_e2m3_apple9_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e2m3_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple9_(slot, thread_index, simdgroup, accumulators, norm);
        return;
    }
    nk_dots_store_tile_apple9_(metric, arguments, shared, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
}

using nk_dots_shared_e2m1_apple9_t = nk_dots_shared_apple9_t;

/** Walks @p piece of an E2M1 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e2m1_apple9_(threadgroup nk_dots_shared_e2m1_apple9_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece,
                                        thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e2m1x2_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    device uint4 const *lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<half, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<half, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
    }
    float norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions);
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index)
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = nk::e2m1x2_t::quad(chunks[index], quad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions);
        nk_dots_update_step_f16_apple9_(metric, arguments, shared, thread_index, simdgroup, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e2m1_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_e2m1_apple9_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e2m1_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_apple9_(slot, thread_index, simdgroup, accumulators, norm);
        return;
    }
    nk_dots_store_tile_apple9_(metric, arguments, shared, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
}

/*  Each MX tile is its element format's tile with every code times its UE8M0 scale relative to its
 *  line's base as it stages, as @c bfloat: those values and their products are exact while a row
 *  and a column spread at most 141 binades together, so the sums run the whole depth and only they
 *  round. Codes widen through the shifted @c half decoders into @c float before any multiply, their
 *  power of two folded into the scale, and the next step's codes and scales load while the
 *  simdgroups multiply the current one. The epilogue applies both bases, and cells past the window
 *  take exact block sums. */

using nk_dots_shared_mxfp8e4m3_apple9_t = nk_dots_rebased_shared_apple9_t;

/** Walks @p piece of an MXFP8 E4M3 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp8e4m3_apple9_(threadgroup nk_dots_shared_mxfp8e4m3_apple9_t &shared,
                                             nk_dots_metric_t metric,
                                             constant nk_dots_tile_arguments_metal_t &arguments,
                                             thread nk_dots_piece_metal_t const &piece,
                                             thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                             thread nk_dots_tile_position_t &position, uint thread_index,
                                             uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e4m3_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup bfloat(*stage)[side][pitch] = (threadgroup bfloat(*)[side][pitch])shared.tile.stage;
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    device uint4 const *lines[chunks_per_thread];
    device uchar const *scale_lines[chunks_per_thread];
    int line_bases[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<bfloat, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<bfloat, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
        scale_lines[index] = operand ? b_scales + (first_column + line) * arguments.b_scales_stride
                                     : a_scales + (first_row + line) * arguments.a_scales_stride;
        line_bases[index] = shared.rebase.bases[operand][line] - 8;
    }
    uint const norm_operand = thread_index / side,
               norm_vector = (norm_operand ? first_column : first_row) + thread_index % side;
    float norm = 0;
    if (metric != nk_dots_metric_dot_k && (norm_operand == 0 || arguments.upper_triangle) &&
        norm_vector < (norm_operand ? arguments.column_count : arguments.rows_end))
        norm = norm_operand
                   ? nk_dots_sumsq_lane_mxfp8e4m3_metal_(arguments.b + norm_vector * arguments.b_stride,
                                                         arguments.depth, 0,
                                                         b_scales + norm_vector * arguments.b_scales_stride, b_tensor)
                   : nk_dots_sumsq_lane_mxfp8e4m3_metal_(arguments.a + norm_vector * arguments.a_stride,
                                                         arguments.depth, 0,
                                                         a_scales + norm_vector * arguments.a_scales_stride, a_tensor);
    float unused_norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    uchar codes[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions),
        codes[index] = lines[index] ? scale_lines[index][(walk_start + line_dimensions[index]) / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index) {
            float const scale = nk_dots_relative_scale_ue8m0_metal_(codes[index], line_bases[index]);
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = vec<bfloat, 4>(
                    float4(nk_e4m3x4_to_f16x4_shifted_metal_(chunks[index][quad])) * scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions),
            codes[index] = lines[index] && next_start < arguments.depth
                               ? scale_lines[index][(next_start + line_dimensions[index]) / block_dimensions]
                               : 0;
        nk_dots_update_step_bf16_apple9_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, simdgroup,
                                         accumulators, unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_mxfp8e4m3_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup nk_dots_shared_mxfp8e4m3_apple9_t &shared,
                                    thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                    uint simdgroup, uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp8e4m3_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                            simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple9_<nk::e4m3_t>(slot, arguments, shared.tile, &shared.rebase, piece, first_row,
                                                         first_column, simdgroup, lane, accumulators);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple9_<nk::e4m3_t>(arguments, shared, first_row, first_column, simdgroup, lane, accumulators,
                                             factor);
    nk_dots_store_tile_apple9_(metric, arguments, shared.tile, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e4m3_t>(metric, arguments, shared.tile.norms[0], shared.tile.norms[1],
                                                         nk_dots_tile_apple9_k, first_row, first_column, thread_index,
                                                         lane, nk_dots_threads_apple9_k);
}

using nk_dots_shared_mxfp8e5m2_apple9_t = nk_dots_rebased_shared_apple9_t;

/** Walks @p piece of an MXFP8 E5M2 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp8e5m2_apple9_(threadgroup nk_dots_shared_mxfp8e5m2_apple9_t &shared,
                                             nk_dots_metric_t metric,
                                             constant nk_dots_tile_arguments_metal_t &arguments,
                                             thread nk_dots_piece_metal_t const &piece,
                                             thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                             thread nk_dots_tile_position_t &position, uint thread_index,
                                             uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e5m2_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup bfloat(*stage)[side][pitch] = (threadgroup bfloat(*)[side][pitch])shared.tile.stage;
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    device uint4 const *lines[chunks_per_thread];
    device uchar const *scale_lines[chunks_per_thread];
    int line_bases[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<bfloat, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<bfloat, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
        scale_lines[index] = operand ? b_scales + (first_column + line) * arguments.b_scales_stride
                                     : a_scales + (first_row + line) * arguments.a_scales_stride;
        line_bases[index] = shared.rebase.bases[operand][line] - 0;
    }
    uint const norm_operand = thread_index / side,
               norm_vector = (norm_operand ? first_column : first_row) + thread_index % side;
    float norm = 0;
    if (metric != nk_dots_metric_dot_k && (norm_operand == 0 || arguments.upper_triangle) &&
        norm_vector < (norm_operand ? arguments.column_count : arguments.rows_end))
        norm = norm_operand
                   ? nk_dots_sumsq_lane_mxfp8e5m2_metal_(arguments.b + norm_vector * arguments.b_stride,
                                                         arguments.depth, 0,
                                                         b_scales + norm_vector * arguments.b_scales_stride, b_tensor)
                   : nk_dots_sumsq_lane_mxfp8e5m2_metal_(arguments.a + norm_vector * arguments.a_stride,
                                                         arguments.depth, 0,
                                                         a_scales + norm_vector * arguments.a_scales_stride, a_tensor);
    float unused_norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    uchar codes[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions),
        codes[index] = lines[index] ? scale_lines[index][(walk_start + line_dimensions[index]) / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index) {
            float const scale = nk_dots_relative_scale_ue8m0_metal_(codes[index], line_bases[index]);
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = vec<bfloat, 4>(float4(nk::e5m2_t::quad(chunks[index], quad)) * scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions),
            codes[index] = lines[index] && next_start < arguments.depth
                               ? scale_lines[index][(next_start + line_dimensions[index]) / block_dimensions]
                               : 0;
        nk_dots_update_step_bf16_apple9_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, simdgroup,
                                         accumulators, unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_mxfp8e5m2_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup nk_dots_shared_mxfp8e5m2_apple9_t &shared,
                                    thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                    uint simdgroup, uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp8e5m2_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                            simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple9_<nk::e5m2_t>(slot, arguments, shared.tile, &shared.rebase, piece, first_row,
                                                         first_column, simdgroup, lane, accumulators);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple9_<nk::e5m2_t>(arguments, shared, first_row, first_column, simdgroup, lane, accumulators,
                                             factor);
    nk_dots_store_tile_apple9_(metric, arguments, shared.tile, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e5m2_t>(metric, arguments, shared.tile.norms[0], shared.tile.norms[1],
                                                         nk_dots_tile_apple9_k, first_row, first_column, thread_index,
                                                         lane, nk_dots_threads_apple9_k);
}

using nk_dots_shared_mxfp6e2m3_apple9_t = nk_dots_rebased_shared_apple9_t;

/** Walks @p piece of an MXFP6 E2M3 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp6e2m3_apple9_(threadgroup nk_dots_shared_mxfp6e2m3_apple9_t &shared,
                                             nk_dots_metric_t metric,
                                             constant nk_dots_tile_arguments_metal_t &arguments,
                                             thread nk_dots_piece_metal_t const &piece,
                                             thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                             thread nk_dots_tile_position_t &position, uint thread_index,
                                             uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e2m3_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup bfloat(*stage)[side][pitch] = (threadgroup bfloat(*)[side][pitch])shared.tile.stage;
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    device uint4 const *lines[chunks_per_thread];
    device uchar const *scale_lines[chunks_per_thread];
    int line_bases[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<bfloat, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<bfloat, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
        scale_lines[index] = operand ? b_scales + (first_column + line) * arguments.b_scales_stride
                                     : a_scales + (first_row + line) * arguments.a_scales_stride;
        line_bases[index] = shared.rebase.bases[operand][line] - 14;
    }
    uint const norm_operand = thread_index / side,
               norm_vector = (norm_operand ? first_column : first_row) + thread_index % side;
    float norm = 0;
    if (metric != nk_dots_metric_dot_k && (norm_operand == 0 || arguments.upper_triangle) &&
        norm_vector < (norm_operand ? arguments.column_count : arguments.rows_end))
        norm = norm_operand
                   ? nk_dots_sumsq_lane_mxfp6e2m3_metal_(arguments.b + norm_vector * arguments.b_stride,
                                                         arguments.depth, 0,
                                                         b_scales + norm_vector * arguments.b_scales_stride, b_tensor)
                   : nk_dots_sumsq_lane_mxfp6e2m3_metal_(arguments.a + norm_vector * arguments.a_stride,
                                                         arguments.depth, 0,
                                                         a_scales + norm_vector * arguments.a_scales_stride, a_tensor);
    float unused_norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    uchar codes[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions),
        codes[index] = lines[index] ? scale_lines[index][(walk_start + line_dimensions[index]) / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index) {
            float const scale = nk_dots_relative_scale_ue8m0_metal_(codes[index], line_bases[index]);
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = vec<bfloat, 4>(
                    float4(nk_e2m3x4_to_f16x4_shifted_metal_(chunks[index][quad])) * scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions),
            codes[index] = lines[index] && next_start < arguments.depth
                               ? scale_lines[index][(next_start + line_dimensions[index]) / block_dimensions]
                               : 0;
        nk_dots_update_step_bf16_apple9_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, simdgroup,
                                         accumulators, unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_mxfp6e2m3_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup nk_dots_shared_mxfp6e2m3_apple9_t &shared,
                                    thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                    uint simdgroup, uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp6e2m3_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                            simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple9_<nk::e2m3_t>(slot, arguments, shared.tile, &shared.rebase, piece, first_row,
                                                         first_column, simdgroup, lane, accumulators);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple9_<nk::e2m3_t>(arguments, shared, first_row, first_column, simdgroup, lane, accumulators,
                                             factor);
    nk_dots_store_tile_apple9_(metric, arguments, shared.tile, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e2m3_t>(metric, arguments, shared.tile.norms[0], shared.tile.norms[1],
                                                         nk_dots_tile_apple9_k, first_row, first_column, thread_index,
                                                         lane, nk_dots_threads_apple9_k);
}

using nk_dots_shared_mxfp6e3m2_apple9_t = nk_dots_rebased_shared_apple9_t;

/** Walks @p piece of an MXFP6 E3M2 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp6e3m2_apple9_(threadgroup nk_dots_shared_mxfp6e3m2_apple9_t &shared,
                                             nk_dots_metric_t metric,
                                             constant nk_dots_tile_arguments_metal_t &arguments,
                                             thread nk_dots_piece_metal_t const &piece,
                                             thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                             thread nk_dots_tile_position_t &position, uint thread_index,
                                             uint simdgroup, uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e3m2_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup bfloat(*stage)[side][pitch] = (threadgroup bfloat(*)[side][pitch])shared.tile.stage;
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    device uint4 const *lines[chunks_per_thread];
    device uchar const *scale_lines[chunks_per_thread];
    int line_bases[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<bfloat, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<bfloat, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
        scale_lines[index] = operand ? b_scales + (first_column + line) * arguments.b_scales_stride
                                     : a_scales + (first_row + line) * arguments.a_scales_stride;
        line_bases[index] = shared.rebase.bases[operand][line] - 12;
    }
    uint const norm_operand = thread_index / side,
               norm_vector = (norm_operand ? first_column : first_row) + thread_index % side;
    float norm = 0;
    if (metric != nk_dots_metric_dot_k && (norm_operand == 0 || arguments.upper_triangle) &&
        norm_vector < (norm_operand ? arguments.column_count : arguments.rows_end))
        norm = norm_operand
                   ? nk_dots_sumsq_lane_mxfp6e3m2_metal_(arguments.b + norm_vector * arguments.b_stride,
                                                         arguments.depth, 0,
                                                         b_scales + norm_vector * arguments.b_scales_stride, b_tensor)
                   : nk_dots_sumsq_lane_mxfp6e3m2_metal_(arguments.a + norm_vector * arguments.a_stride,
                                                         arguments.depth, 0,
                                                         a_scales + norm_vector * arguments.a_scales_stride, a_tensor);
    float unused_norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    uchar codes[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions),
        codes[index] = lines[index] ? scale_lines[index][(walk_start + line_dimensions[index]) / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index) {
            float const scale = nk_dots_relative_scale_ue8m0_metal_(codes[index], line_bases[index]);
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = vec<bfloat, 4>(
                    float4(nk_e3m2x4_to_f16x4_shifted_metal_(chunks[index][quad])) * scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions),
            codes[index] = lines[index] && next_start < arguments.depth
                               ? scale_lines[index][(next_start + line_dimensions[index]) / block_dimensions]
                               : 0;
        nk_dots_update_step_bf16_apple9_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, simdgroup,
                                         accumulators, unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_mxfp6e3m2_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup nk_dots_shared_mxfp6e3m2_apple9_t &shared,
                                    thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                    uint simdgroup, uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp6e3m2_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                            simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple9_<nk::e3m2_t>(slot, arguments, shared.tile, &shared.rebase, piece, first_row,
                                                         first_column, simdgroup, lane, accumulators);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple9_<nk::e3m2_t>(arguments, shared, first_row, first_column, simdgroup, lane, accumulators,
                                             factor);
    nk_dots_store_tile_apple9_(metric, arguments, shared.tile, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e3m2_t>(metric, arguments, shared.tile.norms[0], shared.tile.norms[1],
                                                         nk_dots_tile_apple9_k, first_row, first_column, thread_index,
                                                         lane, nk_dots_threads_apple9_k);
}

using nk_dots_shared_mxfp4_apple9_t = nk_dots_rebased_shared_apple9_t;

/** Walks @p piece of an MXFP4 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp4_apple9_(threadgroup nk_dots_shared_mxfp4_apple9_t &shared, nk_dots_metric_t metric,
                                         constant nk_dots_tile_arguments_metal_t &arguments,
                                         thread nk_dots_piece_metal_t const &piece,
                                         thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                         thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                         uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e2m1x2_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup bfloat(*stage)[side][pitch] = (threadgroup bfloat(*)[side][pitch])shared.tile.stage;
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, step, thread_index, shared.rebase);
    device uint4 const *lines[chunks_per_thread];
    device uchar const *scale_lines[chunks_per_thread];
    int line_bases[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<bfloat, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<bfloat, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
        scale_lines[index] = operand ? b_scales + (first_column + line) * arguments.b_scales_stride
                                     : a_scales + (first_row + line) * arguments.a_scales_stride;
        line_bases[index] = shared.rebase.bases[operand][line] - 14;
    }
    uint const norm_operand = thread_index / side,
               norm_vector = (norm_operand ? first_column : first_row) + thread_index % side;
    float norm = 0;
    if (metric != nk_dots_metric_dot_k && (norm_operand == 0 || arguments.upper_triangle) &&
        norm_vector < (norm_operand ? arguments.column_count : arguments.rows_end))
        norm = norm_operand
                   ? nk_dots_sumsq_lane_mxfp4_metal_(arguments.b + norm_vector * arguments.b_stride, arguments.depth, 0,
                                                     b_scales + norm_vector * arguments.b_scales_stride, b_tensor)
                   : nk_dots_sumsq_lane_mxfp4_metal_(arguments.a + norm_vector * arguments.a_stride, arguments.depth, 0,
                                                     a_scales + norm_vector * arguments.a_scales_stride, a_tensor);
    float unused_norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    uint4 chunks[chunks_per_thread];
    uchar codes[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index)
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions),
        codes[index] = lines[index] ? scale_lines[index][(walk_start + line_dimensions[index]) / block_dimensions] : 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index) {
            float const scale = nk_dots_relative_scale_ue8m0_metal_(codes[index], line_bases[index]);
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = vec<bfloat, 4>(
                    float4(nk_e2m1x4_to_f16x4_shifted_metal_(chunks[index][quad / 2] >> (quad % 2 * 16))) * scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index)
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], next_start + line_dimensions[index],
                                                       arguments.depth, chunk_dimensions),
            codes[index] = lines[index] && next_start < arguments.depth
                               ? scale_lines[index][(next_start + line_dimensions[index]) / block_dimensions]
                               : 0;
        nk_dots_update_step_bf16_apple9_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, simdgroup,
                                         accumulators, unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_mxfp4_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_mxfp4_apple9_t &shared,
                                thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                uint simdgroup, uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp4_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                        simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple9_<nk::e2m1x2_t>(slot, arguments, shared.tile, &shared.rebase, piece,
                                                           first_row, first_column, simdgroup, lane, accumulators);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_apple9_<nk::e2m1x2_t>(arguments, shared, first_row, first_column, simdgroup, lane,
                                               accumulators, factor);
    nk_dots_store_tile_apple9_(metric, arguments, shared.tile, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, nk_dots_tensor_factor_unit_metal_k);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e2m1x2_t>(metric, arguments, shared.tile.norms[0],
                                                           shared.tile.norms[1], nk_dots_tile_apple9_k, first_row,
                                                           first_column, thread_index, lane, nk_dots_threads_apple9_k);
}

/*  The NVFP4 tile is the E2M1 one with each code times its UE4M3 block scale as it stages: those
 *  halves are exact and their products exact in @c float, so the sums run the whole depth and only
 *  they round. Its norms are the scaled ones every NVFP4 tile and pack shares. */

using nk_dots_shared_nvfp4_apple9_t = nk_dots_shared_apple9_t;

/** Walks @p piece of an NVFP4 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_nvfp4_apple9_(threadgroup nk_dots_shared_nvfp4_apple9_t &shared, nk_dots_metric_t metric,
                                         constant nk_dots_tile_arguments_metal_t &arguments,
                                         thread nk_dots_piece_metal_t const &piece,
                                         thread simdgroup_matrix<float, 8, 8> (&accumulators)[4][4],
                                         thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                         uint lane) {
    constexpr uint side = nk_dots_tile_apple9_k, step = nk_dots_step_apple9_k, pitch = nk_dots_pitch_apple9_k;
    constexpr uint chunk_dimensions = nk::e2m1x2_t::chunk_values, chunks_per_line = step / chunk_dimensions;
    constexpr uint chunks_per_thread = 2 * side * chunks_per_line / nk_dots_threads_apple9_k, block_dimensions = 16;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup half(*stage)[side][pitch] = (threadgroup half(*)[side][pitch])shared.stage;
    device uint4 const *lines[chunks_per_thread];
    device uchar const *scale_lines[chunks_per_thread];
    uint line_dimensions[chunks_per_thread];
    threadgroup vec<half, 4> *stage_quads[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        uint const chunk_index = thread_index + index * nk_dots_threads_apple9_k;
        uint const operand = chunk_index / (side * chunks_per_line), line = chunk_index / chunks_per_line % side;
        line_dimensions[index] = chunk_index % chunks_per_line * chunk_dimensions;
        stage_quads[index] = (threadgroup vec<half, 4> *)&stage[operand][line][line_dimensions[index]];
        lines[index] = nk_dots_line_apple9_(arguments, first_row, first_column, operand, line);
        scale_lines[index] = operand ? b_scales + (first_column + line) * arguments.b_scales_stride
                                     : a_scales + (first_row + line) * arguments.a_scales_stride;
    }
    uint const norm_operand = thread_index / side,
               norm_vector = (norm_operand ? first_column : first_row) + thread_index % side;
    float norm = 0;
    if (metric != nk_dots_metric_dot_k && (norm_operand == 0 || arguments.upper_triangle) &&
        norm_vector < (norm_operand ? arguments.column_count : arguments.rows_end))
        norm = norm_operand
                   ? nk_dots_sumsq_lane_nvfp4_metal_(arguments.b + norm_vector * arguments.b_stride, arguments.depth, 0,
                                                     b_scales + norm_vector * arguments.b_scales_stride, b_tensor)
                   : nk_dots_sumsq_lane_nvfp4_metal_(arguments.a + norm_vector * arguments.a_stride, arguments.depth, 0,
                                                     a_scales + norm_vector * arguments.a_scales_stride, a_tensor);
    float unused_norm = 0;
    uint const walk_start = nk_dots_piece_slab_metal_(piece, piece.first_slab) * step;
    static_assert(chunk_dimensions == 2 * block_dimensions, "a chunk spans a pair of blocks");
    uint4 chunks[chunks_per_thread];
    uint scale_pairs[chunks_per_thread];
    for (uint index = 0; index != chunks_per_thread; ++index) {
        chunks[index] = nk_dots_line_chunk_apple9_(lines[index], (walk_start + line_dimensions[index]), arguments.depth,
                                                   chunk_dimensions);
        scale_pairs[index] = nk_dots_scale_pair_ue4m3_metal_(lines[index] ? scale_lines[index] : nullptr,
                                                             (walk_start + line_dimensions[index]), arguments.depth);
    }
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const next_start = nk_dots_piece_slab_metal_(piece, walked + 1) * step;
        for (uint index = 0; index != chunks_per_thread; ++index) {
            half const first_scale = half(as_type<float>(nk_ue4m3_to_f32_metal_(scale_pairs[index] & 0xFFu)));
            half const second_scale = half(as_type<float>(nk_ue4m3_to_f32_metal_(scale_pairs[index] >> 8)));
            for (uint quad = 0; quad != chunk_dimensions / 4; ++quad)
                stage_quads[index][quad] = nk::e2m1x2_t::quad(chunks[index], quad) *
                                           (quad * 4 < block_dimensions ? first_scale : second_scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next step's chunks and scales load while the simdgroups multiply this one
        for (uint index = 0; index != chunks_per_thread; ++index) {
            uint const dimension = next_start + line_dimensions[index];
            chunks[index] = nk_dots_line_chunk_apple9_(lines[index], dimension, arguments.depth, chunk_dimensions);
            scale_pairs[index] = nk_dots_scale_pair_ue4m3_metal_(lines[index] ? scale_lines[index] : nullptr, dimension,
                                                                 arguments.depth);
        }
        nk_dots_update_step_f16_apple9_(nk_dots_metric_dot_k, arguments, shared, thread_index, simdgroup, accumulators,
                                        unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_apple9_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_nvfp4_apple9_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                threadgroup nk_dots_shared_nvfp4_apple9_t &shared,
                                thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                uint simdgroup, uint lane) {
    simdgroup_matrix<float, 8, 8> accumulators[4][4];
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            accumulators[row_step][column_step] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_nvfp4_apple9_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                        simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    float norm = as_type<float>(thread_index < nk_dots_tile_apple9_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_apple9_<nk::e2m1x2_t>(slot, arguments, shared, nullptr, piece, first_row,
                                                           first_column, simdgroup, lane, accumulators);
        return;
    }
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_store_tile_apple9_(metric, arguments, shared, first_row, first_column, thread_index, simdgroup, lane,
                               accumulators, norm, factor);
}

#pragma region Kernels

nk_define_dots_tile_metal_(dot, f16, apple9, nk_dots_tile_f16_apple9_)
nk_define_dots_tile_metal_(dot, bf16, apple9, nk_dots_tile_bf16_apple9_)
nk_define_dots_tile_metal_(dot, e4m3, apple9, nk_dots_tile_e4m3_apple9_)
nk_define_dots_tile_metal_(dot, e5m2, apple9, nk_dots_tile_e5m2_apple9_)
nk_define_dots_tile_metal_(dot, e3m2, apple9, nk_dots_tile_e3m2_apple9_)
nk_define_dots_tile_metal_(dot, e2m3, apple9, nk_dots_tile_e2m3_apple9_)
nk_define_dots_tile_metal_(dot, e2m1, apple9, nk_dots_tile_e2m1_apple9_)
nk_define_dots_tile_metal_(dot, mxfp8e4m3, apple9, nk_dots_tile_mxfp8e4m3_apple9_)
nk_define_dots_tile_metal_(dot, mxfp8e5m2, apple9, nk_dots_tile_mxfp8e5m2_apple9_)
nk_define_dots_tile_metal_(dot, mxfp6e2m3, apple9, nk_dots_tile_mxfp6e2m3_apple9_)
nk_define_dots_tile_metal_(dot, mxfp6e3m2, apple9, nk_dots_tile_mxfp6e3m2_apple9_)
nk_define_dots_tile_metal_(dot, mxfp4, apple9, nk_dots_tile_mxfp4_apple9_)
nk_define_dots_tile_metal_(dot, nvfp4, apple9, nk_dots_tile_nvfp4_apple9_)

#pragma endregion Kernels
