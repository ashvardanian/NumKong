/**
 *  @file include/numkong/shapes/apple10.metal
 *  @author Ash Vardanian
 *  @date October 24, 2026
 *  @brief Chamfer, Hausdorff and superposed RMSD of F16 clouds for Apple GPUs of Metal family 10,
 *      on the Neural Accelerators.
 *
 *  @sa include/numkong/shapes/apple10.h, which embeds this source after `metal.metal`
 *  @sa include/numkong/shapes/blackwell.cuh, the CUDA sibling
 *
 *  Superposed RMSD multiplies frames as one product, C = A × Bᵀ, over their points. A holds the
 *  x, y and z rows of 21 row frames as rows 0-20, 21-41 and 42-62, and B those of 21 column
 *  frames, so each pair's 3 × 3 cross-covariance lands in one 3 × 3 lattice of C. @c matmul2d
 *  sums it in F32 over 64-point slabs staged in threadgroup memory, and every thread solves
 *  Theobald's quaternion polynomial for its pairs, folding into Ga + Gb − 2λ the way the CPU
 *  capabilities fold it.
 *
 *  Chamfer and Hausdorff fold the norms into the depth, so the products are squared distances,
 *  [a, ‖a‖²_high, ‖a‖²_low, 1, 1] · [−2b, 1, 1, ‖b‖²_high, ‖b‖²_low] over 7 of 16 depth values.
 *  One product compares 64 outer points with 64 inner points under one flip, and the flips take
 *  turns, as all 8 copies of the inner points would not fit beside the products in threadgroup
 *  memory. The expansion only searches: two threads share each outer point, each keeping per flip
 *  the least expanded value of its half, the group of 8 inner points holding it and the least of
 *  all other groups, and the pair recomputes that group in the difference form of the CPU
 *  capabilities, rescanning every inner point when another group comes within the expansion's
 *  rounding. The reverse direction runs as its own pass with the clouds swapped, and both clouds
 *  scale by the one power of two that keeps their norms within the range of F16.
 */
#include <metal_tensor> // `tensor`

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> // `mpp::tensor_ops`

using namespace mpp::tensor_ops;

/** Outer points and inner points one Chamfer product compares, and the depth they fill. */
constant uint nk_shapes_points_apple10_k = 64;
constant uint nk_shapes_depth_apple10_k = 16;

/** Inner points of one group, the unit the expansion's search narrows the nearest point to. */
constant uint nk_shapes_group_points_apple10_k = 8;

/** Frames per side of an RMSD tile, whose three axes fill 63 of the 64 operand rows. */
constant uint nk_rmsds_frames_apple10_k = 21;

/** Points of one RMSD slab, the depth of one product. */
constant uint nk_rmsds_slab_points_apple10_k = 64;

#pragma region RMSD

/** One threadgroup's tile of 21 row and 21 column frames: every slab of their points staged as
 *  operand rows, each frame's axes in rows f, 21 + f and 42 + f, multiplied and accumulated, then
 *  each pair folded from its 3 × 3 lattice of the product. A pair with a frame of other points than
 *  the tile's first row frame scores NaN. */
kernel void nk_rmsds_packed_f16_apple10_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint side = nk_shapes_points_apple10_k, frames = nk_rmsds_frames_apple10_k, threads = 128;
    constexpr uint chunks_per_side = side * 8, thread_chunks = chunks_per_side / threads;
    // The two operands' slabs, then the product over them once the last slab is multiplied
    threadgroup float scratch[side * side];
    threadgroup float chunk_norms[2][chunks_per_side];
    threadgroup float norms[2][frames];
    threadgroup ulong packs[2][frames];
    threadgroup half(*stages)[side][side] = (threadgroup half(*)[side][side])scratch;
    threadgroup float (*products)[side] = (threadgroup float (*)[side])scratch;

    ulong const column_tiles = nk::divide_round_up(arguments.columns, ulong(frames));
    ulong const tile = ulong(group.y) * groups.x + group.x;
    if (tile >= nk::divide_round_up(arguments.rows, ulong(frames)) * column_tiles) return;
    ulong const row_begin = tile / column_tiles * frames, column_begin = tile % column_tiles * frames;
    uint const points = nk_shapes_packed_header_f16_metal_(
                            nk_shapes_pack_metal_(a_table, row_begin, nk_shapes_rows_metal_k, arguments))
                            ->points;
    uint const axis_stride = nk::round_up_to_multiple(points * 2, nk_shapes_alignment_metal_k) / 2;
    uint const header_bytes = nk::round_up_to_multiple((uint)sizeof(nk_shapes_packed_header_f32_metal_t),
                                                       nk_shapes_alignment_metal_k);
    if (thread_index < 2 * frames) {
        uint const operand = thread_index / frames, frame = thread_index % frames;
        ulong const index = (operand ? column_begin : row_begin) + frame;
        bool const inside = index < (operand ? arguments.columns : arguments.rows);
        device uchar const *pack = inside ? nk_shapes_pack_metal_(operand ? b_table : a_table, index,
                                                                  nk_shapes_side_metal_t(operand), arguments)
                                          : nullptr;
        // A frame of other points stages as zeros, and its pairs score NaN
        packs[operand][frame] = pack && nk_shapes_packed_header_f16_metal_(pack)->points == points ? ulong(pack) : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto descriptor = matmul2d_descriptor(side, side, side, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> multiply;
    using stage_t = tensor<threadgroup half, extents<int32_t, side, side>, tensor_inline>;
    stage_t a_tile(&stages[0][0][0], extents<int32_t, side, side>()),
        b_tile(&stages[1][0][0], extents<int32_t, side, side>());
    auto product = multiply.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
    for (uint16_t index = 0; index < product.get_capacity(); ++index)
        if (product.is_valid_element(index)) product[index] = 0;

    // Each thread stages the same chunks of every slab, so its partial squares sum one row's chunk
    float partials[2][thread_chunks] = {};
    for (uint slab = 0; slab * nk_rmsds_slab_points_apple10_k < points; ++slab) {
        for (uint operand = 0; operand != 2; ++operand)
            for (uint slot = 0; slot != thread_chunks; ++slot) {
                uint const chunk_index = thread_index + slot * threads, row = chunk_index / 8, chunk = chunk_index % 8;
                uint const axis = row / frames, frame = row % frames;
                ulong const pack = axis < 3 ? packs[operand][frame] : 0;
                device half const *values = (device half const *)(reinterpret_cast<device uchar const *>(pack) +
                                                                  header_bytes) +
                                            axis * axis_stride;
                for (uint element = 0; element != 8; ++element) {
                    uint const point = slab * nk_rmsds_slab_points_apple10_k + chunk * 8 + element;
                    half const value = pack && point < points ? values[point] : half(0);
                    stages[operand][row][chunk * 8 + element] = value;
                    partials[operand][slot] += float(value) * float(value);
                }
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a_tile, b_tile, product);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, extents<int32_t, side, side>, tensor_inline> products_tile(
        &products[0][0], extents<int32_t, side, side>());
    product.store(products_tile);
    for (uint operand = 0; operand != 2; ++operand)
        for (uint slot = 0; slot != thread_chunks; ++slot)
            chunk_norms[operand][thread_index + slot * threads] = partials[operand][slot];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every frame's squared norm sums its 3 rows of 8 chunk columns in one order
    if (thread_index < 2 * frames) {
        uint const operand = thread_index / frames, frame = thread_index % frames;
        float norm = 0;
        for (uint axis = 0; axis != 3; ++axis)
            for (uint chunk = 0; chunk != 8; ++chunk) norm += chunk_norms[operand][(axis * frames + frame) * 8 + chunk];
        norms[operand][frame] = norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pair = thread_index; pair < frames * frames; pair += threads) {
        uint const row = pair / frames, column = pair % frames;
        if (row_begin + row >= arguments.rows || column_begin + column >= arguments.columns) continue;
        device float *results_row = (device float *)(results + (row_begin + row) * arguments.results_stride);
        if (!packs[0][row] || !packs[1][column]) {
            results_row[column_begin + column] = NAN;
            continue;
        }
        device uchar const *row_pack = reinterpret_cast<device uchar const *>(packs[0][row]);
        device uchar const *column_pack = reinterpret_cast<device uchar const *>(packs[1][column]);
        // Both frames fold on the larger unit, and a non-finite coordinate propagates as NaN
        float const row_unit = nk_shapes_unit_f16_metal_(row_pack);
        float const column_unit = nk_shapes_unit_f16_metal_(column_pack);
        float const unit = fmax(row_unit, column_unit), row_factor = row_unit / unit;
        float const column_factor = column_unit / unit;
        float cross_covariance[9];
        for (uint row_axis = 0; row_axis != 3; ++row_axis)
            for (uint column_axis = 0; column_axis != 3; ++column_axis)
                cross_covariance[row_axis * 3 + column_axis] =
                    products[row_axis * frames + row][column_axis * frames + column] * row_factor * column_factor;
        float const residual = nk_rmsds_folded_f32_metal_(
            cross_covariance,
            norms[0][row] * row_factor * row_factor + norms[1][column] * column_factor * column_factor);
        results_row[column_begin + column] = !nk_shapes_packs_finite_f16_metal_(row_pack, column_pack) ? NAN
                                             : points ? unit * precise::sqrt(precise::divide(residual, float(points)))
                                                      : 0.0f;
    }
}

#pragma endregion RMSD

#pragma region Chamfer and Hausdorff

/** The power of two both clouds of a pair divide by, so that every squared norm stays below 2¹⁴ and
 *  every doubled coordinate below 2⁸ in F16: 2^−k for k = max(0, ⌊log₂ r⌋ − 6). */
inline float nk_shapes_scale_apple10_(float largest_radius) {
    int const exponent = int((as_type<uint>(largest_radius) >> 23) & 0xFF) - 127 - 6;
    return exponent > 0 ? as_type<float>(uint(127 - exponent) << 23) : 1.0f;
}

/** The largest radius either direction of a pair stages, on the inner cloud's unit: both clouds'
 *  largest radii in input units over the smaller unit, or the larger radius for in-range clouds. */
inline float nk_shapes_reach_apple10_(device uchar const *row_packed, device uchar const *column_packed) {
    float const row_unit = nk_shapes_unit_f16_metal_(row_packed);
    float const column_unit = nk_shapes_unit_f16_metal_(column_packed);
    float const row_radius = nk_shapes_packed_header_f16_metal_(row_packed)->max_radius * row_unit;
    float const column_radius = nk_shapes_packed_header_f16_metal_(column_packed)->max_radius * column_unit;
    return fmax(row_radius, column_radius) / fmin(row_unit, column_unit);
}

/** One packed point scaled by @p scale and rounded into F16, with its squared norm summed in F32
 *  from the rounded coordinates and split into two F16 halves, or zeros past the cloud. */
inline void nk_shapes_point_f16_apple10_(device half const *axes, uint axis_stride, uint point, uint count, float scale,
                                         thread half *coordinates, thread float &norm, thread half &norm_high,
                                         thread half &norm_low) {
#pragma clang fp contract(off) reassociate(off)
    norm = 0;
    for (uint axis = 0; axis != 3; ++axis) {
        coordinates[axis] = point < count ? half(float(axes[axis * axis_stride + point]) * scale) : half(0);
        norm += float(coordinates[axis]) * float(coordinates[axis]);
    }
    norm_high = half(norm), norm_low = half(norm - float(norm_high));
}

/** Stages one inner point under @p flip as the operand row [∓2b, 1, 1, ‖b‖²_high, ‖b‖²_low]. */
inline void nk_shapes_stage_inner_f16_apple10_(thread half const *coordinates, half norm_high, half norm_low, uint flip,
                                               threadgroup half *stage_row) {
    // A flip negates an inner axis, and doubling a half is exact
    half const column_values[nk_shapes_depth_apple10_k] = {
        (flip & 1) ? half(2) * coordinates[0] : half(-2) * coordinates[0],
        (flip & 2) ? half(2) * coordinates[1] : half(-2) * coordinates[1],
        (flip & 4) ? half(2) * coordinates[2] : half(-2) * coordinates[2],
        1,
        1,
        norm_high,
        norm_low};
    for (uint value = 0; value != nk_shapes_depth_apple10_k; ++value) stage_row[value] = column_values[value];
}

/** Keeps, over one product's half row of @p valid columns, the least clamped expanded value, the
 *  group of 8 inner points holding it and the least of all other groups. */
inline void nk_shapes_nearest_groups_f16_apple10_(threadgroup float const *product_row, uint half_index, uint valid,
                                                  uint inner_first, thread float &least, thread float &others,
                                                  thread uint &group) {
    constexpr uint side = nk_shapes_points_apple10_k, group_points = nk_shapes_group_points_apple10_k;
    for (uint local = 0; local != side / 2 / group_points; ++local) {
        uint const first_column = half_index * (side / 2) + local * group_points;
        float group_least = INFINITY;
        for (uint point = 0; point != group_points; ++point)
            if (first_column + point < valid)
                group_least = fmin(fmax(product_row[first_column + point], 0.0f), group_least);
        bool const below = group_least < least;
        others = fmin(below ? least : group_least, others);
        group = below ? (inner_first + first_column) / group_points : group;
        least = below ? group_least : least;
    }
}

/** Each flip's nearest distance from the outer point @p outer_first plus this thread's row, for the
 *  flips of @p live_flips this thread finishes, and 0 for the others and past the cloud. The
 *  products only search; the pair of threads sharing the point recomputes the nearest group in the
 *  difference form of the CPU capabilities, rescanning every inner point when another group comes
 *  within the expansion's rounding. Every thread of the threadgroup calls it. */
inline void nk_shapes_nearest_distances_f16_apple10_(device uchar const *outer_packed, device uchar const *inner_packed,
                                                     float scale, uint outer_first, uint live_flips, uint thread_index,
                                                     threadgroup half (*outer_stage)[nk_shapes_depth_apple10_k],
                                                     threadgroup half (*inner_stage)[nk_shapes_depth_apple10_k],
                                                     threadgroup float (*products)[nk_shapes_points_apple10_k],
                                                     thread float *distances) {
#pragma clang fp contract(off) reassociate(off)
    constexpr uint side = nk_shapes_points_apple10_k, depth = nk_shapes_depth_apple10_k;
    constexpr uint group_points = nk_shapes_group_points_apple10_k;
    uint const outer_count = nk_shapes_packed_header_f16_metal_(outer_packed)->points;
    uint const inner_count = nk_shapes_packed_header_f16_metal_(inner_packed)->points;
    uint outer_stride, inner_stride;
    device half const *outer_axes = nk_shapes_packed_axes_f16_metal_(outer_packed, outer_stride);
    device half const *inner_axes = nk_shapes_packed_axes_f16_metal_(inner_packed, inner_stride);
    float const inner_reach = nk_shapes_packed_header_f16_metal_(inner_packed)->max_radius * scale;
    // The pass runs on the inner cloud's unit, with the outer points moved onto it
    float const inner_unit = nk_shapes_unit_f16_metal_(inner_packed);
    float const outer_factor = nk_shapes_unit_f16_metal_(outer_packed) / inner_unit;
    // Two threads share each outer row, the first scanning columns 0-31, the second 32-63
    uint const row = thread_index / 2, half_index = thread_index % 2;

    constexpr auto descriptor = matmul2d_descriptor(side, side, depth, /*transpose_left=*/false,
                                                    /*transpose_right=*/true, /*relaxed_precision=*/false);
    matmul2d<descriptor, execution_simdgroups<4>> multiply;
    using stage_t = tensor<threadgroup half, extents<int32_t, depth, side>, tensor_inline>;
    stage_t outer_tile(&outer_stage[0][0], extents<int32_t, depth, side>()),
        inner_tile(&inner_stage[0][0], extents<int32_t, depth, side>());
    tensor<threadgroup float, extents<int32_t, side, side>, tensor_inline> products_tile(
        &products[0][0], extents<int32_t, side, side>());
    auto product =
        multiply.template get_destination_cooperative_tensor<decltype(outer_tile), decltype(inner_tile), float>();

    for (uint flip = 0; flip != 8; ++flip) distances[flip] = 0;
    half coordinates[3], norm_high, norm_low;
    float norm;
    if (thread_index < side) {
        nk_shapes_point_f16_apple10_(outer_axes, outer_stride, outer_first + thread_index, outer_count,
                                     scale * outer_factor, coordinates, norm, norm_high, norm_low);
        half const row_values[depth] = {coordinates[0], coordinates[1], coordinates[2], norm_high, norm_low, 1, 1};
        for (uint value = 0; value != depth; ++value) outer_stage[thread_index][value] = row_values[value];
    }
    // Each thread's tolerance follows the norm of the row it scans, not the one it staged
    nk_shapes_point_f16_apple10_(outer_axes, outer_stride, outer_first + row, outer_count, scale * outer_factor,
                                 coordinates, norm, norm_high, norm_low);
    // Rounding of the 7-term expansion and the split norms, with room for the accelerators
    float const tolerance = 0x1p-19f * (norm + inner_reach * inner_reach);
    float least[8], others[8];
    uint groups[8];
    for (uint flip = 0; flip != 8; ++flip) least[flip] = INFINITY, others[flip] = INFINITY, groups[flip] = 0;

    for (uint inner_first = 0; inner_first < inner_count; inner_first += side) {
        half inner_coordinates[3], inner_high, inner_low;
        float inner_norm;
        if (thread_index < side)
            nk_shapes_point_f16_apple10_(inner_axes, inner_stride, inner_first + thread_index, inner_count, scale,
                                         inner_coordinates, inner_norm, inner_high, inner_low);
        uint const valid = min(inner_count - inner_first, side);
        for (uint flips = live_flips; flips; flips &= flips - 1) {
            uint const flip = ctz(flips);
            if (thread_index < side)
                nk_shapes_stage_inner_f16_apple10_(inner_coordinates, inner_high, inner_low, flip,
                                                   inner_stage[thread_index]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            multiply.run(outer_tile, inner_tile, product);
            product.store(products_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            nk_shapes_nearest_groups_f16_apple10_(products[row], half_index, valid, inner_first, least[flip],
                                                  others[flip], groups[flip]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // The two halves of a row meet: the losing half's least becomes one of the other groups
    for (uint flip = 0; flip != 8; ++flip) {
        float const partner_least = simd_shuffle_xor(least[flip], 1);
        float const partner_others = simd_shuffle_xor(others[flip], 1);
        uint const partner_group = simd_shuffle_xor(groups[flip], 1);
        bool const kept = least[flip] < partner_least || (least[flip] == partner_least && half_index == 0);
        others[flip] = fmin(fmin(others[flip], partner_others), kept ? partner_least : least[flip]);
        groups[flip] = kept ? groups[flip] : partner_group;
        least[flip] = kept ? least[flip] : partner_least;
    }
    uint const point = outer_first + row;
    if (point < outer_count) {
        float const outer_x = outer_axes[point] * outer_factor;
        float const outer_y = outer_axes[outer_stride + point] * outer_factor;
        float const outer_z = outer_axes[2 * outer_stride + point] * outer_factor;
        // Each half finishes four flips
        for (uint flips = live_flips & (0xFu << (half_index * 4)); flips; flips &= flips - 1) {
            uint const flip = ctz(flips);
            bool const rescan = others[flip] <= least[flip] + 2 * tolerance;
            uint const begin = rescan ? 0 : groups[flip] * group_points;
            uint const end = rescan ? inner_count : min(begin + group_points, inner_count);
            distances[flip] = precise::sqrt(nk_shapes_nearest_square_f16_metal_(outer_x, outer_y, outer_z, inner_axes,
                                                                                inner_stride, begin, end, flip)) *
                              inner_unit;
        }
    }
}

/** Adds each flip's mean nearest distance of one direction to @p means over the threadgroup, in
 *  every thread. Each slab of outer points ends in sums read from threadgroup memory, so all
 *  threads agree when a flip's mean passes @p limit : it leaves @p live_flips at a lower bound, and
 *  all stop once none is live. */
inline void nk_chamfer_direction_f16_apple10_(device uchar const *outer_packed, device uchar const *inner_packed,
                                              float scale, float limit, uint thread_index, uint simdgroup, uint lane,
                                              threadgroup half (*outer_stage)[nk_shapes_depth_apple10_k],
                                              threadgroup half (*inner_stage)[nk_shapes_depth_apple10_k],
                                              threadgroup float (*products)[nk_shapes_points_apple10_k],
                                              threadgroup float (*partials)[8], thread uint &live_flips,
                                              thread float *means) {
#pragma clang fp contract(off) reassociate(off)
    uint const outer_count = nk_shapes_packed_header_f16_metal_(outer_packed)->points;
    float const count = float(outer_count);
    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint outer_first = 0; outer_first < outer_count && live_flips; outer_first += nk_shapes_points_apple10_k) {
        float distances[8];
        nk_shapes_nearest_distances_f16_apple10_(outer_packed, inner_packed, scale, outer_first, live_flips,
                                                 thread_index, outer_stage, inner_stage, products, distances);
        for (uint flip = 0; flip != 8; ++flip) {
            float const simdgroup_sum = simd_sum(distances[flip]);
            if (lane == 0) partials[simdgroup][flip] = simdgroup_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint flip = 0; flip != 8; ++flip) {
            sums[flip] += ((partials[0][flip] + partials[1][flip]) + partials[2][flip]) + partials[3][flip];
            // Rounded as the result is, so a flip ending within the limit never leaves
            live_flips &= ~(uint((means[flip] + precise::divide(sums[flip], count)) / 2 > limit) << flip);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint flip = 0; flip != 8; ++flip) means[flip] += precise::divide(sums[flip], count);
}

/** Raises each flip's @p maxima to the largest nearest distance of one direction over the
 *  threadgroup, in every thread. Each slab of outer points ends in maxima read from threadgroup
 *  memory, so all threads agree when a flip's maximum passes @p limit : it leaves @p live_flips at
 *  a lower bound, and all stop once none is live. */
inline void nk_hausdorff_direction_f16_apple10_(device uchar const *outer_packed, device uchar const *inner_packed,
                                                float scale, float limit, uint thread_index, uint simdgroup, uint lane,
                                                threadgroup half (*outer_stage)[nk_shapes_depth_apple10_k],
                                                threadgroup half (*inner_stage)[nk_shapes_depth_apple10_k],
                                                threadgroup float (*products)[nk_shapes_points_apple10_k],
                                                threadgroup float (*partials)[8], thread uint &live_flips,
                                                thread float *maxima) {
#pragma clang fp contract(off) reassociate(off)
    uint const outer_count = nk_shapes_packed_header_f16_metal_(outer_packed)->points;
    for (uint outer_first = 0; outer_first < outer_count && live_flips; outer_first += nk_shapes_points_apple10_k) {
        float distances[8];
        nk_shapes_nearest_distances_f16_apple10_(outer_packed, inner_packed, scale, outer_first, live_flips,
                                                 thread_index, outer_stage, inner_stage, products, distances);
        for (uint flip = 0; flip != 8; ++flip) {
            float const simdgroup_maximum = simd_max(distances[flip]);
            if (lane == 0) partials[simdgroup][flip] = simdgroup_maximum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint flip = 0; flip != 8; ++flip) {
            maxima[flip] = fmax(fmax(maxima[flip], fmax(partials[0][flip], partials[1][flip])),
                                fmax(partials[2][flip], partials[3][flip]));
            live_flips &= ~(uint(maxima[flip] > limit) << flip);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void nk_chamfers_packed_f16_apple10_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off) reassociate(off)
    threadgroup half outer_stage[nk_shapes_points_apple10_k][nk_shapes_depth_apple10_k];
    threadgroup half inner_stage[nk_shapes_points_apple10_k][nk_shapes_depth_apple10_k];
    threadgroup float products[nk_shapes_points_apple10_k][nk_shapes_points_apple10_k];
    threadgroup float partials[4][8];
    ulong const pair = ulong(group.y) * groups.x + group.x;
    if (pair >= arguments.rows * arguments.columns) return;
    ulong const row = pair / arguments.columns, column = pair % arguments.columns;
    device uchar const *row_packed = nk_shapes_pack_metal_(a_table, row, nk_shapes_rows_metal_k, arguments);
    device uchar const *column_packed = nk_shapes_pack_metal_(b_table, column, nk_shapes_columns_metal_k, arguments);
    device nk_shapes_packed_header_f32_metal_t const *row_header = nk_shapes_packed_header_f16_metal_(row_packed);
    device nk_shapes_packed_header_f32_metal_t const *column_header = nk_shapes_packed_header_f16_metal_(column_packed);
    uint const rows = row_header->points, columns = column_header->points;
    bool const finite = nk_shapes_packs_finite_f16_metal_(row_packed, column_packed);
    float flip_distances[8];
    if (!finite || !rows || !columns)
        for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = !finite ? NAN : rows == columns ? 0 : INFINITY;
    else {
        float const scale = nk_shapes_scale_apple10_(nk_shapes_reach_apple10_(row_packed, column_packed));
        float means[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint live_flips = 0xFF; // Flips that may still end within the limit, alike on every thread
        nk_chamfer_direction_f16_apple10_(row_packed, column_packed, scale, arguments.limit, thread_index, simdgroup,
                                          lane, outer_stage, inner_stage, products, partials, live_flips, means);
        nk_chamfer_direction_f16_apple10_(column_packed, row_packed, scale, arguments.limit, thread_index, simdgroup,
                                          lane, outer_stage, inner_stage, products, partials, live_flips, means);
        for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = means[flip] / 2;
    }
    if (thread_index == 0)
        nk_shapes_write_best_flip_metal_(results, rotations, arguments, row, column, row_packed, column_packed,
                                         flip_distances);
}

kernel void nk_hausdorffs_packed_f16_apple10_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off) reassociate(off)
    threadgroup half outer_stage[nk_shapes_points_apple10_k][nk_shapes_depth_apple10_k];
    threadgroup half inner_stage[nk_shapes_points_apple10_k][nk_shapes_depth_apple10_k];
    threadgroup float products[nk_shapes_points_apple10_k][nk_shapes_points_apple10_k];
    threadgroup float partials[4][8];
    ulong const pair = ulong(group.y) * groups.x + group.x;
    if (pair >= arguments.rows * arguments.columns) return;
    ulong const row = pair / arguments.columns, column = pair % arguments.columns;
    device uchar const *row_packed = nk_shapes_pack_metal_(a_table, row, nk_shapes_rows_metal_k, arguments);
    device uchar const *column_packed = nk_shapes_pack_metal_(b_table, column, nk_shapes_columns_metal_k, arguments);
    device nk_shapes_packed_header_f32_metal_t const *row_header = nk_shapes_packed_header_f16_metal_(row_packed);
    device nk_shapes_packed_header_f32_metal_t const *column_header = nk_shapes_packed_header_f16_metal_(column_packed);
    uint const rows = row_header->points, columns = column_header->points;
    float const gap = nk_hausdorff_bound_packed_f16_metal_(row_packed, column_packed);
    bool const finite = nk_shapes_packs_finite_f16_metal_(row_packed, column_packed);
    float flip_distances[8];
    if (!finite || !rows || !columns)
        for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = !finite ? NAN : rows == columns ? 0 : INFINITY;
    else if (gap > arguments.limit)
        for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = gap;
    else {
        float const scale = nk_shapes_scale_apple10_(nk_shapes_reach_apple10_(row_packed, column_packed));
        float maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint live_flips = 0xFF; // Flips that may still end within the limit, alike on every thread
        nk_hausdorff_direction_f16_apple10_(row_packed, column_packed, scale, arguments.limit, thread_index, simdgroup,
                                            lane, outer_stage, inner_stage, products, partials, live_flips, maxima);
        nk_hausdorff_direction_f16_apple10_(column_packed, row_packed, scale, arguments.limit, thread_index, simdgroup,
                                            lane, outer_stage, inner_stage, products, partials, live_flips, maxima);
        for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = maxima[flip];
    }
    if (thread_index == 0)
        nk_shapes_write_best_flip_metal_(results, rotations, arguments, row, column, row_packed, column_packed,
                                         flip_distances);
}

#pragma endregion Chamfer and Hausdorff
