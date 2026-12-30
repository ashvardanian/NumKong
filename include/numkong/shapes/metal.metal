/**
 *  @file include/numkong/shapes/metal.metal
 *  @author Ash Vardanian
 *  @date October 24, 2026
 *  @brief Chamfer, Hausdorff, superposed RMSD and exact transport of F16 point clouds, on the SIMT
 *      cores that every Apple GPU has.
 *
 *  @sa include/numkong/shapes/metal.h, which embeds and launches this source
 *  @sa include/numkong/shapes/cuda.cuh, the CUDA sibling
 *
 *  A pack is read where it lies: its header, then the x, y and z arrays of @c half, each on a
 *  64-byte boundary. A simdgroup scores one pair, its lanes splitting each cloud's points, and
 *  every square is formed in the serial order with contraction off, so each nearest square equals
 *  the serial one; only the sums over points run in another order.
 *
 *  The simdgroup bodies take packs by device address, so a kernel compiled with this source ahead
 *  of its own, like a graph walk scoring one query against many candidates, scores pairs as the
 *  many-to-many kernels do. Those kernels find each pack through the head its device block opens
 *  with, the byte offset of every cloud's pack from the block, from the first entry and the step
 *  the launch record holds for each side.
 *
 *  Transport runs the serial network simplex on one simdgroup per flip, whose first lane re-hangs
 *  each pivot's cycle while all its lanes price arcs and move the pivot's subtree through the
 *  tree's preorder, and the simdgroups of a pair's threadgroup meet to keep the least. Each
 *  simdgroup keeps its potentials in 64-bit fixed point in its slot of the caller's workspace.
 */

/** Byte boundary of a pack's points and of each of its axes, as @c nk_shapes_alignment_k. */
constant uint nk_shapes_alignment_metal_k = 64;

/** The opening of every pack of @c f16 points, laid out as @c nk_shapes_packed_header_f32_t. */
struct nk_shapes_packed_header_f32_metal_t {
    uint points;
    float centroid[3];
    float frame[4];
    float scale;
    float spreads[3];
    float max_radius;
    float quarter_scale;
};

/** The side of a many-to-many launch a pack lies on. */
enum nk_shapes_side_metal_t { nk_shapes_rows_metal_k, nk_shapes_columns_metal_k };

/** The launch record of the many-to-many kernels, laid out as the launchers' record of the same
 *  name: the rows and columns it scores, the head entries of its first row and column clouds, and
 *  the most points the transport kinds take on each side. */
struct nk_shapes_arguments_metal_t {
    ulong rows, columns, results_stride;
    uint rotations;
    float limit;
    ulong pair_begin, pair_end, slot_bytes, head_bytes;
    ulong a_begin, b_begin;
    ulong row_points, column_points;
};

/** The pack of cloud @p index of the launch's @p side , in the device block @p packs that opens
 *  with their byte offsets. */
inline device uchar const *nk_shapes_pack_metal_(device ulong const *packs, ulong index, nk_shapes_side_metal_t side,
                                                 constant nk_shapes_arguments_metal_t &arguments) {
    bool const column = side == nk_shapes_columns_metal_k;
    ulong const entry = (column ? arguments.b_begin : arguments.a_begin) + index;
    return reinterpret_cast<device uchar const *>(packs) + packs[entry];
}

#pragma region Packs

/** The header of a pack of F16 points. */
inline device nk_shapes_packed_header_f32_metal_t const *nk_shapes_packed_header_f16_metal_(
    device uchar const *packed) {
    return (device nk_shapes_packed_header_f32_metal_t const *)packed;
}

/** The x array of a pack of F16 points, with the elements from each axis to the next. */
inline device half const *nk_shapes_packed_axes_f16_metal_(device uchar const *packed, thread uint &axis_stride) {
    uint const points = nk_shapes_packed_header_f16_metal_(packed)->points;
    axis_stride = nk::round_up_to_multiple(points * 2, nk_shapes_alignment_metal_k) / 2;
    return (device half const *)(packed + nk::round_up_to_multiple((uint)sizeof(nk_shapes_packed_header_f32_metal_t),
                                                                   nk_shapes_alignment_metal_k));
}

/** The row-major rotation of the unit quaternion (x, y, z, w), as
 *  @c nk_quaternion_to_mat3x3_f32_serial_ forms it. */
inline void nk_quaternion_to_mat3x3_f32_metal_(device float const *quaternion, thread float *matrix) {
#pragma clang fp contract(off) reassociate(off)
    float const w = quaternion[3], x = quaternion[0], y = quaternion[1], z = quaternion[2];
    float const xx = x * x, yy = y * y, zz = z * z, xz = x * z, xy = x * y, yz = y * z;
    float const wx = w * x, wy = w * y, wz = w * z;
    matrix[0] = 1 - 2 * (yy + zz), matrix[1] = 2 * (xy - wz), matrix[2] = 2 * (xz + wy);
    matrix[3] = 2 * (xy + wz), matrix[4] = 1 - 2 * (xx + zz), matrix[5] = 2 * (yz - wx);
    matrix[6] = 2 * (xz - wy), matrix[7] = 2 * (yz + wx), matrix[8] = 1 - 2 * (xx + yy);
}

/** Whether two packs hold only finite points, as @c nk_shapes_packs_finite_f32_serial_ tells from
 *  their largest radii. */
inline bool nk_shapes_packs_finite_f16_metal_(device uchar const *a_packed, device uchar const *b_packed) {
    uint const a_bits = as_type<uint>(nk_shapes_packed_header_f16_metal_(a_packed)->max_radius);
    uint const b_bits = as_type<uint>(nk_shapes_packed_header_f16_metal_(b_packed)->max_radius);
    return (a_bits & 0x7F800000u) != 0x7F800000u && (b_bits & 0x7F800000u) != 0x7F800000u;
}

/** The unit of a pack's points, which its distances multiply them by, as
 *  @c nk_shapes_unit_f32_serial_ reads it from the pack's scale. */
inline float nk_shapes_unit_f16_metal_(device uchar const *packed) {
    float const scale = nk_shapes_packed_header_f16_metal_(packed)->scale;
    uint const bits = as_type<uint>(scale);
    return bits > 0x3F800000u && bits < 0x7F800000u && !(bits & 0x007FFFFFu) ? scale : 1;
}

/** The first of the 8 flips holding the least distance, as @c nk_shapes_best_flip_f32_serial_
 *  picks. */
inline uint nk_shapes_best_flip_metal_(thread float const *flip_distances) {
    uint best_flip = 0;
    for (uint flip = 1; flip != 8; ++flip)
        if (flip_distances[flip] < flip_distances[best_flip]) best_flip = flip;
    return best_flip;
}

/** Writes the best of the 8 flip distances and, when the launch asks, its rotation 𝑄ₐᵀ × S × 𝑄ᵦ,
 *  or the identity for an empty cloud, as @c nk_shapes_best_flip_f32_serial_ does. */
inline void nk_shapes_write_best_flip_metal_(device uchar *results, device float *rotations,
                                             constant nk_shapes_arguments_metal_t &arguments, ulong row, ulong column,
                                             device uchar const *row_packed, device uchar const *column_packed,
                                             thread float const *flip_distances) {
#pragma clang fp contract(off) reassociate(off)
    uint const best_flip = nk_shapes_best_flip_metal_(flip_distances);
    // A non-finite coordinate propagates as NaN, whatever its passes found
    bool const finite = nk_shapes_packs_finite_f16_metal_(row_packed, column_packed);
    device float *results_row = (device float *)(results + row * arguments.results_stride);
    results_row[column] = finite ? flip_distances[best_flip] : NAN;
    if (!arguments.rotations) return;
    bool const clouds = nk_shapes_packed_header_f16_metal_(row_packed)->points &&
                        nk_shapes_packed_header_f16_metal_(column_packed)->points;
    device float *rotation = rotations + (row * arguments.columns + column) * 9;
    float row_axes[9], column_axes[9], inner_column[9];
    nk_quaternion_to_mat3x3_f32_metal_(nk_shapes_packed_header_f16_metal_(row_packed)->frame, row_axes);
    nk_quaternion_to_mat3x3_f32_metal_(nk_shapes_packed_header_f16_metal_(column_packed)->frame, column_axes);
    float const signs[3] = {(best_flip & 1) ? -1.0f : 1.0f, (best_flip & 2) ? -1.0f : 1.0f,
                            (best_flip & 4) ? -1.0f : 1.0f};
    // The serial S × 𝑄ᵦ sums two exact zeros into each product, which leaves it unrounded
    for (uint cell = 0; cell != 9; ++cell) inner_column[cell] = signs[cell / 3] * column_axes[cell];
    for (uint output_row = 0; output_row != 3; ++output_row)
        for (uint output_column = 0; output_column != 3; ++output_column)
            rotation[output_row * 3 + output_column] =
                !finite   ? NAN
                : !clouds ? (output_row == output_column ? 1.0f : 0.0f)
                          : row_axes[output_row] * inner_column[output_column] +
                                row_axes[3 + output_row] * inner_column[3 + output_column] +
                                row_axes[6 + output_row] * inner_column[6 + output_column];
}

#pragma endregion Packs

#pragma region Chamfer and Hausdorff

/** The least squared distance from the outer point to the inner points under each of the 8 axis
 *  flips whose bit @p live_flips holds, widened to F32 and rounded in the serial order. The other
 *  flips read 0, so they add nothing to a sum. */
inline void nk_shapes_nearest_squares_f16_metal_(float outer_x, float outer_y, float outer_z,
                                                 device half const *inner_axes, uint inner_stride, uint inner_count,
                                                 uint live_flips, thread float *nearest) {
#pragma clang fp contract(off) reassociate(off)
    for (uint flip = 0; flip != 8; ++flip) nearest[flip] = (live_flips >> flip) & 1 ? INFINITY : 0;
    for (uint index = 0; index != inner_count; ++index) {
        float const inner_x = inner_axes[index], inner_y = inner_axes[inner_stride + index],
                    inner_z = inner_axes[2 * inner_stride + index];
        // A flip negates an inner axis, turning its difference into a sum
        float const minus_x = outer_x - inner_x, plus_x = outer_x + inner_x;
        float const minus_y = outer_y - inner_y, plus_y = outer_y + inner_y;
        float const minus_z = outer_z - inner_z, plus_z = outer_z + inner_z;
        float const minus_xx = minus_x * minus_x, plus_xx = plus_x * plus_x;
        float const minus_yy = minus_y * minus_y, plus_yy = plus_y * plus_y;
        float const minus_zz = minus_z * minus_z, plus_zz = plus_z * plus_z;
        float const planar[4] = {minus_xx + minus_yy, plus_xx + minus_yy, minus_xx + plus_yy, plus_xx + plus_yy};
        for (uint flip = 0; flip != 8; ++flip)
            if ((live_flips >> flip) & 1)
                nearest[flip] = fmin(planar[flip & 3] + ((flip & 4) ? plus_zz : minus_zz), nearest[flip]);
    }
}

/** The least squared distance under @p flip from the outer point to the inner points from @p begin
 *  to @p end , rounded as @c nk_shapes_nearest_squares_f16_metal_ rounds each. */
inline float nk_shapes_nearest_square_f16_metal_(float outer_x, float outer_y, float outer_z,
                                                 device half const *inner_axes, uint inner_stride, uint begin, uint end,
                                                 uint flip) {
#pragma clang fp contract(off) reassociate(off)
    float least = INFINITY;
    for (uint index = begin; index < end; ++index) {
        float const inner_x = inner_axes[index], inner_y = inner_axes[inner_stride + index],
                    inner_z = inner_axes[2 * inner_stride + index];
        float const x = (flip & 1) ? outer_x + inner_x : outer_x - inner_x;
        float const y = (flip & 2) ? outer_y + inner_y : outer_y - inner_y;
        float const z = (flip & 4) ? outer_z + inner_z : outer_z - inner_z;
        least = fmin((x * x + y * y) + z * z, least);
    }
    return least;
}

/** A stride coprime with @p count, so stepping by it visits each of the @p count points once and
 *  leaves the runs of neighbors a molecule's point order holds, reaching near points sooner. */
inline uint nk_shapes_visit_stride_metal_(uint count) {
    uint stride = (count * 5 / 8) | 1;
    while (true) {
        uint first = stride, second = count;
        while (second != 0) {
            uint const remainder = first % second;
            first = second, second = remainder;
        }
        if (first == 1) return stride;
        stride += 2;
    }
}

/** @c nk_shapes_nearest_squares_f16_metal_ for Hausdorff, stopping once no flip's nearest square
 *  can raise its @p farthest . A flip that stopped early holds an upper bound of its nearest
 *  square, which already lies below @p farthest , so the largest nearest square keeps its bits. */
inline void nk_shapes_nearest_squares_below_f16_metal_(float outer_x, float outer_y, float outer_z,
                                                       device half const *inner_axes, uint inner_stride,
                                                       uint inner_count, uint visit_stride,
                                                       thread float const *farthest, thread float *nearest) {
#pragma clang fp contract(off) reassociate(off)
    for (uint flip = 0; flip != 8; ++flip) nearest[flip] = INFINITY;
    uint index = 0;
    for (uint visit = 0; visit != inner_count; ++visit) {
        float const inner_x = inner_axes[index], inner_y = inner_axes[inner_stride + index],
                    inner_z = inner_axes[2 * inner_stride + index];
        float const minus_x = outer_x - inner_x, plus_x = outer_x + inner_x;
        float const minus_y = outer_y - inner_y, plus_y = outer_y + inner_y;
        float const minus_z = outer_z - inner_z, plus_z = outer_z + inner_z;
        float const minus_xx = minus_x * minus_x, plus_xx = plus_x * plus_x;
        float const minus_yy = minus_y * minus_y, plus_yy = plus_y * plus_y;
        float const minus_zz = minus_z * minus_z, plus_zz = plus_z * plus_z;
        float const planar[4] = {minus_xx + minus_yy, plus_xx + minus_yy, minus_xx + plus_yy, plus_xx + plus_yy};
        for (uint flip = 0; flip != 8; ++flip)
            nearest[flip] = fmin(planar[flip & 3] + ((flip & 4) ? plus_zz : minus_zz), nearest[flip]);
        index += visit_stride, index = index >= inner_count ? index - inner_count : index;
        if ((visit & 7) == 7) {
            bool settled = true;
            for (uint flip = 0; flip != 8; ++flip) settled = settled && nearest[flip] <= farthest[flip];
            if (settled) return;
        }
    }
}

/** A lower bound of the Hausdorff distance between two packs of F16 points from their headers
 *  alone: the gap between their largest radii, less 8 roundings of those radii, as each is stored 3
 *  off and the gap and the computed distance add 5. */
inline float nk_hausdorff_bound_packed_f16_metal_(device uchar const *a_packed, device uchar const *b_packed) {
#pragma clang fp contract(off) reassociate(off)
    float const a_radius = nk_shapes_packed_header_f16_metal_(a_packed)->max_radius *
                           nk_shapes_unit_f16_metal_(a_packed);
    float const b_radius = nk_shapes_packed_header_f16_metal_(b_packed)->max_radius *
                           nk_shapes_unit_f16_metal_(b_packed);
    float const slack = 8 * 0x1p-24f * (a_radius + b_radius);
    float const gap = fabs(a_radius - b_radius) - slack;
    return gap > 0 ? gap : 0;
}

/** Adds each flip's mean nearest distance of one direction to its @p means over a whole simdgroup,
 *  in every lane. A flip whose mean passes @p limit , which only reductions decide so every lane
 *  agrees, leaves @p live_flips with a lower bound, and the simdgroup stops once none is live. */
inline void nk_shapes_direction_simdgroup_f16_metal_(device uchar const *outer_packed, device uchar const *inner_packed,
                                                     float limit, uint lane, thread uint &live_flips,
                                                     thread float *means) {
#pragma clang fp contract(off) reassociate(off)
    uint const outer_count = nk_shapes_packed_header_f16_metal_(outer_packed)->points;
    uint const inner_count = nk_shapes_packed_header_f16_metal_(inner_packed)->points;
    uint outer_stride, inner_stride;
    device half const *outer_axes = nk_shapes_packed_axes_f16_metal_(outer_packed, outer_stride);
    device half const *inner_axes = nk_shapes_packed_axes_f16_metal_(inner_packed, inner_stride);
    float const count = float(outer_count);
    // The pass runs on the inner cloud's unit, with the outer points moved onto it
    float const inner_unit = nk_shapes_unit_f16_metal_(inner_packed);
    float const outer_factor = nk_shapes_unit_f16_metal_(outer_packed) / inner_unit;
    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint first = 0; first < outer_count && live_flips; first += 32) {
        uint const point = first + lane;
        float distances[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (point < outer_count) {
            nk_shapes_nearest_squares_f16_metal_(outer_axes[point] * outer_factor,
                                                 outer_axes[outer_stride + point] * outer_factor,
                                                 outer_axes[2 * outer_stride + point] * outer_factor, inner_axes,
                                                 inner_stride, inner_count, live_flips, distances);
            for (uint flip = 0; flip != 8; ++flip) distances[flip] = precise::sqrt(distances[flip]) * inner_unit;
        }
        for (uint flip = 0; flip != 8; ++flip) {
            sums[flip] += simd_sum(distances[flip]);
            // Rounded as the result is, so a flip ending within the limit never leaves
            live_flips &= ~(uint((means[flip] + precise::divide(sums[flip], count)) / 2 > limit) << flip);
        }
    }
    for (uint flip = 0; flip != 8; ++flip) means[flip] += precise::divide(sums[flip], count);
}

/** Raises each flip's @p farthest to the largest nearest square of one direction over a whole
 *  simdgroup, in every lane. The direction before it only tightens the break, as both directions
 *  end in one maximum. Past @p limit , which only reductions decide so every lane leaves together,
 *  it stops with per-flip lower bounds and returns true. */
inline bool nk_shapes_farthest_simdgroup_f16_metal_(device uchar const *outer_packed, device uchar const *inner_packed,
                                                    float limit, uint lane, thread float *farthest) {
#pragma clang fp contract(off) reassociate(off)
    uint const outer_count = nk_shapes_packed_header_f16_metal_(outer_packed)->points;
    uint const inner_count = nk_shapes_packed_header_f16_metal_(inner_packed)->points;
    uint outer_stride, inner_stride;
    device half const *outer_axes = nk_shapes_packed_axes_f16_metal_(outer_packed, outer_stride);
    device half const *inner_axes = nk_shapes_packed_axes_f16_metal_(inner_packed, inner_stride);
    uint const inner_visits = nk_shapes_visit_stride_metal_(inner_count);
    float const limit_squared = limit * limit;
    // The pass runs on the inner cloud's unit, with the outer points moved onto it
    float const inner_unit = nk_shapes_unit_f16_metal_(inner_packed);
    float const outer_factor = nk_shapes_unit_f16_metal_(outer_packed) / inner_unit;
    float const squared_unit = inner_unit * inner_unit;
    for (uint first = 0; first < outer_count; first += 32) {
        uint const point = first + lane;
        if (point < outer_count) {
            float nearest[8], below[8];
            for (uint flip = 0; flip != 8; ++flip) below[flip] = farthest[flip] / squared_unit;
            nk_shapes_nearest_squares_below_f16_metal_(outer_axes[point] * outer_factor,
                                                       outer_axes[outer_stride + point] * outer_factor,
                                                       outer_axes[2 * outer_stride + point] * outer_factor, inner_axes,
                                                       inner_stride, inner_count, inner_visits, below, nearest);
            for (uint flip = 0; flip != 8; ++flip) farthest[flip] = fmax(nearest[flip] * squared_unit, farthest[flip]);
        }
        float least = INFINITY;
        for (uint flip = 0; flip != 8; ++flip) {
            farthest[flip] = simd_max(farthest[flip]);
            least = fmin(farthest[flip], least);
        }
        if (least > limit_squared && precise::sqrt(least) > limit) return true;
    }
    return false;
}

/** The Chamfer distances between two packs of F16 points under each of the 8 flips on a whole
 *  simdgroup, or the empty-cloud convention, in every lane, which
 *  @c nk_chamfer_simdgroup_packed_f16_metal_ reduces. Distances up to @p limit are exact; a flip
 *  past it may stop at a lower bound past @p limit , and the simdgroup stops once all have. */
inline void nk_chamfer_flips_simdgroup_packed_f16_metal_(device uchar const *row_packed,
                                                         device uchar const *column_packed, float limit, uint lane,
                                                         thread float *flip_distances) {
#pragma clang fp contract(off) reassociate(off)
    uint const rows = nk_shapes_packed_header_f16_metal_(row_packed)->points;
    uint const columns = nk_shapes_packed_header_f16_metal_(column_packed)->points;
    // A non-finite pack makes every flip NaN, even against an empty cloud
    bool const finite = nk_shapes_packs_finite_f16_metal_(row_packed, column_packed);
    if (!finite || !rows || !columns) {
        for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = !finite ? NAN : rows == columns ? 0 : INFINITY;
        return;
    }
    float means[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint live_flips = 0xFF; // Flips that may still end within the limit, alike on every lane
    nk_shapes_direction_simdgroup_f16_metal_(row_packed, column_packed, limit, lane, live_flips, means);
    nk_shapes_direction_simdgroup_f16_metal_(column_packed, row_packed, limit, lane, live_flips, means);
    for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = means[flip] / 2;
}

/** The Chamfer distance between two packs of F16 points on a whole simdgroup, as
 *  @c nk_chamfer_warp_packed_f16_cuda_ computes it. Every lane calls with the same packs and its
 *  own @p lane , the lanes split each cloud's points, and the simdgroup sums their nearest
 *  distances. Distances up to @p limit are exact; past it, the simdgroup may stop early and return
 *  a lower bound that also lies past @p limit . */
inline float nk_chamfer_simdgroup_packed_f16_metal_(device uchar const *a_packed, device uchar const *b_packed,
                                                    float limit, uint lane) {
    float flip_distances[8];
    nk_chamfer_flips_simdgroup_packed_f16_metal_(a_packed, b_packed, limit, lane, flip_distances);
    return flip_distances[nk_shapes_best_flip_metal_(flip_distances)];
}

/** The Hausdorff distances between two packs of F16 points under each of the 8 flips on a whole
 *  simdgroup, or the empty-cloud convention, in every lane, which
 *  @c nk_hausdorff_simdgroup_packed_f16_metal_ reduces. Distances up to @p limit are exact; past
 *  it, the simdgroup may stop early, even before reading a point, leaving each flip's lower bound,
 *  the least of which also lies past @p limit . */
inline void nk_hausdorff_flips_simdgroup_packed_f16_metal_(device uchar const *row_packed,
                                                           device uchar const *column_packed, float limit, uint lane,
                                                           thread float *flip_distances) {
#pragma clang fp contract(off) reassociate(off)
    uint const rows = nk_shapes_packed_header_f16_metal_(row_packed)->points;
    uint const columns = nk_shapes_packed_header_f16_metal_(column_packed)->points;
    // A non-finite pack makes every flip NaN, even against an empty cloud
    bool const finite = nk_shapes_packs_finite_f16_metal_(row_packed, column_packed);
    if (!finite || !rows || !columns) {
        for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = !finite ? NAN : rows == columns ? 0 : INFINITY;
        return;
    }
    float const gap = nk_hausdorff_bound_packed_f16_metal_(row_packed, column_packed);
    if (gap > limit) {
        for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = gap;
        return;
    }
    float farthest[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (!nk_shapes_farthest_simdgroup_f16_metal_(row_packed, column_packed, limit, lane, farthest))
        nk_shapes_farthest_simdgroup_f16_metal_(column_packed, row_packed, limit, lane, farthest);
    for (uint flip = 0; flip != 8; ++flip) flip_distances[flip] = precise::sqrt(farthest[flip]);
}

/** The Hausdorff distance between two packs of F16 points on a whole simdgroup, as
 *  @c nk_hausdorff_warp_packed_f16_cuda_ computes it. Every lane calls with the same packs and its
 *  own @p lane , the lanes split each cloud's points, and the simdgroup keeps the farthest nearest
 *  square. Distances up to @p limit are exact; past it, the simdgroup may return early, even before
 *  reading a point, with a lower bound that also lies past @p limit . */
inline float nk_hausdorff_simdgroup_packed_f16_metal_(device uchar const *a_packed, device uchar const *b_packed,
                                                      float limit, uint lane) {
    float flip_distances[8];
    nk_hausdorff_flips_simdgroup_packed_f16_metal_(a_packed, b_packed, limit, lane, flip_distances);
    return flip_distances[nk_shapes_best_flip_metal_(flip_distances)];
}

kernel void nk_chamfers_packed_f16_metal_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const pair = (ulong(group.y) * groups.x + group.x) * 4 + simdgroup;
    if (pair >= arguments.rows * arguments.columns) return;
    ulong const row = pair / arguments.columns, column = pair % arguments.columns;
    device uchar const *row_packed = nk_shapes_pack_metal_(a_table, row, nk_shapes_rows_metal_k, arguments);
    device uchar const *column_packed = nk_shapes_pack_metal_(b_table, column, nk_shapes_columns_metal_k, arguments);
    float flip_distances[8];
    nk_chamfer_flips_simdgroup_packed_f16_metal_(row_packed, column_packed, arguments.limit, lane, flip_distances);
    if (lane == 0)
        nk_shapes_write_best_flip_metal_(results, rotations, arguments, row, column, row_packed, column_packed,
                                         flip_distances);
}

kernel void nk_hausdorffs_packed_f16_metal_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const pair = (ulong(group.y) * groups.x + group.x) * 4 + simdgroup;
    if (pair >= arguments.rows * arguments.columns) return;
    ulong const row = pair / arguments.columns, column = pair % arguments.columns;
    device uchar const *row_packed = nk_shapes_pack_metal_(a_table, row, nk_shapes_rows_metal_k, arguments);
    device uchar const *column_packed = nk_shapes_pack_metal_(b_table, column, nk_shapes_columns_metal_k, arguments);
    float flip_distances[8];
    nk_hausdorff_flips_simdgroup_packed_f16_metal_(row_packed, column_packed, arguments.limit, lane, flip_distances);
    if (lane == 0)
        nk_shapes_write_best_flip_metal_(results, rotations, arguments, row, column, row_packed, column_packed,
                                         flip_distances);
}

#pragma endregion Chamfer and Hausdorff

#pragma region RMSD

/** Σ‖aᵢ − R × bᵢ‖² at the best rotation, folded into Ga + Gb − 2λ and clamped at zero, as
 *  @c nk_rmsds_folded_f32_serial_ computes it from the row-major M = Σ aᵢ × bᵢᵀ. */
inline float nk_rmsds_folded_f32_metal_(thread float const *cross_covariance, float norms_squared) {
    float const upper = norms_squared / 2;
    if (!(upper > 0)) return 0;
    float const inverse = 1 / upper;
    float const xx = cross_covariance[0] * inverse, xy = cross_covariance[1] * inverse;
    float const xz = cross_covariance[2] * inverse, yx = cross_covariance[3] * inverse;
    float const yy = cross_covariance[4] * inverse, yz = cross_covariance[5] * inverse;
    float const zx = cross_covariance[6] * inverse, zy = cross_covariance[7] * inverse;
    float const zz = cross_covariance[8] * inverse;
    float const xx2 = xx * xx, yy2 = yy * yy, zz2 = zz * zz, xy2 = xy * xy, yz2 = yz * yz;
    float const xz2 = xz * xz, yx2 = yx * yx, zy2 = zy * zy, zx2 = zx * zx;
    float const xz_plus_zx = xz + zx, yz_plus_zy = yz + zy, xy_plus_yx = xy + yx;
    float const yz_minus_zy = yz - zy, xz_minus_zx = xz - zx, xy_minus_yx = xy - yx;
    float const xx_plus_yy = xx + yy, xx_minus_yy = xx - yy;
    float const off_diagonal = xy2 + xz2 - yx2 - zx2;
    float const quadratic = -2 * (xx2 + yy2 + zz2 + xy2 + yx2 + xz2 + zx2 + yz2 + zy2);
    float const linear = 8 * (xx * yz * zy + yy * zx * xz + zz * xy * yx - xx * yy * zz - yz * zx * xy - zy * yx * xz);
    float const twice_minor = 2 * (yz * zy - yy * zz);
    float const squares = yy2 + zz2 - xx2 + yz2 + zy2;
    float const constant_term = off_diagonal * off_diagonal + (squares + twice_minor) * (squares - twice_minor) +
                                (-xz_plus_zx * yz_minus_zy + xy_minus_yx * (xx_minus_yy - zz)) *
                                    (-xz_minus_zx * yz_plus_zy + xy_minus_yx * (xx_minus_yy + zz)) +
                                (-xz_plus_zx * yz_plus_zy - xy_plus_yx * (xx_plus_yy - zz)) *
                                    (-xz_minus_zx * yz_minus_zy - xy_plus_yx * (xx_plus_yy + zz)) +
                                (xy_plus_yx * yz_plus_zy + xz_plus_zx * (xx_minus_yy + zz)) *
                                    (-xy_minus_yx * yz_minus_zy + xz_plus_zx * (xx_plus_yy + zz)) +
                                (xy_plus_yx * yz_minus_zy + xz_minus_zx * (xx_minus_yy - zz)) *
                                    (-xy_minus_yx * yz_plus_zy + xz_minus_zx * (xx_plus_yy - zz));
    float const k00 = xx + yy + zz, k01 = yz_minus_zy, k02 = -xz_minus_zx, k03 = xy_minus_yx;
    float const k11 = xx - yy - zz, k12 = xy_plus_yx, k13 = xz_plus_zx;
    float const k22 = -xx + yy - zz, k23 = yz_plus_zy, k33 = -xx - yy + zz;
    // λ never falls below the largest diagonal entry of K, which stops a rounded step running away
    float const floor_bound = fmax(fmax(k00, k11), fmax(k22, k33));
    // ‖M‖ sets the scale of K's eigenvalues, so the adjugate's rounding noise is that cubed
    float const frobenius = precise::sqrt(-quadratic / 2),
                noise = 64 * 0x1p-24f * 8 * frobenius * frobenius * frobenius;
    float eigenvalue = 1, slope = 0;
    for (uint iteration = 0; iteration != 50; ++iteration) {
        float const squared = eigenvalue * eigenvalue;
        float const cubic = (squared + quadratic) * eigenvalue;
        float const shifted = cubic + linear;
        float const derivative = 2 * squared * eigenvalue + cubic + shifted;
        // A repeated largest root leaves no slope, and the iterate already sits on it
        if (!(derivative > 0)) break;
        slope = derivative;
        float const step = (shifted * eigenvalue + constant_term) / derivative;
        eigenvalue -= step;
        if (eigenvalue < floor_bound) {
            eigenvalue = floor_bound;
            break;
        }
        if (!(fabs(step) > 1e-7f)) break;
    }
    // Newton lands within ε of a root as steep as an isotropic or planar frame's, so it stays
    bool refined = slope > 4 * frobenius * frobenius * frobenius;
    for (uint refinement = refined ? 2 : 0; refinement != 2; ++refinement) {
        float const a00 = k00 - eigenvalue, a11 = k11 - eigenvalue, a22 = k22 - eigenvalue, a33 = k33 - eigenvalue;
        float const s0 = a00 * a11 - k01 * k01, s1 = a00 * k12 - k01 * k02, s2 = a00 * k13 - k01 * k03;
        float const s3 = k01 * k12 - a11 * k02, s4 = k01 * k13 - a11 * k03, s5 = k02 * k13 - k12 * k03;
        float const c0 = k02 * k13 - k03 * k12, c1 = k02 * k23 - k03 * a22, c2 = k02 * a33 - k03 * k23;
        float const c3 = k12 * k23 - k13 * a22, c4 = k12 * a33 - k13 * k23, c5 = a22 * a33 - k23 * k23;
        float const adjugate[4][4] = {{a11 * c5 - k12 * c4 + k13 * c3, -k01 * c5 + k02 * c4 - k03 * c3,
                                       k13 * s5 - k23 * s4 + a33 * s3, -k12 * s5 + a22 * s4 - k23 * s3},
                                      {-k01 * c5 + k12 * c2 - k13 * c1, a00 * c5 - k02 * c2 + k03 * c1,
                                       -k03 * s5 + k23 * s2 - a33 * s1, k02 * s5 - a22 * s2 + k23 * s1},
                                      {k01 * c4 - a11 * c2 + k13 * c0, -a00 * c4 + k01 * c2 - k03 * c0,
                                       k03 * s4 - k13 * s2 + a33 * s0, -k02 * s4 + k12 * s2 - k23 * s0},
                                      {-k01 * c3 + a11 * c1 - k12 * c0, a00 * c3 - k01 * c1 + k02 * c0,
                                       -k03 * s3 + k13 * s1 - k23 * s0, k02 * s3 - k12 * s1 + a22 * s0}};
        // The eigenvalue nearest λ dominates the adjugate, with either sign once λ lands below it
        uint column = 0;
        for (uint candidate = 1; candidate != 4; ++candidate)
            if (fabs(adjugate[candidate][candidate]) > fabs(adjugate[column][column])) column = candidate;
        if (!(fabs(adjugate[column][column]) > noise)) break;
        thread float const *vector = adjugate[column];
        float const image[4] = {k00 * vector[0] + k01 * vector[1] + k02 * vector[2] + k03 * vector[3],
                                k01 * vector[0] + k11 * vector[1] + k12 * vector[2] + k13 * vector[3],
                                k02 * vector[0] + k12 * vector[1] + k22 * vector[2] + k23 * vector[3],
                                k03 * vector[0] + k13 * vector[1] + k23 * vector[2] + k33 * vector[3]};
        float const length = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2] +
                             vector[3] * vector[3];
        float const quotient =
            (vector[0] * image[0] + vector[1] * image[1] + vector[2] * image[2] + vector[3] * image[3]) / length;
        // λ lies between the diagonal bound and the iterate, so a quotient outside is noise
        if (!(quotient >= floor_bound && quotient <= eigenvalue)) break;
        eigenvalue = quotient, refined = true;
    }
    float residual = 2 * upper * (1 - eigenvalue);
    // Exactly linear frames repeat the root, so they fold over the Kabsch SVD rotation instead
    if (!refined) {
        float const transposed[9] = {cross_covariance[0], cross_covariance[3], cross_covariance[6],
                                     cross_covariance[1], cross_covariance[4], cross_covariance[7],
                                     cross_covariance[2], cross_covariance[5], cross_covariance[8]};
        float svd_left[9], svd_diagonal[9], svd_right[9], rotation[9], trace = 0;
        nk_svd3x3_f32_metal_(transposed, svd_left, svd_diagonal, svd_right);
        nk_rotation_from_svd_f32_metal_(svd_left, svd_right, rotation);
        if (nk_det3x3_f32_metal_(rotation) < 0) {
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
            nk_rotation_from_svd_f32_metal_(svd_left, svd_right, rotation);
        }
        for (uint cell = 0; cell != 9; ++cell) trace += rotation[cell] * cross_covariance[cell];
        residual = norms_squared - 2 * trace;
    }
    return residual < 0 ? 0 : residual;
}

/** The superposed RMSD of two packs of F16 points on a whole simdgroup, in every lane. Every lane
 *  calls with the same packs and its own @p lane , the lanes split the points, and the simdgroup
 *  sums the moments in F32 for @c nk_rmsds_folded_f32_metal_ to fold. */
inline float nk_rmsds_pair_f16_metal_(device uchar const *row_packed, device uchar const *column_packed, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    uint const count = nk_shapes_packed_header_f16_metal_(row_packed)->points;
    if (!nk_shapes_packs_finite_f16_metal_(row_packed, column_packed) ||
        count != nk_shapes_packed_header_f16_metal_(column_packed)->points)
        return NAN;
    if (!count) return 0;
    // Both frames on the larger of their units, by exact powers of two
    float const a_unit = nk_shapes_unit_f16_metal_(row_packed), b_unit = nk_shapes_unit_f16_metal_(column_packed);
    float const unit = fmax(a_unit, b_unit), a_factor = a_unit / unit, b_factor = b_unit / unit;
    uint axis_stride;
    device half const *a_axes = nk_shapes_packed_axes_f16_metal_(row_packed, axis_stride);
    device half const *b_axes = nk_shapes_packed_axes_f16_metal_(column_packed, axis_stride);
    float cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, norms_squared = 0;
    for (uint point = lane; point < count; point += 32) {
        float const a[3] = {a_axes[point] * a_factor, a_axes[axis_stride + point] * a_factor,
                            a_axes[2 * axis_stride + point] * a_factor};
        float const b[3] = {b_axes[point] * b_factor, b_axes[axis_stride + point] * b_factor,
                            b_axes[2 * axis_stride + point] * b_factor};
        for (uint row = 0; row != 3; ++row)
            for (uint column = 0; column != 3; ++column) cross_covariance[row * 3 + column] += a[row] * b[column];
        for (uint axis = 0; axis != 3; ++axis) norms_squared += a[axis] * a[axis] + b[axis] * b[axis];
    }
    for (uint cell = 0; cell != 9; ++cell) cross_covariance[cell] = simd_sum(cross_covariance[cell]);
    float const residual = nk_rmsds_folded_f32_metal_(cross_covariance, simd_sum(norms_squared));
    return unit * precise::sqrt(precise::divide(residual, float(count)));
}

kernel void nk_rmsds_packed_f16_metal_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const pair = (ulong(group.y) * groups.x + group.x) * 4 + simdgroup;
    if (pair >= arguments.rows * arguments.columns) return;
    ulong const row = pair / arguments.columns, column = pair % arguments.columns;
    float const distance = nk_rmsds_pair_f16_metal_(
        nk_shapes_pack_metal_(a_table, row, nk_shapes_rows_metal_k, arguments),
        nk_shapes_pack_metal_(b_table, column, nk_shapes_columns_metal_k, arguments), lane);
    device float *results_row = (device float *)(results + row * arguments.results_stride);
    if (lane == 0) results_row[column] = distance;
}

#pragma endregion RMSD

#pragma region Transport

/** A tree link that leads nowhere. */
constant uint nk_shapes_no_node_metal_k = 0xFFFFFFFFu;

/** Floats of a flip's or start's record: its least cost or loss, then its rotation's 9. */
constant uint nk_shapes_record_metal_k = 10;

/** One simdgroup's transport in its slot of the caller's workspace, between clouds of up to
 *  @c points_stride points: the potentials, the spanning tree over row then column nodes as the
 *  serial solver keeps it, with its preorder, each node's position and subtree size, a span a pivot
 *  copies aside and the old ranges of a pivot's path, the rotated column points, and the gradient
 *  that replaces the distances as arc costs in Gromov-Wasserstein. Potentials are exact in 64-bit
 *  fixed point, on a scale that reads each arc's F32 cost down to 2⁻⁴⁰ of the largest. */
struct nk_shapes_network_metal_t {
    device long *potentials;
    device uint *parents, *flows, *order, *positions, *sizes, *spare, *segments;
    device float *rotated_points;
    device long const *gradient;
    device half const *row_axes, *column_axes;
    uint row_stride, column_stride, points_stride, rows, columns, gradient_shift;
    float cost_scale, cost_cap, tolerance, gradient_tolerance, column_factor;
};

/** The network of one pair over the slot at @p slot , for clouds of up to @p largest points,
 *  pricing down to @p point_tolerance per point of the pair, relative to its squared radii. */
inline nk_shapes_network_metal_t nk_shapes_network_f16_metal_(device uchar *slot, uint largest,
                                                              device uchar const *row_packed,
                                                              device uchar const *column_packed,
                                                              float point_tolerance) {
    nk_shapes_network_metal_t network;
    // Offsets of 8 words a node pass 32 bits from 2²⁸ points
    ulong const nodes = 2ul * largest;
    network.potentials = (device long *)slot;
    device uint *links = (device uint *)(network.potentials + nodes);
    network.parents = links, network.flows = links + nodes, network.order = links + 2 * nodes;
    network.positions = links + 3 * nodes, network.sizes = links + 4 * nodes, network.spare = links + 5 * nodes;
    network.segments = links + 6 * nodes;
    network.rotated_points = (device float *)(links + 8 * nodes);
    network.gradient = nullptr, network.gradient_shift = 0, network.points_stride = largest;
    network.row_axes = nk_shapes_packed_axes_f16_metal_(row_packed, network.row_stride);
    network.column_axes = nk_shapes_packed_axes_f16_metal_(column_packed, network.column_stride);
    network.rows = nk_shapes_packed_header_f16_metal_(row_packed)->points;
    network.columns = nk_shapes_packed_header_f16_metal_(column_packed)->points;
    // The pair runs on the row cloud's unit, the column points moved onto it
    network.column_factor = nk_shapes_unit_f16_metal_(column_packed) / nk_shapes_unit_f16_metal_(row_packed);
    float const radii = nk_shapes_packed_header_f16_metal_(row_packed)->max_radius +
                        nk_shapes_packed_header_f16_metal_(column_packed)->max_radius * network.column_factor;
    // The grid takes radii² under 2⁴⁰ exactly, and zero radii stop at F32's largest power of two
    int const reach_exponent = nk_f32_exponent_metal_(radii * radii);
    network.cost_scale = ldexp(1.0f, min(39 - reach_exponent, 127));
    network.cost_cap = ldexp(1.0f, min(reach_exponent + 2, 127));
    network.tolerance = radii * radii * network.cost_scale * point_tolerance * float(network.rows + network.columns);
    network.gradient_tolerance = 0;
    return network;
}

/** Seeds the simplex tree and its preorder with the northwest-corner plan rooted at the first row
 *  point, as @c nk_shapes_northwest_corner_serial_ does. The corner makes nodes in preorder: a node
 *  takes children only while it is the newest of its side, so its subtree is itself alone, or every
 *  later node once the next one hangs from it. Runs on one lane. */
inline void nk_shapes_tree_northwest_f16_metal_(thread nk_shapes_network_metal_t const &network) {
    uint const row_nodes = network.rows, column_nodes = network.columns, nodes = row_nodes + column_nodes;
    network.parents[0] = nk_shapes_no_node_metal_k, network.flows[0] = 0;
    network.order[0] = 0, network.positions[0] = 0, network.sizes[0] = 1;
    uint row = 0, column = 0, supply = column_nodes, demand = row_nodes, newest = row_nodes, previous = 0;
    for (;;) {
        uint const shipped = min(supply, demand), position = row + column + 1;
        uint const above = newest < row_nodes ? row_nodes + column : row;
        network.parents[newest] = above, network.flows[newest] = shipped;
        network.order[position] = newest, network.positions[newest] = position, network.sizes[newest] = 1;
        if (above == previous) network.sizes[previous] = nodes - position + 1;
        previous = newest;
        supply -= shipped, demand -= shipped;
        if (row + 1 == row_nodes && column + 1 == column_nodes) return;
        if (!supply && row + 1 != row_nodes) ++row, supply = column_nodes, newest = row;
        else ++column, demand = row_nodes, newest = row_nodes + column;
    }
}

/** An arc's squared distance between a row point and a rotated column point, as
 *  @c nk_shapes_point_cost_f16_serial_ rounds it. */
inline float nk_shapes_point_cost_f16_metal_(thread nk_shapes_network_metal_t const &network, uint row, uint column) {
#pragma clang fp contract(off) reassociate(off)
    uint const stride = network.points_stride;
    float const delta_x = float(network.row_axes[row]) - network.rotated_points[column];
    float const delta_y = float(network.row_axes[network.row_stride + row]) - network.rotated_points[stride + column];
    float const delta_z = float(network.row_axes[2 * network.row_stride + row]) -
                          network.rotated_points[2 * stride + column];
    return delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
}

/** An arc's cost on the pair's fixed-point grid: its F32 squared distance capped, scaled to the
 *  grid and truncated, all exact, with NaN at the cap. */
inline long nk_shapes_fixed_cost_f16_metal_(thread nk_shapes_network_metal_t const &network, uint row, uint column) {
    return long(fmin(nk_shapes_point_cost_f16_metal_(network, row, column), network.cost_cap) * network.cost_scale);
}

/** An arc's cost in a Frank-Wolfe step: its negated gradient on the simplex's fixed point. */
inline long nk_shapes_gradient_cost_f16_metal_(thread nk_shapes_network_metal_t const &network, uint row, uint column) {
    return -(network.gradient[row * network.columns + column] >> network.gradient_shift);
}

/** The simplex tree's potentials down its preorder over the fixed-point costs. Runs on one lane. */
inline void nk_shapes_tree_potentials_f16_metal_(thread nk_shapes_network_metal_t const &network) {
    uint const row_nodes = network.rows, nodes = row_nodes + network.columns;
    network.potentials[0] = 0;
    for (uint position = 1; position != nodes; ++position) {
        uint const node = network.order[position], above = network.parents[node];
        if (node < row_nodes)
            network.potentials[node] = network.potentials[above] +
                                       nk_shapes_fixed_cost_f16_metal_(network, node, above - row_nodes);
        else
            network.potentials[node] = network.potentials[above] -
                                       nk_shapes_fixed_cost_f16_metal_(network, above, node - row_nodes);
    }
}

/** The simplex tree's potentials down its preorder over the gradient costs. Runs on one lane. */
inline void nk_shapes_tree_potentials_gradient_f16_metal_(thread nk_shapes_network_metal_t const &network) {
    uint const row_nodes = network.rows, nodes = row_nodes + network.columns;
    network.potentials[0] = 0;
    for (uint position = 1; position != nodes; ++position) {
        uint const node = network.order[position], above = network.parents[node];
        if (node < row_nodes)
            network.potentials[node] = network.potentials[above] +
                                       nk_shapes_gradient_cost_f16_metal_(network, node, above - row_nodes);
        else
            network.potentials[node] = network.potentials[above] -
                                       nk_shapes_gradient_cost_f16_metal_(network, above, node - row_nodes);
    }
}

/** One pivot of the serial network simplex over the tree's preorder. Lane 0 walks the cycle through
 *  the join of the entering arc's ends, Cunningham's rule picks the last blocking arc around it,
 *  the flow shifts, and the path to the cut-off subtree's new root re-hangs and lists its old
 *  ranges. Then the lanes rotate the span of the preorder that the subtree leaves and lands in and
 *  shift the potentials of every node it moves. */
inline void nk_shapes_tree_pivot_f16_metal_(thread nk_shapes_network_metal_t const &network, uint entering_row,
                                            uint entering_column, long entering_cost, uint lane) {
    uint const no_node = nk_shapes_no_node_metal_k, row_nodes = network.rows;
    device uint *parent = network.parents, *flow = network.flows, *order = network.order;
    device uint *position = network.positions, *size = network.sizes, *spare = network.spare;
    device uint *segments = network.segments;
    uint path = 0, moved = 0, subtree_start = 0, landing = 0, leaves_column_side = 0;
    if (lane == 0) {
        uint const row_node = entering_row, column_node = row_nodes + entering_column;
        uint const column_position = position[column_node];
        // The join is the first ancestor of the row's end whose range holds the column's end
        uint join = row_node;
        while (column_position < position[join] || column_position >= position[join] + size[join]) join = parent[join];
        uint row_side_flow = no_node, row_side_leaving = no_node;
        uint column_side_flow = no_node, column_side_leaving = no_node;
        for (uint node = row_node; node != join; node = parent[node])
            if (node < row_nodes && flow[node] < row_side_flow) row_side_flow = flow[node], row_side_leaving = node;
        for (uint node = column_node; node != join; node = parent[node])
            if (node >= row_nodes && flow[node] <= column_side_flow)
                column_side_flow = flow[node], column_side_leaving = node;
        leaves_column_side = column_side_flow <= row_side_flow;
        uint const delta = leaves_column_side ? column_side_flow : row_side_flow;
        uint const leaving = leaves_column_side ? column_side_leaving : row_side_leaving;
        for (uint node = row_node; node != join; node = parent[node])
            flow[node] = node < row_nodes ? flow[node] - delta : flow[node] + delta;
        for (uint node = column_node; node != join; node = parent[node])
            flow[node] = node < row_nodes ? flow[node] + delta : flow[node] - delta;
        uint const moved_root = leaves_column_side ? column_node : row_node;
        uint const new_parent = leaves_column_side ? row_node : column_node;
        moved = size[leaving], subtree_start = position[leaving], landing = position[new_parent] + 1;
        for (uint node = parent[leaving]; node != join; node = parent[node]) size[node] -= moved;
        for (uint node = new_parent; node != join; node = parent[node]) size[node] += moved;
        // Up the path, each node's old range, then its size, parent and flow once re-rooted
        uint node = moved_root, above = new_parent, carried_flow = delta, below_size = 0;
        for (;;) {
            uint const old_parent = parent[node], old_flow = flow[node], old_size = size[node];
            segments[2 * path] = position[node], segments[2 * path + 1] = position[node] + old_size, ++path;
            size[node] = moved - below_size, below_size = old_size;
            parent[node] = above, flow[node] = carried_flow;
            if (node == leaving) break;
            above = node, carried_flow = old_flow, node = old_parent;
        }
    }
    path = simd_broadcast_first(path), moved = simd_broadcast_first(moved);
    subtree_start = simd_broadcast_first(subtree_start), landing = simd_broadcast_first(landing);
    leaves_column_side = simd_broadcast_first(leaves_column_side);
    simdgroup_barrier(mem_flags::mem_device);
    // The subtree and the nodes between it and its landing trade places within one span
    bool const lands_before = landing <= subtree_start;
    uint const subtree_end = subtree_start + moved;
    uint const span_start = lands_before ? landing : subtree_start, span_end = lands_before ? subtree_end : landing;
    for (uint at = span_start + lane; at < span_end; at += 32) spare[at] = order[at];
    simdgroup_barrier(mem_flags::mem_device);
    // The new preorder of the subtree runs up the path, each node's old range less its child's
    long const shift = leaves_column_side ? -entering_cost : entering_cost;
    uint written = lands_before ? landing : landing - moved;
    for (uint index = 0; index != path; ++index) {
        uint const start = segments[2 * index], end = segments[2 * index + 1];
        uint const hole_start = index ? segments[2 * index - 2] : end, hole_end = index ? segments[2 * index - 1] : end;
        for (uint piece = 0; piece != 2; ++piece) {
            uint const from = piece ? hole_end : start, until = piece ? end : hole_start;
            for (uint offset = lane; offset < until - from; offset += 32) {
                uint const node = spare[from + offset];
                order[written + offset] = node, position[node] = written + offset;
                network.potentials[node] += shift;
            }
            written += until - from;
        }
    }
    uint const rest_start = lands_before ? landing : subtree_end, rest_end = lands_before ? subtree_start : landing;
    uint const rest_target = lands_before ? landing + moved : subtree_start;
    for (uint at = rest_start + lane; at < rest_end; at += 32) {
        uint const node = spare[at];
        order[rest_target + at - rest_start] = node, position[node] = rest_target + at - rest_start;
    }
    simdgroup_barrier(mem_flags::mem_device);
}

/** The least of a whole simdgroup's @p value , through its halves as reductions take no 64-bit
 *  type, leaving in @p index the least index among the lanes holding it. */
inline long nk_shapes_simdgroup_argmin_metal_(long value, thread uint &index) {
    int const high = int(value >> 32);
    int const least_high = simd_min(high);
    uint const least_low = simd_min(high == least_high ? uint(value) : 0xFFFFFFFFu);
    long const least = (long(least_high) << 32) | long(least_low);
    index = simd_min(value == least ? index : nk_shapes_no_node_metal_k);
    return least;
}

/** Moves @p row and @p column by @p offset arcs in row-major order, wrapping after the last row. */
inline void nk_shapes_arc_advance_f16_metal_(thread nk_shapes_network_metal_t const &network, uint offset,
                                             thread uint &row, thread uint &column) {
    column += offset;
    while (column >= network.columns) column -= network.columns, row = row + 1 == network.rows ? 0 : row + 1;
}

/** The fixed-point reduced cost of the arc @p offset arcs past @p row and @p column in row-major
 *  order. */
inline long nk_shapes_reduced_cost_f16_metal_(thread nk_shapes_network_metal_t const &network, uint row, uint column,
                                              uint offset) {
    nk_shapes_arc_advance_f16_metal_(network, offset, row, column);
    return nk_shapes_fixed_cost_f16_metal_(network, row, column) - network.potentials[row] +
           network.potentials[network.rows + column];
}

/** The gradient reduced cost of the arc @p offset arcs past @p row and @p column in row-major
 *  order. */
inline long nk_shapes_reduced_cost_gradient_f16_metal_(thread nk_shapes_network_metal_t const &network, uint row,
                                                       uint column, uint offset) {
    nk_shapes_arc_advance_f16_metal_(network, offset, row, column);
    return nk_shapes_gradient_cost_f16_metal_(network, row, column) - network.potentials[row] +
           network.potentials[network.rows + column];
}

/** The first offset below @p index past @p row and @p column whose fixed-point reduced cost lies
 *  within @p tolerance of @p least , or @p index when none does, the same on every lane. */
inline uint nk_shapes_first_tied_f16_metal_(thread nk_shapes_network_metal_t const &network, uint row, uint column,
                                            uint index, long least, float tolerance, uint lane) {
    uint tied = lane;
    while (tied < index && !(float(nk_shapes_reduced_cost_f16_metal_(network, row, column, tied) - least) < tolerance))
        tied += 32;
    return simd_min(tied < index ? tied : index);
}

/** The first offset below @p index past @p row and @p column whose gradient reduced cost lies
 *  within @p tolerance of @p least , or @p index when none does, the same on every lane. */
inline uint nk_shapes_first_tied_gradient_f16_metal_(thread nk_shapes_network_metal_t const &network, uint row,
                                                     uint column, uint index, long least, float tolerance, uint lane) {
    uint tied = lane;
    while (tied < index &&
           !(float(nk_shapes_reduced_cost_gradient_f16_metal_(network, row, column, tied) - least) < tolerance))
        tied += 32;
    return simd_min(tied < index ? tied : index);
}

/** The exact plan by the serial network simplex over the fixed-point costs from the tree in
 *  @p network : the lanes price each block of √(n × m) arcs from the cursor, the first arc within
 *  the tolerance of the block's least enters, as in serial, and the simdgroup pivots. */
inline void nk_shapes_simplex_f16_metal_(thread nk_shapes_network_metal_t const &network, uint lane) {
    uint const rows = network.rows, columns = network.columns;
    ulong const arcs = ulong(rows) * columns;
    uint block = 10, cursor_row = 0, cursor_column = 0;
    while (ulong(block) * block < arcs) ++block;
    float const tolerance = network.tolerance;
    if (lane == 0) nk_shapes_tree_potentials_f16_metal_(network);
    simdgroup_barrier(mem_flags::mem_device);
    for (;;) {
        long entering_cost = 0;
        uint entering_row = 0, entering_column = 0;
        for (ulong scanned = 0; scanned < arcs && entering_cost == 0;) {
            uint const count = uint(min(arcs - scanned, ulong(block)));
            long least = 0;
            uint index = nk_shapes_no_node_metal_k;
            for (uint offset = lane; offset < count; offset += 32) {
                long const reduced = nk_shapes_reduced_cost_f16_metal_(network, cursor_row, cursor_column, offset);
                bool const lower = reduced < least;
                least = lower ? reduced : least, index = lower ? offset : index;
            }
            least = nk_shapes_simdgroup_argmin_metal_(least, index);
            // A found arc costs below least + tolerance < 0, so entering_cost == 0 still means none
            if (float(least) < -tolerance) {
                uint const tied = nk_shapes_first_tied_f16_metal_(network, cursor_row, cursor_column, index, least,
                                                                  tolerance, lane);
                entering_cost = nk_shapes_reduced_cost_f16_metal_(network, cursor_row, cursor_column, tied);
                entering_row = cursor_row, entering_column = cursor_column;
                nk_shapes_arc_advance_f16_metal_(network, tied, entering_row, entering_column);
            }
            nk_shapes_arc_advance_f16_metal_(network, count, cursor_row, cursor_column);
            scanned += count;
        }
        if (entering_cost == 0) return;
        nk_shapes_tree_pivot_f16_metal_(network, entering_row, entering_column, entering_cost, lane);
    }
}

/** @c nk_shapes_simplex_f16_metal_ over the gradient costs of a Frank-Wolfe step, within the
 *  gradient's tolerance. */
inline void nk_shapes_simplex_gradient_f16_metal_(thread nk_shapes_network_metal_t const &network, uint lane) {
    uint const rows = network.rows, columns = network.columns;
    ulong const arcs = ulong(rows) * columns;
    uint block = 10, cursor_row = 0, cursor_column = 0;
    while (ulong(block) * block < arcs) ++block;
    float const tolerance = network.gradient_tolerance;
    if (lane == 0) nk_shapes_tree_potentials_gradient_f16_metal_(network);
    simdgroup_barrier(mem_flags::mem_device);
    for (;;) {
        long entering_cost = 0;
        uint entering_row = 0, entering_column = 0;
        for (ulong scanned = 0; scanned < arcs && entering_cost == 0;) {
            uint const count = uint(min(arcs - scanned, ulong(block)));
            long least = 0;
            uint index = nk_shapes_no_node_metal_k;
            for (uint offset = lane; offset < count; offset += 32) {
                long const reduced = nk_shapes_reduced_cost_gradient_f16_metal_(network, cursor_row, cursor_column,
                                                                                offset);
                bool const lower = reduced < least;
                least = lower ? reduced : least, index = lower ? offset : index;
            }
            least = nk_shapes_simdgroup_argmin_metal_(least, index);
            // A found arc costs below least + tolerance < 0, so entering_cost == 0 still means none
            if (float(least) < -tolerance) {
                uint const tied = nk_shapes_first_tied_gradient_f16_metal_(network, cursor_row, cursor_column, index,
                                                                           least, tolerance, lane);
                entering_cost = nk_shapes_reduced_cost_gradient_f16_metal_(network, cursor_row, cursor_column, tied);
                entering_row = cursor_row, entering_column = cursor_column;
                nk_shapes_arc_advance_f16_metal_(network, tied, entering_row, entering_column);
            }
            nk_shapes_arc_advance_f16_metal_(network, count, cursor_row, cursor_column);
            scanned += count;
        }
        if (entering_cost == 0) return;
        nk_shapes_tree_pivot_f16_metal_(network, entering_row, entering_column, entering_cost, lane);
    }
}

/** The tree's arcs as row, column and flow arrays @p plan_stride apart, as
 *  @c nk_shapes_tree_arcs_serial_ lists them. Runs on one lane. */
inline void nk_shapes_tree_plan_f16_metal_(thread nk_shapes_network_metal_t const &network, device uint *plan,
                                           uint plan_stride) {
    uint const rows = network.rows, nodes = rows + network.columns;
    for (uint node = 1; node != nodes; ++node) {
        uint const above = network.parents[node];
        plan[node - 1] = node < rows ? node : above;
        plan[plan_stride + node - 1] = (node < rows ? above : node) - rows;
        plan[2 * plan_stride + node - 1] = network.flows[node];
    }
}

/** The plan's mean cost and cross-covariance, summed in the serial order. Runs on one lane. */
inline float nk_shapes_tree_moments_f16_metal_(thread nk_shapes_network_metal_t const &network,
                                               thread float *cross_covariance) {
#pragma clang fp contract(off) reassociate(off)
    uint const rows = network.rows, columns = network.columns;
    float const mass = float(rows) * float(columns);
    float cost = 0;
    for (uint cell = 0; cell != 9; ++cell) cross_covariance[cell] = 0;
    for (uint node = 1; node != rows + columns; ++node) {
        uint const above = network.parents[node], flow = network.flows[node];
        uint const row = node < rows ? node : above, column = (node < rows ? above : node) - rows;
        cost += float(flow) * nk_shapes_point_cost_f16_metal_(network, row, column);
        if (!flow) continue;
        float const weight = float(flow) / mass;
        for (uint column_axis = 0; column_axis != 3; ++column_axis) {
            float const weighted = weight * float(network.column_axes[column_axis * network.column_stride + column]);
            for (uint row_axis = 0; row_axis != 3; ++row_axis)
                cross_covariance[column_axis * 3 + row_axis] +=
                    weighted * float(network.row_axes[row_axis * network.row_stride + row]);
        }
    }
    return cost / mass;
}

/** One flip of Wasserstein-Procrustes: exact transport alternating with the Kabsch fit of its plan
 *  while the mean cost falls, from the axis signs of @p flip . Returns the least cost, in every
 *  lane, and its @p flip_rotation of the column points. A plan beating @p parity_best replaces it
 *  in @p parity_plan unless that is null. */
inline float nk_wassersteinprocrustes_flip_f16_metal_(thread nk_shapes_network_metal_t const &network, uint flip,
                                                      uint lane, thread float *flip_rotation, device uint *parity_plan,
                                                      uint plan_stride, thread float &parity_best) {
#pragma clang fp contract(off) reassociate(off)
    float current[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    current[0] = (flip & 1) ? -1 : 1, current[4] = (flip & 2) ? -1 : 1, current[8] = (flip & 4) ? -1 : 1;
    float const flip_determinant = current[0] * current[4] * current[8];
    float best = INFINITY;
    for (uint cell = 0; cell != 9; ++cell) flip_rotation[cell] = current[cell];
    if (lane == 0) nk_shapes_tree_northwest_f16_metal_(network);
    for (;;) {
        for (uint column = lane; column < network.columns; column += 32) {
            float const x = network.column_axes[column] * network.column_factor;
            float const y = network.column_axes[network.column_stride + column] * network.column_factor;
            float const z = network.column_axes[2 * network.column_stride + column] * network.column_factor;
            for (uint axis = 0; axis != 3; ++axis)
                network.rotated_points[axis * network.points_stride + column] = current[axis * 3] * x +
                                                                                current[axis * 3 + 1] * y +
                                                                                current[axis * 3 + 2] * z;
        }
        simdgroup_barrier(mem_flags::mem_device);
        nk_shapes_simplex_f16_metal_(network, lane);
        float cost = 0, cross_covariance[9];
        if (lane == 0) cost = nk_shapes_tree_moments_f16_metal_(network, cross_covariance);
        cost = simd_broadcast_first(cost);
        if (!(cost < best)) return best;
        best = cost;
        for (uint cell = 0; cell != 9; ++cell) flip_rotation[cell] = current[cell];
        if (cost < parity_best) {
            parity_best = cost;
            if (parity_plan && lane == 0) nk_shapes_tree_plan_f16_metal_(network, parity_plan, plan_stride);
        }
        if (lane == 0) {
            float svd_left[9], svd_diagonal[9], svd_right[9];
            nk_svd3x3_f32_metal_(cross_covariance, svd_left, svd_diagonal, svd_right);
            nk_rotation_from_svd_f32_metal_(svd_left, svd_right, current);
            // Each start stays among the rotations, or among the reflections, it began with
            if (nk_det3x3_f32_metal_(current) * flip_determinant < 0) {
                svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
                nk_rotation_from_svd_f32_metal_(svd_left, svd_right, current);
            }
        }
        for (uint cell = 0; cell != 9; ++cell) current[cell] = simd_broadcast_first(current[cell]);
    }
}

/** Whether the canonical order solves the column cloud first, by points, spreads, radius and then
 *  packed bytes, as @c nk_shapes_column_first_f16_serial_ decides. */
inline bool nk_shapes_column_first_f16_metal_(device uchar const *row_packed, device uchar const *column_packed) {
    device nk_shapes_packed_header_f32_metal_t const *row_header = nk_shapes_packed_header_f16_metal_(row_packed);
    device nk_shapes_packed_header_f32_metal_t const *column_header = nk_shapes_packed_header_f16_metal_(column_packed);
    if (row_header->points != column_header->points) return column_header->points < row_header->points;
    for (uint axis = 0; axis != 3; ++axis)
        if (row_header->spreads[axis] != column_header->spreads[axis])
            return column_header->spreads[axis] < row_header->spreads[axis];
    if (row_header->max_radius != column_header->max_radius) return column_header->max_radius < row_header->max_radius;
    uint axis_stride;
    device half const *row_axes = nk_shapes_packed_axes_f16_metal_(row_packed, axis_stride);
    device half const *column_axes = nk_shapes_packed_axes_f16_metal_(column_packed, axis_stride);
    device uchar const *row_bytes = (device uchar const *)row_axes, *column_bytes = (device uchar const *)column_axes;
    uint const axis_bytes = axis_stride * 2, points_bytes = row_header->points * 2;
    for (uint axis_offset = 0; axis_offset != 3 * axis_bytes; axis_offset += axis_bytes)
        for (uint index = axis_offset; index != axis_offset + points_bytes; ++index)
            if (row_bytes[index] != column_bytes[index]) return column_bytes[index] < row_bytes[index];
    return column_header->scale < row_header->scale;
}

/** 𝑄ₐᵀ × @p inner × 𝑄ᵦ, as @c nk_shapes_rotation_f32_serial_ composes it. */
inline void nk_shapes_rotation_f16_metal_(device float const *row_frame, thread float const *inner,
                                          device float const *column_frame, thread float *rotation) {
#pragma clang fp contract(off) reassociate(off)
    float row_axes[9], column_axes[9], inner_column[9];
    nk_quaternion_to_mat3x3_f32_metal_(row_frame, row_axes);
    nk_quaternion_to_mat3x3_f32_metal_(column_frame, column_axes);
    for (uint row = 0; row != 3; ++row)
        for (uint column = 0; column != 3; ++column)
            inner_column[row * 3 + column] = inner[row * 3] * column_axes[column] +
                                             inner[row * 3 + 1] * column_axes[3 + column] +
                                             inner[row * 3 + 2] * column_axes[6 + column];
    for (uint row = 0; row != 3; ++row)
        for (uint column = 0; column != 3; ++column)
            rotation[row * 3 + column] = row_axes[row] * inner_column[column] +
                                         row_axes[3 + row] * inner_column[3 + column] +
                                         row_axes[6 + row] * inner_column[6 + column];
}

/** One transport pair of a launch, opened in canonical order, as both kernels score it. */
struct nk_shapes_transport_pair_metal_t {
    device uchar const *row_packed, *column_packed;
    ulong row, column, pair;
    uint rows, columns;
    bool swapped;
    bool finite;
};

/** Opens pair @p pair of the launch, row-major from @c pair_begin , in canonical order, finite when
 *  both packs hold only finite points and neither is above its side's most points. */
inline void nk_shapes_transport_pair_metal_(device ulong const *a_table, device ulong const *b_table,
                                            constant nk_shapes_arguments_metal_t &arguments, ulong pair,
                                            thread nk_shapes_transport_pair_metal_t &opened) {
    opened.pair = arguments.pair_begin + pair;
    opened.row = opened.pair / arguments.columns, opened.column = opened.pair % arguments.columns;
    device uchar const *a_packed = nk_shapes_pack_metal_(a_table, opened.row, nk_shapes_rows_metal_k, arguments);
    device uchar const *b_packed = nk_shapes_pack_metal_(b_table, opened.column, nk_shapes_columns_metal_k, arguments);
    opened.swapped = nk_shapes_column_first_f16_metal_(a_packed, b_packed);
    opened.row_packed = opened.swapped ? b_packed : a_packed;
    opened.column_packed = opened.swapped ? a_packed : b_packed;
    opened.rows = nk_shapes_packed_header_f16_metal_(opened.row_packed)->points;
    opened.columns = nk_shapes_packed_header_f16_metal_(opened.column_packed)->points;
    opened.finite = nk_shapes_packs_finite_f16_metal_(a_packed, b_packed) &&
                    nk_shapes_packed_header_f16_metal_(a_packed)->points <= arguments.row_points &&
                    nk_shapes_packed_header_f16_metal_(b_packed)->points <= arguments.column_points;
}

/** Stores the cost and rotation of the @p index th of a pair's @p count flips or starts at
 *  @p records , and tells whether it was the last of them to arrive at @p counter , as
 *  @c nk_shapes_record_f16_simt_ does, so that it reads every record the others left. Runs on one
 *  lane; @p records are coherent across the device, as other threadgroups read them. */
inline bool nk_shapes_record_f16_metal_(device uint *counter, device coherent(device) float *records, uint index,
                                        uint count, float cost, thread float const *rotation) {
    device coherent(device) float *record = records + index * nk_shapes_record_metal_k;
    record[0] = cost;
    for (uint cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];
    // Metal's atomics are relaxed, so device-scope fences order the records around the count
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    bool const last = atomic_fetch_add_explicit((device atomic_uint *)counter, 1u, memory_order_relaxed) == count - 1;
    if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return last;
}

/** Zeroes both arrival counters of every pair of the launch, dispatched before the transport
 *  kernels it serves on the same serial encoder, whose dispatches run in order. */
kernel void nk_shapes_arrivals_reset_metal_kernel_(constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]],
                                                   device uchar *workspace [[buffer(5)]],
                                                   uint thread_index [[thread_position_in_grid]],
                                                   uint threads [[threads_per_grid]]) {
    for (ulong pair = thread_index; pair < arguments.pair_end - arguments.pair_begin; pair += threads) {
        device atomic_uint *counters = (device atomic_uint *)(workspace + pair * arguments.head_bytes);
        atomic_store_explicit(counters, 0u, memory_order_relaxed);
        atomic_store_explicit(counters + 1, 0u, memory_order_relaxed);
    }
}

/** Writes a pair's distance and its rotation, back in the caller's order. Runs on one lane. */
inline void nk_shapes_write_transport_metal_(device uchar *results, device float *rotations,
                                             constant nk_shapes_arguments_metal_t &arguments,
                                             thread nk_shapes_transport_pair_metal_t const &opened, float distance,
                                             thread float const *inner) {
#pragma clang fp contract(off) reassociate(off)
    // A non-finite coordinate propagates as NaN, and the distance moves off the row cloud's unit
    bool const finite = opened.finite;
    device float *results_row = (device float *)(results + opened.row * arguments.results_stride);
    results_row[opened.column] = finite ? distance * nk_shapes_unit_f16_metal_(opened.row_packed) : NAN;
    if (!arguments.rotations) return;
    float pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (opened.rows && opened.columns)
        nk_shapes_rotation_f16_metal_(nk_shapes_packed_header_f16_metal_(opened.row_packed)->frame, inner,
                                      nk_shapes_packed_header_f16_metal_(opened.column_packed)->frame, pair_rotation);
    device float *pair_output = rotations + (opened.row * arguments.columns + opened.column) * 9;
    for (uint cell = 0; cell != 9; ++cell)
        pair_output[cell] = finite ? pair_rotation[opened.swapped ? cell % 3 * 3 + cell / 3 : cell] : NAN;
}

/** Solves flips @p rank , @p rank + @p simdgroups , … of a pair of F16 packs on one simdgroup, over
 *  its own @p scratch of @c nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_ bytes for
 *  the larger cloud. When @p records is set, lane 0 leaves each flip's cost and rotation at records
 *  + flip × @c nk_shapes_record_metal_k . Every lane returns the least cost over its flips. An
 *  empty pair solves nothing and still records each of its flips. */
inline float nk_wassersteinprocrustes_flips_simdgroup_packed_f16_metal_(device uchar const *a_packed,
                                                                        device uchar const *b_packed,
                                                                        device void *scratch,
                                                                        threadgroup float *records, uint rank,
                                                                        uint simdgroups, uint lane) {
    bool const swapped = nk_shapes_column_first_f16_metal_(a_packed, b_packed);
    device uchar const *row_packed = swapped ? b_packed : a_packed, *column_packed = swapped ? a_packed : b_packed;
    uint const rows = nk_shapes_packed_header_f16_metal_(row_packed)->points;
    uint const columns = nk_shapes_packed_header_f16_metal_(column_packed)->points;
    // One point's share of nk_shapes_transport_tolerance_, 2 × 2⁻⁵¹, as the launcher passes it
    nk_shapes_network_metal_t const network = nk_shapes_network_f16_metal_((device uchar *)scratch, max(rows, columns),
                                                                           row_packed, column_packed, 0x1p-50f);
    bool const finite = nk_shapes_packs_finite_f16_metal_(row_packed, column_packed);
    float best = INFINITY, parity_best = INFINITY;
    for (uint flip = rank; flip < 8; flip += simdgroups) {
        // A non-finite pair's NaN cost compares with nothing, so no start reads an unwritten plan
        float cost = !finite ? NAN : rows == columns ? 0 : INFINITY, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (finite && rows && columns)
            cost = nk_wassersteinprocrustes_flip_f16_metal_(network, flip, lane, rotation, nullptr, 0, parity_best);
        if (records && lane == 0) {
            threadgroup float *record = records + flip * nk_shapes_record_metal_k;
            record[0] = cost;
            for (uint cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];
        }
        best = cost < best ? cost : best;
    }
    return best;
}

/** The Wasserstein-Procrustes distance between two packs of F16 points on @p simdgroups simdgroups,
 *  1 or every simdgroup of the threadgroup, simdgroup @p rank solving flips @p rank , @p rank +
 *  @p simdgroups , … over its own @p scratch of
 *  @c nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_ bytes for the larger cloud on an
 *  8-byte boundary. Several simdgroups share the threadgroup's @p records of 8 ×
 *  @c nk_shapes_record_metal_k floats, which may be null for one, and which, when set, then hold
 *  each flip's cost and rotation. Every lane of every simdgroup returns the distance. */
inline float nk_wassersteinprocrustes_simdgroup_packed_f16_metal_(device uchar const *a_packed,
                                                                  device uchar const *b_packed, device void *scratch,
                                                                  threadgroup float *records, uint rank,
                                                                  uint simdgroups, uint lane) {
    if (!nk_shapes_packs_finite_f16_metal_(a_packed, b_packed)) return NAN;
    float const unit = nk_shapes_unit_f16_metal_(nk_shapes_column_first_f16_metal_(a_packed, b_packed) ? b_packed
                                                                                                       : a_packed);
    float best = nk_wassersteinprocrustes_flips_simdgroup_packed_f16_metal_(a_packed, b_packed, scratch, records, rank,
                                                                            simdgroups, lane);
    if (simdgroups == 1) {
        // Lane 0 wrote the records, which a caller may read on any lane
        simdgroup_barrier(mem_flags::mem_threadgroup);
        return unit * precise::sqrt(best);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    best = records[0];
    for (uint flip = 1; flip != 8; ++flip) {
        float const cost = records[flip * nk_shapes_record_metal_k];
        best = cost < best ? cost : best;
    }
    // No simdgroup records its next pair before every one has read these
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return unit * precise::sqrt(best);
}

/*  Each launch's workspace opens with a head per pair, @c head_bytes apart: its flip and start
 *  arrival counters, 8 flip records, 3 start records, then for Gromov-Wasserstein 8 flip plans. A
 *  slot per simdgroup follows, and every simdgroup of a threadgroup pulls its own items. */
kernel void nk_wassersteinprocrustes_packed_f16_metal_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], device uchar *workspace [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const pairs = arguments.pair_end - arguments.pair_begin;
    ulong const first = ulong(group) * simdgroups + simdgroup, stride = ulong(groups) * simdgroups;
    device uchar *slot = workspace + pairs * arguments.head_bytes + first * arguments.slot_bytes;
    for (ulong item = first; item < 8 * pairs; item += stride) {
        nk_shapes_transport_pair_metal_t opened;
        nk_shapes_transport_pair_metal_(a_table, b_table, arguments, item >> 3, opened);
        uint const flip = uint(item & 7);
        device uint *head = (device uint *)(workspace + (item >> 3) * arguments.head_bytes);
        device coherent(device) float *records = (device coherent(device) float *)(head + 2);
        // A non-finite pair's NaN cost compares with nothing, so no start reads an unwritten plan
        bool const finite = opened.finite;
        float cost = !finite ? NAN : opened.rows == opened.columns ? 0 : INFINITY;
        float rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (finite && opened.rows && opened.columns) {
            float parity_best = INFINITY;
            // One point's share of nk_shapes_transport_tolerance_, 2 × 2⁻⁵¹
            nk_shapes_network_metal_t const network = nk_shapes_network_f16_metal_(
                slot, max(opened.rows, opened.columns), opened.row_packed, opened.column_packed, 0x1p-50f);
            cost = nk_wassersteinprocrustes_flip_f16_metal_(network, flip, lane, rotation, nullptr, 0, parity_best);
        }
        if (lane != 0 || !nk_shapes_record_f16_metal_(head, records, flip, 8, cost, rotation)) continue;
        uint best_flip = 0;
        for (uint other = 1; other != 8; ++other)
            if (records[other * nk_shapes_record_metal_k] < records[best_flip * nk_shapes_record_metal_k])
                best_flip = other;
        float inner[9];
        for (uint cell = 0; cell != 9; ++cell) inner[cell] = records[best_flip * nk_shapes_record_metal_k + 1 + cell];
        nk_shapes_write_transport_metal_(results, rotations, arguments, opened,
                                         precise::sqrt(records[best_flip * nk_shapes_record_metal_k]), inner);
    }
}

#pragma endregion Transport

/*  Gromov-Wasserstein in fixed point: distances within each cloud round to 𝐵 bits, so the gradient
 *  Σ flow × Dx × Dy over a plan is an exact 62-bit integer. A Frank-Wolfe step mixes gradients in
 *  32-bit fractions, and the transport over them shifts down to the bits the simplex sums. The
 *  line search reads exact differences of scores in F32, as only the step comes out of it. */
#pragma region Gromov Wasserstein

/** One simdgroup's Gromov-Wasserstein matrices in its slot: the plan's gradient, a vertex's
 *  gradient and the sparse product by Dy it passes through, the distances within each cloud, the
 *  dense plan, and the best proper and improper plans as row, column and flow arrays
 *  @c plan_stride apart. */
struct nk_shapes_gromov_metal_t {
    device long *gradient, *vertex_gradient, *partial_gradient;
    device uint *row_distances, *column_distances;
    device float *plan;
    device uint *proper_plan, *improper_plan;
    uint plan_stride, rows, columns, gradient_shift;
    float distance_scale;
};

/** The matrices of one pair past the transport state of @p network , with the fixed-point scales
 *  of its clouds. */
inline nk_shapes_gromov_metal_t nk_shapes_gromov_f16_metal_(uint largest, thread nk_shapes_network_metal_t &network,
                                                            device uchar const *row_packed,
                                                            device uchar const *column_packed) {
    nk_shapes_gromov_metal_t gromov;
    uint const nodes = 2 * largest, cells_capacity = largest * largest;
    uint const rows = network.rows, columns = network.columns, cells = rows * columns;
    gromov.gradient = (device long *)(network.rotated_points + nk::round_up_to_multiple(3 * largest, 2u));
    gromov.vertex_gradient = gromov.gradient + cells_capacity;
    gromov.partial_gradient = gromov.gradient + 2 * cells_capacity;
    gromov.row_distances = (device uint *)(gromov.gradient + 3 * cells_capacity);
    gromov.column_distances = gromov.row_distances + cells_capacity;
    gromov.plan = (device float *)(gromov.column_distances + cells_capacity);
    gromov.proper_plan = (device uint *)(gromov.plan + cells_capacity);
    gromov.improper_plan = gromov.proper_plan + 3 * nodes;
    gromov.plan_stride = nodes, gromov.rows = rows, gromov.columns = columns;
    // Sums over the n², m² or n × m cells of squared 𝐵-bit distances then fit 62 bits
    uint const larger = max(rows, columns), squared = larger * larger, cell_bits = 32 - clz(max(squared - 1, 1u));
    uint const distance_bits = min((62 - cell_bits) / 2, 24u), mass_bits = 32 - clz(max(cells - 1, 1u));
    uint const solver_bits = min(42u, 62 - cell_bits), gradient_bits = 2 * distance_bits + mass_bits;
    float const reach = 2 * fmax(nk_shapes_packed_header_f16_metal_(row_packed)->max_radius,
                                 nk_shapes_packed_header_f16_metal_(column_packed)->max_radius * network.column_factor);
    int const reach_exponent = int((as_type<uint>(reach) >> 23) & 0xFF) - 126;
    gromov.distance_scale = as_type<float>(uint(clamp(127 + int(distance_bits) - reach_exponent, 1, 254)) << 23);
    gromov.gradient_shift = gradient_bits > solver_bits ? gradient_bits - solver_bits : 0;
    network.gradient = gromov.gradient, network.gradient_shift = gromov.gradient_shift;
    // The pair's tolerance per unit of flow, on the shifted gradient's scale
    network.gradient_tolerance = ldexp(
        network.tolerance / network.cost_scale * float(cells) * gromov.distance_scale * gromov.distance_scale,
        -int(gromov.gradient_shift));
    return gromov;
}

/** The distances within a cloud in fixed point, on one lane's rows each. */
inline void nk_shapes_distances_f16_metal_(device half const *axes, uint stride, uint count, float distance_scale,
                                           device uint *distances, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    for (uint first = lane; first < count; first += 32)
        for (uint second = 0; second != count; ++second) {
            float const delta_x = float(axes[first]) - float(axes[second]);
            float const delta_y = float(axes[stride + first]) - float(axes[stride + second]);
            float const delta_z = float(axes[2 * stride + first]) - float(axes[2 * stride + second]);
            float const squares = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
            distances[first * count + second] = uint(rint(precise::sqrt(squares) * distance_scale));
        }
}

/** Σ Dᵢⱼ² / count² of one cloud's distances. Runs on one lane. */
inline long nk_shapes_distance_spread_f16_metal_(device uint const *distances, uint count) {
    long spread = 0;
    for (uint cell = 0; cell != count * count; ++cell) spread += long(distances[cell]) * long(distances[cell]);
    return spread / (long(count) * long(count));
}

/** Dx × V × Dy of the plan @p arcs into @p target : each lane's columns of the sparse product by
 *  Dy, then of the dense one by Dx, in sums of flow × Dx × Dy. */
inline void nk_shapes_distance_gradient_f16_metal_(thread nk_shapes_gromov_metal_t const &gromov,
                                                   device uint const *arcs, device long *target, uint lane) {
    uint const rows = gromov.rows, columns = gromov.columns, arcs_count = rows + columns - 1;
    uint const plan_stride = gromov.plan_stride;
    device long *partial = gromov.partial_gradient;
    for (uint column = lane; column < columns; column += 32) {
        for (uint row = 0; row != rows; ++row) partial[row * columns + column] = 0;
        for (uint arc = 0; arc != arcs_count; ++arc)
            partial[arcs[arc] * columns + column] +=
                long(arcs[2 * plan_stride + arc]) *
                long(gromov.column_distances[arcs[plan_stride + arc] * columns + column]);
    }
    simdgroup_barrier(mem_flags::mem_device);
    for (uint column = lane; column < columns; column += 32)
        for (uint row = 0; row != rows; ++row) {
            long sum = 0;
            for (uint other = 0; other != rows; ++other)
                sum += long(gromov.row_distances[row * rows + other]) * partial[other * columns + column];
            target[row * columns + column] = sum;
        }
    simdgroup_barrier(mem_flags::mem_device);
}

/** The inner product of @p matrix with the plan @p arcs , in flows over the simplex's fixed point.
 *  Runs on one lane. */
inline long nk_shapes_plan_score_f16_metal_(thread nk_shapes_gromov_metal_t const &gromov, device long const *matrix,
                                            device uint const *arcs) {
    uint const plan_stride = gromov.plan_stride;
    long score = 0;
    for (uint arc = 0; arc != gromov.rows + gromov.columns - 1; ++arc)
        score += long(arcs[2 * plan_stride + arc]) *
                 (matrix[arcs[arc] * gromov.columns + arcs[plan_stride + arc]] >> gromov.gradient_shift);
    return score;
}

/** Loads the dense plan and gradient from the arcs of @p start_plan , returning ⟨G, P⟩ on the
 *  first lane. */
inline long nk_shapes_plan_start_f16_metal_(thread nk_shapes_gromov_metal_t const &gromov,
                                            device uint const *start_plan, uint lane) {
    uint const plan_stride = gromov.plan_stride, columns = gromov.columns, cells = gromov.rows * columns;
    nk_shapes_distance_gradient_f16_metal_(gromov, start_plan, gromov.gradient, lane);
    long score = 0;
    if (lane == 0) {
        for (uint cell = 0; cell != cells; ++cell) gromov.plan[cell] = 0;
        for (uint arc = 0; arc != gromov.rows + columns - 1; ++arc)
            gromov.plan[start_plan[arc] * columns + start_plan[plan_stride + arc]] =
                float(start_plan[2 * plan_stride + arc]) / float(cells);
        score = nk_shapes_plan_score_f16_metal_(gromov, gromov.gradient, start_plan);
    }
    simdgroup_barrier(mem_flags::mem_device);
    return score;
}

/** Loads the product plan, whose gradient is the outer product of the two matrices' row sums,
 *  returning ⟨G, P⟩ on the lane that runs it. Runs on one lane. */
inline long nk_shapes_product_plan_f16_metal_(thread nk_shapes_gromov_metal_t const &gromov) {
    uint const rows = gromov.rows, columns = gromov.columns;
    float const weight = 1.0f / float(rows * columns);
    long score = 0;
    for (uint column = 0; column != columns; ++column) {
        long column_sum = 0;
        for (uint other = 0; other != columns; ++other)
            column_sum += long(gromov.column_distances[other * columns + column]);
        gromov.partial_gradient[column] = column_sum;
    }
    for (uint row = 0; row != rows; ++row) {
        long row_sum = 0;
        for (uint other = 0; other != rows; ++other) row_sum += long(gromov.row_distances[row * rows + other]);
        for (uint column = 0; column != columns; ++column) {
            long const cell = row_sum * gromov.partial_gradient[column];
            gromov.plan[row * columns + column] = weight, gromov.gradient[row * columns + column] = cell;
            score += cell >> gromov.gradient_shift;
        }
    }
    return score;
}

/** @p value × @p fraction / 2³², with @p fraction at most 2³². */
inline ulong nk_shapes_mix_metal_(ulong value, ulong fraction) {
    return (value >> 32) * fraction + (((value & 0xFFFFFFFFul) * fraction) >> 32);
}

/** Moves the gradient, the dense plan and ⟨G, P⟩ a Frank-Wolfe step toward @p arcs , a step of
 *  @p step_fraction / 2³². ⟨V, G⟩ = ⟨P, Gᵥ⟩, as Dx and Dy are symmetric, so the score needs no sum
 *  over the cells. */
inline long nk_shapes_plan_step_f16_metal_(thread nk_shapes_gromov_metal_t const &gromov, device uint const *arcs,
                                           ulong step_fraction, long plan_score, long vertex_score,
                                           long vertex_curvature, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    uint const columns = gromov.columns, cells = gromov.rows * columns, plan_stride = gromov.plan_stride;
    ulong const keep_fraction = (ulong(1) << 32) - step_fraction;
    float const keep = float(keep_fraction) * 0x1p-32f, step = float(step_fraction) * 0x1p-32f;
    for (uint cell = lane; cell < cells; cell += 32) {
        gromov.gradient[cell] = long(nk_shapes_mix_metal_(ulong(gromov.gradient[cell]), keep_fraction) +
                                     nk_shapes_mix_metal_(ulong(gromov.vertex_gradient[cell]), step_fraction));
        gromov.plan[cell] *= keep;
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0) {
        for (uint arc = 0; arc != gromov.rows + columns - 1; ++arc)
            gromov.plan[arcs[arc] * columns + arcs[plan_stride + arc]] += step * (float(arcs[2 * plan_stride + arc]) /
                                                                                  float(cells));
        ulong const towards = nk_shapes_mix_metal_(ulong(plan_score), keep_fraction) +
                              nk_shapes_mix_metal_(ulong(vertex_score), step_fraction);
        ulong const away = nk_shapes_mix_metal_(ulong(vertex_score), keep_fraction) +
                           nk_shapes_mix_metal_(ulong(vertex_curvature), step_fraction);
        plan_score = long(nk_shapes_mix_metal_(towards, keep_fraction) + nk_shapes_mix_metal_(away, step_fraction));
    }
    simdgroup_barrier(mem_flags::mem_device);
    return plan_score;
}

/** Frank-Wolfe from the start in @p gromov : up to 32 steps toward exact transport vertices with
 *  closed-form line searches, until the gap in loss units is within the pair's tolerance, as the
 *  serial solver takes them. Returns ⟨G, P⟩ on the first lane. */
inline long nk_shapes_frank_wolfe_f16_metal_(thread nk_shapes_network_metal_t const &network,
                                             thread nk_shapes_gromov_metal_t const &gromov, long plan_score,
                                             uint lane) {
#pragma clang fp contract(off) reassociate(off)
    device uint *plan_vertex = gromov.proper_plan;
    if (lane == 0) nk_shapes_tree_northwest_f16_metal_(network);
    for (uint step_index = 0; step_index != 32; ++step_index) {
        nk_shapes_simplex_gradient_f16_metal_(network, lane);
        if (lane == 0) nk_shapes_tree_plan_f16_metal_(network, plan_vertex, gromov.plan_stride);
        simdgroup_barrier(mem_flags::mem_device);
        nk_shapes_distance_gradient_f16_metal_(gromov, plan_vertex, gromov.vertex_gradient, lane);
        long vertex_score = 0, vertex_curvature = 0;
        if (lane == 0) {
            vertex_score = nk_shapes_plan_score_f16_metal_(gromov, gromov.gradient, plan_vertex);
            vertex_curvature = nk_shapes_plan_score_f16_metal_(gromov, gromov.vertex_gradient, plan_vertex);
        }
        float const slope = simd_broadcast_first(float(vertex_score - plan_score));
        if (4 * slope <= network.gradient_tolerance * float(gromov.rows * gromov.columns)) break;
        float const curvature = simd_broadcast_first(float(vertex_curvature - 2 * vertex_score + plan_score));
        float const quadratic = -2 * curvature, linear = -4 * slope;
        float step = quadratic + linear < 0 ? 1 : 0;
        if (quadratic > 0) step = clamp(-linear / (2 * quadratic), 0.0f, 1.0f);
        ulong const step_fraction = ulong(step * 0x1p32f);
        if (!step_fraction) break;
        plan_score = nk_shapes_plan_step_f16_metal_(gromov, plan_vertex, step_fraction, plan_score, vertex_score,
                                                    vertex_curvature, lane);
    }
    return plan_score;
}

/** The orthogonal Procrustes fit of the dense plan, with the determinant's sign moved into V to fit
 *  over O(3) as the serial fit takes it. Left in @p rotation in every lane. */
inline void nk_shapes_plan_fit_f16_metal_(thread nk_shapes_network_metal_t const &network,
                                          thread nk_shapes_gromov_metal_t const &gromov, uint lane,
                                          thread float *rotation) {
#pragma clang fp contract(off) reassociate(off)
    uint const rows = gromov.rows, columns = gromov.columns;
    float cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (uint column = lane; column < columns; column += 32) {
        float const column_point[3] = {network.column_axes[column], network.column_axes[network.column_stride + column],
                                       network.column_axes[2 * network.column_stride + column]};
        for (uint row = 0; row != rows; ++row) {
            float const row_point[3] = {network.row_axes[row], network.row_axes[network.row_stride + row],
                                        network.row_axes[2 * network.row_stride + row]};
            float const weight = gromov.plan[row * columns + column];
            for (uint column_axis = 0; column_axis != 3; ++column_axis) {
                float const weighted = weight * column_point[column_axis];
                for (uint row_axis = 0; row_axis != 3; ++row_axis)
                    cross_covariance[column_axis * 3 + row_axis] += weighted * row_point[row_axis];
            }
        }
    }
    for (uint cell = 0; cell != 9; ++cell) cross_covariance[cell] = simd_sum(cross_covariance[cell]);
    float svd_left[9], svd_diagonal[9], svd_right[9];
    nk_svd3x3_f32_metal_(cross_covariance, svd_left, svd_diagonal, svd_right);
    // The McAdams factors are proper, so det H's sign moves into V to fit over O(3)
    if (nk_det3x3_f32_metal_(cross_covariance) < 0)
        svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
    nk_rotation_from_svd_f32_metal_(svd_left, svd_right, rotation);
}

/** The Frank-Wolfe starts simdgroup @p rank owns, by @p start_ranks , of a pair whose flips are
 *  solved: start 0 from the best proper plan at @p proper_plan , 1 from the best improper one at
 *  @p improper_plan , with their flips' costs in @p kept_costs , and 2 from the product plan.
 *  Leaves each owned start's loss and fit in @p starts , @c nk_shapes_record_metal_k floats apart,
 *  unless that is null and no fit is kept, and returns the least of those losses in every lane. */
inline float nk_gromovwassersteins_starts_f16_metal_(thread nk_shapes_network_metal_t const &network,
                                                     thread nk_shapes_gromov_metal_t const &gromov,
                                                     device uint const *proper_plan, device uint const *improper_plan,
                                                     thread float const *kept_costs, thread uint const *start_ranks,
                                                     uint rank, uint lane, thread float *starts) {
#pragma clang fp contract(off) reassociate(off)
    uint const rows = gromov.rows, columns = gromov.columns, cells = rows * columns;
    // Costs that compare with nothing, as points past the f16 range or NaN give, leave no start
    bool const startable = rows && columns && (kept_costs[0] < INFINITY || kept_costs[1] < INFINITY);
    long spreads = 0;
    if (startable && (start_ranks[0] == rank || start_ranks[1] == rank || start_ranks[2] == rank)) {
        simdgroup_barrier(mem_flags::mem_device);
        nk_shapes_distances_f16_metal_(network.row_axes, network.row_stride, rows, gromov.distance_scale,
                                       gromov.row_distances, lane);
        nk_shapes_distances_f16_metal_(network.column_axes, network.column_stride, columns,
                                       gromov.distance_scale * network.column_factor, gromov.column_distances, lane);
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0)
            spreads = nk_shapes_distance_spread_f16_metal_(gromov.row_distances, rows) +
                      nk_shapes_distance_spread_f16_metal_(gromov.column_distances, columns);
    }
    float best = INFINITY;
    for (uint start = 0; start != 3; ++start) {
        if (start_ranks[start] != rank) continue;
        float loss = INFINITY, fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        // A kind whose flips kept no finite cost wrote no plan to start from
        if (startable && (start == 2 || kept_costs[start] < INFINITY)) {
            long plan_score = 0;
            if (start != 2)
                plan_score = nk_shapes_plan_start_f16_metal_(gromov, start ? improper_plan : proper_plan, lane);
            else if (lane == 0) plan_score = nk_shapes_product_plan_f16_metal_(gromov);
            simdgroup_barrier(mem_flags::mem_device);
            plan_score = nk_shapes_frank_wolfe_f16_metal_(network, gromov, plan_score, lane);
            if (lane == 0) {
                long const mean_score = ((plan_score / long(cells)) << gromov.gradient_shift) / long(cells);
                loss = float(spreads - 2 * mean_score) / (gromov.distance_scale * gromov.distance_scale);
            }
            loss = simd_broadcast_first(loss);
            if (starts) nk_shapes_plan_fit_f16_metal_(network, gromov, lane, fit);
        }
        best = loss < best ? loss : best;
        if (!starts) continue;
        starts[start * nk_shapes_record_metal_k] = loss;
        for (uint cell = 0; cell != 9; ++cell) starts[start * nk_shapes_record_metal_k + 1 + cell] = fit[cell];
    }
    return best;
}

/** The Gromov-Wasserstein distance between two packs of F16 points on @p simdgroups simdgroups, 1
 *  or every simdgroup of the threadgroup, simdgroup @p rank solving flips @p rank , @p rank +
 *  @p simdgroups , … over its own @p scratch of
 *  @c nk_gromovwassersteins_simdgroup_scratch_bytes_f16_metal_ bytes for the larger cloud on an
 *  8-byte boundary, where it keeps its best proper and improper plans. Frank-Wolfe starts from the
 *  best proper plan and the best improper one on the simdgroups that solved them, and from the
 *  product plan on simdgroup 2 % @p simdgroups . Several simdgroups share the threadgroup's
 *  @p records of 11 × @c nk_shapes_record_metal_k floats, which may be null for one, and which,
 *  when set, then hold each flip's cost and rotation, then each start's loss and fit. Every lane
 *  returns the distance. */
inline float nk_gromovwassersteins_simdgroup_packed_f16_metal_(device uchar const *a_packed,
                                                               device uchar const *b_packed, device void *scratch,
                                                               threadgroup float *records, uint rank, uint simdgroups,
                                                               uint lane) {
    bool const swapped = nk_shapes_column_first_f16_metal_(a_packed, b_packed);
    device uchar const *row_packed = swapped ? b_packed : a_packed, *column_packed = swapped ? a_packed : b_packed;
    uint const rows = nk_shapes_packed_header_f16_metal_(row_packed)->points;
    uint const columns = nk_shapes_packed_header_f16_metal_(column_packed)->points;
    device uchar *slot = (device uchar *)scratch;
    uint const largest = max(rows, columns);
    // One point's share of nk_shapes_transport_tolerance_, 2 × 2⁻⁵¹, as the launcher passes it
    nk_shapes_network_metal_t network = nk_shapes_network_f16_metal_(slot, largest, row_packed, column_packed,
                                                                     0x1p-50f);
    nk_shapes_gromov_metal_t const gromov = nk_shapes_gromov_f16_metal_(largest, network, row_packed, column_packed);
    bool const finite = nk_shapes_packs_finite_f16_metal_(row_packed, column_packed);
    float kept_costs[2] = {INFINITY, INFINITY};
    for (uint flip = rank; flip < 8; flip += simdgroups) {
        uint const mirrored = popcount(flip) & 1;
        // A non-finite pair's NaN cost compares with nothing, so no start reads an unwritten plan
        float cost = !finite ? NAN : rows == columns ? 0 : INFINITY, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (finite && rows && columns)
            cost = nk_wassersteinprocrustes_flip_f16_metal_(network, flip, lane, rotation,
                                                            mirrored ? gromov.improper_plan : gromov.proper_plan,
                                                            gromov.plan_stride, kept_costs[mirrored]);
        if (records && lane == 0) {
            threadgroup float *record = records + flip * nk_shapes_record_metal_k;
            record[0] = cost;
            for (uint cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];
        }
    }
    uint start_ranks[3] = {0, 0, 0};
    if (simdgroups > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each kind's first least flip, whose solver kept the very plan a single simdgroup keeps
        uint start_flips[2] = {8, 8};
        for (uint flip = 0; flip != 8; ++flip) {
            uint const mirrored = popcount(flip) & 1;
            if (start_flips[mirrored] == 8 ||
                records[flip * nk_shapes_record_metal_k] < records[start_flips[mirrored] * nk_shapes_record_metal_k])
                start_flips[mirrored] = flip;
        }
        for (uint start = 0; start != 2; ++start)
            kept_costs[start] = records[start_flips[start] * nk_shapes_record_metal_k],
            start_ranks[start] = start_flips[start] % simdgroups;
        start_ranks[2] = 2 % simdgroups;
    }
    float starts[3 * nk_shapes_record_metal_k];
    float best = nk_gromovwassersteins_starts_f16_metal_(network, gromov, gromov.proper_plan, gromov.improper_plan,
                                                         kept_costs, start_ranks, rank, lane,
                                                         records ? starts : nullptr);
    // Every lane holds the same losses and fits, so lanes split the owned starts' cells
    for (uint cell = lane; records && cell < 3 * nk_shapes_record_metal_k; cell += 32)
        if (start_ranks[cell / nk_shapes_record_metal_k] == rank)
            records[8 * nk_shapes_record_metal_k + cell] = starts[cell];
    if (simdgroups == 1) {
        // The lanes wrote the records apart, and a caller may read them on any lane
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        best = INFINITY;
        for (uint start = 0; start != 3; ++start) {
            float const loss = records[(8 + start) * nk_shapes_record_metal_k];
            best = loss < best ? loss : best;
        }
        // No simdgroup records its next pair before every one has read these
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!finite) return NAN;
    if (!rows || !columns) return rows == columns ? 0 : INFINITY;
    return nk_shapes_unit_f16_metal_(row_packed) * precise::sqrt(best < 0 ? 0 : best) / 2;
}

/** The flips of Gromov-Wasserstein, one item per simdgroup, each leaving its record and best plan
 *  in its pair's head for @c nk_gromovwassersteins_packed_f16_metal_kernel_ , dispatched next. */
kernel void nk_gromovwassersteins_flips_packed_f16_metal_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], device uchar *workspace [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const pairs = arguments.pair_end - arguments.pair_begin;
    ulong const first = ulong(group) * simdgroups + simdgroup, stride = ulong(groups) * simdgroups;
    device uchar *slot = workspace + pairs * arguments.head_bytes + first * arguments.slot_bytes;
    for (ulong item = first; item < 8 * pairs; item += stride) {
        nk_shapes_transport_pair_metal_t opened;
        nk_shapes_transport_pair_metal_(a_table, b_table, arguments, item >> 3, opened);
        uint const flip = uint(item & 7);
        device uint *head = (device uint *)(workspace + (item >> 3) * arguments.head_bytes);
        // A non-finite pair's NaN cost compares with nothing, so no start reads an unwritten plan
        bool const finite = opened.finite;
        float cost = !finite ? NAN : opened.rows == opened.columns ? 0 : INFINITY;
        float rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (finite && opened.rows && opened.columns) {
            uint const largest = max(opened.rows, opened.columns);
            float parity_best = INFINITY;
            // One point's share of nk_shapes_transport_tolerance_, 2 × 2⁻⁵¹
            nk_shapes_network_metal_t const network = nk_shapes_network_f16_metal_(slot, largest, opened.row_packed,
                                                                                   opened.column_packed, 0x1p-50f);
            device uint *plans = head + 2 + 11 * nk_shapes_record_metal_k;
            cost = nk_wassersteinprocrustes_flip_f16_metal_(network, flip, lane, rotation,
                                                            plans + flip * 3 * 2 * largest, 2 * largest, parity_best);
        }
        // The starts dispatch runs after this one, so the records need no arrival
        if (lane != 0) continue;
        device float *record = (device float *)(head + 2) + flip * nk_shapes_record_metal_k;
        record[0] = cost;
        for (uint cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];
    }
}

/** The 3 Frank-Wolfe starts of Gromov-Wasserstein, one item per simdgroup, after
 *  @c nk_gromovwassersteins_flips_packed_f16_metal_kernel_ left every flip's record and plan in its
 *  pair's head; the last start of a pair to arrive finishes it. */
kernel void nk_gromovwassersteins_packed_f16_metal_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], device uchar *workspace [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const pairs = arguments.pair_end - arguments.pair_begin;
    ulong const first = ulong(group) * simdgroups + simdgroup, stride = ulong(groups) * simdgroups;
    device uchar *slot = workspace + pairs * arguments.head_bytes + first * arguments.slot_bytes;
    for (ulong item = first; item < 3 * pairs; item += stride) {
        nk_shapes_transport_pair_metal_t opened;
        nk_shapes_transport_pair_metal_(a_table, b_table, arguments, item / 3, opened);
        uint const start = uint(item % 3), largest = max(opened.rows, opened.columns);
        device uint *head = (device uint *)(workspace + (item / 3) * arguments.head_bytes);
        device coherent(device) float *records = (device coherent(device) float *)(head + 2);
        // The flips dispatch that wrote the plans ran before this one, so they need no coherence
        device uint const *plans = head + 2 + 11 * nk_shapes_record_metal_k;
        // One point's share of nk_shapes_transport_tolerance_, 2 × 2⁻⁵¹
        nk_shapes_network_metal_t network = nk_shapes_network_f16_metal_(slot, largest, opened.row_packed,
                                                                         opened.column_packed, 0x1p-50f);
        nk_shapes_gromov_metal_t const gromov = nk_shapes_gromov_f16_metal_(largest, network, opened.row_packed,
                                                                            opened.column_packed);
        // Each kind's first least flip, whose plan a single simdgroup keeps
        uint start_flips[2] = {8, 8};
        for (uint flip = 0; flip != 8; ++flip) {
            uint const mirrored = popcount(flip) & 1;
            if (start_flips[mirrored] == 8 ||
                records[flip * nk_shapes_record_metal_k] < records[start_flips[mirrored] * nk_shapes_record_metal_k])
                start_flips[mirrored] = flip;
        }
        float const kept_costs[2] = {records[start_flips[0] * nk_shapes_record_metal_k],
                                     records[start_flips[1] * nk_shapes_record_metal_k]};
        uint start_ranks[3] = {1, 1, 1};
        start_ranks[start] = 0;
        float starts[3 * nk_shapes_record_metal_k];
        nk_gromovwassersteins_starts_f16_metal_(network, gromov, plans + start_flips[0] * 3 * gromov.plan_stride,
                                                plans + start_flips[1] * 3 * gromov.plan_stride, kept_costs,
                                                start_ranks, 0, lane, starts);
        thread float const *started = starts + start * nk_shapes_record_metal_k;
        if (lane != 0 || !nk_shapes_record_f16_metal_(head + 1, records + 8 * nk_shapes_record_metal_k, start, 3,
                                                      started[0], started + 1))
            continue;
        // The best flip's rotation stands when no start's loss is finite, as one simdgroup kept it
        uint best_record = 0;
        for (uint flip = 1; flip != 8; ++flip)
            if (records[flip * nk_shapes_record_metal_k] < records[best_record * nk_shapes_record_metal_k])
                best_record = flip;
        float least = INFINITY;
        for (uint other = 8; other != 11; ++other)
            if (records[other * nk_shapes_record_metal_k] < least)
                least = records[other * nk_shapes_record_metal_k], best_record = other;
        float inner[9];
        for (uint cell = 0; cell != 9; ++cell) inner[cell] = records[best_record * nk_shapes_record_metal_k + 1 + cell];
        float const distance = !opened.rows || !opened.columns ? (opened.rows == opened.columns ? 0 : INFINITY)
                                                               : precise::sqrt(least < 0 ? 0 : least) / 2;
        nk_shapes_write_transport_metal_(results, rotations, arguments, opened, distance, inner);
    }
}

#pragma endregion Gromov Wasserstein

#pragma region Warping Procrustes

/** The launch record past the shapes one: the most points of any pack, which sizes each slot. */
struct nk_warpingprocrustes_arguments_metal_t {
    ulong points, slot_bytes;
};

/** One warping wavefront between a row chain and the column chain under @p fit and @p shift , as
 *  @c nk_warpingprocrustes_search_f32_serial_ sweeps it, leaving each cell's step in @p steps . */
inline void nk_warpingprocrustes_wavefront_f16_metal_(device float const *row_points, device float const *column_points,
                                                      ulong rows, ulong columns, thread float const *fit,
                                                      thread float const *shift, device float *shared,
                                                      ulong carry_stride, device uchar *steps, uint lane) {
    uint const lanes = nk_alignments_lanes_metal_k;
    device float *carries = shared + 2 * lanes;
    for (ulong index = lane; index <= columns; index += lanes) carries[index] = index ? INFINITY : 0.0f;
    nk_alignments_sync_metal_();
    for (ulong band = 0; band * lanes < rows; ++band) {
        ulong const row = band * lanes + lane, read = band & 1, write = read ^ 1;
        float x = 0, y = 0, z = 0;
        if (row < rows) x = row_points[row * 3], y = row_points[row * 3 + 1], z = row_points[row * 3 + 2];
        float left = INFINITY, up_before = INFINITY;
        for (ulong sweep = 0; sweep != columns + lanes; ++sweep) {
            long const column = long(sweep) - long(lane) - 1;
            uint const parity = uint(sweep & 1);
            // Load neighbours of live columns alone, never an unwritten exchange or a dead carry
            float up = INFINITY, diagonal = up_before;
            if (lane == 0 && column >= 0 && ulong(column) < columns)
                up = carries[read * carry_stride + ulong(column) + 1],
                diagonal = carries[read * carry_stride + ulong(column)];
            else if (lane != 0 && column >= -1 && column < long(columns)) up = shared[(parity ^ 1) * lanes + lane - 1];
            float value = INFINITY;
            if (row < rows && column >= 0 && ulong(column) < columns) {
                device float const *point = column_points + ulong(column) * 3;
                float const moved_x = fit[0] * point[0] + fit[1] * point[1] + fit[2] * point[2] + shift[0];
                float const moved_y = fit[3] * point[0] + fit[4] * point[1] + fit[5] * point[2] + shift[1];
                float const moved_z = fit[6] * point[0] + fit[7] * point[1] + fit[8] * point[2] + shift[2];
                float const delta_x = x - moved_x, delta_y = y - moved_y, delta_z = z - moved_z;
                value = nk_warping_cell_metal_(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z, diagonal,
                                               left, up, steps[row * columns + ulong(column)]);
            }
            if (lane + 1 == lanes && column >= -1 && column < long(columns))
                carries[write * carry_stride + ulong(column + 1)] = value;
            shared[parity * lanes + lane] = value;
            if (column >= -1) left = value;
            up_before = up;
            nk_alignments_sync_metal_();
        }
    }
}

/** Fits the column chain onto the row chain over the @p count pairs of a warping path into @p fit
 *  and @p shift , properly or as the identity under 3 pairs. Every lane returns the squares. */
inline float nk_warpingprocrustes_fit_f16_metal_(device float const *row_points, device float const *column_points,
                                                 device uint const *path_rows, device uint const *path_columns,
                                                 uint count, thread float *fit, thread float *shift, uint lane) {
    uint const lanes = nk_alignments_lanes_metal_k;
    float sums[6] = {0, 0, 0, 0, 0, 0};
    for (ulong index = lane; index < count; index += lanes)
        for (uint axis = 0; axis != 3; ++axis)
            sums[axis] += row_points[path_rows[index] * 3 + axis],
                sums[3 + axis] += column_points[path_columns[index] * 3 + axis];
    float row_centroid[3], column_centroid[3];
    for (uint axis = 0; axis != 3; ++axis)
        row_centroid[axis] = simd_sum(sums[axis]) / float(count),
        column_centroid[axis] = simd_sum(sums[3 + axis]) / float(count);
    for (uint cell = 0; cell != 9; ++cell) fit[cell] = cell % 4 ? 0.0f : 1.0f;
    if (count >= 3) {
        float products[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (ulong index = lane; index < count; index += lanes) {
            float row_point[3], column_point[3];
            for (uint axis = 0; axis != 3; ++axis)
                row_point[axis] = row_points[path_rows[index] * 3 + axis] - row_centroid[axis],
                column_point[axis] = column_points[path_columns[index] * 3 + axis] - column_centroid[axis];
            for (uint cell = 0; cell != 9; ++cell) products[cell] += column_point[cell / 3] * row_point[cell % 3];
        }
        for (uint cell = 0; cell != 9; ++cell) products[cell] = simd_sum(products[cell]);
        float svd_left[9], svd_diagonal[9], svd_right[9];
        nk_svd3x3_f32_metal_(products, svd_left, svd_diagonal, svd_right);
        nk_rotation_from_svd_f32_metal_(svd_left, svd_right, fit);
        if (nk_det3x3_f32_metal_(fit) < 0) {
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
            nk_rotation_from_svd_f32_metal_(svd_left, svd_right, fit);
        }
    }
    for (uint axis = 0; axis != 3; ++axis)
        shift[axis] = row_centroid[axis] -
                      (fit[axis * 3] * column_centroid[0] + fit[axis * 3 + 1] * column_centroid[1] +
                       fit[axis * 3 + 2] * column_centroid[2]);
    float squares = 0;
    for (ulong index = lane; index < count; index += lanes) {
        device float const *row_point = row_points + path_rows[index] * 3;
        device float const *column_point = column_points + path_columns[index] * 3;
        for (uint axis = 0; axis != 3; ++axis) {
            float const delta = row_point[axis] -
                                (fit[axis * 3] * column_point[0] + fit[axis * 3 + 1] * column_point[1] +
                                 fit[axis * 3 + 2] * column_point[2] + shift[axis]);
            squares += delta * delta;
        }
    }
    return simd_sum(squares);
}

/** One simdgroup's Warping-Procrustes between two chains of @c f32 , the reduction type of f16
 *  packs, as @c nk_warpingprocrustes_search_f32_serial_ scores them and the CUDA warp entry sweeps
 *  them: from each of the 4 proper flips, 3 rounds of a warping wavefront over chain costs and a
 *  proper fit over its path. Every lane returns the least squared score and its column rotation. */
inline float nk_warpingprocrustes_pair_f16_metal_(device float const *row_points, device float const *column_points,
                                                  ulong rows, ulong columns, device uchar *scratch, ulong points,
                                                  uint lane, thread float *rotation) {
    device float *shared = (device float *)scratch;
    ulong const carry_stride = nk::round_up_to_multiple((points + 1) * 4, 64ul) / 4;
    device uchar *steps = (device uchar *)(shared + 2 * nk_alignments_lanes_metal_k + 2 * carry_stride);
    device uint *path_rows = (device uint *)(steps + nk::round_up_to_multiple(points * points, 64ul));
    device uint *path_columns = path_rows + nk::round_up_to_multiple(2 * points * 4, 64ul) / 4;
    uint const flips[4] = {0, 3, 5, 6};
    float best = INFINITY;
    for (uint cell = 0; cell != 9; ++cell) rotation[cell] = cell % 4 ? 0.0f : 1.0f;
    for (uint flip = 0; flip != 4; ++flip) {
        float fit[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, shift[3] = {0, 0, 0};
        fit[0] = (flips[flip] & 1) ? -1.0f : 1.0f, fit[4] = (flips[flip] & 2) ? -1.0f : 1.0f;
        fit[8] = (flips[flip] & 4) ? -1.0f : 1.0f;
        for (uint round = 0; round != 3; ++round) {
            nk_warpingprocrustes_wavefront_f16_metal_(row_points, column_points, rows, columns, fit, shift, shared,
                                                      carry_stride, steps, lane);
            uint count = 0;
            if (lane == 0)
                count = uint(nk_warping_trace_metal_(steps, columns, rows - 1, columns - 1, path_rows, path_columns));
            count = simd_broadcast(count, 0);
            nk_alignments_sync_metal_();
            float const squares = nk_warpingprocrustes_fit_f16_metal_(row_points, column_points, path_rows,
                                                                      path_columns, count, fit, shift, lane);
            if (!(squares < best)) continue;
            best = squares;
            for (uint cell = 0; cell != 9; ++cell) rotation[cell] = fit[cell];
        }
    }
    return best;
}

/** Widens a canonical pair's f16 chains to f32 past the working arrays of a slot laid out for
 *  @p points points, and scores them. Returns the distance on every lane and its rotation. */
inline float nk_warpingprocrustes_chains_f16_metal_(device uchar const *row_packed, device uchar const *column_packed,
                                                    ulong rows, ulong columns, device uchar *scratch, ulong points,
                                                    uint lane, thread float *rotation) {
    device float *row_points = (device float *)(scratch + 2 * nk_alignments_lanes_metal_k * 4 +
                                                2 * nk::round_up_to_multiple((points + 1) * 4, 64ul) +
                                                nk::round_up_to_multiple(points * points, 64ul) +
                                                2 * nk::round_up_to_multiple(2 * points * 4, 64ul));
    device float *column_points = row_points + nk::round_up_to_multiple(3 * points * 4, 64ul) / 4;
    float const row_unit = nk_shapes_unit_f16_metal_(row_packed),
                column_unit = nk_shapes_unit_f16_metal_(column_packed);
    float const unit = max(row_unit, column_unit);
    for (uint side = 0; side != 2; ++side) {
        device uchar const *packed = side ? column_packed : row_packed;
        ulong const count = side ? columns : rows;
        float const factor = (side ? column_unit : row_unit) / unit;
        device float *widened = side ? column_points : row_points;
        uint axis_stride;
        device half const *axes = nk_shapes_packed_axes_f16_metal_(packed, axis_stride);
        for (ulong index = lane; index < 3 * count; index += nk_alignments_lanes_metal_k)
            widened[index] = float(axes[(index % 3) * axis_stride + index / 3]) * factor;
    }
    nk_alignments_sync_metal_();
    float const best = nk_warpingprocrustes_pair_f16_metal_(row_points, column_points, rows, columns, scratch, points,
                                                            lane, rotation);
    return unit * precise::sqrt(best);
}

/** The Warping-Procrustes distance between two packs of F16 points on a whole simdgroup, as
 *  @c nk_warpingprocrustes_packed_f16_metal_kernel_ scores a pair, for walkers along chains. Every
 *  lane calls with the same packs and its own @p lane , over its own @p scratch of
 *  @c nk_warpingprocrustes_simdgroup_scratch_bytes_f16_metal_ bytes for the longer chain, and
 *  returns the distance, or NaN for a non-finite pack. */
inline float nk_warpingprocrustes_simdgroup_packed_f16_metal_(device uchar const *a_packed,
                                                              device uchar const *b_packed, device void *scratch,
                                                              uint lane) {
    if (!nk_shapes_packs_finite_f16_metal_(a_packed, b_packed)) return NAN;
    bool const swapped = nk_shapes_column_first_f16_metal_(a_packed, b_packed);
    device uchar const *row_packed = swapped ? b_packed : a_packed, *column_packed = swapped ? a_packed : b_packed;
    ulong const rows = nk_shapes_packed_header_f16_metal_(row_packed)->points;
    ulong const columns = nk_shapes_packed_header_f16_metal_(column_packed)->points;
    if (!rows || !columns) return rows == columns ? 0.0f : INFINITY;
    float rotation[9];
    return nk_warpingprocrustes_chains_f16_metal_(row_packed, column_packed, rows, columns, (device uchar *)scratch,
                                                  max(rows, columns), lane, rotation);
}

/** Each simdgroup scores the pairs of its slot, a pair at a time: canonical order, f16 points
 *  widened to f32 in the slot, and the pair above, with NaN for a non-finite pack or one past the
 *  launch's most points, which the host cannot read to refuse. */
kernel void nk_warpingprocrustes_packed_f16_metal_kernel_(
    device ulong const *a_table [[buffer(0)]], device ulong const *b_table [[buffer(1)]],
    device uchar *results [[buffer(2)]], device float *rotations [[buffer(3)]],
    constant nk_shapes_arguments_metal_t &arguments [[buffer(4)]], device uchar *workspace [[buffer(5)]],
    constant nk_warpingprocrustes_arguments_metal_t &warpingprocrustes [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const points = warpingprocrustes.points, pairs = arguments.rows * arguments.columns;
    device uchar *scratch = workspace + ulong(group) * warpingprocrustes.slot_bytes;
    for (ulong pair = group; pair < pairs; pair += groups) {
        ulong const row = pair / arguments.columns, column = pair % arguments.columns;
        device uchar const *a_packed = nk_shapes_pack_metal_(a_table, row, nk_shapes_rows_metal_k, arguments);
        device uchar const *b_packed = nk_shapes_pack_metal_(b_table, column, nk_shapes_columns_metal_k, arguments);
        bool const swapped = nk_shapes_column_first_f16_metal_(a_packed, b_packed);
        device uchar const *row_packed = swapped ? b_packed : a_packed, *column_packed = swapped ? a_packed : b_packed;
        ulong const rows = nk_shapes_packed_header_f16_metal_(row_packed)->points;
        ulong const columns = nk_shapes_packed_header_f16_metal_(column_packed)->points;
        bool const finite = nk_shapes_packs_finite_f16_metal_(a_packed, b_packed) &&
                            nk_shapes_packed_header_f16_metal_(a_packed)->points <= arguments.row_points &&
                            nk_shapes_packed_header_f16_metal_(b_packed)->points <= arguments.column_points;
        float inner[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        float distance = rows == columns ? 0.0f : INFINITY;
        if (finite && rows && columns)
            distance = nk_warpingprocrustes_chains_f16_metal_(row_packed, column_packed, rows, columns, scratch, points,
                                                              lane, inner);
        if (lane == 0) {
            device float *results_row = (device float *)(results + row * arguments.results_stride);
            results_row[column] = finite ? distance : NAN;
        }
        if (lane == 0 && arguments.rotations) {
            float pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            if (finite && rows && columns)
                nk_shapes_rotation_f16_metal_(nk_shapes_packed_header_f16_metal_(row_packed)->frame, inner,
                                              nk_shapes_packed_header_f16_metal_(column_packed)->frame, pair_rotation);
            device float *pair_output = rotations + (row * arguments.columns + column) * 9;
            for (uint cell = 0; cell != 9; ++cell)
                pair_output[cell] = finite ? pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell] : NAN;
        }
        nk_alignments_sync_metal_();
    }
}

#pragma endregion Warping Procrustes

/*  The pack of every cloud of a batch, one simdgroup per cloud, as @c nk_define_shapes_pack_simt_
 *  packs one on a CUDA warp: the moments by xor shuffles, the frame on lane zero, and the points
 *  split across all the lanes. */
#pragma region Pack

/** The launch record of a batch pack, laid out as the launcher's record of the same name: the
 *  clouds of the head, the clouds to pack, the first point of the first of them, which the bound
 *  points start at, the @c nk_shapes_pack_kind_metal_t of every pack, and the boundary each slot
 *  ends on, as @c nk_default_alignment_k. */
struct nk_shapes_pack_arguments_metal_t {
    ulong clouds, clouds_begin, clouds_end, first_point;
    uint normalized, alignment;
};

/** How a pack scales its points: by the least power of two keeping them finite, or by their RMS
 *  distance from the centroid. */
enum nk_shapes_pack_kind_metal_t { nk_shapes_pack_plain_metal_k, nk_shapes_pack_normalized_metal_k };

/** The simdgroup's sum of every lane's @p value , the same in every lane, as each butterfly step
 *  adds the same two values in either order. */
inline float nk_shapes_simdgroup_sum_f32_metal_(float value) {
#pragma clang fp contract(off) reassociate(off)
    for (ushort offset = 16; offset; offset >>= 1) value += simd_shuffle_xor(value, offset);
    return value;
}

/** The simdgroup's largest @p value , in every lane. */
inline float nk_shapes_simdgroup_max_f32_metal_(float value) {
    for (ushort offset = 16; offset; offset >>= 1) {
        float const other = simd_shuffle_xor(value, offset);
        value = other > value ? other : value;
    }
    return value;
}

inline void nk_conditional_swap_f32_metal_(int condition, thread float &x, thread float &y) {
    float const kept = x;
    x = condition ? y : x, y = condition ? kept : y;
}

inline void nk_conditional_negating_swap_f32_metal_(int condition, thread float &x, thread float &y) {
    float const negated = -x;
    x = condition ? y : x, y = condition ? negated : y;
}

/** The Jacobi eigenanalysis of the 6 lower-triangle entries of @p matrix , stopping once its
 *  off-diagonal converges, as @c nk_jacobi_eigenanalysis_f32_serial_ does. */
inline void nk_shapes_eigenanalysis_f32_metal_(thread float *matrix, thread float *quaternion) {
#pragma clang fp contract(off) reassociate(off)
    quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;
    for (uint sweep = 0; sweep != 16; ++sweep) {
        nk_jacobi_conjugation_f32_metal_(0, 1, 2, matrix, quaternion);
        nk_jacobi_conjugation_f32_metal_(1, 2, 0, matrix, quaternion);
        nk_jacobi_conjugation_f32_metal_(2, 0, 1, matrix, quaternion);
        float const off_diagonal = matrix[1] * matrix[1] + matrix[3] * matrix[3] + matrix[4] * matrix[4];
        float const diagonal = matrix[0] * matrix[0] + matrix[2] * matrix[2] + matrix[5] * matrix[5];
        if (off_diagonal <= 0x1p-24f * 0x1p-24f * diagonal) break;
    }
    float const inverse_length = rsqrt(
        nk_sum_two_products_f32_metal_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f32_metal_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    quaternion[0] *= inverse_length, quaternion[1] *= inverse_length;
    quaternion[2] *= inverse_length, quaternion[3] *= inverse_length;
}

/** The eigenvector basis rows and ties, as @c nk_shapes_sorted_basis_f32_serial_ sorts them. */
inline void nk_shapes_sorted_basis_f32_metal_(thread float const *spreads, thread float const *quaternion,
                                              float tie_tolerance, thread float *basis, thread int &upper_tied,
                                              thread int &lower_tied) {
#pragma clang fp contract(off) reassociate(off)
    float axes[9];
    nk_quaternion_to_mat3x3_f32_metal_(quaternion, axes);
    float eigenvalue_0 = spreads[0], eigenvalue_1 = spreads[2], eigenvalue_2 = spreads[5];
    bool should_swap = eigenvalue_0 < eigenvalue_1;
    for (uint row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f32_metal_(should_swap, axes[row * 3 + 0], axes[row * 3 + 1]);
    nk_conditional_swap_f32_metal_(should_swap, eigenvalue_0, eigenvalue_1);
    should_swap = eigenvalue_0 < eigenvalue_2;
    for (uint row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f32_metal_(should_swap, axes[row * 3 + 0], axes[row * 3 + 2]);
    nk_conditional_swap_f32_metal_(should_swap, eigenvalue_0, eigenvalue_2);
    should_swap = eigenvalue_1 < eigenvalue_2;
    for (uint row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f32_metal_(should_swap, axes[row * 3 + 1], axes[row * 3 + 2]);
    nk_conditional_swap_f32_metal_(should_swap, eigenvalue_1, eigenvalue_2);
    float const tie = tie_tolerance * eigenvalue_0;
    upper_tied = eigenvalue_0 - eigenvalue_1 <= tie, lower_tied = eigenvalue_1 - eigenvalue_2 <= tie;
    uint const first = upper_tied ? 0 : 1;
    for (uint row = 0; row != 3; ++row)
        for (uint cell = 0; cell != 3; ++cell) basis[row * 3 + cell] = axes[cell * 3 + (first + row) % 3];
}

/** The frame quaternion and its matrix, as @c nk_shapes_frame_f32_serial_ derives them. */
inline void nk_shapes_frame_f32_metal_(thread float const *basis, int upper_tied, thread float *frame,
                                       thread float *axes) {
#pragma clang fp contract(off) reassociate(off)
    uint const first = upper_tied ? 0 : 1;
    for (uint row = 0; row != 3; ++row)
        for (uint cell = 0; cell != 3; ++cell) axes[cell * 3 + (first + row) % 3] = basis[row * 3 + cell];
    float const trace = axes[0] + axes[4] + axes[8];
    float quaternion[4], divisor;
    if (trace > 0) {
        divisor = 2 * sqrt(trace + 1);
        quaternion[0] = precise::divide(axes[7] - axes[5], divisor);
        quaternion[1] = precise::divide(axes[2] - axes[6], divisor);
        quaternion[2] = precise::divide(axes[3] - axes[1], divisor), quaternion[3] = divisor / 4;
    }
    else if (axes[0] > axes[4] && axes[0] > axes[8]) {
        divisor = 2 * sqrt(1 + axes[0] - axes[4] - axes[8]);
        quaternion[0] = divisor / 4, quaternion[1] = precise::divide(axes[1] + axes[3], divisor);
        quaternion[2] = precise::divide(axes[2] + axes[6], divisor);
        quaternion[3] = precise::divide(axes[7] - axes[5], divisor);
    }
    else if (axes[4] > axes[8]) {
        divisor = 2 * sqrt(1 + axes[4] - axes[0] - axes[8]);
        quaternion[0] = precise::divide(axes[1] + axes[3], divisor), quaternion[1] = divisor / 4;
        quaternion[2] = precise::divide(axes[5] + axes[7], divisor);
        quaternion[3] = precise::divide(axes[2] - axes[6], divisor);
    }
    else {
        divisor = 2 * sqrt(1 + axes[8] - axes[0] - axes[4]);
        quaternion[0] = precise::divide(axes[2] + axes[6], divisor);
        quaternion[1] = precise::divide(axes[5] + axes[7], divisor);
        quaternion[2] = divisor / 4, quaternion[3] = precise::divide(axes[3] - axes[1], divisor);
    }
    float const inverse_norm = rsqrt(
        nk_sum_two_products_f32_metal_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f32_metal_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    frame[0] = -quaternion[0] * inverse_norm, frame[1] = -quaternion[1] * inverse_norm;
    frame[2] = -quaternion[2] * inverse_norm, frame[3] = quaternion[3] * inverse_norm;
    nk_quaternion_to_mat3x3_f32_metal_(frame, axes);
}

/** Point @p index of @p points minus @p centroid , both times @p prescale . */
inline void nk_shapes_centered_f16_metal_(device half const *points, uint index, thread float const *centroid,
                                          float prescale, thread float *centered) {
#pragma clang fp contract(off) reassociate(off)
    for (uint axis = 0; axis != 3; ++axis)
        centered[axis] = float(points[index * 3 + axis]) * prescale - centroid[axis] * prescale;
}

/** The power of two, at most 1, bringing every centered coordinate under 8, read from the points
 *  halved, as @c nk_shapes_settle_prescale_f16_serial_ finds it. */
inline float nk_shapes_settle_prescale_f16_metal_(device half const *points, uint count, thread float const *centroid) {
#pragma clang fp contract(off) reassociate(off)
    float centered[3], largest = 0, prescale = 1;
    for (uint index = 0; index != count; ++index) {
        nk_shapes_centered_f16_metal_(points, index, centroid, 0.5f, centered);
        for (uint axis = 0; axis != 3; ++axis)
            largest = fabs(centered[axis]) > largest ? fabs(centered[axis]) : largest;
    }
    while (largest * prescale > 4) prescale *= 0.5f;
    return prescale;
}

inline float nk_shapes_dot_f16_metal_(thread float const *left, thread float const *right) {
#pragma clang fp contract(off) reassociate(off)
    float sum = left[0] * right[0], product;
    product = left[1] * right[1], sum += product;
    product = left[2] * right[2], sum += product;
    return sum;
}

/** The unit complex number at 1 / @p order of the angle of @p real + i @p imaginary , as
 *  @c nk_shapes_unit_root_f16_serial_ halves its way there. */
inline void nk_shapes_unit_root_f16_metal_(float real, float imaginary, int order, thread float *root) {
#pragma clang fp contract(off) reassociate(off)
    float root_real = 1, root_imaginary = 0, half_real, half_imaginary, product;
    if (order == 1) {
        root[0] = real, root[1] = imaginary;
        return;
    }
    int remainder = 1;
    for (int digit = 0; digit != 4 * 7; ++digit) {
        if (real >= 0) half_real = sqrt((1 + real) / 2), half_imaginary = precise::divide(imaginary, 2 * half_real);
        else
            half_imaginary = (imaginary < 0 ? -1 : 1) * sqrt((1 - real) / 2),
            half_real = precise::divide(imaginary, 2 * half_imaginary);
        real = half_real, imaginary = half_imaginary, remainder *= 2;
        if (remainder < order) continue;
        remainder -= order;
        half_real = root_real * real, product = root_imaginary * imaginary, half_real -= product;
        root_imaginary *= real, product = root_real * imaginary, root_imaginary += product, root_real = half_real;
    }
    product = root_real * root_real, half_real = product, product = root_imaginary * root_imaginary;
    half_real += product, half_real = rsqrt(half_real);
    root[0] = root_real * half_real, root[1] = root_imaginary * half_real;
}

/** Turns basis rows a and b about row c by the first harmonic above the tolerance, as
 *  @c nk_shapes_turn_plane_f16_serial_ does. */
inline void nk_shapes_turn_plane_f16_metal_(device half const *points, uint count, thread float const *centroid,
                                            thread float *basis) {
#pragma clang fp contract(off) reassociate(off)
    float const tie_tolerance = 0x1p-7f;
    float centered[3], height, distance, product, cubes = 0, cube_magnitudes = 0;
    float const prescale = nk_shapes_settle_prescale_f16_metal_(points, count, centroid);
    for (uint index = 0; index != count; ++index) {
        nk_shapes_centered_f16_metal_(points, index, centroid, prescale, centered);
        height = nk_shapes_dot_f16_metal_(basis + 6, centered);
        product = height * height, product *= height, cubes += product;
        distance = sqrt(nk_shapes_dot_f16_metal_(centered, centered));
        product = distance * distance, product *= distance, cube_magnitudes += product;
    }
    bool const oriented = fabs(cubes) > tie_tolerance * cube_magnitudes;
    if (oriented && cubes < 0)
        for (uint cell = 3; cell != 9; ++cell) basis[cell] = -basis[cell];
    float harmonics[16][2], magnitudes[16];
    for (uint entry = 0; entry != 16; ++entry) harmonics[entry][0] = 0, harmonics[entry][1] = 0, magnitudes[entry] = 0;
    for (uint index = 0; index != count; ++index) {
        nk_shapes_centered_f16_metal_(points, index, centroid, prescale, centered);
        float const along = nk_shapes_dot_f16_metal_(basis, centered),
                    across = nk_shapes_dot_f16_metal_(basis + 3, centered);
        height = nk_shapes_dot_f16_metal_(basis + 6, centered);
        distance = sqrt(nk_shapes_dot_f16_metal_(centered, centered));
        float radius = along * along, power_real = 1, power_imaginary = 0, power_radius = 1;
        float power_distance = distance, next;
        product = across * across, radius += product, radius = sqrt(radius);
        for (uint entry = 0; entry != 16; entry += 2) {
            next = power_real * along, product = power_imaginary * across, next -= product;
            power_imaginary *= along, product = power_real * across, power_imaginary += product;
            power_real = next, power_radius *= radius, power_distance *= distance;
            harmonics[entry][0] += power_real, harmonics[entry][1] += power_imaginary;
            magnitudes[entry] += power_radius, magnitudes[entry + 1] += power_distance;
            product = height * power_real, harmonics[entry + 1][0] += product;
            product = height * power_imaginary, harmonics[entry + 1][1] += product;
        }
    }
    int chosen = -1, settling = -1;
    for (int entry = 0; entry != 16 && settling < 0; ++entry) {
        bool const twin = entry & 1, odd = (entry / 2) % 2 == 0;
        if (!oriented && (chosen < 0 ? twin && !odd : twin != ((chosen & 1) && odd))) continue;
        if (chosen >= 0 && (entry / 2 + 1) % (chosen / 2 + 1) == 0) continue;
        float strength = harmonics[entry][0] * harmonics[entry][0], threshold = tie_tolerance * magnitudes[entry];
        product = harmonics[entry][1] * harmonics[entry][1], strength += product, threshold *= threshold;
        if (!(strength > threshold)) continue;
        if (chosen < 0) chosen = entry;
        else settling = entry;
    }
    if (chosen < 0) return;
    int const order = chosen / 2 + 1;
    float root[2], turn[2], candidate[2], power[2], next, score, best_score = 0;
    product = harmonics[chosen][0] * harmonics[chosen][0], next = product;
    product = harmonics[chosen][1] * harmonics[chosen][1], next += product, next = rsqrt(next);
    nk_shapes_unit_root_f16_metal_(harmonics[chosen][0] * next, harmonics[chosen][1] * next, order, root);
    if (settling >= 0) {
        nk_shapes_unit_root_f16_metal_(-1, 0, order, turn);
        next = turn[0] * turn[0], product = turn[1] * turn[1], next -= product;
        turn[1] *= turn[0], turn[1] *= 2, turn[0] = next;
        candidate[0] = root[0], candidate[1] = root[1];
        for (int choice = 0; choice != order; ++choice) {
            power[0] = harmonics[settling][0], power[1] = harmonics[settling][1];
            for (int step = 0; step != settling / 2 + 1; ++step) {
                next = power[0] * candidate[0], product = power[1] * candidate[1], next += product;
                power[1] *= candidate[0], product = power[0] * candidate[1], power[1] -= product, power[0] = next;
            }
            score = power[0];
            if (choice == 0 || score > best_score) best_score = score, root[0] = candidate[0], root[1] = candidate[1];
            next = candidate[0] * turn[0], product = candidate[1] * turn[1], next -= product;
            candidate[1] *= turn[0], product = candidate[0] * turn[1], candidate[1] += product, candidate[0] = next;
        }
    }
    for (uint axis = 0; axis != 3; ++axis) {
        float const along = basis[axis], across = basis[3 + axis];
        float turned = root[0] * along;
        product = root[1] * across, turned += product, basis[axis] = turned;
        turned = root[0] * across, product = root[1] * along, turned -= product, basis[3 + axis] = turned;
    }
}

/** Points basis row c at the point maximizing Σ(x · u)³ or Σ(x · u)⁴, completes a proper basis and
 *  turns the plane about c, as @c nk_shapes_pick_axis_f16_serial_ does. */
inline void nk_shapes_pick_axis_f16_metal_(device half const *points, uint count, thread float const *centroid,
                                           thread float *basis) {
#pragma clang fp contract(off) reassociate(off)
    float const tie_tolerance = 0x1p-7f;
    float centered[3], candidate[3], product, cube_magnitudes = 0, best_cubes = 0, best_quartics = 0;
    uint cubes_index = count, quartics_index = count;
    float const prescale = nk_shapes_settle_prescale_f16_metal_(points, count, centroid);
    for (uint candidate_index = 0; candidate_index != count; ++candidate_index) {
        nk_shapes_centered_f16_metal_(points, candidate_index, centroid, prescale, candidate);
        float const length_squared = nk_shapes_dot_f16_metal_(candidate, candidate), length = sqrt(length_squared);
        product = length_squared * length, cube_magnitudes += product;
        if (!(length_squared > 0)) continue;
        float cubes = 0, quartics = 0;
        for (uint index = 0; index != count; ++index) {
            nk_shapes_centered_f16_metal_(points, index, centroid, prescale, centered);
            float const projection = nk_shapes_dot_f16_metal_(centered, candidate), square = projection * projection;
            product = square * projection, cubes += product, product = square * square, quartics += product;
        }
        product = length_squared * length, cubes = precise::divide(cubes, product);
        product = length_squared * length_squared, quartics = precise::divide(quartics, product);
        if (cubes > best_cubes) best_cubes = cubes, cubes_index = candidate_index;
        if (quartics > best_quartics) best_quartics = quartics, quartics_index = candidate_index;
    }
    uint const chosen = best_cubes > tie_tolerance * cube_magnitudes ? cubes_index : quartics_index;
    if (chosen == count) return;
    float axis[3], least_alignment = 2, alignment, inverse;
    nk_shapes_centered_f16_metal_(points, chosen, centroid, prescale, axis);
    inverse = rsqrt(nk_shapes_dot_f16_metal_(axis, axis));
    axis[0] *= inverse, axis[1] *= inverse, axis[2] *= inverse;
    uint start = 0;
    for (uint row = 0; row != 3; ++row) {
        alignment = fabs(nk_shapes_dot_f16_metal_(basis + row * 3, axis));
        if (alignment < least_alignment) least_alignment = alignment, start = row;
    }
    alignment = nk_shapes_dot_f16_metal_(basis + start * 3, axis);
    for (uint cell = 0; cell != 3; ++cell)
        product = alignment * axis[cell], candidate[cell] = basis[start * 3 + cell] - product;
    inverse = rsqrt(nk_shapes_dot_f16_metal_(candidate, candidate));
    for (uint cell = 0; cell != 3; ++cell) basis[cell] = candidate[cell] * inverse, basis[6 + cell] = axis[cell];
    for (uint cell = 0; cell != 3; ++cell) {
        uint const next = (cell + 1) % 3, after = (cell + 2) % 3;
        float cross = axis[next] * basis[after];
        product = axis[after] * basis[next], cross -= product, basis[3 + cell] = cross;
    }
    nk_shapes_turn_plane_f16_metal_(points, count, centroid, basis);
}

/** The header from the stored points' moments, as @c nk_shapes_finalize_pack_f32_serial_ makes
 *  it. */
inline void nk_shapes_finalize_pack_f32_metal_(device nk_shapes_packed_header_f32_metal_t *header, uint count,
                                               thread float const *centroid, thread float *moments, float max_radius) {
    nk_conditional_swap_f32_metal_(moments[0] < moments[2], moments[0], moments[2]);
    nk_conditional_swap_f32_metal_(moments[0] < moments[5], moments[0], moments[5]);
    nk_conditional_swap_f32_metal_(moments[2] < moments[5], moments[2], moments[5]);
    header->points = count;
    header->centroid[0] = centroid[0], header->centroid[1] = centroid[1], header->centroid[2] = centroid[2];
    header->spreads[0] = moments[0], header->spreads[1] = moments[2], header->spreads[2] = moments[5];
    header->max_radius = nk_alignments_finite_f32_metal_(moments[0] + moments[2] + moments[5]) ? max_radius : NAN;
}

/** The divisor of a normalized pack of RMS distance @p radius from the centroid, as
 *  @c nk_shapes_normalized_scale_f32_serial_ keeps it. */
inline float nk_shapes_normalized_scale_f32_metal_(float radius) {
    uint bits = as_type<uint>(radius);
    if (bits > 0x3F800000u && bits < 0x7F800000u && !(bits & 0x007FFFFFu)) ++bits;
    return bits - 1 < 0x7F800000u ? as_type<float>(bits) : 1.0f;
}

/** Packs the @p count points at @p points into @p packed on a whole simdgroup, as
 *  @c nk_shapes_pack_f16_simt_ does on a warp, dividing a normalized pack by its RMS distance from
 *  the centroid instead of the least power of two keeping its points finite. */
inline void nk_shapes_pack_f16_metal_(device half const *points, uint count, device uchar *packed,
                                      nk_shapes_pack_kind_metal_t kind, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    device nk_shapes_packed_header_f32_metal_t *header = (device nk_shapes_packed_header_f32_metal_t *)packed;
    uint const header_bytes = nk::round_up_to_multiple((uint)sizeof(nk_shapes_packed_header_f32_metal_t),
                                                       nk_shapes_alignment_metal_k);
    uint const axis_stride = nk::round_up_to_multiple(count * 2, nk_shapes_alignment_metal_k) / 2;
    device half *packed_x = (device half *)(packed + header_bytes);
    device uint *header_words = (device uint *)packed;
    if (lane == 0) {
        for (uint word = 0; word != header_bytes / 4; ++word) header_words[word] = 0;
        header->frame[3] = 1, header->scale = 1;
    }
    for (uint index = count + lane; index < axis_stride; index += 32)
        for (uint axis = 0; axis != 3; ++axis) packed_x[axis * axis_stride + index] = 0;
    if (!count) return;
    float x, y, z, product, sums[3] = {0, 0, 0}, covariance[6] = {0, 0, 0, 0, 0, 0};
    bool coincident = true;
    float const first[3] = {float(points[0]), float(points[1]), float(points[2])};
    for (uint index = lane; index < count; index += 32) {
        x = float(points[index * 3 + 0]), y = float(points[index * 3 + 1]), z = float(points[index * 3 + 2]);
        sums[0] += x, sums[1] += y, sums[2] += z;
        coincident &= x == first[0] && y == first[1] && z == first[2];
    }
    for (uint entry = 0; entry != 3; ++entry) sums[entry] = nk_shapes_simdgroup_sum_f32_metal_(sums[entry]);
    float const points_count = float(count);
    float const centroid[3] = {precise::divide(sums[0], points_count), precise::divide(sums[1], points_count),
                               precise::divide(sums[2], points_count)};
    for (uint index = lane; index < count; index += 32) {
        x = float(points[index * 3 + 0]), y = float(points[index * 3 + 1]), z = float(points[index * 3 + 2]);
        x -= centroid[0], y -= centroid[1], z -= centroid[2];
        product = x * x, covariance[0] += product, product = y * x, covariance[1] += product;
        product = y * y, covariance[2] += product, product = z * x, covariance[3] += product;
        product = z * y, covariance[4] += product, product = z * z, covariance[5] += product;
    }
    for (uint entry = 0; entry != 6; ++entry)
        covariance[entry] = precise::divide(nk_shapes_simdgroup_sum_f32_metal_(covariance[entry]), points_count);
    float const spread = covariance[0] + covariance[2] + covariance[5];
    float frame[4] = {0, 0, 0, 1}, quaternion[4], basis[9], axes[9];
    if (lane == 0) {
        int upper_tied, lower_tied;
        nk_shapes_eigenanalysis_f32_metal_(covariance, quaternion);
        nk_shapes_sorted_basis_f32_metal_(covariance, quaternion, 0x1p-7f, basis, upper_tied, lower_tied);
        if (upper_tied && lower_tied) nk_shapes_pick_axis_f16_metal_(points, count, centroid, basis);
        else if (upper_tied || lower_tied) nk_shapes_turn_plane_f16_metal_(points, count, centroid, basis);
        nk_shapes_frame_f32_metal_(basis, upper_tied, frame, axes);
    }
    for (uint component = 0; component != 4; ++component) frame[component] = simd_broadcast(frame[component], 0);
    coincident = simd_all(coincident);
    float rotated[3], moments[6], max_norm_squared = 0;
    bool const normalized = kind == nk_shapes_pack_normalized_metal_k;
    float scale = normalized && !coincident ? nk_shapes_normalized_scale_f32_metal_(sqrt(spread)) : 1;
    // Points past the storage range pack again by the least power of two keeping them finite
    for (uint attempt = 0; attempt != 2; ++attempt) {
        nk_quaternion_to_mat3x3_f32_metal_(frame, axes);
        for (uint cell = 0; cell != 9; ++cell) axes[cell] = precise::divide(axes[cell], scale);
        for (uint entry = 0; entry != 6; ++entry) moments[entry] = 0;
        max_norm_squared = 0;
        for (uint index = lane; index < count; index += 32) {
            x = float(points[index * 3 + 0]), y = float(points[index * 3 + 1]), z = float(points[index * 3 + 2]);
            x -= centroid[0], y -= centroid[1], z -= centroid[2];
            for (uint axis = 0; axis != 3; ++axis) {
                rotated[axis] = axes[axis * 3 + 0] * x;
                product = axes[axis * 3 + 1] * y, rotated[axis] += product;
                product = axes[axis * 3 + 2] * z, rotated[axis] += product;
                packed_x[axis * axis_stride + index] = half(rotated[axis]);
                rotated[axis] = float(packed_x[axis * axis_stride + index]);
            }
            x = rotated[0], y = rotated[1], z = rotated[2];
            float const xx = x * x, yy = y * y, zz = z * z, norm_squared = xx + yy + zz;
            moments[0] += xx, moments[2] += yy, moments[5] += zz;
            product = y * x, moments[1] += product, product = z * x, moments[3] += product;
            product = z * y, moments[4] += product;
            max_norm_squared = norm_squared > max_norm_squared ? norm_squared : max_norm_squared;
        }
        for (uint entry = 0; entry != 6; ++entry) moments[entry] = nk_shapes_simdgroup_sum_f32_metal_(moments[entry]);
        max_norm_squared = nk_shapes_simdgroup_max_f32_metal_(max_norm_squared);
        if (normalized || nk_alignments_finite_f32_metal_(max_norm_squared) || !nk_alignments_finite_f32_metal_(spread))
            break;
        float reach = 0;
        for (uint index = lane; index < count; index += 32) {
            x = float(points[index * 3 + 0]), y = float(points[index * 3 + 1]), z = float(points[index * 3 + 2]);
            x -= centroid[0], y -= centroid[1], z -= centroid[2];
            float const norm_squared = x * x + y * y + z * z;
            reach = norm_squared > reach ? norm_squared : reach;
        }
        reach = nk_shapes_simdgroup_max_f32_metal_(reach);
        while (sqrt(reach) > 0x1.ffp15f * scale) scale *= 2;
    }
    if (lane != 0) return;
    header->scale = scale;
    for (uint entry = 0; entry != 6; ++entry) moments[entry] = precise::divide(moments[entry], points_count);
    nk_shapes_eigenanalysis_f32_metal_(moments, quaternion);
    for (uint component = 0; component != 4; ++component) header->frame[component] = frame[component];
    nk_shapes_finalize_pack_f32_metal_(header, count, centroid, moments, sqrt(max_norm_squared));
}

/** The slot of @p cloud in a device block of @p clouds , with its first point and count. */
inline device uchar *nk_shapes_pack_slot_metal_(device uchar *packed_device, ulong clouds, ulong cloud,
                                                thread uint &first, thread uint &count) {
    device ulong const *table = (device ulong const *)packed_device;
    device uint const *firsts = (device uint const *)(packed_device + clouds * sizeof(ulong));
    first = firsts[cloud], count = firsts[cloud + 1] - firsts[cloud];
    return packed_device + table[cloud];
}

/** Zeroes the bytes of a slot past its pack of @p count points, up to the slot's @p alignment . */
inline void nk_shapes_pack_tail_metal_(device uchar *pack, uint count, uint alignment, uint lane) {
    ulong const bytes = nk::round_up_to_multiple(ulong(sizeof(nk_shapes_packed_header_f32_metal_t)),
                                                 ulong(nk_shapes_alignment_metal_k)) +
                        3 * nk::round_up_to_multiple(ulong(count) * 2, ulong(nk_shapes_alignment_metal_k));
    for (ulong byte = bytes + lane; byte < nk::round_up_to_multiple(bytes, ulong(alignment)); byte += 32)
        pack[byte] = 0;
}

/** Packs each threadgroup's own cloud of the range on one simdgroup, where the head its device
 *  block holds says, and zeroes its slot's tail. */
kernel void nk_shapes_pack_f16_metal_kernel_(device half const *points [[buffer(0)]],
                                             device uchar *packed_device [[buffer(1)]],
                                             constant nk_shapes_pack_arguments_metal_t &arguments [[buffer(2)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint2 groups [[threadgroups_per_grid]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    ulong const cloud = arguments.clouds_begin + ulong(group.y) * groups.x + group.x;
    if (cloud >= arguments.clouds_end) return;
    uint first = 0, count = 0;
    device uchar *pack = nk_shapes_pack_slot_metal_(packed_device, arguments.clouds, cloud, first, count);
    nk_shapes_pack_f16_metal_(points + (ulong(first) - arguments.first_point) * 3, count, pack,
                              nk_shapes_pack_kind_metal_t(arguments.normalized), lane);
    nk_shapes_pack_tail_metal_(pack, count, arguments.alignment, lane);
    if (lane != 0) return;
    // Lane zero wrote the header, and keeps a copy among the poses past the head
    ulong const head_bytes = nk::round_up_to_multiple(arguments.clouds * 8 + (arguments.clouds + 1) * 4,
                                                      ulong(arguments.alignment));
    device uint *pose = (device uint *)(packed_device + head_bytes +
                                        cloud * sizeof(nk_shapes_packed_header_f32_metal_t));
    device uint const *header_words = (device uint const *)pack;
    for (uint word = 0; word != sizeof(nk_shapes_packed_header_f32_metal_t) / 4; ++word)
        pose[word] = header_words[word];
    if (cloud + 1 != arguments.clouds) return;
    ulong const poses_bytes = arguments.clouds * sizeof(nk_shapes_packed_header_f32_metal_t);
    for (ulong byte = poses_bytes; byte != nk::round_up_to_multiple(poses_bytes, ulong(arguments.alignment)); ++byte)
        packed_device[head_bytes + byte] = 0;
}

#pragma endregion Pack
