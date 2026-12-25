/**
 *  @file include/numkong/shapes/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 15, 2026
 *  @brief Many-to-many shape distances on the SIMT cores of every ROCm device, the @c rocm exports.
 *
 *  @sa include/numkong/shapes/simt.cuh
 *  @sa include/numkong/shapes/cuda.cuh
 *
 *  Everything vendor-neutral lives in @c simt.cuh: the transport walks and their schedules, the
 *  RMSD pairs, and the best-flip writers. Here stay the launches, the team tiers and the lanes'
 *  bodies. Teams that span blocks spin on each other, so they launch through a cooperative kernel,
 *  which keeps every block resident at once. Every other flip is a queue item of a block of 32
 *  lanes, and Gromov-Wasserstein's smaller clouds take a block each on the walker entry, as on
 *  CUDA, where the same transport runs.
 *
 *  The warp bodies are twins of the @c cuda ones over the same @c simt passes. A team of 32 lanes
 *  is a whole wavefront on RDNA and gfx1250 and half of one on CDNA, where shuffles with offsets
 *  below 32 stay within each half, so two teams share a CDNA wavefront.
 */
#ifndef NUMKONG_SHAPES_ROCM_CUH
#define NUMKONG_SHAPES_ROCM_CUH

#if NUMKONG_ARCH_ROCM_

#include "numkong/rocm.cuh"            // `nk_launch_resident_rocm_`
#include "numkong/alignments/rocm.cuh" // `nk_svd3x3_f64_rocm_`
#include "numkong/shapes/simt.cuh"     // `nk_shapes_transport_schedule_simt_t`

/*  Warp shims: the transport stamp reads the first lane's words of each half of a wave64 through
 *  them. The warp entries meet at the plain block barrier, as a wavefront arrives whole. */
NUMKONG_DEVICE void nk_shapes_block_sync_rocm_(void) { __syncthreads(); }
NUMKONG_DEVICE nk_u32_t nk_shapes_warp_first_u32_rocm_(nk_u32_t value) { return __shfl(value, 0, 32); }

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Warp Pack

nk_define_shapes_pack_basis_simt_(f64, rocm, nk_u64_t, rocm)
nk_define_shapes_pack_basis_simt_(f32, simt, nk_u32_t, rocm)
nk_define_shapes_pack_frame_simt_(f64, rocm, 0x1p-53, rocm)
nk_define_shapes_pack_frame_simt_(f32, simt, 0x1p-24f, rocm)

/** Eigenvalues within 2⁻¹⁶ of the largest tie; F16's coarser rounding widens that to 2⁻⁷. */
nk_define_shapes_settle_(f64, f64, nk_assign_from_to_, nk_sqrt_f64_rocm_, nk_rsqrt_f64_rocm_, 0x1p-16, NUMKONG_DEVICE,
                         rocm)
nk_define_shapes_settle_(f32, f64, nk_assign_from_to_, nk_sqrt_f64_rocm_, nk_rsqrt_f64_rocm_, 0x1p-16, NUMKONG_DEVICE,
                         rocm)
nk_define_shapes_pack_simt_(f64, f64, rocm, nk_assign_from_to_, nk_assign_from_to_, nk_sqrt_f64_rocm_,
                            nk_shapes_eigenanalysis_f64_rocm_, nk_shapes_frame_f64_rocm_,
                            nk_shapes_turn_plane_f64_rocm_, nk_shapes_pick_axis_f64_rocm_, 0x1p-16, 0x1p100, rocm)
nk_define_shapes_pack_simt_(f32, f64, rocm, nk_assign_from_to_, nk_assign_from_to_, nk_sqrt_f64_rocm_,
                            nk_shapes_eigenanalysis_f64_rocm_, nk_shapes_frame_f64_rocm_,
                            nk_shapes_turn_plane_f32_rocm_, nk_shapes_pick_axis_f32_rocm_, 0x1p-16, 0x1.ffp127, rocm)
nk_define_shapes_pack_simt_(f16, f32, simt, nk_f16_to_f32_simt_, nk_f32_to_f16_simt_, nk_sqrt_f32_simt_,
                            nk_shapes_eigenanalysis_f32_rocm_, nk_shapes_frame_f32_rocm_,
                            nk_shapes_turn_plane_f16_simt_, nk_shapes_pick_axis_f16_simt_, 0x1p-7f, 0x1.ffp15f, rocm)

#pragma endregion Warp Pack

#pragma region Transport

/** The calling team's next item of a queue launch, which its lane 0 takes from the launch's queue
 *  word, within the team's own 32 lanes of a CDNA wavefront. */
NUMKONG_DEVICE nk_size_t nk_shapes_next_item_rocm_(nk_shapes_transport_schedule_simt_t const *schedule) {
    nk_u32_t item = 0;
    if ((threadIdx.x & 31) == 0) item = atomicAdd(schedule->queue, 1u);
    return nk_shapes_warp_first_u32_rocm_(item);
}

nk_define_shapes_costs_simt_(rocm)
nk_define_shapes_gromov_simt_(rocm)
nk_define_shapes_rotation_simt_(f64, rocm, nk_f64_mul_rn_rocm_, rocm)
nk_define_shapes_rotation_simt_(f32, simt, nk_f32_mul_simt_, rocm)
nk_define_shapes_rmsds_simt_(rocm)
nk_define_shapes_transport_simt_(rocm)
nk_define_shapes_warpingprocrustes_simt_(rocm)

/** Warping-Procrustes between two packs of f16 points on one warp, over its own @p scratch of
 *  @c nk_warpingprocrustes_warp_scratch_bytes_f16_simt_ bytes for the larger chain, returning the
 *  distance on every lane, for walks that score a pair at a time. */
NUMKONG_DEVICE nk_f32_t nk_warpingprocrustes_warp_packed_f16_rocm_(void const *a_packed, void const *b_packed,
                                                                   void *scratch, unsigned lane) {
    nk_size_t const a_points = ((nk_shapes_packed_header_f32_t const *)a_packed)->points;
    nk_size_t const b_points = ((nk_shapes_packed_header_f32_t const *)b_packed)->points;
    return nk_warpingprocrustes_flips_packed_f16_rocm_(a_packed, b_packed, scratch,
                                                       a_points > b_points ? a_points : b_points, lane, NUMKONG_NULL);
}

/** The same between two packs of f32 points, over
 *  @c nk_warpingprocrustes_warp_scratch_bytes_f32_simt_ bytes of @p scratch . */
NUMKONG_DEVICE nk_f64_t nk_warpingprocrustes_warp_packed_f32_rocm_(void const *a_packed, void const *b_packed,
                                                                   void *scratch, unsigned lane) {
    nk_size_t const a_points = (nk_size_t)((nk_shapes_packed_header_f64_t const *)a_packed)->points;
    nk_size_t const b_points = (nk_size_t)((nk_shapes_packed_header_f64_t const *)b_packed)->points;
    return nk_warpingprocrustes_flips_packed_f32_rocm_(a_packed, b_packed, scratch,
                                                       a_points > b_points ? a_points : b_points, lane, NUMKONG_NULL);
}

#pragma endregion Transport

#pragma region Chamfer and Hausdorff

nk_define_shapes_chamfer_hausdorff_simt_(rocm)
nk_define_shapes_best_flip_simt_(f32, f64, rocm)
nk_define_shapes_best_flip_simt_(f16, f32, rocm)

/** The Chamfer distances between two packs of F32 points under each of the 8 flips on a team of 32
 *  lanes, which @c nk_chamfer_warp_packed_f32_rocm_ reduces. Distances up to @p limit are exact;
 *  a flip past it may stop at a lower bound past @p limit , and the team stops once all have. */
NUMKONG_DEVICE void nk_chamfer_flips_warp_packed_f32_rocm_(void const *a_packed, void const *b_packed, nk_f64_t limit,
                                                           unsigned lane, nk_f64_t *flip_distances) {
    nk_size_t const a_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)a_packed)->points;
    nk_size_t const b_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)b_packed)->points;
    // A non-finite pack makes every flip NaN, even against an empty cloud
    int const finite = nk_shapes_packs_finite_f32_simt_(a_packed, b_packed);
    if (!finite || !a_count || !b_count) {
        for (int flip = 0; flip != 8; ++flip)
            flip_distances[flip] = !finite ? nk_f64_nan_() : a_count == b_count ? 0 : NUMKONG_F64_INF;
        return;
    }
    nk_size_t a_stride, b_stride;
    nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_simt_(a_packed, &a_stride);
    nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_simt_(b_packed, &b_stride);
    // Per flip, the finished directions' mean distances: F/n after one, F/n + B/m after both
    nk_f64_t means[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned live_flips = 0xFF; // Flips that may still end within the limit, alike on every lane
    for (int direction = 0; direction != 2; ++direction) {
        nk_f32_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;
        nk_size_t const outer_stride = direction ? b_stride : a_stride, inner_stride = direction ? a_stride : b_stride;
        nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count;
        // The pass runs on the inner cloud's unit, with the outer points moved onto it
        nk_f64_t const inner_unit = nk_shapes_unit_f32_simt_(direction ? a_packed : b_packed);
        nk_f64_t const outer_factor = nk_shapes_unit_f32_simt_(direction ? b_packed : a_packed) / inner_unit;
        nk_f64_t const squared_unit = inner_unit * inner_unit;
        nk_f64_t const count = (nk_f64_t)outer_count;
        nk_f64_t sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (nk_size_t first = 0; first < outer_count; first += 32) {
            nk_size_t const point = first + lane;
            nk_f64_t distances[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (point < outer_count) {
                nk_shapes_nearest_squares_f32_rocm_(outer_axes[point] * outer_factor,
                                                    outer_axes[outer_stride + point] * outer_factor,
                                                    outer_axes[2 * outer_stride + point] * outer_factor, inner_axes,
                                                    inner_stride, inner_count, live_flips, squared_unit, distances);
                for (int flip = 0; flip != 8; ++flip) distances[flip] = __dsqrt_rn(distances[flip]);
            }
            for (int flip = 0; flip != 8; ++flip) {
                for (unsigned offset = 16; offset; offset >>= 1)
                    distances[flip] += nk_shuffle_xor_f64_rocm_(distances[flip], offset);
                sums[flip] += distances[flip];
                // Rounded as the result is, so a flip ending within the limit never leaves
                live_flips &= ~((unsigned)((means[flip] + sums[flip] / count) / 2 > limit) << flip);
            }
            if (live_flips) continue;
            for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = (means[flip] + sums[flip] / count) / 2;
            return;
        }
        for (int flip = 0; flip != 8; ++flip) means[flip] += sums[flip] / count;
    }
    for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = means[flip] / 2;
}

/** The Chamfer distance between two packs of F32 points on a team of 32 lanes. Every lane calls
 *  with the same packs and its own @p lane , the lanes split each cloud's points, and the team sums
 *  their nearest distances. Distances up to @p limit are exact; past it, the team may stop early
 *  and return a lower bound that also lies past @p limit . */
NUMKONG_DEVICE nk_f64_t nk_chamfer_warp_packed_f32_rocm_(void const *a_packed, void const *b_packed, nk_f64_t limit,
                                                         unsigned lane) {
    nk_f64_t flip_distances[8];
    nk_chamfer_flips_warp_packed_f32_rocm_(a_packed, b_packed, limit, lane, flip_distances);
    return nk_shapes_least_flip_f64_rocm_(flip_distances);
}

/** The Chamfer distances between two packs of F16 points under each of the 8 flips on a team of 32
 *  lanes, which @c nk_chamfer_warp_packed_f16_rocm_ reduces. Distances up to @p limit are exact;
 *  a flip past it may stop at a lower bound past @p limit , and the team stops once all have. */
NUMKONG_DEVICE void nk_chamfer_flips_warp_packed_f16_rocm_(void const *a_packed, void const *b_packed, nk_f32_t limit,
                                                           unsigned lane, nk_f32_t *flip_distances) {
    nk_size_t const a_count = ((nk_shapes_packed_header_f32_t const *)a_packed)->points;
    nk_size_t const b_count = ((nk_shapes_packed_header_f32_t const *)b_packed)->points;
    // A non-finite pack makes every flip NaN, even against an empty cloud
    int const finite = nk_shapes_packs_finite_f16_simt_(a_packed, b_packed);
    if (!finite || !a_count || !b_count) {
        for (int flip = 0; flip != 8; ++flip)
            flip_distances[flip] = !finite ? nk_f32_nan_() : a_count == b_count ? 0 : NUMKONG_F32_INF;
        return;
    }
    nk_size_t a_stride, b_stride;
    nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_simt_(a_packed, &a_stride);
    nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_simt_(b_packed, &b_stride);
    // Per flip, the finished directions' mean distances: F/n after one, F/n + B/m after both
    nk_f32_t means[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned live_flips = 0xFF; // Flips that may still end within the limit, alike on every lane
    for (int direction = 0; direction != 2; ++direction) {
        nk_f16_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;
        nk_size_t const outer_stride = direction ? b_stride : a_stride, inner_stride = direction ? a_stride : b_stride;
        nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count;
        // The pass runs on the inner cloud's unit, with the outer points moved onto it
        nk_f32_t const inner_unit = nk_shapes_unit_f16_simt_(direction ? a_packed : b_packed);
        nk_f32_t const outer_factor = nk_shapes_unit_f16_simt_(direction ? b_packed : a_packed) / inner_unit;
        nk_f32_t const squared_unit = inner_unit * inner_unit;
        nk_f32_t const count = (nk_f32_t)outer_count;
        nk_f32_t sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (nk_size_t first = 0; first < outer_count; first += 32) {
            nk_size_t const point = first + lane;
            nk_f32_t distances[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (point < outer_count) {
                nk_shapes_nearest_squares_f16_rocm_(
                    nk_shapes_coordinate_f16_simt_(outer_axes + point) * outer_factor,
                    nk_shapes_coordinate_f16_simt_(outer_axes + outer_stride + point) * outer_factor,
                    nk_shapes_coordinate_f16_simt_(outer_axes + 2 * outer_stride + point) * outer_factor, inner_axes,
                    inner_stride, inner_count, live_flips, squared_unit, distances);
                for (int flip = 0; flip != 8; ++flip) distances[flip] = __fsqrt_rn(distances[flip]);
            }
            for (int flip = 0; flip != 8; ++flip) {
                for (unsigned offset = 16; offset; offset >>= 1)
                    distances[flip] += nk_shuffle_xor_f32_rocm_(distances[flip], offset);
                sums[flip] += distances[flip];
                // Rounded as the result is, so a flip ending within the limit never leaves
                live_flips &= ~((unsigned)((means[flip] + sums[flip] / count) / 2 > limit) << flip);
            }
            if (live_flips) continue;
            for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = (means[flip] + sums[flip] / count) / 2;
            return;
        }
        for (int flip = 0; flip != 8; ++flip) means[flip] += sums[flip] / count;
    }
    for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = means[flip] / 2;
}

/** The Chamfer distance between two packs of F16 points on a team of 32 lanes. Every lane calls
 *  with the same packs and its own @p lane , the lanes split each cloud's points, and the team sums
 *  their nearest distances. Distances up to @p limit are exact; past it, the team may stop early
 *  and return a lower bound that also lies past @p limit . */
NUMKONG_DEVICE nk_f32_t nk_chamfer_warp_packed_f16_rocm_(void const *a_packed, void const *b_packed, nk_f32_t limit,
                                                         unsigned lane) {
    nk_f32_t flip_distances[8];
    nk_chamfer_flips_warp_packed_f16_rocm_(a_packed, b_packed, limit, lane, flip_distances);
    return nk_shapes_least_flip_f32_rocm_(flip_distances);
}

/** The Hausdorff distances between two packs of F32 points under each of the 8 flips on a team of
 *  32 lanes, which @c nk_hausdorff_warp_packed_f32_rocm_ reduces. Distances up to @p limit are
 *  exact; past it, the team may stop early, leaving each flip's lower bound, the least of which
 *  also lies past @p limit . */
NUMKONG_DEVICE void nk_hausdorff_flips_warp_packed_f32_rocm_(void const *a_packed, void const *b_packed, nk_f64_t limit,
                                                             unsigned lane, nk_f64_t *flip_distances) {
    nk_size_t const a_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)a_packed)->points;
    nk_size_t const b_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)b_packed)->points;
    // A non-finite pack makes every flip NaN, even against an empty cloud
    int const finite = nk_shapes_packs_finite_f32_simt_(a_packed, b_packed);
    if (!finite || !a_count || !b_count) {
        for (int flip = 0; flip != 8; ++flip)
            flip_distances[flip] = !finite ? nk_f64_nan_() : a_count == b_count ? 0 : NUMKONG_F64_INF;
        return;
    }
    nk_f64_t const bound = nk_hausdorff_bound_packed_f32_simt_(a_packed, b_packed);
    if (bound > limit) {
        for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = bound;
        return;
    }
    nk_size_t a_stride, b_stride;
    nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_simt_(a_packed, &a_stride);
    nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_simt_(b_packed, &b_stride);
    nk_f64_t const limit_squared = limit * limit;
    nk_f64_t farthest[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];
    for (int direction = 0; direction != 2; ++direction) {
        nk_f32_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;
        nk_size_t const outer_stride = direction ? b_stride : a_stride, inner_stride = direction ? a_stride : b_stride;
        nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count;
        // The pass runs on the inner cloud's unit, with the outer points moved onto it
        nk_f64_t const inner_unit = nk_shapes_unit_f32_simt_(direction ? a_packed : b_packed);
        nk_f64_t const outer_factor = nk_shapes_unit_f32_simt_(direction ? b_packed : a_packed) / inner_unit;
        nk_f64_t const squared_unit = inner_unit * inner_unit;
        for (nk_size_t first = 0; first < outer_count; first += 32) {
            nk_size_t const point = first + lane;
            if (point < outer_count) {
                nk_shapes_nearest_squares_f32_rocm_(outer_axes[point] * outer_factor,
                                                    outer_axes[outer_stride + point] * outer_factor,
                                                    outer_axes[2 * outer_stride + point] * outer_factor, inner_axes,
                                                    inner_stride, inner_count, 0xFF, squared_unit, nearest);
                for (int flip = 0; flip != 8; ++flip)
                    farthest[flip] = nearest[flip] > farthest[flip] ? nearest[flip] : farthest[flip];
            }
            nk_f64_t least = NUMKONG_F64_INF;
            for (int flip = 0; flip != 8; ++flip) {
                for (unsigned offset = 16; offset; offset >>= 1) {
                    nk_f64_t const other = nk_shuffle_xor_f64_rocm_(farthest[flip], offset);
                    farthest[flip] = other > farthest[flip] ? other : farthest[flip];
                }
                least = farthest[flip] < least ? farthest[flip] : least;
            }
            if (least > limit_squared && __dsqrt_rn(least) > limit) {
                for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = __dsqrt_rn(farthest[flip]);
                return;
            }
        }
    }
    for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = __dsqrt_rn(farthest[flip]);
}

/** The Hausdorff distance between two packs of F32 points on a team of 32 lanes. Every lane calls
 *  with the same packs and its own @p lane , the lanes split each cloud's points, and the team
 *  keeps the farthest nearest square. Distances up to @p limit are exact; past it, the team may
 *  return early, even before reading a point, with a lower bound that also lies past @p limit . */
NUMKONG_DEVICE nk_f64_t nk_hausdorff_warp_packed_f32_rocm_(void const *a_packed, void const *b_packed, nk_f64_t limit,
                                                           unsigned lane) {
    nk_f64_t flip_distances[8];
    nk_hausdorff_flips_warp_packed_f32_rocm_(a_packed, b_packed, limit, lane, flip_distances);
    return nk_shapes_least_flip_f64_rocm_(flip_distances);
}

/** The Hausdorff distances between two packs of F16 points under each of the 8 flips on a team of
 *  32 lanes, which @c nk_hausdorff_warp_packed_f16_rocm_ reduces. Distances up to @p limit are
 *  exact; past it, the team may stop early, leaving each flip's lower bound, the least of which
 *  also lies past @p limit . */
NUMKONG_DEVICE void nk_hausdorff_flips_warp_packed_f16_rocm_(void const *a_packed, void const *b_packed, nk_f32_t limit,
                                                             unsigned lane, nk_f32_t *flip_distances) {
    nk_size_t const a_count = ((nk_shapes_packed_header_f32_t const *)a_packed)->points;
    nk_size_t const b_count = ((nk_shapes_packed_header_f32_t const *)b_packed)->points;
    // A non-finite pack makes every flip NaN, even against an empty cloud
    int const finite = nk_shapes_packs_finite_f16_simt_(a_packed, b_packed);
    if (!finite || !a_count || !b_count) {
        for (int flip = 0; flip != 8; ++flip)
            flip_distances[flip] = !finite ? nk_f32_nan_() : a_count == b_count ? 0 : NUMKONG_F32_INF;
        return;
    }
    nk_f32_t const bound = nk_hausdorff_bound_packed_f16_simt_(a_packed, b_packed);
    if (bound > limit) {
        for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = bound;
        return;
    }
    nk_size_t a_stride, b_stride;
    nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_simt_(a_packed, &a_stride);
    nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_simt_(b_packed, &b_stride);
    nk_f32_t const limit_squared = limit * limit;
    nk_f32_t farthest[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];
    for (int direction = 0; direction != 2; ++direction) {
        nk_f16_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;
        nk_size_t const outer_stride = direction ? b_stride : a_stride, inner_stride = direction ? a_stride : b_stride;
        nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count;
        // The pass runs on the inner cloud's unit, with the outer points moved onto it
        nk_f32_t const inner_unit = nk_shapes_unit_f16_simt_(direction ? a_packed : b_packed);
        nk_f32_t const outer_factor = nk_shapes_unit_f16_simt_(direction ? b_packed : a_packed) / inner_unit;
        nk_f32_t const squared_unit = inner_unit * inner_unit;
        for (nk_size_t first = 0; first < outer_count; first += 32) {
            nk_size_t const point = first + lane;
            if (point < outer_count) {
                nk_shapes_nearest_squares_f16_rocm_(
                    nk_shapes_coordinate_f16_simt_(outer_axes + point) * outer_factor,
                    nk_shapes_coordinate_f16_simt_(outer_axes + outer_stride + point) * outer_factor,
                    nk_shapes_coordinate_f16_simt_(outer_axes + 2 * outer_stride + point) * outer_factor, inner_axes,
                    inner_stride, inner_count, 0xFF, squared_unit, nearest);
                for (int flip = 0; flip != 8; ++flip)
                    farthest[flip] = nearest[flip] > farthest[flip] ? nearest[flip] : farthest[flip];
            }
            nk_f32_t least = NUMKONG_F32_INF;
            for (int flip = 0; flip != 8; ++flip) {
                for (unsigned offset = 16; offset; offset >>= 1) {
                    nk_f32_t const other = nk_shuffle_xor_f32_rocm_(farthest[flip], offset);
                    farthest[flip] = other > farthest[flip] ? other : farthest[flip];
                }
                least = farthest[flip] < least ? farthest[flip] : least;
            }
            if (least > limit_squared && __fsqrt_rn(least) > limit) {
                for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = __fsqrt_rn(farthest[flip]);
                return;
            }
        }
    }
    for (int flip = 0; flip != 8; ++flip) flip_distances[flip] = __fsqrt_rn(farthest[flip]);
}

/** The Hausdorff distance between two packs of F16 points on a team of 32 lanes. Every lane calls
 *  with the same packs and its own @p lane , the lanes split each cloud's points, and the team
 *  keeps the farthest nearest square. Distances up to @p limit are exact; past it, the team may
 *  return early, even before reading a point, with a lower bound that also lies past @p limit . */
NUMKONG_DEVICE nk_f32_t nk_hausdorff_warp_packed_f16_rocm_(void const *a_packed, void const *b_packed, nk_f32_t limit,
                                                           unsigned lane) {
    nk_f32_t flip_distances[8];
    nk_hausdorff_flips_warp_packed_f16_rocm_(a_packed, b_packed, limit, lane, flip_distances);
    return nk_shapes_least_flip_f32_rocm_(flip_distances);
}

#pragma endregion Chamfer and Hausdorff

#pragma region Memory Reach

/** Whether the device of @p stream reaches each side's pack head, the results of @p value_bytes
 *  each and the rotations of @p rows against every column cloud, and the workspace. Packs follow
 *  their heads, as one block holds both, and a query per pack costs more than all. */
NUMKONG_INLINE nk_status_t nk_shapes_accessible_rocm_(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, void const *results, nk_size_t rows,
                                                      nk_size_t results_stride, nk_size_t value_bytes,
                                                      void const *rotations, void const *workspace,
                                                      nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_size_t const a_clouds = (nk_size_t)((nk_shapes_packed_host_t const *)a_host)->clouds;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_host_t const *)b_host)->clouds;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    int const reached = nk_memory_accessible_rocm_(a_device, nk_shapes_head_bytes_serial_(a_clouds)) &&
                        nk_memory_accessible_rocm_(b_device, nk_shapes_head_bytes_serial_(columns)) &&
                        nk_memory_accessible_rocm_(results, (rows - 1) * results_stride + columns * value_bytes) &&
                        nk_memory_accessible_rocm_(rotations, rotations ? rows * columns * 9 * sizeof(nk_f32_t) : 0) &&
                        nk_memory_accessible_rocm_(workspace, workspace_bytes);
    nk_device_leave_rocm_(caller);
    return reached ? nk_success_k : nk_device_memory_mismatch_k;
}

#pragma endregion Memory Reach

#if NUMKONG_TARGET_ROCM
#pragma region Configuration

enum {

    /** Threads of each block of a team of blocks, a whole CDNA wavefront and two of RDNA and
     *  gfx1250, kept below CUDA's 128 until a device measures the wider reductions. */
    nk_shapes_large_team_rocm_k = 64,

    /** The largest cloud Gromov-Wasserstein scores whole on the walker entry, CUDA's until a device
     *  measures the crossover. */
    nk_shapes_small_cloud_rocm_k = 192,

    /** Threads of a block sorting pairs into size classes, one pair each per grid stride. */
    nk_shapes_classify_threads_rocm_k = 256,

    /** Wavefronts each execution unit keeps for every transport kernel, which caps a CDNA
     *  wavefront at 128 of its 512 vector registers, as CUDA caps its transport per thread. */
    nk_shapes_transport_waves_rocm_k = 4,
};

/** Teams of 32 lanes of @p kernel resident at once across the stream's device in blocks of
 *  @p threads , each with @p shared_bytes of dynamic shared memory. */
NUMKONG_INLINE nk_status_t nk_shapes_resident_warps_rocm_(void const *kernel, unsigned threads, nk_size_t shared_bytes,
                                                          nk_size_t *warps, nk_stream_t stream) {
    nk_status_t const raised = shared_bytes ? nk_kernel_shared_ceiling_rocm_(kernel, stream) : nk_success_k;
    if (raised != nk_success_k) return raised;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    int device = 0, multiprocessors = 0, per_multiprocessor = 0;
    hipError_t status = hipGetDevice(&device);
    if (status == hipSuccess)
        status = hipDeviceGetAttribute(&multiprocessors, hipDeviceAttributeMultiprocessorCount, device);
    if (status == hipSuccess)
        status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor, kernel, (int)threads, shared_bytes);
    nk_device_leave_rocm_(caller);
    *warps = (nk_size_t)multiprocessors * (nk_size_t)per_multiprocessor * (threads / nk_shapes_lanes_simt_k);
    return status == hipSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Whether blocks of 32 lanes of @p kernel keeping @p state_bytes in shared memory stay at least as
 *  many at once as over @p warp_slots slots of the workspace, or still hold every one of the
 *  @p items at once. */
NUMKONG_INLINE int nk_shapes_shared_costs_nothing_rocm_(void const *kernel, nk_size_t state_bytes, nk_size_t items,
                                                        nk_size_t warp_slots, nk_stream_t stream) {
    int shared_limit = 0;
    nk_size_t with_shared = 0, without_shared = 0;
    // The kernels' own shared variables take a few dozen bytes beside the dynamic ones
    if (nk_device_attribute_rocm_(hipDeviceAttributeMaxSharedMemoryPerBlock, &shared_limit, stream) != nk_success_k ||
        state_bytes + 1024 > (nk_size_t)shared_limit ||
        nk_shapes_resident_warps_rocm_(kernel, nk_shapes_lanes_simt_k, state_bytes, &with_shared, stream) !=
            nk_success_k ||
        nk_shapes_resident_warps_rocm_(kernel, nk_shapes_lanes_simt_k, 0, &without_shared, stream) != nk_success_k)
        return 0;
    nk_size_t const over_workspace = without_shared < warp_slots ? without_shared : warp_slots;
    return with_shared >= over_workspace || with_shared >= items;
}

/** The largest cloud a team of @p team threads holds in the device's shared memory, at
 *  @p point_bytes per coordinate. */
NUMKONG_INLINE nk_status_t nk_shapes_largest_supported_rocm_(unsigned team, nk_size_t point_bytes, nk_u32_t *largest,
                                                             nk_stream_t stream) {
    int shared_limit = 0;
    nk_status_t const status = nk_device_attribute_rocm_(hipDeviceAttributeMaxSharedMemoryPerBlock, &shared_limit,
                                                         stream);
    if (status != nk_success_k) return status;
    nk_u32_t low = 0, high = 1u << 16;
    while (low + 1 < high) {
        nk_u32_t const middle = (low + high) / 2;
        // The kernels' own shared variables take a few dozen bytes beside the dynamic ones
        if (nk_shapes_team_bytes_simt_(middle, middle, team, point_bytes) + 1024 <= (nk_size_t)shared_limit)
            low = middle;
        else high = middle;
    }
    *largest = low;
    return low ? nk_success_k : nk_unexpected_dimensions_k;
}

/** Zeroes the counters of the first @p used slots, @p stride bytes apart. */
NUMKONG_INLINE nk_status_t nk_shapes_zero_counters_rocm_(unsigned char *slots, nk_size_t stride, nk_size_t used,
                                                         nk_stream_t stream) {
    return hipMemset2DAsync(slots, stride, 0, 2 * sizeof(nk_u32_t), used, (hipStream_t)stream) == hipSuccess
               ? nk_success_k
               : nk_device_code_mismatch_k;
}

#pragma endregion Configuration

#pragma region Packs

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F32
static __global__ void __launch_bounds__(nk_shapes_classify_threads_rocm_k, 1)
    nk_shapes_classify_f32_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    for (nk_size_t slot_index = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; slot_index < schedule.pairs;
         slot_index += (nk_size_t)gridDim.x * blockDim.x) {
        nk_size_t const pair = schedule.pair_begin + slot_index;
        nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)nk_shapes_pack_simt_(
                                             schedule.a_packed, pair / schedule.columns))
                                  ->points;
        nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)nk_shapes_pack_simt_(
                                                schedule.b_packed, pair % schedule.columns))
                                     ->points;
        nk_shapes_classify_simt_(&schedule, slot_index, rows > columns ? rows : columns);
    }
}
#endif

#if NUMKONG_DTYPE_F16
static __global__ void __launch_bounds__(nk_shapes_classify_threads_rocm_k, 1)
    nk_shapes_classify_f16_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    for (nk_size_t slot_index = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; slot_index < schedule.pairs;
         slot_index += (nk_size_t)gridDim.x * blockDim.x) {
        nk_size_t const pair = schedule.pair_begin + slot_index;
        nk_u32_t const rows = ((nk_shapes_packed_header_f32_t const *)nk_shapes_pack_simt_(schedule.a_packed,
                                                                                           pair / schedule.columns))
                                  ->points;
        nk_u32_t const columns = ((nk_shapes_packed_header_f32_t const *)nk_shapes_pack_simt_(schedule.b_packed,
                                                                                              pair % schedule.columns))
                                     ->points;
        nk_shapes_classify_simt_(&schedule, slot_index, rows > columns ? rows : columns);
    }
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

/** Whether the device of @p stream reaches the points of clouds @p clouds_begin up to
 *  @p clouds_end , @p host_bytes of @p packed_host and @p device_bytes of @p packed_device , which
 *  a pack checks before writing either block. */
NUMKONG_INLINE nk_status_t nk_shapes_pack_reach_rocm_(void const *points, nk_size_t point_bytes,
                                                      nk_u32_t const *offsets, nk_size_t clouds,
                                                      void const *packed_host, nk_size_t host_bytes,
                                                      void const *packed_device, nk_size_t device_bytes,
                                                      nk_size_t clouds_begin, nk_size_t clouds_end,
                                                      nk_stream_t stream) {
    if (clouds_end > clouds) clouds_end = clouds;
    if (clouds_begin > clouds_end) clouds_begin = clouds_end;
    nk_size_t const first_point = offsets[clouds_begin];
    void const *range_points = (nk_byte_t const *)points + first_point * 3 * point_bytes;
    int caller = 0;
    nk_status_t const status = nk_device_enter_rocm_(stream, &caller);
    if (status != nk_success_k) return status;
    int const reached = nk_memory_accessible_rocm_(range_points,
                                                   (nk_size_t)(offsets[clouds_end] - first_point) * 3 * point_bytes) &&
                        nk_memory_accessible_rocm_(packed_host, host_bytes) &&
                        nk_memory_accessible_rocm_(packed_device, device_bytes);
    nk_device_leave_rocm_(caller);
    return reached ? nk_success_k : nk_device_memory_mismatch_k;
}

/** Queues the head of @p packed_host into @p packed_device in one copy, then @p kernel over clouds
 *  @p clouds_begin up to @p clouds_end on one warp each, given the range's first point and only
 *  its points, so ranges packed in any order on one stream land where the head says, then the
 *  range's poses of @p pose_bytes each back into the host block. */
NUMKONG_INLINE nk_status_t nk_shapes_pack_launch_rocm_(void const *kernel, void const *points, nk_size_t point_bytes,
                                                       nk_size_t pose_bytes, nk_u32_t const *offsets, nk_size_t clouds,
                                                       void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                       nk_size_t clouds_end, int normalized, nk_stream_t stream) {
    if (clouds_end > clouds) clouds_end = clouds;
    if (clouds_begin > clouds_end) clouds_begin = clouds_end;
    nk_size_t const head_bytes = nk_shapes_head_bytes_serial_(clouds);
    nk_byte_t *const host_poses = nk_shapes_head_poses_serial_(nk_shapes_host_head_serial_(packed_host), clouds);
    nk_byte_t *device_poses = nk_shapes_head_poses_serial_(packed_device, clouds);
    nk_size_t first_point = offsets[clouds_begin];
    void const *range_points = (nk_byte_t const *)points + first_point * 3 * point_bytes;
    nk_status_t status = nk_memory_copy_rocm_(packed_device, nk_shapes_host_head_serial_(packed_host), head_bytes,
                                              stream);
    if (status != nk_success_k || clouds_begin == clouds_end) return status;
    void *arguments[7] = {(void *)&range_points, (void *)&packed_device, (void *)&device_poses, (void *)&clouds,
                          (void *)&clouds_begin, (void *)&first_point,   (void *)&normalized};
    status = nk_launch_rocm_(kernel, clouds_end - clouds_begin, nk_shapes_lanes_simt_k, arguments, 0, stream);
    if (status != nk_success_k) return status;
    return nk_memory_copy_rocm_(host_poses + clouds_begin * pose_bytes, device_poses + clouds_begin * pose_bytes,
                                (clouds_end - clouds_begin) * pose_bytes, stream);
}

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F64

/** Packs each block's own cloud of the range on one warp, where the head its device block holds
 *  says, zeroes its slot's tail and copies its header into @p poses . */
static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, 1)
    nk_shapes_pack_f64_rocm_kernel_(nk_f64_t const *points, nk_byte_t *packed_device, nk_byte_t *poses,
                                    nk_size_t clouds, nk_size_t clouds_begin, nk_size_t first_point, int normalized) {
    nk_size_t const cloud = clouds_begin + blockIdx.x;
    nk_size_t first = 0, count = 0;
    nk_byte_t *pack = nk_shapes_pack_slot_simt_(packed_device, clouds, cloud, &first, &count);
    nk_shapes_pack_f64_rocm_(points + (first - first_point) * 3, count, pack, normalized);
    nk_shapes_pack_tail_simt_(pack, count, sizeof(nk_shapes_packed_header_f64_t), sizeof(nk_f64_t));
    nk_shapes_keep_pose_simt_(poses, cloud, clouds, pack, sizeof(nk_shapes_packed_header_f64_t));
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f64_rocm(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_status_t const status = nk_shapes_pack_sizes_f64_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f64_rocm(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream) {
    nk_size_t host_bytes = 0, device_bytes = 0, head_begin = 0, head_end = clouds;
    nk_status_t status = nk_shapes_pack_sizes_f64_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status == nk_success_k)
        status = nk_shapes_pack_reach_rocm_(points, sizeof(nk_f64_t), offsets, clouds, packed_host, host_bytes,
                                            packed_device, device_bytes, clouds_begin, clouds_end, stream);
    if (status == nk_success_k)
        status = nk_shapes_pack_head_f64_serial_(offsets, clouds, packed_host, &head_begin, &head_end);
    if (status != nk_success_k) return status;
    return nk_shapes_pack_launch_rocm_((void const *)&nk_shapes_pack_f64_rocm_kernel_, points, sizeof(nk_f64_t),
                                       sizeof(nk_shapes_packed_header_f64_t), offsets, clouds, packed_host,
                                       packed_device, clouds_begin, clouds_end, 0, stream);
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_rocm(nk_f64_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream) {
    nk_size_t host_bytes = 0, device_bytes = 0, head_begin = 0, head_end = clouds;
    nk_status_t status = nk_shapes_pack_sizes_f64_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status == nk_success_k)
        status = nk_shapes_pack_reach_rocm_(points, sizeof(nk_f64_t), offsets, clouds, packed_host, host_bytes,
                                            packed_device, device_bytes, clouds_begin, clouds_end, stream);
    if (status == nk_success_k)
        status = nk_shapes_pack_head_f64_serial_(offsets, clouds, packed_host, &head_begin, &head_end);
    if (status != nk_success_k) return status;
    return nk_shapes_pack_launch_rocm_((void const *)&nk_shapes_pack_f64_rocm_kernel_, points, sizeof(nk_f64_t),
                                       sizeof(nk_shapes_packed_header_f64_t), offsets, clouds, packed_host,
                                       packed_device, clouds_begin, clouds_end, 1, stream);
}
#endif

#if NUMKONG_DTYPE_F32

/** Packs each block's own cloud of the range on one warp, where the head its device block holds
 *  says, zeroes its slot's tail and copies its header into @p poses . */
static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, 1)
    nk_shapes_pack_f32_rocm_kernel_(nk_f32_t const *points, nk_byte_t *packed_device, nk_byte_t *poses,
                                    nk_size_t clouds, nk_size_t clouds_begin, nk_size_t first_point, int normalized) {
    nk_size_t const cloud = clouds_begin + blockIdx.x;
    nk_size_t first = 0, count = 0;
    nk_byte_t *pack = nk_shapes_pack_slot_simt_(packed_device, clouds, cloud, &first, &count);
    nk_shapes_pack_f32_rocm_(points + (first - first_point) * 3, count, pack, normalized);
    nk_shapes_pack_tail_simt_(pack, count, sizeof(nk_shapes_packed_header_f64_t), sizeof(nk_f32_t));
    nk_shapes_keep_pose_simt_(poses, cloud, clouds, pack, sizeof(nk_shapes_packed_header_f64_t));
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f32_rocm(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_status_t const status = nk_shapes_pack_sizes_f32_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f32_rocm(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream) {
    nk_size_t host_bytes = 0, device_bytes = 0, head_begin = 0, head_end = clouds;
    nk_status_t status = nk_shapes_pack_sizes_f32_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status == nk_success_k)
        status = nk_shapes_pack_reach_rocm_(points, sizeof(nk_f32_t), offsets, clouds, packed_host, host_bytes,
                                            packed_device, device_bytes, clouds_begin, clouds_end, stream);
    if (status == nk_success_k)
        status = nk_shapes_pack_head_f32_serial_(offsets, clouds, packed_host, &head_begin, &head_end);
    if (status != nk_success_k) return status;
    return nk_shapes_pack_launch_rocm_((void const *)&nk_shapes_pack_f32_rocm_kernel_, points, sizeof(nk_f32_t),
                                       sizeof(nk_shapes_packed_header_f64_t), offsets, clouds, packed_host,
                                       packed_device, clouds_begin, clouds_end, 0, stream);
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_rocm(nk_f32_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream) {
    nk_size_t host_bytes = 0, device_bytes = 0, head_begin = 0, head_end = clouds;
    nk_status_t status = nk_shapes_pack_sizes_f32_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status == nk_success_k)
        status = nk_shapes_pack_reach_rocm_(points, sizeof(nk_f32_t), offsets, clouds, packed_host, host_bytes,
                                            packed_device, device_bytes, clouds_begin, clouds_end, stream);
    if (status == nk_success_k)
        status = nk_shapes_pack_head_f32_serial_(offsets, clouds, packed_host, &head_begin, &head_end);
    if (status != nk_success_k) return status;
    return nk_shapes_pack_launch_rocm_((void const *)&nk_shapes_pack_f32_rocm_kernel_, points, sizeof(nk_f32_t),
                                       sizeof(nk_shapes_packed_header_f64_t), offsets, clouds, packed_host,
                                       packed_device, clouds_begin, clouds_end, 1, stream);
}
#endif

#if NUMKONG_DTYPE_F16

/** Packs each block's own cloud of the range on one warp, where the head its device block holds
 *  says, zeroes its slot's tail and copies its header into @p poses . */
static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, 1)
    nk_shapes_pack_f16_rocm_kernel_(nk_f16_t const *points, nk_byte_t *packed_device, nk_byte_t *poses,
                                    nk_size_t clouds, nk_size_t clouds_begin, nk_size_t first_point, int normalized) {
    nk_size_t const cloud = clouds_begin + blockIdx.x;
    nk_size_t first = 0, count = 0;
    nk_byte_t *pack = nk_shapes_pack_slot_simt_(packed_device, clouds, cloud, &first, &count);
    nk_shapes_pack_f16_rocm_(points + (first - first_point) * 3, count, pack, normalized);
    nk_shapes_pack_tail_simt_(pack, count, sizeof(nk_shapes_packed_header_f32_t), sizeof(nk_f16_t));
    nk_shapes_keep_pose_simt_(poses, cloud, clouds, pack, sizeof(nk_shapes_packed_header_f32_t));
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f16_rocm(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_status_t const status = nk_shapes_pack_sizes_f16_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f16_rocm(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream) {
    nk_size_t host_bytes = 0, device_bytes = 0, head_begin = 0, head_end = clouds;
    nk_status_t status = nk_shapes_pack_sizes_f16_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status == nk_success_k)
        status = nk_shapes_pack_reach_rocm_(points, sizeof(nk_f16_t), offsets, clouds, packed_host, host_bytes,
                                            packed_device, device_bytes, clouds_begin, clouds_end, stream);
    if (status == nk_success_k)
        status = nk_shapes_pack_head_f16_serial_(offsets, clouds, packed_host, &head_begin, &head_end);
    if (status != nk_success_k) return status;
    return nk_shapes_pack_launch_rocm_((void const *)&nk_shapes_pack_f16_rocm_kernel_, points, sizeof(nk_f16_t),
                                       sizeof(nk_shapes_packed_header_f32_t), offsets, clouds, packed_host,
                                       packed_device, clouds_begin, clouds_end, 0, stream);
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_rocm(nk_f16_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream) {
    nk_size_t host_bytes = 0, device_bytes = 0, head_begin = 0, head_end = clouds;
    nk_status_t status = nk_shapes_pack_sizes_f16_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status == nk_success_k)
        status = nk_shapes_pack_reach_rocm_(points, sizeof(nk_f16_t), offsets, clouds, packed_host, host_bytes,
                                            packed_device, device_bytes, clouds_begin, clouds_end, stream);
    if (status == nk_success_k)
        status = nk_shapes_pack_head_f16_serial_(offsets, clouds, packed_host, &head_begin, &head_end);
    if (status != nk_success_k) return status;
    return nk_shapes_pack_launch_rocm_((void const *)&nk_shapes_pack_f16_rocm_kernel_, points, sizeof(nk_f16_t),
                                       sizeof(nk_shapes_packed_header_f32_t), offsets, clouds, packed_host,
                                       packed_device, clouds_begin, clouds_end, 1, stream);
}
#endif

#endif // NUMKONG_FAMILY_SHAPES

#pragma endregion Packs

#pragma region Wasserstein Procrustes

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F32
/** Flips as items: teams of blocks over the workspace for one class, or blocks of 32 lanes taking
 *  the queue's items, each over its warp slot of the workspace or over shared memory. */
static __global__ void __launch_bounds__(nk_shapes_large_team_rocm_k, nk_shapes_transport_waves_rocm_k)
    nk_wassersteinprocrustes_packed_f32_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    extern __shared__ nk_u64_t nk_shapes_shared_rocm_[];
    __shared__ int last;
    nk_size_t const items = schedule.team_states
                                ? (schedule.class_slots ? (nk_size_t)*schedule.class_count : schedule.pairs) * 8
                                : schedule.items;
    nk_shapes_team_simt_t team;
    if (!nk_shapes_find_team_simt_(&schedule, items, &team)) return;
    if (team.region)
        nk_wassersteinprocrustes_walk_f32_rocm_(&schedule, &team, items, nk_shapes_shared_rocm_,
                                                team.region + nk_shapes_meeting_bytes_simt_k, &last);
    else
        nk_wassersteinprocrustes_walk_f32_rocm_(&schedule, &team, items, NUMKONG_NULL,
                                                schedule.warp_stride
                                                    ? schedule.warp_scratch + blockIdx.x * schedule.warp_stride
                                                    : (unsigned char *)nk_shapes_shared_rocm_,
                                                &last);
}
#endif

#if NUMKONG_DTYPE_F16
static __global__ void __launch_bounds__(nk_shapes_large_team_rocm_k, nk_shapes_transport_waves_rocm_k)
    nk_wassersteinprocrustes_packed_f16_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    extern __shared__ nk_u64_t nk_shapes_shared_rocm_[];
    __shared__ int last;
    nk_size_t const items = schedule.team_states
                                ? (schedule.class_slots ? (nk_size_t)*schedule.class_count : schedule.pairs) * 8
                                : schedule.items;
    nk_shapes_team_simt_t team;
    if (!nk_shapes_find_team_simt_(&schedule, items, &team)) return;
    if (team.region)
        nk_wassersteinprocrustes_walk_f16_rocm_(&schedule, &team, items, nk_shapes_shared_rocm_,
                                                team.region + nk_shapes_meeting_bytes_simt_k, &last);
    else
        nk_wassersteinprocrustes_walk_f16_rocm_(&schedule, &team, items, NUMKONG_NULL,
                                                schedule.warp_stride
                                                    ? schedule.warp_scratch + blockIdx.x * schedule.warp_stride
                                                    : (unsigned char *)nk_shapes_shared_rocm_,
                                                &last);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

/** Walks every pair in chunks of as many pairs as the workspace has slots. A light launch lists the
 *  chunk's pairs by the class of their larger cloud. Each class past one block's shared memory
 *  takes teams of blocks over the workspace. Any pair whose row cloud is above @p row_points or
 *  column cloud above @p column_points scores NaN. Then one launch of blocks of 32 lanes takes the
 *  flips of every other class from the queue, the largest clouds first, each block over a warp slot
 *  of the workspace sized for the largest of those classes, or over shared memory where that costs
 *  no resident teams. No call waits on the device. */
NUMKONG_INLINE nk_status_t nk_shapes_transport_launch_rocm_(void const *kernel, void const *classify_kernel,
                                                            nk_shapes_transport_schedule_simt_t schedule,
                                                            nk_size_t point_bytes, nk_size_t row_points,
                                                            nk_size_t column_points, void *workspace,
                                                            nk_size_t workspace_bytes, nk_stream_t stream) {
    if ((nk_size_t)workspace & (nk_default_alignment_k - 1)) return nk_misaligned_k;
    nk_size_t largest = row_points > column_points ? row_points : column_points;
    if (largest > nk_shapes_class_ceiling_simt_(nk_shapes_classes_simt_k - 1)) return nk_unexpected_dimensions_k;
    if (!largest) largest = 1; // empty clouds still finish on a walk, sized like the query's
    nk_size_t const team_stride = nk_shapes_team_stride_simt_(largest, point_bytes);
    nk_size_t const teams = nk_shapes_teams_simt_(largest, point_bytes);
    nk_size_t const head_bytes = nk_shapes_workspace_bytes_simt_(0, largest, point_bytes);
    nk_size_t const per_slot = nk_shapes_workspace_bytes_simt_(1, largest, point_bytes) - head_bytes;
    nk_size_t slots = workspace_bytes > head_bytes ? (workspace_bytes - head_bytes) / per_slot : 0;
    slots = slots < nk_shapes_pair_slots_simt_k ? slots : nk_shapes_pair_slots_simt_k;
    if (!slots) return nk_unexpected_dimensions_k;
    nk_u32_t supported = 0;
    nk_status_t status = nk_shapes_largest_supported_rocm_(nk_shapes_large_team_rocm_k, point_bytes, &supported,
                                                           stream);
    if (status != nk_success_k) return status;
    nk_size_t const pairs = schedule.rows * schedule.columns;
    nk_u32_t *counts = (nk_u32_t *)workspace, *lists = counts + nk_shapes_classes_simt_k + 2;
    schedule.queue = counts + nk_shapes_classes_simt_k;
    schedule.slots = (unsigned char *)(lists + nk_shapes_classes_simt_k * slots);
    schedule.slot_stride = nk_shapes_slot_bytes_simt_(), schedule.gromov = 0;
    schedule.class_counts = counts, schedule.row_points = (nk_u32_t)row_points;
    schedule.column_points = (nk_u32_t)column_points;
    unsigned char *team_states = schedule.slots + slots * schedule.slot_stride;
    nk_size_t const region_bytes = workspace_bytes - (nk_size_t)(team_states - (unsigned char *)workspace);
    schedule.team_stride = team_stride, schedule.teams = teams, schedule.warp_scratch = team_states;
    status = nk_shapes_zero_counters_rocm_(schedule.slots, schedule.slot_stride, pairs < slots ? pairs : slots, stream);
    for (nk_size_t begin = 0; begin < pairs && status == nk_success_k; begin += slots) {
        schedule.pair_begin = begin, schedule.pairs = pairs - begin < slots ? pairs - begin : slots;
        schedule.items = schedule.pairs * 8;
        schedule.class_count = counts, schedule.class_slots = lists, schedule.class_ceiling = (nk_u32_t)largest;
        schedule.team_states = NUMKONG_NULL;
        if (hipMemsetAsync(counts, 0, (nk_shapes_classes_simt_k + 1) * sizeof(nk_u32_t), (hipStream_t)stream) !=
            hipSuccess)
            return nk_device_code_mismatch_k;
        void *classify_arguments[1] = {(void *)&schedule};
        nk_size_t const classify_blocks = nk_size_divide_round_up_(schedule.pairs, nk_shapes_classify_threads_rocm_k);
        status = nk_launch_rocm_(classify_kernel, classify_blocks < 1024 ? classify_blocks : 1024,
                                 nk_shapes_classify_threads_rocm_k, classify_arguments, 0, stream);
        // Teams of blocks meet at counters the last chunk's warp slots may have overwritten
        if (status == nk_success_k && largest > supported)
            status = nk_shapes_zero_counters_rocm_(team_states, team_stride, teams, stream);
        nk_u32_t queued_class = 0, queued_ceiling = 0;
        int last = 0;
        for (nk_u32_t class_index = 0; !last && status == nk_success_k; ++class_index) {
            nk_u32_t const ceiling = nk_shapes_class_ceiling_simt_(class_index);
            last = ceiling >= largest || class_index + 1 == nk_shapes_classes_simt_k;
            nk_u32_t const class_ceiling = last ? (nk_u32_t)largest : ceiling;
            if (class_ceiling <= supported) {
                queued_class = class_index, queued_ceiling = class_ceiling;
                continue;
            }
            schedule.class_ceiling = class_ceiling, schedule.team_states = team_states;
            schedule.class_count = counts + class_index, schedule.class_slots = lists + class_index * schedule.pairs;
            status = nk_launch_cooperative_rocm_(kernel, nk_shapes_large_team_rocm_k,
                                                 nk_shapes_scratch_bytes_simt_(nk_shapes_large_team_rocm_k), &schedule,
                                                 stream);
        }
        if (status != nk_success_k || !queued_ceiling) continue;
        schedule.class_ceiling = queued_ceiling, schedule.team_states = NUMKONG_NULL;
        schedule.class_count = counts + queued_class, schedule.class_slots = lists;
        nk_size_t const state_bytes = nk_shapes_state_bytes_simt_(queued_ceiling, queued_ceiling, point_bytes);
        nk_size_t const warp_stride = nk_size_round_up_to_multiple_(state_bytes, 256);
        int const shared = nk_shapes_shared_costs_nothing_rocm_(kernel, state_bytes, schedule.items,
                                                                region_bytes / warp_stride, stream);
        schedule.warp_stride = shared ? 0 : warp_stride;
        nk_size_t const warp_slots = shared ? schedule.items : region_bytes / warp_stride;
        status = nk_launch_resident_rocm_(kernel, nk_shapes_lanes_simt_k, shared ? state_bytes : 0,
                                          schedule.items < warp_slots ? schedule.items : warp_slots, &schedule, stream);
    }
    return status;
}

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_rocm(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_size_t const largest = row_points > column_points ? row_points : column_points;
    if (largest > nk_shapes_class_ceiling_simt_(nk_shapes_classes_simt_k - 1)) return nk_unexpected_dimensions_k;
    nk_size_t const points = largest ? largest : 1;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_shapes_workspace_bytes_simt_(nk_shapes_pair_slots_simt_k, points,
                                                                      sizeof(nk_f64_t));
    workspace->device.smallest_bytes = nk_shapes_workspace_bytes_simt_(1, points, sizeof(nk_f64_t));
    workspace->device.bytes_per_slot = workspace->device.smallest_bytes -
                                       nk_shapes_workspace_bytes_simt_(0, points, sizeof(nk_f64_t));
    return nk_success_k;
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_rocm(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_size_t const largest = row_points > column_points ? row_points : column_points;
    if (largest > nk_shapes_class_ceiling_simt_(nk_shapes_classes_simt_k - 1)) return nk_unexpected_dimensions_k;
    nk_size_t const points = largest ? largest : 1;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_shapes_workspace_bytes_simt_(nk_shapes_pair_slots_simt_k, points,
                                                                      sizeof(nk_f32_t));
    workspace->device.smallest_bytes = nk_shapes_workspace_bytes_simt_(1, points, sizeof(nk_f32_t));
    workspace->device.bytes_per_slot = workspace->device.smallest_bytes -
                                       nk_shapes_workspace_bytes_simt_(0, points, sizeof(nk_f32_t));
    return nk_success_k;
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_rocm(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f64_t) - 1) || (nk_size_t)rotations & 3)
        return nk_misaligned_k;
    nk_shapes_transport_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f64_t),
                                                           schedule.rotations, workspace, workspace_bytes, stream);
    if (reached != nk_success_k) return reached;
    return nk_shapes_transport_launch_rocm_((void const *)&nk_wassersteinprocrustes_packed_f32_rocm_kernel_,
                                            (void const *)&nk_shapes_classify_f32_rocm_kernel_, schedule,
                                            sizeof(nk_f64_t), row_points, column_points, workspace, workspace_bytes,
                                            stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_rocm(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f32_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f32_t) - 1) || (nk_size_t)rotations & 3)
        return nk_misaligned_k;
    nk_shapes_transport_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f32_t),
                                                           schedule.rotations, workspace, workspace_bytes, stream);
    if (reached != nk_success_k) return reached;
    return nk_shapes_transport_launch_rocm_((void const *)&nk_wassersteinprocrustes_packed_f16_rocm_kernel_,
                                            (void const *)&nk_shapes_classify_f16_rocm_kernel_, schedule,
                                            sizeof(nk_f32_t), row_points, column_points, workspace, workspace_bytes,
                                            stream);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

#pragma endregion Wasserstein Procrustes

#pragma region Gromov Wasserstein

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F32
/** One team per start of each pair, the walk inlined once over shared memory and once over global
 *  memory, so that the block tier addresses its network as shared. */
static __global__ void __launch_bounds__(nk_shapes_large_team_rocm_k, nk_shapes_transport_waves_rocm_k)
    nk_gromovwassersteins_packed_f32_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    extern __shared__ nk_u64_t nk_shapes_shared_rocm_[];
    __shared__ int last;
    nk_shapes_team_simt_t team;
    if (!nk_shapes_find_team_simt_(&schedule, schedule.pairs * 3, &team)) return;
    if (team.region)
        nk_gromovwassersteins_walk_f32_rocm_(&schedule, &team, nk_shapes_shared_rocm_,
                                             team.region + nk_shapes_meeting_bytes_simt_k, &last);
    else
        nk_gromovwassersteins_walk_f32_rocm_(&schedule, &team, nk_shapes_shared_rocm_,
                                             (char *)nk_shapes_shared_rocm_ + nk_shapes_scratch_bytes_simt_(blockDim.x),
                                             &last);
}
#endif

#if NUMKONG_DTYPE_F16
static __global__ void __launch_bounds__(nk_shapes_large_team_rocm_k, nk_shapes_transport_waves_rocm_k)
    nk_gromovwassersteins_packed_f16_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    extern __shared__ nk_u64_t nk_shapes_shared_rocm_[];
    __shared__ int last;
    nk_shapes_team_simt_t team;
    if (!nk_shapes_find_team_simt_(&schedule, schedule.pairs * 3, &team)) return;
    if (team.region)
        nk_gromovwassersteins_walk_f16_rocm_(&schedule, &team, nk_shapes_shared_rocm_,
                                             team.region + nk_shapes_meeting_bytes_simt_k, &last);
    else
        nk_gromovwassersteins_walk_f16_rocm_(&schedule, &team, nk_shapes_shared_rocm_,
                                             (char *)nk_shapes_shared_rocm_ + nk_shapes_scratch_bytes_simt_(blockDim.x),
                                             &last);
}
#endif

#if NUMKONG_DTYPE_F32
/** One pair per block over the walker entry, its teams each over their own scratch in the
 *  workspace, for clouds a team's scans cover, and NaN for a pair above its side's bound. */
static __global__ void __launch_bounds__(nk_shapes_pair_threads_simt_k, nk_shapes_transport_waves_rocm_k)
    nk_gromovwassersteins_pairs_f32_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    __shared__ nk_f64_t records[(8 + 3) * nk_shapes_record_simt_k];
    unsigned const warps = blockDim.x / nk_shapes_lanes_simt_k, rank = threadIdx.x / nk_shapes_lanes_simt_k;
    void *scratch = schedule.slots + (blockIdx.x * warps + rank) * schedule.slot_stride;
    nk_f64_t *start_records = records + 8 * nk_shapes_record_simt_k;
    for (nk_size_t pair = blockIdx.x; pair < schedule.pairs; pair += gridDim.x) {
        void const *a = nk_shapes_pack_simt_(schedule.a_packed, pair / schedule.columns),
                   *b = nk_shapes_pack_simt_(schedule.b_packed, pair % schedule.columns);
        nk_size_t const rows = ((nk_shapes_packed_header_f64_t const *)a)->points;
        nk_size_t const columns = ((nk_shapes_packed_header_f64_t const *)b)->points;
        // An oversized pair finishes from a private record that no slower warp still reads
        if (rows > schedule.row_points || columns > schedule.column_points) {
            nk_f64_t const unsolvable = nk_f64_nan_();
            if (threadIdx.x == 0) nk_gromovwassersteins_finish_f32_rocm_(&schedule, pair, &unsolvable);
            continue;
        }
        nk_gromovwassersteins_warp_packed_f32_rocm_(a, b, scratch, records, rank, warps,
                                                    threadIdx.x % nk_shapes_lanes_simt_k);
        if (threadIdx.x == 0) nk_gromovwassersteins_finish_f32_rocm_(&schedule, pair, start_records);
    }
}

/** One pair per block of 32 lanes over the starts body, each flip and start in turn, for when the
 *  pairs fill every resident team, which a lean body keeps within the register cap. */
static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, nk_shapes_transport_waves_rocm_k)
    nk_gromovwassersteins_warp_pairs_f32_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    void *scratch = schedule.slots + blockIdx.x * schedule.slot_stride;
    for (nk_size_t pair = blockIdx.x; pair < schedule.pairs; pair += gridDim.x) {
        nk_f64_t records[3 * nk_shapes_record_simt_k];
        nk_gromovwassersteins_warp_starts_f32_rocm_(nk_shapes_pack_simt_(schedule.a_packed, pair / schedule.columns),
                                                    nk_shapes_pack_simt_(schedule.b_packed, pair % schedule.columns),
                                                    schedule.row_points, schedule.column_points, scratch, threadIdx.x,
                                                    schedule.rotations != NUMKONG_NULL, records);
        if (threadIdx.x == 0) nk_gromovwassersteins_finish_f32_rocm_(&schedule, pair, records);
    }
}
#endif

#if NUMKONG_DTYPE_F16
static __global__ void __launch_bounds__(nk_shapes_pair_threads_simt_k, nk_shapes_transport_waves_rocm_k)
    nk_gromovwassersteins_pairs_f16_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    __shared__ nk_f32_t records[(8 + 3) * nk_shapes_record_simt_k];
    unsigned const warps = blockDim.x / nk_shapes_lanes_simt_k, rank = threadIdx.x / nk_shapes_lanes_simt_k;
    void *scratch = schedule.slots + (blockIdx.x * warps + rank) * schedule.slot_stride;
    nk_f32_t *start_records = records + 8 * nk_shapes_record_simt_k;
    for (nk_size_t pair = blockIdx.x; pair < schedule.pairs; pair += gridDim.x) {
        void const *a = nk_shapes_pack_simt_(schedule.a_packed, pair / schedule.columns),
                   *b = nk_shapes_pack_simt_(schedule.b_packed, pair % schedule.columns);
        nk_u32_t const rows = ((nk_shapes_packed_header_f32_t const *)a)->points;
        nk_u32_t const columns = ((nk_shapes_packed_header_f32_t const *)b)->points;
        // An oversized pair finishes from a private record that no slower warp still reads
        if (rows > schedule.row_points || columns > schedule.column_points) {
            nk_f32_t const unsolvable = nk_f32_nan_();
            if (threadIdx.x == 0) nk_gromovwassersteins_finish_f16_rocm_(&schedule, pair, &unsolvable);
            continue;
        }
        nk_gromovwassersteins_warp_packed_f16_rocm_(a, b, scratch, records, rank, warps,
                                                    threadIdx.x % nk_shapes_lanes_simt_k);
        if (threadIdx.x == 0) nk_gromovwassersteins_finish_f16_rocm_(&schedule, pair, start_records);
    }
}

/** One pair per block of 32 lanes over the starts body, each flip and start in turn, for when the
 *  pairs fill every resident team, which a lean body keeps within the register cap. */
static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, nk_shapes_transport_waves_rocm_k)
    nk_gromovwassersteins_warp_pairs_f16_rocm_kernel_(nk_shapes_transport_schedule_simt_t const schedule) {
    void *scratch = schedule.slots + blockIdx.x * schedule.slot_stride;
    for (nk_size_t pair = blockIdx.x; pair < schedule.pairs; pair += gridDim.x) {
        nk_f32_t records[3 * nk_shapes_record_simt_k];
        nk_gromovwassersteins_warp_starts_f16_rocm_(nk_shapes_pack_simt_(schedule.a_packed, pair / schedule.columns),
                                                    nk_shapes_pack_simt_(schedule.b_packed, pair % schedule.columns),
                                                    schedule.row_points, schedule.column_points, scratch, threadIdx.x,
                                                    schedule.rotations != NUMKONG_NULL, records);
        if (threadIdx.x == 0) nk_gromovwassersteins_finish_f16_rocm_(&schedule, pair, records);
    }
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

/** Scores every pair, recording one whose row cloud is above @p row_points or column cloud above
 *  @p column_points as unsolvable. Up to the largest cloud a warp's scans cover, a block takes each
 *  pair whole on the walker entry: 8 warps while the pairs leave warps idle, else one, as many as
 *  the workspace holds scratch for. Above, the pairs go in chunks of as many as the workspace has
 *  slots: the flips of a chunk as queue items of blocks of 32 lanes, then its starts on a block
 *  each. Clouds past a block's shared memory take teams of blocks over the workspace for both. */
NUMKONG_INLINE nk_status_t nk_gromov_launch_rocm_(void const *flips_kernel, void const *starts_kernel,
                                                  void const *pairs_kernel, void const *warp_pairs_kernel,
                                                  nk_shapes_transport_schedule_simt_t schedule, nk_size_t point_bytes,
                                                  nk_size_t row_points, nk_size_t column_points, void *workspace,
                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
    if ((nk_size_t)workspace & (nk_default_alignment_k - 1)) return nk_misaligned_k;
    nk_size_t largest = row_points > column_points ? row_points : column_points;
    if (largest > nk_shapes_class_ceiling_simt_(nk_shapes_classes_simt_k - 1)) return nk_unexpected_dimensions_k;
    if (!largest) largest = 1; // empty clouds still finish on a walk, sized like the query's
    schedule.row_points = (nk_u32_t)row_points, schedule.column_points = (nk_u32_t)column_points;
    nk_status_t status = nk_success_k;
    if (largest <= nk_shapes_small_cloud_rocm_k) {
        schedule.slots = (unsigned char *)workspace;
        schedule.slot_stride = nk_size_round_up_to_multiple_(
            point_bytes == sizeof(nk_f64_t) ? nk_gromovwassersteins_warp_scratch_bytes_f32_simt_(largest)
                                            : nk_gromovwassersteins_warp_scratch_bytes_f16_simt_(largest),
            256);
        schedule.pair_begin = 0;
        schedule.pairs = schedule.rows * schedule.columns;
        nk_size_t const scratches = workspace_bytes / schedule.slot_stride;
        if (!scratches) return nk_unexpected_dimensions_k;
        nk_size_t resident = 0;
        status = nk_shapes_resident_warps_rocm_(pairs_kernel, nk_shapes_pair_threads_simt_k, 0, &resident, stream);
        if (status != nk_success_k) return status;
        unsigned const warps = schedule.pairs * 8 <= resident && scratches >= 8 ? 8 : 1;
        nk_size_t const blocks = scratches / warps;
        return nk_launch_resident_rocm_(warps == 1 ? warp_pairs_kernel : pairs_kernel, warps * nk_shapes_lanes_simt_k,
                                        0, blocks < schedule.pairs ? blocks : schedule.pairs, &schedule, stream);
    }
    // Pair slots fill the workspace beside the teams' states and the queue word, up to the query's
    nk_size_t const fixed_bytes = nk_gromov_workspace_bytes_simt_(0, largest, point_bytes);
    nk_size_t const slot_bytes = nk_gromov_slot_bytes_simt_(largest), most_slots = nk_gromov_slots_simt_(largest);
    nk_size_t const fitting = workspace_bytes > fixed_bytes ? (workspace_bytes - fixed_bytes) / slot_bytes : 0;
    if (!fitting) return nk_unexpected_dimensions_k;
    nk_u32_t supported = 0;
    status = nk_shapes_largest_supported_rocm_(nk_shapes_large_team_rocm_k, point_bytes, &supported, stream);
    if (status != nk_success_k) return status;
    nk_size_t const slots = fitting < most_slots ? fitting : most_slots, pairs = schedule.rows * schedule.columns;
    schedule.slots = (unsigned char *)workspace, schedule.slot_stride = nk_gromov_slot_bytes_simt_(largest);
    schedule.plans_offset = nk_shapes_slot_plans_simt_k, schedule.gromov_offset = nk_gromov_dense_offset_simt_(largest);
    schedule.gromov_stride = nk_shapes_gromov_bytes_simt_(largest);
    schedule.class_counts = NUMKONG_NULL, schedule.class_count = NUMKONG_NULL, schedule.class_slots = NUMKONG_NULL;
    schedule.class_ceiling = (nk_u32_t)largest, schedule.gromov = 1;
    schedule.team_states = NUMKONG_NULL, schedule.team_stride = nk_shapes_team_stride_simt_(largest, point_bytes);
    schedule.teams = nk_shapes_teams_simt_(largest, point_bytes);
    // The teams' states after the slots double as warp slots, and the queue word follows them
    unsigned char *team_states = (unsigned char *)workspace +
                                 nk_size_round_up_to_multiple_(slots * schedule.slot_stride, 256);
    schedule.warp_scratch = team_states;
    schedule.queue = (nk_u32_t *)(team_states + schedule.teams * schedule.team_stride);
    nk_size_t const state_bytes = nk_shapes_state_bytes_simt_(largest, largest, point_bytes);
    // The starts' dense steps want more threads than the flips' scans
    unsigned const starts_team = nk_shapes_large_team_rocm_k;
    nk_size_t const starts_shared_bytes = nk_shapes_team_bytes_simt_(largest, largest, starts_team, 0);
    status = nk_shapes_zero_counters_rocm_(schedule.slots, schedule.slot_stride, pairs < slots ? pairs : slots, stream);
    if (status == nk_success_k && largest > supported) {
        // Past one block's shared memory, teams of blocks keep their state after the slots
        schedule.team_states = team_states;
        status = nk_shapes_zero_counters_rocm_(schedule.team_states, schedule.team_stride, schedule.teams, stream);
    }
    for (nk_size_t begin = 0; begin < pairs && status == nk_success_k; begin += slots) {
        schedule.pair_begin = begin, schedule.pairs = pairs - begin < slots ? pairs - begin : slots;
        schedule.items = schedule.pairs * 8;
        if (schedule.team_states) {
            nk_size_t const scratch_bytes = nk_shapes_scratch_bytes_simt_(nk_shapes_large_team_rocm_k);
            status = nk_launch_cooperative_rocm_(flips_kernel, nk_shapes_large_team_rocm_k, scratch_bytes, &schedule,
                                                 stream);
            if (status == nk_success_k)
                status = nk_launch_cooperative_rocm_(starts_kernel, nk_shapes_large_team_rocm_k, scratch_bytes,
                                                     &schedule, stream);
            continue;
        }
        if (hipMemsetAsync(schedule.queue, 0, sizeof(nk_u32_t), (hipStream_t)stream) != hipSuccess)
            return nk_device_code_mismatch_k;
        nk_size_t const warp_stride = nk_size_round_up_to_multiple_(state_bytes, 256);
        nk_size_t const region_slots = schedule.teams * schedule.team_stride / warp_stride;
        int const shared = nk_shapes_shared_costs_nothing_rocm_(flips_kernel, state_bytes, schedule.items, region_slots,
                                                                stream);
        schedule.warp_stride = shared ? 0 : warp_stride;
        nk_size_t const warp_slots = shared ? schedule.items : region_slots;
        status = nk_launch_resident_rocm_(flips_kernel, nk_shapes_lanes_simt_k, shared ? state_bytes : 0,
                                          schedule.items < warp_slots ? schedule.items : warp_slots, &schedule, stream);
        if (status == nk_success_k)
            status = nk_launch_resident_rocm_(starts_kernel, starts_team, starts_shared_bytes, schedule.pairs * 3,
                                              &schedule, stream);
    }
    return status;
}

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_rocm(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_size_t const largest = row_points > column_points ? row_points : column_points;
    if (largest > nk_shapes_class_ceiling_simt_(nk_shapes_classes_simt_k - 1)) return nk_unexpected_dimensions_k;
    nk_size_t const points = largest ? largest : 1;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_gromov_workspace_bytes_simt_(nk_gromov_slots_simt_(points), points,
                                                                      sizeof(nk_f64_t));
    // Clouds a block solves whole take a warp's scratch each, larger ones a slot beside the teams
    int const whole = points <= nk_shapes_small_cloud_rocm_k;
    workspace->device.bytes_per_slot = whole ? nk_size_round_up_to_multiple_(
                                                   nk_gromovwassersteins_warp_scratch_bytes_f32_simt_(points), 256)
                                             : nk_gromov_slot_bytes_simt_(points);
    workspace->device.smallest_bytes = whole ? workspace->device.bytes_per_slot
                                             : nk_gromov_workspace_bytes_simt_(1, points, sizeof(nk_f64_t));
    return nk_success_k;
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_rocm(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_size_t const largest = row_points > column_points ? row_points : column_points;
    if (largest > nk_shapes_class_ceiling_simt_(nk_shapes_classes_simt_k - 1)) return nk_unexpected_dimensions_k;
    nk_size_t const points = largest ? largest : 1;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_gromov_workspace_bytes_simt_(nk_gromov_slots_simt_(points), points,
                                                                      sizeof(nk_f32_t));
    // Clouds a block solves whole take a warp's scratch each, larger ones a slot beside the teams
    int const whole = points <= nk_shapes_small_cloud_rocm_k;
    workspace->device.bytes_per_slot = whole ? nk_size_round_up_to_multiple_(
                                                   nk_gromovwassersteins_warp_scratch_bytes_f16_simt_(points), 256)
                                             : nk_gromov_slot_bytes_simt_(points);
    workspace->device.smallest_bytes = whole ? workspace->device.bytes_per_slot
                                             : nk_gromov_workspace_bytes_simt_(1, points, sizeof(nk_f32_t));
    return nk_success_k;
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_rocm(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f64_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f64_t) - 1) || (nk_size_t)rotations & 3)
        return nk_misaligned_k;
    nk_shapes_transport_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f64_t),
                                                           schedule.rotations, workspace, workspace_bytes, stream);
    if (reached != nk_success_k) return reached;
    return nk_gromov_launch_rocm_((void const *)&nk_wassersteinprocrustes_packed_f32_rocm_kernel_,
                                  (void const *)&nk_gromovwassersteins_packed_f32_rocm_kernel_,
                                  (void const *)&nk_gromovwassersteins_pairs_f32_rocm_kernel_,
                                  (void const *)&nk_gromovwassersteins_warp_pairs_f32_rocm_kernel_, schedule,
                                  sizeof(nk_f64_t), row_points, column_points, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_rocm(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f32_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f32_t) - 1) || (nk_size_t)rotations & 3)
        return nk_misaligned_k;
    nk_shapes_transport_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f32_t),
                                                           schedule.rotations, workspace, workspace_bytes, stream);
    if (reached != nk_success_k) return reached;
    return nk_gromov_launch_rocm_((void const *)&nk_wassersteinprocrustes_packed_f16_rocm_kernel_,
                                  (void const *)&nk_gromovwassersteins_packed_f16_rocm_kernel_,
                                  (void const *)&nk_gromovwassersteins_pairs_f16_rocm_kernel_,
                                  (void const *)&nk_gromovwassersteins_warp_pairs_f16_rocm_kernel_, schedule,
                                  sizeof(nk_f32_t), row_points, column_points, workspace, workspace_bytes, stream);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

#pragma endregion Gromov Wasserstein

#pragma region Chamfer and Hausdorff Schedules

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F32
static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, 1)
    nk_chamfers_packed_f32_rocm_kernel_(nk_shapes_schedule_simt_t const schedule) {
    nk_f64_t flip_distances[8];
    for (nk_size_t pair = blockIdx.x; pair < schedule.rows * schedule.columns; pair += gridDim.x) {
        nk_size_t const row = pair / schedule.columns, column = pair % schedule.columns;
        nk_chamfer_flips_warp_packed_f32_rocm_(nk_shapes_pack_simt_(schedule.a_packed, row),
                                               nk_shapes_pack_simt_(schedule.b_packed, column),
                                               (nk_f64_t)schedule.limit, threadIdx.x, flip_distances);
        if (threadIdx.x == 0) nk_shapes_write_best_flip_f64_rocm_(&schedule, row, column, flip_distances);
    }
}

static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, 1)
    nk_hausdorffs_packed_f32_rocm_kernel_(nk_shapes_schedule_simt_t const schedule) {
    nk_f64_t flip_distances[8];
    for (nk_size_t pair = blockIdx.x; pair < schedule.rows * schedule.columns; pair += gridDim.x) {
        nk_size_t const row = pair / schedule.columns, column = pair % schedule.columns;
        nk_hausdorff_flips_warp_packed_f32_rocm_(nk_shapes_pack_simt_(schedule.a_packed, row),
                                                 nk_shapes_pack_simt_(schedule.b_packed, column),
                                                 (nk_f64_t)schedule.limit, threadIdx.x, flip_distances);
        if (threadIdx.x == 0) nk_shapes_write_best_flip_f64_rocm_(&schedule, row, column, flip_distances);
    }
}
#endif

#if NUMKONG_DTYPE_F16
static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, 1)
    nk_chamfers_packed_f16_rocm_kernel_(nk_shapes_schedule_simt_t const schedule) {
    nk_f32_t flip_distances[8];
    for (nk_size_t pair = blockIdx.x; pair < schedule.rows * schedule.columns; pair += gridDim.x) {
        nk_size_t const row = pair / schedule.columns, column = pair % schedule.columns;
        nk_chamfer_flips_warp_packed_f16_rocm_(nk_shapes_pack_simt_(schedule.a_packed, row),
                                               nk_shapes_pack_simt_(schedule.b_packed, column),
                                               (nk_f32_t)schedule.limit, threadIdx.x, flip_distances);
        if (threadIdx.x == 0) nk_shapes_write_best_flip_f32_rocm_(&schedule, row, column, flip_distances);
    }
}

static __global__ void __launch_bounds__(nk_shapes_lanes_simt_k, 1)
    nk_hausdorffs_packed_f16_rocm_kernel_(nk_shapes_schedule_simt_t const schedule) {
    nk_f32_t flip_distances[8];
    for (nk_size_t pair = blockIdx.x; pair < schedule.rows * schedule.columns; pair += gridDim.x) {
        nk_size_t const row = pair / schedule.columns, column = pair % schedule.columns;
        nk_hausdorff_flips_warp_packed_f16_rocm_(nk_shapes_pack_simt_(schedule.a_packed, row),
                                                 nk_shapes_pack_simt_(schedule.b_packed, column),
                                                 (nk_f32_t)schedule.limit, threadIdx.x, flip_distances);
        if (threadIdx.x == 0) nk_shapes_write_best_flip_f32_rocm_(&schedule, row, column, flip_distances);
    }
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_rocm(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_rocm(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_chamfers_packed_f32_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f64_t) - 1) || (nk_size_t)rotations & 3)
        return nk_misaligned_k;
    nk_shapes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    schedule.limit = nk_shapes_limit_f64_to_f32_simt_(*limit);
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f64_t),
                                                           schedule.rotations, NUMKONG_NULL, 0, stream);
    if (reached != nk_success_k) return reached;
    return nk_launch_resident_rocm_((void const *)nk_chamfers_packed_f32_rocm_kernel_, nk_shapes_lanes_simt_k, 0,
                                    schedule.rows * schedule.columns, &schedule, stream);
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f64_t) - 1) || (nk_size_t)rotations & 3)
        return nk_misaligned_k;
    nk_shapes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    schedule.limit = nk_shapes_limit_f64_to_f32_simt_(*limit);
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f64_t),
                                                           schedule.rotations, NUMKONG_NULL, 0, stream);
    if (reached != nk_success_k) return reached;
    return nk_launch_resident_rocm_((void const *)nk_hausdorffs_packed_f32_rocm_kernel_, nk_shapes_lanes_simt_k, 0,
                                    schedule.rows * schedule.columns, &schedule, stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_chamfers_packed_f16_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f32_t) - 1) || (nk_size_t)rotations & 3)
        return nk_misaligned_k;
    nk_shapes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    schedule.limit = *limit;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f32_t),
                                                           schedule.rotations, NUMKONG_NULL, 0, stream);
    if (reached != nk_success_k) return reached;
    return nk_launch_resident_rocm_((void const *)nk_chamfers_packed_f16_rocm_kernel_, nk_shapes_lanes_simt_k, 0,
                                    schedule.rows * schedule.columns, &schedule, stream);
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f32_t) - 1) || (nk_size_t)rotations & 3)
        return nk_misaligned_k;
    nk_shapes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    schedule.limit = *limit;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f32_t),
                                                           schedule.rotations, NUMKONG_NULL, 0, stream);
    if (reached != nk_success_k) return reached;
    return nk_launch_resident_rocm_((void const *)nk_hausdorffs_packed_f16_rocm_kernel_, nk_shapes_lanes_simt_k, 0,
                                    schedule.rows * schedule.columns, &schedule, stream);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

#pragma endregion Chamfer and Hausdorff Schedules

#pragma region RMSD

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F64
static __global__ void __launch_bounds__(nk_rmsds_threads_simt_k, 1)
    nk_rmsds_packed_f64_rocm_kernel_(nk_shapes_schedule_simt_t const schedule) {
    nk_size_t const pairs = schedule.rows * schedule.columns;
    for (nk_size_t pair = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; pair < pairs;
         pair += (nk_size_t)gridDim.x * blockDim.x) {
        nk_size_t const row = pair / schedule.columns, column = pair % schedule.columns;
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(schedule.results, row * schedule.results_stride);
        results_row[column] = nk_rmsds_pair_f64_rocm_(nk_shapes_pack_simt_(schedule.a_packed, row),
                                                      nk_shapes_pack_simt_(schedule.b_packed, column));
    }
}
#endif

#if NUMKONG_DTYPE_F32
static __global__ void __launch_bounds__(nk_rmsds_threads_simt_k, 1)
    nk_rmsds_packed_f32_rocm_kernel_(nk_shapes_schedule_simt_t const schedule) {
    nk_size_t const pairs = schedule.rows * schedule.columns;
    for (nk_size_t pair = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; pair < pairs;
         pair += (nk_size_t)gridDim.x * blockDim.x) {
        nk_size_t const row = pair / schedule.columns, column = pair % schedule.columns;
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(schedule.results, row * schedule.results_stride);
        results_row[column] = nk_rmsds_pair_f32_rocm_(nk_shapes_pack_simt_(schedule.a_packed, row),
                                                      nk_shapes_pack_simt_(schedule.b_packed, column));
    }
}
#endif

#if NUMKONG_DTYPE_F16
static __global__ void __launch_bounds__(nk_rmsds_threads_simt_k, 1)
    nk_rmsds_packed_f16_rocm_kernel_(nk_shapes_schedule_simt_t const schedule) {
    nk_size_t const pairs = schedule.rows * schedule.columns;
    for (nk_size_t pair = blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x; pair < pairs;
         pair += (nk_size_t)gridDim.x * blockDim.x) {
        nk_size_t const row = pair / schedule.columns, column = pair % schedule.columns;
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(schedule.results, row * schedule.results_stride);
        results_row[column] = nk_rmsds_pair_f16_rocm_(nk_shapes_pack_simt_(schedule.a_packed, row),
                                                      nk_shapes_pack_simt_(schedule.b_packed, column));
    }
}
#endif

#if NUMKONG_DTYPE_F64
NUMKONG_API nk_status_t nk_rmsds_packed_f64_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f64_t) - 1)) return nk_misaligned_k;
    nk_shapes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    schedule.limit = 0;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f64_t),
                                                           schedule.rotations, NUMKONG_NULL, 0, stream);
    if (reached != nk_success_k) return reached;
    return nk_launch_resident_rocm_((void const *)nk_rmsds_packed_f64_rocm_kernel_, nk_rmsds_threads_simt_k, 0,
                                    nk_size_divide_round_up_(schedule.rows * schedule.columns, nk_rmsds_threads_simt_k),
                                    &schedule, stream);
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_rmsds_packed_f32_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f64_t) - 1)) return nk_misaligned_k;
    nk_shapes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    schedule.limit = 0;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f64_t),
                                                           schedule.rotations, NUMKONG_NULL, 0, stream);
    if (reached != nk_success_k) return reached;
    return nk_launch_resident_rocm_((void const *)nk_rmsds_packed_f32_rocm_kernel_, nk_rmsds_threads_simt_k, 0,
                                    nk_size_divide_round_up_(schedule.rows * schedule.columns, nk_rmsds_threads_simt_k),
                                    &schedule, stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_rmsds_packed_f16_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride) & (sizeof(nk_f32_t) - 1)) return nk_misaligned_k;
    nk_shapes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    schedule.limit = 0;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule.results,
                                                           schedule.rows, schedule.results_stride, sizeof(nk_f32_t),
                                                           schedule.rotations, NUMKONG_NULL, 0, stream);
    if (reached != nk_success_k) return reached;
    return nk_launch_resident_rocm_((void const *)nk_rmsds_packed_f16_rocm_kernel_, nk_rmsds_threads_simt_k, 0,
                                    nk_size_divide_round_up_(schedule.rows * schedule.columns, nk_rmsds_threads_simt_k),
                                    &schedule, stream);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

#pragma endregion RMSD
#pragma region Warping Procrustes

enum {

    /** Warp slots a Warping-Procrustes workspace record asks for to run at full speed. */
    nk_warpingprocrustes_fast_slots_rocm_k = 256,
};

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F32
static __global__ void __launch_bounds__(nk_alignments_lanes_simt_k, 1)
    nk_warpingprocrustes_packed_f32_rocm_kernel_(nk_warpingprocrustes_schedule_simt_t const schedule) {
    nk_warpingprocrustes_slot_f32_rocm_(&schedule, blockIdx.x, gridDim.x, threadIdx.x);
}
#endif

#if NUMKONG_DTYPE_F16
static __global__ void __launch_bounds__(nk_alignments_lanes_simt_k, 1)
    nk_warpingprocrustes_packed_f16_rocm_kernel_(nk_warpingprocrustes_schedule_simt_t const schedule) {
    nk_warpingprocrustes_slot_f16_rocm_(&schedule, blockIdx.x, gridDim.x, threadIdx.x);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

/** The bytes of one warp's slot, on a 256-byte boundary. */
NUMKONG_INLINE nk_size_t nk_warpingprocrustes_slot_bytes_rocm_(nk_size_t points) {
    return nk_size_round_up_to_multiple_(nk_warpingprocrustes_warp_bytes_simt_(points), 256);
}

NUMKONG_INLINE nk_status_t nk_warpingprocrustes_packed_workspace_rocm_(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_size_t const points = row_points > column_points ? row_points : column_points;
    if ((nk_u64_t)points >> 32) return nk_unexpected_dimensions_k;
    nk_size_t const slot = nk_warpingprocrustes_slot_bytes_rocm_(points);
    nk_size_t fastest_bytes;
    if (!nk_size_mul_checked_(slot, nk_warpingprocrustes_fast_slots_rocm_k, &fastest_bytes))
        return nk_unexpected_dimensions_k;
    workspace->device.fastest_bytes = fastest_bytes, workspace->device.smallest_bytes = slot;
    workspace->device.bytes_per_slot = slot;
    return nk_success_k;
}

/** Checks the host-side contract of a launch over the rectangle @p schedule holds, with each
 *  side's pack head, and fills the rest of it, leaving in @p blocks the warps to launch, one per
 *  slot the workspace holds, each scoring pairs in turn. */
NUMKONG_INLINE nk_status_t nk_warpingprocrustes_schedule_rocm_(
    nk_warpingprocrustes_schedule_simt_t *schedule, void const *a_host, void const *a_device, void const *b_host,
    void const *b_device, nk_size_t value_bytes, nk_size_t row_points, nk_size_t column_points, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream, nk_size_t *blocks) {
    *blocks = 0;
    nk_size_t const points = row_points > column_points ? row_points : column_points;
    if ((nk_u64_t)points >> 32) return nk_unexpected_dimensions_k;
    if ((uintptr_t)workspace & (nk_default_alignment_k - 1)) return nk_misaligned_k;
    nk_size_t const slot = nk_warpingprocrustes_slot_bytes_rocm_(points), slots = workspace_bytes / slot;
    if (!slots) return nk_unexpected_dimensions_k;
    nk_status_t const reached = nk_shapes_accessible_rocm_(a_host, a_device, b_host, b_device, schedule->results,
                                                           schedule->rows, schedule->results_stride, value_bytes,
                                                           schedule->rotations, workspace, workspace_bytes, stream);
    if (reached != nk_success_k) return reached;
    schedule->workspace = workspace, schedule->slot_bytes = slot, schedule->points = points;
    nk_size_t const pairs = schedule->rows * schedule->columns, reach = slots < pairs ? slots : pairs;
    *blocks = reach < 65535 ? reach : 65535;
    return nk_success_k;
}

#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_rocm(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(stream);
    return nk_warpingprocrustes_packed_workspace_rocm_(row_points, column_points, workspace);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_rocm(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(stream);
    return nk_warpingprocrustes_packed_workspace_rocm_(row_points, column_points, workspace);
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_rocm(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f64_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    nk_warpingprocrustes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    nk_size_t blocks = 0;
    nk_status_t const scheduled = nk_warpingprocrustes_schedule_rocm_(&schedule, a_host, a_device, b_host, b_device,
                                                                      sizeof(nk_f64_t), row_points, column_points,
                                                                      workspace, workspace_bytes, stream, &blocks);
    if (scheduled != nk_success_k || !blocks) return scheduled;
    void *arguments[1] = {&schedule};
    return nk_launch_rocm_((void const *)&nk_warpingprocrustes_packed_f32_rocm_kernel_, blocks,
                           nk_alignments_lanes_simt_k, arguments, 0, stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_rocm(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f32_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    nk_warpingprocrustes_schedule_simt_t schedule;
    schedule.a_packed = nk_shapes_packs_from_simt_(a_packed, rows_begin), schedule.b_packed = b_packed;
    schedule.results = (nk_byte_t *)results + rows_begin * results_stride;
    schedule.rotations = rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL;
    schedule.rows = rows_end - rows_begin, schedule.columns = columns, schedule.results_stride = results_stride;
    nk_size_t blocks = 0;
    nk_status_t const scheduled = nk_warpingprocrustes_schedule_rocm_(&schedule, a_host, a_device, b_host, b_device,
                                                                      sizeof(nk_f32_t), row_points, column_points,
                                                                      workspace, workspace_bytes, stream, &blocks);
    if (scheduled != nk_success_k || !blocks) return scheduled;
    void *arguments[1] = {&schedule};
    return nk_launch_rocm_((void const *)&nk_warpingprocrustes_packed_f16_rocm_kernel_, blocks,
                           nk_alignments_lanes_simt_k, arguments, 0, stream);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

#pragma endregion Warping Procrustes
#endif // NUMKONG_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_SHAPES_ROCM_CUH
