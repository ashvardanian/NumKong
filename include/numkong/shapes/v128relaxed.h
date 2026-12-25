/**
 *  @file include/numkong/shapes/v128relaxed.h
 *  @author Ash Vardanian
 *  @date March 10, 2026
 *  @brief Many-to-many shape distances between 3D point clouds for WASM Relaxed SIMD.
 *
 *  @sa c/numkong/shapes.h
 *
 *  Chamfer and Hausdorff broadcast one outer point and sweep the inner cloud a vector at a time,
 *  keeping the running minima of all 8 flips in vectors. A shuffle tree folds them into lanes of
 *  one vector per 4 flips, or per 2 in f64, so the square roots, sums and maxima run across flips.
 *  Squared distances are never −0 or NaN for finite packs, so the relaxed minima and maxima match
 *  the serial ones, and padded lanes take an infinite x, so they never win a minimum.
 *
 *  - Chamfer scores both directions in that one sweep. It widens the inner cloud once per pair into
 *    the 3 workspace axes past the reverse minima, as WASM has no @c f16 lanes and converting three
 *    axes per step costs more than the rest of the step
 *  - Hausdorff has no workspace, so @c f16 packs widen 4 points per load and @c f32 packs 2, and
 *    it runs each direction until every flip passes the limit, reading only the deciding points
 *
 *  Packing measures what it stores in the same sweep, in separate multiplies and adds.
 *
 *  The transport kinds run the serial simplex around tile pricing two arcs at a time. Arc costs
 *  round in separate multiplies and adds, never @c relaxed_madd, whose fusing differs between
 *  engines, and the scalar cost behind the tree's potentials runs the same lanes, so tree arcs keep
 *  a zero reduced cost.
 *  Equal clouds run the serial shortest paths around row relaxing in the same lanes, and a
 *  Gromov-Wasserstein step sums Dx × W in register tiles, unfused like every capability's.
 *
 *  RMSD sums four @c f16 points per step in f32 lanes, or two @c f32 or @c f64 points in f64 lanes,
 *  through the zero padding. It takes @c relaxed_madd, as no two of its sums must round alike, and
 *  leaves the SVD scalar.
 *
 *  @section shapes_v128relaxed_instructions Key WASM Shape Instructions
 *
 *  @verbatim
 *  Intrinsic                               Operation
 *  wasm_f64x2_promote_low_f32x4            Widens 2 f32 coordinates to f64
 *  wasm_f32x4_demote_f64x2_zero            Rounds 2 stored coordinates to f32
 *  wasm_i16x8_shuffle, wasm_i32x4_shuffle  Split interleaved points into axes for packing
 *  wasm_f32x4_relaxed_min                  Running minima, 1 instruction where pmin takes 2 on Arm
 *  wasm_i32x4_shuffle, wasm_i64x2_shuffle  Fold tree from 8 minima vectors to flips in lanes
 *  wasm_f32x4_sqrt, wasm_f64x2_sqrt        Distances of 4 or 2 flips at once
 *  wasm_v128_bitselect                     Infinite reduced costs past a row's priced arcs
 *  wasm_i64x2_bitmask                      First lane reaching a block's least reduced cost
 *  @endverbatim
 */
#ifndef NUMKONG_SHAPES_V128RELAXED_H
#define NUMKONG_SHAPES_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/types.h"            // `nk_i64_t`
#include "numkong/cast/serial.h"      // `nk_load_b64_serial_`
#include "numkong/cast/v128relaxed.h" // `nk_f16x4_to_f32x4_v128relaxed_`
#include "numkong/reduce/v128.h"      // `nk_reduce_add_f32x4_v128_`, `nk_reduce_add_f64x2_v128_`
#include "numkong/shapes/serial.h"    // `nk_shapes_simplex_next_tile_f16_serial_`, `nk_shapes_workspace_f64_serial_t`
#include "numkong/alignments/v128relaxed.h" // `nk_warping_stage_f64_v128relaxed_`
#include "numkong/dot/v128.h"               // `nk_dot2_f64x2_v128_`, `nk_dot_stable_sum_f64x2_v128_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#pragma STDC FP_CONTRACT OFF // float_control is ignored on WebAssembly, LoongArch and GPUs
#endif

/** The square root of @p number , which every SIMD128 engine computes exactly. */
NUMKONG_INLINE nk_f32_t nk_sqrt_f32_v128relaxed_(nk_f32_t number) {
    return wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat(number)), 0);
}

/** @copydoc nk_sqrt_f32_v128relaxed_ */
NUMKONG_INLINE nk_f64_t nk_sqrt_f64_v128relaxed_(nk_f64_t number) {
    return wasm_f64x2_extract_lane(wasm_f64x2_sqrt(wasm_f64x2_splat(number)), 0);
}

/** The reciprocal square root of @p number . */
NUMKONG_INLINE nk_f32_t nk_rsqrt_f32_v128relaxed_(nk_f32_t number) { return 1 / nk_sqrt_f32_v128relaxed_(number); }

/** @copydoc nk_rsqrt_f32_v128relaxed_ */
NUMKONG_INLINE nk_f64_t nk_rsqrt_f64_v128relaxed_(nk_f64_t number) { return 1 / nk_sqrt_f64_v128relaxed_(number); }

/** The parts of the 8 flips' squared distances from one outer point to a vector of inner points:
 *  flip f adds @p planar_f32x4 [f & 3] to @p depths_f32x4 [f >> 2]. */
NUMKONG_INLINE void nk_shapes_flip_parts_f32x4_v128relaxed_(v128_t outer_x_f32x4, v128_t outer_y_f32x4,
                                                            v128_t outer_z_f32x4, v128_t inner_x_f32x4,
                                                            v128_t inner_y_f32x4, v128_t inner_z_f32x4,
                                                            v128_t *planar_f32x4, v128_t *depths_f32x4) {
    // A flip negates an inner axis, turning its difference into a sum
    v128_t const minus_x_f32x4 = wasm_f32x4_sub(outer_x_f32x4, inner_x_f32x4);
    v128_t const plus_x_f32x4 = wasm_f32x4_add(outer_x_f32x4, inner_x_f32x4);
    v128_t const minus_y_f32x4 = wasm_f32x4_sub(outer_y_f32x4, inner_y_f32x4);
    v128_t const plus_y_f32x4 = wasm_f32x4_add(outer_y_f32x4, inner_y_f32x4);
    v128_t const minus_z_f32x4 = wasm_f32x4_sub(outer_z_f32x4, inner_z_f32x4);
    v128_t const plus_z_f32x4 = wasm_f32x4_add(outer_z_f32x4, inner_z_f32x4);
    v128_t const minus_xx_f32x4 = wasm_f32x4_mul(minus_x_f32x4, minus_x_f32x4);
    v128_t const plus_xx_f32x4 = wasm_f32x4_mul(plus_x_f32x4, plus_x_f32x4);
    v128_t const minus_yy_f32x4 = wasm_f32x4_mul(minus_y_f32x4, minus_y_f32x4);
    v128_t const plus_yy_f32x4 = wasm_f32x4_mul(plus_y_f32x4, plus_y_f32x4);
    planar_f32x4[0] = wasm_f32x4_add(minus_xx_f32x4, minus_yy_f32x4);
    planar_f32x4[1] = wasm_f32x4_add(plus_xx_f32x4, minus_yy_f32x4);
    planar_f32x4[2] = wasm_f32x4_add(minus_xx_f32x4, plus_yy_f32x4);
    planar_f32x4[3] = wasm_f32x4_add(plus_xx_f32x4, plus_yy_f32x4);
    depths_f32x4[0] = wasm_f32x4_mul(minus_z_f32x4, minus_z_f32x4);
    depths_f32x4[1] = wasm_f32x4_mul(plus_z_f32x4, plus_z_f32x4);
}

/** Lowers the running minima of the 8 flips by one outer point's squared distances to a vector
 *  of inner points. */
NUMKONG_INLINE void nk_shapes_lower_nearest_f32x4_v128relaxed_(v128_t outer_x_f32x4, v128_t outer_y_f32x4,
                                                               v128_t outer_z_f32x4, v128_t inner_x_f32x4,
                                                               v128_t inner_y_f32x4, v128_t inner_z_f32x4,
                                                               v128_t *nearest_f32x4) {
    v128_t planar_f32x4[4], depths_f32x4[2];
    nk_shapes_flip_parts_f32x4_v128relaxed_(outer_x_f32x4, outer_y_f32x4, outer_z_f32x4, inner_x_f32x4, inner_y_f32x4,
                                            inner_z_f32x4, planar_f32x4, depths_f32x4);
    for (int flip = 0; flip != 8; ++flip)
        nearest_f32x4[flip] = wasm_f32x4_relaxed_min(nearest_f32x4[flip],
                                                     wasm_f32x4_add(planar_f32x4[flip & 3], depths_f32x4[flip >> 2]));
}

/** @ref nk_shapes_lower_nearest_f32x4_v128relaxed_ that also lowers the same squares
 *  into the inner points' @p reverse_minima , 8 axes @p reverse_stride apart. */
NUMKONG_INLINE void nk_shapes_lower_mutual_f32x4_v128relaxed_(v128_t outer_x_f32x4, v128_t outer_y_f32x4,
                                                              v128_t outer_z_f32x4, v128_t inner_x_f32x4,
                                                              v128_t inner_y_f32x4, v128_t inner_z_f32x4,
                                                              v128_t *nearest_f32x4, nk_f32_t *reverse_minima,
                                                              nk_size_t reverse_stride) {
    v128_t planar_f32x4[4], depths_f32x4[2];
    nk_shapes_flip_parts_f32x4_v128relaxed_(outer_x_f32x4, outer_y_f32x4, outer_z_f32x4, inner_x_f32x4, inner_y_f32x4,
                                            inner_z_f32x4, planar_f32x4, depths_f32x4);
    for (int flip = 0; flip != 8; ++flip) {
        v128_t const squares_f32x4 = wasm_f32x4_add(planar_f32x4[flip & 3], depths_f32x4[flip >> 2]);
        nk_f32_t *reverse = reverse_minima + flip * reverse_stride;
        nearest_f32x4[flip] = wasm_f32x4_relaxed_min(nearest_f32x4[flip], squares_f32x4);
        wasm_v128_store(reverse, wasm_f32x4_relaxed_min(wasm_v128_load(reverse), squares_f32x4));
    }
}

/** The least of every flip's nearest squares over its lanes, flips 0 to 3 in the first vector and
 *  4 to 7 in the second, through a shuffle tree. */
NUMKONG_INLINE void nk_shapes_least_flips_f32x4_v128relaxed_(v128_t const *nearest_f32x4, v128_t *least_f32x4) {
    v128_t pairs_f32x4[4];
    for (int pair = 0; pair != 4; ++pair)
        pairs_f32x4[pair] = wasm_f32x4_relaxed_min(
            wasm_i32x4_shuffle(nearest_f32x4[2 * pair], nearest_f32x4[2 * pair + 1], 0, 1, 4, 5),
            wasm_i32x4_shuffle(nearest_f32x4[2 * pair], nearest_f32x4[2 * pair + 1], 2, 3, 6, 7));
    for (int half = 0; half != 2; ++half)
        least_f32x4[half] = wasm_f32x4_relaxed_min(
            wasm_i32x4_shuffle(pairs_f32x4[2 * half], pairs_f32x4[2 * half + 1], 0, 2, 4, 6),
            wasm_i32x4_shuffle(pairs_f32x4[2 * half], pairs_f32x4[2 * half + 1], 1, 3, 5, 7));
}

/** One @c f16 outer point times @p factor_f32x4 in @p outer_f32x4 , an axis broadcast per vector,
 *  converted in one go. */
NUMKONG_INLINE void nk_shapes_outer_point_f16_v128relaxed_(nk_f16_t const *outer_axes, nk_size_t outer_stride,
                                                           nk_size_t outer_index, v128_t factor_f32x4,
                                                           v128_t *outer_f32x4) {
    nk_u16_t const *outer_bits = (nk_u16_t const *)outer_axes;
    nk_b64_vec_t point_vec;
    point_vec.u16s[0] = outer_bits[outer_index], point_vec.u16s[1] = outer_bits[outer_stride + outer_index];
    point_vec.u16s[2] = outer_bits[2 * outer_stride + outer_index], point_vec.u16s[3] = 0;
    v128_t const point_f32x4 = wasm_f32x4_mul(nk_f16x4_to_f32x4_v128relaxed_(point_vec).v128, factor_f32x4);
    outer_f32x4[0] = wasm_i32x4_shuffle(point_f32x4, point_f32x4, 0, 0, 0, 0);
    outer_f32x4[1] = wasm_i32x4_shuffle(point_f32x4, point_f32x4, 1, 1, 1, 1);
    outer_f32x4[2] = wasm_i32x4_shuffle(point_f32x4, point_f32x4, 2, 2, 2, 2);
}

/** One outer point's sweep of @c f16 inner points in f32 lanes, four at a time, each times
 *  @p inner_factor_f32x4 , with an infinite x in the padded lanes of the last quadruple of a
 *  count off the multiple. */
NUMKONG_INLINE void nk_shapes_sweep_nearest_f16_v128relaxed_(v128_t const *outer_f32x4, nk_f16_t const *inner_axes,
                                                             nk_size_t inner_stride, nk_size_t inner_count,
                                                             v128_t inner_factor_f32x4, v128_t tail_u32x4,
                                                             v128_t *nearest_f32x4) {
    nk_size_t const quadruples_end = inner_count & ~(nk_size_t)3;
    nk_b64_vec_t inner_x_vec, inner_y_vec, inner_z_vec;
    for (nk_size_t inner_index = 0; inner_index != quadruples_end; inner_index += 4) {
        nk_load_b64_serial_(inner_axes + inner_index, &inner_x_vec);
        nk_load_b64_serial_(inner_axes + inner_stride + inner_index, &inner_y_vec);
        nk_load_b64_serial_(inner_axes + 2 * inner_stride + inner_index, &inner_z_vec);
        nk_shapes_lower_nearest_f32x4_v128relaxed_(
            outer_f32x4[0], outer_f32x4[1], outer_f32x4[2],
            wasm_f32x4_mul(nk_f16x4_to_f32x4_v128relaxed_(inner_x_vec).v128, inner_factor_f32x4),
            wasm_f32x4_mul(nk_f16x4_to_f32x4_v128relaxed_(inner_y_vec).v128, inner_factor_f32x4),
            wasm_f32x4_mul(nk_f16x4_to_f32x4_v128relaxed_(inner_z_vec).v128, inner_factor_f32x4), nearest_f32x4);
    }
    if (quadruples_end != inner_count) {
        nk_load_b64_serial_(inner_axes + quadruples_end, &inner_x_vec);
        nk_load_b64_serial_(inner_axes + inner_stride + quadruples_end, &inner_y_vec);
        nk_load_b64_serial_(inner_axes + 2 * inner_stride + quadruples_end, &inner_z_vec);
        nk_shapes_lower_nearest_f32x4_v128relaxed_(
            outer_f32x4[0], outer_f32x4[1], outer_f32x4[2],
            wasm_v128_bitselect(wasm_f32x4_mul(nk_f16x4_to_f32x4_v128relaxed_(inner_x_vec).v128, inner_factor_f32x4),
                                wasm_f32x4_splat(NUMKONG_F32_INF), tail_u32x4),
            wasm_f32x4_mul(nk_f16x4_to_f32x4_v128relaxed_(inner_y_vec).v128, inner_factor_f32x4),
            wasm_f32x4_mul(nk_f16x4_to_f32x4_v128relaxed_(inner_z_vec).v128, inner_factor_f32x4), nearest_f32x4);
    }
}

/** Fused Chamfer flips of the @c f16 pair @p views opened, in f32 lanes on the pair's unit. The 3
 *  axes past the reverse minima hold the inner cloud widened once per pair, its padded lanes with
 *  an infinite x, and padded reverse lanes hold zeros that no square lowers, so neither the sweep
 *  nor the roots treat a tail apart. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f16_v128relaxed_(nk_shapes_mutual_f16_t const *views, nk_f32_t limit,
                                                             nk_f32_t *chamfers) {
    nk_size_t const reverse_stride = views->reverse_stride, inner_count = views->inner_count;
    nk_f32_t *reverse_minima = views->reverse_minima, *inner_axes = reverse_minima + 8 * reverse_stride;
    v128_t const infinity_f32x4 = wasm_f32x4_splat(NUMKONG_F32_INF);
    for (nk_size_t index = 0; index < 8 * reverse_stride; index += 4)
        wasm_v128_store(reverse_minima + index, infinity_f32x4);
    v128_t const inner_factor_f32x4 = wasm_f32x4_splat(views->inner_factor);
    v128_t const outer_factor_f32x4 = wasm_f32x4_splat(views->outer_factor);
    nk_b64_vec_t inner_vec;
    for (nk_size_t axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0; index < inner_count; index += 4) {
            nk_load_b64_serial_(views->inner_axes + axis * views->inner_stride + index, &inner_vec);
            wasm_v128_store(inner_axes + axis * reverse_stride + index,
                            wasm_f32x4_mul(nk_f16x4_to_f32x4_v128relaxed_(inner_vec).v128, inner_factor_f32x4));
        }
    for (nk_size_t index = inner_count; index & 3; ++index) {
        inner_axes[index] = NUMKONG_F32_INF;
        for (int flip = 0; flip != 8; ++flip) reverse_minima[flip * reverse_stride + index] = 0;
    }
    nk_f32_t const *inner_y = inner_axes + reverse_stride, *inner_z = inner_axes + 2 * reverse_stride;
    nk_f32_t const outer_points = (nk_f32_t)views->outer_count, inner_points = (nk_f32_t)inner_count;
    nk_f32_t const unit_limit = limit / views->unit;
    v128_t const threshold_f32x4 = wasm_f32x4_splat(2 * unit_limit * outer_points);
    v128_t sums_f32x4[2] = {wasm_f32x4_splat(0), wasm_f32x4_splat(0)};
    v128_t outer_f32x4[3], nearest_f32x4[8], least_f32x4[2];
    nk_f32_t sums[8];
    for (nk_size_t outer_index = 0; outer_index != views->outer_count; ++outer_index) {
        nk_shapes_outer_point_f16_v128relaxed_(views->outer_axes, views->outer_stride, outer_index, outer_factor_f32x4,
                                               outer_f32x4);
        for (int flip = 0; flip != 8; ++flip) nearest_f32x4[flip] = infinity_f32x4;
        for (nk_size_t inner_index = 0; inner_index < inner_count; inner_index += 4)
            nk_shapes_lower_mutual_f32x4_v128relaxed_(
                outer_f32x4[0], outer_f32x4[1], outer_f32x4[2], wasm_v128_load(inner_axes + inner_index),
                wasm_v128_load(inner_y + inner_index), wasm_v128_load(inner_z + inner_index), nearest_f32x4,
                reverse_minima + inner_index, reverse_stride);
        nk_shapes_least_flips_f32x4_v128relaxed_(nearest_f32x4, least_f32x4);
        sums_f32x4[0] = wasm_f32x4_add(sums_f32x4[0], wasm_f32x4_sqrt(least_f32x4[0]));
        sums_f32x4[1] = wasm_f32x4_add(sums_f32x4[1], wasm_f32x4_sqrt(least_f32x4[1]));
        if (wasm_i32x4_all_true(wasm_v128_and(wasm_f32x4_gt(sums_f32x4[0], threshold_f32x4),
                                              wasm_f32x4_gt(sums_f32x4[1], threshold_f32x4)))) {
            wasm_v128_store(sums, sums_f32x4[0]), wasm_v128_store(sums + 4, sums_f32x4[1]);
            if (nk_shapes_mutual_past_limit_f32_serial_(sums, outer_points, unit_limit, views->unit, chamfers)) return;
        }
    }
    wasm_v128_store(sums, sums_f32x4[0]), wasm_v128_store(sums + 4, sums_f32x4[1]);
    for (int flip = 0; flip != 8; ++flip) {
        nk_f32_t const *reverse = reverse_minima + flip * reverse_stride;
        v128_t sum_f32x4 = wasm_f32x4_splat(0);
        for (nk_size_t index = 0; index < inner_count; index += 4)
            sum_f32x4 = wasm_f32x4_add(sum_f32x4, wasm_f32x4_sqrt(wasm_v128_load(reverse + index)));
        chamfers[flip] = (sums[flip] / outer_points + nk_reduce_add_f32x4_v128_(sum_f32x4) / inner_points) / 2 *
                         views->unit;
    }
}

/** Hausdorff flips of @c f16 packs in f32 lanes on the pair's unit: a pair stops once every flip's
 *  farthest square passes @p limit , whose square rounds, so the distance confirms it. */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f16_v128relaxed_(void const *row_packed, void const *column_packed,
                                                               nk_f32_t limit, nk_f32_t *hausdorffs) {
    nk_size_t const rows = ((nk_shapes_packed_header_f32_t const *)row_packed)->points;
    nk_size_t const columns = ((nk_shapes_packed_header_f32_t const *)column_packed)->points;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = rows == columns ? 0 : NUMKONG_F32_INF;
        return;
    }
    nk_f32_t factors[2];
    nk_f32_t const unit = nk_shapes_pair_unit_f32_serial_(row_packed, column_packed, factors);
    nk_f32_t const gap = nk_shapes_radius_gap_f32_serial_(row_packed, column_packed);
    limit /= unit;
    if (gap > limit) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = gap * unit;
        return;
    }
    nk_size_t row_stride, column_stride;
    nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_serial_(row_packed, &row_stride);
    nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_serial_(column_packed, &column_stride);
    nk_b128_vec_t row_tail_vec, column_tail_vec;
    for (nk_size_t lane = 0; lane != 4; ++lane) {
        row_tail_vec.u32s[lane] = (rows & ~(nk_size_t)3) + lane < rows ? ~0u : 0;
        column_tail_vec.u32s[lane] = (columns & ~(nk_size_t)3) + lane < columns ? ~0u : 0;
    }
    nk_f32_t const limit_squared = limit * limit;
    v128_t const limit_f32x4 = wasm_f32x4_splat(limit), limit_squared_f32x4 = wasm_f32x4_splat(limit_squared);
    v128_t const infinity_f32x4 = wasm_f32x4_splat(NUMKONG_F32_INF);
    v128_t farthest_f32x4[2] = {wasm_f32x4_splat(0), wasm_f32x4_splat(0)};
    v128_t outer_f32x4[3], nearest_f32x4[8], least_f32x4[2];
    int rejected = 0;
    for (int direction = 0; direction != 2 && !rejected; ++direction) {
        nk_f16_t const *outer_axes = direction ? column_axes : row_axes;
        nk_f16_t const *inner_axes = direction ? row_axes : column_axes;
        nk_size_t const outer_stride = direction ? column_stride : row_stride;
        nk_size_t const inner_stride = direction ? row_stride : column_stride;
        nk_size_t const outer_count = direction ? columns : rows, inner_count = direction ? rows : columns;
        v128_t const tail_u32x4 = direction ? row_tail_vec.v128 : column_tail_vec.v128;
        v128_t const outer_factor_f32x4 = wasm_f32x4_splat(factors[direction]);
        v128_t const inner_factor_f32x4 = wasm_f32x4_splat(factors[!direction]);
        for (nk_size_t outer_index = 0; outer_index != outer_count && !rejected; ++outer_index) {
            nk_shapes_outer_point_f16_v128relaxed_(outer_axes, outer_stride, outer_index, outer_factor_f32x4,
                                                   outer_f32x4);
            for (int flip = 0; flip != 8; ++flip) nearest_f32x4[flip] = infinity_f32x4;
            nk_shapes_sweep_nearest_f16_v128relaxed_(outer_f32x4, inner_axes, inner_stride, inner_count,
                                                     inner_factor_f32x4, tail_u32x4, nearest_f32x4);
            nk_shapes_least_flips_f32x4_v128relaxed_(nearest_f32x4, least_f32x4);
            farthest_f32x4[0] = wasm_f32x4_relaxed_max(farthest_f32x4[0], least_f32x4[0]);
            farthest_f32x4[1] = wasm_f32x4_relaxed_max(farthest_f32x4[1], least_f32x4[1]);
            rejected = wasm_i32x4_all_true(wasm_v128_and(wasm_f32x4_gt(farthest_f32x4[0], limit_squared_f32x4),
                                                         wasm_f32x4_gt(farthest_f32x4[1], limit_squared_f32x4))) &&
                       wasm_i32x4_all_true(
                           wasm_v128_and(wasm_f32x4_gt(wasm_f32x4_sqrt(farthest_f32x4[0]), limit_f32x4),
                                         wasm_f32x4_gt(wasm_f32x4_sqrt(farthest_f32x4[1]), limit_f32x4)));
        }
    }
    v128_t const unit_f32x4 = wasm_f32x4_splat(unit);
    wasm_v128_store(hausdorffs, wasm_f32x4_mul(wasm_f32x4_sqrt(farthest_f32x4[0]), unit_f32x4));
    wasm_v128_store(hausdorffs + 4, wasm_f32x4_mul(wasm_f32x4_sqrt(farthest_f32x4[1]), unit_f32x4));
}

/** @copydoc nk_shapes_flip_parts_f32x4_v128relaxed_ */
NUMKONG_INLINE void nk_shapes_flip_parts_f64x2_v128relaxed_(v128_t outer_x_f64x2, v128_t outer_y_f64x2,
                                                            v128_t outer_z_f64x2, v128_t inner_x_f64x2,
                                                            v128_t inner_y_f64x2, v128_t inner_z_f64x2,
                                                            v128_t *planar_f64x2, v128_t *depths_f64x2) {
    v128_t const minus_x_f64x2 = wasm_f64x2_sub(outer_x_f64x2, inner_x_f64x2);
    v128_t const plus_x_f64x2 = wasm_f64x2_add(outer_x_f64x2, inner_x_f64x2);
    v128_t const minus_y_f64x2 = wasm_f64x2_sub(outer_y_f64x2, inner_y_f64x2);
    v128_t const plus_y_f64x2 = wasm_f64x2_add(outer_y_f64x2, inner_y_f64x2);
    v128_t const minus_z_f64x2 = wasm_f64x2_sub(outer_z_f64x2, inner_z_f64x2);
    v128_t const plus_z_f64x2 = wasm_f64x2_add(outer_z_f64x2, inner_z_f64x2);
    v128_t const minus_xx_f64x2 = wasm_f64x2_mul(minus_x_f64x2, minus_x_f64x2);
    v128_t const plus_xx_f64x2 = wasm_f64x2_mul(plus_x_f64x2, plus_x_f64x2);
    v128_t const minus_yy_f64x2 = wasm_f64x2_mul(minus_y_f64x2, minus_y_f64x2);
    v128_t const plus_yy_f64x2 = wasm_f64x2_mul(plus_y_f64x2, plus_y_f64x2);
    planar_f64x2[0] = wasm_f64x2_add(minus_xx_f64x2, minus_yy_f64x2);
    planar_f64x2[1] = wasm_f64x2_add(plus_xx_f64x2, minus_yy_f64x2);
    planar_f64x2[2] = wasm_f64x2_add(minus_xx_f64x2, plus_yy_f64x2);
    planar_f64x2[3] = wasm_f64x2_add(plus_xx_f64x2, plus_yy_f64x2);
    depths_f64x2[0] = wasm_f64x2_mul(minus_z_f64x2, minus_z_f64x2);
    depths_f64x2[1] = wasm_f64x2_mul(plus_z_f64x2, plus_z_f64x2);
}

/** @copydoc nk_shapes_lower_nearest_f32x4_v128relaxed_ */
NUMKONG_INLINE void nk_shapes_lower_nearest_f64x2_v128relaxed_(v128_t outer_x_f64x2, v128_t outer_y_f64x2,
                                                               v128_t outer_z_f64x2, v128_t inner_x_f64x2,
                                                               v128_t inner_y_f64x2, v128_t inner_z_f64x2,
                                                               v128_t *nearest_f64x2) {
    v128_t planar_f64x2[4], depths_f64x2[2];
    nk_shapes_flip_parts_f64x2_v128relaxed_(outer_x_f64x2, outer_y_f64x2, outer_z_f64x2, inner_x_f64x2, inner_y_f64x2,
                                            inner_z_f64x2, planar_f64x2, depths_f64x2);
    for (int flip = 0; flip != 8; ++flip)
        nearest_f64x2[flip] = wasm_f64x2_relaxed_min(nearest_f64x2[flip],
                                                     wasm_f64x2_add(planar_f64x2[flip & 3], depths_f64x2[flip >> 2]));
}

/** @copydoc nk_shapes_lower_mutual_f32x4_v128relaxed_ */
NUMKONG_INLINE void nk_shapes_lower_mutual_f64x2_v128relaxed_(v128_t outer_x_f64x2, v128_t outer_y_f64x2,
                                                              v128_t outer_z_f64x2, v128_t inner_x_f64x2,
                                                              v128_t inner_y_f64x2, v128_t inner_z_f64x2,
                                                              v128_t *nearest_f64x2, nk_f64_t *reverse_minima,
                                                              nk_size_t reverse_stride) {
    v128_t planar_f64x2[4], depths_f64x2[2];
    nk_shapes_flip_parts_f64x2_v128relaxed_(outer_x_f64x2, outer_y_f64x2, outer_z_f64x2, inner_x_f64x2, inner_y_f64x2,
                                            inner_z_f64x2, planar_f64x2, depths_f64x2);
    for (int flip = 0; flip != 8; ++flip) {
        v128_t const squares_f64x2 = wasm_f64x2_add(planar_f64x2[flip & 3], depths_f64x2[flip >> 2]);
        nk_f64_t *reverse = reverse_minima + flip * reverse_stride;
        nearest_f64x2[flip] = wasm_f64x2_relaxed_min(nearest_f64x2[flip], squares_f64x2);
        wasm_v128_store(reverse, wasm_f64x2_relaxed_min(wasm_v128_load(reverse), squares_f64x2));
    }
}

/** The least of every flip's nearest squares over its lanes, two flips per vector. */
NUMKONG_INLINE void nk_shapes_least_flips_f64x2_v128relaxed_(v128_t const *nearest_f64x2, v128_t *least_f64x2) {
    for (int pair = 0; pair != 4; ++pair)
        least_f64x2[pair] = wasm_f64x2_relaxed_min(
            wasm_i64x2_shuffle(nearest_f64x2[2 * pair], nearest_f64x2[2 * pair + 1], 0, 2),
            wasm_i64x2_shuffle(nearest_f64x2[2 * pair], nearest_f64x2[2 * pair + 1], 1, 3));
}

/** One outer point's sweep of @c f32 inner points in f64 lanes, two at a time, each times
 *  @p inner_factor_f64x2 , the odd last point in @p odd_f64x2 , built once per direction already
 *  times it, with an infinite x in its padded lane. */
NUMKONG_INLINE void nk_shapes_sweep_nearest_f32_v128relaxed_(v128_t const *outer_f64x2, nk_f32_t const *inner_axes,
                                                             nk_size_t inner_stride, nk_size_t inner_count,
                                                             v128_t inner_factor_f64x2, v128_t const *odd_f64x2,
                                                             v128_t *nearest_f64x2) {
    nk_size_t const pairs_end = inner_count & ~(nk_size_t)1;
    for (nk_size_t inner_index = 0; inner_index != pairs_end; inner_index += 2)
        nk_shapes_lower_nearest_f64x2_v128relaxed_(
            outer_f64x2[0], outer_f64x2[1], outer_f64x2[2],
            wasm_f64x2_mul(wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(inner_axes + inner_index)),
                           inner_factor_f64x2),
            wasm_f64x2_mul(wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(inner_axes + inner_stride + inner_index)),
                           inner_factor_f64x2),
            wasm_f64x2_mul(
                wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(inner_axes + 2 * inner_stride + inner_index)),
                inner_factor_f64x2),
            nearest_f64x2);
    if (pairs_end != inner_count)
        nk_shapes_lower_nearest_f64x2_v128relaxed_(outer_f64x2[0], outer_f64x2[1], outer_f64x2[2], odd_f64x2[0],
                                                   odd_f64x2[1], odd_f64x2[2], nearest_f64x2);
}

/** Fused Chamfer flips of the @c f32 pair @p views opened, in f64 lanes on the pair's unit,
 *  widening the inner cloud once per pair as the @c f16 ones do. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f32_v128relaxed_(nk_shapes_mutual_f32_t const *views, nk_f64_t limit,
                                                             nk_f64_t *chamfers) {
    nk_size_t const reverse_stride = views->reverse_stride, inner_count = views->inner_count;
    nk_f64_t *reverse_minima = views->reverse_minima, *inner_axes = reverse_minima + 8 * reverse_stride;
    v128_t const infinity_f64x2 = wasm_f64x2_splat(NUMKONG_F64_INF);
    for (nk_size_t index = 0; index < 8 * reverse_stride; index += 2)
        wasm_v128_store(reverse_minima + index, infinity_f64x2);
    v128_t const inner_factor_f64x2 = wasm_f64x2_splat(views->inner_factor);
    nk_f64_t const outer_factor = views->outer_factor;
    for (nk_size_t axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0; index < inner_count; index += 2) {
            v128_t const axis_f32x4 = wasm_v128_load64_zero(views->inner_axes + axis * views->inner_stride + index);
            wasm_v128_store(inner_axes + axis * reverse_stride + index,
                            wasm_f64x2_mul(wasm_f64x2_promote_low_f32x4(axis_f32x4), inner_factor_f64x2));
        }
    if (inner_count & 1) {
        inner_axes[inner_count] = NUMKONG_F64_INF;
        for (int flip = 0; flip != 8; ++flip) reverse_minima[flip * reverse_stride + inner_count] = 0;
    }
    nk_f64_t const *inner_y = inner_axes + reverse_stride, *inner_z = inner_axes + 2 * reverse_stride;
    nk_f64_t const outer_points = (nk_f64_t)views->outer_count, inner_points = (nk_f64_t)inner_count;
    nk_f64_t const unit_limit = limit / views->unit;
    v128_t const threshold_f64x2 = wasm_f64x2_splat(2 * unit_limit * outer_points);
    v128_t sums_f64x2[4], nearest_f64x2[8], least_f64x2[4];
    for (int pair = 0; pair != 4; ++pair) sums_f64x2[pair] = wasm_f64x2_splat(0);
    nk_f64_t sums[8];
    nk_f32_t const *outer_axes = views->outer_axes;
    nk_size_t const outer_stride = views->outer_stride;
    for (nk_size_t outer_index = 0; outer_index != views->outer_count; ++outer_index) {
        v128_t const outer_x_f64x2 = wasm_f64x2_splat(outer_axes[outer_index] * outer_factor);
        v128_t const outer_y_f64x2 = wasm_f64x2_splat(outer_axes[outer_stride + outer_index] * outer_factor);
        v128_t const outer_z_f64x2 = wasm_f64x2_splat(outer_axes[2 * outer_stride + outer_index] * outer_factor);
        for (int flip = 0; flip != 8; ++flip) nearest_f64x2[flip] = infinity_f64x2;
        for (nk_size_t inner_index = 0; inner_index < inner_count; inner_index += 2)
            nk_shapes_lower_mutual_f64x2_v128relaxed_(
                outer_x_f64x2, outer_y_f64x2, outer_z_f64x2, wasm_v128_load(inner_axes + inner_index),
                wasm_v128_load(inner_y + inner_index), wasm_v128_load(inner_z + inner_index), nearest_f64x2,
                reverse_minima + inner_index, reverse_stride);
        nk_shapes_least_flips_f64x2_v128relaxed_(nearest_f64x2, least_f64x2);
        v128_t exceeded_u64x2 = wasm_i64x2_splat(-1);
        for (int pair = 0; pair != 4; ++pair) {
            sums_f64x2[pair] = wasm_f64x2_add(sums_f64x2[pair], wasm_f64x2_sqrt(least_f64x2[pair]));
            exceeded_u64x2 = wasm_v128_and(exceeded_u64x2, wasm_f64x2_gt(sums_f64x2[pair], threshold_f64x2));
        }
        if (wasm_i64x2_all_true(exceeded_u64x2)) {
            for (int pair = 0; pair != 4; ++pair) wasm_v128_store(sums + 2 * pair, sums_f64x2[pair]);
            if (nk_shapes_mutual_past_limit_f64_serial_(sums, outer_points, unit_limit, views->unit, chamfers)) return;
        }
    }
    for (int pair = 0; pair != 4; ++pair) wasm_v128_store(sums + 2 * pair, sums_f64x2[pair]);
    for (int flip = 0; flip != 8; ++flip) {
        nk_f64_t const *reverse = reverse_minima + flip * reverse_stride;
        v128_t sum_f64x2 = wasm_f64x2_splat(0);
        for (nk_size_t index = 0; index < inner_count; index += 2)
            sum_f64x2 = wasm_f64x2_add(sum_f64x2, wasm_f64x2_sqrt(wasm_v128_load(reverse + index)));
        chamfers[flip] = (sums[flip] / outer_points + nk_reduce_add_f64x2_v128_(sum_f64x2) / inner_points) / 2 *
                         views->unit;
    }
}

/** The odd last point of @p count times @p factor , an axis per vector, with an infinite x in its
 *  padded lane. */
NUMKONG_INLINE void nk_shapes_odd_point_f32_v128relaxed_(nk_f32_t const *axes, nk_size_t stride, nk_size_t count,
                                                         nk_f64_t factor, v128_t *odd_f64x2) {
    nk_size_t const last = count & ~(nk_size_t)1;
    v128_t const infinity_f64x2 = wasm_f64x2_splat(NUMKONG_F64_INF);
    odd_f64x2[0] = infinity_f64x2, odd_f64x2[1] = infinity_f64x2, odd_f64x2[2] = infinity_f64x2;
    if (last == count) return;
    odd_f64x2[0] = wasm_f64x2_replace_lane(infinity_f64x2, 0, axes[last] * factor);
    odd_f64x2[1] = wasm_f64x2_splat(axes[stride + last] * factor);
    odd_f64x2[2] = wasm_f64x2_splat(axes[2 * stride + last] * factor);
}

/** Hausdorff flips of @c f32 packs in f64 lanes, stopping as the @c f16 pair does. */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f32_v128relaxed_(void const *row_packed, void const *column_packed,
                                                               nk_f64_t limit, nk_f64_t *hausdorffs) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = rows == columns ? 0 : NUMKONG_F64_INF;
        return;
    }
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_f64_t const gap = nk_shapes_radius_gap_f64_serial_(row_packed, column_packed);
    limit /= unit;
    if (gap > limit) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = gap * unit;
        return;
    }
    nk_size_t row_stride, column_stride;
    nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_serial_(row_packed, &row_stride);
    nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_serial_(column_packed, &column_stride);
    nk_f64_t const limit_squared = limit * limit;
    v128_t const limit_f64x2 = wasm_f64x2_splat(limit), limit_squared_f64x2 = wasm_f64x2_splat(limit_squared);
    v128_t const infinity_f64x2 = wasm_f64x2_splat(NUMKONG_F64_INF);
    v128_t farthest_f64x2[4], nearest_f64x2[8], least_f64x2[4], outer_f64x2[3], odd_f64x2[3];
    for (int pair = 0; pair != 4; ++pair) farthest_f64x2[pair] = wasm_f64x2_splat(0);
    int rejected = 0;
    for (int direction = 0; direction != 2 && !rejected; ++direction) {
        nk_f32_t const *outer_axes = direction ? column_axes : row_axes;
        nk_f32_t const *inner_axes = direction ? row_axes : column_axes;
        nk_size_t const outer_stride = direction ? column_stride : row_stride;
        nk_size_t const inner_stride = direction ? row_stride : column_stride;
        nk_size_t const outer_count = direction ? columns : rows, inner_count = direction ? rows : columns;
        nk_f64_t const outer_factor = factors[direction];
        v128_t const inner_factor_f64x2 = wasm_f64x2_splat(factors[!direction]);
        nk_shapes_odd_point_f32_v128relaxed_(inner_axes, inner_stride, inner_count, factors[!direction], odd_f64x2);
        for (nk_size_t outer_index = 0; outer_index != outer_count && !rejected; ++outer_index) {
            outer_f64x2[0] = wasm_f64x2_splat(outer_axes[outer_index] * outer_factor);
            outer_f64x2[1] = wasm_f64x2_splat(outer_axes[outer_stride + outer_index] * outer_factor);
            outer_f64x2[2] = wasm_f64x2_splat(outer_axes[2 * outer_stride + outer_index] * outer_factor);
            for (int flip = 0; flip != 8; ++flip) nearest_f64x2[flip] = infinity_f64x2;
            nk_shapes_sweep_nearest_f32_v128relaxed_(outer_f64x2, inner_axes, inner_stride, inner_count,
                                                     inner_factor_f64x2, odd_f64x2, nearest_f64x2);
            nk_shapes_least_flips_f64x2_v128relaxed_(nearest_f64x2, least_f64x2);
            v128_t past_square_u64x2 = wasm_i64x2_splat(-1), past_limit_u64x2 = past_square_u64x2;
            for (int pair = 0; pair != 4; ++pair) {
                farthest_f64x2[pair] = wasm_f64x2_relaxed_max(farthest_f64x2[pair], least_f64x2[pair]);
                past_square_u64x2 = wasm_v128_and(past_square_u64x2,
                                                  wasm_f64x2_gt(farthest_f64x2[pair], limit_squared_f64x2));
            }
            if (!wasm_i64x2_all_true(past_square_u64x2)) continue;
            for (int pair = 0; pair != 4; ++pair)
                past_limit_u64x2 = wasm_v128_and(past_limit_u64x2,
                                                 wasm_f64x2_gt(wasm_f64x2_sqrt(farthest_f64x2[pair]), limit_f64x2));
            rejected = wasm_i64x2_all_true(past_limit_u64x2);
        }
    }
    v128_t const unit_f64x2 = wasm_f64x2_splat(unit);
    for (int pair = 0; pair != 4; ++pair)
        wasm_v128_store(hausdorffs + 2 * pair, wasm_f64x2_mul(wasm_f64x2_sqrt(farthest_f64x2[pair]), unit_f64x2));
}

/** Squared distances from a broadcast row point, unfused, which also serve single arcs, so that
 *  tree arcs keep a zero reduced cost. */
NUMKONG_INLINE v128_t nk_shapes_point_costs_f32x4_v128relaxed_(v128_t row_x_f32x4, v128_t row_y_f32x4,
                                                               v128_t row_z_f32x4, v128_t column_x_f32x4,
                                                               v128_t column_y_f32x4, v128_t column_z_f32x4) {
    v128_t const delta_x_f32x4 = wasm_f32x4_sub(row_x_f32x4, column_x_f32x4);
    v128_t const delta_y_f32x4 = wasm_f32x4_sub(row_y_f32x4, column_y_f32x4);
    v128_t const delta_z_f32x4 = wasm_f32x4_sub(row_z_f32x4, column_z_f32x4);
    v128_t const planar_f32x4 = wasm_f32x4_add(wasm_f32x4_mul(delta_x_f32x4, delta_x_f32x4),
                                               wasm_f32x4_mul(delta_y_f32x4, delta_y_f32x4));
    return wasm_f32x4_add(planar_f32x4, wasm_f32x4_mul(delta_z_f32x4, delta_z_f32x4));
}

NUMKONG_INLINE nk_f32_t nk_shapes_point_cost_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                              nk_size_t row, nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    return wasm_f32x4_extract_lane(
        nk_shapes_point_costs_f32x4_v128relaxed_(
            wasm_v128_load32_splat(row_points + row), wasm_v128_load32_splat(row_points + stride + row),
            wasm_v128_load32_splat(row_points + 2 * stride + row), wasm_v128_load32_splat(rotated_points + column),
            wasm_v128_load32_splat(rotated_points + stride + column),
            wasm_v128_load32_splat(rotated_points + 2 * stride + column)),
        0);
}

/** Four F32 costs on an f16 pair's grid, as @c nk_shapes_fixed_cost_f16_serial_ moves one, as the
 *  low and high pairs: capped, scaled by the grid's power of two, and split at 2³¹ into parts that
 *  truncate exactly into 32 bits before they join in 64. */
NUMKONG_INLINE void nk_shapes_fixed_costs_f32x4_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                             v128_t costs_f32x4, v128_t *low_i64x2,
                                                             v128_t *high_i64x2) {
    v128_t const capped_f32x4 = wasm_f32x4_pmin(wasm_f32x4_splat(views->cost_cap), costs_f32x4);
    v128_t const scaled_f32x4 = wasm_f32x4_mul(capped_f32x4, wasm_f32x4_splat(views->cost_scale));
    v128_t const quotient_f32x4 = wasm_f32x4_floor(wasm_f32x4_mul(scaled_f32x4, wasm_f32x4_splat(0x1p-31f)));
    v128_t const remainder_f32x4 = wasm_f32x4_sub(scaled_f32x4,
                                                  wasm_f32x4_mul(quotient_f32x4, wasm_f32x4_splat(0x1p31f)));
    v128_t const quotient_i32x4 = wasm_i32x4_trunc_sat_f32x4(quotient_f32x4);
    v128_t const remainder_i32x4 = wasm_i32x4_trunc_sat_f32x4(remainder_f32x4);
    *low_i64x2 = wasm_i64x2_add(wasm_i64x2_shl(wasm_i64x2_extend_low_i32x4(quotient_i32x4), 31),
                                wasm_i64x2_extend_low_i32x4(remainder_i32x4));
    *high_i64x2 = wasm_i64x2_add(wasm_i64x2_shl(wasm_i64x2_extend_high_i32x4(quotient_i32x4), 31),
                                 wasm_i64x2_extend_high_i32x4(remainder_i32x4));
}

/** Keeps the first of two reduced costs from @p column that beats the running least. */
NUMKONG_INLINE void nk_shapes_keep_least_i64x2_v128relaxed_(v128_t reduced_i64x2, nk_size_t row, nk_size_t column,
                                                            v128_t *least_i64x2, nk_i64_t *entering_cost,
                                                            nk_size_t *entering_row, nk_size_t *entering_column) {
    if (!wasm_v128_any_true(wasm_i64x2_lt(reduced_i64x2, *least_i64x2))) return;
    nk_i64_t const reduced_low = wasm_i64x2_extract_lane(reduced_i64x2, 0);
    nk_i64_t const reduced_high = wasm_i64x2_extract_lane(reduced_i64x2, 1);
    int const takes_high = reduced_high < reduced_low;
    *entering_cost = takes_high ? reduced_high : reduced_low;
    *entering_row = row, *entering_column = column + takes_high;
    *least_i64x2 = wasm_i64x2_splat(*entering_cost);
}

/** Relaxes two of an assignment's columns from @p column through its @c row, given their costs on
 *  the pair's grid, like @c nk_shapes_relax_row_f16_serial_, keeping the least open distance and
 *  its column per lane. A lane past the last column writes back the workspace it read. */
NUMKONG_INLINE void nk_shapes_relax_i64x2_v128relaxed_(nk_shapes_assignment_f16_serial_t *assignment, nk_size_t column,
                                                       v128_t costs_i64x2, v128_t *nearest_i64x2,
                                                       v128_t *nearest_columns_u64x2) {
    v128_t const columns_u64x2 = wasm_u64x2_make(column, column + 1);
    v128_t const valid_u64x2 = wasm_i64x2_lt(columns_u64x2, wasm_u64x2_splat(assignment->points));
    v128_t const reduced_i64x2 = wasm_i64x2_sub(
        wasm_i64x2_sub(costs_i64x2, wasm_v128_load64_splat(assignment->row_potentials + assignment->row)),
        wasm_v128_load(assignment->column_potentials + column));
    v128_t const closed_i64x2 = wasm_v128_load(assignment->closed + column);
    v128_t const positive_i64x2 = wasm_v128_and(reduced_i64x2, wasm_i64x2_gt(reduced_i64x2, wasm_i64x2_splat(0)));
    v128_t const reached_i64x2 = wasm_i64x2_add(wasm_i64x2_add(wasm_i64x2_splat(assignment->base), positive_i64x2),
                                                closed_i64x2);
    v128_t const last_i64x2 = wasm_v128_load(assignment->distances + column);
    v128_t const nearer_u64x2 = wasm_v128_and(valid_u64x2, wasm_i64x2_lt(reached_i64x2, last_i64x2));
    v128_t const distances_i64x2 = wasm_v128_bitselect(reached_i64x2, last_i64x2, nearer_u64x2);
    wasm_v128_store(assignment->distances + column, distances_i64x2);
    wasm_v128_store(assignment->reached_from + column,
                    wasm_v128_bitselect(wasm_u64x2_splat(assignment->row),
                                        wasm_v128_load(assignment->reached_from + column), nearer_u64x2));
    v128_t const open_i64x2 = wasm_i64x2_add(distances_i64x2, closed_i64x2);
    v128_t const least_u64x2 = wasm_v128_and(valid_u64x2, wasm_i64x2_lt(open_i64x2, *nearest_i64x2));
    *nearest_i64x2 = wasm_v128_bitselect(open_i64x2, *nearest_i64x2, least_u64x2);
    *nearest_columns_u64x2 = wasm_v128_bitselect(columns_u64x2, *nearest_columns_u64x2, least_u64x2);
}

/** Leaves the lesser of the lanes' open distances and its first column in the assignment. */
NUMKONG_INLINE void nk_shapes_nearest_i64x2_v128relaxed_(nk_shapes_assignment_f16_serial_t *assignment,
                                                         v128_t nearest_i64x2, v128_t nearest_columns_u64x2) {
    nk_i64_t const nearest_low = wasm_i64x2_extract_lane(nearest_i64x2, 0);
    nk_i64_t const nearest_high = wasm_i64x2_extract_lane(nearest_i64x2, 1);
    nk_size_t const column_low = (nk_size_t)wasm_u64x2_extract_lane(nearest_columns_u64x2, 0);
    nk_size_t const column_high = (nk_size_t)wasm_u64x2_extract_lane(nearest_columns_u64x2, 1);
    int const takes_high = nearest_high < nearest_low || (nearest_high == nearest_low && column_high < column_low);
    assignment->nearest = takes_high ? nearest_high : nearest_low;
    assignment->nearest_column = takes_high ? column_high : column_low;
}

/** @p value_u64x2 × @p fraction / 2³² per lane, cut below, with @p fraction under 2³². */
NUMKONG_INLINE v128_t nk_shapes_mix_u64x2_v128relaxed_(v128_t value_u64x2, v128_t fraction_u64x2) {
    v128_t const high_u64x2 = wasm_i64x2_mul(wasm_u64x2_shr(value_u64x2, 32), fraction_u64x2);
    v128_t const low_u64x2 = wasm_i64x2_mul(wasm_v128_and(value_u64x2, wasm_u64x2_splat(0xFFFFFFFFull)),
                                            fraction_u64x2);
    return wasm_i64x2_add(high_u64x2, wasm_u64x2_shr(low_u64x2, 32));
}

/** One Frank-Wolfe step like @c nk_shapes_plan_step_f16_serial_, with Dx × W summed in register
 *  tiles of 4 rows by 4 columns of 32-bit products, and the columns past the last whole tile like
 *  the serial step. A whole step takes the vertex's gradient as it is, as the plan's share is zero
 *  or, on a start, its gradient. A tile past the last row repeats it. */
NUMKONG_INLINE void nk_shapes_plan_step_f16_v128relaxed_(nk_f32_t *plan, nk_i64_t *gradient, nk_u32_t const *weights,
                                                         nk_u32_t const *row_distances, nk_size_t rows,
                                                         nk_size_t columns, nk_u64_t keep, nk_u64_t step, int shift) {
    nk_size_t const tiles_end = columns & ~(nk_size_t)3;
    int const whole = step >> 32 != 0;
    v128_t const keep_u64x2 = wasm_u64x2_splat(keep & 0xFFFFFFFFull),
                 step_u64x2 = wasm_u64x2_splat(step & 0xFFFFFFFFull);
    nk_f32_t const plan_keep = (nk_f32_t)keep * 0x1p-32f;
    nk_size_t const column_tiles = tiles_end / 4;
    for (nk_size_t tile = 0; tile != nk_size_divide_round_up_(rows, 4) * column_tiles; ++tile) {
        nk_size_t const row = tile / column_tiles * 4, column = tile % column_tiles * 4;
        nk_size_t const tile_rows = rows - row < 4 ? rows - row : 4;
        nk_u32_t const *tile_distances[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            tile_distances[lane] = row_distances + (row + (lane < tile_rows ? lane : tile_rows - 1)) * rows;
        v128_t products_u64x2[8];
        for (nk_size_t lane = 0; lane != 8; ++lane) products_u64x2[lane] = wasm_u64x2_splat(0);
        for (nk_size_t other = 0; other != rows; ++other) {
            v128_t const weights_u32x4 = wasm_v128_load(weights + other * columns + column);
            for (nk_size_t lane = 0; lane != 4; ++lane) {
                v128_t const distance_u32x4 = wasm_v128_load32_splat(tile_distances[lane] + other);
                products_u64x2[2 * lane] = wasm_i64x2_add(products_u64x2[2 * lane],
                                                          wasm_u64x2_extmul_low_u32x4(weights_u32x4, distance_u32x4));
                products_u64x2[2 * lane + 1] = wasm_i64x2_add(
                    products_u64x2[2 * lane + 1], wasm_u64x2_extmul_high_u32x4(weights_u32x4, distance_u32x4));
            }
        }
        for (nk_size_t lane = 0; lane != tile_rows; ++lane) {
            nk_f32_t *plan_cells = plan + (row + lane) * columns + column;
            nk_i64_t *gradient_cells = gradient + (row + lane) * columns + column;
            for (int half = 0; half != 2; ++half) {
                v128_t const stepped_u64x2 = wasm_u64x2_shr(
                    whole ? products_u64x2[2 * lane + half]
                          : nk_shapes_mix_u64x2_v128relaxed_(products_u64x2[2 * lane + half], step_u64x2),
                    (uint32_t)shift);
                v128_t const kept_u64x2 = whole ? wasm_u64x2_splat(0)
                                                : nk_shapes_mix_u64x2_v128relaxed_(
                                                      wasm_v128_load(gradient_cells + 2 * half), keep_u64x2);
                wasm_v128_store(gradient_cells + 2 * half, wasm_i64x2_add(kept_u64x2, stepped_u64x2));
            }
            wasm_v128_store(plan_cells, wasm_f32x4_mul(wasm_v128_load(plan_cells), wasm_f32x4_splat(plan_keep)));
        }
    }
    for (nk_size_t row = 0; row != rows; ++row)
        for (nk_size_t column = tiles_end; column != columns; ++column) {
            nk_size_t const cell = row * columns + column;
            nk_u64_t product = 0;
            for (nk_size_t other = 0; other != rows; ++other)
                product += (nk_u64_t)row_distances[row * rows + other] * weights[other * columns + column];
            gradient[cell] = (nk_i64_t)(nk_shapes_mix_u64_serial_((nk_u64_t)gradient[cell], keep) +
                                        (nk_shapes_mix_u64_serial_(product, step) >> shift));
            plan[cell] *= plan_keep;
        }
}

/** The reduced costs c − πᵢ + πⱼ of a row's arcs to four columns, exact on the pair's grid, as the
 *  low and high pairs. */
NUMKONG_INLINE void nk_shapes_reduced_costs_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                             nk_i64_t const *gradient, nk_size_t rows,
                                                             nk_size_t columns, nk_size_t row, nk_size_t column,
                                                             v128_t *low_i64x2, v128_t *high_i64x2) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *row_points = views->row_points, *rotated_points = views->rotated_points + column;
    nk_i64_t const *column_potentials = views->potential + rows + column;
    v128_t const row_potential_i64x2 = wasm_v128_load64_splat(views->potential + row);
    v128_t costs_low_i64x2, costs_high_i64x2;
    if (gradient) {
        nk_i64_t const *row_gradient = gradient + row * columns + column;
        costs_low_i64x2 = wasm_i64x2_neg(wasm_v128_load(row_gradient));
        costs_high_i64x2 = wasm_i64x2_neg(wasm_v128_load(row_gradient + 2));
    }
    else
        nk_shapes_fixed_costs_f32x4_v128relaxed_(
            views,
            nk_shapes_point_costs_f32x4_v128relaxed_(
                wasm_v128_load32_splat(row_points + row), wasm_v128_load32_splat(row_points + stride + row),
                wasm_v128_load32_splat(row_points + 2 * stride + row), wasm_v128_load(rotated_points),
                wasm_v128_load(rotated_points + stride), wasm_v128_load(rotated_points + 2 * stride)),
            &costs_low_i64x2, &costs_high_i64x2);
    *low_i64x2 = wasm_i64x2_add(wasm_i64x2_sub(costs_low_i64x2, row_potential_i64x2),
                                wasm_v128_load(column_potentials));
    *high_i64x2 = wasm_i64x2_add(wasm_i64x2_sub(costs_high_i64x2, row_potential_i64x2),
                                 wasm_v128_load(column_potentials + 2));
}

/** Keeps the first of two reduced costs from @p column that beats the running least. */
NUMKONG_INLINE void nk_shapes_keep_least_f64x2_v128relaxed_(v128_t reduced_f64x2, nk_size_t row, nk_size_t column,
                                                            v128_t *least_f64x2, nk_f64_t *entering_cost,
                                                            nk_size_t *entering_row, nk_size_t *entering_column) {
    if (!wasm_v128_any_true(wasm_f64x2_lt(reduced_f64x2, *least_f64x2))) return;
    nk_f64_t const reduced_low = wasm_f64x2_extract_lane(reduced_f64x2, 0);
    nk_f64_t const reduced_high = wasm_f64x2_extract_lane(reduced_f64x2, 1);
    int const takes_high = reduced_high < reduced_low;
    *entering_cost = takes_high ? reduced_high : reduced_low;
    *entering_row = row, *entering_column = column + takes_high;
    *least_f64x2 = wasm_f64x2_splat(*entering_cost);
}

/** Keeps a tile's first least reduced cost below @p entering_cost, four columns at a time. The
 *  lanes past a tile read neighboring workspace and cost infinity. */
NUMKONG_INLINE void nk_shapes_price_tile_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                          nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t row, nk_size_t column, nk_size_t tile,
                                                          nk_i64_t *entering_cost, nk_size_t *entering_row,
                                                          nk_size_t *entering_column) {
    v128_t least_i64x2 = wasm_i64x2_splat(*entering_cost), low_i64x2, high_i64x2;
    nk_size_t const quads_end = tile & ~(nk_size_t)3;
    for (nk_size_t step = 0; step != quads_end; step += 4) {
        nk_shapes_reduced_costs_f16_v128relaxed_(views, gradient, rows, columns, row, column + step, &low_i64x2,
                                                 &high_i64x2);
        nk_shapes_keep_least_i64x2_v128relaxed_(low_i64x2, row, column + step, &least_i64x2, entering_cost,
                                                entering_row, entering_column);
        nk_shapes_keep_least_i64x2_v128relaxed_(high_i64x2, row, column + step + 2, &least_i64x2, entering_cost,
                                                entering_row, entering_column);
    }
    if (quads_end == tile) return;
    nk_shapes_reduced_costs_f16_v128relaxed_(views, gradient, rows, columns, row, column + quads_end, &low_i64x2,
                                             &high_i64x2);
    v128_t const infinity_i64x2 = wasm_i64x2_splat(nk_shapes_infinity_f16_serial_());
    v128_t const remaining_i64x2 = wasm_i64x2_splat((long long)(tile - quads_end));
    nk_shapes_keep_least_i64x2_v128relaxed_(
        wasm_v128_bitselect(low_i64x2, infinity_i64x2, wasm_i64x2_lt(wasm_i64x2_make(0, 1), remaining_i64x2)), row,
        column + quads_end, &least_i64x2, entering_cost, entering_row, entering_column);
    nk_shapes_keep_least_i64x2_v128relaxed_(
        wasm_v128_bitselect(high_i64x2, infinity_i64x2, wasm_i64x2_lt(wasm_i64x2_make(2, 3), remaining_i64x2)), row,
        column + quads_end + 2, &least_i64x2, entering_cost, entering_row, entering_column);
}

NUMKONG_INLINE void nk_shapes_tree_costs_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                          nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_fixed_cost_f16_serial_(
                                                views, nk_shapes_point_cost_f16_v128relaxed_(views, row, column));
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                                   nk_i64_t const *gradient, nk_size_t rows,
                                                                   nk_size_t columns, nk_i64_t tolerance) {
    nk_shapes_simplex_f16_serial_t simplex;
    nk_shapes_simplex_start_f16_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                        tolerance);
    nk_shapes_tree_costs_f16_v128relaxed_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f16_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f16_serial_(&simplex))
        nk_shapes_price_tile_f16_v128relaxed_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                              &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_f32_t nk_shapes_tree_cost_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                             nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f32_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f32_t)flow[node] * nk_shapes_point_cost_f16_v128relaxed_(views, row, column);
    }
    return cost / (nk_f32_t)(rows * columns);
}

NUMKONG_INLINE v128_t nk_shapes_point_costs_f64x2_v128relaxed_(v128_t row_x_f64x2, v128_t row_y_f64x2,
                                                               v128_t row_z_f64x2, v128_t column_x_f64x2,
                                                               v128_t column_y_f64x2, v128_t column_z_f64x2) {
    v128_t const delta_x_f64x2 = wasm_f64x2_sub(row_x_f64x2, column_x_f64x2);
    v128_t const delta_y_f64x2 = wasm_f64x2_sub(row_y_f64x2, column_y_f64x2);
    v128_t const delta_z_f64x2 = wasm_f64x2_sub(row_z_f64x2, column_z_f64x2);
    v128_t const planar_f64x2 = wasm_f64x2_add(wasm_f64x2_mul(delta_x_f64x2, delta_x_f64x2),
                                               wasm_f64x2_mul(delta_y_f64x2, delta_y_f64x2));
    return wasm_f64x2_add(planar_f64x2, wasm_f64x2_mul(delta_z_f64x2, delta_z_f64x2));
}

NUMKONG_INLINE nk_f64_t nk_shapes_point_cost_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                              nk_size_t row, nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    return wasm_f64x2_extract_lane(
        nk_shapes_point_costs_f64x2_v128relaxed_(
            wasm_v128_load64_splat(row_points + row), wasm_v128_load64_splat(row_points + stride + row),
            wasm_v128_load64_splat(row_points + 2 * stride + row), wasm_v128_load64_splat(rotated_points + column),
            wasm_v128_load64_splat(rotated_points + stride + column),
            wasm_v128_load64_splat(rotated_points + 2 * stride + column)),
        0);
}

NUMKONG_INLINE v128_t nk_shapes_reduced_costs_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                               nk_f64_t const *gradient, nk_size_t rows,
                                                               nk_size_t columns, nk_size_t row, nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    v128_t const row_potential_f64x2 = wasm_v128_load64_splat(views->potential + row);
    v128_t const column_potentials_f64x2 = wasm_v128_load(views->potential + rows + column);
    if (gradient)
        return wasm_f64x2_sub(column_potentials_f64x2,
                              wasm_f64x2_add(wasm_v128_load(gradient + row * columns + column), row_potential_f64x2));
    v128_t const costs_f64x2 = nk_shapes_point_costs_f64x2_v128relaxed_(
        wasm_v128_load64_splat(row_points + row), wasm_v128_load64_splat(row_points + stride + row),
        wasm_v128_load64_splat(row_points + 2 * stride + row), wasm_v128_load(rotated_points + column),
        wasm_v128_load(rotated_points + stride + column), wasm_v128_load(rotated_points + 2 * stride + column));
    return wasm_f64x2_add(wasm_f64x2_sub(costs_f64x2, row_potential_f64x2), column_potentials_f64x2);
}

NUMKONG_INLINE void nk_shapes_price_tile_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                          nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t row, nk_size_t column, nk_size_t tile,
                                                          nk_f64_t *entering_cost, nk_size_t *entering_row,
                                                          nk_size_t *entering_column) {
    v128_t least_f64x2 = wasm_f64x2_splat(*entering_cost);
    nk_size_t const pairs_end = tile & ~(nk_size_t)1;
    for (nk_size_t step = 0; step != pairs_end; step += 2)
        nk_shapes_keep_least_f64x2_v128relaxed_(
            nk_shapes_reduced_costs_f64_v128relaxed_(views, gradient, rows, columns, row, column + step), row,
            column + step, &least_f64x2, entering_cost, entering_row, entering_column);
    if (pairs_end == tile) return;
    v128_t const reduced_f64x2 = nk_shapes_reduced_costs_f64_v128relaxed_(views, gradient, rows, columns, row,
                                                                          column + pairs_end);
    nk_shapes_keep_least_f64x2_v128relaxed_(wasm_f64x2_replace_lane(reduced_f64x2, 1, NUMKONG_F64_INF), row,
                                            column + pairs_end, &least_f64x2, entering_cost, entering_row,
                                            entering_column);
}

NUMKONG_INLINE void nk_shapes_tree_costs_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                          nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_point_cost_f64_v128relaxed_(views, row, column);
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                                   nk_f64_t const *gradient, nk_size_t rows,
                                                                   nk_size_t columns, nk_f64_t tolerance) {
    nk_shapes_simplex_f64_serial_t simplex;
    nk_shapes_simplex_start_f64_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                        tolerance);
    nk_shapes_tree_costs_f64_v128relaxed_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f64_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f64_serial_(&simplex))
        nk_shapes_price_tile_f64_v128relaxed_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                              &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_f64_t nk_shapes_tree_cost_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                             nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f64_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f64_t)flow[node] * nk_shapes_point_cost_f64_v128relaxed_(views, row, column);
    }
    return cost / (nk_f64_t)(rows * columns);
}

/** Relaxes two of an assignment's columns from @p column through its @c row, given their costs,
 *  like @c nk_shapes_relax_row_f64_serial_, keeping the least open distance and its column per
 *  lane. The lane past an odd cloud reads neighboring workspace and stores it back. */
NUMKONG_INLINE void nk_shapes_relax_f64x2_v128relaxed_(nk_shapes_assignment_f64_serial_t *assignment, nk_size_t column,
                                                       v128_t costs_f64x2, v128_t *nearest_f64x2,
                                                       v128_t *nearest_columns_u64x2) {
    v128_t const columns_u64x2 = wasm_u64x2_make(column, column + 1);
    v128_t const valid_u64x2 = wasm_i64x2_lt(columns_u64x2, wasm_u64x2_splat(assignment->points));
    v128_t const reduced_f64x2 = wasm_f64x2_sub(
        wasm_f64x2_sub(costs_f64x2, wasm_v128_load64_splat(assignment->row_potentials + assignment->row)),
        wasm_v128_load(assignment->column_potentials + column));
    v128_t const closed_f64x2 = wasm_v128_load(assignment->closed + column);
    v128_t const reached_f64x2 = wasm_f64x2_add(
        wasm_f64x2_add(wasm_f64x2_splat(assignment->base), wasm_f64x2_pmax(wasm_f64x2_splat(0), reduced_f64x2)),
        closed_f64x2);
    v128_t const last_f64x2 = wasm_v128_load(assignment->distances + column);
    v128_t const nearer_u64x2 = wasm_v128_and(valid_u64x2, wasm_f64x2_lt(reached_f64x2, last_f64x2));
    v128_t const distances_f64x2 = wasm_v128_bitselect(reached_f64x2, last_f64x2, nearer_u64x2);
    wasm_v128_store(assignment->distances + column, distances_f64x2);
    wasm_v128_store(assignment->reached_from + column,
                    wasm_v128_bitselect(wasm_u64x2_splat(assignment->row),
                                        wasm_v128_load(assignment->reached_from + column), nearer_u64x2));
    v128_t const open_f64x2 = wasm_f64x2_add(distances_f64x2, closed_f64x2);
    v128_t const least_u64x2 = wasm_v128_and(valid_u64x2, wasm_f64x2_lt(open_f64x2, *nearest_f64x2));
    *nearest_f64x2 = wasm_v128_bitselect(open_f64x2, *nearest_f64x2, least_u64x2);
    *nearest_columns_u64x2 = wasm_v128_bitselect(columns_u64x2, *nearest_columns_u64x2, least_u64x2);
}

/** Leaves the lesser of the lanes' open distances and its first column in the assignment. */
NUMKONG_INLINE void nk_shapes_nearest_f64x2_v128relaxed_(nk_shapes_assignment_f64_serial_t *assignment,
                                                         v128_t nearest_f64x2, v128_t nearest_columns_u64x2) {
    nk_f64_t const nearest_low = wasm_f64x2_extract_lane(nearest_f64x2, 0);
    nk_f64_t const nearest_high = wasm_f64x2_extract_lane(nearest_f64x2, 1);
    nk_size_t const column_low = (nk_size_t)wasm_u64x2_extract_lane(nearest_columns_u64x2, 0);
    nk_size_t const column_high = (nk_size_t)wasm_u64x2_extract_lane(nearest_columns_u64x2, 1);
    int const takes_high = nearest_high < nearest_low || (nearest_high == nearest_low && column_high < column_low);
    assignment->nearest = takes_high ? nearest_high : nearest_low;
    assignment->nearest_column = takes_high ? column_high : column_low;
}

NUMKONG_INLINE void nk_shapes_relax_row_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                         nk_i64_t const *gradient,
                                                         nk_shapes_assignment_f16_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row, stride = views->points_stride;
    nk_f32_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    v128_t const row_x_f32x4 = wasm_v128_load32_splat(row_points + row);
    v128_t const row_y_f32x4 = wasm_v128_load32_splat(row_points + stride + row);
    v128_t const row_z_f32x4 = wasm_v128_load32_splat(row_points + 2 * stride + row);
    v128_t nearest_i64x2 = wasm_i64x2_splat(nk_shapes_infinity_f16_serial_()),
           nearest_columns_u64x2 = wasm_u64x2_splat(0);
    for (nk_size_t column = 0; column < points; column += 4) {
        v128_t costs_low_i64x2, costs_high_i64x2;
        if (gradient) {
            nk_i64_t const *row_gradient = gradient + row * points + column;
            costs_low_i64x2 = wasm_i64x2_neg(wasm_v128_load(row_gradient));
            costs_high_i64x2 = wasm_i64x2_neg(wasm_v128_load(row_gradient + 2));
        }
        else
            nk_shapes_fixed_costs_f32x4_v128relaxed_(
                views,
                nk_shapes_point_costs_f32x4_v128relaxed_(row_x_f32x4, row_y_f32x4, row_z_f32x4,
                                                         wasm_v128_load(rotated_points + column),
                                                         wasm_v128_load(rotated_points + stride + column),
                                                         wasm_v128_load(rotated_points + 2 * stride + column)),
                &costs_low_i64x2, &costs_high_i64x2);
        nk_shapes_relax_i64x2_v128relaxed_(assignment, column, costs_low_i64x2, &nearest_i64x2, &nearest_columns_u64x2);
        if (column + 2 < points)
            nk_shapes_relax_i64x2_v128relaxed_(assignment, column + 2, costs_high_i64x2, &nearest_i64x2,
                                               &nearest_columns_u64x2);
    }
    nk_shapes_nearest_i64x2_v128relaxed_(assignment, nearest_i64x2, nearest_columns_u64x2);
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                                 nk_i64_t const *gradient, nk_size_t points,
                                                                 nk_i64_t tolerance) {
    nk_shapes_assignment_f16_serial_t assignment;
    nk_shapes_assignment_start_f16_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                           views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f16_serial_(&assignment))
        nk_shapes_relax_row_f16_v128relaxed_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                             nk_i64_t const *gradient, nk_size_t rows,
                                                             nk_size_t columns, nk_i64_t tolerance, int solver,
                                                             nk_f32_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f16_v128relaxed_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f16_v128relaxed_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f16_v128relaxed_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f16_serial_(views, rows);
    return shipped;
}

/** One Frank-Wolfe step like @c nk_shapes_plan_step_f64_serial_, with Dx × W summed in register
 *  tiles of 4 rows by 4 columns, each lane's sum in the serial order and unfused, so it rounds as
 *  every capability does. A tile past the last row repeats it, and the columns past the last tile
 *  sum one cell at a time. */
NUMKONG_INLINE void nk_shapes_plan_step_f64_v128relaxed_(nk_f64_t *plan, nk_f64_t *gradient, nk_f64_t const *weights,
                                                         nk_f64_t const *row_distances, nk_size_t rows,
                                                         nk_size_t columns, nk_f64_t keep, nk_f64_t step) {
    nk_size_t const tiles_end = columns & ~(nk_size_t)3;
    v128_t const keep_f64x2 = wasm_f64x2_splat(keep), step_f64x2 = wasm_f64x2_splat(step);
    nk_size_t const column_tiles = tiles_end / 4;
    for (nk_size_t tile = 0; tile != nk_size_divide_round_up_(rows, 4) * column_tiles; ++tile) {
        nk_size_t const row = tile / column_tiles * 4, column = tile % column_tiles * 4;
        nk_size_t const tile_rows = rows - row < 4 ? rows - row : 4;
        nk_f64_t const *tile_distances[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            tile_distances[lane] = row_distances + (row + (lane < tile_rows ? lane : tile_rows - 1)) * rows;
        v128_t products_f64x2[8];
        for (nk_size_t lane = 0; lane != 8; ++lane) products_f64x2[lane] = wasm_f64x2_splat(0);
        for (nk_size_t other = 0; other != rows; ++other) {
            nk_f64_t const *weights_row = weights + other * columns + column;
            v128_t const weights_low_f64x2 = wasm_v128_load(weights_row);
            v128_t const weights_high_f64x2 = wasm_v128_load(weights_row + 2);
            for (nk_size_t lane = 0; lane != 4; ++lane) {
                v128_t const distance_f64x2 = wasm_v128_load64_splat(tile_distances[lane] + other);
                // Unfused on purpose: relaxed_madd fuses on some engines only
                v128_t const low_f64x2 = wasm_f64x2_mul(distance_f64x2, weights_low_f64x2);
                v128_t const high_f64x2 = wasm_f64x2_mul(distance_f64x2, weights_high_f64x2);
                products_f64x2[2 * lane] = wasm_f64x2_add(products_f64x2[2 * lane], low_f64x2);
                products_f64x2[2 * lane + 1] = wasm_f64x2_add(products_f64x2[2 * lane + 1], high_f64x2);
            }
        }
        for (nk_size_t lane = 0; lane != tile_rows; ++lane) {
            nk_f64_t *plan_cells = plan + (row + lane) * columns + column;
            nk_f64_t *gradient_cells = gradient + (row + lane) * columns + column;
            v128_t const plan_low_f64x2 = wasm_f64x2_mul(keep_f64x2, wasm_v128_load(plan_cells));
            v128_t const plan_high_f64x2 = wasm_f64x2_mul(keep_f64x2, wasm_v128_load(plan_cells + 2));
            v128_t const gradient_low_f64x2 = wasm_f64x2_add(wasm_f64x2_mul(keep_f64x2, wasm_v128_load(gradient_cells)),
                                                             wasm_f64x2_mul(step_f64x2, products_f64x2[2 * lane]));
            v128_t const gradient_high_f64x2 = wasm_f64x2_add(
                wasm_f64x2_mul(keep_f64x2, wasm_v128_load(gradient_cells + 2)),
                wasm_f64x2_mul(step_f64x2, products_f64x2[2 * lane + 1]));
            wasm_v128_store(plan_cells, plan_low_f64x2), wasm_v128_store(plan_cells + 2, plan_high_f64x2);
            wasm_v128_store(gradient_cells, gradient_low_f64x2);
            wasm_v128_store(gradient_cells + 2, gradient_high_f64x2);
        }
    }
    for (nk_size_t row = 0; row != rows; ++row)
        for (nk_size_t column = tiles_end; column != columns; ++column) {
            nk_size_t const cell = row * columns + column;
            nk_f64_t sum = 0;
            for (nk_size_t other = 0; other != rows; ++other) {
                nk_f64_t const product = row_distances[row * rows + other] * weights[other * columns + column];
                sum = sum + product;
            }
            nk_f64_t const kept = keep * gradient[cell], stepped = step * sum;
            plan[cell] = keep * plan[cell], gradient[cell] = kept + stepped;
        }
}

NUMKONG_INLINE nk_f32_t nk_shapes_wasserstein_procrustes_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                                          nk_size_t rows, nk_size_t columns,
                                                                          nk_i64_t tolerance, nk_f32_t *rotation) {
    nk_shapes_procrustes_f16_serial_t search;
    nk_shapes_procrustes_start_f16_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f16_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f16_v128relaxed_(views, NUMKONG_NULL, rows, columns, search.tolerance,
                                                              solver, &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f32_t nk_shapes_gromov_wasserstein_f16_v128relaxed_(nk_shapes_workspace_f16_serial_t const *views,
                                                                      nk_size_t rows, nk_size_t columns,
                                                                      nk_i64_t tolerance, nk_f32_t row_radius,
                                                                      nk_f32_t column_radius, nk_f32_t *rotation) {
    nk_shapes_gromov_f16_serial_t search;
    nk_shapes_wasserstein_procrustes_f16_v128relaxed_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f16_serial_(&search, views, rows, columns, row_radius, column_radius);
    nk_shapes_gromov_start_f16_serial_(&search, views);
    for (int request; (request = nk_shapes_gromov_next_f16_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f16_v128relaxed_(search.plan, search.gradient, search.weights, search.row_distances,
                                                 rows, columns, search.keep, search.step, search.gradient_shift);
        else
            nk_shapes_transport_f16_v128relaxed_(views, search.gradient, rows, columns, search.tolerance, request,
                                                 NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE void nk_shapes_relax_row_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                         nk_f64_t const *gradient,
                                                         nk_shapes_assignment_f64_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row, stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    v128_t const row_x_f64x2 = wasm_v128_load64_splat(row_points + row);
    v128_t const row_y_f64x2 = wasm_v128_load64_splat(row_points + stride + row);
    v128_t const row_z_f64x2 = wasm_v128_load64_splat(row_points + 2 * stride + row);
    v128_t nearest_f64x2 = wasm_f64x2_splat(NUMKONG_F64_INF), nearest_columns_u64x2 = wasm_u64x2_splat(0);
    for (nk_size_t column = 0; column < points; column += 2) {
        v128_t const costs_f64x2 = gradient ? wasm_f64x2_neg(wasm_v128_load(gradient + row * points + column))
                                            : nk_shapes_point_costs_f64x2_v128relaxed_(
                                                  row_x_f64x2, row_y_f64x2, row_z_f64x2,
                                                  wasm_v128_load(rotated_points + column),
                                                  wasm_v128_load(rotated_points + stride + column),
                                                  wasm_v128_load(rotated_points + 2 * stride + column));
        nk_shapes_relax_f64x2_v128relaxed_(assignment, column, costs_f64x2, &nearest_f64x2, &nearest_columns_u64x2);
    }
    nk_shapes_nearest_f64x2_v128relaxed_(assignment, nearest_f64x2, nearest_columns_u64x2);
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                                 nk_f64_t const *gradient, nk_size_t points,
                                                                 nk_f64_t tolerance) {
    nk_shapes_assignment_f64_serial_t assignment;
    nk_shapes_assignment_start_f64_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                           views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f64_serial_(&assignment))
        nk_shapes_relax_row_f64_v128relaxed_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f64_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                             nk_f64_t const *gradient, nk_size_t rows,
                                                             nk_size_t columns, nk_f64_t tolerance, int solver,
                                                             nk_f64_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f64_v128relaxed_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f64_v128relaxed_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f64_v128relaxed_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f64_serial_(views, rows);
    return shipped;
}

NUMKONG_INLINE nk_f64_t nk_shapes_wasserstein_procrustes_f32_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                                          nk_size_t rows, nk_size_t columns,
                                                                          nk_f64_t tolerance, nk_f64_t *rotation) {
    nk_shapes_procrustes_f64_serial_t search;
    nk_shapes_procrustes_start_f64_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f64_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f64_v128relaxed_(views, NUMKONG_NULL, rows, columns, search.tolerance,
                                                              solver, &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f64_t nk_shapes_gromov_wasserstein_f32_v128relaxed_(nk_shapes_workspace_f64_serial_t const *views,
                                                                      nk_size_t rows, nk_size_t columns,
                                                                      nk_f64_t tolerance, nk_f64_t const *row_distances,
                                                                      nk_f64_t const *column_distances,
                                                                      nk_f64_t *rotation) {
    nk_shapes_gromov_f64_serial_t search;
    nk_shapes_wasserstein_procrustes_f32_v128relaxed_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f64_serial_(&search, views, rows, columns, row_distances, column_distances, tolerance);
    nk_shapes_gromov_start_f64_serial_(&search);
    for (int request; (request = nk_shapes_gromov_next_f64_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f64_v128relaxed_(search.plan, search.gradient, search.weights, row_distances, rows,
                                                 columns, search.keep, search.step);
        else
            nk_shapes_transport_f64_v128relaxed_(views, search.gradient, rows, columns, search.tolerance, request,
                                                 NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f32_v128relaxed_(nk_f32_t *matrix, nk_f32_t *quaternion) {
    nk_jacobi_start_f32_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f32_t const norm = nk_jacobi_half_angle_f32_serial_(matrix);
            nk_jacobi_conjugate_f32_serial_(axis, nk_rsqrt_f32_v128relaxed_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f32_serial_(matrix, 0x1p-24f)) break;
    }
    nk_f32_t const length_squared = nk_jacobi_length_squared_f32_serial_(quaternion);
    nk_jacobi_rescale_f32_serial_(nk_rsqrt_f32_v128relaxed_(length_squared), quaternion);
}

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f64_v128relaxed_(nk_f64_t *matrix, nk_f64_t *quaternion) {
    nk_jacobi_start_f64_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const norm = nk_jacobi_half_angle_f64_serial_(matrix);
            nk_jacobi_conjugate_f64_serial_(axis, nk_rsqrt_f64_v128relaxed_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f64_serial_(matrix, 0x1p-53)) break;
    }
    nk_f64_t const length_squared = nk_jacobi_length_squared_f64_serial_(quaternion);
    nk_jacobi_rescale_f64_serial_(nk_rsqrt_f64_v128relaxed_(length_squared), quaternion);
}

/** The next four @c f16 points of the @p left remaining, each axis in f32 lanes, with
 *  @p valid_u32x4 over the lanes holding one. Padded lanes read zero. */
NUMKONG_INLINE void nk_shapes_load_points_f16_v128relaxed_(nk_f16_t const *points, nk_size_t left, v128_t *x_f32x4,
                                                           v128_t *y_f32x4, v128_t *z_f32x4, v128_t *valid_u32x4) {
    nk_u16_t padded[12];
    nk_u16_t const *source = (nk_u16_t const *)points;
    if (left < 4) {
        for (nk_size_t lane = 0; lane != 12; ++lane) padded[lane] = lane < left * 3 ? source[lane] : 0;
        source = padded;
    }
    v128_t const low_u16x8 = wasm_v128_load(source), high_u16x8 = wasm_v128_load64_zero(source + 8);
    nk_b64_vec_t x_vec, y_vec, z_vec;
    x_vec.u64 = wasm_i64x2_extract_lane(wasm_i16x8_shuffle(low_u16x8, high_u16x8, 0, 3, 6, 9, 0, 0, 0, 0), 0);
    y_vec.u64 = wasm_i64x2_extract_lane(wasm_i16x8_shuffle(low_u16x8, high_u16x8, 1, 4, 7, 10, 0, 0, 0, 0), 0);
    z_vec.u64 = wasm_i64x2_extract_lane(wasm_i16x8_shuffle(low_u16x8, high_u16x8, 2, 5, 8, 11, 0, 0, 0, 0), 0);
    *x_f32x4 = nk_f16x4_to_f32x4_v128relaxed_(x_vec).v128;
    *y_f32x4 = nk_f16x4_to_f32x4_v128relaxed_(y_vec).v128;
    *z_f32x4 = nk_f16x4_to_f32x4_v128relaxed_(z_vec).v128;
    *valid_u32x4 = wasm_i32x4_lt(wasm_i32x4_make(0, 1, 2, 3), wasm_i32x4_splat(left < 4 ? (int)left : 4));
}

/** The moments of a cloud of @c f16 points as @ref nk_shapes_moments_f16_serial_ defines them, four
 *  points per step, unfused, as engines fuse relaxed multiply-adds differently. */
NUMKONG_INLINE nk_f32_t nk_shapes_moments_f16_v128relaxed_(nk_f16_t const *points, nk_size_t count, nk_f32_t *centroid,
                                                           nk_f32_t *covariance) {
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    v128_t x_f32x4, y_f32x4, z_f32x4, valid_u32x4;
    nk_shapes_load_points_f16_v128relaxed_(points, 1, &x_f32x4, &y_f32x4, &z_f32x4, &valid_u32x4);
    v128_t const first_x_f32x4 = wasm_i32x4_shuffle(x_f32x4, x_f32x4, 0, 0, 0, 0);
    v128_t const first_y_f32x4 = wasm_i32x4_shuffle(y_f32x4, y_f32x4, 0, 0, 0, 0);
    v128_t const first_z_f32x4 = wasm_i32x4_shuffle(z_f32x4, z_f32x4, 0, 0, 0, 0);
    v128_t sum_x_f32x4 = wasm_f32x4_splat(0), sum_y_f32x4 = sum_x_f32x4, sum_z_f32x4 = sum_x_f32x4;
    v128_t coincident_u32x4 = wasm_i32x4_splat(-1);
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f16_v128relaxed_(points + index * 3, count - index, &x_f32x4, &y_f32x4, &z_f32x4,
                                               &valid_u32x4);
        sum_x_f32x4 = wasm_f32x4_add(sum_x_f32x4, x_f32x4), sum_y_f32x4 = wasm_f32x4_add(sum_y_f32x4, y_f32x4);
        sum_z_f32x4 = wasm_f32x4_add(sum_z_f32x4, z_f32x4);
        v128_t const same_u32x4 = wasm_v128_and(
            wasm_v128_and(wasm_f32x4_eq(x_f32x4, first_x_f32x4), wasm_f32x4_eq(y_f32x4, first_y_f32x4)),
            wasm_f32x4_eq(z_f32x4, first_z_f32x4));
        coincident_u32x4 = wasm_v128_and(coincident_u32x4, wasm_v128_or(same_u32x4, wasm_v128_not(valid_u32x4)));
    }
    nk_f32_t const points_count = (nk_f32_t)count;
    centroid[0] = nk_reduce_add_f32x4_v128_(sum_x_f32x4) / points_count;
    centroid[1] = nk_reduce_add_f32x4_v128_(sum_y_f32x4) / points_count;
    centroid[2] = nk_reduce_add_f32x4_v128_(sum_z_f32x4) / points_count;
    v128_t const centroid_x_f32x4 = wasm_f32x4_splat(centroid[0]), centroid_y_f32x4 = wasm_f32x4_splat(centroid[1]);
    v128_t const centroid_z_f32x4 = wasm_f32x4_splat(centroid[2]);
    v128_t moments_f32x4[6];
    for (int entry = 0; entry != 6; ++entry) moments_f32x4[entry] = wasm_f32x4_splat(0);
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f16_v128relaxed_(points + index * 3, count - index, &x_f32x4, &y_f32x4, &z_f32x4,
                                               &valid_u32x4);
        x_f32x4 = wasm_v128_and(wasm_f32x4_sub(x_f32x4, centroid_x_f32x4), valid_u32x4);
        y_f32x4 = wasm_v128_and(wasm_f32x4_sub(y_f32x4, centroid_y_f32x4), valid_u32x4);
        z_f32x4 = wasm_v128_and(wasm_f32x4_sub(z_f32x4, centroid_z_f32x4), valid_u32x4);
        moments_f32x4[0] = wasm_f32x4_add(moments_f32x4[0], wasm_f32x4_mul(x_f32x4, x_f32x4));
        moments_f32x4[1] = wasm_f32x4_add(moments_f32x4[1], wasm_f32x4_mul(y_f32x4, x_f32x4));
        moments_f32x4[2] = wasm_f32x4_add(moments_f32x4[2], wasm_f32x4_mul(y_f32x4, y_f32x4));
        moments_f32x4[3] = wasm_f32x4_add(moments_f32x4[3], wasm_f32x4_mul(z_f32x4, x_f32x4));
        moments_f32x4[4] = wasm_f32x4_add(moments_f32x4[4], wasm_f32x4_mul(z_f32x4, y_f32x4));
        moments_f32x4[5] = wasm_f32x4_add(moments_f32x4[5], wasm_f32x4_mul(z_f32x4, z_f32x4));
    }
    for (int entry = 0; entry != 6; ++entry)
        covariance[entry] = nk_reduce_add_f32x4_v128_(moments_f32x4[entry]) / points_count;
    return wasm_i32x4_all_true(coincident_u32x4)
               ? 0
               : nk_sqrt_f32_v128relaxed_(covariance[0] + covariance[2] + covariance[5]);
}

/** The pack of one cloud from its moments, as @c nk_shapes_pack_f16_serial_ lays it out, storing
 *  each step's points and measuring what was stored in one sweep, with zeros in the padding. */
NUMKONG_INLINE void nk_shapes_pack_f16_v128relaxed_(nk_f16_t const *points, nk_size_t count, nk_f32_t const *centroid,
                                                    nk_f32_t const *covariance, nk_f32_t scale, void *packed) {
    nk_shapes_packed_header_f32_t *header = (nk_shapes_packed_header_f32_t *)packed;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f32_t),
                                                                 nk_shapes_alignment_k);
    nk_size_t const axis_bytes = nk_size_round_up_to_multiple_(count * sizeof(nk_f16_t), nk_shapes_alignment_k);
    nk_u8_t *packed_bytes = (nk_u8_t *)packed;
    for (nk_size_t byte_index = 0; byte_index != header_bytes; ++byte_index) packed_bytes[byte_index] = 0;
    header->frame[3] = 1, header->scale = scale;
    if (!count) return;
    nk_size_t const axis_stride = axis_bytes / sizeof(nk_f16_t);
    nk_u16_t *packed_x = (nk_u16_t *)(packed_bytes + header_bytes);
    nk_u16_t *packed_y = packed_x + axis_stride, *packed_z = packed_y + axis_stride;
    nk_f32_t spreads[6] = {covariance[0], covariance[1], covariance[2], covariance[3], covariance[4], covariance[5]};
    nk_f32_t quaternion[4], basis[9], axes[9];
    int upper_tied, lower_tied;
    nk_jacobi_eigenanalysis_f32_v128relaxed_(spreads, quaternion);
    // Eigenvalues within 2⁻¹⁶ of the largest tie; F16's coarser rounding widens that to 2⁻⁷
    nk_shapes_sorted_basis_f32_serial_(spreads, quaternion, 0x1p-7f, basis, &upper_tied, &lower_tied);
    if (upper_tied && lower_tied) nk_shapes_pick_axis_f16_serial_(points, count, centroid, basis);
    else if (upper_tied || lower_tied) nk_shapes_turn_plane_f16_serial_(points, count, centroid, basis);
    nk_shapes_frame_f32_serial_(basis, upper_tied, header->frame, axes);
    for (int cell = 0; cell != 9; ++cell) axes[cell] /= scale;
    v128_t axes_f32x4[9];
    for (int cell = 0; cell != 9; ++cell) axes_f32x4[cell] = wasm_f32x4_splat(axes[cell]);
    v128_t const centroid_x_f32x4 = wasm_f32x4_splat(centroid[0]), centroid_y_f32x4 = wasm_f32x4_splat(centroid[1]);
    v128_t const centroid_z_f32x4 = wasm_f32x4_splat(centroid[2]);
    v128_t moments_f32x4[6], largest_f32x4 = wasm_f32x4_splat(0);
    for (int entry = 0; entry != 6; ++entry) moments_f32x4[entry] = wasm_f32x4_splat(0);
    v128_t x_f32x4, y_f32x4, z_f32x4, valid_u32x4;
    nk_b128_vec_t rotated_vec[3];
    nk_b64_vec_t stored_vec[3];
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f16_v128relaxed_(points + index * 3, count - index, &x_f32x4, &y_f32x4, &z_f32x4,
                                               &valid_u32x4);
        x_f32x4 = wasm_f32x4_sub(x_f32x4, centroid_x_f32x4), y_f32x4 = wasm_f32x4_sub(y_f32x4, centroid_y_f32x4);
        z_f32x4 = wasm_f32x4_sub(z_f32x4, centroid_z_f32x4);
        for (int axis = 0; axis != 3; ++axis) {
            v128_t const rotated_f32x4 = wasm_f32x4_add(
                wasm_f32x4_add(wasm_f32x4_mul(x_f32x4, axes_f32x4[axis * 3]),
                               wasm_f32x4_mul(y_f32x4, axes_f32x4[axis * 3 + 1])),
                wasm_f32x4_mul(z_f32x4, axes_f32x4[axis * 3 + 2]));
            rotated_vec[axis].v128 = wasm_v128_and(rotated_f32x4, valid_u32x4);
            stored_vec[axis] = nk_f32x4_to_f16x4_v128relaxed_(rotated_vec[axis]);
        }
        nk_store_b64_serial_(&stored_vec[0], packed_x + index), nk_store_b64_serial_(&stored_vec[1], packed_y + index);
        nk_store_b64_serial_(&stored_vec[2], packed_z + index);
        // The spreads describe the stored points, so the sweep measures them after rounding
        x_f32x4 = nk_f16x4_to_f32x4_v128relaxed_(stored_vec[0]).v128;
        y_f32x4 = nk_f16x4_to_f32x4_v128relaxed_(stored_vec[1]).v128;
        z_f32x4 = nk_f16x4_to_f32x4_v128relaxed_(stored_vec[2]).v128;
        v128_t const xx_f32x4 = wasm_f32x4_mul(x_f32x4, x_f32x4), yy_f32x4 = wasm_f32x4_mul(y_f32x4, y_f32x4);
        v128_t const zz_f32x4 = wasm_f32x4_mul(z_f32x4, z_f32x4);
        largest_f32x4 = wasm_f32x4_relaxed_max(largest_f32x4,
                                               wasm_f32x4_add(wasm_f32x4_add(xx_f32x4, yy_f32x4), zz_f32x4));
        moments_f32x4[0] = wasm_f32x4_add(moments_f32x4[0], xx_f32x4);
        moments_f32x4[1] = wasm_f32x4_add(moments_f32x4[1], wasm_f32x4_mul(y_f32x4, x_f32x4));
        moments_f32x4[2] = wasm_f32x4_add(moments_f32x4[2], yy_f32x4);
        moments_f32x4[3] = wasm_f32x4_add(moments_f32x4[3], wasm_f32x4_mul(z_f32x4, x_f32x4));
        moments_f32x4[4] = wasm_f32x4_add(moments_f32x4[4], wasm_f32x4_mul(z_f32x4, y_f32x4));
        moments_f32x4[5] = wasm_f32x4_add(moments_f32x4[5], zz_f32x4);
    }
    for (nk_size_t index = (count + 3) & ~(nk_size_t)3; index < axis_stride; ++index)
        packed_x[index] = 0, packed_y[index] = 0, packed_z[index] = 0;
    nk_f32_t moments[6];
    for (int entry = 0; entry != 6; ++entry)
        moments[entry] = nk_reduce_add_f32x4_v128_(moments_f32x4[entry]) / (nk_f32_t)count;
    v128_t const largest_high_f32x4 = wasm_f32x4_relaxed_max(
        largest_f32x4, wasm_i32x4_shuffle(largest_f32x4, largest_f32x4, 2, 3, 0, 1));
    nk_f32_t const largest = wasm_f32x4_extract_lane(
        wasm_f32x4_relaxed_max(largest_high_f32x4,
                               wasm_i32x4_shuffle(largest_high_f32x4, largest_high_f32x4, 1, 0, 3, 2)),
        0);
    nk_jacobi_eigenanalysis_f32_v128relaxed_(moments, quaternion);
    nk_shapes_close_pack_f32_serial_(header, count, centroid, moments, nk_sqrt_f32_v128relaxed_(largest));
}

/** The next two @c f32 points of the @p left remaining, each axis in f64 lanes, with @p valid_u64x2
 *  over the lanes holding one. Padded lanes read zero. */
NUMKONG_INLINE void nk_shapes_load_points_f32_v128relaxed_(nk_f32_t const *points, nk_size_t left, v128_t *x_f64x2,
                                                           v128_t *y_f64x2, v128_t *z_f64x2, v128_t *valid_u64x2) {
    nk_f32_t padded[6];
    nk_f32_t const *source = points;
    nk_b128_vec_t valid_vec;
    valid_vec.v128 = wasm_i32x4_splat(-1);
    if (left < 2) {
        padded[0] = points[0], padded[1] = points[1], padded[2] = points[2];
        padded[3] = 0, padded[4] = 0, padded[5] = 0;
        valid_vec.u64s[1] = 0, source = padded;
    }
    v128_t const low_f32x4 = wasm_v128_load(source), high_f32x4 = wasm_v128_load64_zero(source + 4);
    *x_f64x2 = wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(low_f32x4, high_f32x4, 0, 3, 0, 0));
    *y_f64x2 = wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(low_f32x4, high_f32x4, 1, 4, 0, 0));
    *z_f64x2 = wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(low_f32x4, high_f32x4, 2, 5, 0, 0));
    *valid_u64x2 = valid_vec.v128;
}

/** @copydoc nk_shapes_moments_f16_v128relaxed_ */
NUMKONG_INLINE nk_f64_t nk_shapes_moments_f32_v128relaxed_(nk_f32_t const *points, nk_size_t count, nk_f64_t *centroid,
                                                           nk_f64_t *covariance) {
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    v128_t x_f64x2, y_f64x2, z_f64x2, valid_u64x2;
    v128_t const first_x_f64x2 = wasm_f64x2_splat(points[0]), first_y_f64x2 = wasm_f64x2_splat(points[1]);
    v128_t const first_z_f64x2 = wasm_f64x2_splat(points[2]);
    v128_t sum_x_f64x2 = wasm_f64x2_splat(0), sum_y_f64x2 = sum_x_f64x2, sum_z_f64x2 = sum_x_f64x2;
    v128_t coincident_u64x2 = wasm_i64x2_splat(-1);
    for (nk_size_t index = 0; index < count; index += 2) {
        nk_shapes_load_points_f32_v128relaxed_(points + index * 3, count - index, &x_f64x2, &y_f64x2, &z_f64x2,
                                               &valid_u64x2);
        sum_x_f64x2 = wasm_f64x2_add(sum_x_f64x2, x_f64x2), sum_y_f64x2 = wasm_f64x2_add(sum_y_f64x2, y_f64x2);
        sum_z_f64x2 = wasm_f64x2_add(sum_z_f64x2, z_f64x2);
        v128_t const same_u64x2 = wasm_v128_and(
            wasm_v128_and(wasm_f64x2_eq(x_f64x2, first_x_f64x2), wasm_f64x2_eq(y_f64x2, first_y_f64x2)),
            wasm_f64x2_eq(z_f64x2, first_z_f64x2));
        coincident_u64x2 = wasm_v128_and(coincident_u64x2, wasm_v128_or(same_u64x2, wasm_v128_not(valid_u64x2)));
    }
    nk_f64_t const points_count = (nk_f64_t)count;
    centroid[0] = nk_reduce_add_f64x2_v128_(sum_x_f64x2) / points_count;
    centroid[1] = nk_reduce_add_f64x2_v128_(sum_y_f64x2) / points_count;
    centroid[2] = nk_reduce_add_f64x2_v128_(sum_z_f64x2) / points_count;
    v128_t const centroid_x_f64x2 = wasm_f64x2_splat(centroid[0]), centroid_y_f64x2 = wasm_f64x2_splat(centroid[1]);
    v128_t const centroid_z_f64x2 = wasm_f64x2_splat(centroid[2]);
    v128_t moments_f64x2[6];
    for (int entry = 0; entry != 6; ++entry) moments_f64x2[entry] = wasm_f64x2_splat(0);
    for (nk_size_t index = 0; index < count; index += 2) {
        nk_shapes_load_points_f32_v128relaxed_(points + index * 3, count - index, &x_f64x2, &y_f64x2, &z_f64x2,
                                               &valid_u64x2);
        x_f64x2 = wasm_v128_and(wasm_f64x2_sub(x_f64x2, centroid_x_f64x2), valid_u64x2);
        y_f64x2 = wasm_v128_and(wasm_f64x2_sub(y_f64x2, centroid_y_f64x2), valid_u64x2);
        z_f64x2 = wasm_v128_and(wasm_f64x2_sub(z_f64x2, centroid_z_f64x2), valid_u64x2);
        moments_f64x2[0] = wasm_f64x2_add(moments_f64x2[0], wasm_f64x2_mul(x_f64x2, x_f64x2));
        moments_f64x2[1] = wasm_f64x2_add(moments_f64x2[1], wasm_f64x2_mul(y_f64x2, x_f64x2));
        moments_f64x2[2] = wasm_f64x2_add(moments_f64x2[2], wasm_f64x2_mul(y_f64x2, y_f64x2));
        moments_f64x2[3] = wasm_f64x2_add(moments_f64x2[3], wasm_f64x2_mul(z_f64x2, x_f64x2));
        moments_f64x2[4] = wasm_f64x2_add(moments_f64x2[4], wasm_f64x2_mul(z_f64x2, y_f64x2));
        moments_f64x2[5] = wasm_f64x2_add(moments_f64x2[5], wasm_f64x2_mul(z_f64x2, z_f64x2));
    }
    for (int entry = 0; entry != 6; ++entry)
        covariance[entry] = nk_reduce_add_f64x2_v128_(moments_f64x2[entry]) / points_count;
    return wasm_i64x2_all_true(coincident_u64x2)
               ? 0
               : nk_sqrt_f64_v128relaxed_(covariance[0] + covariance[2] + covariance[5]);
}

/** @copydoc nk_shapes_pack_f16_v128relaxed_ */
NUMKONG_INLINE void nk_shapes_pack_f32_v128relaxed_(nk_f32_t const *points, nk_size_t count, nk_f64_t const *centroid,
                                                    nk_f64_t const *covariance, nk_f64_t scale, void *packed) {
    nk_shapes_packed_header_f64_t *header = (nk_shapes_packed_header_f64_t *)packed;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f64_t),
                                                                 nk_shapes_alignment_k);
    nk_size_t const axis_bytes = nk_size_round_up_to_multiple_(count * sizeof(nk_f32_t), nk_shapes_alignment_k);
    nk_u8_t *packed_bytes = (nk_u8_t *)packed;
    for (nk_size_t byte_index = 0; byte_index != header_bytes; ++byte_index) packed_bytes[byte_index] = 0;
    header->frame[3] = 1, header->scale = scale;
    if (!count) return;
    nk_size_t const axis_stride = axis_bytes / sizeof(nk_f32_t);
    nk_f32_t *packed_x = (nk_f32_t *)(packed_bytes + header_bytes);
    nk_f32_t *packed_y = packed_x + axis_stride, *packed_z = packed_y + axis_stride;
    nk_f64_t spreads[6] = {covariance[0], covariance[1], covariance[2], covariance[3], covariance[4], covariance[5]};
    nk_f64_t quaternion[4], basis[9], axes[9];
    int upper_tied, lower_tied;
    nk_jacobi_eigenanalysis_f64_v128relaxed_(spreads, quaternion);
    nk_shapes_sorted_basis_f64_serial_(spreads, quaternion, 0x1p-16, basis, &upper_tied, &lower_tied);
    if (upper_tied && lower_tied) nk_shapes_pick_axis_f32_serial_(points, count, centroid, basis);
    else if (upper_tied || lower_tied) nk_shapes_turn_plane_f32_serial_(points, count, centroid, basis);
    nk_shapes_frame_f64_serial_(basis, upper_tied, header->frame, axes);
    for (int cell = 0; cell != 9; ++cell) axes[cell] /= scale;
    v128_t axes_f64x2[9];
    for (int cell = 0; cell != 9; ++cell) axes_f64x2[cell] = wasm_f64x2_splat(axes[cell]);
    v128_t const centroid_x_f64x2 = wasm_f64x2_splat(centroid[0]), centroid_y_f64x2 = wasm_f64x2_splat(centroid[1]);
    v128_t const centroid_z_f64x2 = wasm_f64x2_splat(centroid[2]);
    v128_t moments_f64x2[6], largest_f64x2 = wasm_f64x2_splat(0);
    for (int entry = 0; entry != 6; ++entry) moments_f64x2[entry] = wasm_f64x2_splat(0);
    v128_t x_f64x2, y_f64x2, z_f64x2, valid_u64x2, stored_f32x4[3];
    for (nk_size_t index = 0; index < count; index += 2) {
        nk_shapes_load_points_f32_v128relaxed_(points + index * 3, count - index, &x_f64x2, &y_f64x2, &z_f64x2,
                                               &valid_u64x2);
        x_f64x2 = wasm_f64x2_sub(x_f64x2, centroid_x_f64x2), y_f64x2 = wasm_f64x2_sub(y_f64x2, centroid_y_f64x2);
        z_f64x2 = wasm_f64x2_sub(z_f64x2, centroid_z_f64x2);
        for (int axis = 0; axis != 3; ++axis) {
            v128_t const rotated_f64x2 = wasm_f64x2_add(
                wasm_f64x2_add(wasm_f64x2_mul(x_f64x2, axes_f64x2[axis * 3]),
                               wasm_f64x2_mul(y_f64x2, axes_f64x2[axis * 3 + 1])),
                wasm_f64x2_mul(z_f64x2, axes_f64x2[axis * 3 + 2]));
            stored_f32x4[axis] = wasm_f32x4_demote_f64x2_zero(wasm_v128_and(rotated_f64x2, valid_u64x2));
        }
        wasm_v128_store64_lane(packed_x + index, stored_f32x4[0], 0);
        wasm_v128_store64_lane(packed_y + index, stored_f32x4[1], 0);
        wasm_v128_store64_lane(packed_z + index, stored_f32x4[2], 0);
        // The spreads describe the stored points, so the sweep measures them after rounding
        x_f64x2 = wasm_f64x2_promote_low_f32x4(stored_f32x4[0]);
        y_f64x2 = wasm_f64x2_promote_low_f32x4(stored_f32x4[1]);
        z_f64x2 = wasm_f64x2_promote_low_f32x4(stored_f32x4[2]);
        v128_t const xx_f64x2 = wasm_f64x2_mul(x_f64x2, x_f64x2), yy_f64x2 = wasm_f64x2_mul(y_f64x2, y_f64x2);
        v128_t const zz_f64x2 = wasm_f64x2_mul(z_f64x2, z_f64x2);
        largest_f64x2 = wasm_f64x2_relaxed_max(largest_f64x2,
                                               wasm_f64x2_add(wasm_f64x2_add(xx_f64x2, yy_f64x2), zz_f64x2));
        moments_f64x2[0] = wasm_f64x2_add(moments_f64x2[0], xx_f64x2);
        moments_f64x2[1] = wasm_f64x2_add(moments_f64x2[1], wasm_f64x2_mul(y_f64x2, x_f64x2));
        moments_f64x2[2] = wasm_f64x2_add(moments_f64x2[2], yy_f64x2);
        moments_f64x2[3] = wasm_f64x2_add(moments_f64x2[3], wasm_f64x2_mul(z_f64x2, x_f64x2));
        moments_f64x2[4] = wasm_f64x2_add(moments_f64x2[4], wasm_f64x2_mul(z_f64x2, y_f64x2));
        moments_f64x2[5] = wasm_f64x2_add(moments_f64x2[5], zz_f64x2);
    }
    for (nk_size_t index = (count + 1) & ~(nk_size_t)1; index < axis_stride; ++index)
        packed_x[index] = 0, packed_y[index] = 0, packed_z[index] = 0;
    nk_f64_t moments[6];
    for (int entry = 0; entry != 6; ++entry)
        moments[entry] = nk_reduce_add_f64x2_v128_(moments_f64x2[entry]) / (nk_f64_t)count;
    nk_f64_t const largest_low = wasm_f64x2_extract_lane(largest_f64x2, 0);
    nk_f64_t const largest_high = wasm_f64x2_extract_lane(largest_f64x2, 1);
    nk_jacobi_eigenanalysis_f64_v128relaxed_(moments, quaternion);
    nk_shapes_close_pack_f64_serial_(header, count, centroid, moments,
                                     nk_sqrt_f64_v128relaxed_(largest_low > largest_high ? largest_low : largest_high));
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f16_v128relaxed_(nk_f16_t const *points, nk_size_t count,
                                                                 void *packed) {
    if (!nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;
    nk_f32_t centroid[3], covariance[6];
    nk_shapes_moments_f16_v128relaxed_(points, count, centroid, covariance);
    nk_shapes_pack_f16_v128relaxed_(points, count, centroid, covariance, 1, packed);
    nk_f32_t const scale = nk_shapes_safe_scale_f16_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f16_v128relaxed_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f16_v128relaxed_(nk_f16_t const *points, nk_size_t count,
                                                                            void *packed) {
    if (!nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;
    nk_f32_t centroid[3], covariance[6];
    nk_f32_t const radius = nk_shapes_moments_f16_v128relaxed_(points, count, centroid, covariance);
    nk_shapes_pack_f16_v128relaxed_(points, count, centroid, covariance, nk_shapes_normalized_scale_f32_serial_(radius),
                                    packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f32_v128relaxed_(nk_f32_t const *points, nk_size_t count,
                                                                 void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_shapes_moments_f32_v128relaxed_(points, count, centroid, covariance);
    nk_shapes_pack_f32_v128relaxed_(points, count, centroid, covariance, 1, packed);
    nk_f64_t const scale = nk_shapes_safe_scale_f32_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f32_v128relaxed_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f32_v128relaxed_(nk_f32_t const *points, nk_size_t count,
                                                                            void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_f64_t const radius = nk_shapes_moments_f32_v128relaxed_(points, count, centroid, covariance);
    nk_shapes_pack_f32_v128relaxed_(points, count, centroid, covariance, nk_shapes_normalized_scale_f64_serial_(radius),
                                    packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f64_v128relaxed_(nk_f64_t const *points, nk_size_t count,
                                                                 void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_shapes_moments_f64_serial_(points, count, centroid, covariance);
    nk_shapes_pack_f64_serial_(points, count, centroid, covariance, 1, packed);
    nk_f64_t const scale = nk_shapes_safe_scale_f64_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f64_serial_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f64_v128relaxed_(nk_f64_t const *points, nk_size_t count,
                                                                            void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_f64_t const radius = nk_shapes_moments_f64_serial_(points, count, centroid, covariance);
    nk_shapes_pack_f64_serial_(points, count, centroid, covariance, nk_shapes_normalized_scale_f64_serial_(radius),
                               packed);
    return nk_success_k;
}

/** Four @c f16 coordinates of an axis in f32 lanes. */
NUMKONG_INLINE v128_t nk_rmsds_load_f16x4_v128relaxed_(nk_f16_t const *axis) {
    nk_b64_vec_t bits_vec;
    nk_load_b64_serial_(axis, &bits_vec);

    return nk_f16x4_to_f32x4_v128relaxed_(bits_vec).v128;
}

/** Σ‖xᵢ′‖² of a pack of @c f16 points, 4 points per step through the zero padding. */
NUMKONG_INLINE nk_f32_t nk_rmsds_norm_f16_v128relaxed_(void const *packed) {
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)packed)->points;
    nk_size_t axis_stride;
    nk_f16_t const *axes = nk_shapes_packed_axes_f16_serial_(packed, &axis_stride);
    v128_t norm_f32x4 = wasm_f32x4_splat(0);

    for (int axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0; index < count; index += 4) {
            v128_t const values_f32x4 = nk_rmsds_load_f16x4_v128relaxed_(axes + axis * axis_stride + index);
            norm_f32x4 = wasm_f32x4_relaxed_madd(values_f32x4, values_f32x4, norm_f32x4);
        }
    return nk_reduce_add_f32x4_v128_(norm_f32x4);
}

/** Superposed RMSD of one pair of @c f16 packs with Ga and Gb in @p row_norm and @p column_norm ,
 *  M in @c f32, both frames on the larger unit. */
NUMKONG_INLINE nk_f32_t nk_rmsds_pair_f16_v128relaxed_(void const *row_packed, void const *column_packed,
                                                       nk_f32_t row_norm, nk_f32_t column_norm) {
    nk_f32_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f32_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_f32_t factors[2];
    nk_f32_t const unit = nk_shapes_pair_unit_f32_serial_(row_packed, column_packed, factors);
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)row_packed)->points;
    if (!count) return 0;
    nk_size_t axis_stride;
    nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_serial_(row_packed, &axis_stride);
    nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_serial_(column_packed, &axis_stride);
    v128_t sums_f32x4[9], a_f32x4[3], b_f32x4[3];
    for (int cell = 0; cell != 9; ++cell) sums_f32x4[cell] = wasm_f32x4_splat(0);
    for (nk_size_t index = 0; index < count; index += 4) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f32x4[axis] = nk_rmsds_load_f16x4_v128relaxed_(a_axes + axis * axis_stride + index);
            b_f32x4[axis] = nk_rmsds_load_f16x4_v128relaxed_(b_axes + axis * axis_stride + index);
        }
        for (int row = 0; row != 3; ++row)
            for (int column = 0; column != 3; ++column)
                sums_f32x4[row * 3 + column] = wasm_f32x4_relaxed_madd(a_f32x4[row], b_f32x4[column],
                                                                       sums_f32x4[row * 3 + column]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f32_t cross_covariance[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_reduce_add_f32x4_v128_(sums_f32x4[cell]) * (factors[0] * factors[1]);
    nk_f32_t const norms_squared = row_norm * factors[0] * factors[0] + column_norm * factors[1] * factors[1];
    nk_f32_t const residual = nk_rmsds_folded_f32_serial_(cross_covariance, norms_squared);
    return unit * nk_sqrt_f32_v128relaxed_(residual / (nk_f32_t)count);
}

/** Superposed RMSD of one pair of @c f32 packs: H in @c f64, then the residuals in plain @c f64,
 *  2 points per step through the zero padding. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f32_v128relaxed_(void const *row_packed, void const *column_packed) {
    nk_f64_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f64_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (!count) return 0;
    nk_size_t axis_stride;
    nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_serial_(row_packed, &axis_stride);
    nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_serial_(column_packed, &axis_stride);
    v128_t sums_f64x2[9], a_f64x2[3], b_f64x2[3];
    for (int cell = 0; cell != 9; ++cell) sums_f64x2[cell] = wasm_f64x2_splat(0);
    for (nk_size_t index = 0; index < count; index += 2) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f64x2[axis] = wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(a_axes + axis * axis_stride + index));
            b_f64x2[axis] = wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(b_axes + axis * axis_stride + index));
        }
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                sums_f64x2[column * 3 + row] = wasm_f64x2_relaxed_madd(b_f64x2[column], a_f64x2[row],
                                                                       sums_f64x2[column * 3 + row]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f64_t cross_covariance[9], rotation[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_reduce_add_f64x2_v128_(sums_f64x2[cell]) * (factors[0] * factors[1]);
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    // The residuals start from the frame on the unit, R or Rᵀ times the other frame's factor
    int const transposed = factors[0] != 1;
    nk_f32_t const *base_axes = transposed ? b_axes : a_axes, *other_axes = transposed ? a_axes : b_axes;
    v128_t rotation_f64x2[9];
    for (int cell = 0; cell != 9; ++cell)
        rotation_f64x2[cell] = wasm_f64x2_splat((transposed ? rotation[cell % 3 * 3 + cell / 3] : rotation[cell]) *
                                                factors[!transposed]);
    v128_t sum_f64x2 = wasm_f64x2_splat(0);
    for (nk_size_t index = 0; index < count; index += 2) {
        for (int axis = 0; axis != 3; ++axis)
            b_f64x2[axis] = wasm_f64x2_promote_low_f32x4(
                wasm_v128_load64_zero(other_axes + axis * axis_stride + index));
        for (int axis = 0; axis != 3; ++axis) {
            v128_t residual_f64x2 = wasm_f64x2_promote_low_f32x4(
                wasm_v128_load64_zero(base_axes + axis * axis_stride + index));
            for (int column = 0; column != 3; ++column)
                residual_f64x2 = wasm_f64x2_relaxed_nmadd(rotation_f64x2[axis * 3 + column], b_f64x2[column],
                                                          residual_f64x2);
            sum_f64x2 = wasm_f64x2_relaxed_madd(residual_f64x2, residual_f64x2, sum_f64x2);
        }
    }
    return unit * nk_sqrt_f64_v128relaxed_(nk_reduce_add_f64x2_v128_(sum_f64x2) / (nk_f64_t)count);
}

/** Superposed RMSD of one pair of @c f64 packs, like the @c f32 pair with H and the residuals
 *  compensated, 2 points per step through the zero padding. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f64_v128relaxed_(void const *row_packed, void const *column_packed) {
    nk_f64_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f64_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (!count) return 0;
    nk_size_t axis_stride;
    nk_f64_t const *a_axes = nk_shapes_packed_axes_f64_serial_(row_packed, &axis_stride);
    nk_f64_t const *b_axes = nk_shapes_packed_axes_f64_serial_(column_packed, &axis_stride);
    v128_t sums_f64x2[9], compensations_f64x2[9], a_f64x2[3], b_f64x2[3];
    for (int cell = 0; cell != 9; ++cell)
        sums_f64x2[cell] = wasm_f64x2_splat(0), compensations_f64x2[cell] = wasm_f64x2_splat(0);
    for (nk_size_t index = 0; index < count; index += 2) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f64x2[axis] = wasm_v128_load(a_axes + axis * axis_stride + index);
            b_f64x2[axis] = wasm_v128_load(b_axes + axis * axis_stride + index);
        }
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                nk_dot2_f64x2_v128_(&sums_f64x2[column * 3 + row], &compensations_f64x2[column * 3 + row],
                                    b_f64x2[column], a_f64x2[row]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f64_t cross_covariance[9], rotation[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_dot_stable_sum_f64x2_v128_(sums_f64x2[cell], compensations_f64x2[cell]) *
                                 (factors[0] * factors[1]);
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    // The residuals start from the frame on the unit, R or Rᵀ times the other frame's factor
    int const transposed = factors[0] != 1;
    nk_f64_t const *base_axes = transposed ? b_axes : a_axes, *other_axes = transposed ? a_axes : b_axes;
    v128_t rotation_f64x2[9];
    for (int cell = 0; cell != 9; ++cell)
        rotation_f64x2[cell] = wasm_f64x2_splat((transposed ? rotation[cell % 3 * 3 + cell / 3] : rotation[cell]) *
                                                factors[!transposed]);
    v128_t sum_f64x2 = wasm_f64x2_splat(0), compensation_f64x2 = wasm_f64x2_splat(0);
    for (nk_size_t index = 0; index < count; index += 2) {
        for (int axis = 0; axis != 3; ++axis) b_f64x2[axis] = wasm_v128_load(other_axes + axis * axis_stride + index);
        for (int axis = 0; axis != 3; ++axis) {
            v128_t residual_f64x2 = wasm_v128_load(base_axes + axis * axis_stride + index);
            for (int column = 0; column != 3; ++column)
                residual_f64x2 = wasm_f64x2_relaxed_nmadd(rotation_f64x2[axis * 3 + column], b_f64x2[column],
                                                          residual_f64x2);
            nk_dot2_f64x2_v128_(&sum_f64x2, &compensation_f64x2, residual_f64x2, residual_f64x2);
        }
    }
    return unit *
           nk_sqrt_f64_v128relaxed_(nk_dot_stable_sum_f64x2_v128_(sum_f64x2, compensation_f64x2) / (nk_f64_t)count);
}

/** Loads the first @p count of 4 values through a zeroed copy, so the tail stays in lanes. */
NUMKONG_INLINE v128_t nk_warpingprocrustes_load_f32x4_v128relaxed_(nk_f32_t const *source, nk_size_t count) {
    nk_f32_t padded[4] = {0, 0, 0, 0};
    nk_f32_t const *values = source;
    if (count < 4) {
        for (nk_size_t lane = 0; lane != count; ++lane) padded[lane] = source[lane];
        values = padded;
    }
    return wasm_v128_load(values);
}

/** Stores the first @p count of 4 lanes. */
NUMKONG_INLINE void nk_warpingprocrustes_store_f32x4_v128relaxed_(nk_f32_t *target, nk_size_t count,
                                                                  v128_t vector_f32x4) {
    nk_f32_t padded[4];
    nk_f32_t *values = count < 4 ? padded : target;
    wasm_v128_store(values, vector_f32x4);
    if (count < 4)
        for (nk_size_t lane = 0; lane != count; ++lane) target[lane] = padded[lane];
}

/** @copydoc nk_warpingprocrustes_stage_f32_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_stage_f32_v128relaxed_(nk_warpingprocrustes_row_f32_t const *row) {
    v128_t const x_f32x4 = wasm_f32x4_splat(row->x), y_f32x4 = wasm_f32x4_splat(row->y),
                 z_f32x4 = wasm_f32x4_splat(row->z);

    for (nk_size_t column = 0; column < row->columns; column += 4) {
        nk_size_t const count = row->columns - column < 4 ? row->columns - column : 4;
        v128_t const diagonal_f32x4 = nk_warpingprocrustes_load_f32x4_v128relaxed_(row->previous + column, count),
                     up_f32x4 = nk_warpingprocrustes_load_f32x4_v128relaxed_(row->previous + column + 1, count);
        v128_t const takes_diagonal_b32x4 = wasm_f32x4_le(diagonal_f32x4, up_f32x4);
        v128_t const delta_x_f32x4 = wasm_f32x4_sub(
                         x_f32x4, nk_warpingprocrustes_load_f32x4_v128relaxed_(row->moved_x + column, count)),
                     delta_y_f32x4 = wasm_f32x4_sub(
                         y_f32x4, nk_warpingprocrustes_load_f32x4_v128relaxed_(row->moved_y + column, count));
        v128_t const delta_z_f32x4 = wasm_f32x4_sub(
            z_f32x4, nk_warpingprocrustes_load_f32x4_v128relaxed_(row->moved_z + column, count));
        nk_warpingprocrustes_store_f32x4_v128relaxed_(
            row->staged + column, count, wasm_v128_bitselect(diagonal_f32x4, up_f32x4, takes_diagonal_b32x4));
        nk_warpingprocrustes_store_f32x4_v128relaxed_(
            row->costs + column, count,
            wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(delta_x_f32x4, delta_x_f32x4),
                                          wasm_f32x4_mul(delta_y_f32x4, delta_y_f32x4)),
                           wasm_f32x4_mul(delta_z_f32x4, delta_z_f32x4)));
        unsigned const diagonal_bits = (unsigned)wasm_i32x4_bitmask(takes_diagonal_b32x4);
        for (nk_size_t lane = 0; lane != count; ++lane)
            row->steps[column + lane] = (diagonal_bits >> lane) & 1 ? nk_alignments_diagonal_k : nk_alignments_up_k;
    }
}

/** @copydoc nk_warpingprocrustes_search_f64_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_search_f64_v128relaxed_(nk_warpingprocrustes_views_f64_serial_t const *views,
                                                                 nk_warpingprocrustes_pair_f64_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_alignments_grid_f64_serial_t grid;
        nk_warpingprocrustes_round_open_f64_serial_(views, pair, round, &grid);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_costs_f64_serial_(views, pair, &grid, row);
            nk_warping_row_open_f64_serial_(&grid, row, 0, pair->columns);
            nk_warping_stage_f64_v128relaxed_(&grid, row, 0, pair->columns);
            nk_warping_sweep_f64_serial_(&grid, row, 0, pair->columns);
        }
        nk_warpingprocrustes_round_close_f64_serial_(views, pair, &grid);
    }
}

/** @copydoc nk_warpingprocrustes_search_f32_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_search_f32_v128relaxed_(nk_warpingprocrustes_views_f32_serial_t *views,
                                                                 nk_warpingprocrustes_pair_f32_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_warpingprocrustes_round_open_f32_serial_(views, pair, round);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_row_f32_t const staging = nk_warpingprocrustes_row_f32_serial_(views, row);
            nk_warpingprocrustes_stage_f32_v128relaxed_(&staging);
            nk_warping_sweep_f32_serial_(&views->grid, row);
        }
        nk_warpingprocrustes_round_close_f32_serial_(views, pair);
    }
}

#if NUMKONG_TARGET_V128RELAXED
#if NUMKONG_FAMILY_SHAPES

NUMKONG_API nk_status_t nk_shapes_pack_size_f64_v128relaxed(nk_u32_t const *offsets, nk_size_t clouds,
                                                            nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t const status = nk_shapes_pack_sizes_f64_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f64_v128relaxed(nk_f64_t const *points, nk_u32_t const *offsets,
                                                       nk_size_t clouds, void *packed_host, void *packed_device,
                                                       nk_size_t clouds_begin, nk_size_t clouds_end,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f64_v128relaxed_(points + (nk_size_t)offsets[cloud] * 3,
                                                       offsets[cloud + 1] - offsets[cloud],
                                                       nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_v128relaxed(nk_f64_t const *points, nk_u32_t const *offsets,
                                                                  nk_size_t clouds, void *packed_host,
                                                                  void *packed_device, nk_size_t clouds_begin,
                                                                  nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f64_v128relaxed_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f32_v128relaxed(nk_u32_t const *offsets, nk_size_t clouds,
                                                            nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t const status = nk_shapes_pack_sizes_f32_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f32_v128relaxed(nk_f32_t const *points, nk_u32_t const *offsets,
                                                       nk_size_t clouds, void *packed_host, void *packed_device,
                                                       nk_size_t clouds_begin, nk_size_t clouds_end,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f32_v128relaxed_(points + (nk_size_t)offsets[cloud] * 3,
                                                       offsets[cloud + 1] - offsets[cloud],
                                                       nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_v128relaxed(nk_f32_t const *points, nk_u32_t const *offsets,
                                                                  nk_size_t clouds, void *packed_host,
                                                                  void *packed_device, nk_size_t clouds_begin,
                                                                  nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f32_v128relaxed_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f16_v128relaxed(nk_u32_t const *offsets, nk_size_t clouds,
                                                            nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t const status = nk_shapes_pack_sizes_f16_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f16_v128relaxed(nk_f16_t const *points, nk_u32_t const *offsets,
                                                       nk_size_t clouds, void *packed_host, void *packed_device,
                                                       nk_size_t clouds_begin, nk_size_t clouds_end,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f16_v128relaxed_(points + (nk_size_t)offsets[cloud] * 3,
                                                       offsets[cloud + 1] - offsets[cloud],
                                                       nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_v128relaxed(nk_f16_t const *points, nk_u32_t const *offsets,
                                                                  nk_size_t clouds, void *packed_host,
                                                                  void *packed_device, nk_size_t clouds_begin,
                                                                  nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f16_v128relaxed_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                           void const *b_device, nk_f32_t *results,
                                                           nk_size_t results_stride, nk_size_t rows_begin,
                                                           nk_size_t rows_end, nk_f32_t *rotations,
                                                           nk_f32_t const *limit, void *workspace,
                                                           nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_status_t const accepted = nk_chamfers_workspace_validate_f16_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes);
    if (accepted != nk_success_k) return accepted;
    nk_f32_t const pair_limit = *limit;
    nk_f32_t chamfers[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_shapes_mutual_f16_t views;
            nk_status_t const status = nk_shapes_mutual_begin_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                                          nk_shapes_pack_serial_(b_packed, column),
                                                                          workspace, workspace_bytes, chamfers, &views);
            if (status != nk_success_k) return status;
            // The widened inner cloud takes 3 more axes past the reverse minima
            if (views.outer_count && workspace_bytes < 11 * views.reverse_stride * sizeof(nk_f32_t))
                return nk_unexpected_dimensions_k;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            if (views.outer_count) nk_shapes_chamfer_flips_f16_v128relaxed_(&views, pair_limit, chamfers);
            nk_shapes_best_flip_f32_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_v128relaxed(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f32_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, nk_f32_t const *limit,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_f32_t const pair_limit = *limit;
    nk_f32_t hausdorffs[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f16_v128relaxed_(nk_shapes_pack_serial_(a_packed, row),
                                                       nk_shapes_pack_serial_(b_packed, column), pair_limit,
                                                       hausdorffs);
            nk_shapes_best_flip_f32_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f32_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                           void const *b_device, nk_f64_t *results,
                                                           nk_size_t results_stride, nk_size_t rows_begin,
                                                           nk_size_t rows_end, nk_f32_t *rotations,
                                                           nk_f64_t const *limit, void *workspace,
                                                           nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_status_t const accepted = nk_chamfers_workspace_validate_f32_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes);
    if (accepted != nk_success_k) return accepted;
    nk_f64_t const pair_limit = *limit;
    nk_f64_t chamfers[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_shapes_mutual_f32_t views;
            nk_status_t const status = nk_shapes_mutual_begin_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                                          nk_shapes_pack_serial_(b_packed, column),
                                                                          workspace, workspace_bytes, chamfers, &views);
            if (status != nk_success_k) return status;
            // The widened inner cloud takes 3 more axes past the reverse minima
            if (views.outer_count && workspace_bytes < 11 * views.reverse_stride * sizeof(nk_f64_t))
                return nk_unexpected_dimensions_k;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            if (views.outer_count) nk_shapes_chamfer_flips_f32_v128relaxed_(&views, pair_limit, chamfers);
            nk_shapes_best_flip_f64_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_v128relaxed(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f64_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, nk_f64_t const *limit,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_f64_t const pair_limit = *limit;
    nk_f64_t hausdorffs[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f32_v128relaxed_(nk_shapes_pack_serial_(a_packed, row),
                                                       nk_shapes_pack_serial_(b_packed, column), pair_limit,
                                                       hausdorffs);
            nk_shapes_best_flip_f64_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_v128relaxed(void const *a_host, void const *a_device,
                                                                        void const *b_host, void const *b_device,
                                                                        nk_f32_t *results, nk_size_t results_stride,
                                                                        nk_size_t rows_begin, nk_size_t rows_end,
                                                                        nk_f32_t *rotations, void *workspace,
                                                                        nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f16_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f16_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 0, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f16_serial_t pair;
            if (nk_shapes_pair_open_f16_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f32_serial_(nk_shapes_wasserstein_procrustes_f16_v128relaxed_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F32_INF;
            if (rotation) nk_shapes_pair_rotation_f16_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_v128relaxed(void const *a_host, void const *a_device,
                                                                     void const *b_host, void const *b_device,
                                                                     nk_f32_t *results, nk_size_t results_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_f32_t *rotations, void *workspace,
                                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f16_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f16_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 1, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f16_serial_t pair;
            if (nk_shapes_pair_open_f16_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views)) {
                nk_f32_t const loss = nk_shapes_gromov_wasserstein_f16_v128relaxed_(
                    &views, pair.rows, pair.columns, pair.tolerance,
                    ((nk_shapes_packed_header_f32_t const *)pair.row_packed)->max_radius * pair.factors[0],
                    ((nk_shapes_packed_header_f32_t const *)pair.column_packed)->max_radius * pair.factors[1],
                    pair.inner);
                results_row[column] = pair.unit * nk_sqrt_f32_serial_(loss < 0 ? 0 : loss) / 2;
            }
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F32_INF;
            if (rotation) nk_shapes_pair_rotation_f16_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_v128relaxed(void const *a_host, void const *a_device,
                                                                        void const *b_host, void const *b_device,
                                                                        nk_f64_t *results, nk_size_t results_stride,
                                                                        nk_size_t rows_begin, nk_size_t rows_end,
                                                                        nk_f32_t *rotations, void *workspace,
                                                                        nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f64_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f64_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 0, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f64_serial_t pair;
            if (nk_shapes_pair_open_f32_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f64_serial_(nk_shapes_wasserstein_procrustes_f32_v128relaxed_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_v128relaxed(void const *a_host, void const *a_device,
                                                                     void const *b_host, void const *b_device,
                                                                     nk_f64_t *results, nk_size_t results_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_f32_t *rotations, void *workspace,
                                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f64_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f64_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 1, &views);
    if (status != nk_success_k) return status;
    nk_f64_t *cached_distances = views.matrices + 3 * views.matrix_stride;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        nk_size_t const cached_points =
            (nk_size_t)((nk_shapes_packed_header_f64_t const *)nk_shapes_pack_serial_(a_packed, row))->points;
        nk_f64_t *pair_distances = cached_distances + cached_points * cached_points;
        nk_f64_t cached_factor = 1;
        nk_shapes_widen_f32_serial_(nk_shapes_pack_serial_(a_packed, row), views.row_points, views.points_stride,
                                    cached_factor);
        nk_shapes_distances_f64_serial_(views.row_points, cached_points, views.points_stride, cached_distances);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f64_serial_t pair;
            int const opened = nk_shapes_pair_open_f32_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                               nk_shapes_pack_serial_(b_packed, column), &views);
            // The cached matrix is this row's cloud at its factor, on whichever side it is solved
            if (opened && pair.factors[pair.swapped] != cached_factor)
                nk_shapes_distances_f64_serial_(pair.swapped ? views.column_points : views.row_points, cached_points,
                                                views.points_stride, cached_distances),
                    cached_factor = pair.factors[pair.swapped];
            if (opened) {
                nk_shapes_distances_f64_serial_(pair.swapped ? views.row_points : views.column_points,
                                                pair.swapped ? pair.rows : pair.columns, views.points_stride,
                                                pair_distances);
                nk_f64_t const loss = nk_shapes_gromov_wasserstein_f32_v128relaxed_(
                    &views, pair.rows, pair.columns, pair.tolerance, pair.swapped ? pair_distances : cached_distances,
                    pair.swapped ? cached_distances : pair_distances, pair.inner);
                results_row[column] = pair.unit * (nk_f64_t)(nk_sqrt_f64_serial_(loss) / 2);
            }
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f64_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!nk_rmsds_points_fit_u64_(a_packed, rows, b_packed, columns, row_points, column_points))
        return nk_unexpected_dimensions_k;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column)
            results_row[column] = nk_rmsds_pair_f64_v128relaxed_(nk_shapes_pack_serial_(a_packed, row),
                                                                 nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f32_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!nk_rmsds_points_fit_u64_(a_packed, rows, b_packed, columns, row_points, column_points))
        return nk_unexpected_dimensions_k;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column)
            results_row[column] = nk_rmsds_pair_f32_v128relaxed_(nk_shapes_pack_serial_(a_packed, row),
                                                                 nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f32_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!nk_rmsds_points_fit_u32_(a_packed, rows, b_packed, columns, row_points, column_points))
        return nk_unexpected_dimensions_k;
    nk_f32_t row_norms[nk_rmsds_tile_frames_k], column_norms[nk_rmsds_tile_frames_k];
    for (nk_size_t row_begin = rows_begin; row_begin < rows_end; row_begin += nk_rmsds_tile_frames_k) {
        nk_size_t const row_end = row_begin + nk_rmsds_tile_frames_k < rows_end ? row_begin + nk_rmsds_tile_frames_k
                                                                                : rows_end;
        for (nk_size_t row = row_begin; row != row_end; ++row)
            row_norms[row - row_begin] = nk_rmsds_norm_f16_v128relaxed_(nk_shapes_pack_serial_(a_packed, row));
        for (nk_size_t column_begin = 0; column_begin < columns; column_begin += nk_rmsds_tile_frames_k) {
            nk_size_t const column_end = column_begin + nk_rmsds_tile_frames_k < columns
                                             ? column_begin + nk_rmsds_tile_frames_k
                                             : columns;
            for (nk_size_t column = column_begin; column != column_end; ++column)
                column_norms[column - column_begin] = nk_rmsds_norm_f16_v128relaxed_(
                    nk_shapes_pack_serial_(b_packed, column));
            nk_size_t const tile_columns = column_end - column_begin;
            for (nk_size_t cell = 0; cell != (row_end - row_begin) * tile_columns; ++cell) {
                nk_size_t const row = row_begin + cell / tile_columns, column = column_begin + cell % tile_columns;
                nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
                results_row[column] = nk_rmsds_pair_f16_v128relaxed_(
                    nk_shapes_pack_serial_(a_packed, row), nk_shapes_pack_serial_(b_packed, column),
                    row_norms[row - row_begin], column_norms[column - column_begin]);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_v128relaxed(nk_size_t row_points, nk_size_t column_points,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_f16_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_v128relaxed(nk_size_t row_points, nk_size_t column_points,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_f32_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_v128relaxed(nk_size_t row_points,
                                                                                  nk_size_t column_points,
                                                                                  nk_workspace_t *workspace,
                                                                                  nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;

    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_wassersteinprocrustes_workspace_bytes_f16_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_v128relaxed(nk_size_t row_points,
                                                                                  nk_size_t column_points,
                                                                                  nk_workspace_t *workspace,
                                                                                  nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_wassersteinprocrustes_workspace_bytes_f32_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_v128relaxed(nk_size_t row_points,
                                                                               nk_size_t column_points,
                                                                               nk_workspace_t *workspace,
                                                                               nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_gromovwassersteins_workspace_bytes_f16_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_v128relaxed(nk_size_t row_points,
                                                                               nk_size_t column_points,
                                                                               nk_workspace_t *workspace,
                                                                               nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_gromovwassersteins_workspace_bytes_f32_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_v128relaxed(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_v128relaxed(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_v128relaxed(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f32_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_v128relaxed(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f64_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_warpingprocrustes_views_f64_serial_t views;
    nk_status_t const status = nk_warpingprocrustes_open_f64_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f64_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f64_v128relaxed_(&views, &pair);
            nk_warpingprocrustes_pair_close_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_v128relaxed(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f64_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_warpingprocrustes_views_f64_serial_t views;
    nk_status_t const status = nk_warpingprocrustes_open_f64_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f64_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f64_v128relaxed_(&views, &pair);
            nk_warpingprocrustes_pair_close_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_v128relaxed(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f32_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_warpingprocrustes_views_f32_serial_t views;
    nk_status_t const status = nk_warpingprocrustes_open_f32_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f32_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f32_v128relaxed_(&views, &pair);
            nk_warpingprocrustes_pair_close_f32_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

#endif // NUMKONG_FAMILY_SHAPES

#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_SHAPES_V128RELAXED_H
