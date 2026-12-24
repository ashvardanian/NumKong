/**
 *  @file include/numkong/shapes/powervsx.h
 *  @author Ash Vardanian
 *  @date November 13, 2026
 *  @brief Many-to-many shape distances between 3D point clouds for Power VSX.
 *
 *  @sa c/numkong/shapes.h
 *
 *  @section shapes_powervsx_instructions Key Power VSX Shape Instructions
 *
 *  @verbatim
 *  Intrinsic                      Instruction   Operation
 *  vec_madd                       XVMADDADP     Fused multiply-add of f64 lanes
 *  vec_min                        XVMINDP       Running minima of the flips
 *  vec_sqrt                       XVSQRTDP      Roots of the nearest squares
 *  vec_doubleh                    XVCVSPDP      Two f32 points widened into f64 lanes
 *  vec_extract_fp32_from_shorth   XVCVHPSP      Four f16 points widened into f32 lanes
 *  vec_pack_to_short_fp32         XVCVSPHP      Packed points narrowed into f16
 *  vec_perm                       VPERM         Interleaved points gathered per axis
 *  vec_xl_len                     LXVL          Loads limited to the points left
 *  @endverbatim
 *
 *  Chamfer and Hausdorff broadcast one outer point and sweep the inner cloud's zero-padded axes a
 *  vector at a time, keeping the running minima of all 8 flips in registers: f32 packs widen two
 *  points into f64 lanes, f16 packs four into f32 lanes. Padded lanes take an infinite x, so they
 *  never win a minimum. Chamfer scores both directions in that one sweep, keeping the shorter
 *  cloud's minima in the workspace. Hausdorff runs each direction and stops once every flip passes
 *  the limit, so it reads only the points that decide a pair.
 *
 *  The transport kinds run the serial simplex around tile pricing two arcs at a time. Arc costs of
 *  f16 clouds round in fused multiply-adds, the rest unfused in serial's order, and the scalar cost
 *  behind the tree's potentials runs the same lanes, so tree arcs keep a zero reduced cost.
 *  Equal clouds run the serial shortest paths around row relaxing in the same lanes, and a
 *  Gromov-Wasserstein step sums Dx × W in register tiles.
 *
 *  Packing gathers the interleaved @b [x,y,z] points of each step from two length-limited loads
 *  with @c vec_perm. RMSD sums four @c f16 points per step in f32 lanes, or two @c f32 or @c f64
 *  points in f64 lanes, through the zero padding, and leaves the SVD scalar.
 */
#ifndef NUMKONG_SHAPES_POWERVSX_H
#define NUMKONG_SHAPES_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/types.h"               // `nk_vu64x2_t`
#include "numkong/cast/powervsx.h"       // `nk_load_f16x4_as_f32_powervsx_`
#include "numkong/scalar/powervsx.h"     // `nk_sqrt_f32_powervsx_`, `nk_sqrt_f64_powervsx_`
#include "numkong/shapes/serial.h"       // `nk_shapes_best_flip_f32_serial_`, `nk_shapes_simplex_next_tile_f16_serial_`
#include "numkong/alignments/powervsx.h" // `nk_warping_stage_f64_powervsx_`
#include "numkong/dot/powervsx.h"        // `nk_dot2_f64x2_powervsx_`, `nk_hsum_f32x4_powervsx_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#pragma STDC FP_CONTRACT OFF // float_control is ignored on WebAssembly, LoongArch and GPUs
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off) // MSVC keeps no stack for it, and off is its /fp:precise default
#endif

/** Lowers the running minima of the 8 flips by squared distances to four inner points, given each
 *  axis' difference and sum of the outer and inner coordinates. */
NUMKONG_INLINE void nk_shapes_lower_nearest_differences_f32_powervsx_(
    nk_vf32x4_t minus_x_f32x4, nk_vf32x4_t plus_x_f32x4, nk_vf32x4_t minus_y_f32x4, nk_vf32x4_t plus_y_f32x4,
    nk_vf32x4_t minus_z_f32x4, nk_vf32x4_t plus_z_f32x4, nk_vf32x4_t *nearest_f32x4) {
    nk_vf32x4_t const z_f32x4[2] = {minus_z_f32x4, plus_z_f32x4};
    nk_vf32x4_t const minus_xx_f32x4 = vec_mul(minus_x_f32x4, minus_x_f32x4);
    nk_vf32x4_t const plus_xx_f32x4 = vec_mul(plus_x_f32x4, plus_x_f32x4);
    nk_vf32x4_t const planar_f32x4[4] = {
        vec_madd(minus_y_f32x4, minus_y_f32x4, minus_xx_f32x4), vec_madd(minus_y_f32x4, minus_y_f32x4, plus_xx_f32x4),
        vec_madd(plus_y_f32x4, plus_y_f32x4, minus_xx_f32x4), vec_madd(plus_y_f32x4, plus_y_f32x4, plus_xx_f32x4)};
    for (int flip = 0; flip != 8; ++flip)
        nearest_f32x4[flip] = vec_min(nearest_f32x4[flip],
                                      vec_madd(z_f32x4[flip >> 2], z_f32x4[flip >> 2], planar_f32x4[flip & 3]));
}

/** Lowers the 8 flips' nearest squares as @ref nk_shapes_lower_nearest_differences_f32_powervsx_
 *  does, and the same squares into the inner points' @p reverse_minima , 8 axes @p reverse_stride
 *  apart in the workspace. */
NUMKONG_INLINE void nk_shapes_lower_mutual_differences_f32_powervsx_(
    nk_vf32x4_t minus_x_f32x4, nk_vf32x4_t plus_x_f32x4, nk_vf32x4_t minus_y_f32x4, nk_vf32x4_t plus_y_f32x4,
    nk_vf32x4_t minus_z_f32x4, nk_vf32x4_t plus_z_f32x4, nk_vf32x4_t *nearest_f32x4, nk_f32_t *reverse_minima,
    nk_size_t reverse_stride) {
    nk_vf32x4_t const z_f32x4[2] = {minus_z_f32x4, plus_z_f32x4};
    nk_vf32x4_t const minus_xx_f32x4 = vec_mul(minus_x_f32x4, minus_x_f32x4);
    nk_vf32x4_t const plus_xx_f32x4 = vec_mul(plus_x_f32x4, plus_x_f32x4);
    nk_vf32x4_t const planar_f32x4[4] = {
        vec_madd(minus_y_f32x4, minus_y_f32x4, minus_xx_f32x4), vec_madd(minus_y_f32x4, minus_y_f32x4, plus_xx_f32x4),
        vec_madd(plus_y_f32x4, plus_y_f32x4, minus_xx_f32x4), vec_madd(plus_y_f32x4, plus_y_f32x4, plus_xx_f32x4)};
    for (int flip = 0; flip != 8; ++flip) {
        nk_vf32x4_t const squares_f32x4 = vec_madd(z_f32x4[flip >> 2], z_f32x4[flip >> 2], planar_f32x4[flip & 3]);
        nk_f32_t *reverse = reverse_minima + flip * reverse_stride;
        nearest_f32x4[flip] = vec_min(nearest_f32x4[flip], squares_f32x4);
        vec_xst(vec_min(vec_xl(0, reverse), squares_f32x4), 0, reverse);
    }
}

/** The least of every flip's nearest squares over its lanes, flips 0 to 3 in the first vector and
 *  4 to 7 in the second. */
NUMKONG_INLINE void nk_shapes_least_flips_f32_powervsx_(nk_vf32x4_t const *nearest_f32x4, nk_vf32x4_t *least_f32x4) {
    for (int half = 0; half != 2; ++half) {
        nk_vf32x4_t const *flips_f32x4 = nearest_f32x4 + 4 * half;
        // Each merge interleaves two flips' lanes, so each minimum halves the lanes left per flip
        nk_vf32x4_t const first_f32x4 = vec_min(vec_mergeh(flips_f32x4[0], flips_f32x4[1]),
                                                vec_mergel(flips_f32x4[0], flips_f32x4[1]));
        nk_vf32x4_t const second_f32x4 = vec_min(vec_mergeh(flips_f32x4[2], flips_f32x4[3]),
                                                 vec_mergel(flips_f32x4[2], flips_f32x4[3]));
        least_f32x4[half] = vec_min((nk_vf32x4_t)vec_mergeh((nk_vu64x2_t)first_f32x4, (nk_vu64x2_t)second_f32x4),
                                    (nk_vf32x4_t)vec_mergel((nk_vu64x2_t)first_f32x4, (nk_vu64x2_t)second_f32x4));
    }
}

/** The roots of @p count reverse minima summed, in lanes past which the axis' padding stays out. */
NUMKONG_INLINE nk_f32_t nk_shapes_reverse_sum_f32_powervsx_(nk_f32_t const *reverse, nk_size_t count) {
    nk_vf32x4_t sum_f32x4 = vec_splats(0.0f);
    nk_size_t index = 0;
    for (; index + 4 <= count; index += 4) sum_f32x4 = vec_add(sum_f32x4, vec_sqrt(vec_xl(0, reverse + index)));
    nk_f32_t sum = nk_hsum_f32x4_powervsx_(sum_f32x4);
    for (; index != count; ++index) sum += nk_sqrt_f32_powervsx_(reverse[index]);
    return sum;
}

/** The mask over the lanes of the last quadruple of @p inner_count points. */
NUMKONG_INLINE nk_b128_vec_t nk_shapes_tail_powervsx_(nk_size_t inner_count) {
    nk_vu32x4_t const lanes_u32x4 = {0, 1, 2, 3};
    nk_b128_vec_t tail_vec;
    tail_vec.vu32x4 = (nk_vu32x4_t)vec_cmplt(lanes_u32x4, vec_splats((nk_u32_t)(inner_count & 3)));
    return tail_vec;
}

/** Adds the roots of one outer point's @p nearest_f32x4 onto the 8 @p sums_f32x4 , and whether
 *  every flip's finished rows pass @p limit on the pair's @p unit , leaving those lower bounds
 *  times @p unit in @p chamfers . */
NUMKONG_INLINE int nk_shapes_chamfer_row_f32_powervsx_(nk_vf32x4_t const *nearest_f32x4, nk_vf32x4_t *sums_f32x4,
                                                       nk_vf32x4_t threshold_f32x4, nk_f32_t outer_points,
                                                       nk_f32_t limit, nk_f32_t unit, nk_f32_t *chamfers) {
    nk_vf32x4_t least_f32x4[2];
    nk_shapes_least_flips_f32_powervsx_(nearest_f32x4, least_f32x4);
    sums_f32x4[0] = vec_add(sums_f32x4[0], vec_sqrt(least_f32x4[0]));
    sums_f32x4[1] = vec_add(sums_f32x4[1], vec_sqrt(least_f32x4[1]));
    if (!vec_all_gt(sums_f32x4[0], threshold_f32x4) || !vec_all_gt(sums_f32x4[1], threshold_f32x4)) return 0;
    nk_f32_t sums[8];
    vec_xst(sums_f32x4[0], 0, sums), vec_xst(sums_f32x4[1], 0, sums + 4);
    return nk_shapes_mutual_past_limit_f32_serial_(sums, outer_points, limit, unit, chamfers);
}

/** The 8 @p chamfers of a whole fused pair, from its rows' @p sums_f32x4 and the reverse minima,
 *  times the pair's unit. */
NUMKONG_INLINE void nk_shapes_chamfer_finish_f16_powervsx_(nk_vf32x4_t const *sums_f32x4,
                                                           nk_shapes_mutual_f16_t const *views, nk_f32_t *chamfers) {
    nk_f32_t const outer_points = (nk_f32_t)views->outer_count, inner_points = (nk_f32_t)views->inner_count;
    nk_f32_t sums[8];
    vec_xst(sums_f32x4[0], 0, sums), vec_xst(sums_f32x4[1], 0, sums + 4);
    for (int flip = 0; flip != 8; ++flip) {
        nk_f32_t const reverse_sum = nk_shapes_reverse_sum_f32_powervsx_(
            views->reverse_minima + flip * views->reverse_stride, views->inner_count);
        chamfers[flip] = (sums[flip] / outer_points + reverse_sum / inner_points) / 2 * views->unit;
    }
}

/** Raises the 8 @p farthest_f32x4 by one outer point's @p nearest_f32x4 , and whether every flip's
 *  farthest square passes @p limit , whose square rounds, so the distance confirms it. */
NUMKONG_INLINE int nk_shapes_hausdorff_row_f32_powervsx_(nk_vf32x4_t const *nearest_f32x4, nk_vf32x4_t *farthest_f32x4,
                                                         nk_f32_t limit, nk_f32_t limit_squared) {
    nk_vf32x4_t least_f32x4[2];
    nk_shapes_least_flips_f32_powervsx_(nearest_f32x4, least_f32x4);
    farthest_f32x4[0] = vec_max(farthest_f32x4[0], least_f32x4[0]);
    farthest_f32x4[1] = vec_max(farthest_f32x4[1], least_f32x4[1]);
    nk_vf32x4_t overall_least_f32x4 = vec_min(farthest_f32x4[0], farthest_f32x4[1]);
    overall_least_f32x4 = vec_min(overall_least_f32x4, vec_sld(overall_least_f32x4, overall_least_f32x4, 8));
    overall_least_f32x4 = vec_min(overall_least_f32x4, vec_sld(overall_least_f32x4, overall_least_f32x4, 4));
    nk_f32_t const least = vec_extract(overall_least_f32x4, 0);
    return least > limit_squared && nk_sqrt_f32_powervsx_(least) > limit;
}

#if NUMKONG_TARGET_POWERVSX

/** Lowers the running minima of the 8 flips by one outer point's squared distances to two inner
 *  points, the difference and the sum of each axis standing for its two signs. */
NUMKONG_INLINE void nk_shapes_lower_nearest_f64_powervsx_(nk_vf64x2_t outer_x_f64x2, nk_vf64x2_t outer_y_f64x2,
                                                          nk_vf64x2_t outer_z_f64x2, nk_vf64x2_t inner_x_f64x2,
                                                          nk_vf64x2_t inner_y_f64x2, nk_vf64x2_t inner_z_f64x2,
                                                          nk_vf64x2_t *nearest_f64x2) {
    nk_vf64x2_t const minus_x_f64x2 = vec_sub(outer_x_f64x2, inner_x_f64x2);
    nk_vf64x2_t const plus_x_f64x2 = vec_add(outer_x_f64x2, inner_x_f64x2);
    nk_vf64x2_t const minus_y_f64x2 = vec_sub(outer_y_f64x2, inner_y_f64x2);
    nk_vf64x2_t const plus_y_f64x2 = vec_add(outer_y_f64x2, inner_y_f64x2);
    nk_vf64x2_t const z_f64x2[2] = {vec_sub(outer_z_f64x2, inner_z_f64x2), vec_add(outer_z_f64x2, inner_z_f64x2)};
    nk_vf64x2_t const minus_xx_f64x2 = vec_mul(minus_x_f64x2, minus_x_f64x2);
    nk_vf64x2_t const plus_xx_f64x2 = vec_mul(plus_x_f64x2, plus_x_f64x2);
    nk_vf64x2_t const planar_f64x2[4] = {
        vec_madd(minus_y_f64x2, minus_y_f64x2, minus_xx_f64x2), vec_madd(minus_y_f64x2, minus_y_f64x2, plus_xx_f64x2),
        vec_madd(plus_y_f64x2, plus_y_f64x2, minus_xx_f64x2), vec_madd(plus_y_f64x2, plus_y_f64x2, plus_xx_f64x2)};
    for (int flip = 0; flip != 8; ++flip)
        nearest_f64x2[flip] = vec_min(nearest_f64x2[flip],
                                      vec_madd(z_f64x2[flip >> 2], z_f64x2[flip >> 2], planar_f64x2[flip & 3]));
}

/** Lowers the 8 flips' nearest squares as @ref nk_shapes_lower_nearest_f64_powervsx_ does, and the
 *  same squares into the inner points' @p reverse_minima , 8 axes @p reverse_stride apart. */
NUMKONG_INLINE void nk_shapes_lower_mutual_f64_powervsx_(nk_vf64x2_t outer_x_f64x2, nk_vf64x2_t outer_y_f64x2,
                                                         nk_vf64x2_t outer_z_f64x2, nk_vf64x2_t inner_x_f64x2,
                                                         nk_vf64x2_t inner_y_f64x2, nk_vf64x2_t inner_z_f64x2,
                                                         nk_vf64x2_t *nearest_f64x2, nk_f64_t *reverse_minima,
                                                         nk_size_t reverse_stride) {
    nk_vf64x2_t const minus_x_f64x2 = vec_sub(outer_x_f64x2, inner_x_f64x2);
    nk_vf64x2_t const plus_x_f64x2 = vec_add(outer_x_f64x2, inner_x_f64x2);
    nk_vf64x2_t const minus_y_f64x2 = vec_sub(outer_y_f64x2, inner_y_f64x2);
    nk_vf64x2_t const plus_y_f64x2 = vec_add(outer_y_f64x2, inner_y_f64x2);
    nk_vf64x2_t const z_f64x2[2] = {vec_sub(outer_z_f64x2, inner_z_f64x2), vec_add(outer_z_f64x2, inner_z_f64x2)};
    nk_vf64x2_t const minus_xx_f64x2 = vec_mul(minus_x_f64x2, minus_x_f64x2);
    nk_vf64x2_t const plus_xx_f64x2 = vec_mul(plus_x_f64x2, plus_x_f64x2);
    nk_vf64x2_t const planar_f64x2[4] = {
        vec_madd(minus_y_f64x2, minus_y_f64x2, minus_xx_f64x2), vec_madd(minus_y_f64x2, minus_y_f64x2, plus_xx_f64x2),
        vec_madd(plus_y_f64x2, plus_y_f64x2, minus_xx_f64x2), vec_madd(plus_y_f64x2, plus_y_f64x2, plus_xx_f64x2)};
    for (int flip = 0; flip != 8; ++flip) {
        nk_vf64x2_t const squares_f64x2 = vec_madd(z_f64x2[flip >> 2], z_f64x2[flip >> 2], planar_f64x2[flip & 3]);
        nk_f64_t *reverse = reverse_minima + flip * reverse_stride;
        nearest_f64x2[flip] = vec_min(nearest_f64x2[flip], squares_f64x2);
        vec_xst(vec_min(vec_xl(0, reverse), squares_f64x2), 0, reverse);
    }
}

/** Loads 2 @c f32 coordinates into f64 lanes, times @p factor_f64x2 . */
NUMKONG_INLINE nk_vf64x2_t nk_shapes_load_f32x2_to_f64x2_powervsx_(nk_f32_t const *coordinates,
                                                                   nk_vf64x2_t factor_f64x2) {
    return vec_mul(vec_doubleh(vec_xl_len((nk_f32_t *)coordinates, 8)), factor_f64x2);
}

/** One outer point's sweep of @c f32 inner points in f64 lanes, two at a time, each times
 *  @p inner_factor_f64x2 , the last pair of an odd count with an infinite x in its padded lane. */
NUMKONG_INLINE void nk_shapes_sweep_nearest_f32_powervsx_(nk_vf64x2_t outer_x_f64x2, nk_vf64x2_t outer_y_f64x2,
                                                          nk_vf64x2_t outer_z_f64x2, nk_f32_t const *inner_axes,
                                                          nk_size_t inner_stride, nk_size_t inner_count,
                                                          nk_vf64x2_t inner_factor_f64x2, nk_vf64x2_t *nearest_f64x2) {
    nk_size_t const pairs_end = inner_count & ~(nk_size_t)1;
    for (nk_size_t inner_index = 0; inner_index != pairs_end; inner_index += 2)
        nk_shapes_lower_nearest_f64_powervsx_(
            outer_x_f64x2, outer_y_f64x2, outer_z_f64x2,
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + inner_index, inner_factor_f64x2),
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + inner_stride + inner_index, inner_factor_f64x2),
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + 2 * inner_stride + inner_index, inner_factor_f64x2),
            nearest_f64x2);
    if (pairs_end != inner_count) {
        nk_vf64x2_t const inner_x_f64x2 = vec_insert(
            NUMKONG_F64_INF, nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + pairs_end, inner_factor_f64x2), 1);
        nk_shapes_lower_nearest_f64_powervsx_(
            outer_x_f64x2, outer_y_f64x2, outer_z_f64x2, inner_x_f64x2,
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + inner_stride + pairs_end, inner_factor_f64x2),
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + 2 * inner_stride + pairs_end, inner_factor_f64x2),
            nearest_f64x2);
    }
}

/** @ref nk_shapes_sweep_nearest_f32_powervsx_ over the views' inner points, that also lowers their
 *  reverse minima. */
NUMKONG_INLINE void nk_shapes_sweep_mutual_f32_powervsx_(nk_vf64x2_t outer_x_f64x2, nk_vf64x2_t outer_y_f64x2,
                                                         nk_vf64x2_t outer_z_f64x2, nk_shapes_mutual_f32_t const *views,
                                                         nk_vf64x2_t *nearest_f64x2) {
    nk_f32_t const *inner_axes = views->inner_axes;
    nk_size_t const inner_stride = views->inner_stride, inner_count = views->inner_count;
    nk_size_t const pairs_end = inner_count & ~(nk_size_t)1;
    nk_vf64x2_t const factor_f64x2 = vec_splats(views->inner_factor);
    for (nk_size_t inner_index = 0; inner_index != pairs_end; inner_index += 2)
        nk_shapes_lower_mutual_f64_powervsx_(
            outer_x_f64x2, outer_y_f64x2, outer_z_f64x2,
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + inner_index, factor_f64x2),
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + inner_stride + inner_index, factor_f64x2),
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + 2 * inner_stride + inner_index, factor_f64x2),
            nearest_f64x2, views->reverse_minima + inner_index, views->reverse_stride);
    if (pairs_end != inner_count) {
        nk_vf64x2_t const inner_x_f64x2 = vec_insert(
            NUMKONG_F64_INF, nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + pairs_end, factor_f64x2), 1);
        nk_shapes_lower_mutual_f64_powervsx_(
            outer_x_f64x2, outer_y_f64x2, outer_z_f64x2, inner_x_f64x2,
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + inner_stride + pairs_end, factor_f64x2),
            nk_shapes_load_f32x2_to_f64x2_powervsx_(inner_axes + 2 * inner_stride + pairs_end, factor_f64x2),
            nearest_f64x2, views->reverse_minima + pairs_end, views->reverse_stride);
    }
}

/** The least of every flip's nearest squares over its lanes, two flips per vector. */
NUMKONG_INLINE void nk_shapes_least_flips_f64_powervsx_(nk_vf64x2_t const *nearest_f64x2, nk_vf64x2_t *least_f64x2) {
    for (int pair = 0; pair != 4; ++pair)
        least_f64x2[pair] = vec_min(vec_mergeh(nearest_f64x2[2 * pair], nearest_f64x2[2 * pair + 1]),
                                    vec_mergel(nearest_f64x2[2 * pair], nearest_f64x2[2 * pair + 1]));
}

/** Fused Chamfer flips of the @c f32 pair @p views opened, in f64 lanes on the pair's unit,
 *  reductions included. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f32_powervsx_(nk_shapes_mutual_f32_t const *views, nk_f64_t limit,
                                                          nk_f64_t *chamfers) {
    nk_vf64x2_t const infinity_f64x2 = vec_splats(NUMKONG_F64_INF);
    for (nk_size_t index = 0; index < 8 * views->reverse_stride; index += 2)
        vec_xst(infinity_f64x2, 0, views->reverse_minima + index);
    nk_f64_t const outer_points = (nk_f64_t)views->outer_count, inner_points = (nk_f64_t)views->inner_count;
    nk_f64_t const unit_limit = limit / views->unit, outer_factor = views->outer_factor;
    nk_vf64x2_t const threshold_f64x2 = vec_splats(2 * unit_limit * outer_points);
    nk_vf64x2_t sums_f64x2[4], nearest_f64x2[8], least_f64x2[4];
    for (int pair = 0; pair != 4; ++pair) sums_f64x2[pair] = vec_splats(0.0);
    nk_f64_t sums[8];
    nk_f32_t const *outer_axes = views->outer_axes;
    nk_size_t const outer_stride = views->outer_stride;
    for (nk_size_t outer_index = 0; outer_index != views->outer_count; ++outer_index) {
        nk_vf64x2_t const outer_x_f64x2 = vec_splats(outer_axes[outer_index] * outer_factor);
        nk_vf64x2_t const outer_y_f64x2 = vec_splats(outer_axes[outer_stride + outer_index] * outer_factor);
        nk_vf64x2_t const outer_z_f64x2 = vec_splats(outer_axes[2 * outer_stride + outer_index] * outer_factor);
        for (int flip = 0; flip != 8; ++flip) nearest_f64x2[flip] = infinity_f64x2;
        nk_shapes_sweep_mutual_f32_powervsx_(outer_x_f64x2, outer_y_f64x2, outer_z_f64x2, views, nearest_f64x2);
        nk_shapes_least_flips_f64_powervsx_(nearest_f64x2, least_f64x2);
        int exceeded = 1;
        for (int pair = 0; pair != 4; ++pair) {
            sums_f64x2[pair] = vec_add(sums_f64x2[pair], vec_sqrt(least_f64x2[pair]));
            exceeded &= vec_all_gt(sums_f64x2[pair], threshold_f64x2);
        }
        if (exceeded) {
            for (int pair = 0; pair != 4; ++pair) vec_xst(sums_f64x2[pair], 0, sums + 2 * pair);
            if (nk_shapes_mutual_past_limit_f64_serial_(sums, outer_points, unit_limit, views->unit, chamfers)) return;
        }
    }
    for (int pair = 0; pair != 4; ++pair) vec_xst(sums_f64x2[pair], 0, sums + 2 * pair);
    for (int flip = 0; flip != 8; ++flip) {
        nk_f64_t const *reverse = views->reverse_minima + flip * views->reverse_stride;
        nk_vf64x2_t sum_f64x2 = vec_splats(0.0);
        nk_size_t index = 0;
        for (; index + 2 <= views->inner_count; index += 2)
            sum_f64x2 = vec_add(sum_f64x2, vec_sqrt(vec_xl(0, reverse + index)));
        nk_f64_t reverse_sum = nk_hsum_f64x2_powervsx_(sum_f64x2);
        if (index != views->inner_count) reverse_sum += nk_sqrt_f64_powervsx_(reverse[index]);
        chamfers[flip] = (sums[flip] / outer_points + reverse_sum / inner_points) / 2 * views->unit;
    }
}

/** Hausdorff flips of @c f32 packs in f64 lanes on the pair's unit, stopping as the @c f16 pair
 *  does. */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f32_powervsx_(void const *row_packed, void const *column_packed,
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
    nk_vf64x2_t const infinity_f64x2 = vec_splats(NUMKONG_F64_INF);
    nk_vf64x2_t farthest_f64x2[4], nearest_f64x2[8], least_f64x2[4];
    for (int pair = 0; pair != 4; ++pair) farthest_f64x2[pair] = vec_splats(0.0);
    int rejected = 0;
    for (int direction = 0; direction != 2 && !rejected; ++direction) {
        nk_f32_t const *outer_axes = direction ? column_axes : row_axes,
                       *inner_axes = direction ? row_axes : column_axes;
        nk_size_t const outer_stride = direction ? column_stride : row_stride;
        nk_size_t const inner_stride = direction ? row_stride : column_stride;
        nk_size_t const outer_count = direction ? columns : rows, inner_count = direction ? rows : columns;
        nk_f64_t const outer_factor = factors[direction], inner_factor = factors[!direction];
        nk_vf64x2_t const inner_factor_f64x2 = vec_splats(inner_factor);
        for (nk_size_t outer_index = 0; outer_index != outer_count && !rejected; ++outer_index) {
            for (int flip = 0; flip != 8; ++flip) nearest_f64x2[flip] = infinity_f64x2;
            nk_shapes_sweep_nearest_f32_powervsx_(vec_splats(outer_axes[outer_index] * outer_factor),
                                                  vec_splats(outer_axes[outer_stride + outer_index] * outer_factor),
                                                  vec_splats(outer_axes[2 * outer_stride + outer_index] * outer_factor),
                                                  inner_axes, inner_stride, inner_count, inner_factor_f64x2,
                                                  nearest_f64x2);
            nk_shapes_least_flips_f64_powervsx_(nearest_f64x2, least_f64x2);
            nk_vf64x2_t overall_least_f64x2 = vec_splats(NUMKONG_F64_INF);
            for (int pair = 0; pair != 4; ++pair) {
                farthest_f64x2[pair] = vec_max(farthest_f64x2[pair], least_f64x2[pair]);
                overall_least_f64x2 = vec_min(overall_least_f64x2, farthest_f64x2[pair]);
            }
            nk_f64_t const least = vec_extract(
                vec_min(overall_least_f64x2, vec_mergel(overall_least_f64x2, overall_least_f64x2)), 0);
            rejected = least > limit_squared && nk_sqrt_f64_powervsx_(least) > limit;
        }
    }
    nk_vf64x2_t const unit_f64x2 = vec_splats(unit);
    for (int pair = 0; pair != 4; ++pair)
        vec_xst(vec_mul(vec_sqrt(farthest_f64x2[pair]), unit_f64x2), 0, hausdorffs + 2 * pair);
}

/** @copydoc nk_shapes_lower_nearest_f64_powervsx_ */
NUMKONG_INLINE void nk_shapes_lower_nearest_f32_powervsx_(nk_vf32x4_t outer_x_f32x4, nk_vf32x4_t outer_y_f32x4,
                                                          nk_vf32x4_t outer_z_f32x4, nk_vf32x4_t inner_x_f32x4,
                                                          nk_vf32x4_t inner_y_f32x4, nk_vf32x4_t inner_z_f32x4,
                                                          nk_vf32x4_t *nearest_f32x4) {
    nk_shapes_lower_nearest_differences_f32_powervsx_(
        vec_sub(outer_x_f32x4, inner_x_f32x4), vec_add(outer_x_f32x4, inner_x_f32x4),
        vec_sub(outer_y_f32x4, inner_y_f32x4), vec_add(outer_y_f32x4, inner_y_f32x4),
        vec_sub(outer_z_f32x4, inner_z_f32x4), vec_add(outer_z_f32x4, inner_z_f32x4), nearest_f32x4);
}

/** @copydoc nk_shapes_lower_mutual_f64_powervsx_ */
NUMKONG_INLINE void nk_shapes_lower_mutual_f32_powervsx_(nk_vf32x4_t outer_x_f32x4, nk_vf32x4_t outer_y_f32x4,
                                                         nk_vf32x4_t outer_z_f32x4, nk_vf32x4_t inner_x_f32x4,
                                                         nk_vf32x4_t inner_y_f32x4, nk_vf32x4_t inner_z_f32x4,
                                                         nk_vf32x4_t *nearest_f32x4, nk_f32_t *reverse_minima,
                                                         nk_size_t reverse_stride) {
    nk_shapes_lower_mutual_differences_f32_powervsx_(
        vec_sub(outer_x_f32x4, inner_x_f32x4), vec_add(outer_x_f32x4, inner_x_f32x4),
        vec_sub(outer_y_f32x4, inner_y_f32x4), vec_add(outer_y_f32x4, inner_y_f32x4),
        vec_sub(outer_z_f32x4, inner_z_f32x4), vec_add(outer_z_f32x4, inner_z_f32x4), nearest_f32x4, reverse_minima,
        reverse_stride);
}

/** Widens the @c f16 value at @p source into all four f32 lanes, reading only its two bytes. */
NUMKONG_INLINE nk_vf32x4_t nk_shapes_broadcast_f16_powervsx_(nk_f16_t const *source) {
    return vec_splat(vec_extract_fp32_from_shorth((nk_vu16x8_t)vec_xl_len((nk_u16_t *)source, 2)), 0);
}

/** One outer point's sweep of @c f16 inner points in f32 lanes, four at a time, each times
 *  @p inner_factor_f32x4 , with an infinite x in the padded lanes of the last quadruple of a
 *  count off the multiple. */
NUMKONG_INLINE void nk_shapes_sweep_nearest_f16_powervsx_(nk_vf32x4_t outer_x_f32x4, nk_vf32x4_t outer_y_f32x4,
                                                          nk_vf32x4_t outer_z_f32x4, nk_f16_t const *inner_axes,
                                                          nk_size_t inner_stride, nk_size_t inner_count,
                                                          nk_vf32x4_t inner_factor_f32x4, nk_b128_vec_t const *tail_vec,
                                                          nk_vf32x4_t *nearest_f32x4) {
    nk_size_t const quadruples_end = inner_count & ~(nk_size_t)3;
    for (nk_size_t inner_index = 0; inner_index != quadruples_end; inner_index += 4)
        nk_shapes_lower_nearest_f32_powervsx_(
            outer_x_f32x4, outer_y_f32x4, outer_z_f32x4,
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + inner_index), inner_factor_f32x4),
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + inner_stride + inner_index), inner_factor_f32x4),
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + 2 * inner_stride + inner_index), inner_factor_f32x4),
            nearest_f32x4);
    if (quadruples_end != inner_count)
        nk_shapes_lower_nearest_f32_powervsx_(
            outer_x_f32x4, outer_y_f32x4, outer_z_f32x4,
            vec_sel(vec_splats(NUMKONG_F32_INF),
                    vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + quadruples_end), inner_factor_f32x4),
                    tail_vec->vu32x4),
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + inner_stride + quadruples_end), inner_factor_f32x4),
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + 2 * inner_stride + quadruples_end), inner_factor_f32x4),
            nearest_f32x4);
}

/** @ref nk_shapes_sweep_nearest_f16_powervsx_ over the views' inner points, that also lowers their
 *  reverse minima. */
NUMKONG_INLINE void nk_shapes_sweep_mutual_f16_powervsx_(nk_vf32x4_t outer_x_f32x4, nk_vf32x4_t outer_y_f32x4,
                                                         nk_vf32x4_t outer_z_f32x4, nk_shapes_mutual_f16_t const *views,
                                                         nk_b128_vec_t const *tail_vec, nk_vf32x4_t *nearest_f32x4) {
    nk_f16_t const *inner_axes = views->inner_axes;
    nk_size_t const inner_stride = views->inner_stride, inner_count = views->inner_count;
    nk_size_t const quadruples_end = inner_count & ~(nk_size_t)3;
    nk_vf32x4_t const factor_f32x4 = vec_splats(views->inner_factor);
    for (nk_size_t inner_index = 0; inner_index != quadruples_end; inner_index += 4)
        nk_shapes_lower_mutual_f32_powervsx_(
            outer_x_f32x4, outer_y_f32x4, outer_z_f32x4,
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + inner_index), factor_f32x4),
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + inner_stride + inner_index), factor_f32x4),
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + 2 * inner_stride + inner_index), factor_f32x4),
            nearest_f32x4, views->reverse_minima + inner_index, views->reverse_stride);
    if (quadruples_end != inner_count)
        nk_shapes_lower_mutual_f32_powervsx_(
            outer_x_f32x4, outer_y_f32x4, outer_z_f32x4,
            vec_sel(vec_splats(NUMKONG_F32_INF),
                    vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + quadruples_end), factor_f32x4),
                    tail_vec->vu32x4),
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + inner_stride + quadruples_end), factor_f32x4),
            vec_mul(nk_load_f16x4_as_f32_powervsx_(inner_axes + 2 * inner_stride + quadruples_end), factor_f32x4),
            nearest_f32x4, views->reverse_minima + quadruples_end, views->reverse_stride);
}

/** Fused Chamfer flips of the @c f16 pair @p views opened, on the pair's unit, four inner points
 *  per load, reductions in lanes. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f16_powervsx_(nk_shapes_mutual_f16_t const *views, nk_f32_t limit,
                                                          nk_f32_t *chamfers) {
    nk_vf32x4_t const infinity_f32x4 = vec_splats(NUMKONG_F32_INF);
    for (nk_size_t index = 0; index < 8 * views->reverse_stride; index += 4)
        vec_xst(infinity_f32x4, 0, views->reverse_minima + index);
    nk_b128_vec_t const tail_vec = nk_shapes_tail_powervsx_(views->inner_count);
    nk_vf32x4_t const outer_factor_f32x4 = vec_splats(views->outer_factor);
    nk_f32_t const outer_points = (nk_f32_t)views->outer_count;
    nk_f32_t const unit_limit = limit / views->unit;
    nk_vf32x4_t const threshold_f32x4 = vec_splats(2 * unit_limit * outer_points);
    nk_vf32x4_t sums_f32x4[2] = {vec_splats(0.0f), vec_splats(0.0f)}, nearest_f32x4[8];
    nk_f16_t const *outer_axes = views->outer_axes;
    nk_size_t const outer_stride = views->outer_stride;
    for (nk_size_t outer_index = 0; outer_index != views->outer_count; ++outer_index) {
        nk_vf32x4_t const outer_x_f32x4 = vec_mul(nk_shapes_broadcast_f16_powervsx_(outer_axes + outer_index),
                                                  outer_factor_f32x4);
        nk_vf32x4_t const outer_y_f32x4 = vec_mul(
            nk_shapes_broadcast_f16_powervsx_(outer_axes + outer_stride + outer_index), outer_factor_f32x4);
        nk_vf32x4_t const outer_z_f32x4 = vec_mul(
            nk_shapes_broadcast_f16_powervsx_(outer_axes + 2 * outer_stride + outer_index), outer_factor_f32x4);
        for (int flip = 0; flip != 8; ++flip) nearest_f32x4[flip] = infinity_f32x4;
        nk_shapes_sweep_mutual_f16_powervsx_(outer_x_f32x4, outer_y_f32x4, outer_z_f32x4, views, &tail_vec,
                                             nearest_f32x4);
        if (nk_shapes_chamfer_row_f32_powervsx_(nearest_f32x4, sums_f32x4, threshold_f32x4, outer_points, unit_limit,
                                                views->unit, chamfers))
            return;
    }
    nk_shapes_chamfer_finish_f16_powervsx_(sums_f32x4, views, chamfers);
}

/** Hausdorff flips of @c f16 packs on the pair's unit, four inner points per load, stopping once
 *  every flip's farthest square passes @p limit . */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f16_powervsx_(void const *row_packed, void const *column_packed,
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
    nk_b128_vec_t const row_tail_vec = nk_shapes_tail_powervsx_(rows);
    nk_b128_vec_t const column_tail_vec = nk_shapes_tail_powervsx_(columns);
    nk_f32_t const limit_squared = limit * limit;
    nk_vf32x4_t const infinity_f32x4 = vec_splats(NUMKONG_F32_INF);
    nk_vf32x4_t farthest_f32x4[2] = {vec_splats(0.0f), vec_splats(0.0f)}, nearest_f32x4[8];
    int rejected = 0;
    for (int direction = 0; direction != 2 && !rejected; ++direction) {
        nk_f16_t const *outer_axes = direction ? column_axes : row_axes;
        nk_f16_t const *inner_axes = direction ? row_axes : column_axes;
        nk_size_t const outer_stride = direction ? column_stride : row_stride;
        nk_size_t const inner_stride = direction ? row_stride : column_stride;
        nk_size_t const outer_count = direction ? columns : rows, inner_count = direction ? rows : columns;
        nk_b128_vec_t const *tail_vec = direction ? &row_tail_vec : &column_tail_vec;
        nk_f32_t const outer_factor = factors[direction], inner_factor = factors[!direction];
        nk_vf32x4_t const outer_factor_f32x4 = vec_splats(outer_factor), inner_factor_f32x4 = vec_splats(inner_factor);
        for (nk_size_t outer_index = 0; outer_index != outer_count && !rejected; ++outer_index) {
            nk_vf32x4_t const outer_x_f32x4 = vec_mul(nk_shapes_broadcast_f16_powervsx_(outer_axes + outer_index),
                                                      outer_factor_f32x4);
            nk_vf32x4_t const outer_y_f32x4 = vec_mul(
                nk_shapes_broadcast_f16_powervsx_(outer_axes + outer_stride + outer_index), outer_factor_f32x4);
            nk_vf32x4_t const outer_z_f32x4 = vec_mul(
                nk_shapes_broadcast_f16_powervsx_(outer_axes + 2 * outer_stride + outer_index), outer_factor_f32x4);
            for (int flip = 0; flip != 8; ++flip) nearest_f32x4[flip] = infinity_f32x4;
            nk_shapes_sweep_nearest_f16_powervsx_(outer_x_f32x4, outer_y_f32x4, outer_z_f32x4, inner_axes, inner_stride,
                                                  inner_count, inner_factor_f32x4, tail_vec, nearest_f32x4);
            rejected = nk_shapes_hausdorff_row_f32_powervsx_(nearest_f32x4, farthest_f32x4, limit, limit_squared);
        }
    }
    nk_vf32x4_t const unit_f32x4 = vec_splats(unit);
    vec_xst(vec_mul(vec_sqrt(farthest_f32x4[0]), unit_f32x4), 0, hausdorffs);
    vec_xst(vec_mul(vec_sqrt(farthest_f32x4[1]), unit_f32x4), 0, hausdorffs + 4);
}

/** Squared distances from a broadcast row point in fused multiply-adds, which also serve single
 *  arcs, so that tree arcs keep a zero reduced cost. */
NUMKONG_INLINE nk_vf32x4_t nk_shapes_point_costs_f32x4_powervsx_(nk_vf32x4_t row_x_f32x4, nk_vf32x4_t row_y_f32x4,
                                                                 nk_vf32x4_t row_z_f32x4, nk_vf32x4_t column_x_f32x4,
                                                                 nk_vf32x4_t column_y_f32x4,
                                                                 nk_vf32x4_t column_z_f32x4) {
    nk_vf32x4_t const delta_x_f32x4 = vec_sub(row_x_f32x4, column_x_f32x4);
    nk_vf32x4_t const delta_y_f32x4 = vec_sub(row_y_f32x4, column_y_f32x4);
    nk_vf32x4_t const delta_z_f32x4 = vec_sub(row_z_f32x4, column_z_f32x4);
    return vec_madd(delta_z_f32x4, delta_z_f32x4,
                    vec_madd(delta_y_f32x4, delta_y_f32x4, vec_mul(delta_x_f32x4, delta_x_f32x4)));
}

NUMKONG_INLINE nk_f32_t nk_shapes_point_cost_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views, nk_size_t row,
                                                           nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    return vec_extract(
        nk_shapes_point_costs_f32x4_powervsx_(
            vec_splats(row_points[row]), vec_splats(row_points[stride + row]), vec_splats(row_points[2 * stride + row]),
            vec_splats(rotated_points[column]), vec_splats(rotated_points[stride + column]),
            vec_splats(rotated_points[2 * stride + column])),
        0);
}

/** Four F32 costs on an f16 pair's grid, as @c nk_shapes_fixed_cost_f16_serial_ moves one, as the
 *  low and high pairs: capped, scaled by the grid's power of two, and split at 2³¹ into parts that
 *  truncate exactly into 32 bits before they join in 64. */
NUMKONG_INLINE void nk_shapes_fixed_costs_f32x4_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                          nk_vf32x4_t costs_f32x4, nk_vi64x2_t *low_i64x2,
                                                          nk_vi64x2_t *high_i64x2) {
    nk_vf32x4_t const cap_f32x4 = vec_splats(views->cost_cap);
    nk_vf32x4_t const capped_f32x4 = vec_sel(cap_f32x4, costs_f32x4, vec_cmplt(costs_f32x4, cap_f32x4));
    nk_vf32x4_t const scaled_f32x4 = vec_mul(capped_f32x4, vec_splats(views->cost_scale));
    nk_vf32x4_t const quotient_f32x4 = vec_floor(vec_mul(scaled_f32x4, vec_splats(0x1p-31f)));
    nk_vf32x4_t const remainder_f32x4 = vec_sub(scaled_f32x4, vec_mul(quotient_f32x4, vec_splats(0x1p31f)));
    nk_vi32x4_t const quotient_i32x4 = vec_cts(quotient_f32x4, 0), remainder_i32x4 = vec_cts(remainder_f32x4, 0);
    nk_vu64x2_t const shift_u64x2 = vec_splats((unsigned long long)31);
    *low_i64x2 = vec_add(vec_sl(vec_unpackh(quotient_i32x4), shift_u64x2), vec_unpackh(remainder_i32x4));
    *high_i64x2 = vec_add(vec_sl(vec_unpackl(quotient_i32x4), shift_u64x2), vec_unpackl(remainder_i32x4));
}

/** Keeps the first of two reduced costs from @p column that beats the running least. */
NUMKONG_INLINE void nk_shapes_keep_least_i64x2_powervsx_(nk_vi64x2_t reduced_i64x2, nk_size_t row, nk_size_t column,
                                                         nk_vi64x2_t *least_i64x2, nk_i64_t *entering_cost,
                                                         nk_size_t *entering_row, nk_size_t *entering_column) {
    if (!vec_any_lt(reduced_i64x2, *least_i64x2)) return;
    nk_i64_t const reduced_low = vec_extract(reduced_i64x2, 0), reduced_high = vec_extract(reduced_i64x2, 1);
    int const takes_high = reduced_high < reduced_low;
    *entering_cost = takes_high ? reduced_high : reduced_low;
    *entering_row = row, *entering_column = column + takes_high;
    *least_i64x2 = vec_splats((long long)*entering_cost);
}

/** Relaxes two of an assignment's columns from @p column through its @c row, given their costs on
 *  the pair's grid, like @c nk_shapes_relax_row_f16_serial_, keeping the least open distance and
 *  its column per lane. A lane past the last column writes back the workspace it read. */
NUMKONG_INLINE void nk_shapes_relax_i64x2_powervsx_(nk_shapes_assignment_f16_serial_t *assignment, nk_size_t column,
                                                    nk_vi64x2_t costs_i64x2, nk_vi64x2_t *nearest_i64x2,
                                                    nk_vu64x2_t *nearest_columns_u64x2) {
    nk_vu64x2_t const columns_u64x2 = {(unsigned long long)column, (unsigned long long)column + 1};
    nk_vu64x2_t const valid_u64x2 = (nk_vu64x2_t)vec_cmplt(columns_u64x2,
                                                           vec_splats((unsigned long long)assignment->points));
    nk_vi64x2_t const reduced_i64x2 = vec_sub(
        vec_sub(costs_i64x2, vec_splats((long long)assignment->row_potentials[assignment->row])),
        vec_xl(0, (long long const *)(assignment->column_potentials + column)));
    nk_vi64x2_t const closed_i64x2 = vec_xl(0, (long long const *)(assignment->closed + column));
    nk_vi64x2_t const reached_i64x2 = vec_add(
        vec_add(vec_splats((long long)assignment->base), vec_max(reduced_i64x2, vec_splats((long long)0))),
        closed_i64x2);
    long long *distances = (long long *)(assignment->distances + column);
    nk_vi64x2_t const last_i64x2 = vec_xl(0, distances);
    nk_vu64x2_t const nearer_u64x2 = vec_and(valid_u64x2, (nk_vu64x2_t)vec_cmplt(reached_i64x2, last_i64x2));
    nk_vi64x2_t const distances_i64x2 = vec_sel(last_i64x2, reached_i64x2, nearer_u64x2);
    unsigned long long *reached_from = (unsigned long long *)(assignment->reached_from + column);
    vec_xst(distances_i64x2, 0, distances);
    vec_xst(vec_sel(vec_xl(0, reached_from), vec_splats((unsigned long long)assignment->row), nearer_u64x2), 0,
            reached_from);
    nk_vi64x2_t const open_i64x2 = vec_add(distances_i64x2, closed_i64x2);
    nk_vu64x2_t const least_u64x2 = vec_and(valid_u64x2, (nk_vu64x2_t)vec_cmplt(open_i64x2, *nearest_i64x2));
    *nearest_i64x2 = vec_sel(*nearest_i64x2, open_i64x2, least_u64x2);
    *nearest_columns_u64x2 = vec_sel(*nearest_columns_u64x2, columns_u64x2, least_u64x2);
}

/** Leaves the lesser of the lanes' open distances and its first column in the assignment. */
NUMKONG_INLINE void nk_shapes_nearest_i64x2_powervsx_(nk_shapes_assignment_f16_serial_t *assignment,
                                                      nk_vi64x2_t nearest_i64x2, nk_vu64x2_t nearest_columns_u64x2) {
    nk_i64_t const nearest_low = vec_extract(nearest_i64x2, 0), nearest_high = vec_extract(nearest_i64x2, 1);
    nk_size_t const column_low = (nk_size_t)vec_extract(nearest_columns_u64x2, 0);
    nk_size_t const column_high = (nk_size_t)vec_extract(nearest_columns_u64x2, 1);
    int const takes_high = nearest_high < nearest_low || (nearest_high == nearest_low && column_high < column_low);
    assignment->nearest = takes_high ? nearest_high : nearest_low;
    assignment->nearest_column = takes_high ? column_high : column_low;
}

/** @p value_u64x2 × @p fraction / 2³² per lane, cut below, with @p fraction under 2³²: the even
 *  32-bit words of the little-endian lanes are their low halves. */
NUMKONG_INLINE nk_vu64x2_t nk_shapes_mix_u64x2_powervsx_(nk_vu64x2_t value_u64x2, nk_vu32x4_t fraction_u32x4) {
    nk_vu32x4_t const words_u32x4 = (nk_vu32x4_t)value_u64x2;
    return vec_add(vec_mulo(words_u32x4, fraction_u32x4),
                   vec_sr(vec_mule(words_u32x4, fraction_u32x4), vec_splats((unsigned long long)32)));
}

/** One Frank-Wolfe step like @c nk_shapes_plan_step_f16_serial_, with Dx × W summed in register
 *  tiles of 4 rows by 4 columns of 32-bit products, the even and odd columns apart, and the columns
 *  past the last whole tile like the serial step. A whole step takes the vertex's gradient as it
 *  is, as the plan's share is zero or, on a start, its gradient. A tile past the last row repeats
 *  the last row. */
NUMKONG_INLINE void nk_shapes_plan_step_f16_powervsx_(nk_f32_t *plan, nk_i64_t *gradient, nk_u32_t const *weights,
                                                      nk_u32_t const *row_distances, nk_size_t rows, nk_size_t columns,
                                                      nk_u64_t keep, nk_u64_t step, int shift) {
    nk_size_t const tiles_end = columns & ~(nk_size_t)3;
    int const whole = step >> 32 != 0;
    nk_vu32x4_t const keep_u32x4 = vec_splats((unsigned int)keep), step_u32x4 = vec_splats((unsigned int)step);
    nk_vu64x2_t const shift_u64x2 = vec_splats((unsigned long long)shift);
    nk_f32_t const plan_keep = (nk_f32_t)keep * 0x1p-32f;
    nk_size_t const column_tiles = tiles_end / 4;
    for (nk_size_t tile = 0; tile != nk_size_divide_round_up_(rows, 4) * column_tiles; ++tile) {
        nk_size_t const row = tile / column_tiles * 4, column = tile % column_tiles * 4;
        nk_size_t const tile_rows = rows - row < 4 ? rows - row : 4;
        nk_u32_t const *tile_distances[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            tile_distances[lane] = row_distances + (row + (lane < tile_rows ? lane : tile_rows - 1)) * rows;
        nk_vu64x2_t even_u64x2[4], odd_u64x2[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            even_u64x2[lane] = odd_u64x2[lane] = vec_splats((unsigned long long)0);
        for (nk_size_t other = 0; other != rows; ++other) {
            nk_vu32x4_t const weights_u32x4 = vec_xl(0, (unsigned int const *)(weights + other * columns + column));
            for (nk_size_t lane = 0; lane != 4; ++lane) {
                nk_vu32x4_t const distance_u32x4 = vec_splats((unsigned int)tile_distances[lane][other]);
                even_u64x2[lane] = vec_add(even_u64x2[lane], vec_mule(weights_u32x4, distance_u32x4));
                odd_u64x2[lane] = vec_add(odd_u64x2[lane], vec_mulo(weights_u32x4, distance_u32x4));
            }
        }
        for (nk_size_t lane = 0; lane != tile_rows; ++lane) {
            nk_f32_t *plan_cells = plan + (row + lane) * columns + column;
            unsigned long long *gradient_cells = (unsigned long long *)(gradient + (row + lane) * columns + column);
            nk_vu64x2_t const products_u64x2[2] = {vec_mergeh(even_u64x2[lane], odd_u64x2[lane]),
                                                   vec_mergel(even_u64x2[lane], odd_u64x2[lane])};
            for (int half = 0; half != 2; ++half) {
                nk_vu64x2_t const stepped_u64x2 = vec_sr(
                    whole ? products_u64x2[half] : nk_shapes_mix_u64x2_powervsx_(products_u64x2[half], step_u32x4),
                    shift_u64x2);
                nk_vu64x2_t const kept_u64x2 = whole ? vec_splats((unsigned long long)0)
                                                     : nk_shapes_mix_u64x2_powervsx_(
                                                           vec_xl(0, gradient_cells + 2 * half), keep_u32x4);
                vec_xst(vec_add(kept_u64x2, stepped_u64x2), 0, gradient_cells + 2 * half);
            }
            vec_xst(vec_mul(vec_xl(0, plan_cells), vec_splats(plan_keep)), 0, plan_cells);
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
NUMKONG_INLINE void nk_shapes_reduced_costs_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                          nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t row, nk_size_t column, nk_vi64x2_t *low_i64x2,
                                                          nk_vi64x2_t *high_i64x2) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t *row_points = views->row_points, *rotated_points = views->rotated_points + column;
    long long const *column_potentials = (long long const *)(views->potential + rows + column);
    nk_vi64x2_t const row_potential_i64x2 = vec_splats((long long)views->potential[row]);
    nk_vi64x2_t costs_low_i64x2, costs_high_i64x2;
    if (gradient) {
        long long const *row_gradient = (long long const *)(gradient + row * columns + column);
        costs_low_i64x2 = vec_neg(vec_xl(0, row_gradient)), costs_high_i64x2 = vec_neg(vec_xl(16, row_gradient));
    }
    else
        nk_shapes_fixed_costs_f32x4_powervsx_(
            views,
            nk_shapes_point_costs_f32x4_powervsx_(vec_splats(row_points[row]), vec_splats(row_points[stride + row]),
                                                  vec_splats(row_points[2 * stride + row]), vec_xl(0, rotated_points),
                                                  vec_xl(0, rotated_points + stride),
                                                  vec_xl(0, rotated_points + 2 * stride)),
            &costs_low_i64x2, &costs_high_i64x2);
    *low_i64x2 = vec_add(vec_sub(costs_low_i64x2, row_potential_i64x2), vec_xl(0, column_potentials));
    *high_i64x2 = vec_add(vec_sub(costs_high_i64x2, row_potential_i64x2), vec_xl(16, column_potentials));
}

/** Keeps the first of two reduced costs from @p column that beats the running least. */
NUMKONG_INLINE void nk_shapes_keep_least_f64x2_powervsx_(nk_vf64x2_t reduced_f64x2, nk_size_t row, nk_size_t column,
                                                         nk_vf64x2_t *least_f64x2, nk_f64_t *entering_cost,
                                                         nk_size_t *entering_row, nk_size_t *entering_column) {
    if (!vec_any_lt(reduced_f64x2, *least_f64x2)) return;
    nk_f64_t const reduced_low = vec_extract(reduced_f64x2, 0), reduced_high = vec_extract(reduced_f64x2, 1);
    int const takes_high = reduced_high < reduced_low;
    *entering_cost = takes_high ? reduced_high : reduced_low;
    *entering_row = row, *entering_column = column + takes_high;
    *least_f64x2 = vec_splats(*entering_cost);
}

/** Keeps a tile's first least reduced cost below @p entering_cost, four columns at a time. The
 *  lanes past a tile read neighboring workspace and cost infinity. */
NUMKONG_INLINE void nk_shapes_price_tile_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                       nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                       nk_size_t row, nk_size_t column, nk_size_t tile,
                                                       nk_i64_t *entering_cost, nk_size_t *entering_row,
                                                       nk_size_t *entering_column) {
    nk_vi64x2_t least_i64x2 = vec_splats((long long)*entering_cost), low_i64x2, high_i64x2;
    nk_size_t const quads_end = tile & ~(nk_size_t)3;
    for (nk_size_t step = 0; step != quads_end; step += 4) {
        nk_shapes_reduced_costs_f16_powervsx_(views, gradient, rows, columns, row, column + step, &low_i64x2,
                                              &high_i64x2);
        nk_shapes_keep_least_i64x2_powervsx_(low_i64x2, row, column + step, &least_i64x2, entering_cost, entering_row,
                                             entering_column);
        nk_shapes_keep_least_i64x2_powervsx_(high_i64x2, row, column + step + 2, &least_i64x2, entering_cost,
                                             entering_row, entering_column);
    }
    if (quads_end == tile) return;
    nk_shapes_reduced_costs_f16_powervsx_(views, gradient, rows, columns, row, column + quads_end, &low_i64x2,
                                          &high_i64x2);
    nk_vi64x2_t const infinity_i64x2 = vec_splats((long long)nk_shapes_infinity_f16_serial_());
    nk_vi64x2_t const remaining_i64x2 = vec_splats((long long)(tile - quads_end));
    nk_vi64x2_t const low_lanes_i64x2 = {0, 1}, high_lanes_i64x2 = {2, 3};
    nk_shapes_keep_least_i64x2_powervsx_(
        vec_sel(infinity_i64x2, low_i64x2, vec_cmplt(low_lanes_i64x2, remaining_i64x2)), row, column + quads_end,
        &least_i64x2, entering_cost, entering_row, entering_column);
    nk_shapes_keep_least_i64x2_powervsx_(
        vec_sel(infinity_i64x2, high_i64x2, vec_cmplt(high_lanes_i64x2, remaining_i64x2)), row, column + quads_end + 2,
        &least_i64x2, entering_cost, entering_row, entering_column);
}

NUMKONG_INLINE void nk_shapes_tree_costs_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                       nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_fixed_cost_f16_serial_(
                                                views, nk_shapes_point_cost_f16_powervsx_(views, row, column));
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                                nk_i64_t const *gradient, nk_size_t rows,
                                                                nk_size_t columns, nk_i64_t tolerance) {
    nk_shapes_simplex_f16_serial_t simplex;
    nk_shapes_simplex_start_f16_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                        tolerance);
    nk_shapes_tree_costs_f16_powervsx_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f16_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f16_serial_(&simplex))
        nk_shapes_price_tile_f16_powervsx_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                           &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_f32_t nk_shapes_tree_cost_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views, nk_size_t rows,
                                                          nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f32_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f32_t)flow[node] * nk_shapes_point_cost_f16_powervsx_(views, row, column);
    }
    return cost / (nk_f32_t)(rows * columns);
}

NUMKONG_INLINE nk_vf64x2_t nk_shapes_point_costs_f64x2_powervsx_(nk_vf64x2_t row_x_f64x2, nk_vf64x2_t row_y_f64x2,
                                                                 nk_vf64x2_t row_z_f64x2, nk_vf64x2_t column_x_f64x2,
                                                                 nk_vf64x2_t column_y_f64x2,
                                                                 nk_vf64x2_t column_z_f64x2) {
    nk_vf64x2_t const delta_x_f64x2 = vec_sub(row_x_f64x2, column_x_f64x2);
    nk_vf64x2_t const delta_y_f64x2 = vec_sub(row_y_f64x2, column_y_f64x2);
    nk_vf64x2_t const delta_z_f64x2 = vec_sub(row_z_f64x2, column_z_f64x2);
    nk_vf64x2_t const planar_f64x2 = vec_add(vec_mul(delta_x_f64x2, delta_x_f64x2),
                                             vec_mul(delta_y_f64x2, delta_y_f64x2));
    return vec_add(planar_f64x2, vec_mul(delta_z_f64x2, delta_z_f64x2));
}

NUMKONG_INLINE nk_f64_t nk_shapes_point_cost_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views, nk_size_t row,
                                                           nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    return vec_extract(
        nk_shapes_point_costs_f64x2_powervsx_(
            vec_splats(row_points[row]), vec_splats(row_points[stride + row]), vec_splats(row_points[2 * stride + row]),
            vec_splats(rotated_points[column]), vec_splats(rotated_points[stride + column]),
            vec_splats(rotated_points[2 * stride + column])),
        0);
}

NUMKONG_INLINE nk_vf64x2_t nk_shapes_reduced_costs_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                                 nk_f64_t const *gradient, nk_size_t rows,
                                                                 nk_size_t columns, nk_size_t row, nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    nk_vf64x2_t const row_potential_f64x2 = vec_splats(views->potential[row]);
    nk_vf64x2_t const column_potentials_f64x2 = vec_xl(0, views->potential + rows + column);
    if (gradient)
        return vec_sub(column_potentials_f64x2,
                       vec_add(vec_xl(0, gradient + row * columns + column), row_potential_f64x2));
    nk_vf64x2_t const costs_f64x2 = nk_shapes_point_costs_f64x2_powervsx_(
        vec_splats(row_points[row]), vec_splats(row_points[stride + row]), vec_splats(row_points[2 * stride + row]),
        vec_xl(0, rotated_points + column), vec_xl(0, rotated_points + stride + column),
        vec_xl(0, rotated_points + 2 * stride + column));
    return vec_add(vec_sub(costs_f64x2, row_potential_f64x2), column_potentials_f64x2);
}

NUMKONG_INLINE void nk_shapes_price_tile_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                       nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                       nk_size_t row, nk_size_t column, nk_size_t tile,
                                                       nk_f64_t *entering_cost, nk_size_t *entering_row,
                                                       nk_size_t *entering_column) {
    nk_vf64x2_t least_f64x2 = vec_splats(*entering_cost);
    nk_size_t const pairs_end = tile & ~(nk_size_t)1;
    for (nk_size_t step = 0; step != pairs_end; step += 2)
        nk_shapes_keep_least_f64x2_powervsx_(
            nk_shapes_reduced_costs_f64_powervsx_(views, gradient, rows, columns, row, column + step), row,
            column + step, &least_f64x2, entering_cost, entering_row, entering_column);
    if (pairs_end == tile) return;
    nk_vf64x2_t const reduced_f64x2 = nk_shapes_reduced_costs_f64_powervsx_(views, gradient, rows, columns, row,
                                                                            column + pairs_end);
    nk_shapes_keep_least_f64x2_powervsx_(vec_insert(NUMKONG_F64_INF, reduced_f64x2, 1), row, column + pairs_end,
                                         &least_f64x2, entering_cost, entering_row, entering_column);
}

NUMKONG_INLINE void nk_shapes_tree_costs_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                       nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_point_cost_f64_powervsx_(views, row, column);
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                                nk_f64_t const *gradient, nk_size_t rows,
                                                                nk_size_t columns, nk_f64_t tolerance) {
    nk_shapes_simplex_f64_serial_t simplex;
    nk_shapes_simplex_start_f64_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                        tolerance);
    nk_shapes_tree_costs_f64_powervsx_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f64_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f64_serial_(&simplex))
        nk_shapes_price_tile_f64_powervsx_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                           &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_f64_t nk_shapes_tree_cost_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views, nk_size_t rows,
                                                          nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f64_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f64_t)flow[node] * nk_shapes_point_cost_f64_powervsx_(views, row, column);
    }
    return cost / (nk_f64_t)(rows * columns);
}

/** Relaxes two of an assignment's columns from @p column through its @c row, given their costs,
 *  like @c nk_shapes_relax_row_f64_serial_, keeping the least open distance and its column per
 *  lane. The lane past an odd cloud reads neighboring workspace and stores it back. */
NUMKONG_INLINE void nk_shapes_relax_f64x2_powervsx_(nk_shapes_assignment_f64_serial_t *assignment, nk_size_t column,
                                                    nk_vf64x2_t costs_f64x2, nk_vf64x2_t *nearest_f64x2,
                                                    nk_vu64x2_t *nearest_columns_u64x2) {
    nk_vu64x2_t const columns_u64x2 = {(unsigned long long)column, (unsigned long long)column + 1};
    nk_vu64x2_t const valid_u64x2 = (nk_vu64x2_t)vec_cmplt(columns_u64x2,
                                                           vec_splats((unsigned long long)assignment->points));
    nk_vf64x2_t const reduced_f64x2 = vec_sub(
        vec_sub(costs_f64x2, vec_splats(assignment->row_potentials[assignment->row])),
        vec_xl(0, assignment->column_potentials + column));
    nk_vf64x2_t const closed_f64x2 = vec_xl(0, assignment->closed + column);
    nk_vf64x2_t const reached_f64x2 = vec_add(
        vec_add(vec_splats(assignment->base), vec_max(reduced_f64x2, vec_splats((nk_f64_t)0))), closed_f64x2);
    nk_vf64x2_t const last_f64x2 = vec_xl(0, assignment->distances + column);
    nk_vu64x2_t const nearer_u64x2 = vec_and(valid_u64x2, (nk_vu64x2_t)vec_cmplt(reached_f64x2, last_f64x2));
    nk_vf64x2_t const distances_f64x2 = vec_sel(last_f64x2, reached_f64x2, nearer_u64x2);
    unsigned long long *reached_from = (unsigned long long *)(assignment->reached_from + column);
    vec_xst(distances_f64x2, 0, assignment->distances + column);
    vec_xst(vec_sel(vec_xl(0, reached_from), vec_splats((unsigned long long)assignment->row), nearer_u64x2), 0,
            reached_from);
    nk_vf64x2_t const open_f64x2 = vec_add(distances_f64x2, closed_f64x2);
    nk_vu64x2_t const least_u64x2 = vec_and(valid_u64x2, (nk_vu64x2_t)vec_cmplt(open_f64x2, *nearest_f64x2));
    *nearest_f64x2 = vec_sel(*nearest_f64x2, open_f64x2, least_u64x2);
    *nearest_columns_u64x2 = vec_sel(*nearest_columns_u64x2, columns_u64x2, least_u64x2);
}

/** Leaves the lesser of the lanes' open distances and its first column in the assignment. */
NUMKONG_INLINE void nk_shapes_nearest_f64x2_powervsx_(nk_shapes_assignment_f64_serial_t *assignment,
                                                      nk_vf64x2_t nearest_f64x2, nk_vu64x2_t nearest_columns_u64x2) {
    nk_f64_t const nearest_low = vec_extract(nearest_f64x2, 0), nearest_high = vec_extract(nearest_f64x2, 1);
    nk_size_t const column_low = (nk_size_t)vec_extract(nearest_columns_u64x2, 0);
    nk_size_t const column_high = (nk_size_t)vec_extract(nearest_columns_u64x2, 1);
    int const takes_high = nearest_high < nearest_low || (nearest_high == nearest_low && column_high < column_low);
    assignment->nearest = takes_high ? nearest_high : nearest_low;
    assignment->nearest_column = takes_high ? column_high : column_low;
}

NUMKONG_INLINE void nk_shapes_relax_row_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                      nk_i64_t const *gradient,
                                                      nk_shapes_assignment_f16_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row, stride = views->points_stride;
    nk_f32_t *row_points = views->row_points, *rotated_points = views->rotated_points;
    nk_vf32x4_t const row_x_f32x4 = vec_splats(row_points[row]), row_y_f32x4 = vec_splats(row_points[stride + row]);
    nk_vf32x4_t const row_z_f32x4 = vec_splats(row_points[2 * stride + row]);
    nk_vi64x2_t nearest_i64x2 = vec_splats((long long)nk_shapes_infinity_f16_serial_());
    nk_vu64x2_t nearest_columns_u64x2 = vec_splats((unsigned long long)0);
    for (nk_size_t column = 0; column < points; column += 4) {
        nk_vi64x2_t costs_low_i64x2, costs_high_i64x2;
        if (gradient) {
            long long const *row_gradient = (long long const *)(gradient + row * points + column);
            costs_low_i64x2 = vec_neg(vec_xl(0, row_gradient)), costs_high_i64x2 = vec_neg(vec_xl(16, row_gradient));
        }
        else
            nk_shapes_fixed_costs_f32x4_powervsx_(
                views,
                nk_shapes_point_costs_f32x4_powervsx_(
                    row_x_f32x4, row_y_f32x4, row_z_f32x4, vec_xl(0, rotated_points + column),
                    vec_xl(0, rotated_points + stride + column), vec_xl(0, rotated_points + 2 * stride + column)),
                &costs_low_i64x2, &costs_high_i64x2);
        nk_shapes_relax_i64x2_powervsx_(assignment, column, costs_low_i64x2, &nearest_i64x2, &nearest_columns_u64x2);
        if (column + 2 < points)
            nk_shapes_relax_i64x2_powervsx_(assignment, column + 2, costs_high_i64x2, &nearest_i64x2,
                                            &nearest_columns_u64x2);
    }
    nk_shapes_nearest_i64x2_powervsx_(assignment, nearest_i64x2, nearest_columns_u64x2);
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                              nk_i64_t const *gradient, nk_size_t points,
                                                              nk_i64_t tolerance) {
    nk_shapes_assignment_f16_serial_t assignment;
    nk_shapes_assignment_start_f16_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                           views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f16_serial_(&assignment))
        nk_shapes_relax_row_f16_powervsx_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                          nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_i64_t tolerance, int solver, nk_f32_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f16_powervsx_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f16_powervsx_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f16_powervsx_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f16_serial_(views, rows);
    return shipped;
}

/** One Frank-Wolfe step like @c nk_shapes_plan_step_f64_serial_, with Dx × W summed in register
 *  tiles of 4 rows by 4 columns, each lane's sum in the serial order and unfused, so it rounds as
 *  every capability does. A tile past the last row repeats it, and the columns past the last tile
 *  sum one cell at a time. */
NUMKONG_INLINE void nk_shapes_plan_step_f64_powervsx_(nk_f64_t *plan, nk_f64_t *gradient, nk_f64_t const *weights,
                                                      nk_f64_t const *row_distances, nk_size_t rows, nk_size_t columns,
                                                      nk_f64_t keep, nk_f64_t step) {
    nk_size_t const tiles_end = columns & ~(nk_size_t)3;
    nk_vf64x2_t const keep_f64x2 = vec_splats(keep), step_f64x2 = vec_splats(step);
    nk_size_t const column_tiles = tiles_end / 4;
    for (nk_size_t tile = 0; tile != nk_size_divide_round_up_(rows, 4) * column_tiles; ++tile) {
        nk_size_t const row = tile / column_tiles * 4, column = tile % column_tiles * 4;
        nk_size_t const tile_rows = rows - row < 4 ? rows - row : 4;
        nk_f64_t const *tile_distances[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            tile_distances[lane] = row_distances + (row + (lane < tile_rows ? lane : tile_rows - 1)) * rows;
        nk_vf64x2_t products_f64x2[8];
        for (nk_size_t lane = 0; lane != 8; ++lane) products_f64x2[lane] = vec_splats((nk_f64_t)0);
        for (nk_size_t other = 0; other != rows; ++other) {
            nk_f64_t const *weights_row = weights + other * columns + column;
            nk_vf64x2_t const weights_low_f64x2 = vec_xl(0, weights_row);
            nk_vf64x2_t const weights_high_f64x2 = vec_xl(0, weights_row + 2);
            for (nk_size_t lane = 0; lane != 4; ++lane) {
                nk_vf64x2_t const distance_f64x2 = vec_splats(tile_distances[lane][other]);
                // Unfused on purpose, so every capability rounds the product before the sum
                nk_vf64x2_t const low_f64x2 = vec_mul(distance_f64x2, weights_low_f64x2);
                nk_vf64x2_t const high_f64x2 = vec_mul(distance_f64x2, weights_high_f64x2);
                products_f64x2[2 * lane] = vec_add(products_f64x2[2 * lane], low_f64x2);
                products_f64x2[2 * lane + 1] = vec_add(products_f64x2[2 * lane + 1], high_f64x2);
            }
        }
        for (nk_size_t lane = 0; lane != tile_rows; ++lane) {
            nk_f64_t *plan_cells = plan + (row + lane) * columns + column;
            nk_f64_t *gradient_cells = gradient + (row + lane) * columns + column;
            nk_vf64x2_t const plan_low_f64x2 = vec_mul(keep_f64x2, vec_xl(0, plan_cells));
            nk_vf64x2_t const plan_high_f64x2 = vec_mul(keep_f64x2, vec_xl(0, plan_cells + 2));
            nk_vf64x2_t const gradient_low_f64x2 = vec_add(vec_mul(keep_f64x2, vec_xl(0, gradient_cells)),
                                                           vec_mul(step_f64x2, products_f64x2[2 * lane]));
            nk_vf64x2_t const gradient_high_f64x2 = vec_add(vec_mul(keep_f64x2, vec_xl(0, gradient_cells + 2)),
                                                            vec_mul(step_f64x2, products_f64x2[2 * lane + 1]));
            vec_xst(plan_low_f64x2, 0, plan_cells), vec_xst(plan_high_f64x2, 0, plan_cells + 2);
            vec_xst(gradient_low_f64x2, 0, gradient_cells), vec_xst(gradient_high_f64x2, 0, gradient_cells + 2);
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

NUMKONG_INLINE nk_f32_t nk_shapes_wasserstein_procrustes_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                                       nk_size_t rows, nk_size_t columns,
                                                                       nk_i64_t tolerance, nk_f32_t *rotation) {
    nk_shapes_procrustes_f16_serial_t search;
    nk_shapes_procrustes_start_f16_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f16_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f16_powervsx_(views, NUMKONG_NULL, rows, columns, search.tolerance, solver,
                                                           &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f32_t nk_shapes_gromov_wasserstein_f16_powervsx_(nk_shapes_workspace_f16_serial_t const *views,
                                                                   nk_size_t rows, nk_size_t columns,
                                                                   nk_i64_t tolerance, nk_f32_t row_radius,
                                                                   nk_f32_t column_radius, nk_f32_t *rotation) {
    nk_shapes_gromov_f16_serial_t search;
    nk_shapes_wasserstein_procrustes_f16_powervsx_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f16_serial_(&search, views, rows, columns, row_radius, column_radius);
    nk_shapes_gromov_start_f16_serial_(&search, views);
    for (int request; (request = nk_shapes_gromov_next_f16_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f16_powervsx_(search.plan, search.gradient, search.weights, search.row_distances, rows,
                                              columns, search.keep, search.step, search.gradient_shift);
        else
            nk_shapes_transport_f16_powervsx_(views, search.gradient, rows, columns, search.tolerance, request,
                                              NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE void nk_shapes_relax_row_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                      nk_f64_t const *gradient,
                                                      nk_shapes_assignment_f64_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row, stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    nk_vf64x2_t const row_x_f64x2 = vec_splats(row_points[row]), row_y_f64x2 = vec_splats(row_points[stride + row]);
    nk_vf64x2_t const row_z_f64x2 = vec_splats(row_points[2 * stride + row]);
    nk_vf64x2_t nearest_f64x2 = vec_splats((nk_f64_t)NUMKONG_F64_INF);
    nk_vu64x2_t nearest_columns_u64x2 = vec_splats((unsigned long long)0);
    for (nk_size_t column = 0; column < points; column += 2) {
        nk_vf64x2_t const costs_f64x2 = gradient ? vec_neg(vec_xl(0, gradient + row * points + column))
                                                 : nk_shapes_point_costs_f64x2_powervsx_(
                                                       row_x_f64x2, row_y_f64x2, row_z_f64x2,
                                                       vec_xl(0, rotated_points + column),
                                                       vec_xl(0, rotated_points + stride + column),
                                                       vec_xl(0, rotated_points + 2 * stride + column));
        nk_shapes_relax_f64x2_powervsx_(assignment, column, costs_f64x2, &nearest_f64x2, &nearest_columns_u64x2);
    }
    nk_shapes_nearest_f64x2_powervsx_(assignment, nearest_f64x2, nearest_columns_u64x2);
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                              nk_f64_t const *gradient, nk_size_t points,
                                                              nk_f64_t tolerance) {
    nk_shapes_assignment_f64_serial_t assignment;
    nk_shapes_assignment_start_f64_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                           views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f64_serial_(&assignment))
        nk_shapes_relax_row_f64_powervsx_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f64_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                          nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_f64_t tolerance, int solver, nk_f64_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f64_powervsx_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f64_powervsx_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f64_powervsx_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f64_serial_(views, rows);
    return shipped;
}

NUMKONG_INLINE nk_f64_t nk_shapes_wasserstein_procrustes_f32_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                                       nk_size_t rows, nk_size_t columns,
                                                                       nk_f64_t tolerance, nk_f64_t *rotation) {
    nk_shapes_procrustes_f64_serial_t search;
    nk_shapes_procrustes_start_f64_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f64_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f64_powervsx_(views, NUMKONG_NULL, rows, columns, search.tolerance, solver,
                                                           &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f64_t nk_shapes_gromov_wasserstein_f32_powervsx_(nk_shapes_workspace_f64_serial_t const *views,
                                                                   nk_size_t rows, nk_size_t columns,
                                                                   nk_f64_t tolerance, nk_f64_t const *row_distances,
                                                                   nk_f64_t const *column_distances,
                                                                   nk_f64_t *rotation) {
    nk_shapes_gromov_f64_serial_t search;
    nk_shapes_wasserstein_procrustes_f32_powervsx_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f64_serial_(&search, views, rows, columns, row_distances, column_distances, tolerance);
    nk_shapes_gromov_start_f64_serial_(&search);
    for (int request; (request = nk_shapes_gromov_next_f64_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f64_powervsx_(search.plan, search.gradient, search.weights, row_distances, rows,
                                              columns, search.keep, search.step);
        else
            nk_shapes_transport_f64_powervsx_(views, search.gradient, rows, columns, search.tolerance, request,
                                              NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f32_powervsx_(nk_f32_t *matrix, nk_f32_t *quaternion) {
    nk_jacobi_start_f32_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f32_t const norm = nk_jacobi_half_angle_f32_serial_(matrix);
            nk_jacobi_conjugate_f32_serial_(axis, nk_rsqrt_f32_powervsx_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f32_serial_(matrix, 0x1p-24f)) break;
    }
    nk_f32_t const length_squared = nk_jacobi_length_squared_f32_serial_(quaternion);
    nk_jacobi_rescale_f32_serial_(nk_rsqrt_f32_powervsx_(length_squared), quaternion);
}

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f64_powervsx_(nk_f64_t *matrix, nk_f64_t *quaternion) {
    nk_jacobi_start_f64_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const norm = nk_jacobi_half_angle_f64_serial_(matrix);
            nk_jacobi_conjugate_f64_serial_(axis, nk_rsqrt_f64_powervsx_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f64_serial_(matrix, 0x1p-53)) break;
    }
    nk_f64_t const length_squared = nk_jacobi_length_squared_f64_serial_(quaternion);
    nk_jacobi_rescale_f64_serial_(nk_rsqrt_f64_powervsx_(length_squared), quaternion);
}

/** The next four @c f16 points of the @p left remaining, each axis in f32 lanes, with
 *  @p valid_u32x4 over the lanes holding one. Padded lanes read zero. */
NUMKONG_INLINE void nk_shapes_load_points_f16_powervsx_(nk_f16_t const *points, nk_size_t left, nk_vf32x4_t *x_f32x4,
                                                        nk_vf32x4_t *y_f32x4, nk_vf32x4_t *z_f32x4,
                                                        nk_vu32x4_t *valid_u32x4) {
    // Halves 0 to 7 hold [x0 y0 z0 x1 y1 z1 x2 y2] and 8 to 11 hold [z2 x3 y3 z3]
    nk_vu8x16_t const x_bytes_u8x16 = {0, 1, 6, 7, 12, 13, 18, 19, 0, 1, 6, 7, 12, 13, 18, 19};
    nk_vu8x16_t const y_bytes_u8x16 = {2, 3, 8, 9, 14, 15, 20, 21, 2, 3, 8, 9, 14, 15, 20, 21};
    nk_vu8x16_t const z_bytes_u8x16 = {4, 5, 10, 11, 16, 17, 22, 23, 4, 5, 10, 11, 16, 17, 22, 23};
    nk_vu32x4_t const lanes_u32x4 = {0, 1, 2, 3};
    nk_size_t const points_count = left < 4 ? left : 4, bytes = points_count * 3 * sizeof(nk_f16_t);
    // `lxvl` takes at most 16 bytes, however many the length asks for
    nk_vu16x8_t const front_u16x8 = vec_xl_len((nk_u16_t *)points, bytes);
    nk_vu16x8_t const back_u16x8 = vec_xl_len((nk_u16_t *)points + 8, bytes > 16 ? bytes - 16 : 0);
    *x_f32x4 = vec_extract_fp32_from_shorth(vec_perm(front_u16x8, back_u16x8, x_bytes_u8x16));
    *y_f32x4 = vec_extract_fp32_from_shorth(vec_perm(front_u16x8, back_u16x8, y_bytes_u8x16));
    *z_f32x4 = vec_extract_fp32_from_shorth(vec_perm(front_u16x8, back_u16x8, z_bytes_u8x16));
    *valid_u32x4 = (nk_vu32x4_t)vec_cmplt(lanes_u32x4, vec_splats((nk_u32_t)points_count));
}

/** The moments of a cloud of @c f16 points as @ref nk_shapes_moments_f16_serial_ defines them, four
 *  points per step. */
NUMKONG_INLINE nk_f32_t nk_shapes_moments_f16_powervsx_(nk_f16_t const *points, nk_size_t count, nk_f32_t *centroid,
                                                        nk_f32_t *covariance) {
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    nk_vf32x4_t x_f32x4, y_f32x4, z_f32x4;
    nk_vu32x4_t valid_u32x4;
    nk_shapes_load_points_f16_powervsx_(points, 1, &x_f32x4, &y_f32x4, &z_f32x4, &valid_u32x4);
    nk_vf32x4_t const first_x_f32x4 = vec_splat(x_f32x4, 0), first_y_f32x4 = vec_splat(y_f32x4, 0);
    nk_vf32x4_t const first_z_f32x4 = vec_splat(z_f32x4, 0);
    nk_vf32x4_t sum_x_f32x4 = vec_splats(0.0f), sum_y_f32x4 = sum_x_f32x4, sum_z_f32x4 = sum_x_f32x4;
    nk_vu32x4_t coincident_u32x4 = vec_splats(~0u);
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f16_powervsx_(points + index * 3, count - index, &x_f32x4, &y_f32x4, &z_f32x4,
                                            &valid_u32x4);
        sum_x_f32x4 = vec_add(sum_x_f32x4, x_f32x4), sum_y_f32x4 = vec_add(sum_y_f32x4, y_f32x4);
        sum_z_f32x4 = vec_add(sum_z_f32x4, z_f32x4);
        nk_vu32x4_t const same_u32x4 = (nk_vu32x4_t)vec_and(
            vec_and(vec_cmpeq(x_f32x4, first_x_f32x4), vec_cmpeq(y_f32x4, first_y_f32x4)),
            vec_cmpeq(z_f32x4, first_z_f32x4));
        coincident_u32x4 = vec_and(coincident_u32x4, vec_orc(same_u32x4, valid_u32x4));
    }
    nk_f32_t const points_count = (nk_f32_t)count;
    centroid[0] = nk_hsum_f32x4_powervsx_(sum_x_f32x4) / points_count;
    centroid[1] = nk_hsum_f32x4_powervsx_(sum_y_f32x4) / points_count;
    centroid[2] = nk_hsum_f32x4_powervsx_(sum_z_f32x4) / points_count;
    nk_vf32x4_t const centroid_x_f32x4 = vec_splats(centroid[0]), centroid_y_f32x4 = vec_splats(centroid[1]);
    nk_vf32x4_t const centroid_z_f32x4 = vec_splats(centroid[2]);
    nk_vf32x4_t moments_f32x4[6];
    for (int entry = 0; entry != 6; ++entry) moments_f32x4[entry] = vec_splats(0.0f);
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f16_powervsx_(points + index * 3, count - index, &x_f32x4, &y_f32x4, &z_f32x4,
                                            &valid_u32x4);
        x_f32x4 = vec_sel(x_f32x4, vec_sub(x_f32x4, centroid_x_f32x4), valid_u32x4);
        y_f32x4 = vec_sel(y_f32x4, vec_sub(y_f32x4, centroid_y_f32x4), valid_u32x4);
        z_f32x4 = vec_sel(z_f32x4, vec_sub(z_f32x4, centroid_z_f32x4), valid_u32x4);
        moments_f32x4[0] = vec_madd(x_f32x4, x_f32x4, moments_f32x4[0]);
        moments_f32x4[1] = vec_madd(y_f32x4, x_f32x4, moments_f32x4[1]);
        moments_f32x4[2] = vec_madd(y_f32x4, y_f32x4, moments_f32x4[2]);
        moments_f32x4[3] = vec_madd(z_f32x4, x_f32x4, moments_f32x4[3]);
        moments_f32x4[4] = vec_madd(z_f32x4, y_f32x4, moments_f32x4[4]);
        moments_f32x4[5] = vec_madd(z_f32x4, z_f32x4, moments_f32x4[5]);
    }
    for (int entry = 0; entry != 6; ++entry)
        covariance[entry] = nk_hsum_f32x4_powervsx_(moments_f32x4[entry]) / points_count;
    return vec_all_ne(coincident_u32x4, vec_splats(0u))
               ? 0
               : nk_sqrt_f32_powervsx_(covariance[0] + covariance[2] + covariance[5]);
}

/** The pack of one cloud from its moments, as @c nk_shapes_pack_f16_serial_ lays it out, storing
 *  each step's points and measuring what was stored in one sweep, with zeros in the padding. */
NUMKONG_INLINE void nk_shapes_pack_f16_powervsx_(nk_f16_t const *points, nk_size_t count, nk_f32_t const *centroid,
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
    nk_f16_t *packed_x = (nk_f16_t *)(packed_bytes + header_bytes);
    nk_f32_t spreads[6] = {covariance[0], covariance[1], covariance[2], covariance[3], covariance[4], covariance[5]};
    nk_f32_t quaternion[4], basis[9], axes[9];
    int upper_tied, lower_tied;
    nk_jacobi_eigenanalysis_f32_powervsx_(spreads, quaternion);
    // Eigenvalues within 2⁻¹⁶ of the largest tie; F16's coarser rounding widens that to 2⁻⁷
    nk_shapes_sorted_basis_f32_serial_(spreads, quaternion, 0x1p-7f, basis, &upper_tied, &lower_tied);
    if (upper_tied && lower_tied) nk_shapes_pick_axis_f16_serial_(points, count, centroid, basis);
    else if (upper_tied || lower_tied) nk_shapes_turn_plane_f16_serial_(points, count, centroid, basis);
    nk_shapes_frame_f32_serial_(basis, upper_tied, header->frame, axes);
    for (int cell = 0; cell != 9; ++cell) axes[cell] /= scale;
    nk_vf32x4_t const centroid_x_f32x4 = vec_splats(centroid[0]), centroid_y_f32x4 = vec_splats(centroid[1]);
    nk_vf32x4_t const centroid_z_f32x4 = vec_splats(centroid[2]);
    nk_vf32x4_t moments_f32x4[6], largest_f32x4 = vec_splats(0.0f);
    for (int entry = 0; entry != 6; ++entry) moments_f32x4[entry] = vec_splats(0.0f);
    nk_vf32x4_t x_f32x4, y_f32x4, z_f32x4, stored_f32x4[3];
    nk_vu32x4_t valid_u32x4;
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f16_powervsx_(points + index * 3, count - index, &x_f32x4, &y_f32x4, &z_f32x4,
                                            &valid_u32x4);
        x_f32x4 = vec_sub(x_f32x4, centroid_x_f32x4), y_f32x4 = vec_sub(y_f32x4, centroid_y_f32x4);
        z_f32x4 = vec_sub(z_f32x4, centroid_z_f32x4);
        for (int axis = 0; axis != 3; ++axis) {
            nk_vf32x4_t const rotated_f32x4 = vec_madd(
                z_f32x4, vec_splats(axes[axis * 3 + 2]),
                vec_madd(y_f32x4, vec_splats(axes[axis * 3 + 1]), vec_mul(x_f32x4, vec_splats(axes[axis * 3]))));
            nk_vf32x4_t const masked_f32x4 = vec_sel(vec_splats(0.0f), rotated_f32x4, valid_u32x4);
            nk_vu16x8_t const stored_u16x8 = vec_pack_to_short_fp32(masked_f32x4, masked_f32x4);
            vec_xst_len((nk_vu8x16_t)stored_u16x8, (nk_u8_t *)(packed_x + axis * axis_stride + index), 8);
            // The spreads describe the stored points, so the sweep measures them after rounding
            stored_f32x4[axis] = vec_extract_fp32_from_shorth(stored_u16x8);
        }
        x_f32x4 = stored_f32x4[0], y_f32x4 = stored_f32x4[1], z_f32x4 = stored_f32x4[2];
        nk_vf32x4_t const xx_f32x4 = vec_mul(x_f32x4, x_f32x4), yy_f32x4 = vec_mul(y_f32x4, y_f32x4);
        nk_vf32x4_t const zz_f32x4 = vec_mul(z_f32x4, z_f32x4);
        largest_f32x4 = vec_max(largest_f32x4, vec_add(vec_add(xx_f32x4, yy_f32x4), zz_f32x4));
        moments_f32x4[0] = vec_add(moments_f32x4[0], xx_f32x4);
        moments_f32x4[1] = vec_madd(y_f32x4, x_f32x4, moments_f32x4[1]);
        moments_f32x4[2] = vec_add(moments_f32x4[2], yy_f32x4);
        moments_f32x4[3] = vec_madd(z_f32x4, x_f32x4, moments_f32x4[3]);
        moments_f32x4[4] = vec_madd(z_f32x4, y_f32x4, moments_f32x4[4]);
        moments_f32x4[5] = vec_add(moments_f32x4[5], zz_f32x4);
    }
    nk_u16_t *padding_bits = (nk_u16_t *)packed_x;
    for (nk_size_t index = (count + 3) & ~(nk_size_t)3; index < axis_stride; ++index)
        for (int axis = 0; axis != 3; ++axis) padding_bits[axis * axis_stride + index] = 0;
    nk_f32_t moments[6];
    for (int entry = 0; entry != 6; ++entry)
        moments[entry] = nk_hsum_f32x4_powervsx_(moments_f32x4[entry]) / (nk_f32_t)count;
    nk_jacobi_eigenanalysis_f32_powervsx_(moments, quaternion);
    largest_f32x4 = vec_max(largest_f32x4, vec_sld(largest_f32x4, largest_f32x4, 8));
    largest_f32x4 = vec_max(largest_f32x4, vec_sld(largest_f32x4, largest_f32x4, 4));
    nk_shapes_close_pack_f32_serial_(header, count, centroid, moments,
                                     nk_sqrt_f32_powervsx_(vec_extract(largest_f32x4, 0)));
}

/** The next two @c f32 points of the @p left remaining, each axis in f64 lanes, with @p valid_u64x2
 *  over the lanes holding one. Padded lanes read zero. */
NUMKONG_INLINE void nk_shapes_load_points_f32_powervsx_(nk_f32_t const *points, nk_size_t left, nk_vf64x2_t *x_f64x2,
                                                        nk_vf64x2_t *y_f64x2, nk_vf64x2_t *z_f64x2,
                                                        nk_vu64x2_t *valid_u64x2) {
    // Lanes 0 to 3 hold [x0 y0 z0 x1] and 4 to 5 hold [y1 z1]
    nk_vu8x16_t const x_bytes_u8x16 = {0, 1, 2, 3, 12, 13, 14, 15, 0, 1, 2, 3, 12, 13, 14, 15};
    nk_vu8x16_t const y_bytes_u8x16 = {4, 5, 6, 7, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19};
    nk_vu8x16_t const z_bytes_u8x16 = {8, 9, 10, 11, 20, 21, 22, 23, 8, 9, 10, 11, 20, 21, 22, 23};
    nk_vu64x2_t const lanes_u64x2 = {0, 1};
    nk_size_t const points_count = left < 2 ? left : 2, bytes = points_count * 3 * sizeof(nk_f32_t);
    // `lxvl` takes at most 16 bytes, however many the length asks for
    nk_vf32x4_t const front_f32x4 = vec_xl_len((nk_f32_t *)points, bytes);
    nk_vf32x4_t const back_f32x4 = vec_xl_len((nk_f32_t *)points + 4, bytes > 16 ? bytes - 16 : 0);
    *x_f64x2 = vec_doubleh(vec_perm(front_f32x4, back_f32x4, x_bytes_u8x16));
    *y_f64x2 = vec_doubleh(vec_perm(front_f32x4, back_f32x4, y_bytes_u8x16));
    *z_f64x2 = vec_doubleh(vec_perm(front_f32x4, back_f32x4, z_bytes_u8x16));
    *valid_u64x2 = (nk_vu64x2_t)vec_cmplt(lanes_u64x2, vec_splats((nk_u64_t)points_count));
}

/** The moments of a cloud of @c f32 points as @ref nk_shapes_moments_f32_serial_ defines them, two
 *  points per step. */
NUMKONG_INLINE nk_f64_t nk_shapes_moments_f32_powervsx_(nk_f32_t const *points, nk_size_t count, nk_f64_t *centroid,
                                                        nk_f64_t *covariance) {
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    nk_vf64x2_t x_f64x2, y_f64x2, z_f64x2;
    nk_vu64x2_t valid_u64x2;
    nk_vf64x2_t const first_x_f64x2 = vec_splats((nk_f64_t)points[0]), first_y_f64x2 = vec_splats((nk_f64_t)points[1]);
    nk_vf64x2_t const first_z_f64x2 = vec_splats((nk_f64_t)points[2]);
    nk_vf64x2_t sum_x_f64x2 = vec_splats(0.0), sum_y_f64x2 = sum_x_f64x2, sum_z_f64x2 = sum_x_f64x2;
    nk_vu64x2_t coincident_u64x2 = vec_splats(~(nk_u64_t)0);
    for (nk_size_t index = 0; index < count; index += 2) {
        nk_shapes_load_points_f32_powervsx_(points + index * 3, count - index, &x_f64x2, &y_f64x2, &z_f64x2,
                                            &valid_u64x2);
        sum_x_f64x2 = vec_add(sum_x_f64x2, x_f64x2), sum_y_f64x2 = vec_add(sum_y_f64x2, y_f64x2);
        sum_z_f64x2 = vec_add(sum_z_f64x2, z_f64x2);
        nk_vu64x2_t const same_u64x2 = (nk_vu64x2_t)vec_and(
            vec_and(vec_cmpeq(x_f64x2, first_x_f64x2), vec_cmpeq(y_f64x2, first_y_f64x2)),
            vec_cmpeq(z_f64x2, first_z_f64x2));
        coincident_u64x2 = vec_and(coincident_u64x2, vec_orc(same_u64x2, valid_u64x2));
    }
    nk_f64_t const points_count = (nk_f64_t)count;
    centroid[0] = nk_hsum_f64x2_powervsx_(sum_x_f64x2) / points_count;
    centroid[1] = nk_hsum_f64x2_powervsx_(sum_y_f64x2) / points_count;
    centroid[2] = nk_hsum_f64x2_powervsx_(sum_z_f64x2) / points_count;
    nk_vf64x2_t const centroid_x_f64x2 = vec_splats(centroid[0]), centroid_y_f64x2 = vec_splats(centroid[1]);
    nk_vf64x2_t const centroid_z_f64x2 = vec_splats(centroid[2]);
    nk_vf64x2_t moments_f64x2[6];
    for (int entry = 0; entry != 6; ++entry) moments_f64x2[entry] = vec_splats(0.0);
    for (nk_size_t index = 0; index < count; index += 2) {
        nk_shapes_load_points_f32_powervsx_(points + index * 3, count - index, &x_f64x2, &y_f64x2, &z_f64x2,
                                            &valid_u64x2);
        x_f64x2 = vec_sel(x_f64x2, vec_sub(x_f64x2, centroid_x_f64x2), valid_u64x2);
        y_f64x2 = vec_sel(y_f64x2, vec_sub(y_f64x2, centroid_y_f64x2), valid_u64x2);
        z_f64x2 = vec_sel(z_f64x2, vec_sub(z_f64x2, centroid_z_f64x2), valid_u64x2);
        moments_f64x2[0] = vec_madd(x_f64x2, x_f64x2, moments_f64x2[0]);
        moments_f64x2[1] = vec_madd(y_f64x2, x_f64x2, moments_f64x2[1]);
        moments_f64x2[2] = vec_madd(y_f64x2, y_f64x2, moments_f64x2[2]);
        moments_f64x2[3] = vec_madd(z_f64x2, x_f64x2, moments_f64x2[3]);
        moments_f64x2[4] = vec_madd(z_f64x2, y_f64x2, moments_f64x2[4]);
        moments_f64x2[5] = vec_madd(z_f64x2, z_f64x2, moments_f64x2[5]);
    }
    for (int entry = 0; entry != 6; ++entry)
        covariance[entry] = nk_hsum_f64x2_powervsx_(moments_f64x2[entry]) / points_count;
    return vec_all_ne(coincident_u64x2, vec_splats((nk_u64_t)0))
               ? 0
               : nk_sqrt_f64_powervsx_(covariance[0] + covariance[2] + covariance[5]);
}

/** @copydoc nk_shapes_pack_f16_powervsx_ */
NUMKONG_INLINE void nk_shapes_pack_f32_powervsx_(nk_f32_t const *points, nk_size_t count, nk_f64_t const *centroid,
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
    nk_f64_t spreads[6] = {covariance[0], covariance[1], covariance[2], covariance[3], covariance[4], covariance[5]};
    nk_f64_t quaternion[4], basis[9], axes[9];
    int upper_tied, lower_tied;
    nk_jacobi_eigenanalysis_f64_powervsx_(spreads, quaternion);
    nk_shapes_sorted_basis_f64_serial_(spreads, quaternion, 0x1p-16, basis, &upper_tied, &lower_tied);
    if (upper_tied && lower_tied) nk_shapes_pick_axis_f32_serial_(points, count, centroid, basis);
    else if (upper_tied || lower_tied) nk_shapes_turn_plane_f32_serial_(points, count, centroid, basis);
    nk_shapes_frame_f64_serial_(basis, upper_tied, header->frame, axes);
    for (int cell = 0; cell != 9; ++cell) axes[cell] /= scale;
    nk_vf64x2_t const centroid_x_f64x2 = vec_splats(centroid[0]), centroid_y_f64x2 = vec_splats(centroid[1]);
    nk_vf64x2_t const centroid_z_f64x2 = vec_splats(centroid[2]);
    nk_vf64x2_t moments_f64x2[6], largest_f64x2 = vec_splats(0.0);
    for (int entry = 0; entry != 6; ++entry) moments_f64x2[entry] = vec_splats(0.0);
    nk_vf64x2_t x_f64x2, y_f64x2, z_f64x2, stored_f64x2[3];
    nk_vu64x2_t valid_u64x2;
    for (nk_size_t index = 0; index < count; index += 2) {
        nk_shapes_load_points_f32_powervsx_(points + index * 3, count - index, &x_f64x2, &y_f64x2, &z_f64x2,
                                            &valid_u64x2);
        x_f64x2 = vec_sub(x_f64x2, centroid_x_f64x2), y_f64x2 = vec_sub(y_f64x2, centroid_y_f64x2);
        z_f64x2 = vec_sub(z_f64x2, centroid_z_f64x2);
        for (int axis = 0; axis != 3; ++axis) {
            nk_vf64x2_t const unmasked_f64x2 = vec_madd(
                z_f64x2, vec_splats(axes[axis * 3 + 2]),
                vec_madd(y_f64x2, vec_splats(axes[axis * 3 + 1]), vec_mul(x_f64x2, vec_splats(axes[axis * 3]))));
            nk_vf64x2_t const rotated_f64x2 = vec_sel(vec_splats(0.0), unmasked_f64x2, valid_u64x2);
            nk_vf32x4_t const stored_f32x4 = vec_float2(rotated_f64x2, rotated_f64x2);
            vec_xst_len(stored_f32x4, packed_x + axis * axis_stride + index, 8);
            // The spreads describe the stored points, so the sweep measures them after rounding
            stored_f64x2[axis] = vec_doubleh(stored_f32x4);
        }
        x_f64x2 = stored_f64x2[0], y_f64x2 = stored_f64x2[1], z_f64x2 = stored_f64x2[2];
        nk_vf64x2_t const xx_f64x2 = vec_mul(x_f64x2, x_f64x2), yy_f64x2 = vec_mul(y_f64x2, y_f64x2);
        nk_vf64x2_t const zz_f64x2 = vec_mul(z_f64x2, z_f64x2);
        largest_f64x2 = vec_max(largest_f64x2, vec_add(vec_add(xx_f64x2, yy_f64x2), zz_f64x2));
        moments_f64x2[0] = vec_add(moments_f64x2[0], xx_f64x2);
        moments_f64x2[1] = vec_madd(y_f64x2, x_f64x2, moments_f64x2[1]);
        moments_f64x2[2] = vec_add(moments_f64x2[2], yy_f64x2);
        moments_f64x2[3] = vec_madd(z_f64x2, x_f64x2, moments_f64x2[3]);
        moments_f64x2[4] = vec_madd(z_f64x2, y_f64x2, moments_f64x2[4]);
        moments_f64x2[5] = vec_add(moments_f64x2[5], zz_f64x2);
    }
    for (nk_size_t index = (count + 1) & ~(nk_size_t)1; index < axis_stride; ++index)
        for (int axis = 0; axis != 3; ++axis) packed_x[axis * axis_stride + index] = 0;
    nk_f64_t moments[6];
    for (int entry = 0; entry != 6; ++entry)
        moments[entry] = nk_hsum_f64x2_powervsx_(moments_f64x2[entry]) / (nk_f64_t)count;
    nk_jacobi_eigenanalysis_f64_powervsx_(moments, quaternion);
    largest_f64x2 = vec_max(largest_f64x2, vec_mergel(largest_f64x2, largest_f64x2));
    nk_shapes_close_pack_f64_serial_(header, count, centroid, moments,
                                     nk_sqrt_f64_powervsx_(vec_extract(largest_f64x2, 0)));
}

#if NUMKONG_FAMILY_SHAPES
NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f16_powervsx_(nk_f16_t const *points, nk_size_t count, void *packed) {
    if (!nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;
    nk_f32_t centroid[3], covariance[6];
    nk_shapes_moments_f16_powervsx_(points, count, centroid, covariance);
    nk_shapes_pack_f16_powervsx_(points, count, centroid, covariance, 1, packed);
    nk_f32_t const scale = nk_shapes_safe_scale_f16_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f16_powervsx_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f16_powervsx_(nk_f16_t const *points, nk_size_t count,
                                                                         void *packed) {
    if (!nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;
    nk_f32_t centroid[3], covariance[6];
    nk_f32_t const radius = nk_shapes_moments_f16_powervsx_(points, count, centroid, covariance);
    nk_shapes_pack_f16_powervsx_(points, count, centroid, covariance, nk_shapes_normalized_scale_f32_serial_(radius),
                                 packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f32_powervsx_(nk_f32_t const *points, nk_size_t count, void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_shapes_moments_f32_powervsx_(points, count, centroid, covariance);
    nk_shapes_pack_f32_powervsx_(points, count, centroid, covariance, 1, packed);
    nk_f64_t const scale = nk_shapes_safe_scale_f32_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f32_powervsx_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f32_powervsx_(nk_f32_t const *points, nk_size_t count,
                                                                         void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_f64_t const radius = nk_shapes_moments_f32_powervsx_(points, count, centroid, covariance);
    nk_shapes_pack_f32_powervsx_(points, count, centroid, covariance, nk_shapes_normalized_scale_f64_serial_(radius),
                                 packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f64_powervsx_(nk_f64_t const *points, nk_size_t count, void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_shapes_moments_f64_serial_(points, count, centroid, covariance);
    nk_shapes_pack_f64_serial_(points, count, centroid, covariance, 1, packed);
    nk_f64_t const scale = nk_shapes_safe_scale_f64_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f64_serial_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f64_powervsx_(nk_f64_t const *points, nk_size_t count,
                                                                         void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_f64_t const radius = nk_shapes_moments_f64_serial_(points, count, centroid, covariance);
    nk_shapes_pack_f64_serial_(points, count, centroid, covariance, nk_shapes_normalized_scale_f64_serial_(radius),
                               packed);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f64_powervsx(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f64_powervsx(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                    void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                    nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f64_powervsx_(points + (nk_size_t)offsets[cloud] * 3,
                                                    offsets[cloud + 1] - offsets[cloud],
                                                    nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_powervsx(nk_f64_t const *points, nk_u32_t const *offsets,
                                                               nk_size_t clouds, void *packed_host, void *packed_device,
                                                               nk_size_t clouds_begin, nk_size_t clouds_end,
                                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f64_powervsx_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f32_powervsx(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f32_powervsx(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                    void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                    nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f32_powervsx_(points + (nk_size_t)offsets[cloud] * 3,
                                                    offsets[cloud + 1] - offsets[cloud],
                                                    nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_powervsx(nk_f32_t const *points, nk_u32_t const *offsets,
                                                               nk_size_t clouds, void *packed_host, void *packed_device,
                                                               nk_size_t clouds_begin, nk_size_t clouds_end,
                                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f32_powervsx_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f16_powervsx(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f16_powervsx(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                    void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                    nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f16_powervsx_(points + (nk_size_t)offsets[cloud] * 3,
                                                    offsets[cloud + 1] - offsets[cloud],
                                                    nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_powervsx(nk_f16_t const *points, nk_u32_t const *offsets,
                                                               nk_size_t clouds, void *packed_host, void *packed_device,
                                                               nk_size_t clouds_begin, nk_size_t clouds_end,
                                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_open_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f16_powervsx_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f32_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                        void *workspace, nk_size_t workspace_bytes,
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
    nk_status_t const accepted = nk_chamfers_workspace_validate_f16_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes);
    if (accepted != nk_success_k) return accepted;
    nk_f32_t const pair_limit = *limit;
    nk_f32_t chamfers[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_shapes_mutual_f16_t views;
            nk_status_t const status = nk_shapes_mutual_begin_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                                          nk_shapes_pack_serial_(b_packed, column),
                                                                          workspace, workspace_bytes, chamfers, &views);
            if (status != nk_success_k) return status;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            if (views.outer_count) nk_shapes_chamfer_flips_f16_powervsx_(&views, pair_limit, chamfers);
            nk_shapes_best_flip_f32_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                          void const *b_device, nk_f32_t *results,
                                                          nk_size_t results_stride, nk_size_t rows_begin,
                                                          nk_size_t rows_end, nk_f32_t *rotations,
                                                          nk_f32_t const *limit, nk_stream_t stream) {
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
        nk_f32_t *results_row = (nk_f32_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f16_powervsx_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f32_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f32_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                        void *workspace, nk_size_t workspace_bytes,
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
    nk_status_t const accepted = nk_chamfers_workspace_validate_f32_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes);
    if (accepted != nk_success_k) return accepted;
    nk_f64_t const pair_limit = *limit;
    nk_f64_t chamfers[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_shapes_mutual_f32_t views;
            nk_status_t const status = nk_shapes_mutual_begin_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                                          nk_shapes_pack_serial_(b_packed, column),
                                                                          workspace, workspace_bytes, chamfers, &views);
            if (status != nk_success_k) return status;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            if (views.outer_count) nk_shapes_chamfer_flips_f32_powervsx_(&views, pair_limit, chamfers);
            nk_shapes_best_flip_f64_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                          void const *b_device, nk_f64_t *results,
                                                          nk_size_t results_stride, nk_size_t rows_begin,
                                                          nk_size_t rows_end, nk_f32_t *rotations,
                                                          nk_f64_t const *limit, nk_stream_t stream) {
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
        nk_f64_t *results_row = (nk_f64_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f32_powervsx_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f64_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_powervsx(void const *a_host, void const *a_device,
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
        nk_f32_t *results_row = (nk_f32_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f16_serial_t pair;
            if (nk_shapes_pair_open_f16_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f32_serial_(nk_shapes_wasserstein_procrustes_f16_powervsx_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F32_INF;
            if (rotation) nk_shapes_pair_rotation_f16_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_powervsx(void const *a_host, void const *a_device,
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
        nk_f32_t *results_row = (nk_f32_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f16_serial_t pair;
            if (nk_shapes_pair_open_f16_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views)) {
                nk_f32_t const loss = nk_shapes_gromov_wasserstein_f16_powervsx_(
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

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_powervsx(void const *a_host, void const *a_device,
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
        nk_f64_t *results_row = (nk_f64_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f64_serial_t pair;
            if (nk_shapes_pair_open_f32_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f64_serial_(nk_shapes_wasserstein_procrustes_f32_powervsx_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_powervsx(void const *a_host, void const *a_device,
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
        nk_f64_t *results_row = (nk_f64_t *)((char *)results + row * results_stride);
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
                nk_f64_t const loss = nk_shapes_gromov_wasserstein_f32_powervsx_(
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
#endif // NUMKONG_FAMILY_SHAPES

/** Σ‖xᵢ′‖² of a pack of @c f16 points, 4 points per step through the zero padding. */
NUMKONG_INLINE nk_f32_t nk_rmsds_norm_f16_powervsx_(void const *packed) {
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)packed)->points;
    nk_size_t axis_stride;
    nk_f16_t const *axes = nk_shapes_packed_axes_f16_serial_(packed, &axis_stride);
    nk_vf32x4_t norm_f32x4 = vec_splats(0.0f);
    for (int axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0; index < count; index += 4) {
            nk_vf32x4_t const values_f32x4 = nk_load_f16x4_as_f32_powervsx_(axes + axis * axis_stride + index);
            norm_f32x4 = vec_madd(values_f32x4, values_f32x4, norm_f32x4);
        }
    return nk_hsum_f32x4_powervsx_(norm_f32x4);
}

/** Superposed RMSD of one pair of @c f16 packs with Ga and Gb in @p row_norm and @p column_norm ,
 *  M in @c f32, both frames on the larger unit. */
NUMKONG_INLINE nk_f32_t nk_rmsds_pair_f16_powervsx_(void const *row_packed, void const *column_packed,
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
    nk_vf32x4_t sums_f32x4[9], a_f32x4[3], b_f32x4[3];
    for (int cell = 0; cell != 9; ++cell) sums_f32x4[cell] = vec_splats(0.0f);
    for (nk_size_t index = 0; index < count; index += 4) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f32x4[axis] = nk_load_f16x4_as_f32_powervsx_(a_axes + axis * axis_stride + index);
            b_f32x4[axis] = nk_load_f16x4_as_f32_powervsx_(b_axes + axis * axis_stride + index);
        }
        for (int row = 0; row != 3; ++row)
            for (int column = 0; column != 3; ++column)
                sums_f32x4[row * 3 + column] = vec_madd(a_f32x4[row], b_f32x4[column], sums_f32x4[row * 3 + column]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f32_t cross_covariance[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_hsum_f32x4_powervsx_(sums_f32x4[cell]) * (factors[0] * factors[1]);
    nk_f32_t const norms_squared = row_norm * factors[0] * factors[0] + column_norm * factors[1] * factors[1];
    nk_f32_t const residual = nk_rmsds_folded_f32_serial_(cross_covariance, norms_squared);
    return unit * nk_sqrt_f32_powervsx_(residual / (nk_f32_t)count);
}

/** Superposed RMSD of one pair of @c f32 packs: H in @c f64, then the residuals in plain @c f64,
 *  2 points per step through the zero padding. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f32_powervsx_(void const *row_packed, void const *column_packed) {
    nk_f64_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f64_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (!count) return 0;
    nk_size_t axis_stride;
    nk_f32_t *a_axes = (nk_f32_t *)nk_shapes_packed_axes_f32_serial_(row_packed, &axis_stride);
    nk_f32_t *b_axes = (nk_f32_t *)nk_shapes_packed_axes_f32_serial_(column_packed, &axis_stride);
    nk_vf64x2_t sums_f64x2[9], a_f64x2[3], b_f64x2[3];
    for (int cell = 0; cell != 9; ++cell) sums_f64x2[cell] = vec_splats(0.0);
    for (nk_size_t index = 0; index < count; index += 2) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f64x2[axis] = vec_doubleh(vec_xl_len(a_axes + axis * axis_stride + index, 8));
            b_f64x2[axis] = vec_doubleh(vec_xl_len(b_axes + axis * axis_stride + index, 8));
        }
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                sums_f64x2[column * 3 + row] = vec_madd(b_f64x2[column], a_f64x2[row], sums_f64x2[column * 3 + row]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f64_t cross_covariance[9], rotation[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_hsum_f64x2_powervsx_(sums_f64x2[cell]) * (factors[0] * factors[1]);
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    // The residuals start from the frame on the unit, R or Rᵀ times the other frame's factor
    int const transposed = factors[0] != 1;
    nk_f32_t *base_axes = transposed ? b_axes : a_axes, *other_axes = transposed ? a_axes : b_axes;
    nk_f64_t const other_factor = factors[!transposed];
    nk_vf64x2_t rotation_f64x2[9];
    for (int cell = 0; cell != 9; ++cell) {
        nk_f64_t const entry = transposed ? rotation[cell % 3 * 3 + cell / 3] : rotation[cell];
        rotation_f64x2[cell] = vec_splats(entry * other_factor);
    }
    nk_vf64x2_t sum_f64x2 = vec_splats(0.0);
    for (nk_size_t index = 0; index < count; index += 2) {
        for (int axis = 0; axis != 3; ++axis)
            b_f64x2[axis] = vec_doubleh(vec_xl_len(other_axes + axis * axis_stride + index, 8));
        for (int axis = 0; axis != 3; ++axis) {
            nk_vf64x2_t residual_f64x2 = vec_doubleh(vec_xl_len(base_axes + axis * axis_stride + index, 8));
            for (int column = 0; column != 3; ++column)
                residual_f64x2 = vec_nmsub(rotation_f64x2[axis * 3 + column], b_f64x2[column], residual_f64x2);
            sum_f64x2 = vec_madd(residual_f64x2, residual_f64x2, sum_f64x2);
        }
    }
    return unit * nk_sqrt_f64_powervsx_(nk_hsum_f64x2_powervsx_(sum_f64x2) / (nk_f64_t)count);
}

/** Superposed RMSD of one pair of @c f64 packs, like the @c f32 pair with H and the residuals
 *  compensated, 2 points per step through the zero padding. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f64_powervsx_(void const *row_packed, void const *column_packed) {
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
    nk_vf64x2_t sums_f64x2[9], compensations_f64x2[9], a_f64x2[3], b_f64x2[3];
    for (int cell = 0; cell != 9; ++cell)
        sums_f64x2[cell] = vec_splats(0.0), compensations_f64x2[cell] = vec_splats(0.0);
    for (nk_size_t index = 0; index < count; index += 2) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f64x2[axis] = vec_xl(0, a_axes + axis * axis_stride + index);
            b_f64x2[axis] = vec_xl(0, b_axes + axis * axis_stride + index);
        }
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                nk_dot2_f64x2_powervsx_(&sums_f64x2[column * 3 + row], &compensations_f64x2[column * 3 + row],
                                        b_f64x2[column], a_f64x2[row]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f64_t cross_covariance[9], rotation[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_dot_stable_sum_f64x2_powervsx_(sums_f64x2[cell], compensations_f64x2[cell]) *
                                 (factors[0] * factors[1]);
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    // The residuals start from the frame on the unit, R or Rᵀ times the other frame's factor
    int const transposed = factors[0] != 1;
    nk_f64_t const *base_axes = transposed ? b_axes : a_axes, *other_axes = transposed ? a_axes : b_axes;
    nk_f64_t const other_factor = factors[!transposed];
    nk_vf64x2_t rotation_f64x2[9];
    for (int cell = 0; cell != 9; ++cell) {
        nk_f64_t const entry = transposed ? rotation[cell % 3 * 3 + cell / 3] : rotation[cell];
        rotation_f64x2[cell] = vec_splats(entry * other_factor);
    }
    nk_vf64x2_t sum_f64x2 = vec_splats(0.0), compensation_f64x2 = vec_splats(0.0);
    for (nk_size_t index = 0; index < count; index += 2) {
        for (int axis = 0; axis != 3; ++axis) b_f64x2[axis] = vec_xl(0, other_axes + axis * axis_stride + index);
        for (int axis = 0; axis != 3; ++axis) {
            nk_vf64x2_t residual_f64x2 = vec_xl(0, base_axes + axis * axis_stride + index);
            for (int column = 0; column != 3; ++column)
                residual_f64x2 = vec_nmsub(rotation_f64x2[axis * 3 + column], b_f64x2[column], residual_f64x2);
            nk_dot2_f64x2_powervsx_(&sum_f64x2, &compensation_f64x2, residual_f64x2, residual_f64x2);
        }
    }
    return unit *
           nk_sqrt_f64_powervsx_(nk_dot_stable_sum_f64x2_powervsx_(sum_f64x2, compensation_f64x2) / (nk_f64_t)count);
}

#if NUMKONG_FAMILY_SHAPES
NUMKONG_API nk_status_t nk_rmsds_packed_f64_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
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
        nk_f64_t *results_row = (nk_f64_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column)
            results_row[column] = nk_rmsds_pair_f64_powervsx_(nk_shapes_pack_serial_(a_packed, row),
                                                              nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f32_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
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
        nk_f64_t *results_row = (nk_f64_t *)((char *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column)
            results_row[column] = nk_rmsds_pair_f32_powervsx_(nk_shapes_pack_serial_(a_packed, row),
                                                              nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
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
            row_norms[row - row_begin] = nk_rmsds_norm_f16_powervsx_(nk_shapes_pack_serial_(a_packed, row));
        for (nk_size_t column_begin = 0; column_begin < columns; column_begin += nk_rmsds_tile_frames_k) {
            nk_size_t const column_end = column_begin + nk_rmsds_tile_frames_k < columns
                                             ? column_begin + nk_rmsds_tile_frames_k
                                             : columns;
            for (nk_size_t column = column_begin; column != column_end; ++column)
                column_norms[column - column_begin] = nk_rmsds_norm_f16_powervsx_(
                    nk_shapes_pack_serial_(b_packed, column));
            nk_size_t const tile_columns = column_end - column_begin;
            for (nk_size_t cell = 0; cell != (row_end - row_begin) * tile_columns; ++cell) {
                nk_size_t const row = row_begin + cell / tile_columns, column = column_begin + cell % tile_columns;
                nk_f32_t *results_row = (nk_f32_t *)((nk_byte_t *)results + row * results_stride);
                results_row[column] = nk_rmsds_pair_f16_powervsx_(
                    nk_shapes_pack_serial_(a_packed, row), nk_shapes_pack_serial_(b_packed, column),
                    row_norms[row - row_begin], column_norms[column - column_begin]);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_powervsx(nk_size_t row_points, nk_size_t column_points,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_f16_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_powervsx(nk_size_t row_points, nk_size_t column_points,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_f32_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_powervsx(nk_size_t row_points,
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

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_powervsx(nk_size_t row_points,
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

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_powervsx(nk_size_t row_points,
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

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_powervsx(nk_size_t row_points,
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
#endif // NUMKONG_FAMILY_SHAPES

/** Loads the first @p count of 4 values through a zeroed copy, so the tail stays in lanes. */
NUMKONG_INLINE __vector float nk_warpingprocrustes_load_f32x4_powervsx_(nk_f32_t const *source, nk_size_t count) {
    nk_f32_t padded[4] = {0, 0, 0, 0};
    nk_f32_t const *values = source;
    if (count < 4) {
        for (nk_size_t lane = 0; lane != count; ++lane) padded[lane] = source[lane];
        values = padded;
    }
    return vec_xl(0, values);
}

/** Stores the first @p count of 4 lanes. */
NUMKONG_INLINE void nk_warpingprocrustes_store_f32x4_powervsx_(nk_f32_t *target, nk_size_t count,
                                                               __vector float vector_f32x4) {
    nk_f32_t padded[4];
    nk_f32_t *values = count < 4 ? padded : target;
    vec_xst(vector_f32x4, 0, values);
    if (count < 4)
        for (nk_size_t lane = 0; lane != count; ++lane) target[lane] = padded[lane];
}

/** @copydoc nk_warpingprocrustes_stage_f32_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_stage_f32_powervsx_(nk_warpingprocrustes_row_f32_t const *row) {
    __vector float const x_f32x4 = vec_splats(row->x), y_f32x4 = vec_splats(row->y), z_f32x4 = vec_splats(row->z);
    for (nk_size_t column = 0; column < row->columns; column += 4) {
        nk_size_t const count = row->columns - column < 4 ? row->columns - column : 4;
        __vector float const diagonal_f32x4 = nk_warpingprocrustes_load_f32x4_powervsx_(row->previous + column, count),
                             up_f32x4 = nk_warpingprocrustes_load_f32x4_powervsx_(row->previous + column + 1, count);
        __vector __bool int const takes_diagonal_b32x4 = vec_cmple(diagonal_f32x4, up_f32x4);
        __vector float const delta_x_f32x4 = vec_sub(
                                 x_f32x4, nk_warpingprocrustes_load_f32x4_powervsx_(row->moved_x + column, count)),
                             delta_y_f32x4 = vec_sub(
                                 y_f32x4, nk_warpingprocrustes_load_f32x4_powervsx_(row->moved_y + column, count));
        __vector float const delta_z_f32x4 = vec_sub(
            z_f32x4, nk_warpingprocrustes_load_f32x4_powervsx_(row->moved_z + column, count));
        nk_warpingprocrustes_store_f32x4_powervsx_(row->staged + column, count,
                                                   vec_sel(up_f32x4, diagonal_f32x4, takes_diagonal_b32x4));
        nk_warpingprocrustes_store_f32x4_powervsx_(
            row->costs + column, count,
            vec_add(vec_add(vec_mul(delta_x_f32x4, delta_x_f32x4), vec_mul(delta_y_f32x4, delta_y_f32x4)),
                    vec_mul(delta_z_f32x4, delta_z_f32x4)));
        unsigned const diagonal_bits = (unsigned)(vec_extract(takes_diagonal_b32x4, 0) & 1) |
                                       (unsigned)(vec_extract(takes_diagonal_b32x4, 1) & 2) |
                                       (unsigned)(vec_extract(takes_diagonal_b32x4, 2) & 4) |
                                       (unsigned)(vec_extract(takes_diagonal_b32x4, 3) & 8);
        for (nk_size_t lane = 0; lane != count; ++lane)
            row->steps[column + lane] = (diagonal_bits >> lane) & 1 ? nk_alignments_diagonal_k : nk_alignments_up_k;
    }
}

/** @copydoc nk_warpingprocrustes_search_f64_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_search_f64_powervsx_(nk_warpingprocrustes_views_f64_serial_t const *views,
                                                              nk_warpingprocrustes_pair_f64_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_alignments_grid_f64_serial_t grid;
        nk_warpingprocrustes_round_open_f64_serial_(views, pair, round, &grid);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_costs_f64_serial_(views, pair, &grid, row);
            nk_warping_row_open_f64_serial_(&grid, row, 0, pair->columns);
            nk_warping_stage_f64_powervsx_(&grid, row, 0, pair->columns);
            nk_warping_sweep_f64_serial_(&grid, row, 0, pair->columns);
        }
        nk_warpingprocrustes_round_close_f64_serial_(views, pair, &grid);
    }
}

/** @copydoc nk_warpingprocrustes_search_f32_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_search_f32_powervsx_(nk_warpingprocrustes_views_f32_serial_t *views,
                                                              nk_warpingprocrustes_pair_f32_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_warpingprocrustes_round_open_f32_serial_(views, pair, round);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_row_f32_t const staging = nk_warpingprocrustes_row_f32_serial_(views, row);
            nk_warpingprocrustes_stage_f32_powervsx_(&staging);
            nk_warping_sweep_f32_serial_(&views->grid, row);
        }
        nk_warpingprocrustes_round_close_f32_serial_(views, pair);
    }
}

#if NUMKONG_FAMILY_SHAPES
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_powervsx(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_powervsx(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_powervsx(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f32_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_powervsx(void const *a_host, void const *a_device,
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
        nk_f64_t *results_row = (nk_f64_t *)((nk_byte_t *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f64_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f64_powervsx_(&views, &pair);
            nk_warpingprocrustes_pair_close_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_powervsx(void const *a_host, void const *a_device,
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
        nk_f64_t *results_row = (nk_f64_t *)((nk_byte_t *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f64_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f64_powervsx_(&views, &pair);
            nk_warpingprocrustes_pair_close_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_powervsx(void const *a_host, void const *a_device,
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
        nk_f32_t *results_row = (nk_f32_t *)((nk_byte_t *)results + row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f32_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f32_powervsx_(&views, &pair);
            nk_warpingprocrustes_pair_close_f32_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SHAPES

#endif // NUMKONG_TARGET_POWERVSX

#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERVSX_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_SHAPES_POWERVSX_H
