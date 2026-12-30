/**
 *  @file include/numkong/shapes/rvv.h
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief Many-to-many shape distances between 3D point clouds for RISC-V Vector, RVV.
 *
 *  @sa c/numkong/shapes.h
 *
 *  Chamfer and Hausdorff broadcast one outer point and sweep the inner cloud a register at a time,
 *  keeping the running minima of all 8 flips in a tuple of 8 registers at LMUL 1. A step's minima,
 *  squares and reverse minima take 16 register groups, which spill at LMUL 2 and leave half of the
 *  register file free at LMUL 1. Lanes past the last point stay infinite, so they never win a
 *  minimum, and the reverse minima take only the part that holds points.
 *
 *  - Chamfer scores both directions in that one sweep. It widens the inner cloud once per pair into
 *    the 3 workspace axes past the reverse minima, so a step neither converts nor changes the
 *    vector type
 *  - Hausdorff has no workspace, so each load widens into a register pair, @c f16 by bit
 *    manipulation since the base V extension has no @c f16 arithmetic or conversions, and it runs
 *    each direction until every flip passes the limit, reading only the points that decide a pair
 *
 *  Packing splits points with segment loads and measures what it stores in the same sweep.
 *
 *  The transport kinds run the serial simplex around tile pricing a register group of arcs at a
 *  time. The scalar cost behind the tree's potentials runs the pricing lanes at a vector length of
 *  1, so tree arcs keep a zero reduced cost.
 *  Equal clouds run the serial shortest paths around row relaxing in the same lanes, and a
 *  Gromov-Wasserstein step sums Dx × W in register tiles.
 *
 *  RMSD steps by exact vector lengths, so at any VLEN it reads no padding, and it names each sum,
 *  as register groups cannot form arrays. The SVD stays scalar.
 *
 *  @section shapes_rvv_instructions Key RVV Shape Instructions
 *
 *  @verbatim
 *  Intrinsic                               Purpose
 *  __riscv_vfwcvt_f_f_v_f64m2              Widens f32 coordinates to f64
 *  __riscv_vlseg3e32_v_f32m1x3             Splits interleaved points into axes for packing
 *  __riscv_vfrsub_vf_f32m1                 Outer coordinate minus inner ones
 *  __riscv_vfmin_vv_f32m1                  Running minimum of one flip
 *  __riscv_vfredmin_vs_f32m1_f32m1         Folds one flip's minima onto a scalar
 *  __riscv_vfsqrt_v_f64m4                  Distances of all 8 flips at once
 *  __riscv_vmfeq_vf_f64m2_b32              Finds the entering arc's lane in a priced block
 *  __riscv_vfirst_m_b32                    First lane reaching the block's least reduced cost
 *  __riscv_vfmacc_vv_f32m1                 Arc costs of f16 clouds in fused multiply-adds
 *  @endverbatim
 */
#ifndef NUMKONG_SHAPES_RVV_H
#define NUMKONG_SHAPES_RVV_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVV_

#include "numkong/types.h"          // `nk_u16_t`
#include "numkong/cast/rvv.h"       // `nk_f16m1_to_f32m2_rvv_`
#include "numkong/scalar/rvv.h"     // `nk_sqrt_f32_rvv_`, `nk_rsqrt_f32_rvv_`
#include "numkong/shapes/serial.h"  // `nk_shapes_simplex_next_tile_f16_serial_`, `nk_shapes_workspace_f64_serial_t`
#include "numkong/alignments/rvv.h" // `nk_warping_stage_f64_rvv_`
#include "numkong/dot/rvv.h"        // `nk_dot2_f64m1_rvv_`, `nk_dot_stable_sum_f64m1_rvv_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#pragma STDC FP_CONTRACT OFF // float_control is ignored on WebAssembly, LoongArch and GPUs
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off) // MSVC keeps no stack for it, and off is its /fp:precise default
#endif

/** The parts of the 8 flips' squared distances from one outer point to @p vector_length inner
 *  points: flip f adds part f & 3, its planar sum, to part 4 + (f >> 2), its z square. */
NUMKONG_INLINE vfloat32m1x6_t nk_shapes_flip_parts_f32m1_rvv_(nk_f32_t outer_x, nk_f32_t outer_y, nk_f32_t outer_z,
                                                              vfloat32m1_t inner_x_f32m1, vfloat32m1_t inner_y_f32m1,
                                                              vfloat32m1_t inner_z_f32m1, nk_size_t vector_length) {
    // A flip negates an inner axis, turning its difference into a sum
    vfloat32m1_t const minus_x_f32m1 = __riscv_vfrsub_vf_f32m1(inner_x_f32m1, outer_x, vector_length);
    vfloat32m1_t const plus_x_f32m1 = __riscv_vfadd_vf_f32m1(inner_x_f32m1, outer_x, vector_length);
    vfloat32m1_t const minus_y_f32m1 = __riscv_vfrsub_vf_f32m1(inner_y_f32m1, outer_y, vector_length);
    vfloat32m1_t const plus_y_f32m1 = __riscv_vfadd_vf_f32m1(inner_y_f32m1, outer_y, vector_length);
    vfloat32m1_t const minus_z_f32m1 = __riscv_vfrsub_vf_f32m1(inner_z_f32m1, outer_z, vector_length);
    vfloat32m1_t const plus_z_f32m1 = __riscv_vfadd_vf_f32m1(inner_z_f32m1, outer_z, vector_length);
    vfloat32m1_t const minus_xx_f32m1 = __riscv_vfmul_vv_f32m1(minus_x_f32m1, minus_x_f32m1, vector_length);
    vfloat32m1_t const plus_xx_f32m1 = __riscv_vfmul_vv_f32m1(plus_x_f32m1, plus_x_f32m1, vector_length);
    vfloat32m1_t const minus_yy_f32m1 = __riscv_vfmul_vv_f32m1(minus_y_f32m1, minus_y_f32m1, vector_length);
    vfloat32m1_t const plus_yy_f32m1 = __riscv_vfmul_vv_f32m1(plus_y_f32m1, plus_y_f32m1, vector_length);
    return __riscv_vcreate_v_f32m1x6(__riscv_vfadd_vv_f32m1(minus_xx_f32m1, minus_yy_f32m1, vector_length),
                                     __riscv_vfadd_vv_f32m1(plus_xx_f32m1, minus_yy_f32m1, vector_length),
                                     __riscv_vfadd_vv_f32m1(minus_xx_f32m1, plus_yy_f32m1, vector_length),
                                     __riscv_vfadd_vv_f32m1(plus_xx_f32m1, plus_yy_f32m1, vector_length),
                                     __riscv_vfmul_vv_f32m1(minus_z_f32m1, minus_z_f32m1, vector_length),
                                     __riscv_vfmul_vv_f32m1(plus_z_f32m1, plus_z_f32m1, vector_length));
}

/** Lowers the running minima of the 8 flips by one outer point's squared distances to a register
 *  of inner points. */
NUMKONG_INLINE vfloat32m1x8_t nk_shapes_lower_nearest_f32m1_rvv_(vfloat32m1x8_t nearest_f32m1x8, nk_f32_t outer_x,
                                                                 nk_f32_t outer_y, nk_f32_t outer_z,
                                                                 vfloat32m1_t inner_x_f32m1, vfloat32m1_t inner_y_f32m1,
                                                                 vfloat32m1_t inner_z_f32m1, nk_size_t vector_length) {
    vfloat32m1x6_t const parts_f32m1x6 = nk_shapes_flip_parts_f32m1_rvv_(outer_x, outer_y, outer_z, inner_x_f32m1,
                                                                         inner_y_f32m1, inner_z_f32m1, vector_length);
    vfloat32m1_t const planar_0_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 0);
    vfloat32m1_t const planar_1_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 1);
    vfloat32m1_t const planar_2_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 2);
    vfloat32m1_t const planar_3_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 3);
    vfloat32m1_t const minus_zz_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 4);
    vfloat32m1_t const plus_zz_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 5);
    return __riscv_vcreate_v_f32m1x8(
        __riscv_vfmin_vv_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 0),
                               __riscv_vfadd_vv_f32m1(planar_0_f32m1, minus_zz_f32m1, vector_length), vector_length),
        __riscv_vfmin_vv_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 1),
                               __riscv_vfadd_vv_f32m1(planar_1_f32m1, minus_zz_f32m1, vector_length), vector_length),
        __riscv_vfmin_vv_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 2),
                               __riscv_vfadd_vv_f32m1(planar_2_f32m1, minus_zz_f32m1, vector_length), vector_length),
        __riscv_vfmin_vv_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 3),
                               __riscv_vfadd_vv_f32m1(planar_3_f32m1, minus_zz_f32m1, vector_length), vector_length),
        __riscv_vfmin_vv_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 4),
                               __riscv_vfadd_vv_f32m1(planar_0_f32m1, plus_zz_f32m1, vector_length), vector_length),
        __riscv_vfmin_vv_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 5),
                               __riscv_vfadd_vv_f32m1(planar_1_f32m1, plus_zz_f32m1, vector_length), vector_length),
        __riscv_vfmin_vv_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 6),
                               __riscv_vfadd_vv_f32m1(planar_2_f32m1, plus_zz_f32m1, vector_length), vector_length),
        __riscv_vfmin_vv_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 7),
                               __riscv_vfadd_vv_f32m1(planar_3_f32m1, plus_zz_f32m1, vector_length), vector_length));
}

/** Lowers one flip's running minima by its @p squares_f32m1 , and the first @p reverse_length of
 *  them into the inner points' @p reverse minima, which a last group fills only part of. */
NUMKONG_INLINE vfloat32m1_t nk_shapes_lower_flip_f32m1_rvv_(vfloat32m1_t nearest_f32m1, vfloat32m1_t squares_f32m1,
                                                            nk_f32_t *reverse, nk_size_t vector_length,
                                                            nk_size_t reverse_length) {
    vfloat32m1_t const reverse_f32m1 = __riscv_vle32_v_f32m1(reverse, reverse_length);
    __riscv_vse32_v_f32m1(reverse, __riscv_vfmin_vv_f32m1(reverse_f32m1, squares_f32m1, reverse_length),
                          reverse_length);
    return __riscv_vfmin_vv_f32m1(nearest_f32m1, squares_f32m1, vector_length);
}

/** Lowers the 8 flips' nearest squares as @ref nk_shapes_lower_nearest_f32m1_rvv_ does, and the
 *  same squares into the inner points' @p reverse_minima , 8 axes @p reverse_stride apart. */
NUMKONG_INLINE vfloat32m1x8_t nk_shapes_lower_mutual_f32m1_rvv_(vfloat32m1x8_t nearest_f32m1x8, nk_f32_t outer_x,
                                                                nk_f32_t outer_y, nk_f32_t outer_z,
                                                                vfloat32m1_t inner_x_f32m1, vfloat32m1_t inner_y_f32m1,
                                                                vfloat32m1_t inner_z_f32m1, nk_f32_t *reverse_minima,
                                                                nk_size_t reverse_stride, nk_size_t vector_length,
                                                                nk_size_t reverse_length) {
    vfloat32m1x6_t const parts_f32m1x6 = nk_shapes_flip_parts_f32m1_rvv_(outer_x, outer_y, outer_z, inner_x_f32m1,
                                                                         inner_y_f32m1, inner_z_f32m1, vector_length);
    vfloat32m1_t const planar_0_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 0);
    vfloat32m1_t const planar_1_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 1);
    vfloat32m1_t const planar_2_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 2);
    vfloat32m1_t const planar_3_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 3);
    vfloat32m1_t const minus_zz_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 4);
    vfloat32m1_t const plus_zz_f32m1 = __riscv_vget_v_f32m1x6_f32m1(parts_f32m1x6, 5);
    return __riscv_vcreate_v_f32m1x8(
        nk_shapes_lower_flip_f32m1_rvv_(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 0),
                                        __riscv_vfadd_vv_f32m1(planar_0_f32m1, minus_zz_f32m1, vector_length),
                                        reverse_minima, vector_length, reverse_length),
        nk_shapes_lower_flip_f32m1_rvv_(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 1),
                                        __riscv_vfadd_vv_f32m1(planar_1_f32m1, minus_zz_f32m1, vector_length),
                                        reverse_minima + reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f32m1_rvv_(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 2),
                                        __riscv_vfadd_vv_f32m1(planar_2_f32m1, minus_zz_f32m1, vector_length),
                                        reverse_minima + 2 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f32m1_rvv_(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 3),
                                        __riscv_vfadd_vv_f32m1(planar_3_f32m1, minus_zz_f32m1, vector_length),
                                        reverse_minima + 3 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f32m1_rvv_(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 4),
                                        __riscv_vfadd_vv_f32m1(planar_0_f32m1, plus_zz_f32m1, vector_length),
                                        reverse_minima + 4 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f32m1_rvv_(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 5),
                                        __riscv_vfadd_vv_f32m1(planar_1_f32m1, plus_zz_f32m1, vector_length),
                                        reverse_minima + 5 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f32m1_rvv_(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 6),
                                        __riscv_vfadd_vv_f32m1(planar_2_f32m1, plus_zz_f32m1, vector_length),
                                        reverse_minima + 6 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f32m1_rvv_(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 7),
                                        __riscv_vfadd_vv_f32m1(planar_3_f32m1, plus_zz_f32m1, vector_length),
                                        reverse_minima + 7 * reverse_stride, vector_length, reverse_length));
}

/** The least of every flip's nearest squares over its lanes, a flip per lane, reduced to scalars as
 *  RVV reductions write only one lane. */
NUMKONG_INLINE vfloat32m2_t nk_shapes_least_flips_f32m1_rvv_(vfloat32m1x8_t nearest_f32m1x8,
                                                             vfloat32m1_t infinity_f32m1, nk_size_t full_length) {
    nk_f32_t least[8];
    least[0] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 0), infinity_f32m1, full_length));
    least[1] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 1), infinity_f32m1, full_length));
    least[2] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 2), infinity_f32m1, full_length));
    least[3] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 3), infinity_f32m1, full_length));
    least[4] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 4), infinity_f32m1, full_length));
    least[5] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 5), infinity_f32m1, full_length));
    least[6] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 6), infinity_f32m1, full_length));
    least[7] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(__riscv_vget_v_f32m1x8_f32m1(nearest_f32m1x8, 7), infinity_f32m1, full_length));
    // Every RVV register holds at least 128 bits, so a pair of them holds all 8 flips
    return __riscv_vle32_v_f32m2(least, 8);
}

/** One @c f16 outer point in f32 times @p outer_factor , as the 3 lanes of a strided load across
 *  the axes. */
NUMKONG_INLINE void nk_shapes_outer_point_f16_rvv_(nk_f16_t const *outer_axes, nk_size_t outer_stride,
                                                   nk_size_t outer_index, nk_f32_t outer_factor,
                                                   nk_f32_t *outer_point) {
    vuint16m1_t const bits_u16m1 = __riscv_vlse16_v_u16m1((nk_u16_t const *)outer_axes + outer_index,
                                                          outer_stride * sizeof(nk_u16_t), 3);
    __riscv_vse32_v_f32m2(outer_point, __riscv_vfmul_vf_f32m2(nk_f16m1_to_f32m2_rvv_(bits_u16m1, 3), outer_factor, 3),
                          3);
}

/** A register pair of @c f16 coordinates widened to f32. */
NUMKONG_INLINE vfloat32m2_t nk_shapes_load_axis_f16_rvv_(nk_u16_t const *bits, nk_size_t vector_length) {
    return nk_f16m1_to_f32m2_rvv_(__riscv_vle16_v_u16m1(bits, vector_length), vector_length);
}

/** One outer point's sweep of @c f16 inner points, each load widened to a register pair times
 *  @p inner_factor that runs one register after the other. Lanes past the last point stay infinite,
 *  so they never win. */
NUMKONG_INLINE vfloat32m1x8_t nk_shapes_sweep_nearest_f16_rvv_(nk_f32_t const *outer_point, nk_f16_t const *inner_axes,
                                                               nk_size_t inner_stride, nk_size_t inner_count,
                                                               nk_f32_t inner_factor, vfloat32m1_t infinity_f32m1,
                                                               nk_size_t full_length) {
    nk_u16_t const *inner_x = (nk_u16_t const *)inner_axes, *inner_y = inner_x + inner_stride;
    nk_u16_t const *inner_z = inner_y + inner_stride;
    nk_size_t const pair_length = 2 * full_length, pairs_end = inner_count & ~(pair_length - 1);
    nk_f32_t const outer_x = outer_point[0], outer_y = outer_point[1], outer_z = outer_point[2];
    vfloat32m1x8_t nearest_f32m1x8 = __riscv_vcreate_v_f32m1x8(infinity_f32m1, infinity_f32m1, infinity_f32m1,
                                                               infinity_f32m1, infinity_f32m1, infinity_f32m1,
                                                               infinity_f32m1, infinity_f32m1);
    for (nk_size_t inner_index = 0; inner_index != pairs_end; inner_index += pair_length) {
        vfloat32m2_t const pair_x_f32m2 = __riscv_vfmul_vf_f32m2(
            nk_shapes_load_axis_f16_rvv_(inner_x + inner_index, pair_length), inner_factor, pair_length);
        vfloat32m2_t const pair_y_f32m2 = __riscv_vfmul_vf_f32m2(
            nk_shapes_load_axis_f16_rvv_(inner_y + inner_index, pair_length), inner_factor, pair_length);
        vfloat32m2_t const pair_z_f32m2 = __riscv_vfmul_vf_f32m2(
            nk_shapes_load_axis_f16_rvv_(inner_z + inner_index, pair_length), inner_factor, pair_length);
        nearest_f32m1x8 = nk_shapes_lower_nearest_f32m1_rvv_(
            nearest_f32m1x8, outer_x, outer_y, outer_z, __riscv_vget_v_f32m2_f32m1(pair_x_f32m2, 0),
            __riscv_vget_v_f32m2_f32m1(pair_y_f32m2, 0), __riscv_vget_v_f32m2_f32m1(pair_z_f32m2, 0), full_length);
        nearest_f32m1x8 = nk_shapes_lower_nearest_f32m1_rvv_(
            nearest_f32m1x8, outer_x, outer_y, outer_z, __riscv_vget_v_f32m2_f32m1(pair_x_f32m2, 1),
            __riscv_vget_v_f32m2_f32m1(pair_y_f32m2, 1), __riscv_vget_v_f32m2_f32m1(pair_z_f32m2, 1), full_length);
    }
    if (pairs_end != inner_count) {
        nk_size_t const left = inner_count - pairs_end;
        vfloat32m2_t const infinity_f32m2 = __riscv_vcreate_v_f32m1_f32m2(infinity_f32m1, infinity_f32m1);
        vfloat32m2_t const pair_x_f32m2 = __riscv_vmv_v_v_f32m2_tu(
            infinity_f32m2,
            __riscv_vfmul_vf_f32m2(nk_shapes_load_axis_f16_rvv_(inner_x + pairs_end, left), inner_factor, left), left);
        vfloat32m2_t const pair_y_f32m2 = __riscv_vmv_v_v_f32m2_tu(
            infinity_f32m2,
            __riscv_vfmul_vf_f32m2(nk_shapes_load_axis_f16_rvv_(inner_y + pairs_end, left), inner_factor, left), left);
        vfloat32m2_t const pair_z_f32m2 = __riscv_vmv_v_v_f32m2_tu(
            infinity_f32m2,
            __riscv_vfmul_vf_f32m2(nk_shapes_load_axis_f16_rvv_(inner_z + pairs_end, left), inner_factor, left), left);
        nearest_f32m1x8 = nk_shapes_lower_nearest_f32m1_rvv_(
            nearest_f32m1x8, outer_x, outer_y, outer_z, __riscv_vget_v_f32m2_f32m1(pair_x_f32m2, 0),
            __riscv_vget_v_f32m2_f32m1(pair_y_f32m2, 0), __riscv_vget_v_f32m2_f32m1(pair_z_f32m2, 0), full_length);
        if (left > full_length)
            nearest_f32m1x8 = nk_shapes_lower_nearest_f32m1_rvv_(
                nearest_f32m1x8, outer_x, outer_y, outer_z, __riscv_vget_v_f32m2_f32m1(pair_x_f32m2, 1),
                __riscv_vget_v_f32m2_f32m1(pair_y_f32m2, 1), __riscv_vget_v_f32m2_f32m1(pair_z_f32m2, 1), full_length);
    }
    return nearest_f32m1x8;
}

/** One outer point's sweep of the inner cloud widened into f32 @p inner_axes , lowering the reverse
 *  minima too. Lanes past the last point stay infinite, so they never win, and the reverse minima
 *  take only the part that holds points. */
NUMKONG_INLINE vfloat32m1x8_t nk_shapes_sweep_mutual_f32m1_rvv_(nk_f32_t const *outer_point, nk_f32_t const *inner_axes,
                                                                nk_size_t inner_count, nk_f32_t *reverse_minima,
                                                                nk_size_t reverse_stride, vfloat32m1_t infinity_f32m1,
                                                                nk_size_t full_length) {
    nk_size_t const groups_end = inner_count & ~(full_length - 1);
    nk_f32_t const outer_x = outer_point[0], outer_y = outer_point[1], outer_z = outer_point[2];
    nk_f32_t const *inner_x = inner_axes, *inner_y = inner_x + reverse_stride, *inner_z = inner_y + reverse_stride;
    vfloat32m1x8_t nearest_f32m1x8 = __riscv_vcreate_v_f32m1x8(infinity_f32m1, infinity_f32m1, infinity_f32m1,
                                                               infinity_f32m1, infinity_f32m1, infinity_f32m1,
                                                               infinity_f32m1, infinity_f32m1);
    for (nk_size_t inner_index = 0; inner_index != groups_end; inner_index += full_length)
        nearest_f32m1x8 = nk_shapes_lower_mutual_f32m1_rvv_(
            nearest_f32m1x8, outer_x, outer_y, outer_z, __riscv_vle32_v_f32m1(inner_x + inner_index, full_length),
            __riscv_vle32_v_f32m1(inner_y + inner_index, full_length),
            __riscv_vle32_v_f32m1(inner_z + inner_index, full_length), reverse_minima + inner_index, reverse_stride,
            full_length, full_length);
    if (groups_end != inner_count) {
        nk_size_t const left = inner_count - groups_end;
        nearest_f32m1x8 = nk_shapes_lower_mutual_f32m1_rvv_(
            nearest_f32m1x8, outer_x, outer_y, outer_z,
            __riscv_vle32_v_f32m1_tu(infinity_f32m1, inner_x + groups_end, left),
            __riscv_vle32_v_f32m1_tu(infinity_f32m1, inner_y + groups_end, left),
            __riscv_vle32_v_f32m1_tu(infinity_f32m1, inner_z + groups_end, left), reverse_minima + groups_end,
            reverse_stride, full_length, left);
    }
    return nearest_f32m1x8;
}

/** The roots of @p count reverse minima summed. */
NUMKONG_INLINE nk_f32_t nk_shapes_reverse_sum_f32_rvv_(nk_f32_t const *reverse, nk_size_t count) {
    vfloat32m1_t sum_f32m1 = __riscv_vfmv_s_f_f32m1(0, 1);
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(count - index);
        vfloat32m4_t const roots_f32m4 = __riscv_vfsqrt_v_f32m4(__riscv_vle32_v_f32m4(reverse + index, vector_length),
                                                                vector_length);
        sum_f32m1 = __riscv_vfredusum_vs_f32m4_f32m1(roots_f32m4, sum_f32m1, vector_length);
    }
    return __riscv_vfmv_f_s_f32m1_f32(sum_f32m1);
}

/** Fused Chamfer flips of the @c f16 pair @p views opened, in f32 lanes on the pair's unit. The 3
 *  axes past the reverse minima hold the inner cloud widened and moved onto the unit once per pair,
 *  so the sweeps neither convert nor change the vector type. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f16_rvv_(nk_shapes_mutual_f16_t const *views, nk_f32_t limit,
                                                     nk_f32_t *chamfers) {
    nk_size_t const reverse_stride = views->reverse_stride, inner_count = views->inner_count;
    nk_f32_t *reverse_minima = views->reverse_minima, *inner_axes = reverse_minima + 8 * reverse_stride;
    nk_u16_t const *inner_bits = (nk_u16_t const *)views->inner_axes;
    nk_size_t vector_length;
    for (nk_size_t index = 0; index < 8 * reverse_stride; index += vector_length) {
        vector_length = __riscv_vsetvl_e32m8(8 * reverse_stride - index);
        __riscv_vse32_v_f32m8(reverse_minima + index, __riscv_vfmv_v_f_f32m8(NUMKONG_F32_INF, vector_length),
                              vector_length);
    }
    for (nk_size_t axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0; index < inner_count; index += vector_length) {
            vector_length = __riscv_vsetvl_e16m1(inner_count - index);
            __riscv_vse32_v_f32m2(
                inner_axes + axis * reverse_stride + index,
                __riscv_vfmul_vf_f32m2(
                    nk_shapes_load_axis_f16_rvv_(inner_bits + axis * views->inner_stride + index, vector_length),
                    views->inner_factor, vector_length),
                vector_length);
        }
    nk_size_t const full_length = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t const infinity_f32m1 = __riscv_vfmv_v_f_f32m1(NUMKONG_F32_INF, full_length);
    nk_f32_t const outer_points = (nk_f32_t)views->outer_count, inner_points = (nk_f32_t)inner_count;
    nk_f32_t const unit_limit = limit / views->unit;
    nk_f32_t const threshold = 2 * unit_limit * outer_points;
    vfloat32m2_t sums_f32m2 = __riscv_vfmv_v_f_f32m2(0, 8);
    nk_f32_t outer_point[3], sums[8];
    for (nk_size_t outer_index = 0; outer_index != views->outer_count; ++outer_index) {
        nk_shapes_outer_point_f16_rvv_(views->outer_axes, views->outer_stride, outer_index, views->outer_factor,
                                       outer_point);
        vfloat32m1x8_t const nearest_f32m1x8 = nk_shapes_sweep_mutual_f32m1_rvv_(
            outer_point, inner_axes, inner_count, reverse_minima, reverse_stride, infinity_f32m1, full_length);
        sums_f32m2 = __riscv_vfadd_vv_f32m2(
            sums_f32m2,
            __riscv_vfsqrt_v_f32m2(nk_shapes_least_flips_f32m1_rvv_(nearest_f32m1x8, infinity_f32m1, full_length), 8),
            8);
        if (__riscv_vcpop_m_b16(__riscv_vmfgt_vf_f32m2_b16(sums_f32m2, threshold, 8), 8) == 8) {
            __riscv_vse32_v_f32m2(sums, sums_f32m2, 8);
            if (nk_shapes_mutual_past_limit_f32_serial_(sums, outer_points, unit_limit, views->unit, chamfers)) return;
        }
    }
    __riscv_vse32_v_f32m2(sums, sums_f32m2, 8);
    for (int flip = 0; flip != 8; ++flip) {
        nk_f32_t const reverse_sum = nk_shapes_reverse_sum_f32_rvv_(reverse_minima + flip * reverse_stride,
                                                                    inner_count);
        chamfers[flip] = (sums[flip] / outer_points + reverse_sum / inner_points) / 2 * views->unit;
    }
}

/** Hausdorff flips of @c f16 packs in f32 lanes on the pair's unit: a pair stops once every flip's
 *  farthest square passes @p limit , whose square rounds, so the distance confirms it. */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f16_rvv_(void const *row_packed, void const *column_packed,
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
    nk_size_t const full_length = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t const infinity_f32m1 = __riscv_vfmv_v_f_f32m1(NUMKONG_F32_INF, full_length);
    nk_f32_t const limit_squared = limit * limit;
    vfloat32m2_t farthest_f32m2 = __riscv_vfmv_v_f_f32m2(0, 8);
    nk_f32_t outer_point[3];
    int rejected = 0;
    for (int direction = 0; direction != 2 && !rejected; ++direction) {
        nk_f16_t const *outer_axes = direction ? column_axes : row_axes;
        nk_f16_t const *inner_axes = direction ? row_axes : column_axes;
        nk_size_t const outer_stride = direction ? column_stride : row_stride;
        nk_size_t const inner_stride = direction ? row_stride : column_stride;
        nk_size_t const outer_count = direction ? columns : rows, inner_count = direction ? rows : columns;
        nk_f32_t const outer_factor = factors[direction], inner_factor = factors[!direction];
        for (nk_size_t outer_index = 0; outer_index != outer_count && !rejected; ++outer_index) {
            nk_shapes_outer_point_f16_rvv_(outer_axes, outer_stride, outer_index, outer_factor, outer_point);
            vfloat32m1x8_t const nearest_f32m1x8 = nk_shapes_sweep_nearest_f16_rvv_(
                outer_point, inner_axes, inner_stride, inner_count, inner_factor, infinity_f32m1, full_length);
            farthest_f32m2 = __riscv_vfmax_vv_f32m2(
                farthest_f32m2, nk_shapes_least_flips_f32m1_rvv_(nearest_f32m1x8, infinity_f32m1, full_length), 8);
            nk_f32_t const least = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredmin_vs_f32m2_f32m1(farthest_f32m2, infinity_f32m1, 8));
            rejected = least > limit_squared && nk_sqrt_f32_rvv_(least) > limit;
        }
    }
    __riscv_vse32_v_f32m2(hausdorffs, __riscv_vfmul_vf_f32m2(__riscv_vfsqrt_v_f32m2(farthest_f32m2, 8), unit, 8), 8);
}

/** The parts of the 8 flips' squared distances from one outer point to @p vector_length inner
 *  points: flip f adds part f & 3, its planar sum, to part 4 + (f >> 2), its z square. */
NUMKONG_INLINE vfloat64m1x6_t nk_shapes_flip_parts_f64m1_rvv_(nk_f64_t outer_x, nk_f64_t outer_y, nk_f64_t outer_z,
                                                              vfloat64m1_t inner_x_f64m1, vfloat64m1_t inner_y_f64m1,
                                                              vfloat64m1_t inner_z_f64m1, nk_size_t vector_length) {
    // A flip negates an inner axis, turning its difference into a sum
    vfloat64m1_t const minus_x_f64m1 = __riscv_vfrsub_vf_f64m1(inner_x_f64m1, outer_x, vector_length);
    vfloat64m1_t const plus_x_f64m1 = __riscv_vfadd_vf_f64m1(inner_x_f64m1, outer_x, vector_length);
    vfloat64m1_t const minus_y_f64m1 = __riscv_vfrsub_vf_f64m1(inner_y_f64m1, outer_y, vector_length);
    vfloat64m1_t const plus_y_f64m1 = __riscv_vfadd_vf_f64m1(inner_y_f64m1, outer_y, vector_length);
    vfloat64m1_t const minus_z_f64m1 = __riscv_vfrsub_vf_f64m1(inner_z_f64m1, outer_z, vector_length);
    vfloat64m1_t const plus_z_f64m1 = __riscv_vfadd_vf_f64m1(inner_z_f64m1, outer_z, vector_length);
    vfloat64m1_t const minus_xx_f64m1 = __riscv_vfmul_vv_f64m1(minus_x_f64m1, minus_x_f64m1, vector_length);
    vfloat64m1_t const plus_xx_f64m1 = __riscv_vfmul_vv_f64m1(plus_x_f64m1, plus_x_f64m1, vector_length);
    vfloat64m1_t const minus_yy_f64m1 = __riscv_vfmul_vv_f64m1(minus_y_f64m1, minus_y_f64m1, vector_length);
    vfloat64m1_t const plus_yy_f64m1 = __riscv_vfmul_vv_f64m1(plus_y_f64m1, plus_y_f64m1, vector_length);
    return __riscv_vcreate_v_f64m1x6(__riscv_vfadd_vv_f64m1(minus_xx_f64m1, minus_yy_f64m1, vector_length),
                                     __riscv_vfadd_vv_f64m1(plus_xx_f64m1, minus_yy_f64m1, vector_length),
                                     __riscv_vfadd_vv_f64m1(minus_xx_f64m1, plus_yy_f64m1, vector_length),
                                     __riscv_vfadd_vv_f64m1(plus_xx_f64m1, plus_yy_f64m1, vector_length),
                                     __riscv_vfmul_vv_f64m1(minus_z_f64m1, minus_z_f64m1, vector_length),
                                     __riscv_vfmul_vv_f64m1(plus_z_f64m1, plus_z_f64m1, vector_length));
}

/** Lowers the running minima of the 8 flips by one outer point's squared distances to a register
 *  of inner points. */
NUMKONG_INLINE vfloat64m1x8_t nk_shapes_lower_nearest_f64m1_rvv_(vfloat64m1x8_t nearest_f64m1x8, nk_f64_t outer_x,
                                                                 nk_f64_t outer_y, nk_f64_t outer_z,
                                                                 vfloat64m1_t inner_x_f64m1, vfloat64m1_t inner_y_f64m1,
                                                                 vfloat64m1_t inner_z_f64m1, nk_size_t vector_length) {
    vfloat64m1x6_t const parts_f64m1x6 = nk_shapes_flip_parts_f64m1_rvv_(outer_x, outer_y, outer_z, inner_x_f64m1,
                                                                         inner_y_f64m1, inner_z_f64m1, vector_length);
    vfloat64m1_t const planar_0_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 0);
    vfloat64m1_t const planar_1_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 1);
    vfloat64m1_t const planar_2_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 2);
    vfloat64m1_t const planar_3_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 3);
    vfloat64m1_t const minus_zz_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 4);
    vfloat64m1_t const plus_zz_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 5);
    return __riscv_vcreate_v_f64m1x8(
        __riscv_vfmin_vv_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 0),
                               __riscv_vfadd_vv_f64m1(planar_0_f64m1, minus_zz_f64m1, vector_length), vector_length),
        __riscv_vfmin_vv_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 1),
                               __riscv_vfadd_vv_f64m1(planar_1_f64m1, minus_zz_f64m1, vector_length), vector_length),
        __riscv_vfmin_vv_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 2),
                               __riscv_vfadd_vv_f64m1(planar_2_f64m1, minus_zz_f64m1, vector_length), vector_length),
        __riscv_vfmin_vv_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 3),
                               __riscv_vfadd_vv_f64m1(planar_3_f64m1, minus_zz_f64m1, vector_length), vector_length),
        __riscv_vfmin_vv_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 4),
                               __riscv_vfadd_vv_f64m1(planar_0_f64m1, plus_zz_f64m1, vector_length), vector_length),
        __riscv_vfmin_vv_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 5),
                               __riscv_vfadd_vv_f64m1(planar_1_f64m1, plus_zz_f64m1, vector_length), vector_length),
        __riscv_vfmin_vv_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 6),
                               __riscv_vfadd_vv_f64m1(planar_2_f64m1, plus_zz_f64m1, vector_length), vector_length),
        __riscv_vfmin_vv_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 7),
                               __riscv_vfadd_vv_f64m1(planar_3_f64m1, plus_zz_f64m1, vector_length), vector_length));
}

/** Lowers one flip's running minima by its @p squares_f64m1 , and the first @p reverse_length of
 *  them into the inner points' @p reverse minima, which a last group fills only part of. */
NUMKONG_INLINE vfloat64m1_t nk_shapes_lower_flip_f64m1_rvv_(vfloat64m1_t nearest_f64m1, vfloat64m1_t squares_f64m1,
                                                            nk_f64_t *reverse, nk_size_t vector_length,
                                                            nk_size_t reverse_length) {
    vfloat64m1_t const reverse_f64m1 = __riscv_vle64_v_f64m1(reverse, reverse_length);
    __riscv_vse64_v_f64m1(reverse, __riscv_vfmin_vv_f64m1(reverse_f64m1, squares_f64m1, reverse_length),
                          reverse_length);
    return __riscv_vfmin_vv_f64m1(nearest_f64m1, squares_f64m1, vector_length);
}

/** Lowers the 8 flips' nearest squares as @ref nk_shapes_lower_nearest_f64m1_rvv_ does, and the
 *  same squares into the inner points' @p reverse_minima , 8 axes @p reverse_stride apart. */
NUMKONG_INLINE vfloat64m1x8_t nk_shapes_lower_mutual_f64m1_rvv_(vfloat64m1x8_t nearest_f64m1x8, nk_f64_t outer_x,
                                                                nk_f64_t outer_y, nk_f64_t outer_z,
                                                                vfloat64m1_t inner_x_f64m1, vfloat64m1_t inner_y_f64m1,
                                                                vfloat64m1_t inner_z_f64m1, nk_f64_t *reverse_minima,
                                                                nk_size_t reverse_stride, nk_size_t vector_length,
                                                                nk_size_t reverse_length) {
    vfloat64m1x6_t const parts_f64m1x6 = nk_shapes_flip_parts_f64m1_rvv_(outer_x, outer_y, outer_z, inner_x_f64m1,
                                                                         inner_y_f64m1, inner_z_f64m1, vector_length);
    vfloat64m1_t const planar_0_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 0);
    vfloat64m1_t const planar_1_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 1);
    vfloat64m1_t const planar_2_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 2);
    vfloat64m1_t const planar_3_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 3);
    vfloat64m1_t const minus_zz_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 4);
    vfloat64m1_t const plus_zz_f64m1 = __riscv_vget_v_f64m1x6_f64m1(parts_f64m1x6, 5);
    return __riscv_vcreate_v_f64m1x8(
        nk_shapes_lower_flip_f64m1_rvv_(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 0),
                                        __riscv_vfadd_vv_f64m1(planar_0_f64m1, minus_zz_f64m1, vector_length),
                                        reverse_minima, vector_length, reverse_length),
        nk_shapes_lower_flip_f64m1_rvv_(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 1),
                                        __riscv_vfadd_vv_f64m1(planar_1_f64m1, minus_zz_f64m1, vector_length),
                                        reverse_minima + reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f64m1_rvv_(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 2),
                                        __riscv_vfadd_vv_f64m1(planar_2_f64m1, minus_zz_f64m1, vector_length),
                                        reverse_minima + 2 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f64m1_rvv_(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 3),
                                        __riscv_vfadd_vv_f64m1(planar_3_f64m1, minus_zz_f64m1, vector_length),
                                        reverse_minima + 3 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f64m1_rvv_(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 4),
                                        __riscv_vfadd_vv_f64m1(planar_0_f64m1, plus_zz_f64m1, vector_length),
                                        reverse_minima + 4 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f64m1_rvv_(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 5),
                                        __riscv_vfadd_vv_f64m1(planar_1_f64m1, plus_zz_f64m1, vector_length),
                                        reverse_minima + 5 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f64m1_rvv_(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 6),
                                        __riscv_vfadd_vv_f64m1(planar_2_f64m1, plus_zz_f64m1, vector_length),
                                        reverse_minima + 6 * reverse_stride, vector_length, reverse_length),
        nk_shapes_lower_flip_f64m1_rvv_(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 7),
                                        __riscv_vfadd_vv_f64m1(planar_3_f64m1, plus_zz_f64m1, vector_length),
                                        reverse_minima + 7 * reverse_stride, vector_length, reverse_length));
}

/** The least of every flip's nearest squares over its lanes, a flip per lane, reduced to scalars as
 *  RVV reductions write only one lane. */
NUMKONG_INLINE vfloat64m4_t nk_shapes_least_flips_f64m1_rvv_(vfloat64m1x8_t nearest_f64m1x8,
                                                             vfloat64m1_t infinity_f64m1, nk_size_t full_length) {
    nk_f64_t least[8];
    least[0] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m1_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 0), infinity_f64m1, full_length));
    least[1] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m1_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 1), infinity_f64m1, full_length));
    least[2] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m1_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 2), infinity_f64m1, full_length));
    least[3] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m1_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 3), infinity_f64m1, full_length));
    least[4] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m1_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 4), infinity_f64m1, full_length));
    least[5] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m1_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 5), infinity_f64m1, full_length));
    least[6] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m1_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 6), infinity_f64m1, full_length));
    least[7] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m1_f64m1(__riscv_vget_v_f64m1x8_f64m1(nearest_f64m1x8, 7), infinity_f64m1, full_length));
    // Every RVV register holds at least 128 bits, so a group of 4 holds all 8 flips
    return __riscv_vle64_v_f64m4(least, 8);
}

/** A register pair of @c f32 coordinates widened to f64, times @p factor . */
NUMKONG_INLINE vfloat64m2_t nk_shapes_load_axis_f32_rvv_(nk_f32_t const *axis, nk_f64_t factor,
                                                         nk_size_t vector_length) {
    return __riscv_vfmul_vf_f64m2(__riscv_vfwcvt_f_f_v_f64m2(__riscv_vle32_v_f32m1(axis, vector_length), vector_length),
                                  factor, vector_length);
}

/** One outer point's sweep of @c f32 inner points, each load widened to a register pair times
 *  @p inner_factor that runs one register after the other. Lanes past the last point stay infinite,
 *  so they never win. */
NUMKONG_INLINE vfloat64m1x8_t nk_shapes_sweep_nearest_f32_rvv_(nk_f64_t const *outer_point, nk_f32_t const *inner_axes,
                                                               nk_size_t inner_stride, nk_size_t inner_count,
                                                               nk_f64_t inner_factor, vfloat64m1_t infinity_f64m1,
                                                               nk_size_t full_length) {
    nk_f32_t const *inner_x = inner_axes, *inner_y = inner_x + inner_stride, *inner_z = inner_y + inner_stride;
    nk_size_t const pair_length = 2 * full_length, pairs_end = inner_count & ~(pair_length - 1);
    nk_f64_t const outer_x = outer_point[0], outer_y = outer_point[1], outer_z = outer_point[2];
    vfloat64m1x8_t nearest_f64m1x8 = __riscv_vcreate_v_f64m1x8(infinity_f64m1, infinity_f64m1, infinity_f64m1,
                                                               infinity_f64m1, infinity_f64m1, infinity_f64m1,
                                                               infinity_f64m1, infinity_f64m1);
    for (nk_size_t inner_index = 0; inner_index != pairs_end; inner_index += pair_length) {
        vfloat64m2_t const pair_x_f64m2 = nk_shapes_load_axis_f32_rvv_(inner_x + inner_index, inner_factor,
                                                                       pair_length);
        vfloat64m2_t const pair_y_f64m2 = nk_shapes_load_axis_f32_rvv_(inner_y + inner_index, inner_factor,
                                                                       pair_length);
        vfloat64m2_t const pair_z_f64m2 = nk_shapes_load_axis_f32_rvv_(inner_z + inner_index, inner_factor,
                                                                       pair_length);
        nearest_f64m1x8 = nk_shapes_lower_nearest_f64m1_rvv_(
            nearest_f64m1x8, outer_x, outer_y, outer_z, __riscv_vget_v_f64m2_f64m1(pair_x_f64m2, 0),
            __riscv_vget_v_f64m2_f64m1(pair_y_f64m2, 0), __riscv_vget_v_f64m2_f64m1(pair_z_f64m2, 0), full_length);
        nearest_f64m1x8 = nk_shapes_lower_nearest_f64m1_rvv_(
            nearest_f64m1x8, outer_x, outer_y, outer_z, __riscv_vget_v_f64m2_f64m1(pair_x_f64m2, 1),
            __riscv_vget_v_f64m2_f64m1(pair_y_f64m2, 1), __riscv_vget_v_f64m2_f64m1(pair_z_f64m2, 1), full_length);
    }
    if (pairs_end != inner_count) {
        nk_size_t const left = inner_count - pairs_end;
        vfloat64m2_t const infinity_f64m2 = __riscv_vcreate_v_f64m1_f64m2(infinity_f64m1, infinity_f64m1);
        vfloat64m2_t const pair_x_f64m2 = __riscv_vmv_v_v_f64m2_tu(
            infinity_f64m2, nk_shapes_load_axis_f32_rvv_(inner_x + pairs_end, inner_factor, left), left);
        vfloat64m2_t const pair_y_f64m2 = __riscv_vmv_v_v_f64m2_tu(
            infinity_f64m2, nk_shapes_load_axis_f32_rvv_(inner_y + pairs_end, inner_factor, left), left);
        vfloat64m2_t const pair_z_f64m2 = __riscv_vmv_v_v_f64m2_tu(
            infinity_f64m2, nk_shapes_load_axis_f32_rvv_(inner_z + pairs_end, inner_factor, left), left);
        nearest_f64m1x8 = nk_shapes_lower_nearest_f64m1_rvv_(
            nearest_f64m1x8, outer_x, outer_y, outer_z, __riscv_vget_v_f64m2_f64m1(pair_x_f64m2, 0),
            __riscv_vget_v_f64m2_f64m1(pair_y_f64m2, 0), __riscv_vget_v_f64m2_f64m1(pair_z_f64m2, 0), full_length);
        if (left > full_length)
            nearest_f64m1x8 = nk_shapes_lower_nearest_f64m1_rvv_(
                nearest_f64m1x8, outer_x, outer_y, outer_z, __riscv_vget_v_f64m2_f64m1(pair_x_f64m2, 1),
                __riscv_vget_v_f64m2_f64m1(pair_y_f64m2, 1), __riscv_vget_v_f64m2_f64m1(pair_z_f64m2, 1), full_length);
    }
    return nearest_f64m1x8;
}

/** One outer point's sweep of the inner cloud widened into f64 @p inner_axes , lowering the reverse
 *  minima too. Lanes past the last point stay infinite, so they never win, and the reverse minima
 *  take only the part that holds points. */
NUMKONG_INLINE vfloat64m1x8_t nk_shapes_sweep_mutual_f64m1_rvv_(nk_f64_t const *outer_point, nk_f64_t const *inner_axes,
                                                                nk_size_t inner_count, nk_f64_t *reverse_minima,
                                                                nk_size_t reverse_stride, vfloat64m1_t infinity_f64m1,
                                                                nk_size_t full_length) {
    nk_size_t const groups_end = inner_count & ~(full_length - 1);
    nk_f64_t const outer_x = outer_point[0], outer_y = outer_point[1], outer_z = outer_point[2];
    nk_f64_t const *inner_x = inner_axes, *inner_y = inner_x + reverse_stride, *inner_z = inner_y + reverse_stride;
    vfloat64m1x8_t nearest_f64m1x8 = __riscv_vcreate_v_f64m1x8(infinity_f64m1, infinity_f64m1, infinity_f64m1,
                                                               infinity_f64m1, infinity_f64m1, infinity_f64m1,
                                                               infinity_f64m1, infinity_f64m1);
    for (nk_size_t inner_index = 0; inner_index != groups_end; inner_index += full_length)
        nearest_f64m1x8 = nk_shapes_lower_mutual_f64m1_rvv_(
            nearest_f64m1x8, outer_x, outer_y, outer_z, __riscv_vle64_v_f64m1(inner_x + inner_index, full_length),
            __riscv_vle64_v_f64m1(inner_y + inner_index, full_length),
            __riscv_vle64_v_f64m1(inner_z + inner_index, full_length), reverse_minima + inner_index, reverse_stride,
            full_length, full_length);
    if (groups_end != inner_count) {
        nk_size_t const left = inner_count - groups_end;
        nearest_f64m1x8 = nk_shapes_lower_mutual_f64m1_rvv_(
            nearest_f64m1x8, outer_x, outer_y, outer_z,
            __riscv_vle64_v_f64m1_tu(infinity_f64m1, inner_x + groups_end, left),
            __riscv_vle64_v_f64m1_tu(infinity_f64m1, inner_y + groups_end, left),
            __riscv_vle64_v_f64m1_tu(infinity_f64m1, inner_z + groups_end, left), reverse_minima + groups_end,
            reverse_stride, full_length, left);
    }
    return nearest_f64m1x8;
}

/** The roots of @p count reverse minima summed. */
NUMKONG_INLINE nk_f64_t nk_shapes_reverse_sum_f64_rvv_(nk_f64_t const *reverse, nk_size_t count) {
    vfloat64m1_t sum_f64m1 = __riscv_vfmv_s_f_f64m1(0, 1);
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e64m4(count - index);
        vfloat64m4_t const roots_f64m4 = __riscv_vfsqrt_v_f64m4(__riscv_vle64_v_f64m4(reverse + index, vector_length),
                                                                vector_length);
        sum_f64m1 = __riscv_vfredusum_vs_f64m4_f64m1(roots_f64m4, sum_f64m1, vector_length);
    }
    return __riscv_vfmv_f_s_f64m1_f64(sum_f64m1);
}

/** Fused Chamfer flips of the @c f32 pair @p views opened, in f64 lanes on the pair's unit,
 *  widening the inner cloud once per pair as the @c f16 ones do. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f32_rvv_(nk_shapes_mutual_f32_t const *views, nk_f64_t limit,
                                                     nk_f64_t *chamfers) {
    nk_size_t const reverse_stride = views->reverse_stride, inner_count = views->inner_count;
    nk_f64_t *reverse_minima = views->reverse_minima, *inner_axes = reverse_minima + 8 * reverse_stride;
    nk_size_t vector_length;
    for (nk_size_t index = 0; index < 8 * reverse_stride; index += vector_length) {
        vector_length = __riscv_vsetvl_e64m8(8 * reverse_stride - index);
        __riscv_vse64_v_f64m8(reverse_minima + index, __riscv_vfmv_v_f_f64m8(NUMKONG_F64_INF, vector_length),
                              vector_length);
    }
    for (nk_size_t axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0; index < inner_count; index += vector_length) {
            vector_length = __riscv_vsetvl_e32m1(inner_count - index);
            __riscv_vse64_v_f64m2(inner_axes + axis * reverse_stride + index,
                                  nk_shapes_load_axis_f32_rvv_(views->inner_axes + axis * views->inner_stride + index,
                                                               views->inner_factor, vector_length),
                                  vector_length);
        }
    nk_size_t const full_length = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t const infinity_f64m1 = __riscv_vfmv_v_f_f64m1(NUMKONG_F64_INF, full_length);
    nk_f64_t const outer_points = (nk_f64_t)views->outer_count, inner_points = (nk_f64_t)inner_count;
    nk_f64_t const unit_limit = limit / views->unit;
    nk_f64_t const threshold = 2 * unit_limit * outer_points;
    vfloat64m4_t sums_f64m4 = __riscv_vfmv_v_f_f64m4(0, 8);
    nk_f64_t outer_point[3], sums[8];
    for (nk_size_t outer_index = 0; outer_index != views->outer_count; ++outer_index) {
        outer_point[0] = views->outer_axes[outer_index] * views->outer_factor;
        outer_point[1] = views->outer_axes[views->outer_stride + outer_index] * views->outer_factor;
        outer_point[2] = views->outer_axes[2 * views->outer_stride + outer_index] * views->outer_factor;
        vfloat64m1x8_t const nearest_f64m1x8 = nk_shapes_sweep_mutual_f64m1_rvv_(
            outer_point, inner_axes, inner_count, reverse_minima, reverse_stride, infinity_f64m1, full_length);
        sums_f64m4 = __riscv_vfadd_vv_f64m4(
            sums_f64m4,
            __riscv_vfsqrt_v_f64m4(nk_shapes_least_flips_f64m1_rvv_(nearest_f64m1x8, infinity_f64m1, full_length), 8),
            8);
        if (__riscv_vcpop_m_b16(__riscv_vmfgt_vf_f64m4_b16(sums_f64m4, threshold, 8), 8) == 8) {
            __riscv_vse64_v_f64m4(sums, sums_f64m4, 8);
            if (nk_shapes_mutual_past_limit_f64_serial_(sums, outer_points, unit_limit, views->unit, chamfers)) return;
        }
    }
    __riscv_vse64_v_f64m4(sums, sums_f64m4, 8);
    for (int flip = 0; flip != 8; ++flip) {
        nk_f64_t const reverse_sum = nk_shapes_reverse_sum_f64_rvv_(reverse_minima + flip * reverse_stride,
                                                                    inner_count);
        chamfers[flip] = (sums[flip] / outer_points + reverse_sum / inner_points) / 2 * views->unit;
    }
}

/** Hausdorff flips of @c f32 packs in f64 lanes, stopping as the @c f16 pair does. */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f32_rvv_(void const *row_packed, void const *column_packed,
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
    nk_size_t const full_length = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t const infinity_f64m1 = __riscv_vfmv_v_f_f64m1(NUMKONG_F64_INF, full_length);
    nk_f64_t const limit_squared = limit * limit;
    vfloat64m4_t farthest_f64m4 = __riscv_vfmv_v_f_f64m4(0, 8);
    nk_f64_t outer_point[3];
    int rejected = 0;
    for (int direction = 0; direction != 2 && !rejected; ++direction) {
        nk_f32_t const *outer_axes = direction ? column_axes : row_axes;
        nk_f32_t const *inner_axes = direction ? row_axes : column_axes;
        nk_size_t const outer_stride = direction ? column_stride : row_stride;
        nk_size_t const inner_stride = direction ? row_stride : column_stride;
        nk_size_t const outer_count = direction ? columns : rows, inner_count = direction ? rows : columns;
        nk_f64_t const outer_factor = factors[direction], inner_factor = factors[!direction];
        for (nk_size_t outer_index = 0; outer_index != outer_count && !rejected; ++outer_index) {
            outer_point[0] = outer_axes[outer_index] * outer_factor;
            outer_point[1] = outer_axes[outer_stride + outer_index] * outer_factor;
            outer_point[2] = outer_axes[2 * outer_stride + outer_index] * outer_factor;
            vfloat64m1x8_t const nearest_f64m1x8 = nk_shapes_sweep_nearest_f32_rvv_(
                outer_point, inner_axes, inner_stride, inner_count, inner_factor, infinity_f64m1, full_length);
            farthest_f64m4 = __riscv_vfmax_vv_f64m4(
                farthest_f64m4, nk_shapes_least_flips_f64m1_rvv_(nearest_f64m1x8, infinity_f64m1, full_length), 8);
            nk_f64_t const least = __riscv_vfmv_f_s_f64m1_f64(
                __riscv_vfredmin_vs_f64m4_f64m1(farthest_f64m4, infinity_f64m1, 8));
            rejected = least > limit_squared && nk_sqrt_f64_rvv_(least) > limit;
        }
    }
    __riscv_vse64_v_f64m4(hausdorffs, __riscv_vfmul_vf_f64m4(__riscv_vfsqrt_v_f64m4(farthest_f64m4, 8), unit, 8), 8);
}

/** Squared distances from a row point to rotated column points in fused multiply-adds, which also
 *  serve single arcs at a vector length of 1, so that tree arcs keep a zero reduced cost. */
NUMKONG_INLINE vfloat32m1_t nk_shapes_point_costs_f32m1_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                             nk_size_t row, nk_size_t column, nk_size_t vector_length) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *row_points = views->row_points, *rotated_points = views->rotated_points + column;
    vfloat32m1_t const delta_x_f32m1 = __riscv_vfrsub_vf_f32m1(__riscv_vle32_v_f32m1(rotated_points, vector_length),
                                                               row_points[row], vector_length);
    vfloat32m1_t const delta_y_f32m1 = __riscv_vfrsub_vf_f32m1(
        __riscv_vle32_v_f32m1(rotated_points + stride, vector_length), row_points[stride + row], vector_length);
    vfloat32m1_t const delta_z_f32m1 = __riscv_vfrsub_vf_f32m1(
        __riscv_vle32_v_f32m1(rotated_points + 2 * stride, vector_length), row_points[2 * stride + row], vector_length);
    vfloat32m1_t const planar_f32m1 = __riscv_vfmacc_vv_f32m1(
        __riscv_vfmul_vv_f32m1(delta_y_f32m1, delta_y_f32m1, vector_length), delta_x_f32m1, delta_x_f32m1,
        vector_length);
    return __riscv_vfmacc_vv_f32m1(planar_f32m1, delta_z_f32m1, delta_z_f32m1, vector_length);
}

NUMKONG_INLINE nk_f32_t nk_shapes_point_cost_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views, nk_size_t row,
                                                      nk_size_t column) {
    return __riscv_vfmv_f_s_f32m1_f32(nk_shapes_point_costs_f32m1_rvv_(views, row, column, 1));
}

/** A register group of F32 costs on an f16 pair's grid, as @c nk_shapes_fixed_cost_f16_serial_
 *  moves one: capped, scaled by the grid's power of two and truncated as they widen, all exact. */
NUMKONG_INLINE vint64m2_t nk_shapes_fixed_costs_f32m1_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                           vfloat32m1_t costs_f32m1, nk_size_t vector_length) {
    vfloat32m1_t const capped_f32m1 = __riscv_vfmin_vf_f32m1(costs_f32m1, views->cost_cap, vector_length);
    vfloat32m1_t const scaled_f32m1 = __riscv_vfmul_vf_f32m1(capped_f32m1, views->cost_scale, vector_length);
    return __riscv_vfwcvt_rtz_x_f_v_i64m2(scaled_f32m1, vector_length);
}

/** Relaxes a register group of an assignment's columns from @p column through its @c row, given
 *  their costs on the pair's grid, like @c nk_shapes_relax_row_f16_serial_, and keeps the least
 *  open distance and its first column in the assignment. */
NUMKONG_INLINE void nk_shapes_relax_i64m2_rvv_(nk_shapes_assignment_f16_serial_t *assignment, nk_size_t column,
                                               vint64m2_t costs_i64m2, nk_size_t vector_length) {
    nk_i64_t *distances = assignment->distances + column;
    vint64m2_t const reduced_i64m2 = __riscv_vsub_vv_i64m2(
        __riscv_vsub_vx_i64m2(costs_i64m2, assignment->row_potentials[assignment->row], vector_length),
        __riscv_vle64_v_i64m2(assignment->column_potentials + column, vector_length), vector_length);
    vint64m2_t const closed_i64m2 = __riscv_vle64_v_i64m2(assignment->closed + column, vector_length);
    vint64m2_t const reached_i64m2 = __riscv_vadd_vv_i64m2(
        __riscv_vadd_vx_i64m2(__riscv_vmax_vx_i64m2(reduced_i64m2, 0, vector_length), assignment->base, vector_length),
        closed_i64m2, vector_length);
    vint64m2_t const last_i64m2 = __riscv_vle64_v_i64m2(distances, vector_length);
    vbool32_t const nearer_b32 = __riscv_vmslt_vv_i64m2_b32(reached_i64m2, last_i64m2, vector_length);
    __riscv_vse64_v_i64m2_m(nearer_b32, distances, reached_i64m2, vector_length);
    __riscv_vse64_v_u64m2_m(nearer_b32, (uint64_t *)(assignment->reached_from + column),
                            __riscv_vmv_v_x_u64m2(assignment->row, vector_length), vector_length);
    vint64m2_t const open_i64m2 = __riscv_vadd_vv_i64m2(
        __riscv_vmerge_vvm_i64m2(last_i64m2, reached_i64m2, nearer_b32, vector_length), closed_i64m2, vector_length);
    nk_i64_t const least = __riscv_vmv_x_s_i64m1_i64(__riscv_vredmin_vs_i64m2_i64m1(
        open_i64m2, __riscv_vmv_s_x_i64m1(nk_shapes_infinity_f16_serial_(), 1), vector_length));
    if (!(least < assignment->nearest)) return;
    long const first = __riscv_vfirst_m_b32(__riscv_vmseq_vx_i64m2_b32(open_i64m2, least, vector_length),
                                            vector_length);
    assignment->nearest = least, assignment->nearest_column = column + (nk_size_t)first;
}

/** @p value_u64m2 × @p fraction / 2³² per lane, cut below, with @p fraction under 2³². */
NUMKONG_INLINE vuint64m2_t nk_shapes_mix_u64m2_rvv_(vuint64m2_t value_u64m2, nk_u32_t fraction,
                                                    nk_size_t vector_length) {
    vuint64m2_t const high_u64m2 = __riscv_vwmulu_vx_u64m2(__riscv_vnsrl_wx_u32m1(value_u64m2, 32, vector_length),
                                                           fraction, vector_length);
    vuint64m2_t const low_u64m2 = __riscv_vwmulu_vx_u64m2(__riscv_vnsrl_wx_u32m1(value_u64m2, 0, vector_length),
                                                          fraction, vector_length);
    return __riscv_vadd_vv_u64m2(high_u64m2, __riscv_vsrl_vx_u64m2(low_u64m2, 32, vector_length), vector_length);
}

/** One Frank-Wolfe step like @c nk_shapes_plan_step_f16_serial_, with Dx × W summed in widening
 *  products over tiles of 4 rows by a register group of columns. A whole step takes the vertex's
 *  gradient as it is, as the plan's share is zero or, on a start, its gradient. A tile past the
 *  last row repeats it. */
NUMKONG_INLINE void nk_shapes_plan_step_f16_rvv_(nk_f32_t *plan, nk_i64_t *gradient, nk_u32_t const *weights,
                                                 nk_u32_t const *row_distances, nk_size_t rows, nk_size_t columns,
                                                 nk_u64_t keep, nk_u64_t step, int shift) {
    int const whole = step >> 32 != 0;
    nk_f32_t const plan_keep = (nk_f32_t)keep * 0x1p-32f;
    for (nk_size_t row = 0; row < rows; row += 4) {
        nk_size_t const tile_rows = rows - row < 4 ? rows - row : 4;
        nk_u32_t const *tile_distances[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            tile_distances[lane] = row_distances + (row + (lane < tile_rows ? lane : tile_rows - 1)) * rows;
        for (nk_size_t column = 0, vector_length; column < columns; column += vector_length) {
            vector_length = __riscv_vsetvl_e32m1(columns - column);
            // Sizeless registers cannot sit in an array, so the 4 rows of a tile are spelled out
            vuint64m2_t first_u64m2 = __riscv_vmv_v_x_u64m2(0, vector_length), second_u64m2 = first_u64m2;
            vuint64m2_t third_u64m2 = first_u64m2, fourth_u64m2 = first_u64m2;
            for (nk_size_t other = 0; other != rows; ++other) {
                vuint32m1_t const weights_u32m1 = __riscv_vle32_v_u32m1(weights + other * columns + column,
                                                                        vector_length);
                first_u64m2 = __riscv_vwmaccu_vx_u64m2(first_u64m2, tile_distances[0][other], weights_u32m1,
                                                       vector_length);
                second_u64m2 = __riscv_vwmaccu_vx_u64m2(second_u64m2, tile_distances[1][other], weights_u32m1,
                                                        vector_length);
                third_u64m2 = __riscv_vwmaccu_vx_u64m2(third_u64m2, tile_distances[2][other], weights_u32m1,
                                                       vector_length);
                fourth_u64m2 = __riscv_vwmaccu_vx_u64m2(fourth_u64m2, tile_distances[3][other], weights_u32m1,
                                                        vector_length);
            }
            for (nk_size_t lane = 0; lane != tile_rows; ++lane) {
                nk_f32_t *plan_cells = plan + (row + lane) * columns + column;
                nk_u64_t *gradient_cells = (nk_u64_t *)(gradient + (row + lane) * columns + column);
                vuint64m2_t const products_u64m2 = lane == 0   ? first_u64m2
                                                   : lane == 1 ? second_u64m2
                                                   : lane == 2 ? third_u64m2
                                                               : fourth_u64m2;
                vuint64m2_t const stepped_u64m2 = __riscv_vsrl_vx_u64m2(
                    whole ? products_u64m2 : nk_shapes_mix_u64m2_rvv_(products_u64m2, (nk_u32_t)step, vector_length),
                    (size_t)shift, vector_length);
                vuint64m2_t const gradient_u64m2 = whole ? stepped_u64m2
                                                         : __riscv_vadd_vv_u64m2(
                                                               nk_shapes_mix_u64m2_rvv_(
                                                                   __riscv_vle64_v_u64m2(gradient_cells, vector_length),
                                                                   (nk_u32_t)keep, vector_length),
                                                               stepped_u64m2, vector_length);
                __riscv_vse64_v_u64m2(gradient_cells, gradient_u64m2, vector_length);
                __riscv_vse32_v_f32m1(
                    plan_cells,
                    __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(plan_cells, vector_length), plan_keep, vector_length),
                    vector_length);
            }
        }
    }
}

/** The reduced costs c(i, j) − πᵢ + πⱼ of a row's arcs to a register group of columns, exact on the
 *  pair's grid. */
NUMKONG_INLINE vint64m2_t nk_shapes_reduced_costs_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                           nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t row, nk_size_t column, nk_size_t vector_length) {
    nk_i64_t const row_potential = views->potential[row];
    vint64m2_t const column_potentials_i64m2 = __riscv_vle64_v_i64m2(views->potential + rows + column, vector_length);
    vint64m2_t const costs_i64m2 =
        gradient ? __riscv_vneg_v_i64m2(__riscv_vle64_v_i64m2(gradient + row * columns + column, vector_length),
                                        vector_length)
                 : nk_shapes_fixed_costs_f32m1_rvv_(
                       views, nk_shapes_point_costs_f32m1_rvv_(views, row, column, vector_length), vector_length);
    return __riscv_vadd_vv_i64m2(__riscv_vsub_vx_i64m2(costs_i64m2, row_potential, vector_length),
                                 column_potentials_i64m2, vector_length);
}

/** Keeps a tile's first least reduced cost below @p entering_cost, a register group at a time,
 *  branching only where a group beats it. */
NUMKONG_INLINE void nk_shapes_price_tile_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                  nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t row, nk_size_t column, nk_size_t tile,
                                                  nk_i64_t *entering_cost, nk_size_t *entering_row,
                                                  nk_size_t *entering_column) {
    for (nk_size_t step = 0, vector_length; step < tile; step += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(tile - step);
        vint64m2_t const reduced_i64m2 = nk_shapes_reduced_costs_f16_rvv_(views, gradient, rows, columns, row,
                                                                          column + step, vector_length);
        if (__riscv_vfirst_m_b32(__riscv_vmslt_vx_i64m2_b32(reduced_i64m2, *entering_cost, vector_length),
                                 vector_length) < 0)
            continue;
        *entering_cost = __riscv_vmv_x_s_i64m1_i64(
            __riscv_vredmin_vs_i64m2_i64m1(reduced_i64m2, __riscv_vmv_s_x_i64m1(*entering_cost, 1), vector_length));
        long const first = __riscv_vfirst_m_b32(
            __riscv_vmseq_vx_i64m2_b32(reduced_i64m2, *entering_cost, vector_length), vector_length);
        *entering_row = row, *entering_column = column + step + (nk_size_t)first;
    }
}

NUMKONG_INLINE void nk_shapes_tree_costs_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                  nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_fixed_cost_f16_serial_(
                                                views, nk_shapes_point_cost_f16_rvv_(views, row, column));
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                           nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_i64_t tolerance) {
    nk_shapes_simplex_f16_serial_t simplex;
    nk_shapes_simplex_init_f16_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                       tolerance);
    nk_shapes_tree_costs_f16_rvv_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f16_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f16_serial_(&simplex))
        nk_shapes_price_tile_f16_rvv_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                      &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_f32_t nk_shapes_tree_cost_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views, nk_size_t rows,
                                                     nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f32_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f32_t)flow[node] * nk_shapes_point_cost_f16_rvv_(views, row, column);
    }
    return cost / (nk_f32_t)(rows * columns);
}

NUMKONG_INLINE vfloat64m2_t nk_shapes_point_costs_f64m2_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                             nk_size_t row, nk_size_t column, nk_size_t vector_length) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points + column;
    vfloat64m2_t const delta_x_f64m2 = __riscv_vfrsub_vf_f64m2(__riscv_vle64_v_f64m2(rotated_points, vector_length),
                                                               row_points[row], vector_length);
    vfloat64m2_t const delta_y_f64m2 = __riscv_vfrsub_vf_f64m2(
        __riscv_vle64_v_f64m2(rotated_points + stride, vector_length), row_points[stride + row], vector_length);
    vfloat64m2_t const delta_z_f64m2 = __riscv_vfrsub_vf_f64m2(
        __riscv_vle64_v_f64m2(rotated_points + 2 * stride, vector_length), row_points[2 * stride + row], vector_length);
    vfloat64m2_t const planar_f64m2 = __riscv_vfadd_vv_f64m2(
        __riscv_vfmul_vv_f64m2(delta_x_f64m2, delta_x_f64m2, vector_length),
        __riscv_vfmul_vv_f64m2(delta_y_f64m2, delta_y_f64m2, vector_length), vector_length);
    return __riscv_vfadd_vv_f64m2(planar_f64m2, __riscv_vfmul_vv_f64m2(delta_z_f64m2, delta_z_f64m2, vector_length),
                                  vector_length);
}

NUMKONG_INLINE nk_f64_t nk_shapes_point_cost_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views, nk_size_t row,
                                                      nk_size_t column) {
    return __riscv_vfmv_f_s_f64m2_f64(nk_shapes_point_costs_f64m2_rvv_(views, row, column, 1));
}

NUMKONG_INLINE vfloat64m2_t nk_shapes_reduced_costs_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                             nk_f64_t const *gradient, nk_size_t rows,
                                                             nk_size_t columns, nk_size_t row, nk_size_t column,
                                                             nk_size_t vector_length) {
    nk_f64_t const row_potential = views->potential[row];
    vfloat64m2_t const column_potentials_f64m2 = __riscv_vle64_v_f64m2(views->potential + rows + column, vector_length);
    if (gradient)
        return __riscv_vfsub_vv_f64m2(
            column_potentials_f64m2,
            __riscv_vfadd_vf_f64m2(__riscv_vle64_v_f64m2(gradient + row * columns + column, vector_length),
                                   row_potential, vector_length),
            vector_length);
    vfloat64m2_t const costs_f64m2 = nk_shapes_point_costs_f64m2_rvv_(views, row, column, vector_length);
    return __riscv_vfadd_vv_f64m2(__riscv_vfsub_vf_f64m2(costs_f64m2, row_potential, vector_length),
                                  column_potentials_f64m2, vector_length);
}

NUMKONG_INLINE void nk_shapes_price_tile_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                  nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t row, nk_size_t column, nk_size_t tile,
                                                  nk_f64_t *entering_cost, nk_size_t *entering_row,
                                                  nk_size_t *entering_column) {
    for (nk_size_t step = 0, vector_length; step < tile; step += vector_length) {
        vector_length = __riscv_vsetvl_e64m2(tile - step);
        vfloat64m2_t const reduced_f64m2 = nk_shapes_reduced_costs_f64_rvv_(views, gradient, rows, columns, row,
                                                                            column + step, vector_length);
        if (__riscv_vfirst_m_b32(__riscv_vmflt_vf_f64m2_b32(reduced_f64m2, *entering_cost, vector_length),
                                 vector_length) < 0)
            continue;
        *entering_cost = __riscv_vfmv_f_s_f64m1_f64(
            __riscv_vfredmin_vs_f64m2_f64m1(reduced_f64m2, __riscv_vfmv_s_f_f64m1(*entering_cost, 1), vector_length));
        long const first = __riscv_vfirst_m_b32(
            __riscv_vmfeq_vf_f64m2_b32(reduced_f64m2, *entering_cost, vector_length), vector_length);
        *entering_row = row, *entering_column = column + step + (nk_size_t)first;
    }
}

NUMKONG_INLINE void nk_shapes_tree_costs_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                  nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_point_cost_f64_rvv_(views, row, column);
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                           nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_f64_t tolerance) {
    nk_shapes_simplex_f64_serial_t simplex;
    nk_shapes_simplex_init_f64_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                       tolerance);
    nk_shapes_tree_costs_f64_rvv_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f64_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f64_serial_(&simplex))
        nk_shapes_price_tile_f64_rvv_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                      &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_f64_t nk_shapes_tree_cost_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views, nk_size_t rows,
                                                     nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f64_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f64_t)flow[node] * nk_shapes_point_cost_f64_rvv_(views, row, column);
    }
    return cost / (nk_f64_t)(rows * columns);
}

/** Relaxes a register group of an assignment's columns from @p column through its @c row, given
 *  their costs, like @c nk_shapes_relax_row_f64_serial_, lowering the assignment's nearest open
 *  distance and its first column wherever the group holds a lesser one. */
NUMKONG_INLINE void nk_shapes_relax_f64m2_rvv_(nk_shapes_assignment_f64_serial_t *assignment, nk_size_t column,
                                               vfloat64m2_t costs_f64m2, nk_size_t vector_length) {
    nk_f64_t *distances = assignment->distances + column;
    vfloat64m2_t const reduced_f64m2 = __riscv_vfsub_vv_f64m2(
        __riscv_vfsub_vf_f64m2(costs_f64m2, assignment->row_potentials[assignment->row], vector_length),
        __riscv_vle64_v_f64m2(assignment->column_potentials + column, vector_length), vector_length);
    vfloat64m2_t const closed_f64m2 = __riscv_vle64_v_f64m2(assignment->closed + column, vector_length);
    vfloat64m2_t const reached_f64m2 = __riscv_vfadd_vv_f64m2(
        __riscv_vfadd_vf_f64m2(__riscv_vfmax_vf_f64m2(reduced_f64m2, 0, vector_length), assignment->base,
                               vector_length),
        closed_f64m2, vector_length);
    vfloat64m2_t const last_f64m2 = __riscv_vle64_v_f64m2(distances, vector_length);
    vbool32_t const nearer_b32 = __riscv_vmflt_vv_f64m2_b32(reached_f64m2, last_f64m2, vector_length);
    __riscv_vse64_v_f64m2_m(nearer_b32, distances, reached_f64m2, vector_length);
    __riscv_vse64_v_u64m2_m(nearer_b32, (uint64_t *)(assignment->reached_from + column),
                            __riscv_vmv_v_x_u64m2(assignment->row, vector_length), vector_length);
    vfloat64m2_t const open_f64m2 = __riscv_vfadd_vv_f64m2(
        __riscv_vmerge_vvm_f64m2(last_f64m2, reached_f64m2, nearer_b32, vector_length), closed_f64m2, vector_length);
    nk_f64_t const least = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmin_vs_f64m2_f64m1(open_f64m2, __riscv_vfmv_s_f_f64m1(NUMKONG_F64_INF, 1), vector_length));
    if (!(least < assignment->nearest)) return;
    long const first = __riscv_vfirst_m_b32(__riscv_vmfeq_vf_f64m2_b32(open_f64m2, least, vector_length),
                                            vector_length);
    assignment->nearest = least, assignment->nearest_column = column + (nk_size_t)first;
}

NUMKONG_INLINE void nk_shapes_relax_row_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                 nk_i64_t const *gradient,
                                                 nk_shapes_assignment_f16_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row;
    assignment->nearest = nk_shapes_infinity_f16_serial_(), assignment->nearest_column = 0;
    for (nk_size_t column = 0, vector_length; column < points; column += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(points - column);
        vint64m2_t const costs_i64m2 =
            gradient ? __riscv_vneg_v_i64m2(__riscv_vle64_v_i64m2(gradient + row * points + column, vector_length),
                                            vector_length)
                     : nk_shapes_fixed_costs_f32m1_rvv_(
                           views, nk_shapes_point_costs_f32m1_rvv_(views, row, column, vector_length), vector_length);
        nk_shapes_relax_i64m2_rvv_(assignment, column, costs_i64m2, vector_length);
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                         nk_i64_t const *gradient, nk_size_t points,
                                                         nk_i64_t tolerance) {
    nk_shapes_assignment_f16_serial_t assignment;
    nk_shapes_assignment_init_f16_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                          views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f16_serial_(&assignment))
        nk_shapes_relax_row_f16_rvv_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                     nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                     nk_i64_t tolerance, int solver, nk_f32_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f16_rvv_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f16_rvv_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f16_rvv_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f16_serial_(views, rows);
    return shipped;
}

/** One Frank-Wolfe step like @c nk_shapes_plan_step_f64_serial_, with Dx × W summed in tiles of 4
 *  rows by a register group of columns, each lane's sum in the serial order and unfused, so it
 *  rounds as every capability does. A tile past the last row repeats it. */
NUMKONG_INLINE void nk_shapes_plan_step_f64_rvv_(nk_f64_t *plan, nk_f64_t *gradient, nk_f64_t const *weights,
                                                 nk_f64_t const *row_distances, nk_size_t rows, nk_size_t columns,
                                                 nk_f64_t keep, nk_f64_t step) {
    for (nk_size_t row = 0; row < rows; row += 4) {
        nk_size_t const tile_rows = rows - row < 4 ? rows - row : 4;
        nk_f64_t const *tile_distances[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            tile_distances[lane] = row_distances + (row + (lane < tile_rows ? lane : tile_rows - 1)) * rows;
        for (nk_size_t column = 0, vector_length; column < columns; column += vector_length) {
            vector_length = __riscv_vsetvl_e64m2(columns - column);
            // Sizeless registers cannot sit in an array, so the 4 rows of a tile are spelled out
            vfloat64m2_t first_f64m2 = __riscv_vfmv_v_f_f64m2(0, vector_length), second_f64m2 = first_f64m2;
            vfloat64m2_t third_f64m2 = first_f64m2, fourth_f64m2 = first_f64m2;
            for (nk_size_t other = 0; other != rows; ++other) {
                vfloat64m2_t const weights_f64m2 = __riscv_vle64_v_f64m2(weights + other * columns + column,
                                                                         vector_length);
                // Unfused on purpose, so every capability rounds the product before the sum
                first_f64m2 = __riscv_vfadd_vv_f64m2(
                    first_f64m2, __riscv_vfmul_vf_f64m2(weights_f64m2, tile_distances[0][other], vector_length),
                    vector_length);
                second_f64m2 = __riscv_vfadd_vv_f64m2(
                    second_f64m2, __riscv_vfmul_vf_f64m2(weights_f64m2, tile_distances[1][other], vector_length),
                    vector_length);
                third_f64m2 = __riscv_vfadd_vv_f64m2(
                    third_f64m2, __riscv_vfmul_vf_f64m2(weights_f64m2, tile_distances[2][other], vector_length),
                    vector_length);
                fourth_f64m2 = __riscv_vfadd_vv_f64m2(
                    fourth_f64m2, __riscv_vfmul_vf_f64m2(weights_f64m2, tile_distances[3][other], vector_length),
                    vector_length);
            }
            for (nk_size_t lane = 0; lane != tile_rows; ++lane) {
                nk_f64_t *plan_cells = plan + (row + lane) * columns + column;
                nk_f64_t *gradient_cells = gradient + (row + lane) * columns + column;
                vfloat64m2_t const products_f64m2 = lane == 0   ? first_f64m2
                                                    : lane == 1 ? second_f64m2
                                                    : lane == 2 ? third_f64m2
                                                                : fourth_f64m2;
                vfloat64m2_t const plan_f64m2 = __riscv_vfmul_vf_f64m2(__riscv_vle64_v_f64m2(plan_cells, vector_length),
                                                                       keep, vector_length);
                vfloat64m2_t const gradient_f64m2 = __riscv_vfadd_vv_f64m2(
                    __riscv_vfmul_vf_f64m2(__riscv_vle64_v_f64m2(gradient_cells, vector_length), keep, vector_length),
                    __riscv_vfmul_vf_f64m2(products_f64m2, step, vector_length), vector_length);
                __riscv_vse64_v_f64m2(plan_cells, plan_f64m2, vector_length);
                __riscv_vse64_v_f64m2(gradient_cells, gradient_f64m2, vector_length);
            }
        }
    }
}

NUMKONG_INLINE nk_f32_t nk_shapes_wasserstein_procrustes_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                                  nk_size_t rows, nk_size_t columns, nk_i64_t tolerance,
                                                                  nk_f32_t *rotation) {
    nk_shapes_procrustes_f16_serial_t search;
    nk_shapes_procrustes_init_f16_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f16_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f16_rvv_(views, NUMKONG_NULL, rows, columns, search.tolerance, solver,
                                                      &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f32_t nk_shapes_gromov_wasserstein_f16_rvv_(nk_shapes_workspace_f16_serial_t const *views,
                                                              nk_size_t rows, nk_size_t columns, nk_i64_t tolerance,
                                                              nk_f32_t row_radius, nk_f32_t column_radius,
                                                              nk_f32_t *rotation) {
    nk_shapes_gromov_f16_serial_t search;
    nk_shapes_wasserstein_procrustes_f16_rvv_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f16_serial_(&search, views, rows, columns, row_radius, column_radius);
    nk_shapes_gromov_init_f16_serial_(&search, views);
    for (int request; (request = nk_shapes_gromov_next_f16_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f16_rvv_(search.plan, search.gradient, search.weights, search.row_distances, rows,
                                         columns, search.keep, search.step, search.gradient_shift);
        else
            nk_shapes_transport_f16_rvv_(views, search.gradient, rows, columns, search.tolerance, request,
                                         NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE void nk_shapes_relax_row_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                 nk_f64_t const *gradient,
                                                 nk_shapes_assignment_f64_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row;
    assignment->nearest = NUMKONG_F64_INF, assignment->nearest_column = 0;
    for (nk_size_t column = 0, vector_length; column < points; column += vector_length) {
        vector_length = __riscv_vsetvl_e64m2(points - column);
        vfloat64m2_t const costs_f64m2 =
            gradient ? __riscv_vfneg_v_f64m2(__riscv_vle64_v_f64m2(gradient + row * points + column, vector_length),
                                             vector_length)
                     : nk_shapes_point_costs_f64m2_rvv_(views, row, column, vector_length);
        nk_shapes_relax_f64m2_rvv_(assignment, column, costs_f64m2, vector_length);
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                         nk_f64_t const *gradient, nk_size_t points,
                                                         nk_f64_t tolerance) {
    nk_shapes_assignment_f64_serial_t assignment;
    nk_shapes_assignment_init_f64_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                          views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f64_serial_(&assignment))
        nk_shapes_relax_row_f64_rvv_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f64_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                     nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                     nk_f64_t tolerance, int solver, nk_f64_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f64_rvv_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f64_rvv_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f64_rvv_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f64_serial_(views, rows);
    return shipped;
}

NUMKONG_INLINE nk_f64_t nk_shapes_wasserstein_procrustes_f32_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                                  nk_size_t rows, nk_size_t columns, nk_f64_t tolerance,
                                                                  nk_f64_t *rotation) {
    nk_shapes_procrustes_f64_serial_t search;
    nk_shapes_procrustes_init_f64_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f64_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f64_rvv_(views, NUMKONG_NULL, rows, columns, search.tolerance, solver,
                                                      &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f64_t nk_shapes_gromov_wasserstein_f32_rvv_(nk_shapes_workspace_f64_serial_t const *views,
                                                              nk_size_t rows, nk_size_t columns, nk_f64_t tolerance,
                                                              nk_f64_t const *row_distances,
                                                              nk_f64_t const *column_distances, nk_f64_t *rotation) {
    nk_shapes_gromov_f64_serial_t search;
    nk_shapes_wasserstein_procrustes_f32_rvv_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f64_serial_(&search, views, rows, columns, row_distances, column_distances, tolerance);
    nk_shapes_gromov_init_f64_serial_(&search);
    for (int request; (request = nk_shapes_gromov_next_f64_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f64_rvv_(search.plan, search.gradient, search.weights, row_distances, rows, columns,
                                         search.keep, search.step);
        else
            nk_shapes_transport_f64_rvv_(views, search.gradient, rows, columns, search.tolerance, request,
                                         NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f32_rvv_(nk_f32_t *matrix, nk_f32_t *quaternion) {
    nk_jacobi_init_f32_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f32_t const norm = nk_jacobi_half_angle_f32_serial_(matrix);
            nk_jacobi_conjugate_f32_serial_(axis, nk_rsqrt_f32_rvv_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f32_serial_(matrix, 0x1p-24f)) break;
    }
    nk_f32_t const length_squared = nk_jacobi_length_squared_f32_serial_(quaternion);
    nk_jacobi_rescale_f32_serial_(nk_rsqrt_f32_rvv_(length_squared), quaternion);
}

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f64_rvv_(nk_f64_t *matrix, nk_f64_t *quaternion) {
    nk_jacobi_init_f64_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const norm = nk_jacobi_half_angle_f64_serial_(matrix);
            nk_jacobi_conjugate_f64_serial_(axis, nk_rsqrt_f64_rvv_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f64_serial_(matrix, 0x1p-53)) break;
    }
    nk_f64_t const length_squared = nk_jacobi_length_squared_f64_serial_(quaternion);
    nk_jacobi_rescale_f64_serial_(nk_rsqrt_f64_rvv_(length_squared), quaternion);
}

/** The sum of a register group's lanes, each holding a partial sum. */
NUMKONG_INLINE nk_f32_t nk_shapes_sum_lanes_f32m2_rvv_(vfloat32m2_t lanes_f32m2, nk_size_t max_vector_length) {
    return __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m2_f32m1(lanes_f32m2, __riscv_vfmv_s_f_f32m1(0, 1), max_vector_length));
}

/** @copydoc nk_shapes_sum_lanes_f32m2_rvv_ */
NUMKONG_INLINE nk_f64_t nk_shapes_sum_lanes_f64m2_rvv_(vfloat64m2_t lanes_f64m2, nk_size_t max_vector_length) {
    return __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredusum_vs_f64m2_f64m1(lanes_f64m2, __riscv_vfmv_s_f_f64m1(0, 1), max_vector_length));
}

/** The next @p vector_length interleaved @c f16 points, each axis widened to f32 lanes. */
NUMKONG_INLINE void nk_shapes_load_points_f16_rvv_(nk_f16_t const *points, nk_size_t vector_length,
                                                   vfloat32m2_t *x_f32m2, vfloat32m2_t *y_f32m2,
                                                   vfloat32m2_t *z_f32m2) {
    vuint16m1x3_t const xyz_u16m1x3 = __riscv_vlseg3e16_v_u16m1x3((nk_u16_t const *)points, vector_length);
    *x_f32m2 = nk_f16m1_to_f32m2_rvv_(__riscv_vget_v_u16m1x3_u16m1(xyz_u16m1x3, 0), vector_length);
    *y_f32m2 = nk_f16m1_to_f32m2_rvv_(__riscv_vget_v_u16m1x3_u16m1(xyz_u16m1x3, 1), vector_length);
    *z_f32m2 = nk_f16m1_to_f32m2_rvv_(__riscv_vget_v_u16m1x3_u16m1(xyz_u16m1x3, 2), vector_length);
}

/** The moments of a cloud of @c f16 points as @ref nk_shapes_moments_f16_serial_ defines them, a
 *  register group of points per step. */
NUMKONG_INLINE nk_f32_t nk_shapes_moments_f16_rvv_(nk_f16_t const *points, nk_size_t count, nk_f32_t *centroid,
                                                   nk_f32_t *covariance) {
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t const zero_f32m2 = __riscv_vfmv_v_f_f32m2(0, max_vector_length);
    vfloat32m2_t x_f32m2, y_f32m2, z_f32m2;
    nk_shapes_load_points_f16_rvv_(points, 1, &x_f32m2, &y_f32m2, &z_f32m2);
    nk_f32_t const first_x = __riscv_vfmv_f_s_f32m2_f32(x_f32m2), first_y = __riscv_vfmv_f_s_f32m2_f32(y_f32m2);
    nk_f32_t const first_z = __riscv_vfmv_f_s_f32m2_f32(z_f32m2);
    vfloat32m2_t sum_x_f32m2 = zero_f32m2, sum_y_f32m2 = zero_f32m2, sum_z_f32m2 = zero_f32m2;
    int coincident = 1;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(count - index);
        nk_shapes_load_points_f16_rvv_(points + index * 3, vector_length, &x_f32m2, &y_f32m2, &z_f32m2);
        sum_x_f32m2 = __riscv_vfadd_vv_f32m2_tu(sum_x_f32m2, sum_x_f32m2, x_f32m2, vector_length);
        sum_y_f32m2 = __riscv_vfadd_vv_f32m2_tu(sum_y_f32m2, sum_y_f32m2, y_f32m2, vector_length);
        sum_z_f32m2 = __riscv_vfadd_vv_f32m2_tu(sum_z_f32m2, sum_z_f32m2, z_f32m2, vector_length);
        vbool16_t const same_b16 = __riscv_vmand_mm_b16(
            __riscv_vmand_mm_b16(__riscv_vmfeq_vf_f32m2_b16(x_f32m2, first_x, vector_length),
                                 __riscv_vmfeq_vf_f32m2_b16(y_f32m2, first_y, vector_length), vector_length),
            __riscv_vmfeq_vf_f32m2_b16(z_f32m2, first_z, vector_length), vector_length);
        coincident &= __riscv_vcpop_m_b16(same_b16, vector_length) == vector_length;
    }
    nk_f32_t const points_count = (nk_f32_t)count;
    centroid[0] = nk_shapes_sum_lanes_f32m2_rvv_(sum_x_f32m2, max_vector_length) / points_count;
    centroid[1] = nk_shapes_sum_lanes_f32m2_rvv_(sum_y_f32m2, max_vector_length) / points_count;
    centroid[2] = nk_shapes_sum_lanes_f32m2_rvv_(sum_z_f32m2, max_vector_length) / points_count;
    vfloat32m2_t xx_f32m2 = zero_f32m2, yx_f32m2 = zero_f32m2, yy_f32m2 = zero_f32m2;
    vfloat32m2_t zx_f32m2 = zero_f32m2, zy_f32m2 = zero_f32m2, zz_f32m2 = zero_f32m2;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(count - index);
        nk_shapes_load_points_f16_rvv_(points + index * 3, vector_length, &x_f32m2, &y_f32m2, &z_f32m2);
        x_f32m2 = __riscv_vfsub_vf_f32m2(x_f32m2, centroid[0], vector_length);
        y_f32m2 = __riscv_vfsub_vf_f32m2(y_f32m2, centroid[1], vector_length);
        z_f32m2 = __riscv_vfsub_vf_f32m2(z_f32m2, centroid[2], vector_length);
        xx_f32m2 = __riscv_vfmacc_vv_f32m2_tu(xx_f32m2, x_f32m2, x_f32m2, vector_length);
        yx_f32m2 = __riscv_vfmacc_vv_f32m2_tu(yx_f32m2, y_f32m2, x_f32m2, vector_length);
        yy_f32m2 = __riscv_vfmacc_vv_f32m2_tu(yy_f32m2, y_f32m2, y_f32m2, vector_length);
        zx_f32m2 = __riscv_vfmacc_vv_f32m2_tu(zx_f32m2, z_f32m2, x_f32m2, vector_length);
        zy_f32m2 = __riscv_vfmacc_vv_f32m2_tu(zy_f32m2, z_f32m2, y_f32m2, vector_length);
        zz_f32m2 = __riscv_vfmacc_vv_f32m2_tu(zz_f32m2, z_f32m2, z_f32m2, vector_length);
    }
    covariance[0] = nk_shapes_sum_lanes_f32m2_rvv_(xx_f32m2, max_vector_length) / points_count;
    covariance[1] = nk_shapes_sum_lanes_f32m2_rvv_(yx_f32m2, max_vector_length) / points_count;
    covariance[2] = nk_shapes_sum_lanes_f32m2_rvv_(yy_f32m2, max_vector_length) / points_count;
    covariance[3] = nk_shapes_sum_lanes_f32m2_rvv_(zx_f32m2, max_vector_length) / points_count;
    covariance[4] = nk_shapes_sum_lanes_f32m2_rvv_(zy_f32m2, max_vector_length) / points_count;
    covariance[5] = nk_shapes_sum_lanes_f32m2_rvv_(zz_f32m2, max_vector_length) / points_count;
    return coincident ? 0 : nk_sqrt_f32_rvv_(covariance[0] + covariance[2] + covariance[5]);
}

/** The pack of one cloud from its moments, as @c nk_shapes_pack_f16_serial_ lays it out, storing
 *  each step's points and measuring what was stored in one sweep, with zeros in the padding. */
NUMKONG_INLINE void nk_shapes_pack_f16_rvv_(nk_f16_t const *points, nk_size_t count, nk_f32_t const *centroid,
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
    nk_jacobi_eigenanalysis_f32_rvv_(spreads, quaternion);
    // Eigenvalues within 2⁻¹⁶ of the largest tie; F16's coarser rounding widens that to 2⁻⁷
    nk_shapes_sorted_basis_f32_serial_(spreads, quaternion, 0x1p-7f, basis, &upper_tied, &lower_tied);
    if (upper_tied && lower_tied) nk_shapes_pick_axis_f16_serial_(points, count, centroid, basis);
    else if (upper_tied || lower_tied) nk_shapes_turn_plane_f16_serial_(points, count, centroid, basis);
    nk_shapes_frame_f32_serial_(basis, upper_tied, header->frame, axes);
    for (int cell = 0; cell != 9; ++cell) axes[cell] /= scale;
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t const zero_f32m2 = __riscv_vfmv_v_f_f32m2(0, max_vector_length);
    vfloat32m2_t xx_sum_f32m2 = zero_f32m2, yx_sum_f32m2 = zero_f32m2, yy_sum_f32m2 = zero_f32m2;
    vfloat32m2_t zx_sum_f32m2 = zero_f32m2, zy_sum_f32m2 = zero_f32m2, zz_sum_f32m2 = zero_f32m2;
    vfloat32m2_t largest_f32m2 = zero_f32m2, x_f32m2, y_f32m2, z_f32m2;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(count - index);
        nk_shapes_load_points_f16_rvv_(points + index * 3, vector_length, &x_f32m2, &y_f32m2, &z_f32m2);
        x_f32m2 = __riscv_vfsub_vf_f32m2(x_f32m2, centroid[0], vector_length);
        y_f32m2 = __riscv_vfsub_vf_f32m2(y_f32m2, centroid[1], vector_length);
        z_f32m2 = __riscv_vfsub_vf_f32m2(z_f32m2, centroid[2], vector_length);
        vfloat32m2_t const rotated_x_f32m2 = __riscv_vfmacc_vf_f32m2(
            __riscv_vfmacc_vf_f32m2(__riscv_vfmul_vf_f32m2(x_f32m2, axes[0], vector_length), axes[1], y_f32m2,
                                    vector_length),
            axes[2], z_f32m2, vector_length);
        vfloat32m2_t const rotated_y_f32m2 = __riscv_vfmacc_vf_f32m2(
            __riscv_vfmacc_vf_f32m2(__riscv_vfmul_vf_f32m2(x_f32m2, axes[3], vector_length), axes[4], y_f32m2,
                                    vector_length),
            axes[5], z_f32m2, vector_length);
        vfloat32m2_t const rotated_z_f32m2 = __riscv_vfmacc_vf_f32m2(
            __riscv_vfmacc_vf_f32m2(__riscv_vfmul_vf_f32m2(x_f32m2, axes[6], vector_length), axes[7], y_f32m2,
                                    vector_length),
            axes[8], z_f32m2, vector_length);
        vuint16m1_t const stored_x_u16m1 = nk_f32m2_to_f16m1_rvv_(rotated_x_f32m2, vector_length);
        vuint16m1_t const stored_y_u16m1 = nk_f32m2_to_f16m1_rvv_(rotated_y_f32m2, vector_length);
        vuint16m1_t const stored_z_u16m1 = nk_f32m2_to_f16m1_rvv_(rotated_z_f32m2, vector_length);
        __riscv_vse16_v_u16m1(packed_x + index, stored_x_u16m1, vector_length);
        __riscv_vse16_v_u16m1(packed_y + index, stored_y_u16m1, vector_length);
        __riscv_vse16_v_u16m1(packed_z + index, stored_z_u16m1, vector_length);
        // The spreads describe the stored points, so the sweep measures them after rounding
        x_f32m2 = nk_f16m1_to_f32m2_rvv_(stored_x_u16m1, vector_length);
        y_f32m2 = nk_f16m1_to_f32m2_rvv_(stored_y_u16m1, vector_length);
        z_f32m2 = nk_f16m1_to_f32m2_rvv_(stored_z_u16m1, vector_length);
        vfloat32m2_t const xx_f32m2 = __riscv_vfmul_vv_f32m2(x_f32m2, x_f32m2, vector_length);
        vfloat32m2_t const yy_f32m2 = __riscv_vfmul_vv_f32m2(y_f32m2, y_f32m2, vector_length);
        vfloat32m2_t const zz_f32m2 = __riscv_vfmul_vv_f32m2(z_f32m2, z_f32m2, vector_length);
        vfloat32m2_t const norms_f32m2 = __riscv_vfadd_vv_f32m2(
            __riscv_vfadd_vv_f32m2(xx_f32m2, yy_f32m2, vector_length), zz_f32m2, vector_length);
        largest_f32m2 = __riscv_vfmax_vv_f32m2_tu(largest_f32m2, largest_f32m2, norms_f32m2, vector_length);
        xx_sum_f32m2 = __riscv_vfadd_vv_f32m2_tu(xx_sum_f32m2, xx_sum_f32m2, xx_f32m2, vector_length);
        yx_sum_f32m2 = __riscv_vfmacc_vv_f32m2_tu(yx_sum_f32m2, y_f32m2, x_f32m2, vector_length);
        yy_sum_f32m2 = __riscv_vfadd_vv_f32m2_tu(yy_sum_f32m2, yy_sum_f32m2, yy_f32m2, vector_length);
        zx_sum_f32m2 = __riscv_vfmacc_vv_f32m2_tu(zx_sum_f32m2, z_f32m2, x_f32m2, vector_length);
        zy_sum_f32m2 = __riscv_vfmacc_vv_f32m2_tu(zy_sum_f32m2, z_f32m2, y_f32m2, vector_length);
        zz_sum_f32m2 = __riscv_vfadd_vv_f32m2_tu(zz_sum_f32m2, zz_sum_f32m2, zz_f32m2, vector_length);
    }
    for (nk_size_t index = count; index != axis_stride; ++index)
        packed_x[index] = 0, packed_y[index] = 0, packed_z[index] = 0;
    nk_f32_t const points_count = (nk_f32_t)count;
    nk_f32_t moments[6] = {nk_shapes_sum_lanes_f32m2_rvv_(xx_sum_f32m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f32m2_rvv_(yx_sum_f32m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f32m2_rvv_(yy_sum_f32m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f32m2_rvv_(zx_sum_f32m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f32m2_rvv_(zy_sum_f32m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f32m2_rvv_(zz_sum_f32m2, max_vector_length) / points_count};
    nk_f32_t const largest = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmax_vs_f32m2_f32m1(largest_f32m2, __riscv_vfmv_s_f_f32m1(0, 1), max_vector_length));
    nk_jacobi_eigenanalysis_f32_rvv_(moments, quaternion);
    nk_shapes_finalize_pack_f32_serial_(header, count, centroid, moments, nk_sqrt_f32_rvv_(largest));
}

/** The next @p vector_length interleaved @c f32 points, each axis widened to f32 lanes. */
NUMKONG_INLINE void nk_shapes_load_points_f32_rvv_(nk_f32_t const *points, nk_size_t vector_length,
                                                   vfloat64m2_t *x_f64m2, vfloat64m2_t *y_f64m2,
                                                   vfloat64m2_t *z_f64m2) {
    vfloat32m1x3_t const xyz_f32m1x3 = __riscv_vlseg3e32_v_f32m1x3(points, vector_length);
    *x_f64m2 = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vget_v_f32m1x3_f32m1(xyz_f32m1x3, 0), vector_length);
    *y_f64m2 = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vget_v_f32m1x3_f32m1(xyz_f32m1x3, 1), vector_length);
    *z_f64m2 = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vget_v_f32m1x3_f32m1(xyz_f32m1x3, 2), vector_length);
}

/** The moments of a cloud of @c f32 points as @ref nk_shapes_moments_f32_serial_ defines them, a
 *  register group of points per step. */
NUMKONG_INLINE nk_f64_t nk_shapes_moments_f32_rvv_(nk_f32_t const *points, nk_size_t count, nk_f64_t *centroid,
                                                   nk_f64_t *covariance) {
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e64m2();
    vfloat64m2_t const zero_f64m2 = __riscv_vfmv_v_f_f64m2(0, max_vector_length);
    vfloat64m2_t x_f64m2, y_f64m2, z_f64m2;
    nk_shapes_load_points_f32_rvv_(points, 1, &x_f64m2, &y_f64m2, &z_f64m2);
    nk_f64_t const first_x = __riscv_vfmv_f_s_f64m2_f64(x_f64m2), first_y = __riscv_vfmv_f_s_f64m2_f64(y_f64m2);
    nk_f64_t const first_z = __riscv_vfmv_f_s_f64m2_f64(z_f64m2);
    vfloat64m2_t sum_x_f64m2 = zero_f64m2, sum_y_f64m2 = zero_f64m2, sum_z_f64m2 = zero_f64m2;
    int coincident = 1;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(count - index);
        nk_shapes_load_points_f32_rvv_(points + index * 3, vector_length, &x_f64m2, &y_f64m2, &z_f64m2);
        sum_x_f64m2 = __riscv_vfadd_vv_f64m2_tu(sum_x_f64m2, sum_x_f64m2, x_f64m2, vector_length);
        sum_y_f64m2 = __riscv_vfadd_vv_f64m2_tu(sum_y_f64m2, sum_y_f64m2, y_f64m2, vector_length);
        sum_z_f64m2 = __riscv_vfadd_vv_f64m2_tu(sum_z_f64m2, sum_z_f64m2, z_f64m2, vector_length);
        vbool32_t const same_b32 = __riscv_vmand_mm_b32(
            __riscv_vmand_mm_b32(__riscv_vmfeq_vf_f64m2_b32(x_f64m2, first_x, vector_length),
                                 __riscv_vmfeq_vf_f64m2_b32(y_f64m2, first_y, vector_length), vector_length),
            __riscv_vmfeq_vf_f64m2_b32(z_f64m2, first_z, vector_length), vector_length);
        coincident &= __riscv_vcpop_m_b32(same_b32, vector_length) == vector_length;
    }
    nk_f64_t const points_count = (nk_f64_t)count;
    centroid[0] = nk_shapes_sum_lanes_f64m2_rvv_(sum_x_f64m2, max_vector_length) / points_count;
    centroid[1] = nk_shapes_sum_lanes_f64m2_rvv_(sum_y_f64m2, max_vector_length) / points_count;
    centroid[2] = nk_shapes_sum_lanes_f64m2_rvv_(sum_z_f64m2, max_vector_length) / points_count;
    vfloat64m2_t xx_f64m2 = zero_f64m2, yx_f64m2 = zero_f64m2, yy_f64m2 = zero_f64m2;
    vfloat64m2_t zx_f64m2 = zero_f64m2, zy_f64m2 = zero_f64m2, zz_f64m2 = zero_f64m2;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(count - index);
        nk_shapes_load_points_f32_rvv_(points + index * 3, vector_length, &x_f64m2, &y_f64m2, &z_f64m2);
        x_f64m2 = __riscv_vfsub_vf_f64m2(x_f64m2, centroid[0], vector_length);
        y_f64m2 = __riscv_vfsub_vf_f64m2(y_f64m2, centroid[1], vector_length);
        z_f64m2 = __riscv_vfsub_vf_f64m2(z_f64m2, centroid[2], vector_length);
        xx_f64m2 = __riscv_vfmacc_vv_f64m2_tu(xx_f64m2, x_f64m2, x_f64m2, vector_length);
        yx_f64m2 = __riscv_vfmacc_vv_f64m2_tu(yx_f64m2, y_f64m2, x_f64m2, vector_length);
        yy_f64m2 = __riscv_vfmacc_vv_f64m2_tu(yy_f64m2, y_f64m2, y_f64m2, vector_length);
        zx_f64m2 = __riscv_vfmacc_vv_f64m2_tu(zx_f64m2, z_f64m2, x_f64m2, vector_length);
        zy_f64m2 = __riscv_vfmacc_vv_f64m2_tu(zy_f64m2, z_f64m2, y_f64m2, vector_length);
        zz_f64m2 = __riscv_vfmacc_vv_f64m2_tu(zz_f64m2, z_f64m2, z_f64m2, vector_length);
    }
    covariance[0] = nk_shapes_sum_lanes_f64m2_rvv_(xx_f64m2, max_vector_length) / points_count;
    covariance[1] = nk_shapes_sum_lanes_f64m2_rvv_(yx_f64m2, max_vector_length) / points_count;
    covariance[2] = nk_shapes_sum_lanes_f64m2_rvv_(yy_f64m2, max_vector_length) / points_count;
    covariance[3] = nk_shapes_sum_lanes_f64m2_rvv_(zx_f64m2, max_vector_length) / points_count;
    covariance[4] = nk_shapes_sum_lanes_f64m2_rvv_(zy_f64m2, max_vector_length) / points_count;
    covariance[5] = nk_shapes_sum_lanes_f64m2_rvv_(zz_f64m2, max_vector_length) / points_count;
    return coincident ? 0 : nk_sqrt_f64_rvv_(covariance[0] + covariance[2] + covariance[5]);
}

/** The pack of one cloud from its moments, as @c nk_shapes_pack_f32_serial_ lays it out, storing
 *  each step's points and measuring what was stored in one sweep, with zeros in the padding. */
NUMKONG_INLINE void nk_shapes_pack_f32_rvv_(nk_f32_t const *points, nk_size_t count, nk_f64_t const *centroid,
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
    nk_jacobi_eigenanalysis_f64_rvv_(spreads, quaternion);
    nk_shapes_sorted_basis_f64_serial_(spreads, quaternion, 0x1p-16, basis, &upper_tied, &lower_tied);
    if (upper_tied && lower_tied) nk_shapes_pick_axis_f32_serial_(points, count, centroid, basis);
    else if (upper_tied || lower_tied) nk_shapes_turn_plane_f32_serial_(points, count, centroid, basis);
    nk_shapes_frame_f64_serial_(basis, upper_tied, header->frame, axes);
    for (int cell = 0; cell != 9; ++cell) axes[cell] /= scale;
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e64m2();
    vfloat64m2_t const zero_f64m2 = __riscv_vfmv_v_f_f64m2(0, max_vector_length);
    vfloat64m2_t xx_sum_f64m2 = zero_f64m2, yx_sum_f64m2 = zero_f64m2, yy_sum_f64m2 = zero_f64m2;
    vfloat64m2_t zx_sum_f64m2 = zero_f64m2, zy_sum_f64m2 = zero_f64m2, zz_sum_f64m2 = zero_f64m2;
    vfloat64m2_t largest_f64m2 = zero_f64m2, x_f64m2, y_f64m2, z_f64m2;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(count - index);
        nk_shapes_load_points_f32_rvv_(points + index * 3, vector_length, &x_f64m2, &y_f64m2, &z_f64m2);
        x_f64m2 = __riscv_vfsub_vf_f64m2(x_f64m2, centroid[0], vector_length);
        y_f64m2 = __riscv_vfsub_vf_f64m2(y_f64m2, centroid[1], vector_length);
        z_f64m2 = __riscv_vfsub_vf_f64m2(z_f64m2, centroid[2], vector_length);
        vfloat64m2_t const rotated_x_f64m2 = __riscv_vfmacc_vf_f64m2(
            __riscv_vfmacc_vf_f64m2(__riscv_vfmul_vf_f64m2(x_f64m2, axes[0], vector_length), axes[1], y_f64m2,
                                    vector_length),
            axes[2], z_f64m2, vector_length);
        vfloat64m2_t const rotated_y_f64m2 = __riscv_vfmacc_vf_f64m2(
            __riscv_vfmacc_vf_f64m2(__riscv_vfmul_vf_f64m2(x_f64m2, axes[3], vector_length), axes[4], y_f64m2,
                                    vector_length),
            axes[5], z_f64m2, vector_length);
        vfloat64m2_t const rotated_z_f64m2 = __riscv_vfmacc_vf_f64m2(
            __riscv_vfmacc_vf_f64m2(__riscv_vfmul_vf_f64m2(x_f64m2, axes[6], vector_length), axes[7], y_f64m2,
                                    vector_length),
            axes[8], z_f64m2, vector_length);
        vfloat32m1_t const stored_x_f32m1 = __riscv_vfncvt_f_f_w_f32m1(rotated_x_f64m2, vector_length);
        vfloat32m1_t const stored_y_f32m1 = __riscv_vfncvt_f_f_w_f32m1(rotated_y_f64m2, vector_length);
        vfloat32m1_t const stored_z_f32m1 = __riscv_vfncvt_f_f_w_f32m1(rotated_z_f64m2, vector_length);
        __riscv_vse32_v_f32m1(packed_x + index, stored_x_f32m1, vector_length);
        __riscv_vse32_v_f32m1(packed_y + index, stored_y_f32m1, vector_length);
        __riscv_vse32_v_f32m1(packed_z + index, stored_z_f32m1, vector_length);
        // The spreads describe the stored points, so the sweep measures them after rounding
        x_f64m2 = __riscv_vfwcvt_f_f_v_f64m2(stored_x_f32m1, vector_length);
        y_f64m2 = __riscv_vfwcvt_f_f_v_f64m2(stored_y_f32m1, vector_length);
        z_f64m2 = __riscv_vfwcvt_f_f_v_f64m2(stored_z_f32m1, vector_length);
        vfloat64m2_t const xx_f64m2 = __riscv_vfmul_vv_f64m2(x_f64m2, x_f64m2, vector_length);
        vfloat64m2_t const yy_f64m2 = __riscv_vfmul_vv_f64m2(y_f64m2, y_f64m2, vector_length);
        vfloat64m2_t const zz_f64m2 = __riscv_vfmul_vv_f64m2(z_f64m2, z_f64m2, vector_length);
        vfloat64m2_t const norms_f64m2 = __riscv_vfadd_vv_f64m2(
            __riscv_vfadd_vv_f64m2(xx_f64m2, yy_f64m2, vector_length), zz_f64m2, vector_length);
        largest_f64m2 = __riscv_vfmax_vv_f64m2_tu(largest_f64m2, largest_f64m2, norms_f64m2, vector_length);
        xx_sum_f64m2 = __riscv_vfadd_vv_f64m2_tu(xx_sum_f64m2, xx_sum_f64m2, xx_f64m2, vector_length);
        yx_sum_f64m2 = __riscv_vfmacc_vv_f64m2_tu(yx_sum_f64m2, y_f64m2, x_f64m2, vector_length);
        yy_sum_f64m2 = __riscv_vfadd_vv_f64m2_tu(yy_sum_f64m2, yy_sum_f64m2, yy_f64m2, vector_length);
        zx_sum_f64m2 = __riscv_vfmacc_vv_f64m2_tu(zx_sum_f64m2, z_f64m2, x_f64m2, vector_length);
        zy_sum_f64m2 = __riscv_vfmacc_vv_f64m2_tu(zy_sum_f64m2, z_f64m2, y_f64m2, vector_length);
        zz_sum_f64m2 = __riscv_vfadd_vv_f64m2_tu(zz_sum_f64m2, zz_sum_f64m2, zz_f64m2, vector_length);
    }
    for (nk_size_t index = count; index != axis_stride; ++index)
        packed_x[index] = 0, packed_y[index] = 0, packed_z[index] = 0;
    nk_f64_t const points_count = (nk_f64_t)count;
    nk_f64_t moments[6] = {nk_shapes_sum_lanes_f64m2_rvv_(xx_sum_f64m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f64m2_rvv_(yx_sum_f64m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f64m2_rvv_(yy_sum_f64m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f64m2_rvv_(zx_sum_f64m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f64m2_rvv_(zy_sum_f64m2, max_vector_length) / points_count,
                           nk_shapes_sum_lanes_f64m2_rvv_(zz_sum_f64m2, max_vector_length) / points_count};
    nk_f64_t const largest = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredmax_vs_f64m2_f64m1(largest_f64m2, __riscv_vfmv_s_f_f64m1(0, 1), max_vector_length));
    nk_jacobi_eigenanalysis_f64_rvv_(moments, quaternion);
    nk_shapes_finalize_pack_f64_serial_(header, count, centroid, moments, nk_sqrt_f64_rvv_(largest));
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f16_rvv_(nk_f16_t const *points, nk_size_t count, void *packed) {
    if (!nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;
    nk_f32_t centroid[3], covariance[6];
    nk_shapes_moments_f16_rvv_(points, count, centroid, covariance);
    nk_shapes_pack_f16_rvv_(points, count, centroid, covariance, 1, packed);
    nk_f32_t const scale = nk_shapes_safe_scale_f16_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f16_rvv_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f16_rvv_(nk_f16_t const *points, nk_size_t count,
                                                                    void *packed) {
    if (!nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;
    nk_f32_t centroid[3], covariance[6];
    nk_f32_t const radius = nk_shapes_moments_f16_rvv_(points, count, centroid, covariance);
    nk_shapes_pack_f16_rvv_(points, count, centroid, covariance, nk_shapes_normalized_scale_f32_serial_(radius),
                            packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f32_rvv_(nk_f32_t const *points, nk_size_t count, void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_shapes_moments_f32_rvv_(points, count, centroid, covariance);
    nk_shapes_pack_f32_rvv_(points, count, centroid, covariance, 1, packed);
    nk_f64_t const scale = nk_shapes_safe_scale_f32_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f32_rvv_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f32_rvv_(nk_f32_t const *points, nk_size_t count,
                                                                    void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_f64_t const radius = nk_shapes_moments_f32_rvv_(points, count, centroid, covariance);
    nk_shapes_pack_f32_rvv_(points, count, centroid, covariance, nk_shapes_normalized_scale_f64_serial_(radius),
                            packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f64_rvv_(nk_f64_t const *points, nk_size_t count, void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_shapes_moments_f64_serial_(points, count, centroid, covariance);
    nk_shapes_pack_f64_serial_(points, count, centroid, covariance, 1, packed);
    nk_f64_t const scale = nk_shapes_safe_scale_f64_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f64_serial_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f64_rvv_(nk_f64_t const *points, nk_size_t count,
                                                                    void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_f64_t const radius = nk_shapes_moments_f64_serial_(points, count, centroid, covariance);
    nk_shapes_pack_f64_serial_(points, count, centroid, covariance, nk_shapes_normalized_scale_f64_serial_(radius),
                               packed);
    return nk_success_k;
}

/** Σ‖xᵢ′‖² of a pack of @c f16 points, a register group per step. */
NUMKONG_INLINE nk_f32_t nk_rmsds_norm_f16_rvv_(void const *packed) {
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)packed)->points;
    nk_size_t axis_stride;
    nk_u16_t const *axes = (nk_u16_t const *)nk_shapes_packed_axes_f16_serial_(packed, &axis_stride);
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t norm_f32m2 = __riscv_vfmv_v_f_f32m2(0, max_vector_length);

    for (int axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
            vector_length = __riscv_vsetvl_e16m1(count - index);
            vfloat32m2_t const values_f32m2 = nk_shapes_load_axis_f16_rvv_(axes + axis * axis_stride + index,
                                                                           vector_length);
            norm_f32m2 = __riscv_vfmacc_vv_f32m2_tu(norm_f32m2, values_f32m2, values_f32m2, vector_length);
        }
    return nk_shapes_sum_lanes_f32m2_rvv_(norm_f32m2, max_vector_length);
}

/** Superposed RMSD of one pair of @c f16 packs with Ga and Gb in @p row_norm and @p column_norm ,
 *  M in @c f32, both frames on the larger unit. */
NUMKONG_INLINE nk_f32_t nk_rmsds_pair_f16_rvv_(void const *row_packed, void const *column_packed, nk_f32_t row_norm,
                                               nk_f32_t column_norm) {
    nk_f32_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f32_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_f32_t factors[2];
    nk_f32_t const unit = nk_shapes_pair_unit_f32_serial_(row_packed, column_packed, factors);
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)row_packed)->points;
    if (!count) return 0;
    nk_size_t axis_stride;
    nk_u16_t const *a_x = (nk_u16_t const *)nk_shapes_packed_axes_f16_serial_(row_packed, &axis_stride);
    nk_u16_t const *b_x = (nk_u16_t const *)nk_shapes_packed_axes_f16_serial_(column_packed, &axis_stride);
    nk_u16_t const *a_y = a_x + axis_stride, *a_z = a_y + axis_stride;
    nk_u16_t const *b_y = b_x + axis_stride, *b_z = b_y + axis_stride;
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t const zero_f32m2 = __riscv_vfmv_v_f_f32m2(0, max_vector_length);
    vfloat32m2_t xx_f32m2 = zero_f32m2, xy_f32m2 = zero_f32m2, xz_f32m2 = zero_f32m2;
    vfloat32m2_t yx_f32m2 = zero_f32m2, yy_f32m2 = zero_f32m2, yz_f32m2 = zero_f32m2;
    vfloat32m2_t zx_f32m2 = zero_f32m2, zy_f32m2 = zero_f32m2, zz_f32m2 = zero_f32m2;

    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(count - index);
        vfloat32m2_t const a_x_f32m2 = nk_shapes_load_axis_f16_rvv_(a_x + index, vector_length);
        vfloat32m2_t const a_y_f32m2 = nk_shapes_load_axis_f16_rvv_(a_y + index, vector_length);
        vfloat32m2_t const a_z_f32m2 = nk_shapes_load_axis_f16_rvv_(a_z + index, vector_length);
        vfloat32m2_t const b_x_f32m2 = nk_shapes_load_axis_f16_rvv_(b_x + index, vector_length);
        vfloat32m2_t const b_y_f32m2 = nk_shapes_load_axis_f16_rvv_(b_y + index, vector_length);
        vfloat32m2_t const b_z_f32m2 = nk_shapes_load_axis_f16_rvv_(b_z + index, vector_length);
        xx_f32m2 = __riscv_vfmacc_vv_f32m2_tu(xx_f32m2, a_x_f32m2, b_x_f32m2, vector_length);
        xy_f32m2 = __riscv_vfmacc_vv_f32m2_tu(xy_f32m2, a_x_f32m2, b_y_f32m2, vector_length);
        xz_f32m2 = __riscv_vfmacc_vv_f32m2_tu(xz_f32m2, a_x_f32m2, b_z_f32m2, vector_length);
        yx_f32m2 = __riscv_vfmacc_vv_f32m2_tu(yx_f32m2, a_y_f32m2, b_x_f32m2, vector_length);
        yy_f32m2 = __riscv_vfmacc_vv_f32m2_tu(yy_f32m2, a_y_f32m2, b_y_f32m2, vector_length);
        yz_f32m2 = __riscv_vfmacc_vv_f32m2_tu(yz_f32m2, a_y_f32m2, b_z_f32m2, vector_length);
        zx_f32m2 = __riscv_vfmacc_vv_f32m2_tu(zx_f32m2, a_z_f32m2, b_x_f32m2, vector_length);
        zy_f32m2 = __riscv_vfmacc_vv_f32m2_tu(zy_f32m2, a_z_f32m2, b_y_f32m2, vector_length);
        zz_f32m2 = __riscv_vfmacc_vv_f32m2_tu(zz_f32m2, a_z_f32m2, b_z_f32m2, vector_length);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f32_t const cross_factor = factors[0] * factors[1];
    nk_f32_t const cross_covariance[9] = {nk_shapes_sum_lanes_f32m2_rvv_(xx_f32m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f32m2_rvv_(xy_f32m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f32m2_rvv_(xz_f32m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f32m2_rvv_(yx_f32m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f32m2_rvv_(yy_f32m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f32m2_rvv_(yz_f32m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f32m2_rvv_(zx_f32m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f32m2_rvv_(zy_f32m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f32m2_rvv_(zz_f32m2, max_vector_length) * cross_factor};
    nk_f32_t const norms_squared = row_norm * factors[0] * factors[0] + column_norm * factors[1] * factors[1];
    nk_f32_t const residual = nk_rmsds_folded_f32_serial_(cross_covariance, norms_squared);
    return unit * nk_sqrt_f32_rvv_(residual / (nk_f32_t)count);
}

/** A register group of @c f32 coordinates widened to f64. */
NUMKONG_INLINE vfloat64m2_t nk_rmsds_load_axis_f32_rvv_(nk_f32_t const *axis, nk_size_t vector_length) {
    return __riscv_vfwcvt_f_f_v_f64m2(__riscv_vle32_v_f32m1(axis, vector_length), vector_length);
}

/** Superposed RMSD of one pair of @c f32 packs: H in @c f64, then the residuals in plain @c f64,
 *  a register group per step. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f32_rvv_(void const *row_packed, void const *column_packed) {
    nk_f64_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f64_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (!count) return 0;
    nk_size_t axis_stride;
    nk_f32_t const *a_x = nk_shapes_packed_axes_f32_serial_(row_packed, &axis_stride);
    nk_f32_t const *b_x = nk_shapes_packed_axes_f32_serial_(column_packed, &axis_stride);
    nk_f32_t const *a_y = a_x + axis_stride, *a_z = a_y + axis_stride;
    nk_f32_t const *b_y = b_x + axis_stride, *b_z = b_y + axis_stride;
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e64m2();
    vfloat64m2_t const zero_f64m2 = __riscv_vfmv_v_f_f64m2(0, max_vector_length);
    vfloat64m2_t xx_f64m2 = zero_f64m2, xy_f64m2 = zero_f64m2, xz_f64m2 = zero_f64m2;
    vfloat64m2_t yx_f64m2 = zero_f64m2, yy_f64m2 = zero_f64m2, yz_f64m2 = zero_f64m2;
    vfloat64m2_t zx_f64m2 = zero_f64m2, zy_f64m2 = zero_f64m2, zz_f64m2 = zero_f64m2;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(count - index);
        vfloat64m2_t const a_x_f64m2 = nk_rmsds_load_axis_f32_rvv_(a_x + index, vector_length);
        vfloat64m2_t const a_y_f64m2 = nk_rmsds_load_axis_f32_rvv_(a_y + index, vector_length);
        vfloat64m2_t const a_z_f64m2 = nk_rmsds_load_axis_f32_rvv_(a_z + index, vector_length);
        vfloat64m2_t const b_x_f64m2 = nk_rmsds_load_axis_f32_rvv_(b_x + index, vector_length);
        vfloat64m2_t const b_y_f64m2 = nk_rmsds_load_axis_f32_rvv_(b_y + index, vector_length);
        vfloat64m2_t const b_z_f64m2 = nk_rmsds_load_axis_f32_rvv_(b_z + index, vector_length);
        xx_f64m2 = __riscv_vfmacc_vv_f64m2_tu(xx_f64m2, b_x_f64m2, a_x_f64m2, vector_length);
        xy_f64m2 = __riscv_vfmacc_vv_f64m2_tu(xy_f64m2, b_x_f64m2, a_y_f64m2, vector_length);
        xz_f64m2 = __riscv_vfmacc_vv_f64m2_tu(xz_f64m2, b_x_f64m2, a_z_f64m2, vector_length);
        yx_f64m2 = __riscv_vfmacc_vv_f64m2_tu(yx_f64m2, b_y_f64m2, a_x_f64m2, vector_length);
        yy_f64m2 = __riscv_vfmacc_vv_f64m2_tu(yy_f64m2, b_y_f64m2, a_y_f64m2, vector_length);
        yz_f64m2 = __riscv_vfmacc_vv_f64m2_tu(yz_f64m2, b_y_f64m2, a_z_f64m2, vector_length);
        zx_f64m2 = __riscv_vfmacc_vv_f64m2_tu(zx_f64m2, b_z_f64m2, a_x_f64m2, vector_length);
        zy_f64m2 = __riscv_vfmacc_vv_f64m2_tu(zy_f64m2, b_z_f64m2, a_y_f64m2, vector_length);
        zz_f64m2 = __riscv_vfmacc_vv_f64m2_tu(zz_f64m2, b_z_f64m2, a_z_f64m2, vector_length);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f64_t const cross_factor = factors[0] * factors[1];
    nk_f64_t const cross_covariance[9] = {nk_shapes_sum_lanes_f64m2_rvv_(xx_f64m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f64m2_rvv_(xy_f64m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f64m2_rvv_(xz_f64m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f64m2_rvv_(yx_f64m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f64m2_rvv_(yy_f64m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f64m2_rvv_(yz_f64m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f64m2_rvv_(zx_f64m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f64m2_rvv_(zy_f64m2, max_vector_length) * cross_factor,
                                          nk_shapes_sum_lanes_f64m2_rvv_(zz_f64m2, max_vector_length) * cross_factor};
    nk_f64_t rotation[9], factored_rotation[9];
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    // The residuals start from the frame on the unit, R or Rᵀ times the other frame's factor
    int const transposed = factors[0] != 1;
    nk_f32_t const *base_x = transposed ? b_x : a_x, *other_x = transposed ? a_x : b_x;
    nk_f32_t const *other_y = other_x + axis_stride, *other_z = other_y + axis_stride;
    for (int cell = 0; cell != 9; ++cell)
        factored_rotation[cell] = (transposed ? rotation[cell % 3 * 3 + cell / 3] : rotation[cell]) *
                                  factors[!transposed];
    vfloat64m2_t sum_f64m2 = zero_f64m2;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(count - index);
        vfloat64m2_t const other_x_f64m2 = nk_rmsds_load_axis_f32_rvv_(other_x + index, vector_length);
        vfloat64m2_t const other_y_f64m2 = nk_rmsds_load_axis_f32_rvv_(other_y + index, vector_length);
        vfloat64m2_t const other_z_f64m2 = nk_rmsds_load_axis_f32_rvv_(other_z + index, vector_length);
        for (int axis = 0; axis != 3; ++axis) {
            vfloat64m2_t residual_f64m2 = nk_rmsds_load_axis_f32_rvv_(base_x + axis * axis_stride + index,
                                                                      vector_length);
            residual_f64m2 = __riscv_vfnmsac_vf_f64m2(residual_f64m2, factored_rotation[axis * 3 + 0], other_x_f64m2,
                                                      vector_length);
            residual_f64m2 = __riscv_vfnmsac_vf_f64m2(residual_f64m2, factored_rotation[axis * 3 + 1], other_y_f64m2,
                                                      vector_length);
            residual_f64m2 = __riscv_vfnmsac_vf_f64m2(residual_f64m2, factored_rotation[axis * 3 + 2], other_z_f64m2,
                                                      vector_length);
            sum_f64m2 = __riscv_vfmacc_vv_f64m2_tu(sum_f64m2, residual_f64m2, residual_f64m2, vector_length);
        }
    }
    return unit * nk_sqrt_f64_rvv_(nk_shapes_sum_lanes_f64m2_rvv_(sum_f64m2, max_vector_length) / (nk_f64_t)count);
}

/** Superposed RMSD of one pair of @c f64 packs, like the @c f32 pair with H and the residuals
 *  compensated, a register per step. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f64_rvv_(void const *row_packed, void const *column_packed) {
    nk_f64_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f64_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (!count) return 0;
    nk_size_t axis_stride;
    nk_f64_t const *a_x = nk_shapes_packed_axes_f64_serial_(row_packed, &axis_stride);
    nk_f64_t const *b_x = nk_shapes_packed_axes_f64_serial_(column_packed, &axis_stride);
    nk_f64_t const *a_y = a_x + axis_stride, *a_z = a_y + axis_stride;
    nk_f64_t const *b_y = b_x + axis_stride, *b_z = b_y + axis_stride;
    vfloat64m1_t const zero_f64m1 = __riscv_vfmv_v_f_f64m1(0, __riscv_vsetvlmax_e64m1());
    vfloat64m1_t xx_f64m1 = zero_f64m1, xy_f64m1 = zero_f64m1, xz_f64m1 = zero_f64m1;
    vfloat64m1_t yx_f64m1 = zero_f64m1, yy_f64m1 = zero_f64m1, yz_f64m1 = zero_f64m1;
    vfloat64m1_t zx_f64m1 = zero_f64m1, zy_f64m1 = zero_f64m1, zz_f64m1 = zero_f64m1;
    vfloat64m1_t xx_error_f64m1 = zero_f64m1, xy_error_f64m1 = zero_f64m1, xz_error_f64m1 = zero_f64m1;
    vfloat64m1_t yx_error_f64m1 = zero_f64m1, yy_error_f64m1 = zero_f64m1, yz_error_f64m1 = zero_f64m1;
    vfloat64m1_t zx_error_f64m1 = zero_f64m1, zy_error_f64m1 = zero_f64m1, zz_error_f64m1 = zero_f64m1;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e64m1(count - index);
        vfloat64m1_t const a_x_f64m1 = __riscv_vle64_v_f64m1(a_x + index, vector_length);
        vfloat64m1_t const a_y_f64m1 = __riscv_vle64_v_f64m1(a_y + index, vector_length);
        vfloat64m1_t const a_z_f64m1 = __riscv_vle64_v_f64m1(a_z + index, vector_length);
        vfloat64m1_t const b_x_f64m1 = __riscv_vle64_v_f64m1(b_x + index, vector_length);
        vfloat64m1_t const b_y_f64m1 = __riscv_vle64_v_f64m1(b_y + index, vector_length);
        vfloat64m1_t const b_z_f64m1 = __riscv_vle64_v_f64m1(b_z + index, vector_length);
        nk_dot2_f64m1_rvv_(&xx_f64m1, &xx_error_f64m1, b_x_f64m1, a_x_f64m1, vector_length);
        nk_dot2_f64m1_rvv_(&xy_f64m1, &xy_error_f64m1, b_x_f64m1, a_y_f64m1, vector_length);
        nk_dot2_f64m1_rvv_(&xz_f64m1, &xz_error_f64m1, b_x_f64m1, a_z_f64m1, vector_length);
        nk_dot2_f64m1_rvv_(&yx_f64m1, &yx_error_f64m1, b_y_f64m1, a_x_f64m1, vector_length);
        nk_dot2_f64m1_rvv_(&yy_f64m1, &yy_error_f64m1, b_y_f64m1, a_y_f64m1, vector_length);
        nk_dot2_f64m1_rvv_(&yz_f64m1, &yz_error_f64m1, b_y_f64m1, a_z_f64m1, vector_length);
        nk_dot2_f64m1_rvv_(&zx_f64m1, &zx_error_f64m1, b_z_f64m1, a_x_f64m1, vector_length);
        nk_dot2_f64m1_rvv_(&zy_f64m1, &zy_error_f64m1, b_z_f64m1, a_y_f64m1, vector_length);
        nk_dot2_f64m1_rvv_(&zz_f64m1, &zz_error_f64m1, b_z_f64m1, a_z_f64m1, vector_length);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f64_t const cross_factor = factors[0] * factors[1];
    nk_f64_t const cross_covariance[9] = {nk_dot_stable_sum_f64m1_rvv_(xx_f64m1, xx_error_f64m1) * cross_factor,
                                          nk_dot_stable_sum_f64m1_rvv_(xy_f64m1, xy_error_f64m1) * cross_factor,
                                          nk_dot_stable_sum_f64m1_rvv_(xz_f64m1, xz_error_f64m1) * cross_factor,
                                          nk_dot_stable_sum_f64m1_rvv_(yx_f64m1, yx_error_f64m1) * cross_factor,
                                          nk_dot_stable_sum_f64m1_rvv_(yy_f64m1, yy_error_f64m1) * cross_factor,
                                          nk_dot_stable_sum_f64m1_rvv_(yz_f64m1, yz_error_f64m1) * cross_factor,
                                          nk_dot_stable_sum_f64m1_rvv_(zx_f64m1, zx_error_f64m1) * cross_factor,
                                          nk_dot_stable_sum_f64m1_rvv_(zy_f64m1, zy_error_f64m1) * cross_factor,
                                          nk_dot_stable_sum_f64m1_rvv_(zz_f64m1, zz_error_f64m1) * cross_factor};
    nk_f64_t rotation[9], factored_rotation[9];
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    // The residuals start from the frame on the unit, R or Rᵀ times the other frame's factor
    int const transposed = factors[0] != 1;
    nk_f64_t const *base_x = transposed ? b_x : a_x, *other_x = transposed ? a_x : b_x;
    nk_f64_t const *other_y = other_x + axis_stride, *other_z = other_y + axis_stride;
    for (int cell = 0; cell != 9; ++cell)
        factored_rotation[cell] = (transposed ? rotation[cell % 3 * 3 + cell / 3] : rotation[cell]) *
                                  factors[!transposed];
    vfloat64m1_t sum_f64m1 = zero_f64m1, compensation_f64m1 = zero_f64m1;
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e64m1(count - index);
        vfloat64m1_t const other_x_f64m1 = __riscv_vle64_v_f64m1(other_x + index, vector_length);
        vfloat64m1_t const other_y_f64m1 = __riscv_vle64_v_f64m1(other_y + index, vector_length);
        vfloat64m1_t const other_z_f64m1 = __riscv_vle64_v_f64m1(other_z + index, vector_length);
        for (int axis = 0; axis != 3; ++axis) {
            vfloat64m1_t residual_f64m1 = __riscv_vle64_v_f64m1(base_x + axis * axis_stride + index, vector_length);
            residual_f64m1 = __riscv_vfnmsac_vf_f64m1(residual_f64m1, factored_rotation[axis * 3 + 0], other_x_f64m1,
                                                      vector_length);
            residual_f64m1 = __riscv_vfnmsac_vf_f64m1(residual_f64m1, factored_rotation[axis * 3 + 1], other_y_f64m1,
                                                      vector_length);
            residual_f64m1 = __riscv_vfnmsac_vf_f64m1(residual_f64m1, factored_rotation[axis * 3 + 2], other_z_f64m1,
                                                      vector_length);
            nk_dot2_f64m1_rvv_(&sum_f64m1, &compensation_f64m1, residual_f64m1, residual_f64m1, vector_length);
        }
    }
    return unit * nk_sqrt_f64_rvv_(nk_dot_stable_sum_f64m1_rvv_(sum_f64m1, compensation_f64m1) / (nk_f64_t)count);
}

/** @copydoc nk_warpingprocrustes_stage_f32_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_stage_f32_rvv_(nk_warpingprocrustes_row_f32_t const *row) {
    for (nk_size_t column = 0, vector_length; column < row->columns; column += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(row->columns - column);
        vfloat32m1_t const diagonal_f32m1 = __riscv_vle32_v_f32m1(row->previous + column, vector_length);
        vfloat32m1_t const up_f32m1 = __riscv_vle32_v_f32m1(row->previous + column + 1, vector_length);
        vbool32_t const takes_diagonal_b32 = __riscv_vmfle_vv_f32m1_b32(diagonal_f32m1, up_f32m1, vector_length);
        vfloat32m1_t const delta_x_f32m1 = __riscv_vfrsub_vf_f32m1(
            __riscv_vle32_v_f32m1(row->moved_x + column, vector_length), row->x, vector_length);
        vfloat32m1_t const delta_y_f32m1 = __riscv_vfrsub_vf_f32m1(
            __riscv_vle32_v_f32m1(row->moved_y + column, vector_length), row->y, vector_length);
        vfloat32m1_t const delta_z_f32m1 = __riscv_vfrsub_vf_f32m1(
            __riscv_vle32_v_f32m1(row->moved_z + column, vector_length), row->z, vector_length);
        __riscv_vse32_v_f32m1(row->staged + column,
                              __riscv_vmerge_vvm_f32m1(up_f32m1, diagonal_f32m1, takes_diagonal_b32, vector_length),
                              vector_length);
        vfloat32m1_t const squares_f32m1 = __riscv_vfadd_vv_f32m1(
            __riscv_vfadd_vv_f32m1(__riscv_vfmul_vv_f32m1(delta_x_f32m1, delta_x_f32m1, vector_length),
                                   __riscv_vfmul_vv_f32m1(delta_y_f32m1, delta_y_f32m1, vector_length), vector_length),
            __riscv_vfmul_vv_f32m1(delta_z_f32m1, delta_z_f32m1, vector_length), vector_length);
        __riscv_vse32_v_f32m1(row->costs + column, squares_f32m1, vector_length);
        __riscv_vse8_v_u8mf4(row->steps + column,
                             __riscv_vmerge_vxm_u8mf4(__riscv_vmv_v_x_u8mf4(nk_alignments_up_k, vector_length),
                                                      nk_alignments_diagonal_k, takes_diagonal_b32, vector_length),
                             vector_length);
    }
}

/** @copydoc nk_warpingprocrustes_search_f64_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_search_f64_rvv_(nk_warpingprocrustes_views_f64_serial_t const *views,
                                                         nk_warpingprocrustes_pair_f64_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_alignments_grid_f64_serial_t grid;
        nk_warpingprocrustes_round_init_f64_serial_(views, pair, round, &grid);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_costs_f64_serial_(views, pair, &grid, row);
            nk_warping_row_init_f64_serial_(&grid, row, 0, pair->columns);
            nk_warping_stage_f64_rvv_(&grid, row, 0, pair->columns);
            nk_warping_sweep_f64_serial_(&grid, row, 0, pair->columns);
        }
        nk_warpingprocrustes_round_finalize_f64_serial_(views, pair, &grid);
    }
}

/** @copydoc nk_warpingprocrustes_search_f32_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_search_f32_rvv_(nk_warpingprocrustes_views_f32_serial_t *views,
                                                         nk_warpingprocrustes_pair_f32_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_warpingprocrustes_round_init_f32_serial_(views, pair, round);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_row_f32_t const staging = nk_warpingprocrustes_row_f32_serial_(views, row);
            nk_warpingprocrustes_stage_f32_rvv_(&staging);
            nk_warping_sweep_f32_serial_(&views->grid, row);
        }
        nk_warpingprocrustes_round_finalize_f32_serial_(views, pair);
    }
}

#if NUMKONG_TARGET_RVV
#if NUMKONG_FAMILY_SHAPES

NUMKONG_API nk_status_t nk_shapes_pack_size_f64_rvv(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f64_rvv(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                               void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                               nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f64_rvv_(points + (nk_size_t)offsets[cloud] * 3,
                                               offsets[cloud + 1] - offsets[cloud],
                                               nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_rvv(nk_f64_t const *points, nk_u32_t const *offsets,
                                                          nk_size_t clouds, void *packed_host, void *packed_device,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f64_rvv_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f32_rvv(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f32_rvv(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                               void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                               nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f32_rvv_(points + (nk_size_t)offsets[cloud] * 3,
                                               offsets[cloud + 1] - offsets[cloud],
                                               nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_rvv(nk_f32_t const *points, nk_u32_t const *offsets,
                                                          nk_size_t clouds, void *packed_host, void *packed_device,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f32_rvv_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f16_rvv(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f16_rvv(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                               void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                               nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f16_rvv_(points + (nk_size_t)offsets[cloud] * 3,
                                               offsets[cloud + 1] - offsets[cloud],
                                               nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_rvv(nk_f16_t const *points, nk_u32_t const *offsets,
                                                          nk_size_t clouds, void *packed_host, void *packed_device,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f16_rvv_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                   nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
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
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_shapes_mutual_f16_t views;
            nk_status_t const status = nk_shapes_mutual_init_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                                         nk_shapes_pack_serial_(b_packed, column),
                                                                         workspace, workspace_bytes, chamfers, &views);
            if (status != nk_success_k) return status;
            // The flips widen the inner cloud into 3 more axes past the 8 of reverse minima
            if (views.outer_count && workspace_bytes < 11 * views.reverse_stride * sizeof(nk_f32_t))
                return nk_unexpected_dimensions_k;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            if (views.outer_count) nk_shapes_chamfer_flips_f16_rvv_(&views, pair_limit, chamfers);
            nk_shapes_best_flip_f32_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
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
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f16_rvv_(nk_shapes_pack_serial_(a_packed, row),
                                               nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f32_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f32_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                   nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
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
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_shapes_mutual_f32_t views;
            nk_status_t const status = nk_shapes_mutual_init_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                                         nk_shapes_pack_serial_(b_packed, column),
                                                                         workspace, workspace_bytes, chamfers, &views);
            if (status != nk_success_k) return status;
            // The flips widen the inner cloud into 3 more axes past the 8 of reverse minima
            if (views.outer_count && workspace_bytes < 11 * views.reverse_stride * sizeof(nk_f64_t))
                return nk_unexpected_dimensions_k;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            if (views.outer_count) nk_shapes_chamfer_flips_f32_rvv_(&views, pair_limit, chamfers);
            nk_shapes_best_flip_f64_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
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
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f32_rvv_(nk_shapes_pack_serial_(a_packed, row),
                                               nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f64_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_rvv(void const *a_host, void const *a_device,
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
            if (nk_shapes_pair_init_f16_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f32_serial_(nk_shapes_wasserstein_procrustes_f16_rvv_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F32_INF;
            if (rotation) nk_shapes_pair_rotation_f16_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_rvv(void const *a_host, void const *a_device,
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
            if (nk_shapes_pair_init_f16_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views)) {
                nk_f32_t const loss = nk_shapes_gromov_wasserstein_f16_rvv_(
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

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_rvv(void const *a_host, void const *a_device,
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
            if (nk_shapes_pair_init_f32_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f64_serial_(nk_shapes_wasserstein_procrustes_f32_rvv_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_rvv(void const *a_host, void const *a_device,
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
            int const opened = nk_shapes_pair_init_f32_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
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
                nk_f64_t const loss = nk_shapes_gromov_wasserstein_f32_rvv_(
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

NUMKONG_API nk_status_t nk_rmsds_packed_f64_rvv(void const *a_host, void const *a_device, void const *b_host,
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
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column)
            results_row[column] = nk_rmsds_pair_f64_rvv_(nk_shapes_pack_serial_(a_packed, row),
                                                         nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f32_rvv(void const *a_host, void const *a_device, void const *b_host,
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
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column)
            results_row[column] = nk_rmsds_pair_f32_rvv_(nk_shapes_pack_serial_(a_packed, row),
                                                         nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_rvv(void const *a_host, void const *a_device, void const *b_host,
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
            row_norms[row - row_begin] = nk_rmsds_norm_f16_rvv_(nk_shapes_pack_serial_(a_packed, row));
        for (nk_size_t column_begin = 0; column_begin < columns; column_begin += nk_rmsds_tile_frames_k) {
            nk_size_t const column_end = column_begin + nk_rmsds_tile_frames_k < columns
                                             ? column_begin + nk_rmsds_tile_frames_k
                                             : columns;
            for (nk_size_t column = column_begin; column != column_end; ++column)
                column_norms[column - column_begin] = nk_rmsds_norm_f16_rvv_(nk_shapes_pack_serial_(b_packed, column));
            nk_size_t const tile_columns = column_end - column_begin;
            for (nk_size_t cell = 0; cell != (row_end - row_begin) * tile_columns; ++cell) {
                nk_size_t const row = row_begin + cell / tile_columns, column = column_begin + cell % tile_columns;
                nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
                results_row[column] = nk_rmsds_pair_f16_rvv_(
                    nk_shapes_pack_serial_(a_packed, row), nk_shapes_pack_serial_(b_packed, column),
                    row_norms[row - row_begin], column_norms[column - column_begin]);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_rvv(nk_size_t row_points, nk_size_t column_points,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_f16_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_rvv(nk_size_t row_points, nk_size_t column_points,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_f32_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;

    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_wassersteinprocrustes_workspace_bytes_f16_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;

    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_wassersteinprocrustes_workspace_bytes_f32_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_gromovwassersteins_workspace_bytes_f16_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_gromovwassersteins_workspace_bytes_f32_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f32_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_rvv(void const *a_host, void const *a_device,
                                                            void const *b_host, void const *b_device, nk_f64_t *results,
                                                            nk_size_t results_stride, nk_size_t rows_begin,
                                                            nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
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
    nk_status_t const status = nk_warpingprocrustes_init_f64_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f64_serial_t pair;
            if (!nk_warpingprocrustes_pair_init_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f64_rvv_(&views, &pair);
            nk_warpingprocrustes_pair_finalize_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_rvv(void const *a_host, void const *a_device,
                                                            void const *b_host, void const *b_device, nk_f64_t *results,
                                                            nk_size_t results_stride, nk_size_t rows_begin,
                                                            nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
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
    nk_status_t const status = nk_warpingprocrustes_init_f64_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f64_serial_t pair;
            if (!nk_warpingprocrustes_pair_init_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f64_rvv_(&views, &pair);
            nk_warpingprocrustes_pair_finalize_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_rvv(void const *a_host, void const *a_device,
                                                            void const *b_host, void const *b_device, nk_f32_t *results,
                                                            nk_size_t results_stride, nk_size_t rows_begin,
                                                            nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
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
    nk_status_t const status = nk_warpingprocrustes_init_f32_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f32_serial_t pair;
            if (!nk_warpingprocrustes_pair_init_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f32_rvv_(&views, &pair);
            nk_warpingprocrustes_pair_finalize_f32_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

#endif // NUMKONG_FAMILY_SHAPES

#endif // NUMKONG_TARGET_RVV

#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVV_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_SHAPES_RVV_H
