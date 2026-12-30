/**
 *  @file include/numkong/shapes/haswell.h
 *  @author Ash Vardanian
 *  @date December 27, 2025
 *  @brief Many-to-many shape distances between 3D point clouds for Haswell, AVX2.
 *
 *  @sa c/numkong/shapes.h
 *
 *  @section shapes_haswell_instructions Key AVX2 Shapes Instructions
 *
 *  @verbatim
 *  Intrinsic               Instruction                     Haswell     Genoa
 *  _mm256_fmadd_ps/pd      VFMADD (YMM, YMM, YMM)          5cy @ p01   4cy @ p01
 *  _mm256_sub_ps/pd        VSUBPS/PD (YMM, YMM, YMM)       3cy @ p1    3cy @ p23
 *  _mm256_min_ps/pd        VMINPS/PD (YMM, YMM, YMM)       3cy @ p1    2cy @ p01
 *  _mm256_cvtph_ps         VCVTPH2PS (YMM, XMM)            6cy @ p1+p5 4cy @ p12+p23
 *  _mm256_cvtps_pd         VCVTPS2PD (YMM, XMM)            5cy @ p0+p5 4cy @ p12+p23
 *  _mm256_cvtps_ph         VCVTPS2PH (XMM, YMM, I8)        5cy @ p01   4cy @ p12+p23
 *  _mm256_blendv_ps        VBLENDVPS (YMM, YMM, YMM, YMM)  2cy @ p015  1cy @ p01
 *  _mm256_shuffle_ps       VSHUFPS (YMM, YMM, YMM, I8)     1cy @ p5    1cy @ p12
 *  _mm256_permute2f128_ps  VPERM2F128 (YMM, YMM, YMM, I8)  3cy @ p5    2cy @ p12
 *  _mm256_sqrt_ps          VSQRTPS (YMM, YMM)              19cy @ p0   15cy @ p01
 *  _mm256_sqrt_pd          VSQRTPD (YMM, YMM)              35cy @ p0   21cy @ p01
 *  @endverbatim
 *
 *  Chamfer and Hausdorff broadcast one outer point against a register of inner points, which sit
 *  contiguous per axis in the pack, and keep one running minimum per axis flip. Haswell issues
 *  VADDPS and VMINPS on port 1 alone, so the squares fold into FMAs that also take port 0. The
 *  last register of a cloud takes an infinite x in its padded lanes, so they never win a minimum.
 *  Chamfer scores both directions in that one sweep, keeping the inner cloud's minima in the
 *  workspace, whose 64-byte strides take full-width stores. Hausdorff runs each direction and stops
 *  once every flip passes the limit, so it reads only the points that decide a pair.
 *
 *  Packing widens xyz triples through F16C or VCVTPS2PD, and narrows each rotated register back
 *  into its axis, measuring the stored points in the same sweep.
 *
 *  The transport kinds run the serial simplex around tile pricing four arcs at a time. Arc costs of
 *  f16 clouds round in fused multiply-adds, the rest unfused in serial's order, and the scalar cost
 *  behind the tree's potentials runs the same lanes, so tree arcs keep a zero reduced cost.
 *  Equal clouds run the serial shortest paths around row relaxing in the same lanes, and a
 *  Gromov-Wasserstein step sums Dx × W in register tiles.
 *
 *  RMSD sums eight @c f16 points per step in f32 lanes, or four @c f32 or @c f64 points in f64
 *  lanes, through the zero padding, and leaves the SVD scalar.
 */
#ifndef NUMKONG_SHAPES_HASWELL_H
#define NUMKONG_SHAPES_HASWELL_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/types.h"              // `nk_f32_t`
#include "numkong/cast/haswell.h"       // `nk_load_f16x8_to_f32x8_haswell_`
#include "numkong/scalar/haswell.h"     // `nk_rsqrt_f32_haswell_`
#include "numkong/shapes/serial.h"      // `nk_shapes_best_flip_f32_serial_`, `nk_shapes_simplex_next_tile_f16_serial_`
#include "numkong/alignments/haswell.h" // `nk_warping_stage_f64_haswell_`
#include "numkong/reduce/haswell.h"     // `nk_reduce_min_f64x4_haswell_`
#include "numkong/dot/haswell.h"        // `nk_dot2_f64x4_haswell_`, `nk_dot_stable_sum_f64x4_haswell_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2"))), apply_to = function)
#pragma STDC FP_CONTRACT OFF // float_control is ignored on WebAssembly, LoongArch and GPUs
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2")
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off) // MSVC keeps no stack for it, and off is its /fp:precise default
#endif

NUMKONG_INLINE nk_f32_t nk_shapes_sqrt_f32_haswell_(nk_f32_t x) { return _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(x))); }
NUMKONG_INLINE nk_f64_t nk_shapes_sqrt_f64_haswell_(nk_f64_t x) { return _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(x))); }

/** AVX2 estimates no double roots, so the exact one divides, as @c nk_f64_rsqrt_haswell does. */
NUMKONG_INLINE nk_f64_t nk_shapes_rsqrt_f64_haswell_(nk_f64_t x) { return 1 / nk_shapes_sqrt_f64_haswell_(x); }

/** Minima of neighboring lanes of @p first and @p second, laid out as VHADDPS lays out sums. */
NUMKONG_INLINE __m256 nk_shapes_neighbor_minima_f32x8_haswell_(__m256 first_f32x8, __m256 second_f32x8) {
    return _mm256_min_ps(_mm256_shuffle_ps(first_f32x8, second_f32x8, 0x88),
                         _mm256_shuffle_ps(first_f32x8, second_f32x8, 0xDD));
}

/** Folds 8 per-flip running minima into one vector holding each flip's minimum in its own lane. */
NUMKONG_INLINE __m256 nk_shapes_flip_minima_f32x8_haswell_(__m256 const *minima_f32x8) {
    __m256 const quads_0123_f32x8 = nk_shapes_neighbor_minima_f32x8_haswell_(
        nk_shapes_neighbor_minima_f32x8_haswell_(minima_f32x8[0], minima_f32x8[1]),
        nk_shapes_neighbor_minima_f32x8_haswell_(minima_f32x8[2], minima_f32x8[3]));
    __m256 const quads_4567_f32x8 = nk_shapes_neighbor_minima_f32x8_haswell_(
        nk_shapes_neighbor_minima_f32x8_haswell_(minima_f32x8[4], minima_f32x8[5]),
        nk_shapes_neighbor_minima_f32x8_haswell_(minima_f32x8[6], minima_f32x8[7]));
    // Each 128-bit half holds 4 flips over its own half of the inner lanes
    return _mm256_min_ps(_mm256_permute2f128_ps(quads_0123_f32x8, quads_4567_f32x8, 0x20),
                         _mm256_permute2f128_ps(quads_0123_f32x8, quads_4567_f32x8, 0x31));
}

/** Folds 4 per-flip running minima into one vector holding each flip's minimum in its own lane. */
NUMKONG_INLINE __m256d nk_shapes_flip_minima_f64x4_haswell_(__m256d const *minima_f64x4) {
    __m256d const pairs_01_f64x4 = _mm256_min_pd(_mm256_unpacklo_pd(minima_f64x4[0], minima_f64x4[1]),
                                                 _mm256_unpackhi_pd(minima_f64x4[0], minima_f64x4[1]));
    __m256d const pairs_23_f64x4 = _mm256_min_pd(_mm256_unpacklo_pd(minima_f64x4[2], minima_f64x4[3]),
                                                 _mm256_unpackhi_pd(minima_f64x4[2], minima_f64x4[3]));
    return _mm256_min_pd(_mm256_permute2f128_pd(pairs_01_f64x4, pairs_23_f64x4, 0x20),
                         _mm256_permute2f128_pd(pairs_01_f64x4, pairs_23_f64x4, 0x31));
}

/** Lowers the running minima of the 8 flips by one outer point's squared distances to 8 inner
 *  points, the difference and the sum of each axis standing for its two signs. */
NUMKONG_INLINE void nk_shapes_lower_nearest_f32x8_haswell_(__m256 outer_x_f32x8, __m256 outer_y_f32x8,
                                                           __m256 outer_z_f32x8, __m256 inner_x_f32x8,
                                                           __m256 inner_y_f32x8, __m256 inner_z_f32x8,
                                                           __m256 *nearest_f32x8) {
    __m256 const minus_x_f32x8 = _mm256_sub_ps(outer_x_f32x8, inner_x_f32x8);
    __m256 const plus_x_f32x8 = _mm256_add_ps(outer_x_f32x8, inner_x_f32x8);
    __m256 const minus_y_f32x8 = _mm256_sub_ps(outer_y_f32x8, inner_y_f32x8);
    __m256 const plus_y_f32x8 = _mm256_add_ps(outer_y_f32x8, inner_y_f32x8);
    __m256 const minus_z_f32x8 = _mm256_sub_ps(outer_z_f32x8, inner_z_f32x8);
    __m256 const plus_z_f32x8 = _mm256_add_ps(outer_z_f32x8, inner_z_f32x8);
    __m256 const minus_xx_f32x8 = _mm256_mul_ps(minus_x_f32x8, minus_x_f32x8);
    __m256 const plus_xx_f32x8 = _mm256_mul_ps(plus_x_f32x8, plus_x_f32x8);
    __m256 const planar_f32x8[4] = {_mm256_fmadd_ps(minus_y_f32x8, minus_y_f32x8, minus_xx_f32x8),
                                    _mm256_fmadd_ps(minus_y_f32x8, minus_y_f32x8, plus_xx_f32x8),
                                    _mm256_fmadd_ps(plus_y_f32x8, plus_y_f32x8, minus_xx_f32x8),
                                    _mm256_fmadd_ps(plus_y_f32x8, plus_y_f32x8, plus_xx_f32x8)};
    for (int flip = 0; flip != 4; ++flip) {
        nearest_f32x8[flip] = _mm256_min_ps(nearest_f32x8[flip],
                                            _mm256_fmadd_ps(minus_z_f32x8, minus_z_f32x8, planar_f32x8[flip]));
        nearest_f32x8[flip + 4] = _mm256_min_ps(nearest_f32x8[flip + 4],
                                                _mm256_fmadd_ps(plus_z_f32x8, plus_z_f32x8, planar_f32x8[flip]));
    }
}

/** @copydoc nk_shapes_lower_nearest_f32x8_haswell_ */
NUMKONG_INLINE void nk_shapes_lower_nearest_f64x4_haswell_(__m256d outer_x_f64x4, __m256d outer_y_f64x4,
                                                           __m256d outer_z_f64x4, __m256d inner_x_f64x4,
                                                           __m256d inner_y_f64x4, __m256d inner_z_f64x4,
                                                           __m256d *nearest_f64x4) {
    __m256d const minus_x_f64x4 = _mm256_sub_pd(outer_x_f64x4, inner_x_f64x4);
    __m256d const plus_x_f64x4 = _mm256_add_pd(outer_x_f64x4, inner_x_f64x4);
    __m256d const minus_y_f64x4 = _mm256_sub_pd(outer_y_f64x4, inner_y_f64x4);
    __m256d const plus_y_f64x4 = _mm256_add_pd(outer_y_f64x4, inner_y_f64x4);
    __m256d const minus_z_f64x4 = _mm256_sub_pd(outer_z_f64x4, inner_z_f64x4);
    __m256d const plus_z_f64x4 = _mm256_add_pd(outer_z_f64x4, inner_z_f64x4);
    __m256d const minus_xx_f64x4 = _mm256_mul_pd(minus_x_f64x4, minus_x_f64x4);
    __m256d const plus_xx_f64x4 = _mm256_mul_pd(plus_x_f64x4, plus_x_f64x4);
    __m256d const planar_f64x4[4] = {_mm256_fmadd_pd(minus_y_f64x4, minus_y_f64x4, minus_xx_f64x4),
                                     _mm256_fmadd_pd(minus_y_f64x4, minus_y_f64x4, plus_xx_f64x4),
                                     _mm256_fmadd_pd(plus_y_f64x4, plus_y_f64x4, minus_xx_f64x4),
                                     _mm256_fmadd_pd(plus_y_f64x4, plus_y_f64x4, plus_xx_f64x4)};
    for (int flip = 0; flip != 4; ++flip) {
        nearest_f64x4[flip] = _mm256_min_pd(nearest_f64x4[flip],
                                            _mm256_fmadd_pd(minus_z_f64x4, minus_z_f64x4, planar_f64x4[flip]));
        nearest_f64x4[flip + 4] = _mm256_min_pd(nearest_f64x4[flip + 4],
                                                _mm256_fmadd_pd(plus_z_f64x4, plus_z_f64x4, planar_f64x4[flip]));
    }
}

/** Lowers the 8 flips' nearest squares as @ref nk_shapes_lower_nearest_f32x8_haswell_ does, and the
 *  same squares into the inner points' @p reverse_minima , 8 axes @p reverse_stride apart. */
NUMKONG_INLINE void nk_shapes_lower_mutual_f32x8_haswell_(__m256 outer_x_f32x8, __m256 outer_y_f32x8,
                                                          __m256 outer_z_f32x8, __m256 inner_x_f32x8,
                                                          __m256 inner_y_f32x8, __m256 inner_z_f32x8,
                                                          __m256 *nearest_f32x8, nk_f32_t *reverse_minima,
                                                          nk_size_t reverse_stride) {
    __m256 const minus_x_f32x8 = _mm256_sub_ps(outer_x_f32x8, inner_x_f32x8);
    __m256 const plus_x_f32x8 = _mm256_add_ps(outer_x_f32x8, inner_x_f32x8);
    __m256 const minus_y_f32x8 = _mm256_sub_ps(outer_y_f32x8, inner_y_f32x8);
    __m256 const plus_y_f32x8 = _mm256_add_ps(outer_y_f32x8, inner_y_f32x8);
    __m256 const minus_z_f32x8 = _mm256_sub_ps(outer_z_f32x8, inner_z_f32x8);
    __m256 const plus_z_f32x8 = _mm256_add_ps(outer_z_f32x8, inner_z_f32x8);
    __m256 const minus_xx_f32x8 = _mm256_mul_ps(minus_x_f32x8, minus_x_f32x8);
    __m256 const plus_xx_f32x8 = _mm256_mul_ps(plus_x_f32x8, plus_x_f32x8);
    __m256 const planar_f32x8[4] = {_mm256_fmadd_ps(minus_y_f32x8, minus_y_f32x8, minus_xx_f32x8),
                                    _mm256_fmadd_ps(minus_y_f32x8, minus_y_f32x8, plus_xx_f32x8),
                                    _mm256_fmadd_ps(plus_y_f32x8, plus_y_f32x8, minus_xx_f32x8),
                                    _mm256_fmadd_ps(plus_y_f32x8, plus_y_f32x8, plus_xx_f32x8)};
    for (int flip = 0; flip != 4; ++flip) {
        __m256 const minus_squares_f32x8 = _mm256_fmadd_ps(minus_z_f32x8, minus_z_f32x8, planar_f32x8[flip]);
        __m256 const plus_squares_f32x8 = _mm256_fmadd_ps(plus_z_f32x8, plus_z_f32x8, planar_f32x8[flip]);
        nk_f32_t *minus_reverse = reverse_minima + flip * reverse_stride;
        nk_f32_t *plus_reverse = minus_reverse + 4 * reverse_stride;
        nearest_f32x8[flip] = _mm256_min_ps(nearest_f32x8[flip], minus_squares_f32x8);
        nearest_f32x8[flip + 4] = _mm256_min_ps(nearest_f32x8[flip + 4], plus_squares_f32x8);
        _mm256_storeu_ps(minus_reverse, _mm256_min_ps(minus_squares_f32x8, _mm256_loadu_ps(minus_reverse)));
        _mm256_storeu_ps(plus_reverse, _mm256_min_ps(plus_squares_f32x8, _mm256_loadu_ps(plus_reverse)));
    }
}

/** @copydoc nk_shapes_lower_mutual_f32x8_haswell_ */
NUMKONG_INLINE void nk_shapes_lower_mutual_f64x4_haswell_(__m256d outer_x_f64x4, __m256d outer_y_f64x4,
                                                          __m256d outer_z_f64x4, __m256d inner_x_f64x4,
                                                          __m256d inner_y_f64x4, __m256d inner_z_f64x4,
                                                          __m256d *nearest_f64x4, nk_f64_t *reverse_minima,
                                                          nk_size_t reverse_stride) {
    __m256d const minus_x_f64x4 = _mm256_sub_pd(outer_x_f64x4, inner_x_f64x4);
    __m256d const plus_x_f64x4 = _mm256_add_pd(outer_x_f64x4, inner_x_f64x4);
    __m256d const minus_y_f64x4 = _mm256_sub_pd(outer_y_f64x4, inner_y_f64x4);
    __m256d const plus_y_f64x4 = _mm256_add_pd(outer_y_f64x4, inner_y_f64x4);
    __m256d const minus_z_f64x4 = _mm256_sub_pd(outer_z_f64x4, inner_z_f64x4);
    __m256d const plus_z_f64x4 = _mm256_add_pd(outer_z_f64x4, inner_z_f64x4);
    __m256d const minus_xx_f64x4 = _mm256_mul_pd(minus_x_f64x4, minus_x_f64x4);
    __m256d const plus_xx_f64x4 = _mm256_mul_pd(plus_x_f64x4, plus_x_f64x4);
    __m256d const planar_f64x4[4] = {_mm256_fmadd_pd(minus_y_f64x4, minus_y_f64x4, minus_xx_f64x4),
                                     _mm256_fmadd_pd(minus_y_f64x4, minus_y_f64x4, plus_xx_f64x4),
                                     _mm256_fmadd_pd(plus_y_f64x4, plus_y_f64x4, minus_xx_f64x4),
                                     _mm256_fmadd_pd(plus_y_f64x4, plus_y_f64x4, plus_xx_f64x4)};
    for (int flip = 0; flip != 4; ++flip) {
        __m256d const minus_squares_f64x4 = _mm256_fmadd_pd(minus_z_f64x4, minus_z_f64x4, planar_f64x4[flip]);
        __m256d const plus_squares_f64x4 = _mm256_fmadd_pd(plus_z_f64x4, plus_z_f64x4, planar_f64x4[flip]);
        nk_f64_t *minus_reverse = reverse_minima + flip * reverse_stride;
        nk_f64_t *plus_reverse = minus_reverse + 4 * reverse_stride;
        nearest_f64x4[flip] = _mm256_min_pd(nearest_f64x4[flip], minus_squares_f64x4);
        nearest_f64x4[flip + 4] = _mm256_min_pd(nearest_f64x4[flip + 4], plus_squares_f64x4);
        _mm256_storeu_pd(minus_reverse, _mm256_min_pd(minus_squares_f64x4, _mm256_loadu_pd(minus_reverse)));
        _mm256_storeu_pd(plus_reverse, _mm256_min_pd(plus_squares_f64x4, _mm256_loadu_pd(plus_reverse)));
    }
}

/** All bits set in the first @p remaining of 8 lanes, to blend or clear the lanes past a cloud. */
NUMKONG_INLINE __m256 nk_shapes_valid_lanes_f32x8_haswell_(nk_size_t remaining) {
    __m256i const remaining_i32x8 = _mm256_set1_epi32(remaining < 8 ? (int)remaining : 8);
    return _mm256_castsi256_ps(_mm256_cmpgt_epi32(remaining_i32x8, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
}

/** All bits set in the first @p remaining of 4 lanes, to blend or clear the lanes past a row. */
NUMKONG_INLINE __m256d nk_shapes_valid_lanes_f64x4_haswell_(nk_size_t remaining) {
    __m256i const remaining_i64x4 = _mm256_set1_epi64x(remaining < 4 ? (long long)remaining : 4);
    return _mm256_castsi256_pd(_mm256_cmpgt_epi64(remaining_i64x4, _mm256_setr_epi64x(0, 1, 2, 3)));
}

/** One outer point's sweep of @c f16 inner points in f32 lanes, 8 at a time, each times
 *  @p inner_factor_f32x8 , the last octuple of a count off the multiple with an infinite x in the
 *  padded lanes @p tail_f32x8 clears. */
NUMKONG_INLINE void nk_shapes_sweep_nearest_f16_haswell_(__m256 outer_x_f32x8, __m256 outer_y_f32x8,
                                                         __m256 outer_z_f32x8, nk_f16_t const *inner_axes,
                                                         nk_size_t inner_stride, nk_size_t inner_count,
                                                         __m256 inner_factor_f32x8, __m256 tail_f32x8,
                                                         __m256 *nearest_f32x8) {
    nk_size_t const octuples_end = inner_count & ~(nk_size_t)7;
    nk_b256_vec_t inner_x_vec, inner_y_vec, inner_z_vec;
    for (nk_size_t inner_index = 0; inner_index != octuples_end; inner_index += 8) {
        nk_load_f16x8_to_f32x8_haswell_(inner_axes + inner_index, &inner_x_vec);
        nk_load_f16x8_to_f32x8_haswell_(inner_axes + inner_stride + inner_index, &inner_y_vec);
        nk_load_f16x8_to_f32x8_haswell_(inner_axes + 2 * inner_stride + inner_index, &inner_z_vec);
        nk_shapes_lower_nearest_f32x8_haswell_(outer_x_f32x8, outer_y_f32x8, outer_z_f32x8,
                                               _mm256_mul_ps(inner_x_vec.ymm_ps, inner_factor_f32x8),
                                               _mm256_mul_ps(inner_y_vec.ymm_ps, inner_factor_f32x8),
                                               _mm256_mul_ps(inner_z_vec.ymm_ps, inner_factor_f32x8), nearest_f32x8);
    }
    if (octuples_end == inner_count) return;
    nk_load_f16x8_to_f32x8_haswell_(inner_axes + octuples_end, &inner_x_vec);
    nk_load_f16x8_to_f32x8_haswell_(inner_axes + inner_stride + octuples_end, &inner_y_vec);
    nk_load_f16x8_to_f32x8_haswell_(inner_axes + 2 * inner_stride + octuples_end, &inner_z_vec);
    nk_shapes_lower_nearest_f32x8_haswell_(
        outer_x_f32x8, outer_y_f32x8, outer_z_f32x8,
        _mm256_blendv_ps(_mm256_set1_ps(NUMKONG_F32_INF), _mm256_mul_ps(inner_x_vec.ymm_ps, inner_factor_f32x8),
                         tail_f32x8),
        _mm256_mul_ps(inner_y_vec.ymm_ps, inner_factor_f32x8), _mm256_mul_ps(inner_z_vec.ymm_ps, inner_factor_f32x8),
        nearest_f32x8);
}

/** @ref nk_shapes_sweep_nearest_f16_haswell_ over the views' inner points, that also lowers their
 *  reverse minima. */
NUMKONG_INLINE void nk_shapes_sweep_mutual_f16_haswell_(__m256 outer_x_f32x8, __m256 outer_y_f32x8,
                                                        __m256 outer_z_f32x8, nk_shapes_mutual_f16_t const *views,
                                                        __m256 tail_f32x8, __m256 *nearest_f32x8) {
    nk_f16_t const *inner_axes = views->inner_axes;
    nk_size_t const inner_stride = views->inner_stride, inner_count = views->inner_count;
    nk_size_t const octuples_end = inner_count & ~(nk_size_t)7;
    __m256 const inner_factor_f32x8 = _mm256_set1_ps(views->inner_factor);
    nk_b256_vec_t inner_x_vec, inner_y_vec, inner_z_vec;
    for (nk_size_t inner_index = 0; inner_index != octuples_end; inner_index += 8) {
        nk_load_f16x8_to_f32x8_haswell_(inner_axes + inner_index, &inner_x_vec);
        nk_load_f16x8_to_f32x8_haswell_(inner_axes + inner_stride + inner_index, &inner_y_vec);
        nk_load_f16x8_to_f32x8_haswell_(inner_axes + 2 * inner_stride + inner_index, &inner_z_vec);
        nk_shapes_lower_mutual_f32x8_haswell_(outer_x_f32x8, outer_y_f32x8, outer_z_f32x8,
                                              _mm256_mul_ps(inner_x_vec.ymm_ps, inner_factor_f32x8),
                                              _mm256_mul_ps(inner_y_vec.ymm_ps, inner_factor_f32x8),
                                              _mm256_mul_ps(inner_z_vec.ymm_ps, inner_factor_f32x8), nearest_f32x8,
                                              views->reverse_minima + inner_index, views->reverse_stride);
    }
    if (octuples_end == inner_count) return;
    nk_load_f16x8_to_f32x8_haswell_(inner_axes + octuples_end, &inner_x_vec);
    nk_load_f16x8_to_f32x8_haswell_(inner_axes + inner_stride + octuples_end, &inner_y_vec);
    nk_load_f16x8_to_f32x8_haswell_(inner_axes + 2 * inner_stride + octuples_end, &inner_z_vec);
    nk_shapes_lower_mutual_f32x8_haswell_(
        outer_x_f32x8, outer_y_f32x8, outer_z_f32x8,
        _mm256_blendv_ps(_mm256_set1_ps(NUMKONG_F32_INF), _mm256_mul_ps(inner_x_vec.ymm_ps, inner_factor_f32x8),
                         tail_f32x8),
        _mm256_mul_ps(inner_y_vec.ymm_ps, inner_factor_f32x8), _mm256_mul_ps(inner_z_vec.ymm_ps, inner_factor_f32x8),
        nearest_f32x8, views->reverse_minima + octuples_end, views->reverse_stride);
}

/** Loads 4 @c f32 coordinates into f64 lanes, times @p factor_f64x4 . */
NUMKONG_INLINE __m256d nk_shapes_load_f32x4_to_f64x4_haswell_(nk_f32_t const *coordinates, __m256d factor_f64x4) {
    return _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(coordinates)), factor_f64x4);
}

/** One outer point's sweep of @c f32 inner points in f64 lanes, 4 at a time, each times
 *  @p inner_factor_f64x4 , the last quadruple of a count off the multiple with an infinite x in the
 *  padded lanes @p tail_f64x4 clears. */
NUMKONG_INLINE void nk_shapes_sweep_nearest_f32_haswell_(__m256d outer_x_f64x4, __m256d outer_y_f64x4,
                                                         __m256d outer_z_f64x4, nk_f32_t const *inner_axes,
                                                         nk_size_t inner_stride, nk_size_t inner_count,
                                                         __m256d inner_factor_f64x4, __m256d tail_f64x4,
                                                         __m256d *nearest_f64x4) {
    nk_size_t const quadruples_end = inner_count & ~(nk_size_t)3;
    for (nk_size_t inner_index = 0; inner_index != quadruples_end; inner_index += 4)
        nk_shapes_lower_nearest_f64x4_haswell_(
            outer_x_f64x4, outer_y_f64x4, outer_z_f64x4,
            nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + inner_index, inner_factor_f64x4),
            nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + inner_stride + inner_index, inner_factor_f64x4),
            nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + 2 * inner_stride + inner_index, inner_factor_f64x4),
            nearest_f64x4);
    if (quadruples_end == inner_count) return;
    nk_shapes_lower_nearest_f64x4_haswell_(
        outer_x_f64x4, outer_y_f64x4, outer_z_f64x4,
        _mm256_blendv_pd(_mm256_set1_pd(NUMKONG_F64_INF),
                         nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + quadruples_end, inner_factor_f64x4),
                         tail_f64x4),
        nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + inner_stride + quadruples_end, inner_factor_f64x4),
        nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + 2 * inner_stride + quadruples_end, inner_factor_f64x4),
        nearest_f64x4);
}

/** @ref nk_shapes_sweep_nearest_f32_haswell_ over the views' inner points, that also lowers their
 *  reverse minima. */
NUMKONG_INLINE void nk_shapes_sweep_mutual_f32_haswell_(__m256d outer_x_f64x4, __m256d outer_y_f64x4,
                                                        __m256d outer_z_f64x4, nk_shapes_mutual_f32_t const *views,
                                                        __m256d tail_f64x4, __m256d *nearest_f64x4) {
    nk_f32_t const *inner_axes = views->inner_axes;
    nk_size_t const inner_stride = views->inner_stride, inner_count = views->inner_count;
    nk_size_t const quadruples_end = inner_count & ~(nk_size_t)3;
    __m256d const factor_f64x4 = _mm256_set1_pd(views->inner_factor);
    for (nk_size_t inner_index = 0; inner_index != quadruples_end; inner_index += 4)
        nk_shapes_lower_mutual_f64x4_haswell_(
            outer_x_f64x4, outer_y_f64x4, outer_z_f64x4,
            nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + inner_index, factor_f64x4),
            nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + inner_stride + inner_index, factor_f64x4),
            nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + 2 * inner_stride + inner_index, factor_f64x4),
            nearest_f64x4, views->reverse_minima + inner_index, views->reverse_stride);
    if (quadruples_end == inner_count) return;
    nk_shapes_lower_mutual_f64x4_haswell_(
        outer_x_f64x4, outer_y_f64x4, outer_z_f64x4,
        _mm256_blendv_pd(_mm256_set1_pd(NUMKONG_F64_INF),
                         nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + quadruples_end, factor_f64x4), tail_f64x4),
        nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + inner_stride + quadruples_end, factor_f64x4),
        nk_shapes_load_f32x4_to_f64x4_haswell_(inner_axes + 2 * inner_stride + quadruples_end, factor_f64x4),
        nearest_f64x4, views->reverse_minima + quadruples_end, views->reverse_stride);
}

/** The roots of @p count reverse minima summed, @p tail_f32x8 clearing padded infinities. */
NUMKONG_INLINE nk_f32_t nk_shapes_reverse_sum_f32_haswell_(nk_f32_t const *reverse, nk_size_t count,
                                                           __m256 tail_f32x8) {
    nk_size_t const octuples_end = count & ~(nk_size_t)7;
    __m256 sum_f32x8 = _mm256_setzero_ps();
    for (nk_size_t index = 0; index != octuples_end; index += 8)
        sum_f32x8 = _mm256_add_ps(sum_f32x8, _mm256_sqrt_ps(_mm256_loadu_ps(reverse + index)));
    if (octuples_end != count)
        sum_f32x8 = _mm256_add_ps(sum_f32x8,
                                  _mm256_and_ps(tail_f32x8, _mm256_sqrt_ps(_mm256_loadu_ps(reverse + octuples_end))));
    return nk_reduce_add_f32x8_haswell_(sum_f32x8);
}

/** The roots of @p count reverse minima summed, @p tail_f64x4 clearing padded infinities. */
NUMKONG_INLINE nk_f64_t nk_shapes_reverse_sum_f64_haswell_(nk_f64_t const *reverse, nk_size_t count,
                                                           __m256d tail_f64x4) {
    nk_size_t const quadruples_end = count & ~(nk_size_t)3;
    __m256d sum_f64x4 = _mm256_setzero_pd();
    for (nk_size_t index = 0; index != quadruples_end; index += 4)
        sum_f64x4 = _mm256_add_pd(sum_f64x4, _mm256_sqrt_pd(_mm256_loadu_pd(reverse + index)));
    if (quadruples_end != count)
        sum_f64x4 = _mm256_add_pd(sum_f64x4,
                                  _mm256_and_pd(tail_f64x4, _mm256_sqrt_pd(_mm256_loadu_pd(reverse + quadruples_end))));
    return nk_reduce_add_f64x4_haswell_(sum_f64x4);
}

/** Fused Chamfer flips of the @c f16 pair @p views opened, in f32 lanes on the pair's unit: each
 *  outer point's sweep lowers its own minima and the inner points' reverse ones, and the 8 sums
 *  stay in one register. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f16_haswell_(nk_shapes_mutual_f16_t const *views, nk_f32_t limit,
                                                         nk_f32_t *chamfers) {
    __m256 const infinity_f32x8 = _mm256_set1_ps(NUMKONG_F32_INF);
    for (nk_size_t index = 0; index < 8 * views->reverse_stride; index += 8)
        _mm256_storeu_ps(views->reverse_minima + index, infinity_f32x8);
    __m256 const tail_f32x8 = nk_shapes_valid_lanes_f32x8_haswell_(views->inner_count & 7);
    __m256 const outer_factor_f32x8 = _mm256_set1_ps(views->outer_factor);
    nk_f32_t const outer_points = (nk_f32_t)views->outer_count, inner_points = (nk_f32_t)views->inner_count;
    nk_f32_t const unit_limit = limit / views->unit;
    __m256 const threshold_f32x8 = _mm256_set1_ps(2 * unit_limit * outer_points);
    __m256 sums_f32x8 = _mm256_setzero_ps(), nearest_f32x8[8];
    nk_f32_t sums[8], reverse_sums[8];
    for (nk_size_t outer_index = 0; outer_index != views->outer_count; ++outer_index) {
        nk_f16_t const *outer_point = views->outer_axes + outer_index;
        __m256 const outer_x_f32x8 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_set1_epi16(*(nk_i16_t const *)outer_point)),
                                                   outer_factor_f32x8);
        __m256 const outer_y_f32x8 = _mm256_mul_ps(
            _mm256_cvtph_ps(_mm_set1_epi16(*(nk_i16_t const *)(outer_point + views->outer_stride))),
            outer_factor_f32x8);
        __m256 const outer_z_f32x8 = _mm256_mul_ps(
            _mm256_cvtph_ps(_mm_set1_epi16(*(nk_i16_t const *)(outer_point + 2 * views->outer_stride))),
            outer_factor_f32x8);
        for (int flip = 0; flip != 8; ++flip) nearest_f32x8[flip] = infinity_f32x8;
        nk_shapes_sweep_mutual_f16_haswell_(outer_x_f32x8, outer_y_f32x8, outer_z_f32x8, views, tail_f32x8,
                                            nearest_f32x8);
        sums_f32x8 = _mm256_add_ps(sums_f32x8, _mm256_sqrt_ps(nk_shapes_flip_minima_f32x8_haswell_(nearest_f32x8)));
        if (_mm256_movemask_ps(_mm256_cmp_ps(sums_f32x8, threshold_f32x8, _CMP_GT_OQ)) == 0xFF) {
            _mm256_storeu_ps(sums, sums_f32x8);
            if (nk_shapes_mutual_past_limit_f32_serial_(sums, outer_points, unit_limit, views->unit, chamfers)) return;
        }
    }
    for (int flip = 0; flip != 8; ++flip)
        reverse_sums[flip] = nk_shapes_reverse_sum_f32_haswell_(views->reverse_minima + flip * views->reverse_stride,
                                                                views->inner_count, tail_f32x8);
    __m256 const outer_mean_f32x8 = _mm256_div_ps(sums_f32x8, _mm256_set1_ps(outer_points));
    __m256 const inner_mean_f32x8 = _mm256_div_ps(_mm256_loadu_ps(reverse_sums), _mm256_set1_ps(inner_points));
    _mm256_storeu_ps(
        chamfers, _mm256_mul_ps(_mm256_add_ps(outer_mean_f32x8, inner_mean_f32x8), _mm256_set1_ps(0.5f * views->unit)));
}

/** Hausdorff flips of @c f16 packs in f32 lanes on the pair's unit: a pair stops once every flip's
 *  farthest square passes @p limit , whose square rounds, so the distance confirms it. */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f16_haswell_(void const *row_packed, void const *column_packed,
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
    __m256 const row_tail_f32x8 = nk_shapes_valid_lanes_f32x8_haswell_(rows & 7);
    __m256 const column_tail_f32x8 = nk_shapes_valid_lanes_f32x8_haswell_(columns & 7);
    __m256 const infinity_f32x8 = _mm256_set1_ps(NUMKONG_F32_INF);
    __m256 const limit_squared_f32x8 = _mm256_set1_ps(limit * limit);
    __m256 farthest_f32x8 = _mm256_setzero_ps(), nearest_f32x8[8];
    int rejected = 0;
    for (int direction = 0; direction != 2 && !rejected; ++direction) {
        nk_f16_t const *outer_axes = direction ? column_axes : row_axes,
                       *inner_axes = direction ? row_axes : column_axes;
        nk_size_t const outer_stride = direction ? column_stride : row_stride;
        nk_size_t const inner_stride = direction ? row_stride : column_stride;
        nk_size_t const outer_count = direction ? columns : rows, inner_count = direction ? rows : columns;
        __m256 const tail_f32x8 = direction ? row_tail_f32x8 : column_tail_f32x8;
        __m256 const outer_factor_f32x8 = _mm256_set1_ps(factors[direction]);
        __m256 const inner_factor_f32x8 = _mm256_set1_ps(factors[!direction]);
        for (nk_size_t outer_index = 0; outer_index != outer_count && !rejected; ++outer_index) {
            nk_f16_t const *outer_point = outer_axes + outer_index;
            __m256 const outer_x_f32x8 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_set1_epi16(*(nk_i16_t const *)outer_point)),
                                                       outer_factor_f32x8);
            __m256 const outer_y_f32x8 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_set1_epi16(*(nk_i16_t const *)(outer_point + outer_stride))), outer_factor_f32x8);
            __m256 const outer_z_f32x8 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_set1_epi16(*(nk_i16_t const *)(outer_point + 2 * outer_stride))),
                outer_factor_f32x8);
            for (int flip = 0; flip != 8; ++flip) nearest_f32x8[flip] = infinity_f32x8;
            nk_shapes_sweep_nearest_f16_haswell_(outer_x_f32x8, outer_y_f32x8, outer_z_f32x8, inner_axes, inner_stride,
                                                 inner_count, inner_factor_f32x8, tail_f32x8, nearest_f32x8);
            farthest_f32x8 = _mm256_max_ps(farthest_f32x8, nk_shapes_flip_minima_f32x8_haswell_(nearest_f32x8));
            if (_mm256_movemask_ps(_mm256_cmp_ps(farthest_f32x8, limit_squared_f32x8, _CMP_GT_OQ)) == 0xFF)
                rejected = nk_shapes_sqrt_f32_haswell_(nk_reduce_min_f32x8_haswell_(farthest_f32x8)) > limit;
        }
    }
    _mm256_storeu_ps(hausdorffs, _mm256_mul_ps(_mm256_sqrt_ps(farthest_f32x8), _mm256_set1_ps(unit)));
}

/** Fused Chamfer flips of the @c f32 pair @p views opened, in f64 lanes on the pair's unit,
 *  reductions in two registers of 4 flips. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f32_haswell_(nk_shapes_mutual_f32_t const *views, nk_f64_t limit,
                                                         nk_f64_t *chamfers) {
    __m256d const infinity_f64x4 = _mm256_set1_pd(NUMKONG_F64_INF);
    for (nk_size_t index = 0; index < 8 * views->reverse_stride; index += 4)
        _mm256_storeu_pd(views->reverse_minima + index, infinity_f64x4);
    __m256d const tail_f64x4 = nk_shapes_valid_lanes_f64x4_haswell_(views->inner_count & 3);
    nk_f64_t const outer_points = (nk_f64_t)views->outer_count, inner_points = (nk_f64_t)views->inner_count;
    nk_f64_t const unit_limit = limit / views->unit;
    __m256d const threshold_f64x4 = _mm256_set1_pd(2 * unit_limit * outer_points);
    __m256d sums_f64x4[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()}, nearest_f64x4[8];
    nk_f64_t sums[8], reverse_sums[8];
    for (nk_size_t outer_index = 0; outer_index != views->outer_count; ++outer_index) {
        nk_f32_t const *outer_point = views->outer_axes + outer_index;
        __m256d const outer_x_f64x4 = _mm256_set1_pd(outer_point[0] * views->outer_factor);
        __m256d const outer_y_f64x4 = _mm256_set1_pd(outer_point[views->outer_stride] * views->outer_factor);
        __m256d const outer_z_f64x4 = _mm256_set1_pd(outer_point[2 * views->outer_stride] * views->outer_factor);
        for (int flip = 0; flip != 8; ++flip) nearest_f64x4[flip] = infinity_f64x4;
        nk_shapes_sweep_mutual_f32_haswell_(outer_x_f64x4, outer_y_f64x4, outer_z_f64x4, views, tail_f64x4,
                                            nearest_f64x4);
        for (int half = 0; half != 2; ++half)
            sums_f64x4[half] = _mm256_add_pd(
                sums_f64x4[half], _mm256_sqrt_pd(nk_shapes_flip_minima_f64x4_haswell_(nearest_f64x4 + 4 * half)));
        if ((_mm256_movemask_pd(_mm256_cmp_pd(sums_f64x4[0], threshold_f64x4, _CMP_GT_OQ)) &
             _mm256_movemask_pd(_mm256_cmp_pd(sums_f64x4[1], threshold_f64x4, _CMP_GT_OQ))) == 0xF) {
            _mm256_storeu_pd(sums, sums_f64x4[0]), _mm256_storeu_pd(sums + 4, sums_f64x4[1]);
            if (nk_shapes_mutual_past_limit_f64_serial_(sums, outer_points, unit_limit, views->unit, chamfers)) return;
        }
    }
    for (int flip = 0; flip != 8; ++flip)
        reverse_sums[flip] = nk_shapes_reverse_sum_f64_haswell_(views->reverse_minima + flip * views->reverse_stride,
                                                                views->inner_count, tail_f64x4);
    for (int half = 0; half != 2; ++half) {
        __m256d const outer_mean_f64x4 = _mm256_div_pd(sums_f64x4[half], _mm256_set1_pd(outer_points));
        __m256d const inner_mean_f64x4 = _mm256_div_pd(_mm256_loadu_pd(reverse_sums + 4 * half),
                                                       _mm256_set1_pd(inner_points));
        _mm256_storeu_pd(chamfers + 4 * half, _mm256_mul_pd(_mm256_add_pd(outer_mean_f64x4, inner_mean_f64x4),
                                                            _mm256_set1_pd(0.5 * views->unit)));
    }
}

/** Hausdorff flips of @c f32 packs in f64 lanes, stopping as the @c f16 pair does. */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f32_haswell_(void const *row_packed, void const *column_packed,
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
    __m256d const row_tail_f64x4 = nk_shapes_valid_lanes_f64x4_haswell_(rows & 3);
    __m256d const column_tail_f64x4 = nk_shapes_valid_lanes_f64x4_haswell_(columns & 3);
    __m256d const infinity_f64x4 = _mm256_set1_pd(NUMKONG_F64_INF);
    __m256d const limit_squared_f64x4 = _mm256_set1_pd(limit * limit);
    __m256d farthest_f64x4[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()}, nearest_f64x4[8];
    int rejected = 0;
    for (int direction = 0; direction != 2 && !rejected; ++direction) {
        nk_f32_t const *outer_axes = direction ? column_axes : row_axes,
                       *inner_axes = direction ? row_axes : column_axes;
        nk_size_t const outer_stride = direction ? column_stride : row_stride;
        nk_size_t const inner_stride = direction ? row_stride : column_stride;
        nk_size_t const outer_count = direction ? columns : rows, inner_count = direction ? rows : columns;
        __m256d const tail_f64x4 = direction ? row_tail_f64x4 : column_tail_f64x4;
        nk_f64_t const outer_factor = factors[direction];
        __m256d const inner_factor_f64x4 = _mm256_set1_pd(factors[!direction]);
        for (nk_size_t outer_index = 0; outer_index != outer_count && !rejected; ++outer_index) {
            nk_f32_t const *outer_point = outer_axes + outer_index;
            for (int flip = 0; flip != 8; ++flip) nearest_f64x4[flip] = infinity_f64x4;
            nk_shapes_sweep_nearest_f32_haswell_(
                _mm256_set1_pd(outer_point[0] * outer_factor), _mm256_set1_pd(outer_point[outer_stride] * outer_factor),
                _mm256_set1_pd(outer_point[2 * outer_stride] * outer_factor), inner_axes, inner_stride, inner_count,
                inner_factor_f64x4, tail_f64x4, nearest_f64x4);
            for (int half = 0; half != 2; ++half)
                farthest_f64x4[half] = _mm256_max_pd(farthest_f64x4[half],
                                                     nk_shapes_flip_minima_f64x4_haswell_(nearest_f64x4 + 4 * half));
            if ((_mm256_movemask_pd(_mm256_cmp_pd(farthest_f64x4[0], limit_squared_f64x4, _CMP_GT_OQ)) &
                 _mm256_movemask_pd(_mm256_cmp_pd(farthest_f64x4[1], limit_squared_f64x4, _CMP_GT_OQ))) == 0xF)
                rejected = nk_shapes_sqrt_f64_haswell_(nk_reduce_min_f64x4_haswell_(
                               _mm256_min_pd(farthest_f64x4[0], farthest_f64x4[1]))) > limit;
        }
    }
    _mm256_storeu_pd(hausdorffs, _mm256_mul_pd(_mm256_sqrt_pd(farthest_f64x4[0]), _mm256_set1_pd(unit)));
    _mm256_storeu_pd(hausdorffs + 4, _mm256_mul_pd(_mm256_sqrt_pd(farthest_f64x4[1]), _mm256_set1_pd(unit)));
}

/** Squared distances from a broadcast row point in fused multiply-adds, which also serve single
 *  arcs, so that tree arcs keep a zero reduced cost. */
NUMKONG_INLINE __m128 nk_shapes_point_costs_f32x4_haswell_(__m128 row_x_f32x4, __m128 row_y_f32x4, __m128 row_z_f32x4,
                                                           __m128 column_x_f32x4, __m128 column_y_f32x4,
                                                           __m128 column_z_f32x4) {
    __m128 const delta_x_f32x4 = _mm_sub_ps(row_x_f32x4, column_x_f32x4);
    __m128 const delta_y_f32x4 = _mm_sub_ps(row_y_f32x4, column_y_f32x4);
    __m128 const delta_z_f32x4 = _mm_sub_ps(row_z_f32x4, column_z_f32x4);
    return _mm_fmadd_ps(delta_z_f32x4, delta_z_f32x4,
                        _mm_fmadd_ps(delta_y_f32x4, delta_y_f32x4, _mm_mul_ps(delta_x_f32x4, delta_x_f32x4)));
}

NUMKONG_INLINE nk_f32_t nk_shapes_point_cost_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views, nk_size_t row,
                                                          nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    return _mm_cvtss_f32(nk_shapes_point_costs_f32x4_haswell_(
        _mm_set1_ps(row_points[row]), _mm_set1_ps(row_points[stride + row]), _mm_set1_ps(row_points[2 * stride + row]),
        _mm_set1_ps(rotated_points[column]), _mm_set1_ps(rotated_points[stride + column]),
        _mm_set1_ps(rotated_points[2 * stride + column])));
}

/** All bits set in the first @p remaining of 4 lanes, to blend or clear the lanes past a row. */
NUMKONG_INLINE __m256i nk_shapes_valid_lanes_i64x4_haswell_(nk_size_t remaining) {
    __m256i const remaining_i64x4 = _mm256_set1_epi64x(remaining < 4 ? (long long)remaining : 4);
    return _mm256_cmpgt_epi64(remaining_i64x4, _mm256_setr_epi64x(0, 1, 2, 3));
}

/** Four F32 costs on an f16 pair's grid, as @c nk_shapes_fixed_cost_f16_serial_ moves one: capped,
 *  then each mantissa shifted left, then right, by its exponent field plus the grid's exponent, one
 *  of the two counts being zero. */
NUMKONG_INLINE __m256i nk_shapes_fixed_costs_f32x4_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                            __m128 costs_f32x4) {
    // A mantissa's last bit is 150 below its exponent field
    int const shift = nk_f32_exponent_serial_(views->cost_scale) - 150;
    __m128i const bits_u32x4 = _mm_castps_si128(_mm_min_ps(costs_f32x4, _mm_set1_ps(views->cost_cap)));
    __m128i const normal_u32x4 = _mm_cmpgt_epi32(bits_u32x4, _mm_set1_epi32(0x7FFFFF));
    __m128i const mantissas_u32x4 = _mm_and_si128(
        normal_u32x4, _mm_or_si128(_mm_and_si128(bits_u32x4, _mm_set1_epi32(0x7FFFFF)), _mm_set1_epi32(0x800000)));
    __m128i const shifts_i32x4 = _mm_add_epi32(_mm_srli_epi32(bits_u32x4, 23), _mm_set1_epi32(shift));
    __m128i const left_u32x4 = _mm_max_epi32(shifts_i32x4, _mm_setzero_si128());
    __m128i const right_u32x4 = _mm_sub_epi32(left_u32x4, shifts_i32x4);
    return _mm256_srlv_epi64(
        _mm256_sllv_epi64(_mm256_cvtepu32_epi64(mantissas_u32x4), _mm256_cvtepu32_epi64(left_u32x4)),
        _mm256_cvtepu32_epi64(right_u32x4));
}

/** Keeps the first of four reduced costs from @p column that beats the running least. */
NUMKONG_INLINE void nk_shapes_keep_least_i64x4_haswell_(__m256i reduced_i64x4, nk_size_t row, nk_size_t column,
                                                        __m256i *least_i64x4, nk_i64_t *entering_cost,
                                                        nk_size_t *entering_row, nk_size_t *entering_column) {
    if (!_mm256_movemask_epi8(_mm256_cmpgt_epi64(*least_i64x4, reduced_i64x4))) return;
    *entering_cost = nk_reduce_min_i64x4_haswell_(reduced_i64x4);
    *least_i64x4 = _mm256_set1_epi64x(*entering_cost);
    int const equal_bytes = _mm256_movemask_epi8(_mm256_cmpeq_epi64(reduced_i64x4, *least_i64x4));
    *entering_row = row, *entering_column = column + _tzcnt_u32((unsigned int)equal_bytes) / 8;
}

/** Relaxes 4 of an assignment's columns from @p column through its @c row, given their costs on the
 *  pair's grid, like @c nk_shapes_relax_row_f16_serial_, keeping the least open distance and its
 *  column per lane. Lanes past the last column read neighboring workspace and store it back. */
NUMKONG_INLINE void nk_shapes_relax_i64x4_haswell_(nk_shapes_assignment_f16_serial_t *assignment, nk_size_t column,
                                                   __m256i costs_i64x4, __m256i *nearest_i64x4,
                                                   __m256i *nearest_columns_u64x4) {
    __m256i const valid_i64x4 = nk_shapes_valid_lanes_i64x4_haswell_(assignment->points - column);
    __m256i const reduced_i64x4 = _mm256_sub_epi64(
        _mm256_sub_epi64(costs_i64x4, _mm256_set1_epi64x(assignment->row_potentials[assignment->row])),
        _mm256_loadu_si256((__m256i const *)(assignment->column_potentials + column)));
    __m256i const closed_i64x4 = _mm256_loadu_si256((__m256i const *)(assignment->closed + column));
    __m256i const positive_i64x4 = _mm256_and_si256(reduced_i64x4,
                                                    _mm256_cmpgt_epi64(reduced_i64x4, _mm256_setzero_si256()));
    __m256i const reached_i64x4 = _mm256_add_epi64(
        _mm256_add_epi64(_mm256_set1_epi64x(assignment->base), positive_i64x4), closed_i64x4);
    nk_i64_t *distances = assignment->distances + column;
    __m256i const last_i64x4 = _mm256_loadu_si256((__m256i const *)distances);
    __m256i const nearer_i64x4 = _mm256_and_si256(valid_i64x4, _mm256_cmpgt_epi64(last_i64x4, reached_i64x4));
    __m256i const distances_i64x4 = _mm256_blendv_epi8(last_i64x4, reached_i64x4, nearer_i64x4);
    nk_u64_t *reached_from = assignment->reached_from + column;
    _mm256_storeu_si256((__m256i *)distances, distances_i64x4);
    _mm256_storeu_si256((__m256i *)reached_from,
                        _mm256_blendv_epi8(_mm256_loadu_si256((__m256i const *)reached_from),
                                           _mm256_set1_epi64x((long long)assignment->row), nearer_i64x4));
    __m256i const open_i64x4 = _mm256_add_epi64(distances_i64x4, closed_i64x4);
    __m256i const least_i64x4 = _mm256_and_si256(valid_i64x4, _mm256_cmpgt_epi64(*nearest_i64x4, open_i64x4));
    __m256i const columns_u64x4 = _mm256_add_epi64(_mm256_set1_epi64x((long long)column),
                                                   _mm256_setr_epi64x(0, 1, 2, 3));
    *nearest_i64x4 = _mm256_blendv_epi8(*nearest_i64x4, open_i64x4, least_i64x4);
    *nearest_columns_u64x4 = _mm256_blendv_epi8(*nearest_columns_u64x4, columns_u64x4, least_i64x4);
}

/** Leaves the least of the lanes' open distances and its first column in the assignment. */
NUMKONG_INLINE void nk_shapes_nearest_i64x4_haswell_(nk_shapes_assignment_f16_serial_t *assignment,
                                                     __m256i nearest_i64x4, __m256i nearest_columns_u64x4) {
    assignment->nearest = nk_reduce_min_i64x4_haswell_(nearest_i64x4);
    __m256i const equal_i64x4 = _mm256_cmpeq_epi64(nearest_i64x4, _mm256_set1_epi64x(assignment->nearest));
    assignment->nearest_column = (nk_size_t)nk_reduce_min_u64x4_haswell_(
        _mm256_blendv_epi8(_mm256_set1_epi64x(-1), nearest_columns_u64x4, equal_i64x4));
}

/** @p value_u64x4 × @p fraction / 2³² per lane, cut below, with @p fraction under 2³². */
NUMKONG_INLINE __m256i nk_shapes_mix_u64x4_haswell_(__m256i value_u64x4, __m256i fraction_u64x4) {
    return _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(value_u64x4, 32), fraction_u64x4),
                            _mm256_srli_epi64(_mm256_mul_epu32(value_u64x4, fraction_u64x4), 32));
}

/** One Frank-Wolfe step like @c nk_shapes_plan_step_f16_serial_, with Dx × W summed in register
 *  tiles of 4 rows by 8 columns of 32-bit products. A whole step takes the vertex's gradient as it
 *  is, as the plan's share is zero or, on a start, its gradient. A tile past the last row repeats
 *  it, and masks keep lanes past the last column out. */
NUMKONG_INLINE void nk_shapes_plan_step_f16_haswell_(nk_f32_t *plan, nk_i64_t *gradient, nk_u32_t const *weights,
                                                     nk_u32_t const *row_distances, nk_size_t rows, nk_size_t columns,
                                                     nk_u64_t keep, nk_u64_t step, int shift) {
    int const whole = step >> 32 != 0;
    __m256i const keep_u64x4 = _mm256_set1_epi64x((long long)(keep & 0xFFFFFFFFull));
    __m256i const step_u64x4 = _mm256_set1_epi64x((long long)(step & 0xFFFFFFFFull));
    __m128i const shift_u64x2 = _mm_cvtsi32_si128(shift);
    __m256 const plan_keep_f32x8 = _mm256_set1_ps((nk_f32_t)keep * 0x1p-32f);
    nk_size_t const column_tiles = nk_size_divide_round_up_(columns, 8);
    for (nk_size_t tile = 0; tile != nk_size_divide_round_up_(rows, 4) * column_tiles; ++tile) {
        nk_size_t const row = tile / column_tiles * 4, column = tile % column_tiles * 8;
        nk_size_t const tile_rows = rows - row < 4 ? rows - row : 4;
        nk_u32_t const *tile_distances[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            tile_distances[lane] = row_distances + (row + (lane < tile_rows ? lane : tile_rows - 1)) * rows;
        nk_size_t const remaining = columns - column;
        __m256i const low_i64x4 = nk_shapes_valid_lanes_i64x4_haswell_(remaining);
        __m256i const high_i64x4 = nk_shapes_valid_lanes_i64x4_haswell_(remaining < 4 ? 0 : remaining - 4);
        __m256i const plan_i32x8 = _mm256_castps_si256(nk_shapes_valid_lanes_f32x8_haswell_(remaining));
        __m256i products_u64x4[8];
        for (nk_size_t lane = 0; lane != 8; ++lane) products_u64x4[lane] = _mm256_setzero_si256();
        for (nk_size_t other = 0; other != rows; ++other) {
            nk_u32_t const *weights_row = weights + other * columns + column;
            __m256i const weights_u32x8 = _mm256_maskload_epi32((int const *)weights_row, plan_i32x8);
            __m256i const weights_low_u64x4 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(weights_u32x8));
            __m256i const weights_high_u64x4 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(weights_u32x8, 1));
            for (nk_size_t lane = 0; lane != 4; ++lane) {
                __m256i const distance_u64x4 = _mm256_set1_epi64x((long long)tile_distances[lane][other]);
                products_u64x4[2 * lane] = _mm256_add_epi64(products_u64x4[2 * lane],
                                                            _mm256_mul_epu32(distance_u64x4, weights_low_u64x4));
                products_u64x4[2 * lane + 1] = _mm256_add_epi64(products_u64x4[2 * lane + 1],
                                                                _mm256_mul_epu32(distance_u64x4, weights_high_u64x4));
            }
        }
        for (nk_size_t lane = 0; lane != tile_rows; ++lane) {
            nk_f32_t *plan_cells = plan + (row + lane) * columns + column;
            long long *gradient_cells = (long long *)(gradient + (row + lane) * columns + column);
            for (int half = 0; half != 2; ++half) {
                __m256i const valid_i64x4 = half ? high_i64x4 : low_i64x4;
                __m256i const stepped_u64x4 = _mm256_srl_epi64(
                    whole ? products_u64x4[2 * lane + half]
                          : nk_shapes_mix_u64x4_haswell_(products_u64x4[2 * lane + half], step_u64x4),
                    shift_u64x2);
                __m256i const kept_u64x4 = whole ? _mm256_setzero_si256()
                                                 : nk_shapes_mix_u64x4_haswell_(
                                                       _mm256_maskload_epi64(gradient_cells + 4 * half, valid_i64x4),
                                                       keep_u64x4);
                _mm256_maskstore_epi64(gradient_cells + 4 * half, valid_i64x4,
                                       _mm256_add_epi64(kept_u64x4, stepped_u64x4));
            }
            _mm256_maskstore_ps(plan_cells, plan_i32x8,
                                _mm256_mul_ps(plan_keep_f32x8, _mm256_maskload_ps(plan_cells, plan_i32x8)));
        }
    }
}

/** The reduced costs c − πᵢ + πⱼ of a row's arcs to 4 columns, exact on the pair's grid. */
NUMKONG_INLINE __m256i nk_shapes_reduced_costs_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                            nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                            nk_size_t row, nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *row_points = views->row_points, *rotated_points = views->rotated_points + column;
    __m256i const row_potential_i64x4 = _mm256_set1_epi64x(views->potential[row]);
    __m256i const column_potentials_i64x4 = _mm256_loadu_si256((__m256i const *)(views->potential + rows + column));
    __m256i const costs_i64x4 =
        gradient ? _mm256_sub_epi64(_mm256_setzero_si256(),
                                    _mm256_loadu_si256((__m256i const *)(gradient + row * columns + column)))
                 : nk_shapes_fixed_costs_f32x4_haswell_(
                       views, nk_shapes_point_costs_f32x4_haswell_(
                                  _mm_set1_ps(row_points[row]), _mm_set1_ps(row_points[stride + row]),
                                  _mm_set1_ps(row_points[2 * stride + row]), _mm_loadu_ps(rotated_points),
                                  _mm_loadu_ps(rotated_points + stride), _mm_loadu_ps(rotated_points + 2 * stride)));
    return _mm256_add_epi64(_mm256_sub_epi64(costs_i64x4, row_potential_i64x4), column_potentials_i64x4);
}

/** Keeps the first of four reduced costs from @p column that beats the running least. */
NUMKONG_INLINE void nk_shapes_keep_least_f64x4_haswell_(__m256d reduced_f64x4, nk_size_t row, nk_size_t column,
                                                        __m256d *least_f64x4, nk_f64_t *entering_cost,
                                                        nk_size_t *entering_row, nk_size_t *entering_column) {
    if (!_mm256_movemask_pd(_mm256_cmp_pd(reduced_f64x4, *least_f64x4, _CMP_LT_OQ))) return;
    *entering_cost = nk_reduce_min_f64x4_haswell_(reduced_f64x4);
    *least_f64x4 = _mm256_set1_pd(*entering_cost);
    int const equal_lanes = _mm256_movemask_pd(_mm256_cmp_pd(reduced_f64x4, *least_f64x4, _CMP_EQ_OQ));
    *entering_row = row, *entering_column = column + _tzcnt_u32((unsigned int)equal_lanes);
}

/** Keeps a tile's first least reduced cost below @p entering_cost, 4 columns at a time. Lanes past
 *  the tile read neighboring workspace and cost infinity. */
NUMKONG_INLINE void nk_shapes_price_tile_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                      nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                      nk_size_t row, nk_size_t column, nk_size_t tile,
                                                      nk_i64_t *entering_cost, nk_size_t *entering_row,
                                                      nk_size_t *entering_column) {
    __m256i least_i64x4 = _mm256_set1_epi64x(*entering_cost);
    nk_size_t const quadruples_end = tile & ~(nk_size_t)3;
    for (nk_size_t step = 0; step != quadruples_end; step += 4)
        nk_shapes_keep_least_i64x4_haswell_(
            nk_shapes_reduced_costs_f16_haswell_(views, gradient, rows, columns, row, column + step), row,
            column + step, &least_i64x4, entering_cost, entering_row, entering_column);
    if (quadruples_end == tile) return;
    nk_shapes_keep_least_i64x4_haswell_(
        _mm256_blendv_epi8(
            _mm256_set1_epi64x(nk_shapes_infinity_f16_serial_()),
            nk_shapes_reduced_costs_f16_haswell_(views, gradient, rows, columns, row, column + quadruples_end),
            nk_shapes_valid_lanes_i64x4_haswell_(tile - quadruples_end)),
        row, column + quadruples_end, &least_i64x4, entering_cost, entering_row, entering_column);
}

NUMKONG_INLINE void nk_shapes_tree_costs_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                      nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_fixed_cost_f16_serial_(
                                                views, nk_shapes_point_cost_f16_haswell_(views, row, column));
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                               nk_i64_t const *gradient, nk_size_t rows,
                                                               nk_size_t columns, nk_i64_t tolerance) {
    nk_shapes_simplex_f16_serial_t simplex;
    nk_shapes_simplex_init_f16_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                       tolerance);
    nk_shapes_tree_costs_f16_haswell_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f16_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f16_serial_(&simplex))
        nk_shapes_price_tile_f16_haswell_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                          &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_f32_t nk_shapes_tree_cost_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views, nk_size_t rows,
                                                         nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f32_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f32_t)flow[node] * nk_shapes_point_cost_f16_haswell_(views, row, column);
    }
    return cost / (nk_f32_t)(rows * columns);
}

NUMKONG_INLINE __m256d nk_shapes_point_costs_f64x4_haswell_(__m256d row_x_f64x4, __m256d row_y_f64x4,
                                                            __m256d row_z_f64x4, __m256d column_x_f64x4,
                                                            __m256d column_y_f64x4, __m256d column_z_f64x4) {
    __m256d const delta_x_f64x4 = _mm256_sub_pd(row_x_f64x4, column_x_f64x4);
    __m256d const delta_y_f64x4 = _mm256_sub_pd(row_y_f64x4, column_y_f64x4);
    __m256d const delta_z_f64x4 = _mm256_sub_pd(row_z_f64x4, column_z_f64x4);
    __m256d const planar_f64x4 = _mm256_add_pd(_mm256_mul_pd(delta_x_f64x4, delta_x_f64x4),
                                               _mm256_mul_pd(delta_y_f64x4, delta_y_f64x4));
    return _mm256_add_pd(planar_f64x4, _mm256_mul_pd(delta_z_f64x4, delta_z_f64x4));
}

NUMKONG_INLINE nk_f64_t nk_shapes_point_cost_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views, nk_size_t row,
                                                          nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    return _mm256_cvtsd_f64(nk_shapes_point_costs_f64x4_haswell_(
        _mm256_set1_pd(row_points[row]), _mm256_set1_pd(row_points[stride + row]),
        _mm256_set1_pd(row_points[2 * stride + row]), _mm256_set1_pd(rotated_points[column]),
        _mm256_set1_pd(rotated_points[stride + column]), _mm256_set1_pd(rotated_points[2 * stride + column])));
}

NUMKONG_INLINE __m256d nk_shapes_reduced_costs_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                            nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                            nk_size_t row, nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points + column;
    __m256d const row_potential_f64x4 = _mm256_set1_pd(views->potential[row]);
    __m256d const column_potentials_f64x4 = _mm256_loadu_pd(views->potential + rows + column);
    if (gradient)
        return _mm256_sub_pd(column_potentials_f64x4,
                             _mm256_add_pd(_mm256_loadu_pd(gradient + row * columns + column), row_potential_f64x4));
    __m256d const costs_f64x4 = nk_shapes_point_costs_f64x4_haswell_(
        _mm256_set1_pd(row_points[row]), _mm256_set1_pd(row_points[stride + row]),
        _mm256_set1_pd(row_points[2 * stride + row]), _mm256_loadu_pd(rotated_points),
        _mm256_loadu_pd(rotated_points + stride), _mm256_loadu_pd(rotated_points + 2 * stride));
    return _mm256_add_pd(_mm256_sub_pd(costs_f64x4, row_potential_f64x4), column_potentials_f64x4);
}

NUMKONG_INLINE void nk_shapes_price_tile_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                      nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                      nk_size_t row, nk_size_t column, nk_size_t tile,
                                                      nk_f64_t *entering_cost, nk_size_t *entering_row,
                                                      nk_size_t *entering_column) {
    __m256d least_f64x4 = _mm256_set1_pd(*entering_cost);
    nk_size_t const quadruples_end = tile & ~(nk_size_t)3;
    for (nk_size_t step = 0; step != quadruples_end; step += 4)
        nk_shapes_keep_least_f64x4_haswell_(
            nk_shapes_reduced_costs_f64_haswell_(views, gradient, rows, columns, row, column + step), row,
            column + step, &least_f64x4, entering_cost, entering_row, entering_column);
    if (quadruples_end == tile) return;
    nk_shapes_keep_least_f64x4_haswell_(
        _mm256_blendv_pd(
            _mm256_set1_pd(NUMKONG_F64_INF),
            nk_shapes_reduced_costs_f64_haswell_(views, gradient, rows, columns, row, column + quadruples_end),
            nk_shapes_valid_lanes_f64x4_haswell_(tile - quadruples_end)),
        row, column + quadruples_end, &least_f64x4, entering_cost, entering_row, entering_column);
}

NUMKONG_INLINE void nk_shapes_tree_costs_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                      nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_point_cost_f64_haswell_(views, row, column);
    }
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                               nk_f64_t const *gradient, nk_size_t rows,
                                                               nk_size_t columns, nk_f64_t tolerance) {
    nk_shapes_simplex_f64_serial_t simplex;
    nk_shapes_simplex_init_f64_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                       tolerance);
    nk_shapes_tree_costs_f64_haswell_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f64_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f64_serial_(&simplex))
        nk_shapes_price_tile_f64_haswell_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                          &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_f64_t nk_shapes_tree_cost_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views, nk_size_t rows,
                                                         nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f64_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f64_t)flow[node] * nk_shapes_point_cost_f64_haswell_(views, row, column);
    }
    return cost / (nk_f64_t)(rows * columns);
}

/** Relaxes 4 of an assignment's columns from @p column through its @c row, given their costs, like
 *  @c nk_shapes_relax_row_f64_serial_, keeping the least open distance and its column per lane.
 *  Lanes past the last column read neighboring workspace and store it back. */
NUMKONG_INLINE void nk_shapes_relax_f64x4_haswell_(nk_shapes_assignment_f64_serial_t *assignment, nk_size_t column,
                                                   __m256d costs_f64x4, __m256d *nearest_f64x4,
                                                   __m256i *nearest_columns_u64x4) {
    __m256d const valid_f64x4 = nk_shapes_valid_lanes_f64x4_haswell_(assignment->points - column);
    __m256d const reduced_f64x4 = _mm256_sub_pd(
        _mm256_sub_pd(costs_f64x4, _mm256_set1_pd(assignment->row_potentials[assignment->row])),
        _mm256_loadu_pd(assignment->column_potentials + column));
    __m256d const closed_f64x4 = _mm256_loadu_pd(assignment->closed + column);
    __m256d const reached_f64x4 = _mm256_add_pd(
        _mm256_add_pd(_mm256_set1_pd(assignment->base), _mm256_max_pd(reduced_f64x4, _mm256_setzero_pd())),
        closed_f64x4);
    __m256d const last_f64x4 = _mm256_loadu_pd(assignment->distances + column);
    __m256d const nearer_f64x4 = _mm256_and_pd(valid_f64x4, _mm256_cmp_pd(reached_f64x4, last_f64x4, _CMP_LT_OQ));
    __m256d const distances_f64x4 = _mm256_blendv_pd(last_f64x4, reached_f64x4, nearer_f64x4);
    nk_u64_t *reached_from = assignment->reached_from + column;
    _mm256_storeu_pd(assignment->distances + column, distances_f64x4);
    _mm256_storeu_si256((__m256i *)reached_from, _mm256_blendv_epi8(_mm256_loadu_si256((__m256i const *)reached_from),
                                                                    _mm256_set1_epi64x((long long)assignment->row),
                                                                    _mm256_castpd_si256(nearer_f64x4)));
    __m256d const open_f64x4 = _mm256_add_pd(distances_f64x4, closed_f64x4);
    __m256d const least_f64x4 = _mm256_and_pd(valid_f64x4, _mm256_cmp_pd(open_f64x4, *nearest_f64x4, _CMP_LT_OQ));
    __m256i const columns_u64x4 = _mm256_add_epi64(_mm256_set1_epi64x((long long)column),
                                                   _mm256_setr_epi64x(0, 1, 2, 3));
    *nearest_f64x4 = _mm256_blendv_pd(*nearest_f64x4, open_f64x4, least_f64x4);
    *nearest_columns_u64x4 = _mm256_blendv_epi8(*nearest_columns_u64x4, columns_u64x4,
                                                _mm256_castpd_si256(least_f64x4));
}

/** Leaves the least of the lanes' open distances and its first column in the assignment. */
NUMKONG_INLINE void nk_shapes_nearest_f64x4_haswell_(nk_shapes_assignment_f64_serial_t *assignment,
                                                     __m256d nearest_f64x4, __m256i nearest_columns_u64x4) {
    assignment->nearest = nk_reduce_min_f64x4_haswell_(nearest_f64x4);
    __m256d const equal_f64x4 = _mm256_cmp_pd(nearest_f64x4, _mm256_set1_pd(assignment->nearest), _CMP_EQ_OQ);
    assignment->nearest_column = (nk_size_t)nk_reduce_min_u64x4_haswell_(
        _mm256_blendv_epi8(_mm256_set1_epi64x(-1), nearest_columns_u64x4, _mm256_castpd_si256(equal_f64x4)));
}

NUMKONG_INLINE void nk_shapes_relax_row_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                     nk_i64_t const *gradient,
                                                     nk_shapes_assignment_f16_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row, stride = views->points_stride;
    nk_f32_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    __m128 const row_x_f32x4 = _mm_set1_ps(row_points[row]), row_y_f32x4 = _mm_set1_ps(row_points[stride + row]);
    __m128 const row_z_f32x4 = _mm_set1_ps(row_points[2 * stride + row]);
    __m256i nearest_i64x4 = _mm256_set1_epi64x(nk_shapes_infinity_f16_serial_());
    __m256i nearest_columns_u64x4 = _mm256_setzero_si256();
    for (nk_size_t column = 0; column < points; column += 4) {
        __m256i const costs_i64x4 =
            gradient ? _mm256_sub_epi64(_mm256_setzero_si256(),
                                        _mm256_loadu_si256((__m256i const *)(gradient + row * points + column)))
                     : nk_shapes_fixed_costs_f32x4_haswell_(
                           views, nk_shapes_point_costs_f32x4_haswell_(
                                      row_x_f32x4, row_y_f32x4, row_z_f32x4, _mm_loadu_ps(rotated_points + column),
                                      _mm_loadu_ps(rotated_points + stride + column),
                                      _mm_loadu_ps(rotated_points + 2 * stride + column)));
        nk_shapes_relax_i64x4_haswell_(assignment, column, costs_i64x4, &nearest_i64x4, &nearest_columns_u64x4);
    }
    nk_shapes_nearest_i64x4_haswell_(assignment, nearest_i64x4, nearest_columns_u64x4);
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                             nk_i64_t const *gradient, nk_size_t points,
                                                             nk_i64_t tolerance) {
    nk_shapes_assignment_f16_serial_t assignment;
    nk_shapes_assignment_init_f16_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                          views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f16_serial_(&assignment))
        nk_shapes_relax_row_f16_haswell_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                         nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                         nk_i64_t tolerance, int solver, nk_f32_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f16_haswell_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f16_haswell_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f16_haswell_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f16_serial_(views, rows);
    return shipped;
}

/** One Frank-Wolfe step like @c nk_shapes_plan_step_f64_serial_, with Dx × W summed in register
 *  tiles of 4 rows by 8 columns, each lane's sum in the serial order and unfused, so it rounds as
 *  every capability does. A tile past the last row repeats it, and masks keep out the lanes past
 *  the last column. */
NUMKONG_INLINE void nk_shapes_plan_step_f64_haswell_(nk_f64_t *plan, nk_f64_t *gradient, nk_f64_t const *weights,
                                                     nk_f64_t const *row_distances, nk_size_t rows, nk_size_t columns,
                                                     nk_f64_t keep, nk_f64_t step) {
    __m256d const keep_f64x4 = _mm256_set1_pd(keep), step_f64x4 = _mm256_set1_pd(step);
    nk_size_t const column_tiles = nk_size_divide_round_up_(columns, 8);
    for (nk_size_t tile = 0; tile != nk_size_divide_round_up_(rows, 4) * column_tiles; ++tile) {
        nk_size_t const row = tile / column_tiles * 4, column = tile % column_tiles * 8;
        nk_size_t const tile_rows = rows - row < 4 ? rows - row : 4;
        nk_f64_t const *tile_distances[4];
        for (nk_size_t lane = 0; lane != 4; ++lane)
            tile_distances[lane] = row_distances + (row + (lane < tile_rows ? lane : tile_rows - 1)) * rows;
        nk_size_t const remaining = columns - column;
        __m256i const low_u64x4 = _mm256_castpd_si256(nk_shapes_valid_lanes_f64x4_haswell_(remaining));
        __m256i const high_u64x4 = _mm256_castpd_si256(
            nk_shapes_valid_lanes_f64x4_haswell_(remaining < 4 ? 0 : remaining - 4));
        __m256d products_f64x4[8];
        for (nk_size_t lane = 0; lane != 8; ++lane) products_f64x4[lane] = _mm256_setzero_pd();
        for (nk_size_t other = 0; other != rows; ++other) {
            nk_f64_t const *weights_row = weights + other * columns + column;
            __m256d const weights_low_f64x4 = _mm256_maskload_pd(weights_row, low_u64x4);
            __m256d const weights_high_f64x4 = _mm256_maskload_pd(weights_row + 4, high_u64x4);
            for (nk_size_t lane = 0; lane != 4; ++lane) {
                __m256d const distance_f64x4 = _mm256_set1_pd(tile_distances[lane][other]);
                // Unfused on purpose, so every capability rounds the product before the sum
                __m256d const low_f64x4 = _mm256_mul_pd(distance_f64x4, weights_low_f64x4);
                __m256d const high_f64x4 = _mm256_mul_pd(distance_f64x4, weights_high_f64x4);
                products_f64x4[2 * lane] = _mm256_add_pd(products_f64x4[2 * lane], low_f64x4);
                products_f64x4[2 * lane + 1] = _mm256_add_pd(products_f64x4[2 * lane + 1], high_f64x4);
            }
        }
        for (nk_size_t lane = 0; lane != tile_rows; ++lane) {
            nk_f64_t *plan_cells = plan + (row + lane) * columns + column;
            nk_f64_t *gradient_cells = gradient + (row + lane) * columns + column;
            __m256d const plan_low_f64x4 = _mm256_mul_pd(keep_f64x4, _mm256_maskload_pd(plan_cells, low_u64x4));
            __m256d const plan_high_f64x4 = _mm256_mul_pd(keep_f64x4, _mm256_maskload_pd(plan_cells + 4, high_u64x4));
            __m256d const gradient_low_f64x4 = _mm256_add_pd(
                _mm256_mul_pd(keep_f64x4, _mm256_maskload_pd(gradient_cells, low_u64x4)),
                _mm256_mul_pd(step_f64x4, products_f64x4[2 * lane]));
            __m256d const gradient_high_f64x4 = _mm256_add_pd(
                _mm256_mul_pd(keep_f64x4, _mm256_maskload_pd(gradient_cells + 4, high_u64x4)),
                _mm256_mul_pd(step_f64x4, products_f64x4[2 * lane + 1]));
            _mm256_maskstore_pd(plan_cells, low_u64x4, plan_low_f64x4);
            _mm256_maskstore_pd(plan_cells + 4, high_u64x4, plan_high_f64x4);
            _mm256_maskstore_pd(gradient_cells, low_u64x4, gradient_low_f64x4);
            _mm256_maskstore_pd(gradient_cells + 4, high_u64x4, gradient_high_f64x4);
        }
    }
}

NUMKONG_INLINE nk_f32_t nk_shapes_wasserstein_procrustes_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                                      nk_size_t rows, nk_size_t columns,
                                                                      nk_i64_t tolerance, nk_f32_t *rotation) {
    nk_shapes_procrustes_f16_serial_t search;
    nk_shapes_procrustes_init_f16_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f16_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f16_haswell_(views, NUMKONG_NULL, rows, columns, search.tolerance, solver,
                                                          &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f32_t nk_shapes_gromov_wasserstein_f16_haswell_(nk_shapes_workspace_f16_serial_t const *views,
                                                                  nk_size_t rows, nk_size_t columns, nk_i64_t tolerance,
                                                                  nk_f32_t row_radius, nk_f32_t column_radius,
                                                                  nk_f32_t *rotation) {
    nk_shapes_gromov_f16_serial_t search;
    nk_shapes_wasserstein_procrustes_f16_haswell_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f16_serial_(&search, views, rows, columns, row_radius, column_radius);
    nk_shapes_gromov_init_f16_serial_(&search, views);
    for (int request; (request = nk_shapes_gromov_next_f16_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f16_haswell_(search.plan, search.gradient, search.weights, search.row_distances, rows,
                                             columns, search.keep, search.step, search.gradient_shift);
        else
            nk_shapes_transport_f16_haswell_(views, search.gradient, rows, columns, search.tolerance, request,
                                             NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE void nk_shapes_relax_row_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                     nk_f64_t const *gradient,
                                                     nk_shapes_assignment_f64_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row, stride = views->points_stride;
    nk_f64_t const *row_points = views->row_points, *rotated_points = views->rotated_points;
    __m256d const row_x_f64x4 = _mm256_set1_pd(row_points[row]), row_y_f64x4 = _mm256_set1_pd(row_points[stride + row]);
    __m256d const row_z_f64x4 = _mm256_set1_pd(row_points[2 * stride + row]);
    __m256d nearest_f64x4 = _mm256_set1_pd(NUMKONG_F64_INF);
    __m256i nearest_columns_u64x4 = _mm256_setzero_si256();
    for (nk_size_t column = 0; column < points; column += 4) {
        __m256d const costs_f64x4 =
            gradient ? _mm256_sub_pd(_mm256_setzero_pd(), _mm256_loadu_pd(gradient + row * points + column))
                     : nk_shapes_point_costs_f64x4_haswell_(row_x_f64x4, row_y_f64x4, row_z_f64x4,
                                                            _mm256_loadu_pd(rotated_points + column),
                                                            _mm256_loadu_pd(rotated_points + stride + column),
                                                            _mm256_loadu_pd(rotated_points + 2 * stride + column));
        nk_shapes_relax_f64x4_haswell_(assignment, column, costs_f64x4, &nearest_f64x4, &nearest_columns_u64x4);
    }
    nk_shapes_nearest_f64x4_haswell_(assignment, nearest_f64x4, nearest_columns_u64x4);
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                             nk_f64_t const *gradient, nk_size_t points,
                                                             nk_f64_t tolerance) {
    nk_shapes_assignment_f64_serial_t assignment;
    nk_shapes_assignment_init_f64_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                          views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f64_serial_(&assignment))
        nk_shapes_relax_row_f64_haswell_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f64_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                         nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                         nk_f64_t tolerance, int solver, nk_f64_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f64_haswell_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f64_haswell_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f64_haswell_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f64_serial_(views, rows);
    return shipped;
}

NUMKONG_INLINE nk_f64_t nk_shapes_wasserstein_procrustes_f32_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                                      nk_size_t rows, nk_size_t columns,
                                                                      nk_f64_t tolerance, nk_f64_t *rotation) {
    nk_shapes_procrustes_f64_serial_t search;
    nk_shapes_procrustes_init_f64_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f64_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f64_haswell_(views, NUMKONG_NULL, rows, columns, search.tolerance, solver,
                                                          &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f64_t nk_shapes_gromov_wasserstein_f32_haswell_(nk_shapes_workspace_f64_serial_t const *views,
                                                                  nk_size_t rows, nk_size_t columns, nk_f64_t tolerance,
                                                                  nk_f64_t const *row_distances,
                                                                  nk_f64_t const *column_distances,
                                                                  nk_f64_t *rotation) {
    nk_shapes_gromov_f64_serial_t search;
    nk_shapes_wasserstein_procrustes_f32_haswell_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f64_serial_(&search, views, rows, columns, row_distances, column_distances, tolerance);
    nk_shapes_gromov_init_f64_serial_(&search);
    for (int request; (request = nk_shapes_gromov_next_f64_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f64_haswell_(search.plan, search.gradient, search.weights, row_distances, rows, columns,
                                             search.keep, search.step);
        else
            nk_shapes_transport_f64_haswell_(views, search.gradient, rows, columns, search.tolerance, request,
                                             NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f32_haswell_(nk_f32_t *matrix, nk_f32_t *quaternion) {
    nk_jacobi_init_f32_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f32_t const norm = nk_jacobi_half_angle_f32_serial_(matrix);
            nk_jacobi_conjugate_f32_serial_(axis, nk_rsqrt_f32_haswell_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f32_serial_(matrix, 0x1p-24f)) break;
    }
    nk_f32_t const length_squared = nk_jacobi_length_squared_f32_serial_(quaternion);
    nk_jacobi_rescale_f32_serial_(nk_rsqrt_f32_haswell_(length_squared), quaternion);
}

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f64_haswell_(nk_f64_t *matrix, nk_f64_t *quaternion) {
    nk_jacobi_init_f64_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const norm = nk_jacobi_half_angle_f64_serial_(matrix);
            nk_jacobi_conjugate_f64_serial_(axis, nk_shapes_rsqrt_f64_haswell_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f64_serial_(matrix, 0x1p-53)) break;
    }
    nk_f64_t const length_squared = nk_jacobi_length_squared_f64_serial_(quaternion);
    nk_jacobi_rescale_f64_serial_(nk_shapes_rsqrt_f64_haswell_(length_squared), quaternion);
}

/** The next 8 @c f16 points of the @p left remaining, each axis in f32 lanes. Padded lanes read
 *  zero, and three 16-byte chunks of xyz triples blend and shuffle into each axis. */
NUMKONG_INLINE void nk_shapes_load_points_f16_haswell_(nk_f16_t const *points, nk_size_t left, __m256 *x_f32x8,
                                                       __m256 *y_f32x8, __m256 *z_f32x8) {
    nk_b256_vec_t head_vec;
    nk_b128_vec_t last_vec;
    if (left < 8) {
        nk_size_t const words = left * 3;
        nk_partial_load_b16x16_haswell_(points, &head_vec, words < 16 ? words : 16);
        nk_partial_load_b16x8_haswell_(points + 16, &last_vec, words > 16 ? words - 16 : 0);
    }
    else {
        head_vec.ymm = _mm256_loadu_si256((__m256i const *)points);
        last_vec.xmm = _mm_loadu_si128((__m128i const *)(points + 16));
    }
    __m128i const first_u16x8 = head_vec.xmms[0], second_u16x8 = head_vec.xmms[1], third_u16x8 = last_vec.xmm;
    __m128i const x_u16x8 = _mm_blend_epi16(_mm_blend_epi16(first_u16x8, second_u16x8, 0x92), third_u16x8, 0x24);
    __m128i const y_u16x8 = _mm_blend_epi16(_mm_blend_epi16(first_u16x8, second_u16x8, 0x24), third_u16x8, 0x49);
    __m128i const z_u16x8 = _mm_blend_epi16(_mm_blend_epi16(first_u16x8, second_u16x8, 0x49), third_u16x8, 0x92);
    *x_f32x8 = _mm256_cvtph_ps(
        _mm_shuffle_epi8(x_u16x8, _mm_setr_epi8(0, 1, 6, 7, 12, 13, 2, 3, 8, 9, 14, 15, 4, 5, 10, 11)));
    *y_f32x8 = _mm256_cvtph_ps(
        _mm_shuffle_epi8(y_u16x8, _mm_setr_epi8(2, 3, 8, 9, 14, 15, 4, 5, 10, 11, 0, 1, 6, 7, 12, 13)));
    *z_f32x8 = _mm256_cvtph_ps(
        _mm_shuffle_epi8(z_u16x8, _mm_setr_epi8(4, 5, 10, 11, 0, 1, 6, 7, 12, 13, 2, 3, 8, 9, 14, 15)));
}

/** The moments of a cloud of @c f16 points as @ref nk_shapes_moments_f16_serial_ defines them, 8
 *  points per step. */
NUMKONG_INLINE nk_f32_t nk_shapes_moments_f16_haswell_(nk_f16_t const *points, nk_size_t count, nk_f32_t *centroid,
                                                       nk_f32_t *covariance) {
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    __m256 x_f32x8, y_f32x8, z_f32x8;
    nk_shapes_load_points_f16_haswell_(points, 1, &x_f32x8, &y_f32x8, &z_f32x8);
    __m256 const first_x_f32x8 = _mm256_broadcastss_ps(_mm256_castps256_ps128(x_f32x8));
    __m256 const first_y_f32x8 = _mm256_broadcastss_ps(_mm256_castps256_ps128(y_f32x8));
    __m256 const first_z_f32x8 = _mm256_broadcastss_ps(_mm256_castps256_ps128(z_f32x8));
    __m256 sum_x_f32x8 = _mm256_setzero_ps(), sum_y_f32x8 = sum_x_f32x8, sum_z_f32x8 = sum_x_f32x8;
    __m256 differing_f32x8 = _mm256_setzero_ps();
    for (nk_size_t index = 0; index < count; index += 8) {
        nk_shapes_load_points_f16_haswell_(points + index * 3, count - index, &x_f32x8, &y_f32x8, &z_f32x8);
        sum_x_f32x8 = _mm256_add_ps(sum_x_f32x8, x_f32x8), sum_y_f32x8 = _mm256_add_ps(sum_y_f32x8, y_f32x8);
        sum_z_f32x8 = _mm256_add_ps(sum_z_f32x8, z_f32x8);
        __m256 const same_f32x8 = _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(x_f32x8, first_x_f32x8, _CMP_EQ_OQ),
                                                              _mm256_cmp_ps(y_f32x8, first_y_f32x8, _CMP_EQ_OQ)),
                                                _mm256_cmp_ps(z_f32x8, first_z_f32x8, _CMP_EQ_OQ));
        differing_f32x8 = _mm256_or_ps(
            differing_f32x8, _mm256_andnot_ps(same_f32x8, nk_shapes_valid_lanes_f32x8_haswell_(count - index)));
    }
    nk_f32_t const points_count = (nk_f32_t)count;
    centroid[0] = nk_reduce_add_f32x8_haswell_(sum_x_f32x8) / points_count;
    centroid[1] = nk_reduce_add_f32x8_haswell_(sum_y_f32x8) / points_count;
    centroid[2] = nk_reduce_add_f32x8_haswell_(sum_z_f32x8) / points_count;
    __m256 const centroid_x_f32x8 = _mm256_set1_ps(centroid[0]), centroid_y_f32x8 = _mm256_set1_ps(centroid[1]);
    __m256 const centroid_z_f32x8 = _mm256_set1_ps(centroid[2]);
    __m256 moments_f32x8[6];
    for (int entry = 0; entry != 6; ++entry) moments_f32x8[entry] = _mm256_setzero_ps();
    for (nk_size_t index = 0; index < count; index += 8) {
        nk_shapes_load_points_f16_haswell_(points + index * 3, count - index, &x_f32x8, &y_f32x8, &z_f32x8);
        __m256 const valid_f32x8 = nk_shapes_valid_lanes_f32x8_haswell_(count - index);
        x_f32x8 = _mm256_and_ps(valid_f32x8, _mm256_sub_ps(x_f32x8, centroid_x_f32x8));
        y_f32x8 = _mm256_and_ps(valid_f32x8, _mm256_sub_ps(y_f32x8, centroid_y_f32x8));
        z_f32x8 = _mm256_and_ps(valid_f32x8, _mm256_sub_ps(z_f32x8, centroid_z_f32x8));
        moments_f32x8[0] = _mm256_fmadd_ps(x_f32x8, x_f32x8, moments_f32x8[0]);
        moments_f32x8[1] = _mm256_fmadd_ps(y_f32x8, x_f32x8, moments_f32x8[1]);
        moments_f32x8[2] = _mm256_fmadd_ps(y_f32x8, y_f32x8, moments_f32x8[2]);
        moments_f32x8[3] = _mm256_fmadd_ps(z_f32x8, x_f32x8, moments_f32x8[3]);
        moments_f32x8[4] = _mm256_fmadd_ps(z_f32x8, y_f32x8, moments_f32x8[4]);
        moments_f32x8[5] = _mm256_fmadd_ps(z_f32x8, z_f32x8, moments_f32x8[5]);
    }
    for (int entry = 0; entry != 6; ++entry)
        covariance[entry] = nk_reduce_add_f32x8_haswell_(moments_f32x8[entry]) / points_count;
    return _mm256_movemask_ps(differing_f32x8)
               ? nk_shapes_sqrt_f32_haswell_(covariance[0] + covariance[2] + covariance[5])
               : 0;
}

/** The pack of one cloud from its moments, as @c nk_shapes_pack_f16_serial_ lays it out, storing
 *  each step's points and measuring what was stored in one sweep, with zeros in the padding. */
NUMKONG_INLINE void nk_shapes_pack_f16_haswell_(nk_f16_t const *points, nk_size_t count, nk_f32_t const *centroid,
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
    nk_f16_t *packed_y = packed_x + axis_stride, *packed_z = packed_y + axis_stride;
    nk_f32_t spreads[6] = {covariance[0], covariance[1], covariance[2], covariance[3], covariance[4], covariance[5]};
    nk_f32_t quaternion[4], basis[9], axes[9];
    int upper_tied, lower_tied;
    nk_jacobi_eigenanalysis_f32_haswell_(spreads, quaternion);
    // Eigenvalues within 2⁻¹⁶ of the largest tie; F16's coarser rounding widens that to 2⁻⁷
    nk_shapes_sorted_basis_f32_serial_(spreads, quaternion, 0x1p-7f, basis, &upper_tied, &lower_tied);
    if (upper_tied && lower_tied) nk_shapes_pick_axis_f16_serial_(points, count, centroid, basis);
    else if (upper_tied || lower_tied) nk_shapes_turn_plane_f16_serial_(points, count, centroid, basis);
    nk_shapes_frame_f32_serial_(basis, upper_tied, header->frame, axes);
    __m256 axes_f32x8[9];
    for (int cell = 0; cell != 9; ++cell) axes_f32x8[cell] = _mm256_set1_ps(axes[cell] / scale);
    __m256 const centroid_x_f32x8 = _mm256_set1_ps(centroid[0]), centroid_y_f32x8 = _mm256_set1_ps(centroid[1]);
    __m256 const centroid_z_f32x8 = _mm256_set1_ps(centroid[2]);
    __m256 moments_f32x8[6], largest_f32x8 = _mm256_setzero_ps();
    for (int entry = 0; entry != 6; ++entry) moments_f32x8[entry] = _mm256_setzero_ps();
    __m256 x_f32x8, y_f32x8, z_f32x8;
    for (nk_size_t index = 0; index < count; index += 8) {
        nk_shapes_load_points_f16_haswell_(points + index * 3, count - index, &x_f32x8, &y_f32x8, &z_f32x8);
        __m256 const valid_f32x8 = nk_shapes_valid_lanes_f32x8_haswell_(count - index);
        x_f32x8 = _mm256_sub_ps(x_f32x8, centroid_x_f32x8), y_f32x8 = _mm256_sub_ps(y_f32x8, centroid_y_f32x8);
        z_f32x8 = _mm256_sub_ps(z_f32x8, centroid_z_f32x8);
        __m128i stored_f16x8[3];
        for (int axis = 0; axis != 3; ++axis) {
            __m256 const rotated_f32x8 = _mm256_fmadd_ps(
                z_f32x8, axes_f32x8[axis * 3 + 2],
                _mm256_fmadd_ps(y_f32x8, axes_f32x8[axis * 3 + 1], _mm256_mul_ps(x_f32x8, axes_f32x8[axis * 3])));
            stored_f16x8[axis] = _mm256_cvtps_ph(_mm256_and_ps(valid_f32x8, rotated_f32x8), _MM_FROUND_TO_NEAREST_INT);
        }
        _mm_storeu_si128((__m128i *)(packed_x + index), stored_f16x8[0]);
        _mm_storeu_si128((__m128i *)(packed_y + index), stored_f16x8[1]);
        _mm_storeu_si128((__m128i *)(packed_z + index), stored_f16x8[2]);
        // The spreads describe the stored points, so the sweep measures them after rounding
        x_f32x8 = _mm256_cvtph_ps(stored_f16x8[0]), y_f32x8 = _mm256_cvtph_ps(stored_f16x8[1]);
        z_f32x8 = _mm256_cvtph_ps(stored_f16x8[2]);
        __m256 const xx_f32x8 = _mm256_mul_ps(x_f32x8, x_f32x8), yy_f32x8 = _mm256_mul_ps(y_f32x8, y_f32x8);
        __m256 const zz_f32x8 = _mm256_mul_ps(z_f32x8, z_f32x8);
        largest_f32x8 = _mm256_max_ps(largest_f32x8, _mm256_add_ps(_mm256_add_ps(xx_f32x8, yy_f32x8), zz_f32x8));
        moments_f32x8[0] = _mm256_add_ps(moments_f32x8[0], xx_f32x8);
        moments_f32x8[1] = _mm256_fmadd_ps(y_f32x8, x_f32x8, moments_f32x8[1]);
        moments_f32x8[2] = _mm256_add_ps(moments_f32x8[2], yy_f32x8);
        moments_f32x8[3] = _mm256_fmadd_ps(z_f32x8, x_f32x8, moments_f32x8[3]);
        moments_f32x8[4] = _mm256_fmadd_ps(z_f32x8, y_f32x8, moments_f32x8[4]);
        moments_f32x8[5] = _mm256_add_ps(moments_f32x8[5], zz_f32x8);
    }
    for (nk_size_t index = (count + 7) & ~(nk_size_t)7; index < axis_stride; index += 8)
        for (int axis = 0; axis != 3; ++axis)
            _mm_storeu_si128((__m128i *)(packed_x + axis * axis_stride + index), _mm_setzero_si128());
    nk_f32_t moments[6];
    for (int entry = 0; entry != 6; ++entry)
        moments[entry] = nk_reduce_add_f32x8_haswell_(moments_f32x8[entry]) / (nk_f32_t)count;
    nk_jacobi_eigenanalysis_f32_haswell_(moments, quaternion);
    nk_shapes_finalize_pack_f32_serial_(header, count, centroid, moments,
                                        nk_shapes_sqrt_f32_haswell_(nk_reduce_max_f32x8_haswell_(largest_f32x8)));
}

/** The next 4 @c f32 points of the @p left remaining, each axis in f64 lanes. Padded lanes read
 *  zero, and three 16-byte chunks of xyz triples blend and shuffle into each axis. */
NUMKONG_INLINE void nk_shapes_load_points_f32_haswell_(nk_f32_t const *points, nk_size_t left, __m256d *x_f64x4,
                                                       __m256d *y_f64x4, __m256d *z_f64x4) {
    nk_b256_vec_t head_vec;
    nk_b128_vec_t last_vec;
    if (left < 4) {
        nk_size_t const words = left * 3;
        nk_partial_load_b32x8_haswell_(points, &head_vec, words < 8 ? words : 8);
        nk_partial_load_b32x4_haswell_(points + 8, &last_vec, words > 8 ? words - 8 : 0);
    }
    else {
        head_vec.ymm_ps = _mm256_loadu_ps(points);
        last_vec.xmm_ps = _mm_loadu_ps(points + 8);
    }
    __m128 const first_f32x4 = _mm256_castps256_ps128(head_vec.ymm_ps);
    __m128 const second_f32x4 = _mm256_extractf128_ps(head_vec.ymm_ps, 1), third_f32x4 = last_vec.xmm_ps;
    __m128 const x_f32x4 = _mm_blend_ps(_mm_blend_ps(first_f32x4, second_f32x4, 0x4), third_f32x4, 0x2);
    __m128 const y_f32x4 = _mm_blend_ps(_mm_blend_ps(first_f32x4, second_f32x4, 0x9), third_f32x4, 0x4);
    __m128 const z_f32x4 = _mm_blend_ps(_mm_blend_ps(first_f32x4, second_f32x4, 0x2), third_f32x4, 0x9);
    *x_f64x4 = _mm256_cvtps_pd(_mm_permute_ps(x_f32x4, 0x6C));
    *y_f64x4 = _mm256_cvtps_pd(_mm_permute_ps(y_f32x4, 0xB1));
    *z_f64x4 = _mm256_cvtps_pd(_mm_permute_ps(z_f32x4, 0xC6));
}

/** The moments of a cloud of @c f32 points as @ref nk_shapes_moments_f32_serial_ defines them, 4
 *  points per step. */
NUMKONG_INLINE nk_f64_t nk_shapes_moments_f32_haswell_(nk_f32_t const *points, nk_size_t count, nk_f64_t *centroid,
                                                       nk_f64_t *covariance) {
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    __m256d x_f64x4, y_f64x4, z_f64x4;
    __m256d const first_x_f64x4 = _mm256_set1_pd(points[0]), first_y_f64x4 = _mm256_set1_pd(points[1]);
    __m256d const first_z_f64x4 = _mm256_set1_pd(points[2]);
    __m256d sum_x_f64x4 = _mm256_setzero_pd(), sum_y_f64x4 = sum_x_f64x4, sum_z_f64x4 = sum_x_f64x4;
    __m256d differing_f64x4 = _mm256_setzero_pd();
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f32_haswell_(points + index * 3, count - index, &x_f64x4, &y_f64x4, &z_f64x4);
        sum_x_f64x4 = _mm256_add_pd(sum_x_f64x4, x_f64x4), sum_y_f64x4 = _mm256_add_pd(sum_y_f64x4, y_f64x4);
        sum_z_f64x4 = _mm256_add_pd(sum_z_f64x4, z_f64x4);
        __m256d const same_f64x4 = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(x_f64x4, first_x_f64x4, _CMP_EQ_OQ),
                                                               _mm256_cmp_pd(y_f64x4, first_y_f64x4, _CMP_EQ_OQ)),
                                                 _mm256_cmp_pd(z_f64x4, first_z_f64x4, _CMP_EQ_OQ));
        differing_f64x4 = _mm256_or_pd(
            differing_f64x4, _mm256_andnot_pd(same_f64x4, nk_shapes_valid_lanes_f64x4_haswell_(count - index)));
    }
    nk_f64_t const points_count = (nk_f64_t)count;
    centroid[0] = nk_reduce_add_f64x4_haswell_(sum_x_f64x4) / points_count;
    centroid[1] = nk_reduce_add_f64x4_haswell_(sum_y_f64x4) / points_count;
    centroid[2] = nk_reduce_add_f64x4_haswell_(sum_z_f64x4) / points_count;
    __m256d const centroid_x_f64x4 = _mm256_set1_pd(centroid[0]), centroid_y_f64x4 = _mm256_set1_pd(centroid[1]);
    __m256d const centroid_z_f64x4 = _mm256_set1_pd(centroid[2]);
    __m256d moments_f64x4[6];
    for (int entry = 0; entry != 6; ++entry) moments_f64x4[entry] = _mm256_setzero_pd();
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f32_haswell_(points + index * 3, count - index, &x_f64x4, &y_f64x4, &z_f64x4);
        __m256d const valid_f64x4 = nk_shapes_valid_lanes_f64x4_haswell_(count - index);
        x_f64x4 = _mm256_and_pd(valid_f64x4, _mm256_sub_pd(x_f64x4, centroid_x_f64x4));
        y_f64x4 = _mm256_and_pd(valid_f64x4, _mm256_sub_pd(y_f64x4, centroid_y_f64x4));
        z_f64x4 = _mm256_and_pd(valid_f64x4, _mm256_sub_pd(z_f64x4, centroid_z_f64x4));
        moments_f64x4[0] = _mm256_fmadd_pd(x_f64x4, x_f64x4, moments_f64x4[0]);
        moments_f64x4[1] = _mm256_fmadd_pd(y_f64x4, x_f64x4, moments_f64x4[1]);
        moments_f64x4[2] = _mm256_fmadd_pd(y_f64x4, y_f64x4, moments_f64x4[2]);
        moments_f64x4[3] = _mm256_fmadd_pd(z_f64x4, x_f64x4, moments_f64x4[3]);
        moments_f64x4[4] = _mm256_fmadd_pd(z_f64x4, y_f64x4, moments_f64x4[4]);
        moments_f64x4[5] = _mm256_fmadd_pd(z_f64x4, z_f64x4, moments_f64x4[5]);
    }
    for (int entry = 0; entry != 6; ++entry)
        covariance[entry] = nk_reduce_add_f64x4_haswell_(moments_f64x4[entry]) / points_count;
    return _mm256_movemask_pd(differing_f64x4)
               ? nk_shapes_sqrt_f64_haswell_(covariance[0] + covariance[2] + covariance[5])
               : 0;
}

/** @copydoc nk_shapes_pack_f16_haswell_ */
NUMKONG_INLINE void nk_shapes_pack_f32_haswell_(nk_f32_t const *points, nk_size_t count, nk_f64_t const *centroid,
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
    nk_jacobi_eigenanalysis_f64_haswell_(spreads, quaternion);
    nk_shapes_sorted_basis_f64_serial_(spreads, quaternion, 0x1p-16, basis, &upper_tied, &lower_tied);
    if (upper_tied && lower_tied) nk_shapes_pick_axis_f32_serial_(points, count, centroid, basis);
    else if (upper_tied || lower_tied) nk_shapes_turn_plane_f32_serial_(points, count, centroid, basis);
    nk_shapes_frame_f64_serial_(basis, upper_tied, header->frame, axes);
    __m256d axes_f64x4[9];
    for (int cell = 0; cell != 9; ++cell) axes_f64x4[cell] = _mm256_set1_pd(axes[cell] / scale);
    __m256d const centroid_x_f64x4 = _mm256_set1_pd(centroid[0]), centroid_y_f64x4 = _mm256_set1_pd(centroid[1]);
    __m256d const centroid_z_f64x4 = _mm256_set1_pd(centroid[2]);
    __m256d moments_f64x4[6], largest_f64x4 = _mm256_setzero_pd();
    for (int entry = 0; entry != 6; ++entry) moments_f64x4[entry] = _mm256_setzero_pd();
    __m256d x_f64x4, y_f64x4, z_f64x4;
    for (nk_size_t index = 0; index < count; index += 4) {
        nk_shapes_load_points_f32_haswell_(points + index * 3, count - index, &x_f64x4, &y_f64x4, &z_f64x4);
        __m256d const valid_f64x4 = nk_shapes_valid_lanes_f64x4_haswell_(count - index);
        x_f64x4 = _mm256_sub_pd(x_f64x4, centroid_x_f64x4), y_f64x4 = _mm256_sub_pd(y_f64x4, centroid_y_f64x4);
        z_f64x4 = _mm256_sub_pd(z_f64x4, centroid_z_f64x4);
        __m128 stored_f32x4[3];
        for (int axis = 0; axis != 3; ++axis) {
            __m256d const rotated_f64x4 = _mm256_fmadd_pd(
                z_f64x4, axes_f64x4[axis * 3 + 2],
                _mm256_fmadd_pd(y_f64x4, axes_f64x4[axis * 3 + 1], _mm256_mul_pd(x_f64x4, axes_f64x4[axis * 3])));
            stored_f32x4[axis] = _mm256_cvtpd_ps(_mm256_and_pd(valid_f64x4, rotated_f64x4));
        }
        _mm_storeu_ps(packed_x + index, stored_f32x4[0]), _mm_storeu_ps(packed_y + index, stored_f32x4[1]);
        _mm_storeu_ps(packed_z + index, stored_f32x4[2]);
        // The spreads describe the stored points, so the sweep measures them after rounding
        x_f64x4 = _mm256_cvtps_pd(stored_f32x4[0]), y_f64x4 = _mm256_cvtps_pd(stored_f32x4[1]);
        z_f64x4 = _mm256_cvtps_pd(stored_f32x4[2]);
        __m256d const xx_f64x4 = _mm256_mul_pd(x_f64x4, x_f64x4), yy_f64x4 = _mm256_mul_pd(y_f64x4, y_f64x4);
        __m256d const zz_f64x4 = _mm256_mul_pd(z_f64x4, z_f64x4);
        largest_f64x4 = _mm256_max_pd(largest_f64x4, _mm256_add_pd(_mm256_add_pd(xx_f64x4, yy_f64x4), zz_f64x4));
        moments_f64x4[0] = _mm256_add_pd(moments_f64x4[0], xx_f64x4);
        moments_f64x4[1] = _mm256_fmadd_pd(y_f64x4, x_f64x4, moments_f64x4[1]);
        moments_f64x4[2] = _mm256_add_pd(moments_f64x4[2], yy_f64x4);
        moments_f64x4[3] = _mm256_fmadd_pd(z_f64x4, x_f64x4, moments_f64x4[3]);
        moments_f64x4[4] = _mm256_fmadd_pd(z_f64x4, y_f64x4, moments_f64x4[4]);
        moments_f64x4[5] = _mm256_add_pd(moments_f64x4[5], zz_f64x4);
    }
    for (nk_size_t index = (count + 3) & ~(nk_size_t)3; index < axis_stride; index += 4)
        for (int axis = 0; axis != 3; ++axis) _mm_storeu_ps(packed_x + axis * axis_stride + index, _mm_setzero_ps());
    nk_f64_t moments[6];
    for (int entry = 0; entry != 6; ++entry)
        moments[entry] = nk_reduce_add_f64x4_haswell_(moments_f64x4[entry]) / (nk_f64_t)count;
    nk_jacobi_eigenanalysis_f64_haswell_(moments, quaternion);
    nk_shapes_finalize_pack_f64_serial_(header, count, centroid, moments,
                                        nk_shapes_sqrt_f64_haswell_(nk_reduce_max_f64x4_haswell_(largest_f64x4)));
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f16_haswell_(nk_f16_t const *points, nk_size_t count, void *packed) {
    if (!nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;
    nk_f32_t centroid[3], covariance[6];
    nk_shapes_moments_f16_haswell_(points, count, centroid, covariance);
    nk_shapes_pack_f16_haswell_(points, count, centroid, covariance, 1, packed);
    nk_f32_t const scale = nk_shapes_safe_scale_f16_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f16_haswell_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f16_haswell_(nk_f16_t const *points, nk_size_t count,
                                                                        void *packed) {
    if (!nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;
    nk_f32_t centroid[3], covariance[6];
    nk_f32_t const radius = nk_shapes_moments_f16_haswell_(points, count, centroid, covariance);
    nk_shapes_pack_f16_haswell_(points, count, centroid, covariance, nk_shapes_normalized_scale_f32_serial_(radius),
                                packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f32_haswell_(nk_f32_t const *points, nk_size_t count, void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_shapes_moments_f32_haswell_(points, count, centroid, covariance);
    nk_shapes_pack_f32_haswell_(points, count, centroid, covariance, 1, packed);
    nk_f64_t const scale = nk_shapes_safe_scale_f32_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f32_haswell_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f32_haswell_(nk_f32_t const *points, nk_size_t count,
                                                                        void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_f64_t const radius = nk_shapes_moments_f32_haswell_(points, count, centroid, covariance);
    nk_shapes_pack_f32_haswell_(points, count, centroid, covariance, nk_shapes_normalized_scale_f64_serial_(radius),
                                packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_f64_haswell_(nk_f64_t const *points, nk_size_t count, void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_shapes_moments_f64_serial_(points, count, centroid, covariance);
    nk_shapes_pack_f64_serial_(points, count, centroid, covariance, 1, packed);
    nk_f64_t const scale = nk_shapes_safe_scale_f64_serial_(points, count, centroid, packed);
    if (scale != 1) nk_shapes_pack_f64_serial_(points, count, centroid, covariance, scale, packed);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_f64_haswell_(nk_f64_t const *points, nk_size_t count,
                                                                        void *packed) {
    nk_f64_t centroid[3], covariance[6];
    nk_f64_t const radius = nk_shapes_moments_f64_serial_(points, count, centroid, covariance);
    nk_shapes_pack_f64_serial_(points, count, centroid, covariance, nk_shapes_normalized_scale_f64_serial_(radius),
                               packed);
    return nk_success_k;
}

/** Σ‖xᵢ′‖² of a pack of @c f16 points, 8 points per step through the zero padding. */
NUMKONG_INLINE nk_f32_t nk_rmsds_norm_f16_haswell_(void const *packed) {
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)packed)->points;
    nk_size_t axis_stride;
    nk_f16_t const *axes = nk_shapes_packed_axes_f16_serial_(packed, &axis_stride);
    __m256 norm_f32x8 = _mm256_setzero_ps();

    for (int axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0; index < count; index += 8) {
            __m256 const values_f32x8 = _mm256_cvtph_ps(
                _mm_loadu_si128((__m128i const *)(axes + axis * axis_stride + index)));
            norm_f32x8 = _mm256_fmadd_ps(values_f32x8, values_f32x8, norm_f32x8);
        }
    return nk_reduce_add_f32x8_haswell_(norm_f32x8);
}

/** Superposed RMSD of one pair of @c f16 packs with Ga and Gb in @p row_norm and @p column_norm ,
 *  M in @c f32, both frames on the larger unit. */
NUMKONG_INLINE nk_f32_t nk_rmsds_pair_f16_haswell_(void const *row_packed, void const *column_packed, nk_f32_t row_norm,
                                                   nk_f32_t column_norm) {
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
    __m256 sums_f32x8[9], a_f32x8[3], b_f32x8[3];

    for (int cell = 0; cell != 9; ++cell) sums_f32x8[cell] = _mm256_setzero_ps();
    for (nk_size_t index = 0; index < count; index += 8) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f32x8[axis] = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(a_axes + axis * axis_stride + index)));
            b_f32x8[axis] = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)(b_axes + axis * axis_stride + index)));
        }
        for (int row = 0; row != 3; ++row)
            for (int column = 0; column != 3; ++column)
                sums_f32x8[row * 3 + column] = _mm256_fmadd_ps(a_f32x8[row], b_f32x8[column],
                                                               sums_f32x8[row * 3 + column]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f32_t cross_covariance[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_reduce_add_f32x8_haswell_(sums_f32x8[cell]) * (factors[0] * factors[1]);
    nk_f32_t const norms_squared = row_norm * factors[0] * factors[0] + column_norm * factors[1] * factors[1];
    nk_f32_t const residual = nk_rmsds_folded_f32_serial_(cross_covariance, norms_squared);
    return unit * nk_shapes_sqrt_f32_haswell_(residual / (nk_f32_t)count);
}

/** Superposed RMSD of one pair of @c f32 packs: H in @c f64, then the residuals in plain @c f64,
 *  4 points per step through the zero padding. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f32_haswell_(void const *row_packed, void const *column_packed) {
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
    __m256d sums_f64x4[9], a_f64x4[3], b_f64x4[3];
    for (int cell = 0; cell != 9; ++cell) sums_f64x4[cell] = _mm256_setzero_pd();
    for (nk_size_t index = 0; index < count; index += 4) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f64x4[axis] = _mm256_cvtps_pd(_mm_loadu_ps(a_axes + axis * axis_stride + index));
            b_f64x4[axis] = _mm256_cvtps_pd(_mm_loadu_ps(b_axes + axis * axis_stride + index));
        }
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                sums_f64x4[column * 3 + row] = _mm256_fmadd_pd(b_f64x4[column], a_f64x4[row],
                                                               sums_f64x4[column * 3 + row]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f64_t cross_covariance[9], rotation[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_reduce_add_f64x4_haswell_(sums_f64x4[cell]) * (factors[0] * factors[1]);
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    // The residuals start from the frame on the unit, R or Rᵀ times the other frame's factor
    int const transposed = factors[0] != 1;
    nk_f32_t const *base_axes = transposed ? b_axes : a_axes, *other_axes = transposed ? a_axes : b_axes;
    __m256d rotation_f64x4[9];
    for (int cell = 0; cell != 9; ++cell)
        rotation_f64x4[cell] = _mm256_set1_pd((transposed ? rotation[cell % 3 * 3 + cell / 3] : rotation[cell]) *
                                              factors[!transposed]);
    __m256d sum_f64x4 = _mm256_setzero_pd();
    for (nk_size_t index = 0; index < count; index += 4) {
        for (int axis = 0; axis != 3; ++axis)
            b_f64x4[axis] = _mm256_cvtps_pd(_mm_loadu_ps(other_axes + axis * axis_stride + index));
        for (int axis = 0; axis != 3; ++axis) {
            __m256d residual_f64x4 = _mm256_cvtps_pd(_mm_loadu_ps(base_axes + axis * axis_stride + index));
            for (int column = 0; column != 3; ++column)
                residual_f64x4 = _mm256_fnmadd_pd(rotation_f64x4[axis * 3 + column], b_f64x4[column], residual_f64x4);
            sum_f64x4 = _mm256_fmadd_pd(residual_f64x4, residual_f64x4, sum_f64x4);
        }
    }
    return unit * nk_shapes_sqrt_f64_haswell_(nk_reduce_add_f64x4_haswell_(sum_f64x4) / (nk_f64_t)count);
}

/** Superposed RMSD of one pair of @c f64 packs, like the @c f32 pair with H and the residuals
 *  compensated, 4 points per step through the zero padding. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f64_haswell_(void const *row_packed, void const *column_packed) {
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
    __m256d sums_f64x4[9], compensations_f64x4[9], a_f64x4[3], b_f64x4[3];
    for (int cell = 0; cell != 9; ++cell)
        sums_f64x4[cell] = _mm256_setzero_pd(), compensations_f64x4[cell] = _mm256_setzero_pd();
    for (nk_size_t index = 0; index < count; index += 4) {
        for (int axis = 0; axis != 3; ++axis) {
            a_f64x4[axis] = _mm256_loadu_pd(a_axes + axis * axis_stride + index);
            b_f64x4[axis] = _mm256_loadu_pd(b_axes + axis * axis_stride + index);
        }
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                nk_dot2_f64x4_haswell_(&sums_f64x4[column * 3 + row], &compensations_f64x4[column * 3 + row],
                                       b_f64x4[column], a_f64x4[row]);
    }
    // The stored points bound every sum, so the powers of two moving them onto the unit come after
    nk_f64_t cross_covariance[9], rotation[9];
    for (int cell = 0; cell != 9; ++cell)
        cross_covariance[cell] = nk_dot_stable_sum_f64x4_haswell_(sums_f64x4[cell], compensations_f64x4[cell]) *
                                 (factors[0] * factors[1]);
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    // The residuals start from the frame on the unit, R or Rᵀ times the other frame's factor
    int const transposed = factors[0] != 1;
    nk_f64_t const *base_axes = transposed ? b_axes : a_axes, *other_axes = transposed ? a_axes : b_axes;
    __m256d rotation_f64x4[9];
    for (int cell = 0; cell != 9; ++cell)
        rotation_f64x4[cell] = _mm256_set1_pd((transposed ? rotation[cell % 3 * 3 + cell / 3] : rotation[cell]) *
                                              factors[!transposed]);
    __m256d sum_f64x4 = _mm256_setzero_pd(), compensation_f64x4 = _mm256_setzero_pd();
    for (nk_size_t index = 0; index < count; index += 4) {
        for (int axis = 0; axis != 3; ++axis) b_f64x4[axis] = _mm256_loadu_pd(other_axes + axis * axis_stride + index);
        for (int axis = 0; axis != 3; ++axis) {
            __m256d residual_f64x4 = _mm256_loadu_pd(base_axes + axis * axis_stride + index);
            for (int column = 0; column != 3; ++column)
                residual_f64x4 = _mm256_fnmadd_pd(rotation_f64x4[axis * 3 + column], b_f64x4[column], residual_f64x4);
            nk_dot2_f64x4_haswell_(&sum_f64x4, &compensation_f64x4, residual_f64x4, residual_f64x4);
        }
    }
    return unit * nk_shapes_sqrt_f64_haswell_(nk_dot_stable_sum_f64x4_haswell_(sum_f64x4, compensation_f64x4) /
                                              (nk_f64_t)count);
}

/** @copydoc nk_warpingprocrustes_stage_f32_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_stage_f32_haswell_(nk_warpingprocrustes_row_f32_t const *row) {
    __m256 const x_f32x8 = _mm256_set1_ps(row->x), y_f32x8 = _mm256_set1_ps(row->y), z_f32x8 = _mm256_set1_ps(row->z);

    for (nk_size_t column = 0; column < row->columns; column += 8) {
        nk_size_t const count = row->columns - column < 8 ? row->columns - column : 8;
        __m256i const lanes_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)count),
                                                       _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        __m256 const diagonal_f32x8 = _mm256_maskload_ps(row->previous + column, lanes_i32x8),
                     up_f32x8 = _mm256_maskload_ps(row->previous + column + 1, lanes_i32x8);
        __m256 const takes_diagonal_f32x8 = _mm256_cmp_ps(diagonal_f32x8, up_f32x8, _CMP_LE_OQ);
        __m256 const delta_x_f32x8 = _mm256_sub_ps(x_f32x8, _mm256_maskload_ps(row->moved_x + column, lanes_i32x8)),
                     delta_y_f32x8 = _mm256_sub_ps(y_f32x8, _mm256_maskload_ps(row->moved_y + column, lanes_i32x8));
        __m256 const delta_z_f32x8 = _mm256_sub_ps(z_f32x8, _mm256_maskload_ps(row->moved_z + column, lanes_i32x8));
        _mm256_maskstore_ps(row->staged + column, lanes_i32x8,
                            _mm256_blendv_ps(up_f32x8, diagonal_f32x8, takes_diagonal_f32x8));
        _mm256_maskstore_ps(row->costs + column, lanes_i32x8,
                            _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(delta_x_f32x8, delta_x_f32x8),
                                                        _mm256_mul_ps(delta_y_f32x8, delta_y_f32x8)),
                                          _mm256_mul_ps(delta_z_f32x8, delta_z_f32x8)));
        unsigned const diagonal_bits = (unsigned)_mm256_movemask_ps(takes_diagonal_f32x8);
        for (nk_size_t lane = 0; lane != count; ++lane)
            row->steps[column + lane] = (diagonal_bits >> lane) & 1 ? nk_alignments_diagonal_k : nk_alignments_up_k;
    }
}

/** @copydoc nk_warpingprocrustes_search_f64_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_search_f64_haswell_(nk_warpingprocrustes_views_f64_serial_t const *views,
                                                             nk_warpingprocrustes_pair_f64_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_alignments_grid_f64_serial_t grid;
        nk_warpingprocrustes_round_init_f64_serial_(views, pair, round, &grid);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_costs_f64_serial_(views, pair, &grid, row);
            nk_warping_row_init_f64_serial_(&grid, row, 0, pair->columns);
            nk_warping_stage_f64_haswell_(&grid, row, 0, pair->columns);
            nk_warping_sweep_f64_serial_(&grid, row, 0, pair->columns);
        }
        nk_warpingprocrustes_round_finalize_f64_serial_(views, pair, &grid);
    }
}

/** @copydoc nk_warpingprocrustes_search_f32_serial_ */
NUMKONG_INLINE void nk_warpingprocrustes_search_f32_haswell_(nk_warpingprocrustes_views_f32_serial_t *views,
                                                             nk_warpingprocrustes_pair_f32_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_warpingprocrustes_round_init_f32_serial_(views, pair, round);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_row_f32_t const staging = nk_warpingprocrustes_row_f32_serial_(views, row);
            nk_warpingprocrustes_stage_f32_haswell_(&staging);
            nk_warping_sweep_f32_serial_(&views->grid, row);
        }
        nk_warpingprocrustes_round_finalize_f32_serial_(views, pair);
    }
}

#if NUMKONG_TARGET_HASWELL
#if NUMKONG_FAMILY_SHAPES

NUMKONG_API nk_status_t nk_shapes_pack_size_f64_haswell(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f64_haswell(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f64_haswell_(points + (nk_size_t)offsets[cloud] * 3,
                                                   offsets[cloud + 1] - offsets[cloud],
                                                   nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_haswell(nk_f64_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f64_haswell_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f32_haswell(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f32_haswell(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f32_haswell_(points + (nk_size_t)offsets[cloud] * 3,
                                                   offsets[cloud + 1] - offsets[cloud],
                                                   nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_haswell(nk_f32_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f32_haswell_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f16_haswell(nk_u32_t const *offsets, nk_size_t clouds,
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

NUMKONG_API nk_status_t nk_shapes_pack_f16_haswell(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f16_haswell_(points + (nk_size_t)offsets[cloud] * 3,
                                                   offsets[cloud + 1] - offsets[cloud],
                                                   nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_haswell(nk_f16_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_status_t status = nk_shapes_pack_init_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f16_haswell_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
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
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            if (views.outer_count) nk_shapes_chamfer_flips_f16_haswell_(&views, pair_limit, chamfers);
            nk_shapes_best_flip_f32_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f32_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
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
            nk_shapes_hausdorff_flips_f16_haswell_(nk_shapes_pack_serial_(a_packed, row),
                                                   nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f32_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f32_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f64_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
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
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            if (views.outer_count) nk_shapes_chamfer_flips_f32_haswell_(&views, pair_limit, chamfers);
            nk_shapes_best_flip_f64_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f64_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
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
            nk_shapes_hausdorff_flips_f32_haswell_(nk_shapes_pack_serial_(a_packed, row),
                                                   nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f64_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_haswell(void const *a_host, void const *a_device,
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
                results_row[column] = pair.unit * nk_sqrt_f32_serial_(nk_shapes_wasserstein_procrustes_f16_haswell_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F32_INF;
            if (rotation) nk_shapes_pair_rotation_f16_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_haswell(void const *a_host, void const *a_device,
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
                nk_f32_t const loss = nk_shapes_gromov_wasserstein_f16_haswell_(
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

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_haswell(void const *a_host, void const *a_device,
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
                results_row[column] = pair.unit * nk_sqrt_f64_serial_(nk_shapes_wasserstein_procrustes_f32_haswell_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_haswell(void const *a_host, void const *a_device,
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
                nk_f64_t const loss = nk_shapes_gromov_wasserstein_f32_haswell_(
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

NUMKONG_API nk_status_t nk_rmsds_packed_f64_haswell(void const *a_host, void const *a_device, void const *b_host,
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
            results_row[column] = nk_rmsds_pair_f64_haswell_(nk_shapes_pack_serial_(a_packed, row),
                                                             nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f32_haswell(void const *a_host, void const *a_device, void const *b_host,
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
            results_row[column] = nk_rmsds_pair_f32_haswell_(nk_shapes_pack_serial_(a_packed, row),
                                                             nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_haswell(void const *a_host, void const *a_device, void const *b_host,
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
            row_norms[row - row_begin] = nk_rmsds_norm_f16_haswell_(nk_shapes_pack_serial_(a_packed, row));
        for (nk_size_t column_begin = 0; column_begin < columns; column_begin += nk_rmsds_tile_frames_k) {
            nk_size_t const column_end = column_begin + nk_rmsds_tile_frames_k < columns
                                             ? column_begin + nk_rmsds_tile_frames_k
                                             : columns;
            for (nk_size_t column = column_begin; column != column_end; ++column)
                column_norms[column - column_begin] = nk_rmsds_norm_f16_haswell_(
                    nk_shapes_pack_serial_(b_packed, column));
            nk_size_t const tile_columns = column_end - column_begin;
            for (nk_size_t cell = 0; cell != (row_end - row_begin) * tile_columns; ++cell) {
                nk_size_t const row = row_begin + cell / tile_columns, column = column_begin + cell % tile_columns;
                nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
                results_row[column] = nk_rmsds_pair_f16_haswell_(
                    nk_shapes_pack_serial_(a_packed, row), nk_shapes_pack_serial_(b_packed, column),
                    row_norms[row - row_begin], column_norms[column - column_begin]);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_f16_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_f32_serial_(row_points, column_points);
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_haswell(nk_size_t row_points,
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

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_haswell(nk_size_t row_points,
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

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_haswell(nk_size_t row_points,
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

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_haswell(nk_size_t row_points,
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

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f32_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_haswell(void const *a_host, void const *a_device,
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
            nk_warpingprocrustes_search_f64_haswell_(&views, &pair);
            nk_warpingprocrustes_pair_finalize_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_haswell(void const *a_host, void const *a_device,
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
            nk_warpingprocrustes_search_f64_haswell_(&views, &pair);
            nk_warpingprocrustes_pair_finalize_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_haswell(void const *a_host, void const *a_device,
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
            nk_warpingprocrustes_search_f32_haswell_(&views, &pair);
            nk_warpingprocrustes_pair_finalize_f32_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

#endif // NUMKONG_FAMILY_SHAPES

#endif // NUMKONG_TARGET_HASWELL

#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SHAPES_HASWELL_H
