/**
 *  @file include/numkong/alignments/skylake.h
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments and dynamic time warping for Skylake CPUs.
 *
 *  @sa c/numkong/alignments.h
 *  @sa include/numkong/alignments/serial.h
 *
 *  Superposition sums its passes over the pairs 8 lanes at a time, so it differs from serial only
 *  in the order of its sums. Each row's stage, the part of the dynamic programs every column
 *  computes on its own, runs 8 columns a step: warping's lesser of the diagonal and upper
 *  neighbours, and an alignment's upper gap and diagonal sum. The serial sweep then runs the
 *  recurrence along the staged row, and every lane rounds as the serial stage does, so both
 *  programs hold to serial's error bound.
 */
#ifndef NUMKONG_ALIGNMENTS_SKYLAKE_H
#define NUMKONG_ALIGNMENTS_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/types.h"
#include "numkong/alignments/serial.h" // `nk_warping_sweep_f64_serial_`, `nk_alignment_sweep_f64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_SKYLAKE // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

/** The first @p count of 8 lanes, as AVX-512 masked moves take them. */
NUMKONG_INLINE __mmask8 nk_alignments_lanes_skylake_(nk_size_t count) {
    return (__mmask8)(count < 8 ? (1u << count) - 1 : 0xFFu);
}

/** @copydoc nk_alignments_add_f64_serial_ */
NUMKONG_INLINE __m512d nk_alignments_add_f64_skylake_(__m512d sum_f64x8, __m512d *compensation_f64x8,
                                                      __m512d addend_f64x8, int compensated) {
    __m512d const running_sum_f64x8 = _mm512_add_pd(sum_f64x8, addend_f64x8);
    if (!compensated) return running_sum_f64x8;
    __m512d const recovered_addend_f64x8 = _mm512_sub_pd(running_sum_f64x8, sum_f64x8);
    __m512d const error_f64x8 = _mm512_add_pd(
        _mm512_sub_pd(sum_f64x8, _mm512_sub_pd(running_sum_f64x8, recovered_addend_f64x8)),
        _mm512_sub_pd(addend_f64x8, recovered_addend_f64x8));
    // Finite lanes read from their exponent bits, which fast-math flags can't fold
    __mmask8 const finite_m8 = _mm512_cmplt_epi64_mask(
        _mm512_and_si512(_mm512_castpd_si512(running_sum_f64x8), _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFll)),
        _mm512_set1_epi64(0x7FF0000000000000ll));
    *compensation_f64x8 = _mm512_maskz_add_pd(finite_m8, *compensation_f64x8, error_f64x8);
    return running_sum_f64x8;
}

/** @copydoc nk_warping_stage_f64_serial_ */
NUMKONG_INLINE void nk_warping_stage_f64_skylake_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row, nk_size_t begin,
                                                  nk_size_t end) {
    int const parity = (int)(row & 1);
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    for (nk_size_t column = begin; column < end; column += 8) {
        __mmask8 const lanes_m8 = nk_alignments_lanes_skylake_(end - column);
        __m512d const diagonal_f64x8 = _mm512_maskz_loadu_pd(lanes_m8, previous + column);
        __m512d const diagonal_compensation_f64x8 = _mm512_maskz_loadu_pd(lanes_m8, previous_compensations + column);
        __m512d const up_f64x8 = _mm512_maskz_loadu_pd(lanes_m8, previous + column + 1);
        __m512d const up_compensation_f64x8 = _mm512_maskz_loadu_pd(lanes_m8, previous_compensations + column + 1);
        __mmask8 const takes_diagonal_m8 = _mm512_cmp_pd_mask(
            _mm512_add_pd(diagonal_f64x8, diagonal_compensation_f64x8), _mm512_add_pd(up_f64x8, up_compensation_f64x8),
            _CMP_LE_OQ);
        _mm512_mask_storeu_pd(grid->staged + column - begin, lanes_m8,
                              _mm512_mask_blend_pd(takes_diagonal_m8, up_f64x8, diagonal_f64x8));
        _mm512_mask_storeu_pd(
            grid->staged_compensations + column - begin, lanes_m8,
            _mm512_mask_blend_pd(takes_diagonal_m8, up_compensation_f64x8, diagonal_compensation_f64x8));
        unsigned const diagonal_bits = (unsigned)takes_diagonal_m8;
        for (nk_size_t lane = 0; lane != 8 && column + lane < end; ++lane)
            steps[column + lane] = (diagonal_bits >> lane) & 1 ? nk_alignments_diagonal_k : nk_alignments_up_k;
    }
}

/** @copydoc nk_alignment_stage_f64_serial_ */
NUMKONG_INLINE void nk_alignment_stage_f64_skylake_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                    nk_size_t begin, nk_size_t end, nk_f64_t gap_open,
                                                    nk_f64_t gap_extend) {
    int const parity = (int)(row & 1), compensated = grid->compensated;
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_f64_t const *previous_gaps = grid->gaps[parity ^ 1];
    nk_f64_t const *previous_gap_compensations = grid->gap_compensations[parity ^ 1];
    nk_f64_t *current_gaps = grid->gaps[parity], *current_gap_compensations = grid->gap_compensations[parity];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    __m512d const open_f64x8 = _mm512_set1_pd(-gap_open), extend_f64x8 = _mm512_set1_pd(-gap_extend),
                  unreachable_f64x8 = _mm512_set1_pd(-NUMKONG_F64_INF);
    for (nk_size_t column = begin; column < end; column += 8) {
        __mmask8 const lanes_m8 = nk_alignments_lanes_skylake_(end - column);
        __m512d open_compensation_f64x8 = _mm512_maskz_loadu_pd(lanes_m8, previous_compensations + column + 1);
        __m512d extend_compensation_f64x8 = _mm512_maskz_loadu_pd(lanes_m8, previous_gap_compensations + column + 1);
        __m512d const up_open_f64x8 = nk_alignments_add_f64_skylake_(
            _mm512_maskz_loadu_pd(lanes_m8, previous + column + 1), &open_compensation_f64x8, open_f64x8, compensated);
        __m512d const up_extend_f64x8 = nk_alignments_add_f64_skylake_(
            _mm512_maskz_loadu_pd(lanes_m8, previous_gaps + column + 1), &extend_compensation_f64x8, extend_f64x8,
            compensated);
        __mmask8 const opens_m8 = _mm512_cmp_pd_mask(_mm512_add_pd(up_open_f64x8, open_compensation_f64x8),
                                                     _mm512_add_pd(up_extend_f64x8, extend_compensation_f64x8),
                                                     _CMP_GE_OQ);
        _mm512_mask_storeu_pd(current_gaps + column + 1, lanes_m8,
                              _mm512_mask_blend_pd(opens_m8, up_extend_f64x8, up_open_f64x8));
        _mm512_mask_storeu_pd(current_gap_compensations + column + 1, lanes_m8,
                              _mm512_mask_blend_pd(opens_m8, extend_compensation_f64x8, open_compensation_f64x8));
        unsigned const open_bits = (unsigned)opens_m8;
        for (nk_size_t lane = 0; lane != 8 && column + lane < end; ++lane)
            steps[column + lane] = (open_bits >> lane) & 1 ? 0 : nk_alignments_up_extends_k;
        __m512d const neighbour_f64x8 = _mm512_maskz_loadu_pd(lanes_m8, previous + column);
        __m512d const neighbour_compensation_f64x8 = _mm512_maskz_loadu_pd(lanes_m8, previous_compensations + column);
        __m512d diagonal_compensation_f64x8 = neighbour_compensation_f64x8;
        __m512d const diagonal_f64x8 = nk_alignments_add_f64_skylake_(
            neighbour_f64x8, &diagonal_compensation_f64x8,
            _mm512_maskz_loadu_pd(lanes_m8, grid->scores + column - begin), compensated);
        __mmask8 const reachable_m8 = _mm512_cmp_pd_mask(neighbour_f64x8, unreachable_f64x8, _CMP_NEQ_OQ);
        _mm512_mask_storeu_pd(grid->staged + column - begin, lanes_m8,
                              _mm512_mask_blend_pd(reachable_m8, unreachable_f64x8, diagonal_f64x8));
        _mm512_mask_storeu_pd(
            grid->staged_compensations + column - begin, lanes_m8,
            _mm512_mask_blend_pd(reachable_m8, neighbour_compensation_f64x8, diagonal_compensation_f64x8));
    }
}

/** Loads coordinate @p axis of the 8 points of @p chain at @p indices that @p lanes_m8 keeps,
 *  widened to @c f64 . */
NUMKONG_INLINE __m512d nk_alignments_gather_f64_skylake_(nk_alignments_chain_serial_t const *chain,
                                                         __m512i indices_i64x8, __mmask8 lanes_m8, int axis) {
    __m512i const offsets_i64x8 = _mm512_add_epi64(
        _mm512_mullo_epi64(indices_i64x8, _mm512_set1_epi64((long long)chain->point_step)),
        _mm512_set1_epi64((long long)(axis * chain->axis_step)));
    if (chain->wide) return _mm512_mask_i64gather_pd(_mm512_setzero_pd(), lanes_m8, offsets_i64x8, chain->points, 8);
    return _mm512_cvtps_pd(_mm512_mask_i64gather_ps(_mm256_setzero_ps(), lanes_m8, offsets_i64x8, chain->points, 4));
}

/** The rebased points of the up to 8 pairs from @p pair that @p lanes_m8 keeps, chain @p a 's and
 *  chain @p b 's, axis after axis. */
NUMKONG_INLINE void nk_superposition_points_skylake_(nk_superposition_pass_t const *pass, nk_size_t pair,
                                                     __mmask8 lanes_m8, __m512d *a_point_f64x8,
                                                     __m512d *b_point_f64x8) {
    __m512i const a_indices_i64x8 = _mm512_cvtepu32_epi64(_mm256_maskz_loadu_epi32(lanes_m8, pass->pairs_a + pair));
    __m512i const b_indices_i64x8 = _mm512_cvtepu32_epi64(_mm256_maskz_loadu_epi32(lanes_m8, pass->pairs_b + pair));
    for (int axis = 0; axis != 3; ++axis)
        a_point_f64x8[axis] = _mm512_mul_pd(
            nk_alignments_gather_f64_skylake_(&pass->a, a_indices_i64x8, lanes_m8, axis),
            _mm512_set1_pd(pass->a_rebase)),
        b_point_f64x8[axis] = _mm512_mul_pd(
            nk_alignments_gather_f64_skylake_(&pass->b, b_indices_i64x8, lanes_m8, axis),
            _mm512_set1_pd(pass->b_rebase));
}

/** Meets the lanes' sums of @p count entries lane after lane, as the serial sum meets the pairs. */
NUMKONG_INLINE void nk_superposition_reduce_f64_skylake_(__m512d const *totals_f64x8, __m512d const *errors_f64x8,
                                                         int count, int compensated, nk_f64_t *sums) {
    for (int entry = 0; entry != count; ++entry) {
        nk_f64_t lane_totals[8], lane_errors[8], total = 0, error = 0;
        _mm512_storeu_pd(lane_totals, totals_f64x8[entry]), _mm512_storeu_pd(lane_errors, errors_f64x8[entry]);
        for (int lane = 0; lane != 8; ++lane) {
            total = nk_alignments_add_f64_serial_(total, &error, lane_totals[lane], compensated);
            error += lane_errors[lane];
        }
        sums[entry] = nk_f64_compensated_sum_(total, error);
    }
}

/** @copydoc nk_superposition_coordinates_serial_ */
NUMKONG_INLINE void nk_superposition_coordinates_skylake_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    __m512d totals_f64x8[6], errors_f64x8[6], points_f64x8[6];
    for (int entry = 0; entry != 6; ++entry)
        totals_f64x8[entry] = _mm512_setzero_pd(), errors_f64x8[entry] = _mm512_setzero_pd();
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 8) {
        __mmask8 const lanes_m8 = nk_alignments_lanes_skylake_(pass->pairs - pair);
        nk_superposition_points_skylake_(pass, pair, lanes_m8, points_f64x8, points_f64x8 + 3);
        for (int entry = 0; entry != 6; ++entry)
            totals_f64x8[entry] = nk_alignments_add_f64_skylake_(totals_f64x8[entry], &errors_f64x8[entry],
                                                                 _mm512_maskz_mov_pd(lanes_m8, points_f64x8[entry]),
                                                                 pass->compensated);
    }
    nk_superposition_reduce_f64_skylake_(totals_f64x8, errors_f64x8, 6, pass->compensated, sums);
}

/** @copydoc nk_superposition_products_serial_ */
NUMKONG_INLINE void nk_superposition_products_skylake_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    __m512d totals_f64x8[9], errors_f64x8[9], a_point_f64x8[3], b_point_f64x8[3];
    for (int entry = 0; entry != 9; ++entry)
        totals_f64x8[entry] = _mm512_setzero_pd(), errors_f64x8[entry] = _mm512_setzero_pd();
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 8) {
        __mmask8 const lanes_m8 = nk_alignments_lanes_skylake_(pass->pairs - pair);
        nk_superposition_points_skylake_(pass, pair, lanes_m8, a_point_f64x8, b_point_f64x8);
        for (int axis = 0; axis != 3; ++axis)
            a_point_f64x8[axis] = _mm512_sub_pd(a_point_f64x8[axis], _mm512_set1_pd(pass->a_centroid[axis])),
            b_point_f64x8[axis] = _mm512_sub_pd(b_point_f64x8[axis], _mm512_set1_pd(pass->b_centroid[axis]));
        for (int entry = 0; entry != 9; ++entry)
            totals_f64x8[entry] = nk_alignments_add_f64_skylake_(
                totals_f64x8[entry], &errors_f64x8[entry],
                _mm512_maskz_mov_pd(lanes_m8, _mm512_mul_pd(a_point_f64x8[entry / 3], b_point_f64x8[entry % 3])),
                pass->compensated);
    }
    nk_superposition_reduce_f64_skylake_(totals_f64x8, errors_f64x8, 9, pass->compensated, sums);
}

/** @copydoc nk_superposition_residuals_serial_ */
NUMKONG_INLINE nk_f64_t nk_superposition_residuals_skylake_(nk_superposition_pass_t const *pass) {
    __m512d total_f64x8 = _mm512_setzero_pd(), error_f64x8 = _mm512_setzero_pd(), a_point_f64x8[3], b_point_f64x8[3];
    nk_f64_t const *rotation = pass->rotation;
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 8) {
        __mmask8 const lanes_m8 = nk_alignments_lanes_skylake_(pass->pairs - pair);
        nk_superposition_points_skylake_(pass, pair, lanes_m8, a_point_f64x8, b_point_f64x8);
        for (int axis = 0; axis != 3; ++axis)
            a_point_f64x8[axis] = _mm512_mul_pd(
                _mm512_sub_pd(a_point_f64x8[axis], _mm512_set1_pd(pass->a_centroid[axis])),
                _mm512_set1_pd(pass->a_to_common)),
            b_point_f64x8[axis] = _mm512_mul_pd(
                _mm512_sub_pd(b_point_f64x8[axis], _mm512_set1_pd(pass->b_centroid[axis])),
                _mm512_set1_pd(pass->b_to_common));
        for (int axis = 0; axis != 3; ++axis) {
            __m512d const delta_f64x8 = _mm512_sub_pd(
                _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(rotation[axis * 3]), a_point_f64x8[0]),
                                            _mm512_mul_pd(_mm512_set1_pd(rotation[axis * 3 + 1]), a_point_f64x8[1])),
                              _mm512_mul_pd(_mm512_set1_pd(rotation[axis * 3 + 2]), a_point_f64x8[2])),
                b_point_f64x8[axis]);
            total_f64x8 = nk_alignments_add_f64_skylake_(
                total_f64x8, &error_f64x8, _mm512_maskz_mov_pd(lanes_m8, _mm512_mul_pd(delta_f64x8, delta_f64x8)),
                pass->compensated);
        }
    }
    nk_f64_t squares;
    nk_superposition_reduce_f64_skylake_(&total_f64x8, &error_f64x8, 1, pass->compensated, &squares);
    return squares;
}

/** @copydoc nk_superposition_chains_serial_ */
NUMKONG_INLINE void nk_superposition_chains_skylake_(nk_alignments_chain_serial_t const *a,
                                                     nk_alignments_chain_serial_t const *b, nk_u32_t const *pairs_a,
                                                     nk_u32_t const *pairs_b, nk_size_t pairs, int compensated,
                                                     nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd) {
    nk_superposition_pass_t pass;
    nk_f64_t sums[9];
    if (!nk_superposition_open_serial_(&pass, a, b, pairs_a, pairs_b, pairs, compensated, rotation, translation, rmsd))
        return;
    nk_superposition_coordinates_skylake_(&pass, sums);
    nk_superposition_centroids_serial_(&pass, sums);
    if (pairs >= 3) {
        nk_superposition_products_skylake_(&pass, sums);
        nk_superposition_rotation_serial_(sums, rotation);
    }
    nk_superposition_translation_serial_(&pass, rotation, translation);
    *rmsd = nk_superposition_rmsd_serial_(&pass, nk_superposition_residuals_skylake_(&pass));
}

#if NUMKONG_FAMILY_ALIGNMENTS
NUMKONG_API nk_status_t nk_superposition_f64_skylake(nk_f64_t const *a_points, nk_size_t a_count,
                                                     nk_f64_t const *b_points, nk_size_t b_count,
                                                     nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                     nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_serial_(a_count, b_count, pairs_a, pairs_b, pairs))
        return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 1}, b = {b_points, 3, 1, 1};
    nk_superposition_chains_skylake_(&a, &b, pairs_a, pairs_b, pairs, 1, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_superposition_f32_skylake(nk_f32_t const *a_points, nk_size_t a_count,
                                                     nk_f32_t const *b_points, nk_size_t b_count,
                                                     nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                     nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_serial_(a_count, b_count, pairs_a, pairs_b, pairs))
        return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 0}, b = {b_points, 3, 1, 0};
    nk_superposition_chains_skylake_(&a, &b, pairs_a, pairs_b, pairs, 0, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_workspace_f64_skylake(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f64_skylake(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_workspace_f32_skylake(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_skylake(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_f64_skylake(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                 nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                 nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                 nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                 nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                 nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    nk_alignments_grid_f64_serial_t grid;
    nk_alignment_best_f64_serial_t best;
    nk_f64_t rebase;
    nk_status_t status;
    if (!nk_alignment_start_f64_serial_(similarities, rows, columns, similarities_stride, band_begins, band_ends,
                                        gap_open, gap_extend, path_capacity, path_count, result, workspace,
                                        workspace_bytes, &rebase, &grid, &best, &status))
        return status;
    nk_f64_t const open = gap_open * rebase, extend = gap_extend * rebase;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_size_t const begin = band_begins ? band_begins[row] : 0, end = band_ends ? band_ends[row] : columns;
        nk_alignments_load_f64_serial_(&grid, similarities, row, similarities_stride, begin, end, rebase);
        nk_alignment_row_open_f64_serial_(&grid, row, begin, end);
        nk_alignment_stage_f64_skylake_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finish_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f32_skylake(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                 nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                 nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                 nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                 nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                 nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    nk_alignments_grid_f64_serial_t grid;
    nk_alignment_best_f64_serial_t best;
    nk_f64_t rebase;
    nk_status_t status;
    if (!nk_alignment_start_f32_serial_(similarities, rows, columns, similarities_stride, band_begins, band_ends,
                                        gap_open, gap_extend, path_capacity, path_count, result, workspace,
                                        workspace_bytes, &rebase, &grid, &best, &status))
        return status;
    nk_f64_t const open = gap_open * rebase, extend = gap_extend * rebase;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_size_t const begin = band_begins ? band_begins[row] : 0, end = band_ends ? band_ends[row] : columns;
        nk_alignments_load_f32_serial_(&grid, similarities, row, similarities_stride, begin, end, rebase);
        nk_alignment_row_open_f64_serial_(&grid, row, begin, end);
        nk_alignment_stage_f64_skylake_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finish_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f64_skylake(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                               nk_size_t costs_stride, nk_u32_t const *band_begins,
                                               nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                               nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                               void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    nk_alignments_grid_f64_serial_t grid;
    nk_f64_t rebase;
    nk_status_t status;
    if (!nk_warping_start_f64_serial_(costs, rows, columns, costs_stride, band_begins, band_ends, path_capacity,
                                      path_count, result, workspace, workspace_bytes, &rebase, &grid, &status))
        return status;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_size_t const begin = band_begins ? band_begins[row] : 0, end = band_ends ? band_ends[row] : columns;
        nk_alignments_load_f64_serial_(&grid, costs, row, costs_stride, begin, end, rebase);
        nk_warping_row_open_f64_serial_(&grid, row, begin, end);
        nk_warping_stage_f64_skylake_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finish_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f32_skylake(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                               nk_size_t costs_stride, nk_u32_t const *band_begins,
                                               nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                               nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                               void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    nk_alignments_grid_f64_serial_t grid;
    nk_f64_t rebase;
    nk_status_t status;
    if (!nk_warping_start_f32_serial_(costs, rows, columns, costs_stride, band_begins, band_ends, path_capacity,
                                      path_count, result, workspace, workspace_bytes, &rebase, &grid, &status))
        return status;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_size_t const begin = band_begins ? band_begins[row] : 0, end = band_ends ? band_ends[row] : columns;
        nk_alignments_load_f32_serial_(&grid, costs, row, costs_stride, begin, end, rebase);
        nk_warping_row_open_f64_serial_(&grid, row, begin, end);
        nk_warping_stage_f64_skylake_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finish_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ALIGNMENTS

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SKYLAKE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SKYLAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_ALIGNMENTS_SKYLAKE_H
