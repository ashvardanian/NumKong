/**
 *  @file include/numkong/alignments/powervsx.h
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments and dynamic time warping for Power VSX CPUs.
 *
 *  @sa c/numkong/alignments.h
 *  @sa include/numkong/alignments/serial.h
 *
 *  Superposition sums its passes over the pairs a register of lanes at a time, so it differs from
 *  serial only in the order of its sums. Each row's stage, the part of the dynamic programs every
 *  column computes on its own, runs 2 columns a step, the last one alone on odd bands, and every
 *  lane rounds as the serial stage does, so both programs hold to serial's error bound.
 */
#ifndef NUMKONG_ALIGNMENTS_POWERVSX_H
#define NUMKONG_ALIGNMENTS_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/types.h"
#include "numkong/alignments/serial.h" // `nk_warping_sweep_f64_serial_`, `nk_alignment_sweep_f64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_POWERVSX // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

/** Loads the first @p count of 2 values, zeroing the other. */
NUMKONG_INLINE __vector double nk_alignments_load_f64x2_powervsx_(nk_f64_t const *values, nk_size_t count) {
    return count > 1 ? vec_xl(0, values) : vec_insert(values[0], vec_splats(0.0), 0);
}

/** Stores the first @p count of 2 lanes. */
NUMKONG_INLINE void nk_alignments_store_f64x2_powervsx_(nk_f64_t *values, nk_size_t count,
                                                        __vector double values_f64x2) {
    if (count > 1) vec_xst(values_f64x2, 0, values);
    else values[0] = vec_extract(values_f64x2, 0);
}

/** The first @p count of 2 lanes, as a mask. */
NUMKONG_INLINE __vector __bool long long nk_alignments_lanes_powervsx_(nk_size_t count) {
    __vector unsigned long long const lanes_u64x2 = {~0ull, count > 1 ? ~0ull : 0};
    return (__vector __bool long long)lanes_u64x2;
}

/** @copydoc nk_alignments_add_f64_serial_ */
NUMKONG_INLINE __vector double nk_alignments_add_f64_powervsx_(__vector double sum_f64x2,
                                                               __vector double *compensation_f64x2,
                                                               __vector double addend_f64x2, int compensated) {
    __vector double const running_sum_f64x2 = vec_add(sum_f64x2, addend_f64x2);
    if (!compensated) return running_sum_f64x2;
    __vector double const recovered_addend_f64x2 = vec_sub(running_sum_f64x2, sum_f64x2);
    __vector double const error_f64x2 = vec_add(vec_sub(sum_f64x2, vec_sub(running_sum_f64x2, recovered_addend_f64x2)),
                                                vec_sub(addend_f64x2, recovered_addend_f64x2));
    // Finite lanes read from their exponent bits, which fast-math flags can't fold
    __vector unsigned long long const magnitude_u64x2 = vec_and((__vector unsigned long long)running_sum_f64x2,
                                                                vec_splats(0x7FFFFFFFFFFFFFFFull));
    __vector __bool long long const finite_u64x2 = vec_cmplt(magnitude_u64x2, vec_splats(0x7FF0000000000000ull));
    *compensation_f64x2 = vec_and(vec_add(*compensation_f64x2, error_f64x2), (__vector double)finite_u64x2);
    return running_sum_f64x2;
}

/** @copydoc nk_warping_stage_f64_serial_ */
NUMKONG_INLINE void nk_warping_stage_f64_powervsx_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                   nk_size_t begin, nk_size_t end) {
    int const parity = (int)(row & 1);
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    for (nk_size_t column = begin; column < end; column += 2) {
        nk_size_t const count = end - column < 2 ? end - column : 2;
        __vector double const diagonal_f64x2 = nk_alignments_load_f64x2_powervsx_(previous + column, count);
        __vector double const diagonal_compensation_f64x2 = nk_alignments_load_f64x2_powervsx_(
            previous_compensations + column, count);
        __vector double const up_f64x2 = nk_alignments_load_f64x2_powervsx_(previous + column + 1, count);
        __vector double const up_compensation_f64x2 = nk_alignments_load_f64x2_powervsx_(
            previous_compensations + column + 1, count);
        __vector __bool long long const takes_diagonal_u64x2 = vec_cmple(
            vec_add(diagonal_f64x2, diagonal_compensation_f64x2), vec_add(up_f64x2, up_compensation_f64x2));
        nk_alignments_store_f64x2_powervsx_(grid->staged + column - begin, count,
                                            vec_sel(up_f64x2, diagonal_f64x2, takes_diagonal_u64x2));
        nk_alignments_store_f64x2_powervsx_(
            grid->staged_compensations + column - begin, count,
            vec_sel(up_compensation_f64x2, diagonal_compensation_f64x2, takes_diagonal_u64x2));
        steps[column] = vec_extract(takes_diagonal_u64x2, 0) ? nk_alignments_diagonal_k : nk_alignments_up_k;
        if (count > 1)
            steps[column + 1] = vec_extract(takes_diagonal_u64x2, 1) ? nk_alignments_diagonal_k : nk_alignments_up_k;
    }
}

/** @copydoc nk_alignment_stage_f64_serial_ */
NUMKONG_INLINE void nk_alignment_stage_f64_powervsx_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                     nk_size_t begin, nk_size_t end, nk_f64_t gap_open,
                                                     nk_f64_t gap_extend) {
    int const parity = (int)(row & 1), compensated = grid->compensated;
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_f64_t const *previous_gaps = grid->gaps[parity ^ 1];
    nk_f64_t const *previous_gap_compensations = grid->gap_compensations[parity ^ 1];
    nk_f64_t *current_gaps = grid->gaps[parity], *current_gap_compensations = grid->gap_compensations[parity];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    __vector double const open_f64x2 = vec_splats(-gap_open), extend_f64x2 = vec_splats(-gap_extend);
    __vector double const unreachable_f64x2 = vec_splats(-NUMKONG_F64_INF);
    for (nk_size_t column = begin; column < end; column += 2) {
        nk_size_t const count = end - column < 2 ? end - column : 2;
        __vector double open_compensation_f64x2 = nk_alignments_load_f64x2_powervsx_(
            previous_compensations + column + 1, count);
        __vector double extend_compensation_f64x2 = nk_alignments_load_f64x2_powervsx_(
            previous_gap_compensations + column + 1, count);
        __vector double const up_open_f64x2 = nk_alignments_add_f64_powervsx_(
            nk_alignments_load_f64x2_powervsx_(previous + column + 1, count), &open_compensation_f64x2, open_f64x2,
            compensated);
        __vector double const up_extend_f64x2 = nk_alignments_add_f64_powervsx_(
            nk_alignments_load_f64x2_powervsx_(previous_gaps + column + 1, count), &extend_compensation_f64x2,
            extend_f64x2, compensated);
        __vector __bool long long const opens_u64x2 = vec_cmpge(vec_add(up_open_f64x2, open_compensation_f64x2),
                                                                vec_add(up_extend_f64x2, extend_compensation_f64x2));
        nk_alignments_store_f64x2_powervsx_(current_gaps + column + 1, count,
                                            vec_sel(up_extend_f64x2, up_open_f64x2, opens_u64x2));
        nk_alignments_store_f64x2_powervsx_(current_gap_compensations + column + 1, count,
                                            vec_sel(extend_compensation_f64x2, open_compensation_f64x2, opens_u64x2));
        steps[column] = vec_extract(opens_u64x2, 0) ? 0 : nk_alignments_up_extends_k;
        if (count > 1) steps[column + 1] = vec_extract(opens_u64x2, 1) ? 0 : nk_alignments_up_extends_k;
        __vector double const neighbour_f64x2 = nk_alignments_load_f64x2_powervsx_(previous + column, count);
        __vector double const neighbour_compensation_f64x2 = nk_alignments_load_f64x2_powervsx_(
            previous_compensations + column, count);
        __vector double diagonal_compensation_f64x2 = neighbour_compensation_f64x2;
        __vector double const diagonal_f64x2 = nk_alignments_add_f64_powervsx_(
            neighbour_f64x2, &diagonal_compensation_f64x2,
            nk_alignments_load_f64x2_powervsx_(grid->scores + column - begin, count), compensated);
        __vector __bool long long const unreached_u64x2 = vec_cmpeq(neighbour_f64x2, unreachable_f64x2);
        nk_alignments_store_f64x2_powervsx_(grid->staged + column - begin, count,
                                            vec_sel(diagonal_f64x2, unreachable_f64x2, unreached_u64x2));
        nk_alignments_store_f64x2_powervsx_(
            grid->staged_compensations + column - begin, count,
            vec_sel(diagonal_compensation_f64x2, neighbour_compensation_f64x2, unreached_u64x2));
    }
}

/** The rebased points of up to 2 pairs from @p pair , chain @p a 's, then @p b 's, axis by axis. */
NUMKONG_INLINE void nk_superposition_points_powervsx_(nk_superposition_pass_t const *pass, nk_size_t pair,
                                                      nk_size_t count, __vector double *a_point_f64x2,
                                                      __vector double *b_point_f64x2) {
    nk_u32_t const *a_indices = pass->pairs_a + pair, *b_indices = pass->pairs_b + pair;
    for (int axis = 0; axis != 3; ++axis) {
        nk_f64_t const a_first = nk_alignments_coordinate_serial_(&pass->a, a_indices[0], axis);
        nk_f64_t const a_second = count > 1 ? nk_alignments_coordinate_serial_(&pass->a, a_indices[1], axis) : 0;
        nk_f64_t const b_first = nk_alignments_coordinate_serial_(&pass->b, b_indices[0], axis);
        nk_f64_t const b_second = count > 1 ? nk_alignments_coordinate_serial_(&pass->b, b_indices[1], axis) : 0;
        a_point_f64x2[axis] = vec_mul((__vector double) {a_first, a_second}, vec_splats(pass->a_rebase));
        b_point_f64x2[axis] = vec_mul((__vector double) {b_first, b_second}, vec_splats(pass->b_rebase));
    }
}

/** Keeps the lanes of @p values_f64x2 that @p lanes_u64x2 keeps, zeroing the rest. */
NUMKONG_INLINE __vector double nk_alignments_keep_f64x2_powervsx_(__vector double values_f64x2,
                                                                  __vector __bool long long lanes_u64x2) {
    return vec_and(values_f64x2, (__vector double)lanes_u64x2);
}

/** Meets the lanes' sums of @p count entries lane after lane, as the serial sum meets the pairs. */
NUMKONG_INLINE void nk_superposition_reduce_f64_powervsx_(__vector double const *totals_f64x2,
                                                          __vector double const *errors_f64x2, int count,
                                                          int compensated, nk_f64_t *sums) {
    for (int entry = 0; entry != count; ++entry) {
        nk_f64_t lane_totals[2], lane_errors[2], total = 0, error = 0;
        vec_xst(totals_f64x2[entry], 0, lane_totals), vec_xst(errors_f64x2[entry], 0, lane_errors);
        for (int lane = 0; lane != 2; ++lane) {
            total = nk_alignments_add_f64_serial_(total, &error, lane_totals[lane], compensated);
            error += lane_errors[lane];
        }
        sums[entry] = nk_f64_compensated_sum_(total, error);
    }
}

/** @copydoc nk_superposition_coordinates_serial_ */
NUMKONG_INLINE void nk_superposition_coordinates_powervsx_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    __vector double totals_f64x2[6], errors_f64x2[6], points_f64x2[6];
    for (int entry = 0; entry != 6; ++entry)
        totals_f64x2[entry] = vec_splats(0.0), errors_f64x2[entry] = vec_splats(0.0);
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 2) {
        nk_size_t const count = pass->pairs - pair < 2 ? pass->pairs - pair : 2;
        __vector __bool long long const lanes_u64x2 = nk_alignments_lanes_powervsx_(count);
        nk_superposition_points_powervsx_(pass, pair, count, points_f64x2, points_f64x2 + 3);
        for (int entry = 0; entry != 6; ++entry)
            totals_f64x2[entry] = nk_alignments_add_f64_powervsx_(
                totals_f64x2[entry], &errors_f64x2[entry],
                nk_alignments_keep_f64x2_powervsx_(points_f64x2[entry], lanes_u64x2), pass->compensated);
    }
    nk_superposition_reduce_f64_powervsx_(totals_f64x2, errors_f64x2, 6, pass->compensated, sums);
}

/** @copydoc nk_superposition_products_serial_ */
NUMKONG_INLINE void nk_superposition_products_powervsx_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    __vector double totals_f64x2[9], errors_f64x2[9], a_point_f64x2[3], b_point_f64x2[3];
    for (int entry = 0; entry != 9; ++entry)
        totals_f64x2[entry] = vec_splats(0.0), errors_f64x2[entry] = vec_splats(0.0);
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 2) {
        nk_size_t const count = pass->pairs - pair < 2 ? pass->pairs - pair : 2;
        __vector __bool long long const lanes_u64x2 = nk_alignments_lanes_powervsx_(count);
        nk_superposition_points_powervsx_(pass, pair, count, a_point_f64x2, b_point_f64x2);
        for (int axis = 0; axis != 3; ++axis)
            a_point_f64x2[axis] = vec_sub(a_point_f64x2[axis], vec_splats(pass->a_centroid[axis])),
            b_point_f64x2[axis] = vec_sub(b_point_f64x2[axis], vec_splats(pass->b_centroid[axis]));
        for (int entry = 0; entry != 9; ++entry)
            totals_f64x2[entry] = nk_alignments_add_f64_powervsx_(
                totals_f64x2[entry], &errors_f64x2[entry],
                nk_alignments_keep_f64x2_powervsx_(vec_mul(a_point_f64x2[entry / 3], b_point_f64x2[entry % 3]),
                                                   lanes_u64x2),
                pass->compensated);
    }
    nk_superposition_reduce_f64_powervsx_(totals_f64x2, errors_f64x2, 9, pass->compensated, sums);
}

/** @copydoc nk_superposition_residuals_serial_ */
NUMKONG_INLINE nk_f64_t nk_superposition_residuals_powervsx_(nk_superposition_pass_t const *pass) {
    __vector double total_f64x2 = vec_splats(0.0), error_f64x2 = vec_splats(0.0), a_point_f64x2[3], b_point_f64x2[3];
    nk_f64_t const *rotation = pass->rotation;
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 2) {
        nk_size_t const count = pass->pairs - pair < 2 ? pass->pairs - pair : 2;
        __vector __bool long long const lanes_u64x2 = nk_alignments_lanes_powervsx_(count);
        nk_superposition_points_powervsx_(pass, pair, count, a_point_f64x2, b_point_f64x2);
        for (int axis = 0; axis != 3; ++axis)
            a_point_f64x2[axis] = vec_mul(vec_sub(a_point_f64x2[axis], vec_splats(pass->a_centroid[axis])),
                                          vec_splats(pass->a_to_common)),
            b_point_f64x2[axis] = vec_mul(vec_sub(b_point_f64x2[axis], vec_splats(pass->b_centroid[axis])),
                                          vec_splats(pass->b_to_common));
        for (int axis = 0; axis != 3; ++axis) {
            __vector double const delta_f64x2 = vec_sub(
                vec_add(vec_add(vec_mul(vec_splats(rotation[axis * 3]), a_point_f64x2[0]),
                                vec_mul(vec_splats(rotation[axis * 3 + 1]), a_point_f64x2[1])),
                        vec_mul(vec_splats(rotation[axis * 3 + 2]), a_point_f64x2[2])),
                b_point_f64x2[axis]);
            total_f64x2 = nk_alignments_add_f64_powervsx_(
                total_f64x2, &error_f64x2,
                nk_alignments_keep_f64x2_powervsx_(vec_mul(delta_f64x2, delta_f64x2), lanes_u64x2), pass->compensated);
        }
    }
    nk_f64_t squares;
    nk_superposition_reduce_f64_powervsx_(&total_f64x2, &error_f64x2, 1, pass->compensated, &squares);
    return squares;
}

/** @copydoc nk_superposition_chains_serial_ */
NUMKONG_INLINE void nk_superposition_chains_powervsx_(nk_alignments_chain_serial_t const *a,
                                                      nk_alignments_chain_serial_t const *b, nk_u32_t const *pairs_a,
                                                      nk_u32_t const *pairs_b, nk_size_t pairs, int compensated,
                                                      nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd) {
    nk_superposition_pass_t pass;
    nk_f64_t sums[9];
    if (!nk_superposition_open_serial_(&pass, a, b, pairs_a, pairs_b, pairs, compensated, rotation, translation, rmsd))
        return;
    nk_superposition_coordinates_powervsx_(&pass, sums);
    nk_superposition_centroids_serial_(&pass, sums);
    if (pairs >= 3) {
        nk_superposition_products_powervsx_(&pass, sums);
        nk_superposition_rotation_serial_(sums, rotation);
    }
    nk_superposition_translation_serial_(&pass, rotation, translation);
    *rmsd = nk_superposition_rmsd_serial_(&pass, nk_superposition_residuals_powervsx_(&pass));
}

#if NUMKONG_FAMILY_ALIGNMENTS
NUMKONG_API nk_status_t nk_superposition_f64_powervsx(nk_f64_t const *a_points, nk_size_t a_count,
                                                      nk_f64_t const *b_points, nk_size_t b_count,
                                                      nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                      nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_serial_(a_count, b_count, pairs_a, pairs_b, pairs))
        return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 1}, b = {b_points, 3, 1, 1};
    nk_superposition_chains_powervsx_(&a, &b, pairs_a, pairs_b, pairs, 1, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_superposition_f32_powervsx(nk_f32_t const *a_points, nk_size_t a_count,
                                                      nk_f32_t const *b_points, nk_size_t b_count,
                                                      nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                      nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_serial_(a_count, b_count, pairs_a, pairs_b, pairs))
        return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 0}, b = {b_points, 3, 1, 0};
    nk_superposition_chains_powervsx_(&a, &b, pairs_a, pairs_b, pairs, 0, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_workspace_f64_powervsx(nk_size_t rows, nk_size_t columns,
                                                            nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f64_powervsx(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_workspace_f32_powervsx(nk_size_t rows, nk_size_t columns,
                                                            nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_powervsx(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_f64_powervsx(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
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
        nk_alignment_stage_f64_powervsx_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finish_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f32_powervsx(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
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
        nk_alignment_stage_f64_powervsx_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finish_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f64_powervsx(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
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
        nk_warping_stage_f64_powervsx_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finish_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f32_powervsx(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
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
        nk_warping_stage_f64_powervsx_(&grid, row, begin, end);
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
#endif // NUMKONG_TARGET_POWERVSX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERVSX_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_ALIGNMENTS_POWERVSX_H
