/**
 *  @file include/numkong/alignments/v128relaxed.h
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments and dynamic time warping for WASM relaxed SIMD CPUs.
 *
 *  @sa c/numkong/alignments.h
 *  @sa include/numkong/alignments/serial.h
 *
 *  Superposition sums its passes over the pairs a register of lanes at a time, so it differs from
 *  serial only in the order of its sums. Each row's stage, the part of the dynamic programs every
 *  column computes on its own, runs 2 columns a step, the last one alone on odd bands, and every
 *  lane rounds as the serial stage does, so both programs hold to serial's error bound.
 */
#ifndef NUMKONG_ALIGNMENTS_V128RELAXED_H
#define NUMKONG_ALIGNMENTS_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/types.h"
#include "numkong/alignments/serial.h" // `nk_warping_sweep_f64_serial_`, `nk_alignment_sweep_f64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_V128RELAXED // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

/** Loads the first @p count of 2 values, zeroing the other. */
NUMKONG_INLINE v128_t nk_alignments_load_f64x2_v128relaxed_(nk_f64_t const *values, nk_size_t count) {
    return count > 1 ? wasm_v128_load(values) : wasm_f64x2_make(values[0], 0);
}

/** Stores the first @p count of 2 lanes. */
NUMKONG_INLINE void nk_alignments_store_f64x2_v128relaxed_(nk_f64_t *values, nk_size_t count, v128_t values_f64x2) {
    if (count > 1) wasm_v128_store(values, values_f64x2);
    else values[0] = wasm_f64x2_extract_lane(values_f64x2, 0);
}

/** The first @p count of 2 lanes, as a mask. */
NUMKONG_INLINE v128_t nk_alignments_lanes_v128relaxed_(nk_size_t count) {
    return wasm_i64x2_make(-1, count > 1 ? -1 : 0);
}

/** @copydoc nk_alignments_add_f64_serial_ */
NUMKONG_INLINE v128_t nk_alignments_add_f64_v128relaxed_(v128_t sum_f64x2, v128_t *compensation_f64x2,
                                                         v128_t addend_f64x2, int compensated) {
    v128_t const running_sum_f64x2 = wasm_f64x2_add(sum_f64x2, addend_f64x2);
    if (!compensated) return running_sum_f64x2;
    v128_t const recovered_addend_f64x2 = wasm_f64x2_sub(running_sum_f64x2, sum_f64x2);
    v128_t const error_f64x2 = wasm_f64x2_add(
        wasm_f64x2_sub(sum_f64x2, wasm_f64x2_sub(running_sum_f64x2, recovered_addend_f64x2)),
        wasm_f64x2_sub(addend_f64x2, recovered_addend_f64x2));
    // Finite lanes read from their exponent bits, which fast-math flags can't fold
    v128_t const finite_u64x2 = wasm_i64x2_lt(wasm_v128_and(running_sum_f64x2, wasm_i64x2_splat(0x7FFFFFFFFFFFFFFFll)),
                                              wasm_i64x2_splat(0x7FF0000000000000ll));
    *compensation_f64x2 = wasm_v128_and(finite_u64x2, wasm_f64x2_add(*compensation_f64x2, error_f64x2));
    return running_sum_f64x2;
}

/** @copydoc nk_warping_stage_f64_serial_ */
NUMKONG_INLINE void nk_warping_stage_f64_v128relaxed_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                      nk_size_t begin, nk_size_t end) {
    int const parity = (int)(row & 1);
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    for (nk_size_t column = begin; column < end; column += 2) {
        nk_size_t const count = end - column < 2 ? end - column : 2;
        v128_t const diagonal_f64x2 = nk_alignments_load_f64x2_v128relaxed_(previous + column, count);
        v128_t const diagonal_compensation_f64x2 = nk_alignments_load_f64x2_v128relaxed_(
            previous_compensations + column, count);
        v128_t const up_f64x2 = nk_alignments_load_f64x2_v128relaxed_(previous + column + 1, count);
        v128_t const up_compensation_f64x2 = nk_alignments_load_f64x2_v128relaxed_(previous_compensations + column + 1,
                                                                                   count);
        v128_t const takes_diagonal_u64x2 = wasm_f64x2_le(wasm_f64x2_add(diagonal_f64x2, diagonal_compensation_f64x2),
                                                          wasm_f64x2_add(up_f64x2, up_compensation_f64x2));
        nk_alignments_store_f64x2_v128relaxed_(grid->staged + column - begin, count,
                                               wasm_v128_bitselect(diagonal_f64x2, up_f64x2, takes_diagonal_u64x2));
        nk_alignments_store_f64x2_v128relaxed_(
            grid->staged_compensations + column - begin, count,
            wasm_v128_bitselect(diagonal_compensation_f64x2, up_compensation_f64x2, takes_diagonal_u64x2));
        steps[column] = wasm_i64x2_extract_lane(takes_diagonal_u64x2, 0) ? nk_alignments_diagonal_k
                                                                         : nk_alignments_up_k;
        if (count > 1)
            steps[column + 1] = wasm_i64x2_extract_lane(takes_diagonal_u64x2, 1) ? nk_alignments_diagonal_k
                                                                                 : nk_alignments_up_k;
    }
}

/** @copydoc nk_alignment_stage_f64_serial_ */
NUMKONG_INLINE void nk_alignment_stage_f64_v128relaxed_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                        nk_size_t begin, nk_size_t end, nk_f64_t gap_open,
                                                        nk_f64_t gap_extend) {
    int const parity = (int)(row & 1), compensated = grid->compensated;
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_f64_t const *previous_gaps = grid->gaps[parity ^ 1];
    nk_f64_t const *previous_gap_compensations = grid->gap_compensations[parity ^ 1];
    nk_f64_t *current_gaps = grid->gaps[parity], *current_gap_compensations = grid->gap_compensations[parity];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    v128_t const open_f64x2 = wasm_f64x2_splat(-gap_open), extend_f64x2 = wasm_f64x2_splat(-gap_extend);
    v128_t const unreachable_f64x2 = wasm_f64x2_splat(-NUMKONG_F64_INF);
    for (nk_size_t column = begin; column < end; column += 2) {
        nk_size_t const count = end - column < 2 ? end - column : 2;
        v128_t open_compensation_f64x2 = nk_alignments_load_f64x2_v128relaxed_(previous_compensations + column + 1,
                                                                               count);
        v128_t extend_compensation_f64x2 = nk_alignments_load_f64x2_v128relaxed_(
            previous_gap_compensations + column + 1, count);
        v128_t const up_open_f64x2 = nk_alignments_add_f64_v128relaxed_(
            nk_alignments_load_f64x2_v128relaxed_(previous + column + 1, count), &open_compensation_f64x2, open_f64x2,
            compensated);
        v128_t const up_extend_f64x2 = nk_alignments_add_f64_v128relaxed_(
            nk_alignments_load_f64x2_v128relaxed_(previous_gaps + column + 1, count), &extend_compensation_f64x2,
            extend_f64x2, compensated);
        v128_t const opens_u64x2 = wasm_f64x2_ge(wasm_f64x2_add(up_open_f64x2, open_compensation_f64x2),
                                                 wasm_f64x2_add(up_extend_f64x2, extend_compensation_f64x2));
        nk_alignments_store_f64x2_v128relaxed_(current_gaps + column + 1, count,
                                               wasm_v128_bitselect(up_open_f64x2, up_extend_f64x2, opens_u64x2));
        nk_alignments_store_f64x2_v128relaxed_(
            current_gap_compensations + column + 1, count,
            wasm_v128_bitselect(open_compensation_f64x2, extend_compensation_f64x2, opens_u64x2));
        steps[column] = wasm_i64x2_extract_lane(opens_u64x2, 0) ? 0 : nk_alignments_up_extends_k;
        if (count > 1) steps[column + 1] = wasm_i64x2_extract_lane(opens_u64x2, 1) ? 0 : nk_alignments_up_extends_k;
        v128_t const neighbour_f64x2 = nk_alignments_load_f64x2_v128relaxed_(previous + column, count);
        v128_t const neighbour_compensation_f64x2 = nk_alignments_load_f64x2_v128relaxed_(
            previous_compensations + column, count);
        v128_t diagonal_compensation_f64x2 = neighbour_compensation_f64x2;
        v128_t const diagonal_f64x2 = nk_alignments_add_f64_v128relaxed_(
            neighbour_f64x2, &diagonal_compensation_f64x2,
            nk_alignments_load_f64x2_v128relaxed_(grid->scores + column - begin, count), compensated);
        v128_t const unreached_u64x2 = wasm_f64x2_eq(neighbour_f64x2, unreachable_f64x2);
        nk_alignments_store_f64x2_v128relaxed_(grid->staged + column - begin, count,
                                               wasm_v128_bitselect(unreachable_f64x2, diagonal_f64x2, unreached_u64x2));
        nk_alignments_store_f64x2_v128relaxed_(
            grid->staged_compensations + column - begin, count,
            wasm_v128_bitselect(neighbour_compensation_f64x2, diagonal_compensation_f64x2, unreached_u64x2));
    }
}

/** The rebased points of up to 2 pairs from @p pair , chain @p a 's, then @p b 's, axis by axis. */
NUMKONG_INLINE void nk_superposition_points_v128relaxed_(nk_superposition_pass_t const *pass, nk_size_t pair,
                                                         nk_size_t count, v128_t *a_point_f64x2,
                                                         v128_t *b_point_f64x2) {
    nk_u32_t const *a_indices = pass->pairs_a + pair, *b_indices = pass->pairs_b + pair;
    for (int axis = 0; axis != 3; ++axis) {
        nk_f64_t const a_first = nk_alignments_coordinate_serial_(&pass->a, a_indices[0], axis);
        nk_f64_t const a_second = count > 1 ? nk_alignments_coordinate_serial_(&pass->a, a_indices[1], axis) : 0;
        nk_f64_t const b_first = nk_alignments_coordinate_serial_(&pass->b, b_indices[0], axis);
        nk_f64_t const b_second = count > 1 ? nk_alignments_coordinate_serial_(&pass->b, b_indices[1], axis) : 0;
        a_point_f64x2[axis] = wasm_f64x2_mul(wasm_f64x2_make(a_first, a_second), wasm_f64x2_splat(pass->a_rebase));
        b_point_f64x2[axis] = wasm_f64x2_mul(wasm_f64x2_make(b_first, b_second), wasm_f64x2_splat(pass->b_rebase));
    }
}

/** Keeps the lanes of @p values_f64x2 that @p lanes_u64x2 keeps, zeroing the rest. */
NUMKONG_INLINE v128_t nk_alignments_keep_f64x2_v128relaxed_(v128_t values_f64x2, v128_t lanes_u64x2) {
    return wasm_v128_and(values_f64x2, lanes_u64x2);
}

/** Meets the lanes' sums of @p count entries lane after lane, as the serial sum meets the pairs. */
NUMKONG_INLINE void nk_superposition_reduce_f64_v128relaxed_(v128_t const *totals_f64x2, v128_t const *errors_f64x2,
                                                             int count, int compensated, nk_f64_t *sums) {
    for (int entry = 0; entry != count; ++entry) {
        nk_f64_t lane_totals[2], lane_errors[2], total = 0, error = 0;
        wasm_v128_store(lane_totals, totals_f64x2[entry]), wasm_v128_store(lane_errors, errors_f64x2[entry]);
        for (int lane = 0; lane != 2; ++lane) {
            total = nk_alignments_add_f64_serial_(total, &error, lane_totals[lane], compensated);
            error += lane_errors[lane];
        }
        sums[entry] = nk_f64_compensated_sum_(total, error);
    }
}

/** @copydoc nk_superposition_coordinates_serial_ */
NUMKONG_INLINE void nk_superposition_coordinates_v128relaxed_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    v128_t totals_f64x2[6], errors_f64x2[6], points_f64x2[6];
    for (int entry = 0; entry != 6; ++entry)
        totals_f64x2[entry] = wasm_f64x2_splat(0), errors_f64x2[entry] = wasm_f64x2_splat(0);
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 2) {
        nk_size_t const count = pass->pairs - pair < 2 ? pass->pairs - pair : 2;
        v128_t const lanes_u64x2 = nk_alignments_lanes_v128relaxed_(count);
        nk_superposition_points_v128relaxed_(pass, pair, count, points_f64x2, points_f64x2 + 3);
        for (int entry = 0; entry != 6; ++entry)
            totals_f64x2[entry] = nk_alignments_add_f64_v128relaxed_(
                totals_f64x2[entry], &errors_f64x2[entry],
                nk_alignments_keep_f64x2_v128relaxed_(points_f64x2[entry], lanes_u64x2), pass->compensated);
    }
    nk_superposition_reduce_f64_v128relaxed_(totals_f64x2, errors_f64x2, 6, pass->compensated, sums);
}

/** @copydoc nk_superposition_products_serial_ */
NUMKONG_INLINE void nk_superposition_products_v128relaxed_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    v128_t totals_f64x2[9], errors_f64x2[9], a_point_f64x2[3], b_point_f64x2[3];
    for (int entry = 0; entry != 9; ++entry)
        totals_f64x2[entry] = wasm_f64x2_splat(0), errors_f64x2[entry] = wasm_f64x2_splat(0);
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 2) {
        nk_size_t const count = pass->pairs - pair < 2 ? pass->pairs - pair : 2;
        v128_t const lanes_u64x2 = nk_alignments_lanes_v128relaxed_(count);
        nk_superposition_points_v128relaxed_(pass, pair, count, a_point_f64x2, b_point_f64x2);
        for (int axis = 0; axis != 3; ++axis)
            a_point_f64x2[axis] = wasm_f64x2_sub(a_point_f64x2[axis], wasm_f64x2_splat(pass->a_centroid[axis])),
            b_point_f64x2[axis] = wasm_f64x2_sub(b_point_f64x2[axis], wasm_f64x2_splat(pass->b_centroid[axis]));
        for (int entry = 0; entry != 9; ++entry)
            totals_f64x2[entry] = nk_alignments_add_f64_v128relaxed_(
                totals_f64x2[entry], &errors_f64x2[entry],
                nk_alignments_keep_f64x2_v128relaxed_(
                    wasm_f64x2_mul(a_point_f64x2[entry / 3], b_point_f64x2[entry % 3]), lanes_u64x2),
                pass->compensated);
    }
    nk_superposition_reduce_f64_v128relaxed_(totals_f64x2, errors_f64x2, 9, pass->compensated, sums);
}

/** @copydoc nk_superposition_residuals_serial_ */
NUMKONG_INLINE nk_f64_t nk_superposition_residuals_v128relaxed_(nk_superposition_pass_t const *pass) {
    v128_t total_f64x2 = wasm_f64x2_splat(0), error_f64x2 = wasm_f64x2_splat(0), a_point_f64x2[3], b_point_f64x2[3];
    nk_f64_t const *rotation = pass->rotation;
    for (nk_size_t pair = 0; pair < pass->pairs; pair += 2) {
        nk_size_t const count = pass->pairs - pair < 2 ? pass->pairs - pair : 2;
        v128_t const lanes_u64x2 = nk_alignments_lanes_v128relaxed_(count);
        nk_superposition_points_v128relaxed_(pass, pair, count, a_point_f64x2, b_point_f64x2);
        for (int axis = 0; axis != 3; ++axis)
            a_point_f64x2[axis] = wasm_f64x2_mul(
                wasm_f64x2_sub(a_point_f64x2[axis], wasm_f64x2_splat(pass->a_centroid[axis])),
                wasm_f64x2_splat(pass->a_to_common)),
            b_point_f64x2[axis] = wasm_f64x2_mul(
                wasm_f64x2_sub(b_point_f64x2[axis], wasm_f64x2_splat(pass->b_centroid[axis])),
                wasm_f64x2_splat(pass->b_to_common));
        for (int axis = 0; axis != 3; ++axis) {
            v128_t const delta_f64x2 = wasm_f64x2_sub(
                wasm_f64x2_add(
                    wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_splat(rotation[axis * 3]), a_point_f64x2[0]),
                                   wasm_f64x2_mul(wasm_f64x2_splat(rotation[axis * 3 + 1]), a_point_f64x2[1])),
                    wasm_f64x2_mul(wasm_f64x2_splat(rotation[axis * 3 + 2]), a_point_f64x2[2])),
                b_point_f64x2[axis]);
            total_f64x2 = nk_alignments_add_f64_v128relaxed_(
                total_f64x2, &error_f64x2,
                nk_alignments_keep_f64x2_v128relaxed_(wasm_f64x2_mul(delta_f64x2, delta_f64x2), lanes_u64x2),
                pass->compensated);
        }
    }
    nk_f64_t squares;
    nk_superposition_reduce_f64_v128relaxed_(&total_f64x2, &error_f64x2, 1, pass->compensated, &squares);
    return squares;
}

/** @copydoc nk_superposition_chains_serial_ */
NUMKONG_INLINE void nk_superposition_chains_v128relaxed_(nk_alignments_chain_serial_t const *a,
                                                         nk_alignments_chain_serial_t const *b, nk_u32_t const *pairs_a,
                                                         nk_u32_t const *pairs_b, nk_size_t pairs, int compensated,
                                                         nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd) {
    nk_superposition_pass_t pass;
    nk_f64_t sums[9];
    if (!nk_superposition_open_serial_(&pass, a, b, pairs_a, pairs_b, pairs, compensated, rotation, translation, rmsd))
        return;
    nk_superposition_coordinates_v128relaxed_(&pass, sums);
    nk_superposition_centroids_serial_(&pass, sums);
    if (pairs >= 3) {
        nk_superposition_products_v128relaxed_(&pass, sums);
        nk_superposition_rotation_serial_(sums, rotation);
    }
    nk_superposition_translation_serial_(&pass, rotation, translation);
    *rmsd = nk_superposition_rmsd_serial_(&pass, nk_superposition_residuals_v128relaxed_(&pass));
}

#if NUMKONG_FAMILY_ALIGNMENTS
NUMKONG_API nk_status_t nk_superposition_f64_v128relaxed(nk_f64_t const *a_points, nk_size_t a_count,
                                                         nk_f64_t const *b_points, nk_size_t b_count,
                                                         nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                         nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                         nk_f64_t *rmsd, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_serial_(a_count, b_count, pairs_a, pairs_b, pairs))
        return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 1}, b = {b_points, 3, 1, 1};
    nk_superposition_chains_v128relaxed_(&a, &b, pairs_a, pairs_b, pairs, 1, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_superposition_f32_v128relaxed(nk_f32_t const *a_points, nk_size_t a_count,
                                                         nk_f32_t const *b_points, nk_size_t b_count,
                                                         nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                         nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                         nk_f64_t *rmsd, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_serial_(a_count, b_count, pairs_a, pairs_b, pairs))
        return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 0}, b = {b_points, 3, 1, 0};
    nk_superposition_chains_v128relaxed_(&a, &b, pairs_a, pairs_b, pairs, 0, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_workspace_f64_v128relaxed(nk_size_t rows, nk_size_t columns,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f64_v128relaxed(nk_size_t rows, nk_size_t columns,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_workspace_f32_v128relaxed(nk_size_t rows, nk_size_t columns,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_v128relaxed(nk_size_t rows, nk_size_t columns,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_f64_v128relaxed(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                     nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                     nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                     nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                     nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                     void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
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
        nk_alignment_stage_f64_v128relaxed_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finish_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f32_v128relaxed(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                     nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                     nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                     nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                     nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                     void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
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
        nk_alignment_stage_f64_v128relaxed_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finish_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f64_v128relaxed(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                                   nk_size_t costs_stride, nk_u32_t const *band_begins,
                                                   nk_u32_t const *band_ends, nk_u32_t *path_rows,
                                                   nk_u32_t *path_columns, nk_size_t path_capacity,
                                                   nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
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
        nk_warping_stage_f64_v128relaxed_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finish_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f32_v128relaxed(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                                   nk_size_t costs_stride, nk_u32_t const *band_begins,
                                                   nk_u32_t const *band_ends, nk_u32_t *path_rows,
                                                   nk_u32_t *path_columns, nk_size_t path_capacity,
                                                   nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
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
        nk_warping_stage_f64_v128relaxed_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finish_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ALIGNMENTS

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_ALIGNMENTS_V128RELAXED_H
