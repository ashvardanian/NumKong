/**
 *  @file include/numkong/alignments/rocm.cuh
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments, dynamic time warping and superpositions on the SIMT cores of every ROCm
 *      device, the @c rocm warp entries and exports.
 *
 *  @sa c/numkong/alignments.h
 *  @sa include/numkong/alignments/simt.cuh
 *
 *  The warp entries are the internal entry points kernels call from inside their own walks, one
 *  warp of @c nk_alignments_lanes_simt_k lanes per call over the caller's scratch: the dynamic
 *  programs take @c nk_alignments_workspace_bytes_simt_ bytes of it, superposition
 *  @c nk_alignments_exchange_bytes_simt_ . The exports launch one warp over the workspace. @c f32
 *  inputs reduce in plain @c f64 and @c f64 inputs in compensated @c f64 , as on the CPU.
 */
#ifndef NUMKONG_ALIGNMENTS_ROCM_CUH
#define NUMKONG_ALIGNMENTS_ROCM_CUH

#if NUMKONG_ARCH_ROCM_

#include "numkong/rocm.cuh" // `nk_memory_accessible_rocm_`

#include "numkong/alignments/simt.cuh" // `nk_alignments_problem_simt_t`

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_DEVICE nk_f64_t nk_sum_three_products_f64_rocm_(nk_f64_t left_0, nk_f64_t right_0, nk_f64_t left_1,
                                                        nk_f64_t right_1, nk_f64_t left_2, nk_f64_t right_2) {
    nk_f64_t sum = 0, compensation = 0;
    nk_dot2_f64_rocm_(&sum, &compensation, left_0, right_0);
    nk_dot2_f64_rocm_(&sum, &compensation, left_1, right_1);
    nk_dot2_f64_rocm_(&sum, &compensation, left_2, right_2);
    return nk_f64_compensated_sum_rocm_(sum, compensation);
}

/** McAdams constants, unit-roundoff stopping ratio, largest entry keeping Jacobi terms finite. */
nk_define_alignments_svd_simt_(f64, rocm, nk_f64_mul_rn_rocm_, 5.828427124746190, 0.9238795325112867,
                               0.3826834323650898, 1e-12, 0x1p-53, 0x1p253, rocm)
nk_define_alignments_svd_simt_(f32, simt, nk_f32_mul_simt_, 5.828427124f, 0.923879532f, 0.3826834323f, 1e-6f, 0x1p-24f,
                               0x1p29f, rocm)
/** @copydoc nk_f64_compensated_sum_ */
NUMKONG_DEVICE nk_f64_t nk_alignments_total_rocm_(nk_alignments_value_simt_t value) {
    return nk_f64_compensated_sum_rocm_(value.sum, value.compensation);
}

/** The NaN, band and largest-magnitude scan every lane joins, returning 1 when the program may
 *  run and leaving its rebasing power of two in @p rebase . */
NUMKONG_DEVICE int nk_alignments_scan_rocm_(nk_alignments_problem_simt_t const *problem, nk_f64_t *shared,
                                            unsigned lane, nk_f64_t *rebase) {
    unsigned const lanes = nk_alignments_lanes_simt_k;
    nk_size_t const rows = problem->rows, columns = problem->columns;
    /* Chains come from finite packs, whose bounded coordinates need no rebasing */
    if (problem->chains) {
        *rebase = 1;
        return 1;
    }
    nk_f64_t largest = 0;
    nk_f64_t refused = nk_alignments_nan_f64_simt_(problem->gap_open) ||
                       nk_alignments_nan_f64_simt_(problem->gap_extend);
    for (nk_size_t cell = lane; cell < rows * columns; cell += lanes) {
        nk_f64_t const value = nk_alignments_cell_simt_(problem, cell / columns, cell % columns);
        nk_f64_t const magnitude = value < 0 ? -value : value;
        if (nk_alignments_nan_f64_simt_(value)) refused = 1;
        else if (magnitude > largest && magnitude < NUMKONG_F64_INF) largest = magnitude;
    }
    if (problem->band_begins)
        for (nk_size_t row = lane; row < rows; row += lanes)
            if (problem->band_begins[row] > problem->band_ends[row] || problem->band_ends[row] > columns) refused = 1;
    shared[lane] = largest, shared[lanes + lane] = refused;
    nk_warp_sync_rocm_();
    if (lane == 0) {
        for (unsigned other = 1; other != lanes; ++other)
            largest = shared[other] > largest ? shared[other] : largest, refused += shared[lanes + other];
        shared[0] = largest, shared[lanes] = refused;
    }
    nk_warp_sync_rocm_();
    *rebase = nk_alignments_rebase_simt_(shared[0]);
    int const runs = shared[lanes] == 0;
    nk_warp_sync_rocm_();
    return runs;
}

/** Runs one alignment or warping call on a warp's @c nk_alignments_lanes_simt_k lanes, each
 *  passing its @p lane , over the scratch @p problem names. Returns the result on every lane,
 *  and lane 0 writes the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_alignments_warp_rocm_(nk_alignments_problem_simt_t const *problem, unsigned lane) {
    nk_f64_t *shared = (nk_f64_t *)problem->workspace;
    unsigned const lanes = nk_alignments_lanes_simt_k;
    nk_size_t const rows = problem->rows, columns = problem->columns;
    int const warping = problem->warping, compensated = problem->chains ? problem->compensated : problem->wide;
    nk_f64_t rebase;
    if (!nk_alignments_scan_rocm_(problem, shared, lane, &rebase)) {
        if (lane == 0) *problem->path_count = 0;
        return nk_alignments_nan_simt_();
    }
    if (!rows || !columns) {
        if (lane == 0) *problem->path_count = 0;
        return warping ? NUMKONG_F64_INF : 0;
    }
    nk_alignments_value_simt_t const outside = {warping ? NUMKONG_F64_INF : -NUMKONG_F64_INF, 0};
    nk_alignments_value_simt_t const virtual_column = {warping ? NUMKONG_F64_INF : 0, 0};
    nk_alignments_value_simt_t const no_gap = {-NUMKONG_F64_INF, 0};
    nk_size_t const carry_stride = nk_size_round_up_to_multiple_((columns + 1) * sizeof(nk_f64_t), 64) /
                                   sizeof(nk_f64_t);
    /* Carried rows by parity: values, their compensations, upper gaps, their compensations */
    nk_f64_t *carries = shared + nk_alignments_shared_values_simt_k;
    nk_f64_t *last_column = carries + 8 * carry_stride;
    nk_f64_t *last_row = last_column + nk_size_round_up_to_multiple_(rows * sizeof(nk_f64_t), 64) / sizeof(nk_f64_t);
    nk_u8_t *steps = (nk_u8_t *)(last_row +
                                 nk_size_round_up_to_multiple_(columns * sizeof(nk_f64_t), 64) / sizeof(nk_f64_t));
    /* The virtual row above the first: zeros for an alignment, the anchor alone for warping */
    for (nk_size_t index = lane; index <= columns; index += lanes) {
        carries[index] = warping ? (index ? NUMKONG_F64_INF : 0) : 0, carries[2 * carry_stride + index] = 0;
        carries[4 * carry_stride + index] = -NUMKONG_F64_INF, carries[6 * carry_stride + index] = 0;
    }
    nk_alignments_problem_simt_t rebased = *problem;
    rebased.gap_open = problem->gap_open * rebase, rebased.gap_extend = problem->gap_extend * rebase;
    nk_warp_sync_rocm_();
    for (nk_size_t band = 0; band * lanes < rows; ++band) {
        nk_size_t const row = band * lanes + lane;
        nk_size_t const read = band & 1, write = read ^ 1;
        nk_size_t const begin = row < rows && problem->band_begins ? problem->band_begins[row] : 0;
        nk_size_t const end = row < rows ? (problem->band_ends ? problem->band_ends[row] : columns) : 0;
        nk_alignments_value_simt_t left = virtual_column, left_gap = no_gap, up_before = virtual_column;
        for (nk_size_t sweep = 0; sweep != columns + lanes; ++sweep) {
            /* Lane t is at column sweep − t − 1, the first sweep handing out the virtual one */
            long long const column = (long long)sweep - (long long)lane - 1;
            unsigned const parity = (unsigned)(sweep & 1);
            /* Only live columns load neighbours, never an unwritten exchange or a dead carry */
            nk_alignments_value_simt_t up = outside, above_gap = no_gap, diagonal = up_before;
            if (lane == 0 && column >= 0 && (nk_size_t)column < columns) {
                nk_size_t const index = (nk_size_t)column;
                up.sum = carries[read * carry_stride + index + 1];
                up.compensation = carries[(2 + read) * carry_stride + index + 1];
                above_gap.sum = carries[(4 + read) * carry_stride + index + 1];
                above_gap.compensation = carries[(6 + read) * carry_stride + index + 1];
                diagonal.sum = carries[read * carry_stride + index];
                diagonal.compensation = carries[(2 + read) * carry_stride + index];
            }
            else if (lane != 0 && column >= -1 && column < (long long)columns) {
                unsigned const slot = (parity ^ 1) * lanes + lane - 1;
                up.sum = shared[slot], up.compensation = shared[2 * lanes + slot];
                above_gap.sum = shared[4 * lanes + slot], above_gap.compensation = shared[6 * lanes + slot];
            }
            nk_size_t const cell = (nk_size_t)column;
            int const reached = row < rows && column >= 0 && cell < columns;
            nk_alignments_value_simt_t value = outside, up_gap = no_gap;
            if (column == -1) value = virtual_column, left_gap = no_gap;
            else if (reached && cell >= begin && cell < end) {
                nk_u8_t step;
                nk_f64_t const score = nk_alignments_cell_simt_(problem, row, cell) * rebase;
                value = warping ? nk_warping_cell_simt_(score, diagonal, left, up, compensated, &step)
                                : nk_alignment_cell_simt_(&rebased, score, diagonal, left, &left_gap, up, above_gap,
                                                          &up_gap, &step);
                steps[row * columns + cell] = step;
            }
            else if (reached) left_gap = no_gap;
            if (reached && cell + 1 == columns) last_column[row] = nk_alignments_total_rocm_(value);
            if (reached && row + 1 == rows) last_row[cell] = nk_alignments_total_rocm_(value);
            if (lane + 1 == lanes && column >= -1 && column < (long long)columns) {
                nk_size_t const index = (nk_size_t)(column + 1);
                carries[write * carry_stride + index] = value.sum;
                carries[(2 + write) * carry_stride + index] = value.compensation;
                carries[(4 + write) * carry_stride + index] = up_gap.sum;
                carries[(6 + write) * carry_stride + index] = up_gap.compensation;
            }
            unsigned const slot = parity * lanes + lane;
            shared[slot] = value.sum, shared[2 * lanes + slot] = value.compensation;
            shared[4 * lanes + slot] = up_gap.sum, shared[6 * lanes + slot] = up_gap.compensation;
            if (column >= -1) left = value;
            up_before = up;
            nk_warp_sync_rocm_();
        }
    }
    /* Lane 0 walks the path while every lane reads the result from the last column and row */
    if (warping) {
        nk_f64_t const total = last_column[rows - 1];
        if (lane == 0)
            *problem->path_count = total == NUMKONG_F64_INF || nk_alignments_nan_f64_simt_(total)
                                       ? 0
                                       : nk_warping_trace_simt_(steps, columns, rows - 1, columns - 1,
                                                                problem->path_rows, problem->path_columns);
        nk_warp_sync_rocm_();
        return total / rebase;
    }
    nk_f64_t best = 0;
    nk_size_t best_row = rows, best_column = columns;
    for (nk_size_t row = 0; row != rows; ++row)
        if (last_column[row] > best) best = last_column[row], best_row = row, best_column = columns - 1;
    for (nk_size_t column = 0; column != columns; ++column)
        if (last_row[column] > best) best = last_row[column], best_row = rows - 1, best_column = column;
    if (lane == 0)
        *problem->path_count = best_row == rows ? 0
                                                : nk_alignment_trace_simt_(steps, columns, best_row, best_column,
                                                                           problem->path_rows, problem->path_columns);
    nk_warp_sync_rocm_();
    return best / rebase;
}

/** Sums @p count values of every lane in the exchange area @p shared , lane after lane with
 *  their compensations, and hands the totals back to every lane in @p sums . */
NUMKONG_DEVICE void nk_superposition_reduce_rocm_(nk_f64_t *shared, nk_f64_t const *values,
                                                  nk_f64_t const *compensations, int count, int compensated,
                                                  unsigned lane, nk_f64_t *sums) {
    unsigned const lanes = nk_alignments_lanes_simt_k;
    for (int entry = 0; entry != count; ++entry)
        shared[entry * lanes + lane] = values[entry], shared[(9 + entry) * lanes + lane] = compensations[entry];
    nk_warp_sync_rocm_();
    if (lane == 0)
        for (int entry = 0; entry != count; ++entry) {
            nk_f64_t sum = 0, compensation = 0;
            for (unsigned other = 0; other != lanes; ++other) {
                sum = nk_alignments_add_simt_(sum, &compensation, shared[entry * lanes + other], compensated);
                compensation += shared[(9 + entry) * lanes + other];
            }
            shared[entry * lanes] = nk_f64_compensated_sum_rocm_(sum, compensation);
        }
    nk_warp_sync_rocm_();
    for (int entry = 0; entry != count; ++entry) sums[entry] = shared[entry * lanes];
    nk_warp_sync_rocm_();
}

/** Runs one superposition call on a warp's lanes, as @c nk_superposition_chains_serial_ fits it,
 *  over @c nk_alignments_exchange_bytes_simt_ bytes of @p scratch , lane 0 writing the outputs. */
NUMKONG_DEVICE void nk_superposition_warp_rocm_(nk_superposition_problem_simt_t const *problem, void *scratch,
                                                unsigned lane) {
    nk_f64_t *shared = (nk_f64_t *)scratch;
    unsigned const lanes = nk_alignments_lanes_simt_k;
    int const wide = problem->wide, compensated = problem->compensated;
    nk_size_t const pairs = problem->pairs;
    nk_f64_t partial[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, errors[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, sums[9];
    /* A non-finite matched point or an index past its chain leaves the fit undefined */
    for (nk_size_t pair = lane; pair < pairs; pair += lanes) {
        nk_u32_t const a_index = problem->pairs_a[pair], b_index = problem->pairs_b[pair];
        if (a_index >= problem->a_count || b_index >= problem->b_count) {
            partial[2] = 1;
            continue;
        }
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const a_value = nk_superposition_coordinate_simt_(problem->a_points, wide, a_index, axis);
            nk_f64_t const b_value = nk_superposition_coordinate_simt_(problem->b_points, wide, b_index, axis);
            if (!nk_alignments_finite_f64_simt_(a_value) || !nk_alignments_finite_f64_simt_(b_value)) partial[2] = 1;
            else {
                nk_f64_t const a_magnitude = a_value < 0 ? -a_value : a_value;
                nk_f64_t const b_magnitude = b_value < 0 ? -b_value : b_value;
                partial[0] = a_magnitude > partial[0] ? a_magnitude : partial[0];
                partial[1] = b_magnitude > partial[1] ? b_magnitude : partial[1];
            }
        }
    }
    for (int entry = 0; entry != 3; ++entry) shared[entry * lanes + lane] = partial[entry];
    nk_warp_sync_rocm_();
    if (lane == 0)
        for (unsigned other = 1; other != lanes; ++other) {
            shared[0] = shared[other] > shared[0] ? shared[other] : shared[0];
            shared[lanes] = shared[lanes + other] > shared[lanes] ? shared[lanes + other] : shared[lanes];
            shared[2 * lanes] += shared[2 * lanes + other];
        }
    nk_warp_sync_rocm_();
    nk_f64_t const a_largest = shared[0], b_largest = shared[lanes], undefined = shared[2 * lanes];
    nk_warp_sync_rocm_();
    if (undefined != 0) {
        if (lane == 0) {
            for (int cell = 0; cell != 9; ++cell) problem->rotation[cell] = nk_alignments_nan_simt_();
            for (int axis = 0; axis != 3; ++axis) problem->translation[axis] = nk_alignments_nan_simt_();
            *problem->rmsd = nk_alignments_nan_simt_();
        }
        return;
    }
    nk_f64_t rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (!pairs) {
        if (lane == 0) {
            for (int cell = 0; cell != 9; ++cell) problem->rotation[cell] = rotation[cell];
            for (int axis = 0; axis != 3; ++axis) problem->translation[axis] = 0;
            *problem->rmsd = 0;
        }
        return;
    }
    nk_f64_t const a_rebase = nk_alignments_rebase_simt_(a_largest), b_rebase = nk_alignments_rebase_simt_(b_largest);
    nk_f64_t const common_rebase = a_rebase < b_rebase ? a_rebase : b_rebase;
    for (int entry = 0; entry != 9; ++entry) partial[entry] = 0, errors[entry] = 0;
    for (nk_size_t pair = lane; pair < pairs; pair += lanes)
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const a_value = nk_superposition_coordinate_simt_(problem->a_points, wide, problem->pairs_a[pair],
                                                                       axis);
            nk_f64_t const b_value = nk_superposition_coordinate_simt_(problem->b_points, wide, problem->pairs_b[pair],
                                                                       axis);
            partial[axis] = nk_alignments_add_simt_(partial[axis], &errors[axis], a_value * a_rebase, compensated);
            partial[3 + axis] = nk_alignments_add_simt_(partial[3 + axis], &errors[3 + axis], b_value * b_rebase,
                                                        compensated);
        }
    nk_superposition_reduce_rocm_(shared, partial, errors, 6, compensated, lane, sums);
    nk_f64_t a_centroid[3], b_centroid[3];
    for (int axis = 0; axis != 3; ++axis)
        a_centroid[axis] = sums[axis] / (nk_f64_t)pairs, b_centroid[axis] = sums[3 + axis] / (nk_f64_t)pairs;
    if (pairs >= 3) {
        for (int entry = 0; entry != 9; ++entry) partial[entry] = 0, errors[entry] = 0;
        for (nk_size_t pair = lane; pair < pairs; pair += lanes) {
            nk_f64_t a_point[3], b_point[3];
            for (int axis = 0; axis != 3; ++axis)
                a_point[axis] = nk_superposition_coordinate_simt_(problem->a_points, wide, problem->pairs_a[pair],
                                                                  axis) *
                                    a_rebase -
                                a_centroid[axis],
                b_point[axis] = nk_superposition_coordinate_simt_(problem->b_points, wide, problem->pairs_b[pair],
                                                                  axis) *
                                    b_rebase -
                                b_centroid[axis];
            for (int entry = 0; entry != 9; ++entry)
                partial[entry] = nk_alignments_add_simt_(partial[entry], &errors[entry],
                                                         a_point[entry / 3] * b_point[entry % 3], compensated);
        }
        nk_superposition_reduce_rocm_(shared, partial, errors, 9, compensated, lane, sums);
        nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];
        nk_svd3x3_f64_rocm_(sums, svd_left, svd_diagonal, svd_right);
        nk_rotation_from_svd_f64_rocm_(svd_left, svd_right, rotation);
        if (nk_det3x3_f64_rocm_(rotation) < 0) {
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
            nk_rotation_from_svd_f64_rocm_(svd_left, svd_right, rotation);
        }
    }
    nk_f64_t const a_to_common = common_rebase / a_rebase, b_to_common = common_rebase / b_rebase;
    for (int entry = 0; entry != 9; ++entry) partial[entry] = 0, errors[entry] = 0;
    for (nk_size_t pair = lane; pair < pairs; pair += lanes) {
        nk_f64_t a_point[3], b_point[3];
        for (int axis = 0; axis != 3; ++axis)
            a_point[axis] = (nk_superposition_coordinate_simt_(problem->a_points, wide, problem->pairs_a[pair], axis) *
                                 a_rebase -
                             a_centroid[axis]) *
                            a_to_common,
            b_point[axis] = (nk_superposition_coordinate_simt_(problem->b_points, wide, problem->pairs_b[pair], axis) *
                                 b_rebase -
                             b_centroid[axis]) *
                            b_to_common;
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const delta = rotation[axis * 3] * a_point[0] + rotation[axis * 3 + 1] * a_point[1] +
                                   rotation[axis * 3 + 2] * a_point[2] - b_point[axis];
            partial[0] = nk_alignments_add_simt_(partial[0], &errors[0], delta * delta, compensated);
        }
    }
    nk_superposition_reduce_rocm_(shared, partial, errors, 1, compensated, lane, sums);
    if (lane != 0) return;
    for (int cell = 0; cell != 9; ++cell) problem->rotation[cell] = rotation[cell];
    for (int axis = 0; axis != 3; ++axis) {
        nk_f64_t const rotated = rotation[axis * 3] * a_centroid[0] + rotation[axis * 3 + 1] * a_centroid[1] +
                                 rotation[axis * 3 + 2] * a_centroid[2];
        problem->translation[axis] = (b_centroid[axis] * b_to_common - rotated * a_to_common) / common_rebase;
    }
    *problem->rmsd = nk_sqrt_f64_rocm_(sums[0] / (nk_f64_t)pairs) / common_rebase;
}

/** One warp's @c nk_alignment_f64_best over @p scratch , returning the score on every
 *  lane, with lane 0 writing the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_alignment_warp_f64_rocm_(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                    nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                    nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                    nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t *path_count,
                                                    void *scratch, unsigned lane) {
    nk_alignments_problem_simt_t problem;
    problem.matrix = similarities, problem.rows = rows, problem.columns = columns, problem.stride = similarities_stride;
    problem.band_begins = band_begins, problem.band_ends = band_ends, problem.path_rows = path_rows;
    problem.path_columns = path_columns, problem.path_count = path_count, problem.workspace = scratch;
    problem.gap_open = gap_open, problem.gap_extend = gap_extend, problem.warping = 0, problem.wide = 1;
    problem.chains = 0, problem.compensated = 1;
    return nk_alignments_warp_rocm_(&problem, lane);
}

/** One warp's @c nk_warping_f64_best over @p scratch , returning the cost on every
 *  lane, with lane 0 writing the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_warping_warp_f64_rocm_(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t costs_stride, nk_u32_t const *band_begins,
                                                  nk_u32_t const *band_ends, nk_u32_t *path_rows,
                                                  nk_u32_t *path_columns, nk_size_t *path_count, void *scratch,
                                                  unsigned lane) {
    nk_alignments_problem_simt_t problem;
    problem.matrix = costs, problem.rows = rows, problem.columns = columns, problem.stride = costs_stride;
    problem.band_begins = band_begins, problem.band_ends = band_ends, problem.path_rows = path_rows;
    problem.path_columns = path_columns, problem.path_count = path_count, problem.workspace = scratch;
    problem.gap_open = 0, problem.gap_extend = 0, problem.warping = 1, problem.wide = 1;
    problem.chains = 0, problem.compensated = 1;
    return nk_alignments_warp_rocm_(&problem, lane);
}

/** One warp's @c nk_superposition_f64_best over @p scratch , with lane 0 writing the outputs. */
NUMKONG_DEVICE void nk_superposition_warp_f64_rocm_(nk_f64_t const *a_points, nk_size_t a_count,
                                                    nk_f64_t const *b_points, nk_size_t b_count,
                                                    nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                    void *scratch, unsigned lane) {
    nk_superposition_problem_simt_t problem;
    problem.a_points = a_points, problem.b_points = b_points, problem.a_count = a_count, problem.b_count = b_count;
    problem.pairs = pairs, problem.pairs_a = pairs_a, problem.pairs_b = pairs_b, problem.rotation = rotation;
    problem.translation = translation, problem.rmsd = rmsd, problem.wide = 1, problem.compensated = 1;
    nk_superposition_warp_rocm_(&problem, scratch, lane);
}

/** One warp's @c nk_alignment_f32_best over @p scratch , returning the score on every
 *  lane, with lane 0 writing the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_alignment_warp_f32_rocm_(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                    nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                    nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                    nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t *path_count,
                                                    void *scratch, unsigned lane) {
    nk_alignments_problem_simt_t problem;
    problem.matrix = similarities, problem.rows = rows, problem.columns = columns, problem.stride = similarities_stride;
    problem.band_begins = band_begins, problem.band_ends = band_ends, problem.path_rows = path_rows;
    problem.path_columns = path_columns, problem.path_count = path_count, problem.workspace = scratch;
    problem.gap_open = gap_open, problem.gap_extend = gap_extend, problem.warping = 0, problem.wide = 0;
    problem.chains = 0, problem.compensated = 0;
    return nk_alignments_warp_rocm_(&problem, lane);
}

/** One warp's @c nk_warping_f32_best over @p scratch , returning the cost on every
 *  lane, with lane 0 writing the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_warping_warp_f32_rocm_(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t costs_stride, nk_u32_t const *band_begins,
                                                  nk_u32_t const *band_ends, nk_u32_t *path_rows,
                                                  nk_u32_t *path_columns, nk_size_t *path_count, void *scratch,
                                                  unsigned lane) {
    nk_alignments_problem_simt_t problem;
    problem.matrix = costs, problem.rows = rows, problem.columns = columns, problem.stride = costs_stride;
    problem.band_begins = band_begins, problem.band_ends = band_ends, problem.path_rows = path_rows;
    problem.path_columns = path_columns, problem.path_count = path_count, problem.workspace = scratch;
    problem.gap_open = 0, problem.gap_extend = 0, problem.warping = 1, problem.wide = 0;
    problem.chains = 0, problem.compensated = 0;
    return nk_alignments_warp_rocm_(&problem, lane);
}

/** One warp's @c nk_superposition_f32_best over @p scratch , with lane 0 writing the outputs. */
NUMKONG_DEVICE void nk_superposition_warp_f32_rocm_(nk_f32_t const *a_points, nk_size_t a_count,
                                                    nk_f32_t const *b_points, nk_size_t b_count,
                                                    nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                    void *scratch, unsigned lane) {
    nk_superposition_problem_simt_t problem;
    problem.a_points = a_points, problem.b_points = b_points, problem.a_count = a_count, problem.b_count = b_count;
    problem.pairs = pairs, problem.pairs_a = pairs_a, problem.pairs_b = pairs_b, problem.rotation = rotation;
    problem.translation = translation, problem.rmsd = rmsd, problem.wide = 0, problem.compensated = 0;
    nk_superposition_warp_rocm_(&problem, scratch, lane);
}

#if NUMKONG_TARGET_ROCM

/** The arguments of one launched program, by value. */
typedef struct nk_alignments_launch_rocm_t {
    nk_alignments_problem_simt_t problem;
    nk_f64_t *result;
} nk_alignments_launch_rocm_t;

static __global__ void __launch_bounds__(nk_alignments_lanes_simt_k, 1)
    nk_alignments_rocm_kernel_(nk_alignments_launch_rocm_t const launch) {
    nk_f64_t const result = nk_alignments_warp_rocm_(&launch.problem, threadIdx.x);
    if (threadIdx.x == 0) *launch.result = result;
}

#if NUMKONG_FAMILY_ALIGNMENTS
static __global__ void __launch_bounds__(nk_alignments_lanes_simt_k, 1)
    nk_superposition_rocm_kernel_(nk_superposition_problem_simt_t const problem) {
    __shared__ nk_f64_t exchange[nk_alignments_shared_values_simt_k];
    nk_superposition_warp_rocm_(&problem, exchange, threadIdx.x);
}
#endif // NUMKONG_FAMILY_ALIGNMENTS

/** Checks the host-side contract of a program and launches its one warp. */
NUMKONG_INLINE nk_status_t nk_alignments_launch_rocm_(void const *matrix, int wide, int warping, nk_size_t rows,
                                                      nk_size_t columns, nk_size_t stride, nk_u32_t const *band_begins,
                                                      nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                      nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                      nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                      void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32) || path_capacity < rows + columns)
        return nk_unexpected_dimensions_k;
    if ((band_begins == NUMKONG_NULL) != (band_ends == NUMKONG_NULL)) return nk_unexpected_dimensions_k;
    if ((uintptr_t)workspace & (nk_default_alignment_k - 1)) return nk_misaligned_k;
    if (workspace_bytes < nk_alignments_workspace_bytes_simt_(rows, columns)) return nk_unexpected_dimensions_k;
    nk_size_t const value_bytes = wide ? sizeof(nk_f64_t) : sizeof(nk_f32_t);
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    int const reached = nk_memory_accessible_rocm_(matrix, rows ? (rows - 1) * stride + columns * value_bytes : 0) &&
                        nk_memory_accessible_rocm_(band_begins, band_begins ? rows * sizeof(nk_u32_t) : 0) &&
                        nk_memory_accessible_rocm_(band_ends, band_ends ? rows * sizeof(nk_u32_t) : 0) &&
                        nk_memory_accessible_rocm_(path_rows, path_capacity * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_rocm_(path_columns, path_capacity * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_rocm_(path_count, sizeof(nk_size_t)) &&
                        nk_memory_accessible_rocm_(result, sizeof(nk_f64_t)) &&
                        nk_memory_accessible_rocm_(workspace, workspace_bytes);
    nk_device_leave_rocm_(caller);
    if (!reached) return nk_device_memory_mismatch_k;
    nk_alignments_launch_rocm_t launch;
    launch.problem.matrix = matrix, launch.problem.rows = rows, launch.problem.columns = columns;
    launch.problem.stride = stride, launch.problem.band_begins = band_begins, launch.problem.band_ends = band_ends;
    launch.problem.path_rows = path_rows, launch.problem.path_columns = path_columns;
    launch.problem.path_count = path_count, launch.problem.workspace = workspace;
    launch.problem.gap_open = gap_open, launch.problem.gap_extend = gap_extend;
    launch.problem.warping = warping, launch.problem.wide = wide, launch.result = result;
    launch.problem.chains = 0, launch.problem.compensated = wide;
    void *arguments[1] = {&launch};
    return nk_launch_rocm_((void const *)&nk_alignments_rocm_kernel_, 1, nk_alignments_lanes_simt_k, arguments, 0,
                           stream);
}

#if NUMKONG_FAMILY_ALIGNMENTS
NUMKONG_INLINE nk_status_t nk_superposition_launch_rocm_(void const *a_points, nk_size_t a_count, void const *b_points,
                                                         nk_size_t b_count, nk_u32_t const *pairs_a,
                                                         nk_u32_t const *pairs_b, nk_size_t pairs, int wide,
                                                         nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                         nk_stream_t stream) {
    if (((nk_u64_t)a_count >> 32) || ((nk_u64_t)b_count >> 32) || ((nk_u64_t)pairs >> 32))
        return nk_unexpected_dimensions_k;
    nk_size_t const value_bytes = wide ? sizeof(nk_f64_t) : sizeof(nk_f32_t);
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    int const reached = nk_memory_accessible_rocm_(a_points, a_count * 3 * value_bytes) &&
                        nk_memory_accessible_rocm_(b_points, b_count * 3 * value_bytes) &&
                        nk_memory_accessible_rocm_(pairs_a, pairs * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_rocm_(pairs_b, pairs * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_rocm_(rotation, 9 * sizeof(nk_f64_t)) &&
                        nk_memory_accessible_rocm_(translation, 3 * sizeof(nk_f64_t)) &&
                        nk_memory_accessible_rocm_(rmsd, sizeof(nk_f64_t));
    nk_device_leave_rocm_(caller);
    if (!reached) return nk_device_memory_mismatch_k;
    nk_superposition_problem_simt_t problem;
    problem.a_points = a_points, problem.b_points = b_points, problem.a_count = a_count, problem.b_count = b_count;
    problem.pairs = pairs, problem.pairs_a = pairs_a, problem.pairs_b = pairs_b, problem.rotation = rotation;
    problem.translation = translation, problem.rmsd = rmsd, problem.wide = wide;
    problem.compensated = wide;
    void *arguments[1] = {&problem};
    return nk_launch_rocm_((void const *)&nk_superposition_rocm_kernel_, 1, nk_alignments_lanes_simt_k, arguments, 0,
                           stream);
}

#if NUMKONG_DTYPE_F64
NUMKONG_API nk_status_t nk_alignment_workspace_f64_rocm(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream) {
    nk_unused_(stream);
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_workspace_bytes_simt_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_workspace_f64_rocm(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream) {
    nk_unused_(stream);
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_workspace_bytes_simt_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f64_rocm(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_rocm_(similarities, 1, 0, rows, columns, similarities_stride, band_begins, band_ends,
                                      gap_open, gap_extend, path_rows, path_columns, path_capacity, path_count, result,
                                      workspace, workspace_bytes, stream);
}

NUMKONG_API nk_status_t nk_warping_f64_rocm(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_rocm_(costs, 1, 1, rows, columns, costs_stride, band_begins, band_ends, 0, 0, path_rows,
                                      path_columns, path_capacity, path_count, result, workspace, workspace_bytes,
                                      stream);
}

NUMKONG_API nk_status_t nk_superposition_f64_rocm(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream) {
    return nk_superposition_launch_rocm_(a_points, a_count, b_points, b_count, pairs_a, pairs_b, pairs, 1, rotation,
                                         translation, rmsd, stream);
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_alignment_workspace_f32_rocm(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream) {
    nk_unused_(stream);
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_workspace_bytes_simt_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_rocm(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream) {
    nk_unused_(stream);
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_workspace_bytes_simt_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f32_rocm(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_rocm_(similarities, 0, 0, rows, columns, similarities_stride, band_begins, band_ends,
                                      gap_open, gap_extend, path_rows, path_columns, path_capacity, path_count, result,
                                      workspace, workspace_bytes, stream);
}

NUMKONG_API nk_status_t nk_warping_f32_rocm(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_rocm_(costs, 0, 1, rows, columns, costs_stride, band_begins, band_ends, 0, 0, path_rows,
                                      path_columns, path_capacity, path_count, result, workspace, workspace_bytes,
                                      stream);
}

NUMKONG_API nk_status_t nk_superposition_f32_rocm(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream) {
    return nk_superposition_launch_rocm_(a_points, a_count, b_points, b_count, pairs_a, pairs_b, pairs, 0, rotation,
                                         translation, rmsd, stream);
}
#endif
#endif // NUMKONG_FAMILY_ALIGNMENTS

#endif // NUMKONG_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_ALIGNMENTS_ROCM_CUH
