/**
 *  @file include/numkong/alignments/cuda.cuh
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments, dynamic time warping and superpositions on the SIMT cores of every CUDA
 *      device, the @c cuda warp entries and exports.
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
#ifndef NUMKONG_ALIGNMENTS_CUDA_CUH
#define NUMKONG_ALIGNMENTS_CUDA_CUH

#if NUMKONG_ARCH_CUDA_

#include "numkong/cuda.cuh"

/** The warp barrier of @c simt.cuh : the barrier also orders the lanes' writes to the scratch. */
NUMKONG_DEVICE void nk_alignments_warp_sync_cuda_(void) { __syncwarp(0xFFFFFFFFu); }

#include "numkong/alignments/simt.cuh"

#if defined(__cplusplus)
extern "C" {
#endif

/** One warp's @c nk_alignment_f64_best over @p scratch , returning the score on every
 *  lane, with lane 0 writing the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_alignment_warp_f64_cuda_(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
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
    return nk_alignments_warp_simt_(&problem, lane);
}

/** One warp's @c nk_warping_f64_best over @p scratch , returning the cost on every
 *  lane, with lane 0 writing the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_warping_warp_f64_cuda_(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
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
    return nk_alignments_warp_simt_(&problem, lane);
}

/** One warp's @c nk_superposition_f64_best over @p scratch , with lane 0 writing the outputs. */
NUMKONG_DEVICE void nk_superposition_warp_f64_cuda_(nk_f64_t const *a_points, nk_size_t a_count,
                                                    nk_f64_t const *b_points, nk_size_t b_count,
                                                    nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                    void *scratch, unsigned lane) {
    nk_superposition_problem_simt_t problem;
    problem.a_points = a_points, problem.b_points = b_points, problem.a_count = a_count, problem.b_count = b_count;
    problem.pairs = pairs, problem.pairs_a = pairs_a, problem.pairs_b = pairs_b, problem.rotation = rotation;
    problem.translation = translation, problem.rmsd = rmsd, problem.wide = 1, problem.compensated = 1;
    nk_superposition_warp_simt_(&problem, scratch, lane);
}

/** One warp's @c nk_alignment_f32_best over @p scratch , returning the score on every
 *  lane, with lane 0 writing the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_alignment_warp_f32_cuda_(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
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
    return nk_alignments_warp_simt_(&problem, lane);
}

/** One warp's @c nk_warping_f32_best over @p scratch , returning the cost on every
 *  lane, with lane 0 writing the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_warping_warp_f32_cuda_(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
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
    return nk_alignments_warp_simt_(&problem, lane);
}

/** One warp's @c nk_superposition_f32_best over @p scratch , with lane 0 writing the outputs. */
NUMKONG_DEVICE void nk_superposition_warp_f32_cuda_(nk_f32_t const *a_points, nk_size_t a_count,
                                                    nk_f32_t const *b_points, nk_size_t b_count,
                                                    nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                    void *scratch, unsigned lane) {
    nk_superposition_problem_simt_t problem;
    problem.a_points = a_points, problem.b_points = b_points, problem.a_count = a_count, problem.b_count = b_count;
    problem.pairs = pairs, problem.pairs_a = pairs_a, problem.pairs_b = pairs_b, problem.rotation = rotation;
    problem.translation = translation, problem.rmsd = rmsd, problem.wide = 0, problem.compensated = 0;
    nk_superposition_warp_simt_(&problem, scratch, lane);
}

#if NUMKONG_TARGET_CUDA

/** The arguments of one launched program, by value. */
typedef struct nk_alignments_launch_cuda_t {
    nk_alignments_problem_simt_t problem;
    nk_f64_t *result;
} nk_alignments_launch_cuda_t;

static __global__ void __launch_bounds__(nk_alignments_lanes_simt_k, 1)
    nk_alignments_cuda_kernel_(nk_alignments_launch_cuda_t const launch) {
    nk_f64_t const result = nk_alignments_warp_simt_(&launch.problem, threadIdx.x);
    if (threadIdx.x == 0) *launch.result = result;
}

#if NUMKONG_FAMILY_ALIGNMENTS
static __global__ void __launch_bounds__(nk_alignments_lanes_simt_k, 1)
    nk_superposition_cuda_kernel_(nk_superposition_problem_simt_t const problem) {
    __shared__ nk_f64_t exchange[nk_alignments_shared_values_simt_k];
    nk_superposition_warp_simt_(&problem, exchange, threadIdx.x);
}
#endif // NUMKONG_FAMILY_ALIGNMENTS

/** Checks the host-side contract of a program and launches its one warp. */
NUMKONG_INLINE nk_status_t nk_alignments_launch_cuda_(void const *matrix, int wide, int warping, nk_size_t rows,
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
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    int const reached = nk_memory_accessible_cuda_(matrix, rows ? (rows - 1) * stride + columns * value_bytes : 0) &&
                        nk_memory_accessible_cuda_(band_begins, band_begins ? rows * sizeof(nk_u32_t) : 0) &&
                        nk_memory_accessible_cuda_(band_ends, band_ends ? rows * sizeof(nk_u32_t) : 0) &&
                        nk_memory_accessible_cuda_(path_rows, path_capacity * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_cuda_(path_columns, path_capacity * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_cuda_(path_count, sizeof(nk_size_t)) &&
                        nk_memory_accessible_cuda_(result, sizeof(nk_f64_t)) &&
                        nk_memory_accessible_cuda_(workspace, workspace_bytes);
    nk_device_leave_cuda_(caller);
    if (!reached) return nk_device_memory_mismatch_k;
    nk_alignments_launch_cuda_t launch;
    launch.problem.matrix = matrix, launch.problem.rows = rows, launch.problem.columns = columns;
    launch.problem.stride = stride, launch.problem.band_begins = band_begins, launch.problem.band_ends = band_ends;
    launch.problem.path_rows = path_rows, launch.problem.path_columns = path_columns;
    launch.problem.path_count = path_count, launch.problem.workspace = workspace;
    launch.problem.gap_open = gap_open, launch.problem.gap_extend = gap_extend;
    launch.problem.warping = warping, launch.problem.wide = wide, launch.result = result;
    launch.problem.chains = 0, launch.problem.compensated = wide;
    void *arguments[1] = {&launch};
    return nk_launch_cuda_((void const *)&nk_alignments_cuda_kernel_, 1, nk_alignments_lanes_simt_k, arguments, 0,
                           stream);
}

#if NUMKONG_FAMILY_ALIGNMENTS
NUMKONG_INLINE nk_status_t nk_superposition_launch_cuda_(void const *a_points, nk_size_t a_count, void const *b_points,
                                                         nk_size_t b_count, nk_u32_t const *pairs_a,
                                                         nk_u32_t const *pairs_b, nk_size_t pairs, int wide,
                                                         nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                         nk_stream_t stream) {
    if (((nk_u64_t)a_count >> 32) || ((nk_u64_t)b_count >> 32) || ((nk_u64_t)pairs >> 32))
        return nk_unexpected_dimensions_k;
    nk_size_t const value_bytes = wide ? sizeof(nk_f64_t) : sizeof(nk_f32_t);
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    int const reached = nk_memory_accessible_cuda_(a_points, a_count * 3 * value_bytes) &&
                        nk_memory_accessible_cuda_(b_points, b_count * 3 * value_bytes) &&
                        nk_memory_accessible_cuda_(pairs_a, pairs * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_cuda_(pairs_b, pairs * sizeof(nk_u32_t)) &&
                        nk_memory_accessible_cuda_(rotation, 9 * sizeof(nk_f64_t)) &&
                        nk_memory_accessible_cuda_(translation, 3 * sizeof(nk_f64_t)) &&
                        nk_memory_accessible_cuda_(rmsd, sizeof(nk_f64_t));
    nk_device_leave_cuda_(caller);
    if (!reached) return nk_device_memory_mismatch_k;
    nk_superposition_problem_simt_t problem;
    problem.a_points = a_points, problem.b_points = b_points, problem.a_count = a_count, problem.b_count = b_count;
    problem.pairs = pairs, problem.pairs_a = pairs_a, problem.pairs_b = pairs_b, problem.rotation = rotation;
    problem.translation = translation, problem.rmsd = rmsd, problem.wide = wide;
    problem.compensated = wide;
    void *arguments[1] = {&problem};
    return nk_launch_cuda_((void const *)&nk_superposition_cuda_kernel_, 1, nk_alignments_lanes_simt_k, arguments, 0,
                           stream);
}

#if NUMKONG_DTYPE_F64
NUMKONG_API nk_status_t nk_alignment_workspace_f64_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream) {
    nk_unused_(stream);
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_workspace_bytes_simt_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_workspace_f64_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream) {
    nk_unused_(stream);
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_workspace_bytes_simt_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f64_cuda(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_cuda_(similarities, 1, 0, rows, columns, similarities_stride, band_begins, band_ends,
                                      gap_open, gap_extend, path_rows, path_columns, path_capacity, path_count, result,
                                      workspace, workspace_bytes, stream);
}

NUMKONG_API nk_status_t nk_warping_f64_cuda(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_cuda_(costs, 1, 1, rows, columns, costs_stride, band_begins, band_ends, 0, 0, path_rows,
                                      path_columns, path_capacity, path_count, result, workspace, workspace_bytes,
                                      stream);
}

NUMKONG_API nk_status_t nk_superposition_f64_cuda(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream) {
    return nk_superposition_launch_cuda_(a_points, a_count, b_points, b_count, pairs_a, pairs_b, pairs, 1, rotation,
                                         translation, rmsd, stream);
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_alignment_workspace_f32_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream) {
    nk_unused_(stream);
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_workspace_bytes_simt_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream) {
    nk_unused_(stream);
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_workspace_bytes_simt_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f32_cuda(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_cuda_(similarities, 0, 0, rows, columns, similarities_stride, band_begins, band_ends,
                                      gap_open, gap_extend, path_rows, path_columns, path_capacity, path_count, result,
                                      workspace, workspace_bytes, stream);
}

NUMKONG_API nk_status_t nk_warping_f32_cuda(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_cuda_(costs, 0, 1, rows, columns, costs_stride, band_begins, band_ends, 0, 0, path_rows,
                                      path_columns, path_capacity, path_count, result, workspace, workspace_bytes,
                                      stream);
}

NUMKONG_API nk_status_t nk_superposition_f32_cuda(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream) {
    return nk_superposition_launch_cuda_(a_points, a_count, b_points, b_count, pairs_a, pairs_b, pairs, 0, rotation,
                                         translation, rmsd, stream);
}
#endif
#endif // NUMKONG_FAMILY_ALIGNMENTS

#endif // NUMKONG_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_ALIGNMENTS_CUDA_CUH
