/**
 *  @file include/numkong/alignments/metal.h
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments, dynamic time warping and superpositions of @c f32 chains on the SIMT cores of
 *      every Apple GPU, launched from C.
 *
 *  @sa c/numkong/alignments.h
 *  @sa include/numkong/alignments/metal.metal, the kernels this embeds
 *
 *  Every signature matches the @c cuda capability's, with an @c id<MTLCommandQueue> as the stream.
 *  Inputs, paths, outputs and the workspace are unified memory from
 *  @c nk_memory_allocate_unified_metal . One simdgroup runs each call, in @c f32 , as Apple GPUs
 *  have no @c f64 , and writes the @c f64 outputs as their bits.
 */
#ifndef NUMKONG_ALIGNMENTS_METAL_H
#define NUMKONG_ALIGNMENTS_METAL_H

#if NUMKONG_ARCH_METAL_
#include "numkong/metal.h" // `nk_metal_call_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_alignments_source_metal_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/alignments/metal.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

/** Lanes of the one simdgroup each call runs on. */
enum { nk_alignments_lanes_metal_k = 32 };

/** The launch record of a program, laid out as the kernels' record of the same name. */
typedef struct {
    nk_u64_t rows, columns, stride;
    nk_f32_t gap_open, gap_extend;
    nk_u32_t warping, banded;
} nk_alignments_arguments_metal_t;

/** The launch record of a superposition, laid out as the kernels' record of the same name. */
typedef struct {
    nk_u64_t a_count, b_count, pairs;
} nk_superposition_arguments_metal_t;

/** The scratch bytes of one alignment or warping program over @p rows × @p columns on Metal. */
NUMKONG_INLINE nk_size_t nk_alignments_scratch_bytes_metal_(nk_size_t rows, nk_size_t columns) {
    nk_size_t const carry_bytes = nk_size_round_up_to_multiple_((columns + 1) * sizeof(nk_f32_t), 64);
    return 8 * nk_alignments_lanes_metal_k * sizeof(nk_f32_t) + 4 * carry_bytes +
           nk_size_round_up_to_multiple_(rows * sizeof(nk_f32_t), 64) +
           nk_size_round_up_to_multiple_(columns * sizeof(nk_f32_t), 64) +
           nk_size_round_up_to_multiple_(rows * columns, 64);
}

/** Sizes the workspace of an alignment or a warping, which share one program. */
NUMKONG_INLINE nk_status_t nk_alignments_workspace_metal_(nk_size_t rows, nk_size_t columns,
                                                          nk_workspace_t *workspace) {
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_scratch_bytes_metal_(rows, columns);
    workspace->fastest_bytes = bytes, workspace->smallest_bytes = bytes, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

/** Checks the host-side contract of a program and launches its one simdgroup. */
NUMKONG_INLINE nk_status_t nk_alignments_launch_metal_(nk_f32_t const *matrix, int warping, nk_size_t rows,
                                                       nk_size_t columns, nk_size_t stride, nk_u32_t const *band_begins,
                                                       nk_u32_t const *band_ends, nk_f64_t gap_open,
                                                       nk_f64_t gap_extend, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                       nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32) || path_capacity < rows + columns)
        return nk_unexpected_dimensions_k;
    if ((band_begins == NUMKONG_NULL) != (band_ends == NUMKONG_NULL)) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace & (nk_default_alignment_k - 1)) return nk_misaligned_k;
    if (stride & (sizeof(nk_f32_t) - 1)) return nk_misaligned_k;
    if (workspace_bytes < nk_alignments_scratch_bytes_metal_(rows, columns)) return nk_unexpected_dimensions_k;
    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t const matrix_bytes = rows ? (rows - 1) * stride + columns * sizeof(nk_f32_t) : sizeof(nk_f32_t);
    nk_size_t offsets[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    void *buffers[8];
    buffers[0] = nk_resolve_metal_(&call, matrix, matrix_bytes, &offsets[0]);
    buffers[1] = band_begins ? nk_resolve_metal_(&call, band_begins, rows * sizeof(nk_u32_t), &offsets[1]) : buffers[0];
    buffers[2] = band_ends ? nk_resolve_metal_(&call, band_ends, rows * sizeof(nk_u32_t), &offsets[2]) : buffers[0];
    buffers[3] = nk_resolve_metal_(&call, path_rows, path_capacity * sizeof(nk_u32_t), &offsets[3]);
    buffers[4] = nk_resolve_metal_(&call, path_columns, path_capacity * sizeof(nk_u32_t), &offsets[4]);
    buffers[5] = nk_resolve_metal_(&call, path_count, sizeof(nk_size_t), &offsets[5]);
    buffers[6] = nk_resolve_metal_(&call, result, sizeof(nk_f64_t), &offsets[6]);
    buffers[7] = nk_resolve_metal_(&call, workspace, workspace_bytes, &offsets[7]);
    for (int index = 0; index != 8; ++index)
        if (!buffers[index]) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    if (!band_begins) offsets[1] = offsets[2] = offsets[0];
    void *const pipeline = nk_pipeline_metal_(call.context, nk_alignments_source_metal_,
                                              "nk_alignments_f32_metal_kernel_", NUMKONG_METAL_LANGUAGE_4_0_);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
    for (int index = 0; index != 8; ++index) nk_bind_metal_(call.encoder, buffers[index], offsets[index], index);
    nk_alignments_arguments_metal_t arguments;
    arguments.rows = rows, arguments.columns = columns, arguments.stride = stride;
    arguments.gap_open = (nk_f32_t)gap_open, arguments.gap_extend = (nk_f32_t)gap_extend;
    arguments.warping = (nk_u32_t)warping, arguments.banded = band_begins != NUMKONG_NULL;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 8);
    nk_metal_size_t const groups = {1, 1, 1}, threads = {nk_alignments_lanes_metal_k, 1, 1};
    return nk_dispatch_metal_(&call, groups, threads);
}

#if NUMKONG_TARGET_METAL
#if NUMKONG_FAMILY_ALIGNMENTS

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_alignment_workspace_f32_metal(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                         nk_stream_t stream) {
    nk_unused_(stream);
    return nk_alignments_workspace_metal_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_metal(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                       nk_stream_t stream) {
    nk_unused_(stream);
    return nk_alignments_workspace_metal_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_f32_metal(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                               nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                               nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                               nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                               nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                               nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_metal_(similarities, 0, rows, columns, similarities_stride, band_begins, band_ends,
                                       gap_open, gap_extend, path_rows, path_columns, path_capacity, path_count, result,
                                       workspace, workspace_bytes, stream);
}

NUMKONG_API nk_status_t nk_warping_f32_metal(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                             nk_size_t costs_stride, nk_u32_t const *band_begins,
                                             nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                             nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                             void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_alignments_launch_metal_(costs, 1, rows, columns, costs_stride, band_begins, band_ends, 0, 0, path_rows,
                                       path_columns, path_capacity, path_count, result, workspace, workspace_bytes,
                                       stream);
}

NUMKONG_API nk_status_t nk_superposition_f32_metal(nk_f32_t const *a_points, nk_size_t a_count,
                                                   nk_f32_t const *b_points, nk_size_t b_count, nk_u32_t const *pairs_a,
                                                   nk_u32_t const *pairs_b, nk_size_t pairs, nk_f64_t *rotation,
                                                   nk_f64_t *translation, nk_f64_t *rmsd, nk_stream_t stream) {
    if (((nk_u64_t)a_count >> 32) || ((nk_u64_t)b_count >> 32) || ((nk_u64_t)pairs >> 32))
        return nk_unexpected_dimensions_k;
    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t offsets[7] = {0, 0, 0, 0, 0, 0, 0};
    void *buffers[7];
    buffers[0] = nk_resolve_metal_(&call, a_points, (a_count ? a_count : 1) * 3 * sizeof(nk_f32_t), &offsets[0]);
    buffers[1] = nk_resolve_metal_(&call, b_points, (b_count ? b_count : 1) * 3 * sizeof(nk_f32_t), &offsets[1]);
    buffers[2] = pairs ? nk_resolve_metal_(&call, pairs_a, pairs * sizeof(nk_u32_t), &offsets[2]) : buffers[0];
    buffers[3] = pairs ? nk_resolve_metal_(&call, pairs_b, pairs * sizeof(nk_u32_t), &offsets[3]) : buffers[0];
    buffers[4] = nk_resolve_metal_(&call, rotation, 9 * sizeof(nk_f64_t), &offsets[4]);
    buffers[5] = nk_resolve_metal_(&call, translation, 3 * sizeof(nk_f64_t), &offsets[5]);
    buffers[6] = nk_resolve_metal_(&call, rmsd, sizeof(nk_f64_t), &offsets[6]);
    for (int index = 0; index != 7; ++index)
        if (!buffers[index]) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_alignments_source_metal_,
                                              "nk_superposition_f32_metal_kernel_", NUMKONG_METAL_LANGUAGE_4_0_);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
    for (int index = 0; index != 7; ++index) nk_bind_metal_(call.encoder, buffers[index], offsets[index], index);
    nk_superposition_arguments_metal_t arguments;
    arguments.a_count = a_count, arguments.b_count = b_count, arguments.pairs = pairs;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 7);
    nk_metal_size_t const groups = {1, 1, 1}, threads = {nk_alignments_lanes_metal_k, 1, 1};
    return nk_dispatch_metal_(&call, groups, threads);
}
#endif
#endif // NUMKONG_FAMILY_ALIGNMENTS

#endif // NUMKONG_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_ALIGNMENTS_METAL_H
