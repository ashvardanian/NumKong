/**
 *  @file include/numkong/shapes/metal.h
 *  @author Ash Vardanian
 *  @date October 24, 2026
 *  @brief Chamfer, Hausdorff, superposed RMSD and exact transport of F16 point clouds on the SIMT
 *      cores of every Apple GPU, launched from C.
 *
 *  @sa include/numkong/shapes.h
 *  @sa include/numkong/shapes/metal.metal, the kernels this embeds
 *  @sa include/numkong/shapes/blackwell.cuh, the CUDA sibling of the many-to-many kernels
 *
 *  Every signature matches the @c blackwell capability's, with an @c id<MTLCommandQueue> as the
 *  stream. The pack tables, the packs, the distances, the rotations and the workspace are unified
 *  memory from @c nk_memory_allocate_unified_metal, and the packs of one launch may span at most
 *  64 of its allocations. The launcher reads every pack's header on the host to resolve its
 *  allocation, and the kernels translate the host addresses of the tables through them.
 *
 *  A transport kind solves each flip of a pair as an item on its own simdgroup, in that simdgroup's
 *  slot of the workspace, and the last of a pair's 8 flips to arrive finishes it from the records
 *  the others left in the pair's head. Gromov-Wasserstein instead runs its 3 starts per pair as the
 *  items of a second dispatch, and the last start to arrive finishes the pair. A call walks the
 *  pairs in launches of as many pairs as the workspace holds heads beside 8 slots each, every
 *  launch after one that zeroes the arrival counters of its heads.
 */
#ifndef NUMKONG_SHAPES_METAL_H
#define NUMKONG_SHAPES_METAL_H

#if NUMKONG_ARCH_METAL_
#include "numkong/metal.h"         // `nk_metal_call_t`
#include "numkong/shapes/serial.h" // `nk_shapes_packed_header_f32_t`, `nk_shapes_alignment_k`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_shapes_source_metal_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/alignments/metal.metal" suffix(, )
#embed "numkong/shapes/metal.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

/** Lanes of every Apple simdgroup, and the threads of every shapes threadgroup, four simdgroups. */
enum {
    nk_shapes_lanes_metal_k = 32,
    nk_shapes_threads_metal_k = 4 * nk_shapes_lanes_metal_k,
    nk_shapes_blocks_metal_k = 64
};

/** Pairs a sized workspace holds, as larger launches gain under 5% on an M5 Pro, and the bytes a
 *  Gromov-Wasserstein one spends past which it holds fewer, down to 16 simdgroup slots. */
enum { nk_shapes_slots_metal_k = 1024, nk_shapes_least_slots_metal_k = 16, nk_gromov_budget_metal_k = 256 << 20 };

/** One allocation the packs lie in, laid out as the kernels' record of the same name. */
typedef struct {
    nk_u64_t host_begin, host_end, device_begin;
} nk_shapes_block_metal_t;

/** The launch record of every shapes kernel, laid out as the kernels' record of the same name. */
typedef struct {
    nk_u64_t rows, columns, results_stride;
    nk_u32_t blocks, rotations;
    nk_f32_t limit;
    nk_u64_t pair_begin, pair_end, slot_bytes, head_bytes;
    nk_shapes_block_metal_t block_list[nk_shapes_blocks_metal_k];
} nk_shapes_arguments_metal_t;

nk_static_assert_(sizeof(nk_shapes_arguments_metal_t) == 72 + 24 * nk_shapes_blocks_metal_k,
                  nk_shapes_arguments_metal_must_match_the_kernels);

/**
 *  @brief Resolves the @p count packs of @p table into the allocations of @p arguments, adding each
 *      new one to the call's resources once.
 *  @param[in] points The points every pack must hold, or @c NUMKONG_SIZE_MAX for any.
 *  @return @c nk_misaligned_k for a pack off an @c nk_default_alignment_k boundary,
 *      @c nk_unexpected_dimensions_k for a pack of other @p points or a 65th allocation, or
 *      @c nk_device_memory_mismatch_k for a pack outside unified memory.
 */
NUMKONG_INLINE nk_status_t nk_shapes_resolve_packs_metal_(nk_metal_call_t *call, void const *const *table,
                                                          nk_size_t count, nk_size_t points,
                                                          nk_shapes_arguments_metal_t *arguments) {
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f32_t),
                                                                 nk_shapes_alignment_k);
    for (nk_size_t index = 0; index != count; ++index) {
        nk_size_t const address = (nk_size_t)table[index];
        if (address & (nk_default_alignment_k - 1)) return nk_misaligned_k;
        nk_size_t const pack_points = ((nk_shapes_packed_header_f32_t const *)table[index])->points;
        if (points != NUMKONG_SIZE_MAX && pack_points != points) return nk_unexpected_dimensions_k;
        nk_size_t const bytes = header_bytes + 3 * nk_size_round_up_to_multiple_(pack_points * sizeof(nk_f16_t),
                                                                                 nk_shapes_alignment_k);
        nk_u32_t block = 0;
        while (block != arguments->blocks &&
               (address - arguments->block_list[block].host_begin >
                    arguments->block_list[block].host_end - arguments->block_list[block].host_begin ||
                bytes > arguments->block_list[block].host_end - address))
            ++block;
        if (block != arguments->blocks) continue;
        if (block == nk_shapes_blocks_metal_k) return nk_unexpected_dimensions_k;
        nk_size_t offset = 0;
        void *const buffer = nk_resolve_metal_(call, table[index], bytes, &offset);
        if (!buffer) return nk_device_memory_mismatch_k;
        nk_shapes_block_metal_t *const resolved = &arguments->block_list[arguments->blocks++];
        resolved->host_begin = address - offset;
        resolved->host_end = resolved->host_begin + nk_count_metal_(buffer, "length");
        resolved->device_begin = nk_count_metal_(buffer, "gpuAddress");
    }
    return nk_success_k;
}

/** Bytes of a Wasserstein-Procrustes simdgroup's slot for clouds of up to @p largest points: the
 *  potentials, the 6 tree arrays and 2 words per node for a pivot's path, then the rotated column
 *  points of the pair. */
NUMKONG_INLINE nk_size_t nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_(nk_size_t largest) {
    return nk_size_round_up_to_multiple_(
        2 * largest * (sizeof(nk_i64_t) + 8 * sizeof(nk_u32_t)) + 3 * largest * sizeof(nk_f32_t), sizeof(nk_i64_t));
}

/** Bytes of a Gromov-Wasserstein simdgroup's slot past the transport state: 3 fixed-point matrices,
 *  the distances within both clouds, the dense plan, and the best proper and improper plans that
 *  its own flips leave. */
NUMKONG_INLINE nk_size_t nk_gromovwassersteins_simdgroup_scratch_bytes_f16_metal_(nk_size_t largest) {
    nk_size_t const cells = largest * largest;
    nk_size_t const matrices_bytes = cells * (3 * sizeof(nk_i64_t) + 3 * sizeof(nk_u32_t));
    nk_size_t const plans_bytes = 6 * 2 * largest * sizeof(nk_u32_t);
    return nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_(largest) +
           nk_size_round_up_to_multiple_(matrices_bytes + plans_bytes, sizeof(nk_i64_t));
}

/** Bytes of a pair's head, laid out as the transport kernels read it: the flip and start arrival
 *  counters, 8 flip and 3 start records of a cost and 9 rotation cells, then @p plan_words words
 *  of flip plans. */
NUMKONG_INLINE nk_size_t nk_shapes_head_bytes_metal_(nk_size_t plan_words) {
    return nk_size_round_up_to_multiple_((2 + 11 * 10 + plan_words) * sizeof(nk_u32_t), sizeof(nk_i64_t));
}

/** The larger of both sides' largest clouds, or 1 when both hold none, so slots keep bytes, and 0
 *  when a pack is above its side's, as the host reads every pack. */
NUMKONG_INLINE nk_size_t nk_shapes_largest_points_metal_(void const *const *a_packed, nk_size_t rows,
                                                         void const *const *b_packed, nk_size_t columns,
                                                         nk_size_t row_points, nk_size_t column_points) {
    if (!nk_shapes_points_in_range_u32_(a_packed, rows, 0, row_points) ||
        !nk_shapes_points_in_range_u32_(b_packed, columns, 0, column_points))
        return 0;
    nk_size_t const largest = row_points > column_points ? row_points : column_points;
    return largest ? largest : 1;
}

/**
 *  @brief Validates the contract and encodes @p kernel over every pair of @p rows row packs and
 *      @p columns column packs, in @p groups threadgroups outside the transport kinds.
 *
 *  A transport kind's simdgroups pull a pair's flips, then its starts, in launches of one pair on
 *  as few as one slot, plus a pair for every further head and 8 slots the workspace holds, each
 *  after a reset of its arrival counters.
 *
 *  @param[in] starts_kernel The kernel run over a launch's starts after its flips, or null.
 *  @param[in] points The points every pack must hold, or @c NUMKONG_SIZE_MAX for any.
 *  @param[in] head_bytes The workspace of one pair's head, or 0 outside the transport kinds.
 *  @param[in] slot_bytes The workspace of one simdgroup, or 0 outside the transport kinds.
 */
NUMKONG_INLINE nk_status_t nk_shapes_launch_metal_(char const *source, nk_size_t language_version, char const *kernel,
                                                   char const *starts_kernel, nk_size_t groups, nk_size_t points,
                                                   void const *const *a_packed, nk_size_t rows,
                                                   void const *const *b_packed, nk_size_t columns, nk_f32_t *results,
                                                   nk_size_t results_stride, nk_f32_t *rotations, nk_f32_t limit,
                                                   void *workspace, nk_size_t workspace_bytes, nk_size_t head_bytes,
                                                   nk_size_t slot_bytes, nk_stream_t stream) {
    if (!rows || !columns) return nk_success_k;
    if (((nk_size_t)results | results_stride | (nk_size_t)rotations) & (sizeof(nk_f32_t) - 1)) return nk_misaligned_k;
    if ((nk_size_t)workspace & (nk_default_alignment_k - 1)) return nk_misaligned_k;
    nk_size_t const minimum_bytes = head_bytes + slot_bytes;
    if (workspace_bytes < minimum_bytes) return nk_unexpected_dimensions_k;
    nk_size_t row_bytes, results_bytes, pairs, rotations_bytes;
    if (!nk_size_mul_checked_(columns, sizeof(nk_f32_t), &row_bytes) ||
        !nk_size_span_checked_(rows, results_stride, row_bytes, &results_bytes) ||
        !nk_size_mul_checked_(rows, columns, &pairs) ||
        !nk_size_mul_checked_(pairs, 9 * sizeof(nk_f32_t), &rotations_bytes))
        return nk_unexpected_dimensions_k;

    nk_metal_call_t call;
    nk_status_t status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_shapes_arguments_metal_t arguments;
    arguments.rows = rows, arguments.columns = columns, arguments.results_stride = results_stride;
    arguments.blocks = 0, arguments.rotations = rotations != NULL;
    arguments.limit = limit, arguments.slot_bytes = slot_bytes, arguments.head_bytes = head_bytes;
    status = nk_shapes_resolve_packs_metal_(&call, a_packed, rows, points, &arguments);
    if (status == nk_success_k) status = nk_shapes_resolve_packs_metal_(&call, b_packed, columns, points, &arguments);
    if (status != nk_success_k) return nk_abort_metal_(&call, status);
    nk_size_t a_offset = 0, b_offset = 0, results_offset = 0, rotations_offset = 0, workspace_offset = 0;
    void *const a_buffer = nk_resolve_metal_(&call, a_packed, rows * sizeof(void const *), &a_offset);
    void *const b_buffer = nk_resolve_metal_(&call, b_packed, columns * sizeof(void const *), &b_offset);
    void *const results_buffer = nk_resolve_metal_(&call, results, results_bytes, &results_offset);
    void *const rotations_buffer = rotations ? nk_resolve_metal_(&call, rotations, rotations_bytes, &rotations_offset)
                                             : results_buffer;
    void *const workspace_buffer = slot_bytes ? nk_resolve_metal_(&call, workspace, workspace_bytes, &workspace_offset)
                                              : results_buffer;
    if (!a_buffer || !b_buffer || !results_buffer || !rotations_buffer || !workspace_buffer)
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, source, kernel, language_version);
    void *const reset_pipeline = slot_bytes
                                     ? nk_pipeline_metal_(call.context, source,
                                                          "nk_shapes_arrivals_reset_metal_kernel_", language_version)
                                     : pipeline;
    void *const starts_pipeline = starts_kernel
                                      ? nk_pipeline_metal_(call.context, source, starts_kernel, language_version)
                                      : pipeline;
    if (!pipeline || !reset_pipeline || !starts_pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);

    nk_bind_metal_(call.encoder, a_buffer, a_offset, 0);
    nk_bind_metal_(call.encoder, b_buffer, b_offset, 1);
    nk_bind_metal_(call.encoder, results_buffer, results_offset, 2);
    nk_bind_metal_(call.encoder, rotations_buffer, rotations ? rotations_offset : results_offset, 3);
    if (slot_bytes) nk_bind_metal_(call.encoder, workspace_buffer, workspace_offset, 5);
    nk_size_t team_threads = nk_shapes_threads_metal_k, launch_pairs = pairs, simdgroups = 0;
    if (slot_bytes) {
        // Every flip of a launch runs at once when the workspace fits it, else simdgroups loop
        launch_pairs = 1 + (workspace_bytes - minimum_bytes) / (head_bytes + 8 * slot_bytes);
        simdgroups = (workspace_bytes - launch_pairs * head_bytes) / slot_bytes;
        // Keeps the 1D transport grids in one row of 65535, past what any Apple GPU holds resident
        simdgroups = simdgroups < 65535 ? simdgroups : 65535;
        team_threads = simdgroups * nk_shapes_lanes_metal_k < team_threads ? simdgroups * nk_shapes_lanes_metal_k
                                                                           : team_threads;
        // Whole threadgroups, so every simdgroup that runs owns a slot
        simdgroups -= simdgroups % (team_threads / nk_shapes_lanes_metal_k);
    }
    nk_size_t const team_simdgroups = team_threads / nk_shapes_lanes_metal_k;
    nk_metal_size_t const team = {team_threads, 1, 1}, reset_team = {nk_shapes_threads_metal_k, 1, 1};
    // Dispatches of one serial encoder run in order, so each launch reuses the last one's workspace
    for (nk_size_t begin = 0;; begin += launch_pairs) {
        arguments.pair_begin = begin, arguments.pair_end = pairs - begin < launch_pairs ? pairs : begin + launch_pairs;
        nk_size_t const launch_count = arguments.pair_end - begin;
        nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 4);
        nk_size_t launch_groups = groups;
        if (slot_bytes) {
            nk_size_t const reset_groups = nk_size_divide_round_up_(launch_count, nk_shapes_threads_metal_k);
            nk_metal_size_t const reset_grid = {reset_groups < 65535 ? reset_groups : 65535, 1, 1};
            nk_encoder_metal_(&call, reset_pipeline);
            nk_encode_dispatch_metal_(call.encoder, reset_grid, reset_team);
            nk_encoder_metal_(&call, pipeline);
            nk_size_t const items = simdgroups < 8 * launch_count ? simdgroups : 8 * launch_count;
            launch_groups = nk_size_divide_round_up_(items, team_simdgroups);
        }
        // Threadgroups fill rows of 65535, which every Apple GPU's grid takes in each dimension
        nk_size_t const width = launch_groups < 65535 ? launch_groups : 65535;
        nk_metal_size_t const grid = {width, nk_size_divide_round_up_(launch_groups, width), 1};
        int const last = arguments.pair_end == pairs;
        if (!starts_kernel) {
            if (last) return nk_dispatch_metal_(&call, grid, team);
            nk_encode_dispatch_metal_(call.encoder, grid, team);
            continue;
        }
        nk_encode_dispatch_metal_(call.encoder, grid, team);
        nk_size_t const starts = simdgroups < 3 * launch_count ? simdgroups : 3 * launch_count;
        nk_metal_size_t const starts_grid = {nk_size_divide_round_up_(starts, team_simdgroups), 1, 1};
        nk_encoder_metal_(&call, starts_pipeline);
        if (last) return nk_dispatch_metal_(&call, starts_grid, team);
        nk_encode_dispatch_metal_(call.encoder, starts_grid, team);
    }
}

/** The launch record past the shapes one, laid out as the kernels' record of the same name. */
typedef struct {
    nk_u64_t points, slot_bytes;
} nk_warpingprocrustes_arguments_metal_t;

/** Warp slots a Warping-Procrustes workspace record asks for to run at full speed. */
enum { nk_warpingprocrustes_fast_slots_metal_k = 256 };

/** One simdgroup's slot between chains of up to @p points points: its exchange, two carried rows,
 *  the step bytes, the path and both chains in @c f32 , on a 256-byte boundary. */
NUMKONG_INLINE nk_size_t nk_warpingprocrustes_slot_bytes_metal_(nk_size_t points) {
    return nk_size_round_up_to_multiple_(2 * nk_shapes_lanes_metal_k * sizeof(nk_f32_t) +
                                             2 * nk_size_round_up_to_multiple_((points + 1) * sizeof(nk_f32_t), 64) +
                                             nk_size_round_up_to_multiple_(points * points, 64) +
                                             2 * nk_size_round_up_to_multiple_(2 * points * sizeof(nk_u32_t), 64) +
                                             2 * nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f32_t), 64),
                                         256);
}

/** Bytes of a Warping-Procrustes simdgroup's scratch for chains of up to @p largest points, laid
 *  out as a launch's slot, or @c NUMKONG_SIZE_MAX past what a size holds. */
NUMKONG_INLINE nk_size_t nk_warpingprocrustes_simdgroup_scratch_bytes_f16_metal_(nk_size_t largest) {
    if ((nk_u64_t)largest >> 31) return NUMKONG_SIZE_MAX;
    return nk_warpingprocrustes_slot_bytes_metal_(largest);
}

#if NUMKONG_TARGET_METAL
#if NUMKONG_FAMILY_SHAPES

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_metal(nk_size_t row_points, nk_size_t column_points,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_metal(void const *const *a_packed, nk_size_t rows,
                                                     void const *const *b_packed, nk_size_t columns,
                                                     nk_size_t row_points, nk_size_t column_points, nk_f32_t *results,
                                                     nk_size_t results_stride, nk_f32_t *rotations,
                                                     nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                     nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_chamfers_packed_f16_metal_kernel_", NUMKONG_NULL,
        nk_size_divide_round_up_(rows * columns, 4), NUMKONG_SIZE_MAX, a_packed, rows, b_packed, columns, results,
        results_stride, rotations, *limit, NUMKONG_NULL, 0, 0, 0, stream);
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_metal(void const *const *a_packed, nk_size_t rows,
                                                       void const *const *b_packed, nk_size_t columns,
                                                       nk_size_t row_points, nk_size_t column_points, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_f32_t *rotations,
                                                       nk_f32_t const *limit, nk_stream_t stream) {
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_hausdorffs_packed_f16_metal_kernel_", NUMKONG_NULL,
        nk_size_divide_round_up_(rows * columns, 4), NUMKONG_SIZE_MAX, a_packed, rows, b_packed, columns, results,
        results_stride, rotations, *limit, NUMKONG_NULL, 0, 0, 0, stream);
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_metal(void const *const *a_packed, nk_size_t rows,
                                                  void const *const *b_packed, nk_size_t columns, nk_size_t row_points,
                                                  nk_size_t column_points, nk_f32_t *results, nk_size_t results_stride,
                                                  nk_stream_t stream) {
    if (!rows || !columns) return nk_success_k;
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_rmsds_packed_f16_metal_kernel_", NUMKONG_NULL,
        nk_size_divide_round_up_(rows * columns, 4), ((nk_shapes_packed_header_f32_t const *)a_packed[0])->points,
        a_packed, rows, b_packed, columns, results, results_stride, NUMKONG_NULL, NUMKONG_F32_INF, NUMKONG_NULL, 0, 0,
        0, stream);
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_metal(nk_size_t row_points,
                                                                            nk_size_t column_points,
                                                                            nk_workspace_t *workspace,
                                                                            nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_unused_(stream);
    nk_size_t const largest = row_points > column_points ? row_points : column_points;
    // Packs count their points in 32 bits, so no cloud reaches past that
    if (largest > NUMKONG_U32_MAX) return nk_unexpected_dimensions_k;
    nk_size_t const slot_bytes = nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_(largest ? largest : 1);
    nk_size_t const pair_bytes = nk_shapes_head_bytes_metal_(0) + 8 * slot_bytes;
    workspace->device.fastest_bytes = nk_shapes_slots_metal_k * pair_bytes;
    workspace->device.smallest_bytes = nk_shapes_head_bytes_metal_(0) + slot_bytes,
    workspace->device.bytes_per_slot = pair_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_metal(nk_size_t row_points, nk_size_t column_points,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_unused_(stream);
    nk_size_t const largest = row_points > column_points ? row_points : column_points;
    nk_size_t const points = largest ? largest : 1;
    // The kernels address the 3 fixed-point matrices of a slot by 32-bit offsets
    if (points > NUMKONG_U32_MAX / 3 / points) return nk_unexpected_dimensions_k;
    nk_size_t const head_bytes = nk_shapes_head_bytes_metal_(8 * 3 * 2 * points);
    nk_size_t const slot_bytes = nk_gromovwassersteins_simdgroup_scratch_bytes_f16_metal_(points);
    nk_size_t const pair_bytes = head_bytes + 8 * slot_bytes;
    // 1,024 pairs at full speed, or as many as the budget holds, down to the 2 that fill 16 slots
    nk_size_t const least_pairs = nk_shapes_least_slots_metal_k / 8;
    nk_size_t pairs = nk_gromov_budget_metal_k / pair_bytes;
    pairs = pairs < least_pairs ? least_pairs : pairs;
    workspace->device.fastest_bytes = (pairs < nk_shapes_slots_metal_k ? pairs : nk_shapes_slots_metal_k) * pair_bytes;
    workspace->device.smallest_bytes = head_bytes + slot_bytes, workspace->device.bytes_per_slot = pair_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_metal(void const *const *a_packed, nk_size_t rows,
                                                                  void const *const *b_packed, nk_size_t columns,
                                                                  nk_size_t row_points, nk_size_t column_points,
                                                                  nk_f32_t *results, nk_size_t results_stride,
                                                                  nk_f32_t *rotations, void *workspace,
                                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!rows || !columns) return nk_success_k;
    nk_size_t const largest = nk_shapes_largest_points_metal_(a_packed, rows, b_packed, columns, row_points,
                                                              column_points);
    if (!largest) return nk_unexpected_dimensions_k;
    if (largest > NUMKONG_U32_MAX) return nk_unexpected_dimensions_k;
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_wassersteinprocrustes_packed_f16_metal_kernel_",
        NUMKONG_NULL, 0, NUMKONG_SIZE_MAX, a_packed, rows, b_packed, columns, results, results_stride, rotations,
        NUMKONG_F32_INF, workspace, workspace_bytes, nk_shapes_head_bytes_metal_(0),
        nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_(largest), stream);
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_metal(void const *const *a_packed, nk_size_t rows,
                                                               void const *const *b_packed, nk_size_t columns,
                                                               nk_size_t row_points, nk_size_t column_points,
                                                               nk_f32_t *results, nk_size_t results_stride,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!rows || !columns) return nk_success_k;
    nk_size_t const largest = nk_shapes_largest_points_metal_(a_packed, rows, b_packed, columns, row_points,
                                                              column_points);
    if (!largest) return nk_unexpected_dimensions_k;
    // The kernels address the 3 fixed-point matrices of a slot by 32-bit offsets
    if (largest > NUMKONG_U32_MAX / 3 / largest) return nk_unexpected_dimensions_k;
    return nk_shapes_launch_metal_(nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_,
                                   "nk_gromovwassersteins_flips_packed_f16_metal_kernel_",
                                   "nk_gromovwassersteins_packed_f16_metal_kernel_", 0, NUMKONG_SIZE_MAX, a_packed,
                                   rows, b_packed, columns, results, results_stride, rotations, NUMKONG_F32_INF,
                                   workspace, workspace_bytes, nk_shapes_head_bytes_metal_(8 * 3 * 2 * largest),
                                   nk_gromovwassersteins_simdgroup_scratch_bytes_f16_metal_(largest), stream);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_metal(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_unused_(stream);
    nk_size_t const points = row_points > column_points ? row_points : column_points;
    if ((nk_u64_t)points >> 32) return nk_unexpected_dimensions_k;
    nk_size_t const slot = nk_warpingprocrustes_slot_bytes_metal_(points);
    nk_size_t fastest_bytes;
    if (!nk_size_mul_checked_(slot, nk_warpingprocrustes_fast_slots_metal_k, &fastest_bytes))
        return nk_unexpected_dimensions_k;
    workspace->device.fastest_bytes = fastest_bytes, workspace->device.smallest_bytes = slot;
    workspace->device.bytes_per_slot = slot;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_metal(void const *const *a_packed, nk_size_t rows,
                                                              void const *const *b_packed, nk_size_t columns,
                                                              nk_size_t row_points, nk_size_t column_points,
                                                              nk_f32_t *results, nk_size_t results_stride,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!rows || !columns) return nk_success_k;
    nk_size_t const points = row_points > column_points ? row_points : column_points;
    if ((nk_u64_t)points >> 32) return nk_unexpected_dimensions_k;
    if (!nk_shapes_largest_points_metal_(a_packed, rows, b_packed, columns, row_points, column_points))
        return nk_unexpected_dimensions_k;
    if (((nk_size_t)results | results_stride | (nk_size_t)rotations) & (sizeof(nk_f32_t) - 1)) return nk_misaligned_k;
    if ((nk_size_t)workspace & (nk_default_alignment_k - 1)) return nk_misaligned_k;
    nk_size_t const slot = nk_warpingprocrustes_slot_bytes_metal_(points), slots = workspace_bytes / slot;
    if (!slots) return nk_unexpected_dimensions_k;
    nk_size_t row_bytes, results_bytes, pairs, rotations_bytes;
    if (!nk_size_mul_checked_(columns, sizeof(nk_f32_t), &row_bytes) ||
        !nk_size_span_checked_(rows, results_stride, row_bytes, &results_bytes) ||
        !nk_size_mul_checked_(rows, columns, &pairs) ||
        !nk_size_mul_checked_(pairs, 9 * sizeof(nk_f32_t), &rotations_bytes))
        return nk_unexpected_dimensions_k;
    nk_metal_call_t call;
    nk_status_t status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_shapes_arguments_metal_t arguments;
    memset(&arguments, 0, sizeof(arguments));
    arguments.rows = rows, arguments.columns = columns, arguments.results_stride = results_stride;
    arguments.rotations = rotations != NUMKONG_NULL, arguments.limit = NUMKONG_F32_INF;
    status = nk_shapes_resolve_packs_metal_(&call, a_packed, rows, NUMKONG_SIZE_MAX, &arguments);
    if (status == nk_success_k)
        status = nk_shapes_resolve_packs_metal_(&call, b_packed, columns, NUMKONG_SIZE_MAX, &arguments);
    if (status != nk_success_k) return nk_abort_metal_(&call, status);
    nk_size_t a_offset = 0, b_offset = 0, results_offset = 0, rotations_offset = 0, workspace_offset = 0;
    void *const a_buffer = nk_resolve_metal_(&call, a_packed, rows * sizeof(void const *), &a_offset);
    void *const b_buffer = nk_resolve_metal_(&call, b_packed, columns * sizeof(void const *), &b_offset);
    void *const results_buffer = nk_resolve_metal_(&call, results, results_bytes, &results_offset);
    void *const rotations_buffer = rotations ? nk_resolve_metal_(&call, rotations, rotations_bytes, &rotations_offset)
                                             : results_buffer;
    void *const workspace_buffer = nk_resolve_metal_(&call, workspace, workspace_bytes, &workspace_offset);
    if (!a_buffer || !b_buffer || !results_buffer || !rotations_buffer || !workspace_buffer)
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_shapes_source_metal_,
                                              "nk_warpingprocrustes_packed_f16_metal_kernel_",
                                              NUMKONG_METAL_LANGUAGE_4_0_);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
    nk_bind_metal_(call.encoder, a_buffer, a_offset, 0);
    nk_bind_metal_(call.encoder, b_buffer, b_offset, 1);
    nk_bind_metal_(call.encoder, results_buffer, results_offset, 2);
    nk_bind_metal_(call.encoder, rotations_buffer, rotations ? rotations_offset : results_offset, 3);
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 4);
    nk_bind_metal_(call.encoder, workspace_buffer, workspace_offset, 5);
    nk_warpingprocrustes_arguments_metal_t warpingprocrustes;
    warpingprocrustes.points = points, warpingprocrustes.slot_bytes = slot;
    nk_bind_bytes_metal_(call.encoder, &warpingprocrustes, sizeof(warpingprocrustes), 6);
    nk_size_t groups = slots < pairs ? slots : pairs;
    groups = groups < 65535 ? groups : 65535;
    nk_metal_size_t const grid = {groups, 1, 1}, team = {nk_shapes_lanes_metal_k, 1, 1};
    return nk_dispatch_metal_(&call, grid, team);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

#endif // NUMKONG_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_SHAPES_METAL_H
