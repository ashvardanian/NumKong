/**
 *  @file include/numkong/shapes/metal.h
 *  @author Ash Vardanian
 *  @date October 24, 2026
 *  @brief Chamfer, Hausdorff, superposed RMSD and exact transport of F16 point clouds on the SIMT
 *      cores of every Apple GPU, launched from C.
 *
 *  @sa include/numkong/shapes.h
 *  @sa include/numkong/shapes/metal.metal, the kernels this embeds
 *  @sa include/numkong/shapes/cuda.cuh, the CUDA sibling
 *
 *  Every signature matches the @c cuda capability's for @c f16 points, with an
 *  @c id<MTLCommandQueue> as the stream; Apple GPUs have no @c f64 , so no @c f32 or @c f64 kind
 *  runs here. A verb reads the clouds and their largest points from both host blocks, binds each
 *  device block whole and enqueues, and the kernels find every pack through the head the device
 *  block opens with. A pack writes the head of its host block, copies it into the device block,
 *  packs every cloud of its range, one simdgroup each, and blits their poses back into the host
 *  block, which is unified memory as well.
 *
 *  The helpers twin the CUDA tier's, @c _metal_ in place of @c _cuda_ or @c _simt_ , step for
 *  step, but where the platforms differ:
 *  - The points, the device blocks, the distances, the rotations and the workspace are unified
 *    memory from @c nk_memory_allocate_unified_metal , and a launcher binds the buffer holding
 *    each, which stands for CUDA's reach query.
 *  - The head copy is a staged blit encoded into the pack's own command buffer, ahead of its
 *    dispatch, where CUDA queues it on the stream.
 *  - A compute encoder runs no memset, so a kernel clears the transport arrival counters, and an
 *    empty pack range still dispatches one threadgroup, as Metal takes no empty grid.
 *  - Superposed RMSD on Apple10 stages a 21 × 21 tile at the points of its first row frame, so a
 *    pair with a frame of other points scores NaN even when both of its frames match.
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
#include "numkong/shapes/serial.h" // `nk_shapes_packs_t`, `nk_shapes_pack_head_f16_serial_`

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
enum { nk_shapes_lanes_metal_k = 32, nk_shapes_threads_metal_k = 4 * nk_shapes_lanes_metal_k };

/** Pairs a sized workspace holds, as larger launches gain under 5% on an M5 Pro, and the bytes a
 *  Gromov-Wasserstein one spends past which it holds fewer, down to 16 simdgroup slots. */
enum { nk_shapes_slots_metal_k = 1024, nk_shapes_least_slots_metal_k = 16, nk_gromov_budget_metal_k = 256 << 20 };

/** The launch record of every shapes kernel, laid out as the kernels' record of the same name. */
typedef struct {
    nk_u64_t rows, columns, results_stride;
    nk_u32_t rotations;
    nk_f32_t limit;
    nk_u64_t pair_begin, pair_end, slot_bytes, head_bytes;
    nk_u64_t a_begin, b_begin;
    nk_u64_t row_points, column_points;
} nk_shapes_arguments_metal_t;

nk_static_assert_(sizeof(nk_shapes_arguments_metal_t) == 96, nk_shapes_arguments_metal_must_match_the_kernels);

/** The clouds of @p packs from @p begin on. */
NUMKONG_INLINE nk_shapes_packs_t nk_shapes_packs_from_metal_(nk_shapes_packs_t packs, nk_size_t begin) {
    packs.begin += begin;
    return packs;
}

/**
 *  @brief Binds the device block of @p packs to buffer slot @p slot of @p call , the rows' at 0 and
 *      the columns' at 1, and keeps its first cloud in @p arguments .
 *  @return @c nk_device_memory_mismatch_k for a block outside unified memory.
 */
NUMKONG_INLINE nk_status_t nk_shapes_bind_packs_metal_(nk_metal_call_t *call, nk_shapes_packs_t packs, nk_size_t slot,
                                                       nk_shapes_arguments_metal_t *arguments) {
    nk_size_t offset = 0;
    void *const buffer = nk_resolve_metal_(call, packs.device, sizeof(nk_u64_t), &offset);
    if (!buffer) return nk_device_memory_mismatch_k;
    if (slot) arguments->b_begin = packs.begin;
    else arguments->a_begin = packs.begin;
    nk_bind_metal_(call->encoder, buffer, offset, slot);
    return nk_success_k;
}

/** The larger of both sides' largest clouds, as their host blocks hold them, or 1 when both hold
 *  none, so slots keep bytes. */
NUMKONG_INLINE nk_size_t nk_shapes_largest_points_metal_(nk_size_t row_points, nk_size_t column_points) {
    nk_size_t const largest = row_points > column_points ? row_points : column_points;
    return largest ? largest : 1;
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

/**
 *  @brief Validates the contract and encodes @p kernel over every pair of @p rows row packs and
 *      @p columns column packs, in @p groups threadgroups outside the transport kinds.
 *
 *  A transport kind's simdgroups pull a pair's flips, then its starts, in launches of one pair on
 *  as few as one slot, plus a pair for every further head and 8 slots the workspace holds, each
 *  after a reset of its arrival counters.
 *
 *  @param[in] starts_kernel The kernel run over a launch's starts after its flips, or null.
 *  @param[in] head_bytes The workspace of one pair's head, or 0 outside the transport kinds.
 *  @param[in] slot_bytes The workspace of one simdgroup, or 0 outside the transport kinds.
 */
NUMKONG_INLINE nk_status_t nk_shapes_launch_metal_(
    char const *source, nk_size_t language_version, char const *kernel, char const *starts_kernel, nk_size_t groups,
    nk_shapes_packs_t a_packed, nk_shapes_packs_t b_packed, nk_size_t rows, nk_size_t columns, nk_f32_t *results,
    nk_size_t results_stride, nk_f32_t *rotations, nk_size_t row_points, nk_size_t column_points, nk_f32_t limit,
    void *workspace, nk_size_t workspace_bytes, nk_size_t head_bytes, nk_size_t slot_bytes, nk_stream_t stream) {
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
    memset(&arguments, 0, sizeof(arguments));
    arguments.rows = rows, arguments.columns = columns, arguments.results_stride = results_stride;
    arguments.rotations = rotations != NUMKONG_NULL;
    arguments.row_points = row_points, arguments.column_points = column_points;
    arguments.limit = limit, arguments.slot_bytes = slot_bytes, arguments.head_bytes = head_bytes;
    status = nk_shapes_bind_packs_metal_(&call, a_packed, 0, &arguments);
    if (status == nk_success_k) status = nk_shapes_bind_packs_metal_(&call, b_packed, 1, &arguments);
    if (status != nk_success_k) return nk_abort_metal_(&call, status);
    nk_size_t results_offset = 0, rotations_offset = 0, workspace_offset = 0;
    void *const results_buffer = nk_resolve_metal_(&call, results, results_bytes, &results_offset);
    void *const rotations_buffer = rotations ? nk_resolve_metal_(&call, rotations, rotations_bytes, &rotations_offset)
                                             : results_buffer;
    void *const workspace_buffer = slot_bytes ? nk_resolve_metal_(&call, workspace, workspace_bytes, &workspace_offset)
                                              : results_buffer;
    if (!results_buffer || !rotations_buffer || !workspace_buffer)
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
    nk_size_t const resident = nk_resident_groups_metal_(call.context, pipeline, team_threads);
    nk_size_t const starts_resident = nk_resident_groups_metal_(call.context, starts_pipeline, team_threads);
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
            launch_groups = nk_min_of_two(resident, nk_size_divide_round_up_(items, team_simdgroups));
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
        nk_metal_size_t const starts_grid = {
            nk_min_of_two(starts_resident, nk_size_divide_round_up_(starts, team_simdgroups)), 1, 1};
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

/** Encodes Warping-Procrustes over every pair of @p rows row chains and @p columns column chains of
 *  up to @p points points, one simdgroup per pair in as many slots as the workspace holds. */
NUMKONG_INLINE nk_status_t nk_warpingprocrustes_launch_metal_(
    nk_size_t points, nk_shapes_packs_t a_packed, nk_shapes_packs_t b_packed, nk_size_t rows, nk_size_t columns,
    nk_f32_t *results, nk_size_t results_stride, nk_f32_t *rotations, nk_size_t row_points, nk_size_t column_points,
    void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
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
    arguments.rotations = rotations != NUMKONG_NULL;
    arguments.row_points = row_points, arguments.column_points = column_points;
    arguments.limit = NUMKONG_F32_INF;
    status = nk_shapes_bind_packs_metal_(&call, a_packed, 0, &arguments);
    if (status == nk_success_k) status = nk_shapes_bind_packs_metal_(&call, b_packed, 1, &arguments);
    if (status != nk_success_k) return nk_abort_metal_(&call, status);
    nk_size_t results_offset = 0, rotations_offset = 0, workspace_offset = 0;
    void *const results_buffer = nk_resolve_metal_(&call, results, results_bytes, &results_offset);
    void *const rotations_buffer = rotations ? nk_resolve_metal_(&call, rotations, rotations_bytes, &rotations_offset)
                                             : results_buffer;
    void *const workspace_buffer = nk_resolve_metal_(&call, workspace, workspace_bytes, &workspace_offset);
    if (!results_buffer || !rotations_buffer || !workspace_buffer)
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_shapes_source_metal_,
                                              "nk_warpingprocrustes_packed_f16_metal_kernel_",
                                              NUMKONG_METAL_LANGUAGE_4_0_);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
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

/** The launch record of a batch pack, laid out as the kernel's record of the same name. */
typedef struct {
    nk_u64_t clouds, clouds_begin, clouds_end, first_point;
    nk_u32_t normalized, alignment;
} nk_shapes_pack_arguments_metal_t;

/** Sizes both blocks of the @c f16 clouds @p offsets bounds, checks that the device reaches the
 *  range's points and both whole blocks, and only then writes the head of @p packed_host . Then it
 *  encodes that head into @p packed_device in one copy and @p kernel over clouds @p clouds_begin
 *  up to @p clouds_end on one simdgroup each, given just the range's points and its first point,
 *  so ranges packed in any order on one stream land where the head says, and commits a blit of the
 *  range's poses of @p pose_bytes each back into the host block behind it. */
NUMKONG_INLINE nk_status_t nk_shapes_pack_launch_metal_(char const *kernel, void const *points, nk_size_t point_bytes,
                                                        nk_size_t pose_bytes, nk_u32_t const *offsets, nk_size_t clouds,
                                                        void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end, int normalized, nk_stream_t stream) {
    nk_size_t host_bytes = 0, device_bytes = 0, head_begin = 0, head_end = clouds;
    nk_status_t status = nk_shapes_pack_sizes_f16_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    if (clouds_end > clouds) clouds_end = clouds;
    if (clouds_begin > clouds_end) clouds_begin = clouds_end;
    nk_size_t const head_bytes = nk_shapes_head_bytes_serial_(clouds);
    nk_size_t const first_point = offsets[clouds_begin];
    void const *range_points = (nk_byte_t const *)points + first_point * 3 * point_bytes;
    nk_size_t const range_bytes = (nk_size_t)(offsets[clouds_end] - first_point) * 3 * point_bytes;
    nk_metal_call_t call;
    status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t points_offset = 0, packed_offset = 0, host_offset = 0;
    void *const packed_buffer = nk_resolve_metal_(&call, packed_device, device_bytes, &packed_offset);
    void *const host_buffer = nk_resolve_metal_(&call, packed_host, host_bytes, &host_offset);
    void *const points_buffer = range_bytes ? nk_resolve_metal_(&call, range_points, range_bytes, &points_offset)
                                            : packed_buffer;
    if (!packed_buffer || !host_buffer || !points_buffer) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    status = nk_shapes_pack_head_f16_serial_(offsets, clouds, packed_host, &head_begin, &head_end);
    if (status != nk_success_k) return nk_abort_metal_(&call, status);
    nk_byte_t *const host_poses = nk_shapes_head_poses_serial_(nk_shapes_host_head_serial_(packed_host), clouds);
    status = nk_write_metal_(&call, packed_device, nk_shapes_host_head_serial_(packed_host), head_bytes);
    if (status != nk_success_k) return nk_abort_metal_(&call, status);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_shapes_source_metal_, kernel,
                                              NUMKONG_METAL_LANGUAGE_4_0_);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
    nk_shapes_pack_arguments_metal_t arguments;
    arguments.clouds = clouds, arguments.clouds_begin = clouds_begin, arguments.clouds_end = clouds_end;
    arguments.first_point = first_point, arguments.normalized = (nk_u32_t)normalized;
    arguments.alignment = nk_default_alignment_k;
    nk_bind_metal_(call.encoder, points_buffer, range_bytes ? points_offset : packed_offset, 0);
    nk_bind_metal_(call.encoder, packed_buffer, packed_offset, 1);
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 2);
    // An empty range still runs one threadgroup, as Metal takes no empty grid
    nk_size_t const groups = clouds_end > clouds_begin ? clouds_end - clouds_begin : 1;
    nk_size_t const width = groups < 65535 ? groups : 65535;
    nk_metal_size_t const grid = {width, nk_size_divide_round_up_(groups, width), 1};
    nk_metal_size_t const team = {nk_shapes_lanes_metal_k, 1, 1};
    status = nk_dispatch_metal_(&call, grid, team);
    if (status != nk_success_k) return status;
    nk_size_t const poses_begin = clouds_begin * pose_bytes;
    return nk_memory_copy_metal_(host_poses + poses_begin,
                                 nk_shapes_head_poses_serial_(packed_device, clouds) + poses_begin,
                                 (clouds_end - clouds_begin) * pose_bytes, stream);
}

#if NUMKONG_TARGET_METAL
#if NUMKONG_FAMILY_SHAPES

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_metal(nk_u32_t const *offsets, nk_size_t clouds,
                                                      nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_status_t const status = nk_shapes_pack_sizes_f16_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f16_metal(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                 void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                 nk_size_t clouds_end, nk_stream_t stream) {
    return nk_shapes_pack_launch_metal_("nk_shapes_pack_f16_metal_kernel_", points, sizeof(nk_f16_t),
                                        sizeof(nk_shapes_packed_header_f32_t), offsets, clouds, packed_host,
                                        packed_device, clouds_begin, clouds_end, 0, stream);
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_metal(nk_f16_t const *points, nk_u32_t const *offsets,
                                                            nk_size_t clouds, void *packed_host, void *packed_device,
                                                            nk_size_t clouds_begin, nk_size_t clouds_end,
                                                            nk_stream_t stream) {
    return nk_shapes_pack_launch_metal_("nk_shapes_pack_f16_metal_kernel_", points, sizeof(nk_f16_t),
                                        sizeof(nk_shapes_packed_header_f32_t), offsets, clouds, packed_host,
                                        packed_device, clouds_begin, clouds_end, 1, stream);
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_metal(nk_size_t row_points, nk_size_t column_points,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_metal(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                     nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                     nk_stream_t stream) {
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
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_size_t const pairs = (rows_end - rows_begin) * columns;
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_chamfers_packed_f16_metal_kernel_", NUMKONG_NULL,
        nk_size_divide_round_up_(pairs, 4), nk_shapes_packs_from_metal_(a_packed, rows_begin), b_packed,
        rows_end - rows_begin, columns, (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride),
        results_stride, rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL, row_points, column_points,
        *limit, NUMKONG_NULL, 0, 0, 0, stream);
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_metal(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                       nk_stream_t stream) {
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
    nk_size_t const pairs = (rows_end - rows_begin) * columns;
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_hausdorffs_packed_f16_metal_kernel_", NUMKONG_NULL,
        nk_size_divide_round_up_(pairs, 4), nk_shapes_packs_from_metal_(a_packed, rows_begin), b_packed,
        rows_end - rows_begin, columns, (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride),
        results_stride, rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL, row_points, column_points,
        *limit, NUMKONG_NULL, 0, 0, 0, stream);
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_metal(void const *a_host, void const *a_device, void const *b_host,
                                                  void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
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
    nk_size_t const pairs = (rows_end - rows_begin) * columns;
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_rmsds_packed_f16_metal_kernel_", NUMKONG_NULL,
        nk_size_divide_round_up_(pairs, 4), nk_shapes_packs_from_metal_(a_packed, rows_begin), b_packed,
        rows_end - rows_begin, columns, (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride),
        results_stride, NUMKONG_NULL, row_points, column_points, NUMKONG_F32_INF, NUMKONG_NULL, 0, 0, 0, stream);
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

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_metal(void const *a_host, void const *a_device,
                                                                  void const *b_host, void const *b_device,
                                                                  nk_f32_t *results, nk_size_t results_stride,
                                                                  nk_size_t rows_begin, nk_size_t rows_end,
                                                                  nk_f32_t *rotations, void *workspace,
                                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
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
    nk_size_t const largest = nk_shapes_largest_points_metal_(row_points, column_points);
    if (largest > NUMKONG_U32_MAX) return nk_unexpected_dimensions_k;
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_wassersteinprocrustes_packed_f16_metal_kernel_",
        NUMKONG_NULL, 0, nk_shapes_packs_from_metal_(a_packed, rows_begin), b_packed, rows_end - rows_begin, columns,
        (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride), results_stride,
        rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL, row_points, column_points, NUMKONG_F32_INF,
        workspace, workspace_bytes, nk_shapes_head_bytes_metal_(0),
        nk_wassersteinprocrustes_simdgroup_scratch_bytes_f16_metal_(largest), stream);
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_metal(void const *a_host, void const *a_device,
                                                               void const *b_host, void const *b_device,
                                                               nk_f32_t *results, nk_size_t results_stride,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream) {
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
    nk_size_t const largest = nk_shapes_largest_points_metal_(row_points, column_points);
    // The kernels address the 3 fixed-point matrices of a slot by 32-bit offsets
    if (largest > NUMKONG_U32_MAX / 3 / largest) return nk_unexpected_dimensions_k;
    return nk_shapes_launch_metal_(
        nk_shapes_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, "nk_gromovwassersteins_flips_packed_f16_metal_kernel_",
        "nk_gromovwassersteins_packed_f16_metal_kernel_", 0, nk_shapes_packs_from_metal_(a_packed, rows_begin),
        b_packed, rows_end - rows_begin, columns, (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride),
        results_stride, rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL, row_points, column_points,
        NUMKONG_F32_INF, workspace, workspace_bytes, nk_shapes_head_bytes_metal_(8 * 3 * 2 * largest),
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

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_metal(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f32_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream) {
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
    nk_size_t const points = row_points > column_points ? row_points : column_points;
    if ((nk_u64_t)points >> 32) return nk_unexpected_dimensions_k;
    return nk_warpingprocrustes_launch_metal_(
        points, nk_shapes_packs_from_metal_(a_packed, rows_begin), b_packed, rows_end - rows_begin, columns,
        (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride), results_stride,
        rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL, row_points, column_points, workspace,
        workspace_bytes, stream);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

#endif // NUMKONG_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_SHAPES_METAL_H
