/**
 *  @file src/parallel.h
 *  @author Ash Vardanian
 *  @date August 6, 2026
 *  @brief Tile-parallel execution for NumKong language bindings.
 *
 *  Compiled into the Python and Node extensions, never into the libraries.
 *  Each platform's own pool runs the tiles, so no binding ships a @c libomp.
 */
#ifndef NUMKONG_PARALLEL_H
#define NUMKONG_PARALLEL_H

#include "numkong/capabilities.h" // `nk_dots_pack_punned_t`, `nk_dots_packed_punned_t`, `nk_dots_symmetric_punned_t`

#ifdef __cplusplus
extern "C" {
#endif

/** Row-tile sizes: 2 kernel tile blocks per chunk, packed blocking 2×2 rows of 16. */
#define NUMKONG_PARALLEL_PACKED_TILE    64
#define NUMKONG_PARALLEL_SYMMETRIC_TILE 32

/**
 *  @brief Work for one tile. Must be reentrant and confine writes to its own tile.
 *  @param[in] tile_index Zero-based index below the @c tile_count passed to the scheduler.
 *  @param[in] worker_index Zero-based index of the worker running the tile, held by no other
 *      worker of the same call, so it can pick per-worker scratch. It is below @c tile_count and
 *      the @c threads passed to the scheduler, or @c nk_parallel_concurrency when that is 0.
 *  @param[in] context Caller-owned state, shared unsynchronized across all tiles.
 *  @return @c nk_success_k, or a failure that stops every worker from claiming more tiles.
 */
typedef nk_status_t (*nk_tile_body_t)(nk_size_t tile_index, nk_size_t worker_index, void *context);

/** Logical processors this process's affinity mask allows, or 1 when undetectable. */
nk_size_t nk_parallel_concurrency(void);

/**
 *  @brief Run @p tile_count independent tiles, at most @p threads of them at a time.
 *
 *  Tiles are claimed from a shared counter, giving the dynamic scheduling uneven workloads need.
 *  @p threads of 0 means every processor in this process's affinity mask, and 1 runs the tiles
 *  inline on the calling thread with no pool involved. Returns once every worker stopped, after
 *  the first failure or when no tile is left. Bodies that never touch Python objects let the
 *  caller release the GIL around the call.
 *
 *  @return @c nk_success_k, or the first failure any tile returned.
 */
nk_status_t nk_parallel_for_tiles(nk_size_t tile_count, nk_size_t threads, nk_tile_body_t body, void *context);

/** Where a batch verb runs: on a GPU stream, or on CPU threads when @c handle is null. */
typedef struct nk_stream_or_threads_t {
    nk_stream_t handle;
    nk_size_t threads;
} nk_stream_or_threads_t;

/** One pack of every column of B, named as the kernel names its arguments. */
typedef struct {
    nk_dots_pack_punned_t kernel;
    void const *b;
    nk_size_t columns;
    nk_size_t depth;
    nk_size_t b_stride;
    void *b_packed;
    nk_size_t threads;
} nk_dots_pack_task_t;

/** One C = A × Bᵀ against a packed B, for plain dtypes, named as the kernel names its arguments. */
typedef struct {
    nk_dots_packed_punned_t kernel;
    nk_byte_t const *a;
    void const *b_packed;
    nk_byte_t *c;
    nk_size_t rows;
    nk_size_t columns;
    nk_size_t depth;
    nk_size_t a_stride;
    nk_size_t c_stride;
    nk_size_t threads;
} nk_dots_packed_task_t;

/** One Gram matrix C = A × Aᵀ over rows [rows_begin, rows_end), for plain dtypes. */
typedef struct {
    nk_dots_symmetric_punned_t kernel;
    nk_byte_t const *vectors;
    nk_size_t vector_count;
    nk_size_t depth;
    nk_size_t vectors_stride;
    nk_byte_t *result;
    nk_size_t result_stride;
    nk_size_t rows_begin;
    nk_size_t rows_end;
    nk_size_t threads;
} nk_dots_symmetric_task_t;

/** Both gradients of C = A × Bᵀ: the first @c b_tiles tiles are 2D tiles of dB, each summing every
 *  row, and the rest narrow 64 rows of dC into the pack's dtype, as many at a time as the stack
 *  buffer holds, and multiply them by the transposed pack for dA, filling in around them. Rows too
 *  wide for the stack narrow one at a time into @c wide_rows, one row per worker. */
typedef struct {
    nk_dots_packed_punned_t a_kernel;
    nk_dots_packed_gradients_punned_t b_kernel;
    nk_dots_packed_gradients_workspace_punned_t b_workspace_kernel;
    nk_kernel_cast_punned_t cast_kernel;
    void const *b_transposed_packed;
    nk_byte_t const *a;
    nk_byte_t const *c_gradient;
    nk_byte_t *a_gradient;
    nk_byte_t *b_gradient;
    nk_byte_t *wide_rows;
    nk_byte_t *b_workspace;
    nk_size_t b_workspace_bytes;
    nk_dtype_t dtype;
    nk_size_t rows, columns, depth;
    nk_size_t a_stride, c_gradient_stride, a_gradient_stride, b_gradient_stride;
    nk_size_t b_tiles, b_column_tiles, b_tile_columns, b_tile_depth;
    nk_size_t threads;
} nk_dots_packed_gradients_task_t;

/** Runs @p task in tiles of @c NUMKONG_PARALLEL_PACKED_TILE columns of B. */
nk_status_t nk_parallel_dots_pack(nk_dots_pack_task_t const *task);

/** Runs @p task in tiles of @c NUMKONG_PARALLEL_PACKED_TILE rows of A. */
nk_status_t nk_parallel_dots_packed(nk_dots_packed_task_t const *task);

/** Runs @p task in tiles of @c NUMKONG_PARALLEL_SYMMETRIC_TILE rows. */
nk_status_t nk_parallel_dots_symmetric(nk_dots_symmetric_task_t const *task);

/** Picks the largest dB tiles that still give each thread one, as each sums every row, and reports
 *  what @c nk_parallel_dots_packed_gradients then takes: @p slots of the @p workspace, one for each
 *  worker that can run at once, and @p wide_bytes for @c wide_rows, or 0 if the stack suffices. */
nk_status_t nk_parallel_dots_packed_gradients_plan(nk_dots_packed_gradients_task_t *task, nk_workspace_t *workspace,
                                                   nk_size_t *slots, nk_size_t *wide_bytes);

/** Runs a planned @p task, whose @c b_workspace holds a slot of @c b_workspace_bytes per worker. */
nk_status_t nk_parallel_dots_packed_gradients(nk_dots_packed_gradients_task_t const *task);

#ifdef __cplusplus
}
#endif

#endif // NUMKONG_PARALLEL_H
