/**
 *  @file src/parallel.c
 *  @author Ash Vardanian
 *  @date August 6, 2026
 *  @brief Tile-parallel execution for NumKong language bindings.
 *
 *  One shared tile counter drives every backend, so dynamic scheduling and the thread-count cap
 *  behave identically no matter which pool runs the tiles.
 */

/** Opens @c sched_getaffinity and @c CPU_COUNT, which glibc and musl hide outside GNU sources. */
#define _GNU_SOURCE

#include <string.h> // `memset`

#include "parallel.h" // `nk_status_t`, `nk_dots_pack_task_t`

#if NUMKONG_OS_APPLE_
#include <dispatch/dispatch.h> // `dispatch_apply_f`, part of libSystem
#include <unistd.h>            // `sysconf`
#elif NUMKONG_OS_WINDOWS_
#include <windows.h> // `CreateThreadpoolWork`, part of kernel32
#else
#include <sched.h>  // `CPU_COUNT_S`
#include <unistd.h> // `syscall`, `sysconf`
#if NUMKONG_OS_LINUX_
#include <sys/syscall.h> // `SYS_sched_getaffinity`
#endif
#if defined(_OPENMP)
#include <omp.h> // `omp_get_thread_num`
#else
#include <pthread.h> // `pthread_create`, `pthread_join`
#include <stdlib.h>  // `malloc`, `free`
#endif
#endif

/** OpenMP schedules tiles itself, so the counter below is for the other pools. */
#if !NUMKONG_OS_APPLE_ && !NUMKONG_OS_WINDOWS_ && defined(_OPENMP)
#define NUMKONG_PARALLEL_VIA_OPENMP 1
#else
#define NUMKONG_PARALLEL_VIA_OPENMP 0
#endif

#if !NUMKONG_PARALLEL_VIA_OPENMP

#pragma region Tile Queue

/** Tiles remaining, the body that consumes them, the next worker index, and the first failure. */
typedef struct nk_tile_queue_t {
    nk_tile_body_t body;
    void *context;
    nk_size_t tile_count;
#if defined(_MSC_VER)
    volatile long long next_tile;
    volatile long long next_worker;
    volatile long failure;
#else
    nk_size_t next_tile;
    nk_size_t next_worker;
    nk_status_t failure;
#endif
} nk_tile_queue_t;

/** Claim a worker index, then claim and run tiles until the queue is empty or some tile failed,
 *  keeping the first failure. Safe to call from every worker at once, once per worker. */
static void nk_tile_queue_drain_(nk_tile_queue_t *queue) {
#if defined(_MSC_VER)
    nk_size_t const worker_index = (nk_size_t)_InterlockedExchangeAdd64(&queue->next_worker, 1);
#else
    nk_size_t const worker_index = __atomic_fetch_add(&queue->next_worker, 1, __ATOMIC_RELAXED);
#endif
    for (;;) {
#if defined(_MSC_VER)
        if (queue->failure != nk_success_k) return;
        nk_size_t const tile_index = (nk_size_t)_InterlockedExchangeAdd64(&queue->next_tile, 1);
#else
        if (__atomic_load_n(&queue->failure, __ATOMIC_RELAXED) != nk_success_k) return;
        nk_size_t const tile_index = __atomic_fetch_add(&queue->next_tile, 1, __ATOMIC_RELAXED);
#endif
        if (tile_index >= queue->tile_count) return;
        nk_status_t const status = queue->body(tile_index, worker_index, queue->context);
        if (status == nk_success_k) continue;
#if defined(_MSC_VER)
        _InterlockedCompareExchange(&queue->failure, (long)status, (long)nk_success_k);
#else
        nk_status_t expected = nk_success_k;
        __atomic_compare_exchange_n(&queue->failure, &expected, status, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
#endif
        return;
    }
}

#pragma endregion Tile Queue

#endif // !NUMKONG_PARALLEL_VIA_OPENMP

#pragma region Platform Pools

#if NUMKONG_OS_APPLE_

/** The queue hands out worker indices as on the other pools, so libdispatch's own goes unused. */
static void nk_tile_worker_dispatch_(void *context, size_t worker_index) {
    nk_unused_(worker_index);
    nk_tile_queue_drain_((nk_tile_queue_t *)context);
}

#elif NUMKONG_OS_WINDOWS_

static void CALLBACK nk_tile_worker_threadpool_(PTP_CALLBACK_INSTANCE instance, PVOID context, PTP_WORK work) {
    (void)instance;
    (void)work;
    nk_tile_queue_drain_((nk_tile_queue_t *)context);
}

#elif !NUMKONG_PARALLEL_VIA_OPENMP

static void *nk_tile_worker_posix_(void *queue) {
    nk_tile_queue_drain_((nk_tile_queue_t *)queue);
    return NULL;
}

#endif

nk_size_t nk_parallel_concurrency(void) {
#if NUMKONG_OS_WINDOWS_
    DWORD const count = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return count ? (nk_size_t)count : 1;
#elif NUMKONG_OS_LINUX_
    // A `taskset` or cgroup mask narrows the processors this process may run on below those online.
    // The raw call returns the kernel cpumask's size, past a `cpu_set_t`'s 1,024 ids, and its bits.
    unsigned long allowed[8192 / (8 * sizeof(unsigned long))];
    long const copied = syscall(SYS_sched_getaffinity, 0, sizeof(allowed), allowed);
    if (copied > 0) return (nk_size_t)CPU_COUNT_S((size_t)copied, (cpu_set_t *)allowed);
    long const count = sysconf(_SC_NPROCESSORS_ONLN);
    return count > 0 ? (nk_size_t)count : 1;
#elif defined(_SC_NPROCESSORS_ONLN)
    long const count = sysconf(_SC_NPROCESSORS_ONLN);
    return count > 0 ? (nk_size_t)count : 1;
#else
    return 1;
#endif
}

nk_status_t nk_parallel_for_tiles(nk_size_t tile_count, nk_size_t threads, nk_tile_body_t body, void *context) {
    if (!tile_count) return nk_success_k;
    if (threads == 0) threads = nk_parallel_concurrency();
    if (threads > tile_count) threads = tile_count;

    // A single worker needs no pool, no atomics, and no launch latency.
    if (threads <= 1) {
        for (nk_size_t tile_index = 0; tile_index < tile_count; ++tile_index) {
            nk_status_t const status = body(tile_index, 0, context);
            if (status != nk_success_k) return status;
        }
        return nk_success_k;
    }

#if NUMKONG_PARALLEL_VIA_OPENMP
    // OpenMP's own dynamic queue beats draining a shared counter.
    nk_status_t failure = nk_success_k;
    long long const tile_limit = (long long)tile_count;
#pragma omp parallel for schedule(dynamic, 1) num_threads((int)threads)
    for (long long tile_index = 0; tile_index < tile_limit; ++tile_index) {
        if (__atomic_load_n(&failure, __ATOMIC_RELAXED) != nk_success_k) continue;
        nk_status_t const status = body((nk_size_t)tile_index, (nk_size_t)omp_get_thread_num(), context);
        nk_status_t expected = nk_success_k;
        if (status != nk_success_k)
            __atomic_compare_exchange_n(&failure, &expected, status, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    }
    return failure;
#else
    nk_tile_queue_t queue;
    queue.body = body;
    queue.context = context;
    queue.tile_count = tile_count;
    queue.next_tile = 0;
    queue.next_worker = 0;
    queue.failure = nk_success_k;

#if NUMKONG_OS_APPLE_
    dispatch_apply_f((size_t)threads, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &queue,
                     nk_tile_worker_dispatch_);
#elif NUMKONG_OS_WINDOWS_
    PTP_WORK work = CreateThreadpoolWork(nk_tile_worker_threadpool_, &queue, NULL);
    if (work) {
        // The calling thread takes a share too, so only the extra workers are submitted.
        for (nk_size_t worker = 1; worker < threads; ++worker) SubmitThreadpoolWork(work);
        nk_tile_queue_drain_(&queue);
        WaitForThreadpoolWorkCallbacks(work, FALSE);
        CloseThreadpoolWork(work);
    }
    else nk_tile_queue_drain_(&queue); // Out of pool resources — the caller still needs the result
#else
    // The calling thread takes a share too, so only the extra workers get threads of their own.
    // Any that fail to start, or all when the handles get no memory, leave their tiles to the rest.
    pthread_t *workers = (pthread_t *)malloc((threads - 1) * sizeof(pthread_t));
    nk_size_t started = 0;
    if (workers)
        while (started + 1 < threads && pthread_create(&workers[started], NULL, nk_tile_worker_posix_, &queue) == 0)
            ++started;
    nk_tile_queue_drain_(&queue);
    for (nk_size_t worker = 0; worker != started; ++worker) pthread_join(workers[worker], NULL);
    free(workers);
#endif
    return (nk_status_t)queue.failure;
#endif // NUMKONG_PARALLEL_VIA_OPENMP
}

#pragma endregion Platform Pools

#pragma region Dots Tiles

static nk_status_t nk_dots_pack_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    nk_unused_(worker_index);
    nk_dots_pack_task_t const *task = (nk_dots_pack_task_t const *)context;
    nk_size_t const columns_begin = tile_index * NUMKONG_PARALLEL_PACKED_TILE;
    nk_size_t const columns_end = nk_min_of_two(columns_begin + NUMKONG_PARALLEL_PACKED_TILE, task->columns);
    return task->kernel(task->b, task->columns, task->depth, task->b_stride, task->b_packed, columns_begin, columns_end,
                        NUMKONG_NULL);
}

nk_status_t nk_parallel_dots_pack(nk_dots_pack_task_t const *task) {
    // The tile starting at column 0 writes the header, so an empty B still gets that one tile.
    nk_size_t const tile_count = nk_size_divide_round_up_(task->columns, NUMKONG_PARALLEL_PACKED_TILE);
    return nk_parallel_for_tiles(tile_count ? tile_count : 1, task->threads, nk_dots_pack_tile_, (void *)task);
}

static nk_status_t nk_dots_packed_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    nk_unused_(worker_index);
    nk_dots_packed_task_t const *task = (nk_dots_packed_task_t const *)context;
    nk_size_t const first_row = tile_index * NUMKONG_PARALLEL_PACKED_TILE;
    nk_size_t const rows = nk_min_of_two((nk_size_t)NUMKONG_PARALLEL_PACKED_TILE, task->rows - first_row);
    return task->kernel(task->a + first_row * task->a_stride, task->b_packed, task->c + first_row * task->c_stride,
                        rows, task->columns, task->depth, task->a_stride, task->c_stride, NUMKONG_NULL, 0,
                        NUMKONG_NULL);
}

nk_status_t nk_parallel_dots_packed(nk_dots_packed_task_t const *task) {
    return nk_parallel_for_tiles(nk_size_divide_round_up_(task->rows, NUMKONG_PARALLEL_PACKED_TILE), task->threads,
                                 nk_dots_packed_tile_, (void *)task);
}

static nk_status_t nk_dots_symmetric_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    nk_unused_(worker_index);
    nk_dots_symmetric_task_t const *task = (nk_dots_symmetric_task_t const *)context;
    nk_size_t const tile_begin = task->rows_begin + tile_index * NUMKONG_PARALLEL_SYMMETRIC_TILE;
    nk_size_t const tile_end = nk_min_of_two(tile_begin + NUMKONG_PARALLEL_SYMMETRIC_TILE, task->rows_end);
    return task->kernel(task->vectors, task->vector_count, task->depth, task->vectors_stride, task->result,
                        task->result_stride, tile_begin, tile_end, NUMKONG_NULL, 0, NUMKONG_NULL);
}

nk_status_t nk_parallel_dots_symmetric(nk_dots_symmetric_task_t const *task) {
    nk_size_t const rows = task->rows_end - task->rows_begin;
    return nk_parallel_for_tiles(nk_size_divide_round_up_(rows, NUMKONG_PARALLEL_SYMMETRIC_TILE), task->threads,
                                 nk_dots_symmetric_tile_, (void *)task);
}

/** dB tile shapes as columns by depth, largest first: multiples of the micro-kernels' 8 and 12
 *  columns and 12 and 32 depth values, then whole 96-deep NEON blocks. */
static nk_size_t const nk_dots_packed_gradients_b_shapes_[4][2] = {{96, 256}, {96, 96}, {48, 96}, {24, 96}};

/** Bytes of narrowed dC a dA tile keeps on its worker's stack, within macOS's 512 KiB stacks. */
enum { nk_dots_packed_gradients_narrowed_bytes_k = 256 * 1024 };

static nk_status_t nk_dots_packed_gradients_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    nk_dots_packed_gradients_task_t const *task = (nk_dots_packed_gradients_task_t const *)context;
    nk_size_t const value_bytes = nk_dtype_bits(task->dtype) / NUMKONG_BITS_PER_BYTE;
    if (tile_index >= task->b_tiles) {
        nk_size_t const a_tile = tile_index - task->b_tiles;
        nk_size_t const tile_begin = a_tile * NUMKONG_PARALLEL_PACKED_TILE;
        nk_size_t const tile_end = nk_min_of_two(tile_begin + NUMKONG_PARALLEL_PACKED_TILE, task->rows);
        if (!task->depth) return nk_success_k;
        // A product over no columns is zero
        if (!task->columns) {
            for (nk_size_t row = tile_begin; row < tile_end; ++row)
                memset(task->a_gradient + row * task->a_gradient_stride, 0, task->depth * sizeof(nk_f32_t));
            return nk_success_k;
        }
        nk_byte_t stack_rows[nk_dots_packed_gradients_narrowed_bytes_k];
        nk_size_t const narrowed_stride = task->columns * value_bytes;
        nk_size_t const fitting_rows = nk_dots_packed_gradients_narrowed_bytes_k / narrowed_stride;
        nk_byte_t *narrowed = task->wide_rows ? task->wide_rows + worker_index * narrowed_stride : stack_rows;
        // Whole groups of 4 rows feed the 4-row micro-kernels
        nk_size_t const step = task->wide_rows ? 1
                                               : nk_min_of_two(NUMKONG_PARALLEL_PACKED_TILE,
                                                               fitting_rows < 4 ? fitting_rows : fitting_rows / 4 * 4);
        nk_status_t status = nk_success_k;
        for (nk_size_t begin = tile_begin; begin < tile_end && status == nk_success_k; begin += step) {
            nk_size_t const count = nk_min_of_two(step, tile_end - begin);
            for (nk_size_t row = 0; row < count && status == nk_success_k; ++row)
                status = task->cast_kernel(task->c_gradient + (begin + row) * task->c_gradient_stride, nk_f32_k,
                                           narrowed + row * narrowed_stride, task->dtype, task->columns, NUMKONG_NULL);
            if (status == nk_success_k)
                status = task->a_kernel(narrowed, task->b_transposed_packed,
                                        task->a_gradient + begin * task->a_gradient_stride, count, task->depth,
                                        task->columns, narrowed_stride, task->a_gradient_stride, NUMKONG_NULL, 0,
                                        NUMKONG_NULL);
        }
        return status;
    }
    nk_size_t const column_begin = (tile_index % task->b_column_tiles) * task->b_tile_columns;
    nk_size_t const depth_begin = (tile_index / task->b_column_tiles) * task->b_tile_depth;
    return task->b_kernel(
        (nk_f32_t const *)(task->c_gradient + column_begin * sizeof(nk_f32_t)), task->a + depth_begin * value_bytes,
        (nk_f32_t *)(task->b_gradient + column_begin * task->b_gradient_stride + depth_begin * sizeof(nk_f32_t)),
        task->rows, nk_min_of_two(task->b_tile_columns, task->columns - column_begin),
        nk_min_of_two(task->b_tile_depth, task->depth - depth_begin), task->c_gradient_stride, task->a_stride,
        task->b_gradient_stride,
        task->b_workspace_bytes ? task->b_workspace + worker_index * task->b_workspace_bytes : NUMKONG_NULL,
        task->b_workspace_bytes, NUMKONG_NULL);
}

nk_status_t nk_parallel_dots_packed_gradients_plan(nk_dots_packed_gradients_task_t *task, nk_workspace_t *workspace,
                                                   nk_size_t *slots, nk_size_t *wide_bytes) {
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_size_t const shapes = sizeof(nk_dots_packed_gradients_b_shapes_) / sizeof(nk_dots_packed_gradients_b_shapes_[0]);
    for (nk_size_t shape = 0; shape != shapes; ++shape) {
        task->b_tile_columns = nk_dots_packed_gradients_b_shapes_[shape][0];
        task->b_tile_depth = nk_dots_packed_gradients_b_shapes_[shape][1];
        task->b_column_tiles = nk_size_divide_round_up_(task->columns, task->b_tile_columns);
        task->b_tiles = task->b_column_tiles * nk_size_divide_round_up_(task->depth, task->b_tile_depth);
        if (task->b_tiles >= task->threads) break;
    }
    *slots = nk_min_of_two(task->threads,
                           task->b_tiles + nk_size_divide_round_up_(task->rows, NUMKONG_PARALLEL_PACKED_TILE));
    nk_size_t const narrowed_stride = task->columns * nk_dtype_bits(task->dtype) / NUMKONG_BITS_PER_BYTE;
    int const is_wide = task->rows && narrowed_stride > nk_dots_packed_gradients_narrowed_bytes_k;
    if (!nk_size_mul_checked_(*slots, is_wide ? narrowed_stride : 0, wide_bytes)) return nk_bad_alloc_k;
    nk_status_t const status = task->b_workspace_kernel(task->rows, nk_min_of_two(task->b_tile_columns, task->columns),
                                                        nk_min_of_two(task->b_tile_depth, task->depth), workspace,
                                                        NUMKONG_NULL);
    // Edge tiles share the slot size, which only the largest tile's fastest size fits for all
    workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;
    return status;
}

nk_status_t nk_parallel_dots_packed_gradients(nk_dots_packed_gradients_task_t const *task) {
    nk_size_t const a_tiles = nk_size_divide_round_up_(task->rows, NUMKONG_PARALLEL_PACKED_TILE);
    return nk_parallel_for_tiles(task->b_tiles + a_tiles, task->threads, nk_dots_packed_gradients_tile_, (void *)task);
}

#pragma endregion Dots Tiles
