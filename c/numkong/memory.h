/**
 *  @file c/numkong/memory.h
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief Where the blocks of the verbs come from and how bytes move between the host and a device.
 *
 *  - @c nk_allocator_init_unified_best - an allocator of blocks the host and a device share.
 *  - @c nk_allocator_init_device_best - an allocator of blocks only the device reads and writes.
 *  - @c nk_allocator_init_pinned_best - an allocator of host pages the device reads over the bus.
 *  - @c nk_memory_copy_best - a copy queued on a stream, between any two of those blocks.
 *
 *  On the CPU every allocator hands out the heap and a copy is a plain one, so code written for a
 *  GPU runs unchanged on a CPU mask with a null stream.
 *
 *  On Metal a block is known only to the library whose allocator made it, so a buffer read by
 *  NumKong verbs comes from a NumKong allocator.
 */
#ifndef NUMKONG_MEMORY_H
#define NUMKONG_MEMORY_H

#include <stdlib.h> // `malloc`, `free`

#include "numkong/capabilities.h" // `nk_capability_t`, `nk_status_t`

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Memory Management

/**
 *  @brief Initializes an allocator whose blocks both the host and the device of @p capabilities
 *      address: the host heap on the CPU, managed memory on CUDA and ROCm, shared buffers on Metal.
 *
 *  Each call allocates on the device of the stream it is given, so one allocator serves every
 *  device of its vendor.
 *
 *  On CUDA and ROCm a free that names a stream of the block's device covers only the work queued
 *  there, so join every other stream using the block first, while a null stream, or one elsewhere
 *  after its own work, waits for everything the block's device runs. Device blocks, and unified
 *  ones of CUDA's managed pools, go behind a stream of their own device without waiting. Pinned
 *  blocks and other unified ones wait for at least the stream they name, and the driver may make
 *  them wait for the whole device, as CUDA's does.
 *
 *  While a graph is captured, a device may refuse to wait, which keeps a block that goes behind a
 *  stream but was freed without one of its device, and the driver may refuse to free the others. On
 *  CUDA a refused wait voids even a relaxed capture, so freeing a pinned or unified block with a
 *  null stream does too. Nobody is told, so free device blocks with their stream.
 *
 *  @param[out] allocator The allocator to initialize, left alone on failure.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cuda reports;
 *      its group picks the CPU or a GPU vendor.
 *
 *  @par Statuses:
 *  - @c nk_missing_gpu_k A GPU vendor this library was built without.
 */
NUMKONG_API nk_status_t nk_allocator_init_unified_best(nk_allocator_t *allocator, nk_capability_t capabilities);

/** Initializes an allocator of device memory on CUDA and ROCm, shared buffers on Metal, or the heap
 *  on the CPU. On CUDA and ROCm a block starts and ends in the order of the stream it names, so
 *  other streams wait for that one before touching it. */
NUMKONG_API nk_status_t nk_allocator_init_device_best(nk_allocator_t *allocator, nk_capability_t capabilities);

/** Initializes an allocator of page-locked host memory on CUDA and ROCm, shared buffers on Metal,
 *  or the heap on the CPU. */
NUMKONG_API nk_status_t nk_allocator_init_pinned_best(nk_allocator_t *allocator, nk_capability_t capabilities);

/** @copydoc nk_allocator_init_unified_best */
NUMKONG_API nk_status_t nk_allocator_init_unified_serial(nk_allocator_t *allocator);

/** @copydoc nk_allocator_init_unified_best */
NUMKONG_API nk_status_t nk_allocator_init_unified_cuda(nk_allocator_t *allocator);
/** @copydoc nk_allocator_init_device_best */
NUMKONG_API nk_status_t nk_allocator_init_device_cuda(nk_allocator_t *allocator);
/** @copydoc nk_allocator_init_pinned_best */
NUMKONG_API nk_status_t nk_allocator_init_pinned_cuda(nk_allocator_t *allocator);

/** @copydoc nk_allocator_init_unified_best */
NUMKONG_API nk_status_t nk_allocator_init_unified_rocm(nk_allocator_t *allocator);
/** @copydoc nk_allocator_init_device_best */
NUMKONG_API nk_status_t nk_allocator_init_device_rocm(nk_allocator_t *allocator);
/** @copydoc nk_allocator_init_pinned_best */
NUMKONG_API nk_status_t nk_allocator_init_pinned_rocm(nk_allocator_t *allocator);

/** @copydoc nk_allocator_init_unified_best */
NUMKONG_API nk_status_t nk_allocator_init_unified_metal(nk_allocator_t *allocator);
/** @copydoc nk_allocator_init_device_best */
NUMKONG_API nk_status_t nk_allocator_init_device_metal(nk_allocator_t *allocator);
/** @copydoc nk_allocator_init_pinned_best */
NUMKONG_API nk_status_t nk_allocator_init_pinned_metal(nk_allocator_t *allocator);

/**
 *  @brief Allocates @p bytes that the host and the device of @p stream both address.
 *  @param[in] bytes The size of the block, where zero hands out a null one.
 *  @param[out] pointer The block, or null on failure.
 *      CPU storage uses @c nk_default_alignment_k alignment.
 *  @param[in] capabilities The group to allocate for, like @c nk_capabilities_enabled_cuda reports.
 *  @param[in] stream Null on the CPU, or a stream of that group, naming the device.
 *
 *  CUDA and ROCm hand out managed memory, CUDA from the device's managed pool in the order of
 *  @p stream, and Metal a shared buffer every kernel on that device binds, so the host reads what a
 *  kernel wrote once the stream is synchronized.
 *
 *  @par Statuses:
 *  - @c nk_missing_gpu_k A group without a device or missing from this build.
 */
NUMKONG_API nk_status_t nk_memory_allocate_unified_best(nk_size_t bytes, void **pointer, nk_capability_t capabilities,
                                                        nk_stream_t stream);

/**
 *  @brief Returns a block of @ref nk_memory_allocate_unified_best once the work queued on
 *      @p stream, or on its whole device for a null one, is done with it.
 *  @param[in] pointer The block, or null for none.
 *  @param[in] bytes The size it was allocated with.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream The live stream the block was allocated on, or null where it may be gone.
 *
 *  CUDA and ROCm order the free as @ref nk_allocator_init_unified_best tells, and Metal releases
 *  the buffer once the work committed so far completes.
 *
 *  @p pointer must be null or a live block that @ref nk_memory_allocate_unified_best handed out for
 *  the same group.
 */
NUMKONG_API void nk_memory_free_unified_best(void *pointer, nk_size_t bytes, nk_capability_t capabilities,
                                             nk_stream_t stream);

/** @copydoc nk_memory_allocate_unified_best */
NUMKONG_API nk_status_t nk_memory_allocate_unified_serial(nk_size_t bytes, void **pointer, nk_stream_t stream);
/** @copydoc nk_memory_free_unified_best */
NUMKONG_API void nk_memory_free_unified_serial(void *pointer, nk_size_t bytes, nk_stream_t stream);

/** @copydoc nk_memory_allocate_unified_best */
NUMKONG_API nk_status_t nk_memory_allocate_unified_cuda(nk_size_t bytes, void **pointer, nk_stream_t stream);
/** @copydoc nk_memory_free_unified_best */
NUMKONG_API void nk_memory_free_unified_cuda(void *pointer, nk_size_t bytes, nk_stream_t stream);

/** @copydoc nk_memory_allocate_unified_best */
NUMKONG_API nk_status_t nk_memory_allocate_unified_rocm(nk_size_t bytes, void **pointer, nk_stream_t stream);
/** @copydoc nk_memory_free_unified_best */
NUMKONG_API void nk_memory_free_unified_rocm(void *pointer, nk_size_t bytes, nk_stream_t stream);

/** @copydoc nk_memory_allocate_unified_best */
NUMKONG_API nk_status_t nk_memory_allocate_unified_metal(nk_size_t bytes, void **pointer, nk_stream_t stream);
/** @copydoc nk_memory_free_unified_best */
NUMKONG_API void nk_memory_free_unified_metal(void *pointer, nk_size_t bytes, nk_stream_t stream);

#pragma endregion Memory Management

#pragma region Transfers

/**
 *  @brief Queues a copy of @p bytes from @p source to @p target behind the work on @p stream.
 *  @param[out] target The block to write, which may not overlap @p source.
 *  @param[in] source The block to read.
 *  @param[in] bytes The size of both blocks, where zero copies nothing.
 *  @param[in] capabilities One device's capabilities, whose group picks the runtime that copies.
 *  @param[in] stream Null on the CPU, or a stream of that vendor, null for its default.
 *
 *  The CPU copies at once. A copy between pinned and device blocks returns without waiting, and
 *  both stay allocated, @p source unchanged and @p target unread on the host, until @p stream is
 *  synchronized. Pageable host memory costs a wait on every vendor: on CUDA and ROCm a copy from it
 *  returns once the source is staged and one into it once it completes, while Metal waits for
 *  @p stream, as it does for an offset or a size off a multiple of 4.
 *
 *  @par Statuses:
 *  - @c nk_device_memory_mismatch_k A CPU copy given a stream, or a range the runtime refuses.
 *  - @c nk_device_code_mismatch_k A copy the runtime fails to queue.
 *  - @c nk_missing_gpu_k A vendor without a device or missing from this build.
 */
NUMKONG_API nk_status_t nk_memory_copy_best(void *target, void const *source, nk_size_t bytes,
                                            nk_capability_t capabilities, nk_stream_t stream);

/** @copydoc nk_memory_copy_best */
NUMKONG_API nk_status_t nk_memory_copy_serial(void *target, void const *source, nk_size_t bytes, nk_stream_t stream);

/** @copydoc nk_memory_copy_best */
NUMKONG_API nk_status_t nk_memory_copy_cuda(void *target, void const *source, nk_size_t bytes, nk_stream_t stream);

/** @copydoc nk_memory_copy_best */
NUMKONG_API nk_status_t nk_memory_copy_rocm(void *target, void const *source, nk_size_t bytes, nk_stream_t stream);

/** @copydoc nk_memory_copy_best */
NUMKONG_API nk_status_t nk_memory_copy_metal(void *target, void const *source, nk_size_t bytes, nk_stream_t stream);

#pragma endregion Transfers

NUMKONG_INLINE void *nk_allocate_heap_serial_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(stream);
    nk_size_t const alignment = (nk_size_t)handle;
    if (!bytes || bytes > NUMKONG_SIZE_MAX - alignment - sizeof(void *)) return NUMKONG_NULL;
    void *allocation = malloc(bytes + alignment + sizeof(void *));
    if (!allocation) return NUMKONG_NULL;
    nk_size_t const address = ((nk_size_t)allocation + sizeof(void *) + alignment - 1) & ~(alignment - 1);
    void **allocations = (void **)address;
    allocations[-1] = allocation;
    return (void *)address;
}

NUMKONG_INLINE void nk_free_heap_serial_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(handle), nk_unused_(stream);
    void **allocations = (void **)pointer;
    if (pointer) free(allocations[-1]);
}

/** Points @p allocator at the C heap, aligning every block to @p alignment, a power of two. */
NUMKONG_INLINE nk_status_t nk_allocator_init_heap(nk_allocator_t *allocator, nk_size_t alignment) {
    if (!alignment || (alignment & (alignment - 1))) return nk_unexpected_dimensions_k;
    allocator->allocate = nk_allocate_heap_serial_;
    allocator->free = nk_free_heap_serial_;
    allocator->handle = (void *)(alignment < sizeof(void *) ? sizeof(void *) : alignment);
    return nk_success_k;
}

typedef struct nk_arena_serial_t {
    nk_size_t capacity, consumed, alignment;
} nk_arena_serial_t;

NUMKONG_INLINE void *nk_allocate_arena_serial_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(stream);
    nk_arena_serial_t *arena = (nk_arena_serial_t *)handle;
    nk_size_t const padding = (-((nk_size_t)handle + arena->consumed)) & (arena->alignment - 1);
    nk_size_t const remaining = arena->capacity - arena->consumed;
    if (!bytes || padding > remaining || bytes > remaining - padding) return NUMKONG_NULL;
    void *pointer = (nk_byte_t *)handle + arena->consumed + padding;
    arena->consumed += padding + bytes;
    return pointer;
}

NUMKONG_INLINE void nk_free_arena_serial_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(pointer), nk_unused_(bytes), nk_unused_(handle), nk_unused_(stream);
}

/** Points @p allocator at the @p bytes of @p buffer, handing out aligned slices it never frees. */
NUMKONG_INLINE nk_status_t nk_allocator_init_arena(nk_allocator_t *allocator, void *buffer, nk_size_t bytes,
                                                   nk_size_t alignment) {
    if (!alignment || (alignment & (alignment - 1))) return nk_unexpected_dimensions_k;
    if (!buffer || bytes > NUMKONG_SIZE_MAX - (nk_size_t)buffer) return nk_bad_alloc_k;
    nk_size_t const padding = (-(nk_size_t)buffer) & (sizeof(nk_size_t) - 1);
    if (padding > bytes || bytes - padding < sizeof(nk_arena_serial_t)) return nk_bad_alloc_k;
    nk_arena_serial_t *arena = (nk_arena_serial_t *)nk_advance_bytes_(buffer, padding);
    arena->capacity = bytes - padding;
    arena->consumed = sizeof(nk_arena_serial_t);
    arena->alignment = alignment;
    allocator->allocate = nk_allocate_arena_serial_;
    allocator->free = nk_free_arena_serial_;
    allocator->handle = arena;
    return nk_success_k;
}

#if NUMKONG_HEADER_ONLY

NUMKONG_API nk_status_t nk_allocator_init_unified_best(nk_allocator_t *allocator, nk_capability_t capabilities) {
    nk_unused_(allocator), nk_unused_(capabilities);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_device_best(nk_allocator_t *allocator, nk_capability_t capabilities) {
    nk_unused_(allocator), nk_unused_(capabilities);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_pinned_best(nk_allocator_t *allocator, nk_capability_t capabilities) {
    nk_unused_(allocator), nk_unused_(capabilities);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_memory_allocate_unified_best(nk_size_t bytes, void **pointer, nk_capability_t capabilities,
                                                        nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(capabilities), nk_unused_(stream);
    *pointer = NUMKONG_NULL;
    return nk_missing_library_k;
}

NUMKONG_API void nk_memory_free_unified_best(void *pointer, nk_size_t bytes, nk_capability_t capabilities,
                                             nk_stream_t stream) {
    nk_unused_(pointer), nk_unused_(bytes), nk_unused_(capabilities), nk_unused_(stream);
}

NUMKONG_API nk_status_t nk_memory_copy_best(void *target, void const *source, nk_size_t bytes,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(target), nk_unused_(source), nk_unused_(bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_unified_cuda(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_device_cuda(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_pinned_cuda(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_unified_rocm(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_device_rocm(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_pinned_rocm(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_unified_metal(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_device_metal(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_allocator_init_pinned_metal(nk_allocator_t *allocator) {
    nk_unused_(allocator);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_memory_allocate_unified_cuda(nk_size_t bytes, void **pointer, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(stream);
    *pointer = NUMKONG_NULL;
    return nk_missing_library_k;
}

NUMKONG_API void nk_memory_free_unified_cuda(void *pointer, nk_size_t bytes, nk_stream_t stream) {
    nk_unused_(pointer), nk_unused_(bytes), nk_unused_(stream);
}

NUMKONG_API nk_status_t nk_memory_copy_cuda(void *target, void const *source, nk_size_t bytes, nk_stream_t stream) {
    nk_unused_(target), nk_unused_(source), nk_unused_(bytes), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_memory_allocate_unified_rocm(nk_size_t bytes, void **pointer, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(stream);
    *pointer = NUMKONG_NULL;
    return nk_missing_library_k;
}

NUMKONG_API void nk_memory_free_unified_rocm(void *pointer, nk_size_t bytes, nk_stream_t stream) {
    nk_unused_(pointer), nk_unused_(bytes), nk_unused_(stream);
}

NUMKONG_API nk_status_t nk_memory_copy_rocm(void *target, void const *source, nk_size_t bytes, nk_stream_t stream) {
    nk_unused_(target), nk_unused_(source), nk_unused_(bytes), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_memory_allocate_unified_metal(nk_size_t bytes, void **pointer, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(stream);
    *pointer = NUMKONG_NULL;
    return nk_missing_library_k;
}

NUMKONG_API void nk_memory_free_unified_metal(void *pointer, nk_size_t bytes, nk_stream_t stream) {
    nk_unused_(pointer), nk_unused_(bytes), nk_unused_(stream);
}

NUMKONG_API nk_status_t nk_memory_copy_metal(void *target, void const *source, nk_size_t bytes, nk_stream_t stream) {
    nk_unused_(target), nk_unused_(source), nk_unused_(bytes), nk_unused_(stream);
    return nk_missing_library_k;
}

#endif

#ifdef __cplusplus
}
#endif

#if NUMKONG_HEADER_ONLY
#include "numkong/memory/serial.h" // `nk_allocator_init_unified_serial`
#endif

#endif // NUMKONG_MEMORY_H
