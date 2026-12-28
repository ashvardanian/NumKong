/**
 *  @file include/numkong/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief The CUDA runtime as the library's CUDA host code drives it: the device a call runs on,
 *      managed memory, the launches, the streams and the device producers, then the warp and
 *      rounding primitives every CUDA kernel shares.
 *
 *  Only nvcc sees past the guard, and nothing here is shared with ROCm, whose twins live in
 *  <tt>rocm.cuh</tt> under their own names, so a library holding both vendors links one body per name.
 *
 *  @sa include/numkong/rocm.cuh
 */
#ifndef NUMKONG_CUDA_CUH
#define NUMKONG_CUDA_CUH

#include "numkong/capabilities.h" // `nk_cap_cuda_k`
#include "numkong/simt.cuh"       // `nk_define_roots_simt_`

#if NUMKONG_ARCH_CUDA_

#include <cuda.h> // `CUmemLocation`, `CU_MEM_ACCESS_FLAGS_PROT_READWRITE`

#if defined(__cplusplus)
extern "C" {
#endif

/** The device @p stream runs on: its own, or the current one for the null stream and while the
 *  stream captures a graph, as @c cudaStreamGetDevice would void the capture. */
NUMKONG_INLINE cudaError_t nk_stream_device_cuda_(nk_stream_t stream, int *device) {
    enum cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (!stream) return cudaGetDevice(device);
    cudaError_t const status = cudaStreamIsCapturing((cudaStream_t)stream, &capture);
    if (status != cudaSuccess) return status;
    return capture == cudaStreamCaptureStatusNone ? cudaStreamGetDevice((cudaStream_t)stream, device)
                                                  : cudaGetDevice(device);
}

/** Makes the stream's device current, setting @p caller to the device to restore, or to −1 when
 *  the current one already was the stream's. */
NUMKONG_INLINE nk_status_t nk_device_enter_cuda_(nk_stream_t stream, int *caller) {
    int current = 0, device = 0;
    *caller = -1;
    if (cudaGetDevice(&current) != cudaSuccess) return nk_missing_gpu_k;
    if (!stream) return nk_success_k;
    if (nk_stream_device_cuda_(stream, &device) != cudaSuccess) return nk_device_memory_mismatch_k;
    if (device == current) return nk_success_k;
    if (cudaSetDevice(device) != cudaSuccess) return nk_missing_gpu_k;
    *caller = current;
    return nk_success_k;
}

NUMKONG_INLINE void nk_device_leave_cuda_(int caller) {
    if (caller >= 0) nk_unused_(cudaSetDevice(caller));
}

/** Raises the dynamic shared memory of @p kernel to the device's opt-in limit beside its own. */
NUMKONG_INLINE nk_status_t nk_kernel_shared_ceiling_cuda_(void const *kernel, nk_stream_t stream) {
    int caller = 0, device = 0, limit = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    struct cudaFuncAttributes attributes;
    cudaError_t status = cudaGetDevice(&device);
    if (status == cudaSuccess) status = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status == cudaSuccess) status = cudaFuncGetAttributes(&attributes, kernel);
    // Every call sets the same value, so no concurrent launch lowers the limit another one needs
    if (status == cudaSuccess)
        status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      limit - (int)attributes.sharedSizeBytes);
    nk_device_leave_cuda_(caller);
    return status == cudaSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Launches @p blocks blocks of @p threads running @p kernel on @p stream, its arguments passed by
 *  address. The runtime's own error stays readable through @c cudaGetLastError. */
NUMKONG_INLINE nk_status_t nk_launch_cuda_(void const *kernel, nk_size_t blocks, unsigned threads, void **arguments,
                                           nk_size_t shared_bytes, nk_stream_t stream) {
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = 1, grid.z = 1;
    block.x = threads, block.y = 1, block.z = 1;
    cudaError_t const status = cudaLaunchKernel(kernel, grid, block, arguments, shared_bytes, (cudaStream_t)stream);
    nk_device_leave_cuda_(caller);
    return status == cudaSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Blocks of @p threads running @p kernel , each with @p shared_bytes of shared memory, that stay
 *  resident at once across the current device. */
NUMKONG_INLINE nk_status_t nk_resident_blocks_cuda_(void const *kernel, unsigned threads, nk_size_t shared_bytes,
                                                    nk_size_t *blocks) {
    int device = 0, multiprocessors = 0, per_multiprocessor = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor, kernel, (int)threads, shared_bytes) !=
            cudaSuccess)
        return nk_device_code_mismatch_k;
    *blocks = (nk_size_t)multiprocessors * (nk_size_t)per_multiprocessor;
    return nk_success_k;
}

/**
 *  @brief Launches as many blocks of @p kernel as stay resident across the current device, at most
 *      @p blocks_wanted, passing the one argument struct at @p arguments by value.
 *  @param[in] shared_bytes Dynamic shared memory of this launch.
 */
NUMKONG_INLINE nk_status_t nk_launch_resident_cuda_(void const *kernel, unsigned threads, nk_size_t shared_bytes,
                                                    nk_size_t blocks_wanted, void *arguments, nk_stream_t stream) {
    nk_status_t const raised = shared_bytes ? nk_kernel_shared_ceiling_cuda_(kernel, stream) : nk_success_k;
    if (raised != nk_success_k) return raised;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    nk_size_t resident = 0;
    nk_status_t const queried = nk_resident_blocks_cuda_(kernel, threads, shared_bytes, &resident);
    if (queried != nk_success_k) {
        nk_device_leave_cuda_(caller);
        return queried;
    }
    nk_size_t const blocks = resident < blocks_wanted ? resident : blocks_wanted;
    void *launch_arguments[1];
    launch_arguments[0] = arguments;
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = 1, grid.z = 1;
    block.x = threads, block.y = 1, block.z = 1;
    cudaError_t const status = blocks ? cudaLaunchKernel(kernel, grid, block, launch_arguments, shared_bytes,
                                                         (cudaStream_t)stream)
                                      : cudaErrorInvalidConfiguration;
    nk_device_leave_cuda_(caller);
    return status == cudaSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

typedef CUresult (*nk_memory_access_cuda_t)(unsigned long long *, CUmemLocation const *, CUdeviceptr);

/** Whether @p address lies in a virtual-memory range another device owns that @p device may read
 *  and write, as @c cuMemSetAccess grants for peer views. Resolves the driver's @c cuMemGetAccess
 *  through the runtime, so nothing links against the driver library. */
NUMKONG_INLINE int nk_mapped_read_write_cuda_(void const *address, int device) {
    void *entry = 0;
    enum cudaDriverEntryPointQueryResult found;
    if (cudaGetDriverEntryPointByVersion("cuMemGetAccess", &entry, 12000, cudaEnableDefault, &found) != cudaSuccess ||
        found != cudaDriverEntryPointSuccess || !entry)
        return 0;
    nk_memory_access_cuda_t const access = (nk_memory_access_cuda_t)entry;
    unsigned long long flags = 0;
    CUmemLocation location;
    location.type = CU_MEM_LOCATION_TYPE_DEVICE, location.id = device;
    return access(&flags, &location, (CUdeviceptr)address) == CUDA_SUCCESS &&
           flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
}

/** Accepts @p address when the current device addresses it: managed memory, its own allocation, a
 *  peer's virtual-memory range mapped read-write for it, or registered host memory it reads over
 *  the bus, whose device address the driver reports. */
NUMKONG_INLINE int nk_address_accessible_cuda_(void const *address) {
    int device = 0;
    struct cudaPointerAttributes attributes;
    if (cudaPointerGetAttributes(&attributes, address) != cudaSuccess || cudaGetDevice(&device) != cudaSuccess)
        return 0;
    if (attributes.type == cudaMemoryTypeManaged) return 1;
    if (attributes.type == cudaMemoryTypeHost) return attributes.devicePointer != NUMKONG_NULL;
    if (attributes.type != cudaMemoryTypeDevice) return 0;
    return attributes.device == device || nk_mapped_read_write_cuda_(address, device);
}

/** Whether the current device reaches both ends of @p bytes at @p pointer, or nothing to reach. */
NUMKONG_INLINE int nk_memory_accessible_cuda_(void const *pointer, nk_size_t bytes) {
    return !bytes || (nk_address_accessible_cuda_(pointer) &&
                      nk_address_accessible_cuda_((unsigned char const *)pointer + bytes - 1));
}

/** Reads @p attribute of the stream's device into @p value. */
NUMKONG_INLINE nk_status_t nk_device_attribute_cuda_(enum cudaDeviceAttr attribute, int *value, nk_stream_t stream) {
    int device = 0;
    if (nk_stream_device_cuda_(stream, &device) != cudaSuccess) return nk_device_code_mismatch_k;
    return cudaDeviceGetAttribute(value, attribute, device) == cudaSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Copies @p bytes from the device back to @p host once everything queued on @p stream is done.
 *  Refuses a capturing stream before touching it, as the synchronization would void the capture. */
NUMKONG_INLINE nk_status_t nk_read_cuda_(void *host, void const *device, nk_size_t bytes, nk_stream_t stream) {
    enum cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t)stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
        return nk_device_code_mismatch_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    cudaError_t status = cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize((cudaStream_t)stream);
    nk_device_leave_cuda_(caller);
    return status == cudaSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Queues a copy of @p bytes from @p source to @p target on @p stream, either end on the host or
 *  the device, which the runtime tells apart by address. */
NUMKONG_INLINE nk_status_t nk_memory_copy_cuda_(void *target, void const *source, nk_size_t bytes, nk_stream_t stream) {
    if (!bytes) return nk_success_k;
    if (!target || !source) return nk_device_memory_mismatch_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    cudaError_t const status = cudaMemcpyAsync(target, source, bytes, cudaMemcpyDefault, (cudaStream_t)stream);
    nk_device_leave_cuda_(caller);
    return status == cudaSuccess             ? nk_success_k
           : status == cudaErrorInvalidValue ? nk_device_memory_mismatch_k
                                             : nk_device_code_mismatch_k;
}

/** Reads the 64-bit @p slot other host threads may write, ordering nothing else. */
NUMKONG_INLINE nk_u64_t nk_load_relaxed_u64_cuda_(nk_u64_t const *slot) {
#if defined(_MSC_VER)
    return (nk_u64_t)__iso_volatile_load64((__int64 const volatile *)slot);
#else
    return __atomic_load_n(slot, __ATOMIC_RELAXED);
#endif
}

/** Writes @p value to the 64-bit @p slot other host threads may read, ordering nothing else. */
NUMKONG_INLINE void nk_store_relaxed_u64_cuda_(nk_u64_t *slot, nk_u64_t value) {
#if defined(_MSC_VER)
    __iso_volatile_store64((__int64 volatile *)slot, (__int64)value);
#else
    __atomic_store_n(slot, value, __ATOMIC_RELAXED);
#endif
}

/** The current device's default managed memory pool, or null where a device lacks concurrent
 *  managed access, as on Windows, so blocks fall back to @c cudaMallocManaged. */
NUMKONG_INLINE cudaMemPool_t nk_managed_pool_cuda_(void) {
    cudaMemPool_t pool = NUMKONG_NULL;
    struct cudaMemLocation location;
    location.type = cudaMemLocationTypeDevice;
    if (cudaGetDevice(&location.id) != cudaSuccess) return NUMKONG_NULL;
    if (cudaMemGetDefaultMemPool(&pool, &location, cudaMemAllocationTypeManaged) != cudaSuccess)
        cudaGetLastError(), pool = NUMKONG_NULL;
    return pool;
}

/** Allocates @p bytes of managed memory on the device of @p stream, the current one for a null
 *  stream, leaving the caller's current device as it was. Pool blocks are ordered on @p stream,
 *  which is synchronized before returning so the host may touch the block at once. */
NUMKONG_INLINE nk_status_t nk_memory_allocate_unified_cuda_(nk_size_t bytes, void **pointer, nk_stream_t stream) {
    *pointer = NUMKONG_NULL;
    if (!bytes) return nk_success_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    cudaMemPool_t const pool = nk_managed_pool_cuda_();
    cudaError_t allocated = pool ? cudaMallocFromPoolAsync(pointer, bytes, pool, (cudaStream_t)stream)
                                 : cudaMallocManaged(pointer, bytes, cudaMemAttachGlobal);
    if (pool && allocated == cudaSuccess) allocated = cudaStreamSynchronize((cudaStream_t)stream);
    nk_device_leave_cuda_(caller);
    if (allocated == cudaSuccess) return nk_success_k;
    *pointer = NUMKONG_NULL;
    return nk_bad_alloc_k;
}

/** Waits for everything queued on @p stream. */
NUMKONG_INLINE nk_status_t nk_stream_synchronize_cuda_(nk_stream_t stream) {
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    cudaError_t const status = cudaStreamSynchronize((cudaStream_t)stream);
    nk_device_leave_cuda_(caller);
    return status == cudaSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Makes current the device that owns @p pointer, so a block outlives its stream, setting @p caller
 *  to the one to restore. Answers zero, changing nothing, for a pointer the driver doesn't know. */
NUMKONG_INLINE int nk_free_enter_cuda_(void const *pointer, int *caller) {
    struct cudaPointerAttributes attributes;
    if (cudaGetDevice(caller) != cudaSuccess) return 0;
    if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess ||
        attributes.type == cudaMemoryTypeUnregistered) {
        nk_unused_(cudaGetLastError());
        return 0;
    }
    if (attributes.device >= 0) nk_unused_(cudaSetDevice(attributes.device));
    return 1;
}

/** Whether @p stream is named and runs on the current device. */
NUMKONG_INLINE int nk_stream_is_current_cuda_(nk_stream_t stream) {
    int current = 0, device = 0;
    return stream && cudaGetDevice(&current) == cudaSuccess && nk_stream_device_cuda_(stream, &device) == cudaSuccess &&
           device == current;
}

/** Waits for the work queued on @p stream, whose caller joined every other one, then for everything
 *  the current device, which holds the block, runs unless @p stream runs there. */
NUMKONG_INLINE nk_status_t nk_free_wait_cuda_(nk_stream_t stream) {
    nk_status_t const status = stream ? nk_stream_synchronize_cuda_(stream) : nk_success_k;
    if (nk_stream_is_current_cuda_(stream)) return status;
    return cudaDeviceSynchronize() == cudaSuccess ? status : nk_device_code_mismatch_k;
}

/** Frees a pool's block behind the work queued on @p stream, without waiting, when it runs on the
 *  current device, or after @ref nk_free_wait_cuda_, which keeps the block when refused. Both hand
 *  it back to the pool, as @c cudaFree returns its pages to the system. */
NUMKONG_INLINE void nk_free_ordered_cuda_(void *pointer, nk_stream_t stream) {
    if (nk_stream_is_current_cuda_(stream)) nk_unused_(cudaFreeAsync(pointer, (cudaStream_t)stream));
    else if (nk_free_wait_cuda_(stream) == nk_success_k) nk_unused_(cudaFreeAsync(pointer, cudaStreamLegacy));
}

/** Frees a block of @ref nk_memory_allocate_unified_cuda_ as @ref nk_free_ordered_cuda_ does where
 *  it came from a managed pool, or after @ref nk_free_wait_cuda_, even when that one is refused. */
NUMKONG_INLINE void nk_memory_free_unified_cuda_(void *pointer, nk_stream_t stream) {
    int caller = 0;
    if (!pointer || !nk_free_enter_cuda_(pointer, &caller)) return;
    if (nk_managed_pool_cuda_()) nk_free_ordered_cuda_(pointer, stream);
    else nk_unused_(nk_free_wait_cuda_(stream)), nk_unused_(cudaFree(pointer));
    nk_device_leave_cuda_(caller);
}

/** How many CUDA devices the runtime sees, or zero. */
NUMKONG_INLINE nk_size_t nk_count_devices_cuda_(void) {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? (nk_size_t)count : 0;
}

/** The compute capability of CUDA device @p ordinal and the driver's CUDA version, like 13000. */
NUMKONG_INLINE nk_status_t nk_architecture_cuda_(nk_size_t ordinal, int *major, int *minor, int *driver) {
    *major = 0, *minor = 0, *driver = 0;
    if (ordinal >= nk_count_devices_cuda_()) return nk_missing_gpu_k;
    if (cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, (int)ordinal) != cudaSuccess ||
        cudaDeviceGetAttribute(minor, cudaDevAttrComputeCapabilityMinor, (int)ordinal) != cudaSuccess ||
        cudaDriverGetVersion(driver) != cudaSuccess)
        return nk_device_code_mismatch_k;
    return nk_success_k;
}

/** The capabilities CUDA device @p ordinal runs, by the runtime's own ordinal. */
NUMKONG_INLINE nk_status_t nk_capabilities_detected_cuda_(nk_size_t ordinal, nk_capability_t *capabilities) {
    int major = 0, minor = 0, driver = 0;
    nk_status_t const status = nk_architecture_cuda_(ordinal, &major, &minor, &driver);
    *capabilities = 0;
    if (status != nk_success_k) return status;
    nk_capability_t detected = nk_cap_cuda_k;
    if (major * 10 + minor >= 80) detected |= nk_cap_ampere_k;
    if (major * 10 + minor >= 89) detected |= nk_cap_ada_k;
    if (major == 9) detected |= nk_cap_hopper_k;
    if (major == 10) detected |= nk_cap_blackwell_k;
    if (major == 12) detected |= nk_cap_blackwellrtx_k;
    if (major == 10 && minor == 3) detected |= nk_cap_blackwellultra_k;
    *capabilities = detected;
    return nk_success_k;
}

/** Creates a stream on CUDA device @p ordinal, leaving the caller's current device as it was. */
NUMKONG_INLINE nk_status_t nk_stream_init_cuda_(nk_size_t ordinal, nk_stream_t *stream) {
    *stream = NUMKONG_NULL;
    if (ordinal >= nk_count_devices_cuda_()) return nk_missing_gpu_k;
    int caller = 0;
    cudaStream_t created = 0;
    if (cudaGetDevice(&caller) != cudaSuccess || cudaSetDevice((int)ordinal) != cudaSuccess) return nk_missing_gpu_k;
    cudaError_t const error = cudaStreamCreate(&created);
    nk_unused_(cudaSetDevice(caller));
    if (error != cudaSuccess) return nk_bad_alloc_k;
    *stream = (nk_stream_t)created;
    return nk_success_k;
}

/** Destroys @p stream once the work queued on it completes; a null stream is the default one. */
NUMKONG_INLINE void nk_stream_free_cuda_(nk_stream_t stream) {
    int caller = 0;
    if (!stream || nk_device_enter_cuda_(stream, &caller) != nk_success_k) return;
    nk_unused_(cudaStreamDestroy((cudaStream_t)stream));
    nk_device_leave_cuda_(caller);
}

NUMKONG_INLINE void *nk_allocate_unified_cuda_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(handle);
    void *pointer = NUMKONG_NULL;
    nk_unused_(nk_memory_allocate_unified_cuda_(bytes, &pointer, stream));
    return pointer;
}

NUMKONG_INLINE void *nk_allocate_device_cuda_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(handle);
    void *pointer = NUMKONG_NULL;
    if (!bytes) return NUMKONG_NULL;
    int caller = 0;
    if (nk_device_enter_cuda_(stream, &caller) != nk_success_k) return NUMKONG_NULL;
    if (cudaMallocAsync(&pointer, bytes, (cudaStream_t)stream) != cudaSuccess) pointer = NUMKONG_NULL;
    nk_device_leave_cuda_(caller);
    return pointer;
}

NUMKONG_INLINE void *nk_allocate_pinned_cuda_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(handle);
    void *pointer = NUMKONG_NULL;
    if (!bytes) return NUMKONG_NULL;
    int caller = 0;
    if (nk_device_enter_cuda_(stream, &caller) != nk_success_k) return NUMKONG_NULL;
    if (cudaHostAlloc(&pointer, bytes, cudaHostAllocDefault) != cudaSuccess) pointer = NUMKONG_NULL;
    nk_device_leave_cuda_(caller);
    return pointer;
}

NUMKONG_INLINE void nk_free_device_cuda_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(handle);
    int caller = 0;
    if (!pointer) return;
    // The driver doesn't know a block a capturing graph allocated, so its stream names the device
    if (!nk_free_enter_cuda_(pointer, &caller) && nk_device_enter_cuda_(stream, &caller) != nk_success_k) return;
    nk_free_ordered_cuda_(pointer, stream);
    nk_device_leave_cuda_(caller);
}

NUMKONG_INLINE void nk_free_pinned_cuda_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(handle);
    int caller = 0;
    if (!pointer || !nk_free_enter_cuda_(pointer, &caller)) return;
    nk_unused_(nk_free_wait_cuda_(stream));
    nk_unused_(cudaFreeHost(pointer));
    nk_device_leave_cuda_(caller);
}

NUMKONG_INLINE void nk_free_unified_cuda_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(handle);
    nk_memory_free_unified_cuda_(pointer, stream);
}

NUMKONG_INLINE nk_status_t nk_allocator_init_unified_cuda_(nk_allocator_t *allocator) {
    allocator->allocate = nk_allocate_unified_cuda_;
    allocator->free = nk_free_unified_cuda_;
    allocator->handle = NUMKONG_NULL;
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_allocator_init_device_cuda_(nk_allocator_t *allocator) {
    allocator->allocate = nk_allocate_device_cuda_;
    allocator->free = nk_free_device_cuda_;
    allocator->handle = NUMKONG_NULL;
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_allocator_init_pinned_cuda_(nk_allocator_t *allocator) {
    allocator->allocate = nk_allocate_pinned_cuda_;
    allocator->free = nk_free_pinned_cuda_;
    allocator->handle = NUMKONG_NULL;
    return nk_success_k;
}

#pragma region Device Primitives

/** Lanes of a warp, 32 on every NVIDIA device. */
NUMKONG_DEVICE unsigned nk_warp_lanes_cuda_(void) { return 32; }

/** Steps of a scan or butterfly across the 32 lanes of a warp. */
enum { nk_warp_lanes_log2_cuda_k = 5 };

/** Lane <tt>lane ^ offset</tt>'s @p value, from across the whole warp with <tt>shfl.sync.bfly</tt>. */
NUMKONG_DEVICE nk_u32_t nk_shuffle_xor_u32_cuda_(nk_u32_t value, unsigned offset) {
    return __shfl_xor_sync(0xFFFFFFFFu, value, offset);
}
NUMKONG_DEVICE nk_i32_t nk_shuffle_xor_i32_cuda_(nk_i32_t value, unsigned offset) {
    return __shfl_xor_sync(0xFFFFFFFFu, value, offset);
}
NUMKONG_DEVICE nk_u64_t nk_shuffle_xor_u64_cuda_(nk_u64_t value, unsigned offset) {
    return __shfl_xor_sync(0xFFFFFFFFu, (unsigned long long)value, offset);
}
NUMKONG_DEVICE nk_f32_t nk_shuffle_xor_f32_cuda_(nk_f32_t value, unsigned offset) {
    return __shfl_xor_sync(0xFFFFFFFFu, value, offset);
}
NUMKONG_DEVICE nk_f64_t nk_shuffle_xor_f64_cuda_(nk_f64_t value, unsigned offset) {
    return __shfl_xor_sync(0xFFFFFFFFu, value, offset);
}

/** Lane <tt>lane - offset</tt>'s @p value, a lane's own below @p offset, with <tt>shfl.sync.up</tt>. */
NUMKONG_DEVICE nk_u64_t nk_shuffle_up_u64_cuda_(nk_u64_t value, unsigned offset) {
    return __shfl_up_sync(0xFFFFFFFFu, (unsigned long long)value, offset);
}

/** The barrier of a warp's lanes, which also orders their writes to shared and global memory. */
NUMKONG_DEVICE void nk_warp_sync_cuda_(void) { __syncwarp(0xFFFFFFFFu); }

/*  Arithmetic rounded one operation at a time through @c .rn instructions, which NVCC never
 *  contracts into an FMA that would break compensated sums' error terms. */
NUMKONG_DEVICE nk_f64_t nk_f64_add_rn_cuda_(nk_f64_t a, nk_f64_t b) { return __dadd_rn(a, b); }
NUMKONG_DEVICE nk_f64_t nk_f64_sub_rn_cuda_(nk_f64_t a, nk_f64_t b) { return __dsub_rn(a, b); }
NUMKONG_DEVICE nk_f64_t nk_f64_mul_rn_cuda_(nk_f64_t a, nk_f64_t b) { return __dmul_rn(a, b); }
NUMKONG_DEVICE nk_f32_t nk_f32_mul_rn_cuda_(nk_f32_t a, nk_f32_t b) { return __fmul_rn(a, b); }
NUMKONG_DEVICE nk_f32_t nk_f32_add_rn_cuda_(nk_f32_t a, nk_f32_t b) { return __fadd_rn(a, b); }
NUMKONG_DEVICE nk_f32_t nk_f32_sub_rn_cuda_(nk_f32_t a, nk_f32_t b) { return __fsub_rn(a, b); }
NUMKONG_DEVICE nk_f64_t nk_f64_div_rn_cuda_(nk_f64_t a, nk_f64_t b) { return __ddiv_rn(a, b); }
NUMKONG_DEVICE nk_f64_t nk_f64_sqrt_rn_cuda_(nk_f64_t a) { return __dsqrt_rn(a); }
NUMKONG_DEVICE nk_f32_t nk_f32_sqrt_rn_cuda_(nk_f32_t a) { return __fsqrt_rn(a); }
NUMKONG_DEVICE nk_f32_t nk_f32_fma_rn_cuda_(nk_f32_t a, nk_f32_t b, nk_f32_t c) { return __fmaf_rn(a, b, c); }

/** Rounds a Dot2 sum, dropping the compensation where subtracting infinities made it NaN. */
NUMKONG_DEVICE nk_f64_t nk_f64_compensated_sum_cuda_(nk_f64_t sum, nk_f64_t compensation) {
    nk_f64_t const total = nk_f64_add_rn_cuda_(sum, compensation);
    nk_u64_t const magnitude = (nk_u64_t)__double_as_longlong(total) & 0x7FFFFFFFFFFFFFFFull;
    return magnitude > 0x7FF0000000000000ull ? sum : total;
}

/** Reciprocal square root as @c nk_rsqrt_f64_serial_ seeds and refines it, each Newton step's
 *  products and difference rounding on their own as they do there. */
NUMKONG_DEVICE nk_f64_t nk_rsqrt_f64_cuda_(nk_f64_t number) {
    nk_u64_t bits = (nk_u64_t)__double_as_longlong(number);
    nk_u64_t const result_mask = (nk_u64_t)0 - (bits != 0x7FF0000000000000ULL);
    int const subnormal = bits - 1 < 0x000FFFFFFFFFFFFFULL;
    number = (number == NUMKONG_F64_INF ? 1.0 : number) * (subnormal ? 0x1p54 : 1.0);
    bits = 0x5FE6EB50C7B537A9ULL - ((nk_u64_t)__double_as_longlong(number) >> 1);
    nk_f64_t y = __longlong_as_double((long long)bits);
    for (int refinement = 0; refinement != 4; ++refinement) {
        nk_f64_t const half_number_y_squared = __dmul_rn(__dmul_rn(__dmul_rn(0.5, number), y), y);
        y = __dmul_rn(y, __dsub_rn(1.5, half_number_y_squared));
    }
    bits = (nk_u64_t)__double_as_longlong(subnormal ? 0x1p27 : 1.0) & result_mask;
    return y * __longlong_as_double((long long)bits);
}

/** Adds @p a × @p b into the Dot2 pair, as @c nk_dot2_f64_serial_ does. */
NUMKONG_DEVICE void nk_dot2_f64_cuda_(nk_f64_t *sum, nk_f64_t *compensation, nk_f64_t a, nk_f64_t b) {
    nk_f64_t const product = __dmul_rn(a, b);
    nk_f64_t const product_error = __fma_rn(a, b, -product);
    nk_f64_t const running_sum = *sum + product;
    nk_f64_t const recovered_addend = running_sum - *sum;
    nk_f64_t const sum_error = (*sum - (running_sum - recovered_addend)) + (product - recovered_addend);
    *sum = running_sum;
    *compensation += sum_error + product_error;
}
nk_define_roots_simt_(f64, cuda, NUMKONG_F64_INF)

/** The device twin of @c nk_f64_non_finite_term_ . */
NUMKONG_DEVICE void nk_f64_non_finite_term_cuda_(nk_f64_t a, nk_f64_t b, nk_f64_t *sum) {
    long long const exponent_mask = 0x7FF0000000000000LL;
    if ((__double_as_longlong(a) & exponent_mask) == exponent_mask ||
        (__double_as_longlong(b) & exponent_mask) == exponent_mask)
        *sum = nk_f64_add_rn_cuda_(*sum, nk_f64_mul_rn_cuda_(a, b));
}

/** 2^x to 2⁻²² relative with @c ex2.approx.ftz , and below 2⁻¹²⁶, where that instruction flushes to
 *  zero, through the subnormal-preserving @c exp2f ; 0 for −∞. */
NUMKONG_DEVICE nk_f32_t nk_f32_exp2_cuda_(nk_f32_t exponent) {
    if (exponent < -126.0f) return exp2f(exponent);
    nk_f32_t power;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(power) : "f"(exponent));
    return power;
}

#pragma endregion Device Primitives

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_CUDA_CUH
