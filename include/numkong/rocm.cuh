/**
 *  @file include/numkong/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief The HIP runtime as the library's ROCm host code drives it: the device a call runs on,
 *      managed memory, the launches, the streams and the device producers, then the wavefront and
 *      rounding primitives every ROCm kernel shares.
 *
 *  Only hipcc sees past the guard. Kernels shared with CUDA live in the families' @c simt.cuh
 *  headers, unsuffixed by vendor, and what talks to the runtime stays here, with its twins in
 *  <tt>cuda.cuh</tt> under their own names, so a library holding both vendors links one body per name.
 *
 *  @sa include/numkong/cuda.cuh
 */
#ifndef NUMKONG_ROCM_CUH
#define NUMKONG_ROCM_CUH

#include "numkong/capabilities.h" // `nk_cap_rocm_k`
#include "numkong/simt.cuh"       // `nk_define_roots_simt_`

#if NUMKONG_ARCH_ROCM_

#include <string.h> // `strncmp`

#if defined(__cplusplus)
extern "C" {
#endif

/** The device @p stream runs on: its own, or the current one for the null stream and while the
 *  stream captures a graph. */
NUMKONG_INLINE hipError_t nk_stream_device_rocm_(nk_stream_t stream, int *device) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    // `hipStreamGetDevice` would follow the legacy handle, a small number, as a pointer
    if (!stream || (hipStream_t)stream == hipStreamLegacy) return hipGetDevice(device);
    hipError_t const status = hipStreamIsCapturing((hipStream_t)stream, &capture);
    if (status != hipSuccess) return status;
    return capture == hipStreamCaptureStatusNone ? hipStreamGetDevice((hipStream_t)stream, device)
                                                 : hipGetDevice(device);
}

/** Makes the stream's device current, setting @p caller to the device to restore, or to −1 when
 *  the current one already was the stream's. */
NUMKONG_INLINE nk_status_t nk_device_enter_rocm_(nk_stream_t stream, int *caller) {
    int current = 0, device = 0;
    *caller = -1;
    if (hipGetDevice(&current) != hipSuccess) return nk_missing_gpu_k;
    if (!stream) return nk_success_k;
    if (nk_stream_device_rocm_(stream, &device) != hipSuccess) return nk_device_memory_mismatch_k;
    if (device == current) return nk_success_k;
    if (hipSetDevice(device) != hipSuccess) return nk_missing_gpu_k;
    *caller = current;
    return nk_success_k;
}

NUMKONG_INLINE void nk_device_leave_rocm_(int caller) {
    if (caller >= 0) nk_unused_(hipSetDevice(caller));
}

/** Raises the dynamic shared memory of @p kernel to the device's limit beside its own. */
NUMKONG_INLINE nk_status_t nk_kernel_shared_ceiling_rocm_(void const *kernel, nk_stream_t stream) {
    int caller = 0, device = 0, limit = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    hipFuncAttributes attributes;
    hipError_t status = hipGetDevice(&device);
    if (status == hipSuccess) status = hipDeviceGetAttribute(&limit, hipDeviceAttributeMaxSharedMemoryPerBlock, device);
    if (status == hipSuccess) status = hipFuncGetAttributes(&attributes, kernel);
    // Every call sets the same value, so no concurrent launch lowers the limit another one needs
    if (status == hipSuccess)
        status = hipFuncSetAttribute(kernel, hipFuncAttributeMaxDynamicSharedMemorySize,
                                     limit - (int)attributes.sharedSizeBytes);
    nk_device_leave_rocm_(caller);
    return status == hipSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Launches @p blocks blocks of @p threads running @p kernel on @p stream, its arguments passed by
 *  address. The runtime's own error stays readable through @c hipGetLastError. */
NUMKONG_INLINE nk_status_t nk_launch_rocm_(void const *kernel, nk_size_t blocks, unsigned threads, void **arguments,
                                           nk_size_t shared_bytes, nk_stream_t stream) {
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = 1, grid.z = 1;
    block.x = threads, block.y = 1, block.z = 1;
    hipError_t const status = hipLaunchKernel(kernel, grid, block, arguments, shared_bytes, (hipStream_t)stream);
    nk_device_leave_rocm_(caller);
    return status == hipSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Blocks of @p threads running @p kernel , each with @p shared_bytes of shared memory, that stay
 *  resident at once across the current device. */
NUMKONG_INLINE nk_status_t nk_resident_blocks_rocm_(void const *kernel, unsigned threads, nk_size_t shared_bytes,
                                                    nk_size_t *blocks) {
    int device = 0, multiprocessors = 0, per_multiprocessor = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&multiprocessors, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor, kernel, (int)threads, shared_bytes) !=
            hipSuccess)
        return nk_device_code_mismatch_k;
    *blocks = (nk_size_t)multiprocessors * (nk_size_t)per_multiprocessor;
    return nk_success_k;
}

/**
 *  @brief Launches as many blocks of @p kernel as stay resident across the current device, at most
 *      @p blocks_wanted, passing the one argument struct at @p arguments by value.
 *  @param[in] shared_bytes Dynamic shared memory of this launch.
 */
NUMKONG_INLINE nk_status_t nk_launch_resident_rocm_(void const *kernel, unsigned threads, nk_size_t shared_bytes,
                                                    nk_size_t blocks_wanted, void *arguments, nk_stream_t stream) {
    nk_status_t const raised = shared_bytes ? nk_kernel_shared_ceiling_rocm_(kernel, stream) : nk_success_k;
    if (raised != nk_success_k) return raised;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    nk_size_t resident = 0;
    nk_status_t const queried = nk_resident_blocks_rocm_(kernel, threads, shared_bytes, &resident);
    if (queried != nk_success_k) {
        nk_device_leave_rocm_(caller);
        return queried;
    }
    nk_size_t const blocks = resident < blocks_wanted ? resident : blocks_wanted;
    void *launch_arguments[1];
    launch_arguments[0] = arguments;
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = 1, grid.z = 1;
    block.x = threads, block.y = 1, block.z = 1;
    hipError_t const status = blocks ? hipLaunchKernel(kernel, grid, block, launch_arguments, shared_bytes,
                                                       (hipStream_t)stream)
                                     : hipErrorInvalidConfiguration;
    nk_device_leave_rocm_(caller);
    return status == hipSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Launches as many blocks of @p threads running @p kernel as stay resident on the stream's device,
 *  all at once, as the blocks of a team spin on each other and need forward progress, passing the
 *  one argument struct at @p arguments by value. */
NUMKONG_INLINE nk_status_t nk_launch_cooperative_rocm_(void const *kernel, unsigned threads, nk_size_t shared_bytes,
                                                       void *arguments, nk_stream_t stream) {
    nk_status_t const raised = shared_bytes ? nk_kernel_shared_ceiling_rocm_(kernel, stream) : nk_success_k;
    if (raised != nk_success_k) return raised;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    nk_size_t resident = 0;
    nk_status_t const queried = nk_resident_blocks_rocm_(kernel, threads, shared_bytes, &resident);
    if (queried != nk_success_k) {
        nk_device_leave_rocm_(caller);
        return queried;
    }
    void *launch_arguments[1];
    launch_arguments[0] = arguments;
    dim3 grid, block;
    grid.x = (unsigned)resident, grid.y = 1, grid.z = 1;
    block.x = threads, block.y = 1, block.z = 1;
    hipError_t const status = grid.x ? hipLaunchCooperativeKernel(kernel, grid, block, launch_arguments,
                                                                  (uint32_t)shared_bytes, (hipStream_t)stream)
                                     : hipErrorInvalidConfiguration;
    nk_device_leave_rocm_(caller);
    return status == hipSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Whether @p address lies in a virtual-memory range another device owns that @p device may read
 *  and write, as @c hipMemSetAccess grants for peer views. */
NUMKONG_INLINE int nk_mapped_read_write_rocm_(void const *address, int device) {
    unsigned long long flags = 0;
    hipMemLocation location;
    location.type = hipMemLocationTypeDevice, location.id = device;
    return hipMemGetAccess(&flags, &location, (void *)address) == hipSuccess && flags == hipMemAccessFlagsProtReadWrite;
}

/** Accepts @p address when the current device addresses it: managed memory, its own allocation, a
 *  peer's virtual-memory range mapped read-write for it, or registered host memory it reads over
 *  the bus, whose device address the driver reports. */
NUMKONG_INLINE int nk_address_accessible_rocm_(void const *address) {
    int device = 0;
    hipPointerAttribute_t attributes;
    if (hipPointerGetAttributes(&attributes, address) != hipSuccess || hipGetDevice(&device) != hipSuccess) return 0;
    if (attributes.isManaged || attributes.type == hipMemoryTypeManaged) return 1;
    if (attributes.type == hipMemoryTypeHost) return attributes.devicePointer != NUMKONG_NULL;
    if (attributes.type != hipMemoryTypeDevice) return 0;
    return attributes.device == device || nk_mapped_read_write_rocm_(address, device);
}

/** Whether the current device reaches both ends of @p bytes at @p pointer, or nothing to reach. */
NUMKONG_INLINE int nk_memory_accessible_rocm_(void const *pointer, nk_size_t bytes) {
    return !bytes || (nk_address_accessible_rocm_(pointer) &&
                      nk_address_accessible_rocm_((unsigned char const *)pointer + bytes - 1));
}

/** Reads @p attribute of the stream's device into @p value. */
NUMKONG_INLINE nk_status_t nk_device_attribute_rocm_(hipDeviceAttribute_t attribute, int *value, nk_stream_t stream) {
    int device = 0;
    if (nk_stream_device_rocm_(stream, &device) != hipSuccess) return nk_device_code_mismatch_k;
    return hipDeviceGetAttribute(value, attribute, device) == hipSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Copies @p bytes from the device back to @p host once everything queued on @p stream is done.
 *  Refuses a capturing stream before touching it, as the synchronization would void the capture. */
NUMKONG_INLINE nk_status_t nk_read_rocm_(void *host, void const *device, nk_size_t bytes, nk_stream_t stream) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing((hipStream_t)stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone)
        return nk_device_code_mismatch_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    hipError_t status = hipMemcpyAsync(host, device, bytes, hipMemcpyDeviceToHost, (hipStream_t)stream);
    if (status == hipSuccess) status = hipStreamSynchronize((hipStream_t)stream);
    nk_device_leave_rocm_(caller);
    return status == hipSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Queues a copy of @p bytes from @p source to @p target on @p stream, either end on the host or
 *  the device, which the runtime tells apart by address. */
NUMKONG_INLINE nk_status_t nk_memory_copy_rocm_(void *target, void const *source, nk_size_t bytes, nk_stream_t stream) {
    if (!bytes) return nk_success_k;
    if (!target || !source) return nk_device_memory_mismatch_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    hipError_t const status = hipMemcpyAsync(target, source, bytes, hipMemcpyDefault, (hipStream_t)stream);
    nk_device_leave_rocm_(caller);
    return status == hipSuccess             ? nk_success_k
           : status == hipErrorInvalidValue ? nk_device_memory_mismatch_k
                                            : nk_device_code_mismatch_k;
}

/** Allocates @p bytes of managed memory on the device of @p stream, the current one for a null
 *  stream, leaving the caller's current device as it was. */
NUMKONG_INLINE nk_status_t nk_memory_allocate_unified_rocm_(nk_size_t bytes, void **pointer, nk_stream_t stream) {
    *pointer = NUMKONG_NULL;
    if (!bytes) return nk_success_k;
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    hipError_t const allocated = hipMallocManaged(pointer, bytes, hipMemAttachGlobal);
    nk_device_leave_rocm_(caller);
    if (allocated == hipSuccess) return nk_success_k;
    *pointer = NUMKONG_NULL;
    return nk_bad_alloc_k;
}

/** Waits for everything queued on @p stream. */
NUMKONG_INLINE nk_status_t nk_stream_synchronize_rocm_(nk_stream_t stream) {
    int caller = 0;
    nk_status_t const entered = nk_device_enter_rocm_(stream, &caller);
    if (entered != nk_success_k) return entered;
    hipError_t const status = hipStreamSynchronize((hipStream_t)stream);
    nk_device_leave_rocm_(caller);
    return status == hipSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

/** Makes current the device that owns @p pointer, so a block outlives its stream, setting @p caller
 *  to the one to restore. Answers zero, changing nothing, for a pointer the driver doesn't know. */
NUMKONG_INLINE int nk_free_enter_rocm_(void const *pointer, int *caller) {
    hipPointerAttribute_t attributes;
    if (hipGetDevice(caller) != hipSuccess) return 0;
    if (hipPointerGetAttributes(&attributes, pointer) != hipSuccess || attributes.type == hipMemoryTypeUnregistered) {
        nk_unused_(hipGetLastError());
        return 0;
    }
    if (attributes.device >= 0) nk_unused_(hipSetDevice(attributes.device));
    return 1;
}

/** Whether @p stream is named and runs on the current device. */
NUMKONG_INLINE int nk_stream_is_current_rocm_(nk_stream_t stream) {
    int current = 0, device = 0;
    return stream && hipGetDevice(&current) == hipSuccess && nk_stream_device_rocm_(stream, &device) == hipSuccess &&
           device == current;
}

/** Waits for the work queued on @p stream, whose caller joined every other one, then for everything
 *  the current device, which holds the block, runs unless @p stream runs there. */
NUMKONG_INLINE nk_status_t nk_free_wait_rocm_(nk_stream_t stream) {
    nk_status_t const status = stream ? nk_stream_synchronize_rocm_(stream) : nk_success_k;
    if (nk_stream_is_current_rocm_(stream)) return status;
    return hipDeviceSynchronize() == hipSuccess ? status : nk_device_code_mismatch_k;
}

/** Frees a pool's block behind the work queued on @p stream, without waiting, when it runs on the
 *  current device, or after @ref nk_free_wait_rocm_, which keeps the block when refused. Both hand
 *  it back to the pool, as @c hipFree returns its pages to the system. */
NUMKONG_INLINE void nk_free_ordered_rocm_(void *pointer, nk_stream_t stream) {
    if (nk_stream_is_current_rocm_(stream)) nk_unused_(hipFreeAsync(pointer, (hipStream_t)stream));
    else if (nk_free_wait_rocm_(stream) == nk_success_k) nk_unused_(hipFreeAsync(pointer, hipStreamLegacy));
}

/** Frees a block of @ref nk_memory_allocate_unified_rocm_ after @ref nk_free_wait_rocm_, even when
 *  that wait is refused. */
NUMKONG_INLINE void nk_memory_free_unified_rocm_(void *pointer, nk_stream_t stream) {
    int caller = 0;
    if (!pointer || !nk_free_enter_rocm_(pointer, &caller)) return;
    nk_unused_(nk_free_wait_rocm_(stream));
    nk_unused_(hipFree(pointer));
    nk_device_leave_rocm_(caller);
}

/** How many ROCm devices the runtime sees, or zero. */
NUMKONG_INLINE nk_size_t nk_count_devices_rocm_(void) {
    int count = 0;
    return hipGetDeviceCount(&count) == hipSuccess ? (nk_size_t)count : 0;
}

/** The capabilities ROCm device @p ordinal runs, by the runtime's own ordinal. */
NUMKONG_INLINE nk_status_t nk_capabilities_detected_rocm_(nk_size_t ordinal, nk_capability_t *capabilities) {
    *capabilities = 0;
    if (ordinal >= nk_count_devices_rocm_()) return nk_missing_gpu_k;
    hipDeviceProp_t properties;
    if (hipGetDeviceProperties(&properties, (int)ordinal) != hipSuccess) return nk_device_code_mismatch_k;
    char const *const name = properties.gcnArchName;
    nk_capability_t detected = nk_cap_rocm_k;
    if (strncmp(name, "gfx942", 6) == 0 || strncmp(name, "gfx950", 6) == 0) detected |= nk_cap_cdna3_k;
    if (strncmp(name, "gfx950", 6) == 0) detected |= nk_cap_cdna4_k;
    if (strncmp(name, "gfx1250", 7) == 0 || strncmp(name, "gfx1251", 7) == 0) detected |= nk_cap_cdna5_k;
    *capabilities = detected;
    return nk_success_k;
}

/** Creates a stream on ROCm device @p ordinal, leaving the caller's current device as it was. */
NUMKONG_INLINE nk_status_t nk_stream_init_rocm_(nk_size_t ordinal, nk_stream_t *stream) {
    *stream = NUMKONG_NULL;
    if (ordinal >= nk_count_devices_rocm_()) return nk_missing_gpu_k;
    int caller = 0;
    hipStream_t created = 0;
    if (hipGetDevice(&caller) != hipSuccess || hipSetDevice((int)ordinal) != hipSuccess) return nk_missing_gpu_k;
    hipError_t const error = hipStreamCreate(&created);
    nk_unused_(hipSetDevice(caller));
    if (error != hipSuccess) return nk_bad_alloc_k;
    *stream = (nk_stream_t)created;
    return nk_success_k;
}

/** Destroys @p stream once the work queued on it completes; a null stream is the default one. */
NUMKONG_INLINE void nk_stream_free_rocm_(nk_stream_t stream) {
    int caller = 0;
    if (!stream || nk_device_enter_rocm_(stream, &caller) != nk_success_k) return;
    nk_unused_(hipStreamDestroy((hipStream_t)stream));
    nk_device_leave_rocm_(caller);
}

NUMKONG_INLINE void *nk_allocate_unified_rocm_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(handle);
    void *pointer = NUMKONG_NULL;
    nk_unused_(nk_memory_allocate_unified_rocm_(bytes, &pointer, stream));
    return pointer;
}

NUMKONG_INLINE void *nk_allocate_device_rocm_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(handle);
    void *pointer = NUMKONG_NULL;
    if (!bytes) return NUMKONG_NULL;
    int caller = 0;
    if (nk_device_enter_rocm_(stream, &caller) != nk_success_k) return NUMKONG_NULL;
    if (hipMallocAsync(&pointer, bytes, (hipStream_t)stream) != hipSuccess) pointer = NUMKONG_NULL;
    nk_device_leave_rocm_(caller);
    return pointer;
}

NUMKONG_INLINE void *nk_allocate_pinned_rocm_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(handle);
    void *pointer = NUMKONG_NULL;
    if (!bytes) return NUMKONG_NULL;
    int caller = 0;
    if (nk_device_enter_rocm_(stream, &caller) != nk_success_k) return NUMKONG_NULL;
    if (hipHostMalloc(&pointer, bytes, hipHostMallocDefault) != hipSuccess) pointer = NUMKONG_NULL;
    nk_device_leave_rocm_(caller);
    return pointer;
}

NUMKONG_INLINE void nk_free_device_rocm_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(handle);
    int caller = 0;
    if (!pointer) return;
    // The driver doesn't know a block a capturing graph allocated, so its stream names the device
    if (!nk_free_enter_rocm_(pointer, &caller) && nk_device_enter_rocm_(stream, &caller) != nk_success_k) return;
    nk_free_ordered_rocm_(pointer, stream);
    nk_device_leave_rocm_(caller);
}

NUMKONG_INLINE void nk_free_pinned_rocm_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(handle);
    int caller = 0;
    if (!pointer || !nk_free_enter_rocm_(pointer, &caller)) return;
    nk_unused_(nk_free_wait_rocm_(stream));
    nk_unused_(hipHostFree(pointer));
    nk_device_leave_rocm_(caller);
}

NUMKONG_INLINE void nk_free_unified_rocm_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(bytes), nk_unused_(handle);
    nk_memory_free_unified_rocm_(pointer, stream);
}

NUMKONG_INLINE nk_status_t nk_allocator_init_unified_rocm_(nk_allocator_t *allocator) {
    allocator->allocate = nk_allocate_unified_rocm_;
    allocator->free = nk_free_unified_rocm_;
    allocator->handle = NUMKONG_NULL;
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_allocator_init_device_rocm_(nk_allocator_t *allocator) {
    allocator->allocate = nk_allocate_device_rocm_;
    allocator->free = nk_free_device_rocm_;
    allocator->handle = NUMKONG_NULL;
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_allocator_init_pinned_rocm_(nk_allocator_t *allocator) {
    allocator->allocate = nk_allocate_pinned_rocm_;
    allocator->free = nk_free_pinned_rocm_;
    allocator->handle = NUMKONG_NULL;
    return nk_success_k;
}

#pragma region Device Primitives

/** Lanes of a wavefront, 64 on CDNA and 32 on RDNA and MI400, which a build spanning both only
 *  learns per device pass. */
NUMKONG_DEVICE unsigned nk_warp_lanes_rocm_(void) { return __builtin_amdgcn_wavefrontsize(); }

/** Lane <tt>lane ^ offset</tt>'s @p value, from across the whole wavefront, where offsets below 32 stay
 *  inside each half of a 64-lane one. */
NUMKONG_DEVICE nk_u32_t nk_shuffle_xor_u32_rocm_(nk_u32_t value, unsigned offset) { return __shfl_xor(value, offset); }
NUMKONG_DEVICE nk_i32_t nk_shuffle_xor_i32_rocm_(nk_i32_t value, unsigned offset) { return __shfl_xor(value, offset); }
NUMKONG_DEVICE nk_u64_t nk_shuffle_xor_u64_rocm_(nk_u64_t value, unsigned offset) {
    return __shfl_xor((unsigned long long)value, offset);
}
NUMKONG_DEVICE nk_f32_t nk_shuffle_xor_f32_rocm_(nk_f32_t value, unsigned offset) { return __shfl_xor(value, offset); }
NUMKONG_DEVICE nk_f64_t nk_shuffle_xor_f64_rocm_(nk_f64_t value, unsigned offset) { return __shfl_xor(value, offset); }

/** Lane <tt>lane - offset</tt>'s @p value within each group of 32 lanes, a lane's own below @p offset. */
NUMKONG_DEVICE nk_u64_t nk_shuffle_up_u64_rocm_(nk_u64_t value, unsigned offset) {
    return __shfl_up((unsigned long long)value, offset, 32);
}

/** Steps of a scan across the groups of 32 lanes @c nk_shuffle_up_u64_rocm_ shuffles within. */
enum { nk_shuffle_up_lanes_log2_rocm_k = 5 };

/** The barrier of a warp's lanes: a workgroup fence ordering their writes to shared and global
 *  memory, as the lanes of a wave run in step, without waiting on the other half of a wave64. */
NUMKONG_DEVICE void nk_warp_sync_rocm_(void) { __threadfence_block(); }

/*  Arithmetic rounded one operation at a time, which HIP-Clang never contracts into an FMA that
 *  would break compensated sums' error terms, as its own @c __dmul_rn may be. */
NUMKONG_DEVICE nk_f64_t nk_f64_add_rn_rocm_(nk_f64_t a, nk_f64_t b) {
#pragma clang fp contract(off)
    return a + b;
}
NUMKONG_DEVICE nk_f64_t nk_f64_sub_rn_rocm_(nk_f64_t a, nk_f64_t b) {
#pragma clang fp contract(off)
    return a - b;
}

/** Rounds a Dot2 sum, dropping the compensation where subtracting infinities made it NaN. */
NUMKONG_DEVICE nk_f64_t nk_f64_compensated_sum_rocm_(nk_f64_t sum, nk_f64_t compensation) {
    nk_f64_t const total = nk_f64_add_rn_rocm_(sum, compensation);
    nk_u64_t const magnitude = (nk_u64_t)__double_as_longlong(total) & 0x7FFFFFFFFFFFFFFFull;
    return magnitude > 0x7FF0000000000000ull ? sum : total;
}

NUMKONG_DEVICE nk_f64_t nk_f64_mul_rn_rocm_(nk_f64_t a, nk_f64_t b) {
#pragma clang fp contract(off)
    return a * b;
}
NUMKONG_DEVICE nk_f32_t nk_f32_mul_rn_rocm_(nk_f32_t a, nk_f32_t b) {
#pragma clang fp contract(off)
    return a * b;
}
NUMKONG_DEVICE nk_f32_t nk_f32_add_rn_rocm_(nk_f32_t a, nk_f32_t b) {
#pragma clang fp contract(off)
    return a + b;
}
NUMKONG_DEVICE nk_f32_t nk_f32_sub_rn_rocm_(nk_f32_t a, nk_f32_t b) {
#pragma clang fp contract(off)
    return a - b;
}

/*  Quotients, roots and fused products round once in HIP's own intrinsics, with nothing to fuse. */
NUMKONG_DEVICE nk_f64_t nk_f64_div_rn_rocm_(nk_f64_t a, nk_f64_t b) { return __ddiv_rn(a, b); }
NUMKONG_DEVICE nk_f64_t nk_f64_sqrt_rn_rocm_(nk_f64_t a) { return __dsqrt_rn(a); }
NUMKONG_DEVICE nk_f32_t nk_f32_sqrt_rn_rocm_(nk_f32_t a) { return __fsqrt_rn(a); }
NUMKONG_DEVICE nk_f32_t nk_f32_fma_rn_rocm_(nk_f32_t a, nk_f32_t b, nk_f32_t c) { return __fmaf_rn(a, b, c); }

/** Reciprocal square root as @c nk_rsqrt_f64_serial_ seeds and refines it, each Newton step's
 *  products and difference rounding on their own as they do there. */
NUMKONG_DEVICE nk_f64_t nk_rsqrt_f64_rocm_(nk_f64_t number) {
#pragma clang fp contract(off)
    nk_u64_t bits = (nk_u64_t)__double_as_longlong(number);
    nk_u64_t const result_mask = (nk_u64_t)0 - (bits != 0x7FF0000000000000ULL);
    int const subnormal = bits - 1 < 0x000FFFFFFFFFFFFFULL;
    number = (number == NUMKONG_F64_INF ? 1.0 : number) * (subnormal ? 0x1p54 : 1.0);
    bits = 0x5FE6EB50C7B537A9ULL - ((nk_u64_t)__double_as_longlong(number) >> 1);
    nk_f64_t y = __longlong_as_double((long long)bits);
    for (int refinement = 0; refinement != 4; ++refinement) {
        nk_f64_t const half_number_y_squared = 0.5 * number * y * y;
        y = y * (1.5 - half_number_y_squared);
    }
    bits = (nk_u64_t)__double_as_longlong(subnormal ? 0x1p27 : 1.0) & result_mask;
    return y * __longlong_as_double((long long)bits);
}

/** Adds @p a × @p b into the Dot2 pair, as @c nk_dot2_f64_serial_ does. */
NUMKONG_DEVICE void nk_dot2_f64_rocm_(nk_f64_t *sum, nk_f64_t *compensation, nk_f64_t a, nk_f64_t b) {
#pragma clang fp contract(off)
    nk_f64_t const product = a * b;
    nk_f64_t const product_error = __fma_rn(a, b, -product);
    nk_f64_t const running_sum = *sum + product;
    nk_f64_t const recovered_addend = running_sum - *sum;
    nk_f64_t const sum_error = (*sum - (running_sum - recovered_addend)) + (product - recovered_addend);
    *sum = running_sum;
    *compensation += sum_error + product_error;
}
nk_define_roots_simt_(f64, rocm, NUMKONG_F64_INF)

/** 2^x through @c exp2f , and 0 for −∞. */
NUMKONG_DEVICE nk_f32_t nk_f32_exp2_rocm_(nk_f32_t exponent) { return exp2f(exponent); }

#pragma endregion Device Primitives

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_ROCM_CUH
