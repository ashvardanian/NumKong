/**
 *  @file include/numkong/metal.h
 *  @author Ash Vardanian
 *  @date September 24, 2026
 *  @brief The Metal runtime every Apple GPU kernel runs on: one context per device, holding its
 *      default queue, the memory both sides address, and the work committed to each stream.
 *
 *  The @c stream every dispatch point takes on Apple GPUs is an @c id<MTLCommandQueue>, or null for
 *  the library's own queue on the system default device. Each call encodes one command buffer,
 *  commits it and returns, and @c nk_stream_synchronize_metal waits for those of one stream.
 *
 *  A shared Metal buffer's host address is never its GPU address, so a kernel cannot be handed a
 *  host pointer the way a CUDA kernel is handed a managed one. Memory from
 *  @c nk_memory_allocate_unified_metal is the device-reachable kind: the device's context records
 *  every block it hands out, and a launch resolves each pointer to its block and an offset in it.
 *  Encoders live on each caller's stack and the context sits behind a lock, so any number of
 *  threads may encode into any queues.
 *
 *  Written in C, as every GPU header in this library is. Metal's API is Objective-C, reached here
 *  through @c objc_msgSend cast to each call's exact prototype, so no Objective-C translation unit
 *  is needed and a C or C++ caller links against Metal and Foundation, plus IOKit and
 *  CoreFoundation on macOS for the GPU core count.
 */
#ifndef NUMKONG_METAL_H
#define NUMKONG_METAL_H

#include "numkong/types.h"        // `nk_size_t`, `NUMKONG_ARCH_METAL_`
#include "numkong/capabilities.h" // `nk_cap_metal_k`, `nk_capability_t`

/** The threads a GPU core of an Apple family keeps live, as CUDA's maxThreadsPerMultiProcessor. */
typedef struct {
    nk_size_t family, threads;
} nk_core_limits_metal_t;

/** Per-core limits by family, newest first, the last serving every older family. */
static nk_core_limits_metal_t const nk_core_limits_metal_[] = {
    {1010, 2048}, // `MTLGPUFamilyApple10`: counted on an M5 Pro as live threadgroups times their threads
    {1009, 2048}, // `MTLGPUFamilyApple9`: carried from Apple10
};

/** The threads a GPU core of Apple @p family keeps live, an older family reading the oldest row,
 *  for a caller that probes its device's family itself. */
NUMKONG_INLINE nk_size_t nk_core_threads_metal_(nk_size_t family) {
    nk_core_limits_metal_t const *limits = nk_core_limits_metal_;
    nk_core_limits_metal_t const *const oldest = limits + sizeof(nk_core_limits_metal_) / sizeof(*limits) - 1;
    while (limits != oldest && family < limits->family) ++limits;
    return limits->threads;
}

#if NUMKONG_ARCH_METAL_
#include <TargetConditionals.h> // `TARGET_OS_OSX`
#include <os/lock.h>            // `os_unfair_lock`
#include <objc/message.h>       // `objc_msgSend`
#include <objc/runtime.h>       // `sel_registerName`, `objc_getClass`
#include <stdlib.h>             // `malloc`, `realloc`, `free`
#include <string.h>             // `strcmp`, `memcpy`, `memmove`
#if TARGET_OS_OSX
#include <CoreFoundation/CoreFoundation.h> // `CFNumberGetValue`
#include <IOKit/IOKitLib.h>                // `IORegistryEntrySearchCFProperty`
#endif

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Runtime

/** A launch extent, laid out as @c MTLSize so it passes to Metal by value. */
typedef struct {
    nk_size_t width, height, depth;
} nk_metal_size_t;

/** @c MTLCreateSystemDefaultDevice, renamed so Objective-C units
 *  may include <tt>\<Metal/Metal.h\></tt>. */
typedef void *nk_metal_device_factory_t(void);
nk_metal_device_factory_t nk_default_device_metal_ __asm__("_MTLCreateSystemDefaultDevice");
#if TARGET_OS_OSX

/** @c MTLCopyAllDevices, renamed the same way; only macOS lists more than the default device. */
nk_metal_device_factory_t nk_all_devices_metal_ __asm__("_MTLCopyAllDevices");
#endif
void *objc_autoreleasePoolPush(void);
void objc_autoreleasePoolPop(void *pool);

NUMKONG_INLINE void *nk_class_metal_(char const *name) { return (void *)objc_getClass(name); }
NUMKONG_INLINE void *nk_get_metal_(void *object, char const *selector) {
    return ((void *(*)(void *, SEL))objc_msgSend)(object, sel_registerName(selector));
}
NUMKONG_INLINE void nk_do_metal_(void *object, char const *selector) {
    ((void (*)(void *, SEL))objc_msgSend)(object, sel_registerName(selector));
}
NUMKONG_INLINE nk_size_t nk_count_metal_(void *object, char const *selector) {
    return ((nk_size_t (*)(void *, SEL))objc_msgSend)(object, sel_registerName(selector));
}
NUMKONG_INLINE void *nk_string_metal_(char const *text) {
    return ((void *(*)(void *, SEL, char const *))objc_msgSend)(nk_class_metal_("NSString"),
                                                                sel_registerName("stringWithUTF8String:"), text);
}

/** @c MTLLanguageVersion4_0, the first with tensor operations, which every Apple GPU runs from
 *  macOS 26. */
#define NUMKONG_METAL_LANGUAGE_4_0_ ((4u << 16) | 0u)

/** @c MTLMathModeSafe: no unsafe floating-point optimizations, though contraction still needs
 *  @c fp contract(off). */
#define NUMKONG_METAL_MATH_MODE_SAFE_ 0

/** @c MTLMathFloatingPointFunctionsPrecise: the precise library functions, unless a kernel names
 *  @c fast::. */
#define NUMKONG_METAL_MATH_FUNCTIONS_PRECISE_ 1

/** How many Metal devices the system lists: every GPU on macOS, the default one elsewhere. */
NUMKONG_INLINE nk_size_t nk_list_devices_metal_(void) {
#if TARGET_OS_OSX
    void *const devices = nk_all_devices_metal_();
    if (!devices) return 0;
    nk_size_t const count = nk_count_metal_(devices, "count");
    nk_do_metal_(devices, "release");
    return count;
#else
    void *const device = nk_default_device_metal_();
    if (!device) return 0;
    nk_do_metal_(device, "release");
    return 1;
#endif
}

/** The Metal device at @p index of the system's list, retained, or null past its end. */
NUMKONG_INLINE void *nk_device_metal_(nk_size_t index) {
#if TARGET_OS_OSX
    void *const devices = nk_all_devices_metal_();
    if (!devices) return NULL;
    void *device = NULL;
    if (index < nk_count_metal_(devices, "count")) {
        device = ((void *(*)(void *, SEL, nk_size_t))objc_msgSend)(devices, sel_registerName("objectAtIndex:"), index);
        nk_do_metal_(device, "retain");
    }
    nk_do_metal_(devices, "release");
    return device;
#else
    return index == 0 ? nk_default_device_metal_() : NULL;
#endif
}

#pragma endregion Runtime

#pragma region Context

/** One block the unified allocator handed out: its shared buffer and the host bytes it spans. */
typedef struct {
    void *buffer;
    char *host;
    nk_size_t bytes;
} nk_metal_block_t;

/** A compiled entry point and the source library it shares with other pipelines. */
typedef struct {
    char const *source, *name;
    nk_size_t language_version;
    void *library, *pipeline;
} nk_metal_pipeline_t;

/** Retained command buffers for one queue, in submission order. */
typedef struct {
    void *queue;
    void **commands;
    nk_size_t commands_count, commands_capacity, waiters;
} nk_metal_pending_t;

/** Per-device allocations, pending work, and compiled kernels, guarded by one lock, beside the
 *  device's GPU core count. */
typedef struct {
    void *device, *queue;
    nk_size_t cores;
    os_unfair_lock lock;
    nk_metal_block_t *blocks;
    nk_size_t blocks_count, blocks_capacity;
    nk_metal_pending_t *pending;
    nk_size_t pending_count, pending_capacity;
    nk_metal_pipeline_t *pipelines;
    nk_size_t pipelines_count, pipelines_capacity;
} nk_metal_context_t;

/** The retained objects used to encode one call. */
typedef struct {
    nk_metal_context_t *context;
    void *queue, *commands, *encoder;
} nk_metal_call_t;

enum { nk_metal_contexts_max_k = 8 };

/** The fewest GPU cores of any Apple device that runs Metal 3, the A13. */
enum { nk_cores_min_metal_k = 4 };

/** The device contexts and the lock guarding their initialization. */
NUMKONG_API nk_metal_context_t *nk_contexts_metal_(os_unfair_lock_t *contexts_lock);

#if NUMKONG_HEADER_ONLY
NUMKONG_API nk_metal_context_t *nk_contexts_metal_(os_unfair_lock_t *contexts_lock) {
    static nk_metal_context_t contexts[nk_metal_contexts_max_k];
    static os_unfair_lock lock;
    *contexts_lock = &lock;
    return contexts;
}
#endif

/** The context of the device @p stream belongs to, of the system default device for a null one, or
 *  null without a GPU or past the 8 devices it keeps. */
NUMKONG_INLINE nk_metal_context_t *nk_context_metal_(nk_stream_t stream);

/** @p items with room for one past @p count of @p size bytes each, grown twofold from 16, or null
 *  leaving @p items as they were. */
NUMKONG_INLINE void *nk_reserve_metal_(void *items, nk_size_t count, nk_size_t *capacity, nk_size_t size) {
    if (count < *capacity) return items;
    if (*capacity > ((nk_size_t)-1) / 2) return NULL;
    nk_size_t const grown_capacity = *capacity ? *capacity * 2 : 16;
    if (!size || grown_capacity > ((nk_size_t)-1) / size) return NULL;
    void *const grown = realloc(items, grown_capacity * size);
    if (grown) *capacity = grown_capacity;
    return grown;
}

/** The committed work of @p queue in @p context, or null if it has none; called under the lock. */
NUMKONG_INLINE nk_metal_pending_t *nk_pending_metal_(nk_metal_context_t *context, void *queue) {
    for (nk_size_t index = 0; index != context->pending_count; ++index)
        if (context->pending[index].queue == queue) return &context->pending[index];
    return NULL;
}

/** Opens @p call on @p stream: its device's context and the queue it names. */
NUMKONG_INLINE nk_status_t nk_enter_metal_(nk_stream_t stream, nk_metal_call_t *call) {
    call->queue = NULL, call->commands = NULL, call->encoder = NULL;
    call->context = nk_context_metal_(stream);
    if (!call->context) return nk_missing_gpu_k;
    call->queue = nk_get_metal_(stream ? stream : call->context->queue, "retain");
    void *const pool = objc_autoreleasePoolPush();
    call->commands = nk_get_metal_(nk_get_metal_(call->queue, "commandBuffer"), "retain");
    if (call->commands) call->encoder = nk_get_metal_(nk_get_metal_(call->commands, "computeCommandEncoder"), "retain");
    objc_autoreleasePoolPop(pool);
    if (!call->encoder) {
        if (call->commands) nk_do_metal_(call->commands, "release");
        nk_do_metal_(call->queue, "release");
        call->queue = NULL, call->commands = NULL;
        return nk_device_code_mismatch_k;
    }
    return nk_success_k;
}

/**
 *  @brief Finds and retains the allocation holding @p pointer for @p call.
 *  @return The block's @c id<MTLBuffer>, or null when @p pointer lies outside every block.
 */
NUMKONG_INLINE void *nk_resolve_metal_(nk_metal_call_t *call, void const *pointer, nk_size_t bytes, nk_size_t *offset) {
    nk_metal_context_t *const context = call->context;
    nk_size_t const address = (nk_size_t)pointer;
    void *buffer = NULL;
    os_unfair_lock_lock(&context->lock);
    nk_size_t low = 0, high = context->blocks_count;
    while (low < high) {
        nk_size_t const middle = low + (high - low) / 2;
        if ((nk_size_t)context->blocks[middle].host <= address) low = middle + 1;
        else high = middle;
    }
    nk_metal_block_t const *const block = low ? context->blocks + low - 1 : NULL;
    nk_size_t const displacement = block ? address - (nk_size_t)block->host : 0;
    if (block && displacement <= block->bytes && bytes <= block->bytes - displacement) {
        buffer = block->buffer, *offset = displacement;
        // The command buffer retains the resource before the registry lock is released.
        ((void (*)(void *, SEL, void *, nk_size_t))objc_msgSend)(call->encoder, sel_registerName("useResource:usage:"),
                                                                 buffer, 3);
    }
    os_unfair_lock_unlock(&context->lock);
    return buffer;
}

NUMKONG_INLINE nk_status_t nk_abort_metal_(nk_metal_call_t *call, nk_status_t status) {
    if (call->encoder) nk_do_metal_(call->encoder, "endEncoding"), nk_do_metal_(call->encoder, "release");
    if (call->commands) nk_do_metal_(call->commands, "release");
    if (call->queue) nk_do_metal_(call->queue, "release");
    call->queue = NULL, call->commands = NULL, call->encoder = NULL;
    return status;
}

/**
 *  @brief Kernel @p name's pipeline from the library built out of @p source, built on first use.
 *  @param[in] language_version An @c MTLLanguageVersion, like <tt>(4 << 16) | 0</tt> for Metal 4.0.
 *  @return The pipeline, or null when it fails to build.
 */
NUMKONG_INLINE void *nk_pipeline_metal_(nk_metal_context_t *context, char const *source, char const *name,
                                        nk_size_t language_version) {
    void *library = NULL, *pipeline = NULL;
    os_unfair_lock_lock(&context->lock);
    for (nk_size_t index = 0; index != context->pipelines_count; ++index) {
        nk_metal_pipeline_t const *const entry = context->pipelines + index;
        if (entry->source != source || entry->language_version != language_version) continue;
        library = entry->library;
        if (strcmp(entry->name, name)) continue;
        pipeline = entry->pipeline;
        os_unfair_lock_unlock(&context->lock);
        return pipeline;
    }
    // Equal sources embedded by different tier objects share one compiled library.
    for (nk_size_t index = 0; !library && index != context->pipelines_count; ++index)
        if (context->pipelines[index].language_version == language_version &&
            !strcmp(context->pipelines[index].source, source))
            library = context->pipelines[index].library;
    for (nk_size_t index = 0; library && !pipeline && index != context->pipelines_count; ++index)
        if (context->pipelines[index].library == library && !strcmp(context->pipelines[index].name, name))
            pipeline = context->pipelines[index].pipeline;
    nk_metal_pipeline_t *const pipelines = (nk_metal_pipeline_t *)nk_reserve_metal_(
        context->pipelines, context->pipelines_count, &context->pipelines_capacity, sizeof(nk_metal_pipeline_t));
    if (!pipelines) {
        os_unfair_lock_unlock(&context->lock);
        return pipeline;
    }
    context->pipelines = pipelines;
    int const new_library = !library;
    void *const pool = objc_autoreleasePoolPush();
    if (new_library) {
        void *const options = nk_get_metal_(nk_get_metal_(nk_class_metal_("MTLCompileOptions"), "alloc"), "init");
        ((void (*)(void *, SEL, nk_size_t))objc_msgSend)(options, sel_registerName("setLanguageVersion:"),
                                                         language_version);
        ((void (*)(void *, SEL, nk_ssize_t))objc_msgSend)(options, sel_registerName("setMathMode:"),
                                                          NUMKONG_METAL_MATH_MODE_SAFE_);
        ((void (*)(void *, SEL, nk_ssize_t))objc_msgSend)(options, sel_registerName("setMathFloatingPointFunctions:"),
                                                          NUMKONG_METAL_MATH_FUNCTIONS_PRECISE_);
        void *error = NULL;
        library = ((void *(*)(void *, SEL, void *, void *, void **))objc_msgSend)(
            context->device, sel_registerName("newLibraryWithSource:options:error:"), nk_string_metal_(source), options,
            &error);
        nk_do_metal_(options, "release");
    }
    if (library && !pipeline) {
        void *const function = ((void *(*)(void *, SEL, void *))objc_msgSend)(
            library, sel_registerName("newFunctionWithName:"), nk_string_metal_(name));
        if (function) {
            void *error = NULL;
            pipeline = ((void *(*)(void *, SEL, void *, void **))objc_msgSend)(
                context->device, sel_registerName("newComputePipelineStateWithFunction:error:"), function, &error);
            nk_do_metal_(function, "release");
        }
    }
    objc_autoreleasePoolPop(pool);
    if (pipeline) {
        nk_metal_pipeline_t *const entry = context->pipelines + context->pipelines_count++;
        entry->source = source, entry->name = name, entry->language_version = language_version;
        entry->library = library, entry->pipeline = pipeline;
    }
    else if (new_library && library) nk_do_metal_(library, "release");
    os_unfair_lock_unlock(&context->lock);
    return pipeline;
}

/** Sets @p pipeline on the call's compute encoder. */
NUMKONG_INLINE void nk_encoder_metal_(nk_metal_call_t *call, void *pipeline) {
    ((void (*)(void *, SEL, void *))objc_msgSend)(call->encoder, sel_registerName("setComputePipelineState:"),
                                                  pipeline);
}

/** Binds @p buffer at @p offset to buffer slot @p index of @p encoder. */
NUMKONG_INLINE void nk_bind_metal_(void *encoder, void *buffer, nk_size_t offset, nk_size_t index) {
    ((void (*)(void *, SEL, void *, nk_size_t, nk_size_t))objc_msgSend)(
        encoder, sel_registerName("setBuffer:offset:atIndex:"), buffer, offset, index);
}

/** Copies @p bytes of @p arguments into buffer slot @p index of @p encoder. */
NUMKONG_INLINE void nk_bind_bytes_metal_(void *encoder, void const *arguments, nk_size_t bytes, nk_size_t index) {
    ((void (*)(void *, SEL, void const *, nk_size_t, nk_size_t))objc_msgSend)(
        encoder, sel_registerName("setBytes:length:atIndex:"), arguments, bytes, index);
}

/** Encodes @p groups threadgroups of @p threads each, running after what the encoder holds. */
NUMKONG_INLINE void nk_encode_dispatch_metal_(void *encoder, nk_metal_size_t groups, nk_metal_size_t threads) {
    ((void (*)(void *, SEL, nk_metal_size_t, nk_metal_size_t))objc_msgSend)(
        encoder, sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
}

/** Commits the commands of @p call, so they start running while the host moves on, as a CUDA
 *  launch does. */
NUMKONG_INLINE nk_status_t nk_commit_metal_(nk_metal_call_t *call) {
    // Committing under the lock keeps every stream's commands in their commit order
    nk_metal_context_t *const context = call->context;
    os_unfair_lock_lock(&context->lock);
    nk_metal_pending_t *pending = nk_pending_metal_(context, call->queue);
    if (!pending) {
        nk_metal_pending_t *const grown = (nk_metal_pending_t *)nk_reserve_metal_(
            context->pending, context->pending_count, &context->pending_capacity, sizeof(nk_metal_pending_t));
        if (grown) {
            context->pending = grown, pending = &grown[context->pending_count++];
            memset(pending, 0, sizeof(*pending));
            pending->queue = nk_get_metal_(call->queue, "retain");
        }
    }
    void **const commands = pending ? (void **)nk_reserve_metal_(pending->commands, pending->commands_count,
                                                                 &pending->commands_capacity, sizeof(void *))
                                    : NULL;
    if (commands) {
        pending->commands = commands, commands[pending->commands_count++] = call->commands;
        nk_do_metal_(call->commands, "commit");
    }
    os_unfair_lock_unlock(&context->lock);
    if (commands) call->commands = NULL;
    return nk_abort_metal_(call, commands ? nk_success_k : nk_bad_alloc_k);
}

/** Dispatches @p groups threadgroups of @p threads each, then commits the call. */
NUMKONG_INLINE nk_status_t nk_dispatch_metal_(nk_metal_call_t *call, nk_metal_size_t groups, nk_metal_size_t threads) {
    nk_encode_dispatch_metal_(call->encoder, groups, threads);
    nk_do_metal_(call->encoder, "endEncoding");
    nk_do_metal_(call->encoder, "release");
    call->encoder = NULL;
    return nk_commit_metal_(call);
}

/** Encodes into @p call a copy of @p bytes from @p host to @p device in unified memory, ahead of
 *  what the call encodes next, as @c nk_memory_copy_cuda_ queues one on its stream. The bytes are
 *  staged when encoded, so keeping @p host unchanged until the work is done, as on CUDA, is more
 *  than enough. Offsets and @p bytes are multiples of 4, as Metal's buffer copies take them. */
NUMKONG_INLINE nk_status_t nk_write_metal_(nk_metal_call_t *call, void *device, void const *host, nk_size_t bytes) {
    if (!bytes) return nk_success_k;
    nk_size_t offset = 0;
    void *const target = nk_resolve_metal_(call, device, bytes, &offset);
    if (!target) return nk_device_memory_mismatch_k;
    if ((offset | bytes) & 3) return nk_misaligned_k;
    void *const staging = ((void *(*)(void *, SEL, void const *, nk_size_t, nk_size_t))objc_msgSend)(
        call->context->device, sel_registerName("newBufferWithBytes:length:options:"), host, bytes, 0);
    if (!staging) return nk_bad_alloc_k;
    nk_do_metal_(call->encoder, "endEncoding"), nk_do_metal_(call->encoder, "release");
    void *const pool = objc_autoreleasePoolPush();
    void *const blit = nk_get_metal_(call->commands, "blitCommandEncoder");
    if (blit) {
        ((void (*)(void *, SEL, void *, nk_size_t, void *, nk_size_t, nk_size_t))objc_msgSend)(
            blit, sel_registerName("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"), staging, 0, target,
            offset, bytes);
        nk_do_metal_(blit, "endEncoding");
    }
    call->encoder = nk_get_metal_(nk_get_metal_(call->commands, "computeCommandEncoder"), "retain");
    objc_autoreleasePoolPop(pool);
    nk_do_metal_(staging, "release");
    return blit && call->encoder ? nk_success_k : nk_device_code_mismatch_k;
}

/** The GPU cores of @p device from the IORegistry, or @c nk_cores_min_metal_k without a count. */
NUMKONG_INLINE nk_size_t nk_cores_metal_(void *device) {
#if TARGET_OS_OSX
    io_service_t const service = IOServiceGetMatchingService(
        0, IORegistryEntryIDMatching((uint64_t)nk_count_metal_(device, "registryID")));
    if (!service) return nk_cores_min_metal_k;
    CFTypeRef const count = IORegistryEntrySearchCFProperty(service, kIOServicePlane, CFSTR("gpu-core-count"),
                                                            kCFAllocatorDefault,
                                                            kIORegistryIterateRecursively | kIORegistryIterateParents);
    IOObjectRelease(service);
    long long cores = 0;
    if (count && CFGetTypeID(count) == CFNumberGetTypeID())
        CFNumberGetValue((CFNumberRef)count, kCFNumberLongLongType, &cores);
    if (count) CFRelease(count);
    return cores > 0 ? (nk_size_t)cores : nk_cores_min_metal_k;
#else
    nk_unused_(device);
    return nk_cores_min_metal_k;
#endif
}

/** The groups of @p threads running @p pipeline resident at once, as CUDA's SMs × blocks per SM:
 *  the GPU cores times the threadgroups of @p threads a core of the device's family keeps live. */
NUMKONG_INLINE nk_size_t nk_resident_groups_metal_(nk_metal_context_t const *context, void *pipeline,
                                                   nk_size_t threads) {
    nk_unused_(pipeline);
    SEL const supports = sel_registerName("supportsFamily:");
    nk_core_limits_metal_t const *limits = nk_core_limits_metal_;
    nk_core_limits_metal_t const *const oldest = limits + sizeof(nk_core_limits_metal_) / sizeof(*limits) - 1;
    while (limits != oldest &&
           !((signed char (*)(void *, SEL, nk_size_t))objc_msgSend)(context->device, supports, limits->family))
        ++limits;
    nk_size_t const per_core = limits->threads / threads;
    return context->cores * (per_core ? per_core : 1);
}

NUMKONG_INLINE nk_metal_context_t *nk_context_metal_(nk_stream_t stream) {
    os_unfair_lock_t contexts_lock;
    nk_metal_context_t *const contexts = nk_contexts_metal_(&contexts_lock);
    void *const device = stream ? nk_get_metal_(stream, "device") : nk_default_device_metal_();
    if (!device) return NULL;
    nk_metal_context_t *context = NULL;
    os_unfair_lock_lock(contexts_lock);
    nk_size_t index = 0;
    for (; index != nk_metal_contexts_max_k && contexts[index].device && !context; ++index)
        if (contexts[index].device == device) context = &contexts[index];
    if (!context && index != nk_metal_contexts_max_k) {
        void *const queue = nk_get_metal_(device, "newCommandQueue");
        if (queue) {
            context = &contexts[index];
            context->device = nk_get_metal_(device, "retain");
            context->queue = queue;
            context->cores = nk_cores_metal_(context->device);
        }
    }
    os_unfair_lock_unlock(contexts_lock);
    if (!stream) nk_do_metal_(device, "release");
    return context;
}

NUMKONG_INLINE nk_status_t nk_memory_allocate_unified_metal_(nk_size_t bytes, void **pointer, nk_stream_t stream) {
    *pointer = NULL;
    if (!bytes) return nk_success_k;
    nk_metal_context_t *const context = nk_context_metal_(stream);
    if (!context) return nk_missing_gpu_k;
    nk_size_t const shared_storage = 0; // `MTLResourceStorageModeShared`
    void *const buffer = ((void *(*)(void *, SEL, nk_size_t, nk_size_t))objc_msgSend)(
        context->device, sel_registerName("newBufferWithLength:options:"), bytes, shared_storage);
    if (!buffer) return nk_bad_alloc_k;
    char *const host = (char *)nk_get_metal_(buffer, "contents");
    os_unfair_lock_lock(&context->lock);
    nk_metal_block_t *const blocks = (nk_metal_block_t *)nk_reserve_metal_(
        context->blocks, context->blocks_count, &context->blocks_capacity, sizeof(nk_metal_block_t));
    if (blocks) {
        nk_size_t position = context->blocks_count;
        while (position != 0 && (nk_size_t)blocks[position - 1].host > (nk_size_t)host) --position;
        memmove(blocks + position + 1, blocks + position,
                (context->blocks_count - position) * sizeof(nk_metal_block_t));
        blocks[position].buffer = buffer, blocks[position].host = host, blocks[position].bytes = bytes;
        context->blocks = blocks, ++context->blocks_count;
    }
    os_unfair_lock_unlock(&context->lock);
    if (!blocks) {
        nk_do_metal_(buffer, "release");
        return nk_bad_alloc_k;
    }
    *pointer = host;
    return nk_success_k;
}

/** Unregisters and releases the block starting at @p pointer if @p context holds it, returning
 *  whether it does. */
NUMKONG_INLINE int nk_free_in_metal_(nk_metal_context_t *context, void *pointer) {
    os_unfair_lock_lock(&context->lock);
    nk_size_t index = 0;
    while (index != context->blocks_count && context->blocks[index].host != (char *)pointer) ++index;
    void *const buffer = index != context->blocks_count ? context->blocks[index].buffer : NULL;
    if (buffer) {
        memmove(context->blocks + index, context->blocks + index + 1,
                (context->blocks_count - index - 1) * sizeof(nk_metal_block_t));
        --context->blocks_count;
    }
    os_unfair_lock_unlock(&context->lock);
    if (buffer) nk_do_metal_(buffer, "release");
    return buffer != NULL;
}

NUMKONG_INLINE void nk_memory_free_unified_metal_(void *pointer, nk_size_t bytes, nk_stream_t stream) {
    nk_unused_(bytes);
    if (!pointer) return;
    nk_metal_context_t *const context = nk_context_metal_(stream);
    if (context && nk_free_in_metal_(context, pointer)) return;

    // A null stream may name a different device from the allocation.
    os_unfair_lock_t contexts_lock;
    nk_metal_context_t *const contexts = nk_contexts_metal_(&contexts_lock);
    nk_size_t live = 0;
    os_unfair_lock_lock(contexts_lock);
    while (live != nk_metal_contexts_max_k && contexts[live].device) ++live;
    os_unfair_lock_unlock(contexts_lock);
    for (nk_size_t index = 0; index != live; ++index)
        if (contexts + index != context && nk_free_in_metal_(contexts + index, pointer)) return;
}

NUMKONG_INLINE nk_status_t nk_stream_synchronize_metal_(nk_stream_t stream);

/** Commits on @p stream a blit of @p bytes from @p source to @p target, both inside blocks of this
 *  device, behind the work committed there before. Any other memory has no buffer to blit, and a
 *  blit takes only multiples of 4, so those copies wait for the stream, as CUDA's pageable ones. */
NUMKONG_INLINE nk_status_t nk_memory_copy_metal_(void *target, void const *source, nk_size_t bytes,
                                                 nk_stream_t stream) {
    if (!bytes) return nk_success_k;
    if (!target || !source) return nk_device_memory_mismatch_k;
    nk_metal_call_t call;
    nk_status_t const entered = nk_enter_metal_(stream, &call);
    if (entered != nk_success_k) return entered;
    nk_size_t target_offset = 0, source_offset = 0;
    void *const target_buffer = nk_resolve_metal_(&call, target, bytes, &target_offset);
    void *const source_buffer = nk_resolve_metal_(&call, source, bytes, &source_offset);
    // A range starting inside a block but running past it is no pageable memory
    if ((!target_buffer && nk_resolve_metal_(&call, target, 1, &target_offset)) ||
        (!source_buffer && nk_resolve_metal_(&call, source, 1, &source_offset)))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    if (!target_buffer || !source_buffer || (target_offset | source_offset | bytes) & 3) {
        nk_unused_(nk_abort_metal_(&call, nk_success_k));
        nk_status_t const drained = nk_stream_synchronize_metal_(stream);
        if (drained == nk_success_k) memcpy(target, source, bytes);
        return drained;
    }
    nk_do_metal_(call.encoder, "endEncoding"), nk_do_metal_(call.encoder, "release");
    call.encoder = NULL;
    void *const pool = objc_autoreleasePoolPush();
    void *const blit = nk_get_metal_(call.commands, "blitCommandEncoder");
    if (blit) {
        ((void (*)(void *, SEL, void *, nk_size_t, void *, nk_size_t, nk_size_t))objc_msgSend)(
            blit, sel_registerName("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"), source_buffer,
            source_offset, target_buffer, target_offset, bytes);
        nk_do_metal_(blit, "endEncoding");
    }
    objc_autoreleasePoolPop(pool);
    return blit ? nk_commit_metal_(&call) : nk_abort_metal_(&call, nk_device_code_mismatch_k);
}

NUMKONG_INLINE void *nk_allocate_unified_metal_(nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(handle);
    void *pointer = NUMKONG_NULL;
    nk_unused_(nk_memory_allocate_unified_metal_(bytes, &pointer, stream));
    return pointer;
}

NUMKONG_INLINE void nk_free_unified_metal_(void *pointer, nk_size_t bytes, void *handle, nk_stream_t stream) {
    nk_unused_(handle);
    nk_memory_free_unified_metal_(pointer, bytes, stream);
}

NUMKONG_INLINE nk_status_t nk_allocator_init_unified_metal_(nk_allocator_t *allocator) {
    allocator->allocate = nk_allocate_unified_metal_;
    allocator->free = nk_free_unified_metal_;
    allocator->handle = NUMKONG_NULL;
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_stream_synchronize_metal_(nk_stream_t stream) {
    nk_metal_context_t *const context = nk_context_metal_(stream);
    if (!context) return nk_missing_gpu_k;
    void *const queue = stream ? stream : context->queue;
    void **commands = NULL;
    nk_size_t commands_count = 0;
    os_unfair_lock_lock(&context->lock);
    nk_metal_pending_t *pending = nk_pending_metal_(context, queue);
    if (pending) {
        commands_count = pending->commands_count;
        if (commands_count) commands = (void **)malloc(commands_count * sizeof(void *));
        if (commands_count && !commands) {
            os_unfair_lock_unlock(&context->lock);
            return nk_bad_alloc_k;
        }
        for (nk_size_t index = 0; index != commands_count; ++index)
            commands[index] = nk_get_metal_(pending->commands[index], "retain");
        ++pending->waiters;
    }
    os_unfair_lock_unlock(&context->lock);
    if (!pending) return nk_success_k;

    nk_status_t status = nk_success_k;
    for (nk_size_t index = 0; index != commands_count; ++index) {
        nk_do_metal_(commands[index], "waitUntilCompleted");
        if (nk_count_metal_(commands[index], "status") != 4) status = nk_device_code_mismatch_k;
    }

    void *drained = NULL;
    os_unfair_lock_lock(&context->lock);
    pending = nk_pending_metal_(context, queue);
    nk_size_t completed = 0;
    // Other waiters may already have drained this snapshot; later submissions stay queued.
    for (nk_size_t index = 0; commands_count && index != pending->commands_count; ++index)
        if (pending->commands[index] == commands[commands_count - 1]) completed = index + 1;
    for (nk_size_t index = 0; index != completed; ++index) nk_do_metal_(pending->commands[index], "release");
    if (completed) {
        pending->commands_count -= completed;
        memmove(pending->commands, pending->commands + completed, pending->commands_count * sizeof(void *));
    }
    if (--pending->waiters == 0 && pending->commands_count == 0) {
        drained = pending->queue;
        free(pending->commands);
        *pending = context->pending[--context->pending_count];
    }
    os_unfair_lock_unlock(&context->lock);
    if (drained) nk_do_metal_(drained, "release");
    for (nk_size_t index = 0; index != commands_count; ++index) nk_do_metal_(commands[index], "release");
    free(commands);
    return status;
}

/** How many Metal devices the system lists. */
NUMKONG_INLINE nk_size_t nk_count_devices_metal_(void) { return nk_list_devices_metal_(); }

/** The capabilities Metal device @p ordinal runs, in the order the system lists them. The baseline
 *  needs Apple7, the oldest family the build embeds. */
NUMKONG_INLINE nk_status_t nk_capabilities_detected_metal_(nk_size_t ordinal, nk_capability_t *capabilities) {
    *capabilities = 0;
    if (ordinal >= nk_count_devices_metal_()) return nk_missing_gpu_k;
    void *const metal_device = nk_device_metal_(ordinal);
    if (!metal_device) return nk_device_code_mismatch_k;
    SEL const supports = sel_registerName("supportsFamily:");
    nk_size_t const apple7 = 1007, apple9 = 1009, apple10 = 1010; // `MTLGPUFamilyApple7`, `9` and `10`
    nk_capability_t detected = 0;
    if (((signed char (*)(void *, SEL, nk_size_t))objc_msgSend)(metal_device, supports, apple7))
        detected |= nk_cap_metal_k;
    if (((signed char (*)(void *, SEL, nk_size_t))objc_msgSend)(metal_device, supports, apple9))
        detected |= nk_cap_apple9_k;
    if (((signed char (*)(void *, SEL, nk_size_t))objc_msgSend)(metal_device, supports, apple10))
        detected |= nk_cap_apple10_k;
    nk_do_metal_(metal_device, "release");
    *capabilities = detected;
    return nk_success_k;
}

/** Opens a retained @c id<MTLCommandQueue> on Metal device @p ordinal, in the order the system
 *  lists them. */
NUMKONG_INLINE nk_status_t nk_stream_init_metal_(nk_size_t ordinal, nk_stream_t *stream) {
    *stream = NUMKONG_NULL;
    if (ordinal >= nk_count_devices_metal_()) return nk_missing_gpu_k;
    void *const metal_device = nk_device_metal_(ordinal);
    if (!metal_device) return nk_device_code_mismatch_k;
    *stream = (nk_stream_t)nk_get_metal_(metal_device, "newCommandQueue");
    nk_do_metal_(metal_device, "release");
    if (!*stream) return nk_bad_alloc_k;
    return nk_success_k;
}

/** Waits for @p stream 's committed work and its deferred frees, then releases it. */
NUMKONG_INLINE void nk_stream_free_metal_(nk_stream_t stream) {
    nk_unused_(nk_stream_synchronize_metal_(stream));
    nk_do_metal_(stream, "release");
}

#pragma endregion Context

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_METAL_H
