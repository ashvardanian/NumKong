/**
 *  @file src/capabilities/metal.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief The @c metal kernels and the Metal runtime helpers, defined once for the NumKong library.
 */
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/metal.h"            // `objc_autoreleasePoolPop`
#include "numkong/attention/metal.h"  // `nk_attention_pack_i8_metal`
#include "numkong/dots/metal.h"       // `nk_define_cross_metal_`
#include "numkong/each/metal.h"       // `nk_each_sum_f32_metal`
#include "numkong/cast/metal.h"       // `nk_cast_metal`
#include "numkong/spatials/metal.h"   // `nk_define_spatials_metal_`
#include "numkong/shapes/metal.h"     // `nk_rmsds_packed_f16_metal`
#include "numkong/alignments/metal.h" // `nk_alignment_f32_metal`

NUMKONG_API nk_metal_context_t *nk_contexts_metal_(os_unfair_lock_t *contexts_lock) {
    static nk_metal_context_t contexts[nk_metal_contexts_max_k];
    static os_unfair_lock lock;
    *contexts_lock = &lock;
    return contexts;
}

NUMKONG_API nk_status_t nk_memory_allocate_unified_metal(nk_size_t bytes, void **pointer, nk_stream_t stream) {
    return nk_memory_allocate_unified_metal_(bytes, pointer, stream);
}

NUMKONG_API void nk_memory_free_unified_metal(void *pointer, nk_size_t bytes, nk_stream_t stream) {
    nk_memory_free_unified_metal_(pointer, bytes, stream);
}

NUMKONG_API nk_status_t nk_memory_copy_metal(void *target, void const *source, nk_size_t bytes, nk_stream_t stream) {
    return nk_memory_copy_metal_(target, source, bytes, stream);
}

NUMKONG_API nk_status_t nk_allocator_init_unified_metal(nk_allocator_t *allocator) {
    return nk_allocator_init_unified_metal_(allocator);
}

NUMKONG_API nk_status_t nk_allocator_init_device_metal(nk_allocator_t *allocator) {
    return nk_allocator_init_unified_metal_(allocator);
}

NUMKONG_API nk_status_t nk_allocator_init_pinned_metal(nk_allocator_t *allocator) {
    return nk_allocator_init_unified_metal_(allocator);
}

NUMKONG_API nk_status_t nk_stream_synchronize_metal(nk_stream_t stream) { return nk_stream_synchronize_metal_(stream); }

NUMKONG_API nk_status_t nk_count_devices_metal(nk_size_t *count) {
    *count = nk_count_devices_metal_();
    return *count ? nk_success_k : nk_missing_gpu_k;
}

NUMKONG_API nk_status_t nk_capabilities_detected_metal(nk_size_t ordinal, nk_capability_t *capabilities) {
    return nk_capabilities_detected_metal_(ordinal, capabilities);
}

NUMKONG_API nk_status_t nk_stream_init_metal(nk_size_t ordinal, nk_stream_t *stream) {
    return nk_stream_init_metal_(ordinal, stream);
}

NUMKONG_API void nk_stream_free_metal(nk_stream_t stream) { nk_stream_free_metal_(stream); }

NUMKONG_API nk_status_t nk_capabilities_compiled_metal(nk_size_t ordinal, nk_capability_t *capabilities) {
    *capabilities = 0;
    if (ordinal >= nk_count_devices_metal_()) return nk_missing_gpu_k;
    *capabilities = (nk_cap_metal_k * NUMKONG_TARGET_METAL) | (nk_cap_apple9_k * NUMKONG_TARGET_APPLE9) |
                    (nk_cap_apple10_k * NUMKONG_TARGET_APPLE10);
    return nk_success_k;
}
