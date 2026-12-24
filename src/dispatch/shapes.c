/**
 *  @file src/dispatch/shapes.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief The shape capability lists, @c _best dispatch points and @c nk_shapes_find_kernel.
 */
#include "dispatch.h"       // `nk_capability_kernels_t`
#include "numkong/shapes.h" // `nk_warpingprocrustes_packed_workspace_f64_serial`

static nk_capability_kernels_t const *nk_shapes_pack_size_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_metal,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f16_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f16_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_capability_t capabilities, nk_workspace_t *workspace) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_size_f16_capabilities();
    nk_shapes_pack_size_punned_t const kernel = (nk_shapes_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    if (kernel) return kernel(offsets, clouds, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_pack_size_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f32_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_capability_t capabilities, nk_workspace_t *workspace) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_size_f32_capabilities();
    nk_shapes_pack_size_punned_t const kernel = (nk_shapes_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    if (kernel) return kernel(offsets, clouds, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_pack_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_metal,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f16_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_f16_best(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_f16_capabilities();
    nk_shapes_pack_punned_t const kernel = (nk_shapes_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(points, offsets, clouds, packed_host, packed_device, clouds_begin, clouds_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_pack_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_f32_best(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_f32_capabilities();
    nk_shapes_pack_punned_t const kernel = (nk_shapes_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(points, offsets, clouds, packed_host, packed_device, clouds_begin, clouds_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_pack_normalized_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_metal,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f16_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_best(nk_f16_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_normalized_f16_capabilities();
    nk_shapes_pack_punned_t const kernel = (nk_shapes_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(points, offsets, clouds, packed_host, packed_device, clouds_begin, clouds_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_pack_normalized_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_best(nk_f32_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_normalized_f32_capabilities();
    nk_shapes_pack_punned_t const kernel = (nk_shapes_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(points, offsets, clouds, packed_host, packed_device, clouds_begin, clouds_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_packed_poses_f16_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_packed_poses_f16_serial,
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_packed_poses_f16_best(void const *packed_host, nk_size_t *points, nk_f32_t *centroids,
                                                        nk_f32_t *frames, nk_f32_t *scales, nk_f32_t *spreads,
                                                        nk_f32_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end) {
    nk_capability_kernels_t const *lists = nk_shapes_packed_poses_f16_capabilities();
    nk_shapes_packed_poses_punned_t const kernel = (nk_shapes_packed_poses_punned_t)nk_kernel_pick_(nk_cap_serial_k,
                                                                                                    lists);
    return kernel ? kernel(packed_host, points, centroids, frames, scales, spreads, max_radii, clouds_begin, clouds_end)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_packed_poses_f32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_packed_poses_f32_serial,
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_packed_poses_f32_best(void const *packed_host, nk_size_t *points, nk_f64_t *centroids,
                                                        nk_f64_t *frames, nk_f64_t *scales, nk_f64_t *spreads,
                                                        nk_f64_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end) {
    nk_capability_kernels_t const *lists = nk_shapes_packed_poses_f32_capabilities();
    nk_shapes_packed_poses_punned_t const kernel = (nk_shapes_packed_poses_punned_t)nk_kernel_pick_(nk_cap_serial_k,
                                                                                                    lists);
    return kernel ? kernel(packed_host, points, centroids, frames, scales, spreads, max_radii, clouds_begin, clouds_end)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_unpack_f16_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_unpack_f16_serial,
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_unpack_f16_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f16_t *points, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_unpack_f16_capabilities();
    nk_shapes_unpack_punned_t const kernel = (nk_shapes_unpack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed_host, packed_device, index, points, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_unpack_f16_to_f32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32 && NUMKONG_DTYPE_F16 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_unpack_f16_to_f32_serial,
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_unpack_f16_to_f32_best(void const *packed_host, void const *packed_device,
                                                         nk_size_t index, nk_f32_t *points,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_unpack_f16_to_f32_capabilities();
    nk_shapes_unpack_punned_t const kernel = (nk_shapes_unpack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed_host, packed_device, index, points, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_unpack_f32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_unpack_f32_serial,
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_unpack_f32_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f32_t *points, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_unpack_f32_capabilities();
    nk_shapes_unpack_punned_t const kernel = (nk_shapes_unpack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed_host, packed_device, index, points, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_hausdorffs_packed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_powervsx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_cuda,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_blackwell,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_rocm,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_hausdorffs_packed_f16_capabilities();
    nk_hausdorffs_packed_punned_t const kernel = (nk_hausdorffs_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           limit, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_hausdorffs_packed_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_hausdorffs_packed_f32_capabilities();
    nk_hausdorffs_packed_punned_t const kernel = (nk_hausdorffs_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           limit, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_chamfers_packed_workspace_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_powervsx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_cuda,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_blackwell,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_rocm,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_chamfers_packed_workspace_f16_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_chamfers_packed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_powervsx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_cuda,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_blackwell,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_rocm,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_chamfers_packed_f16_capabilities();
    nk_chamfers_packed_punned_t const kernel = (nk_chamfers_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           limit, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_chamfers_packed_workspace_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_chamfers_packed_workspace_f32_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_chamfers_packed_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_chamfers_packed_f32_capabilities();
    nk_chamfers_packed_punned_t const kernel = (nk_chamfers_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           limit, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_wassersteinprocrustes_packed_workspace_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_wassersteinprocrustes_packed_workspace_f16_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_wassersteinprocrustes_packed_workspace_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_wassersteinprocrustes_packed_workspace_f32_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_wassersteinprocrustes_packed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_wassersteinprocrustes_packed_f16_capabilities();
    nk_wassersteinprocrustes_packed_punned_t const kernel = (nk_wassersteinprocrustes_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_wassersteinprocrustes_packed_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_wassersteinprocrustes_packed_f32_capabilities();
    nk_wassersteinprocrustes_packed_punned_t const kernel = (nk_wassersteinprocrustes_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_gromovwassersteins_packed_workspace_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_gromovwassersteins_packed_workspace_f16_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_gromovwassersteins_packed_workspace_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_gromovwassersteins_packed_workspace_f32_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_gromovwassersteins_packed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_gromovwassersteins_packed_f16_capabilities();
    nk_gromovwassersteins_packed_punned_t const kernel = (nk_gromovwassersteins_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_gromovwassersteins_packed_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_gromovwassersteins_packed_f32_capabilities();
    nk_gromovwassersteins_packed_punned_t const kernel = (nk_gromovwassersteins_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_pack_size_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_size_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f64_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_capability_t capabilities, nk_workspace_t *workspace) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_size_f64_capabilities();
    nk_shapes_pack_size_punned_t const kernel = (nk_shapes_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    if (kernel) return kernel(offsets, clouds, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_pack_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_f64_best(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_f64_capabilities();
    nk_shapes_pack_punned_t const kernel = (nk_shapes_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(points, offsets, clouds, packed_host, packed_device, clouds_begin, clouds_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_pack_normalized_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_pack_normalized_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_best(nk_f64_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_pack_normalized_f64_capabilities();
    nk_shapes_pack_punned_t const kernel = (nk_shapes_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(points, offsets, clouds, packed_host, packed_device, clouds_begin, clouds_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_packed_poses_f64_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_packed_poses_f64_serial,
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_packed_poses_f64_best(void const *packed_host, nk_size_t *points, nk_f64_t *centroids,
                                                        nk_f64_t *frames, nk_f64_t *scales, nk_f64_t *spreads,
                                                        nk_f64_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end) {
    nk_capability_kernels_t const *lists = nk_shapes_packed_poses_f64_capabilities();
    nk_shapes_packed_poses_punned_t const kernel = (nk_shapes_packed_poses_punned_t)nk_kernel_pick_(nk_cap_serial_k,
                                                                                                    lists);
    return kernel ? kernel(packed_host, points, centroids, frames, scales, spreads, max_radii, clouds_begin, clouds_end)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_shapes_unpack_f64_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_shapes_unpack_f64_serial,
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_shapes_unpack_f64_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f64_t *points, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_shapes_unpack_f64_capabilities();
    nk_shapes_unpack_punned_t const kernel = (nk_shapes_unpack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed_host, packed_device, index, points, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_rmsds_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_rmsds_packed_f64_capabilities();
    nk_rmsds_packed_punned_t const kernel = (nk_rmsds_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_rmsds_packed_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_rmsds_packed_f32_capabilities();
    nk_rmsds_packed_punned_t const kernel = (nk_rmsds_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_rmsds_packed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_powervsx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_cuda,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_blackwell,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_rocm,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_rmsds_packed_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_rmsds_packed_f16_capabilities();
    nk_rmsds_packed_punned_t const kernel = (nk_rmsds_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_hausdorffs_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f64_serial,
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hausdorffs_packed_f64_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_hausdorffs_packed_f64_capabilities();
    nk_hausdorffs_packed_punned_t const kernel = (nk_hausdorffs_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           limit, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_chamfers_packed_workspace_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f64_serial,
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_workspace_f64_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_chamfers_packed_workspace_f64_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_chamfers_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f64_serial,
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_chamfers_packed_f64_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_chamfers_packed_f64_capabilities();
    nk_chamfers_packed_punned_t const kernel = (nk_chamfers_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           limit, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_wassersteinprocrustes_packed_workspace_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f64_serial,
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_workspace_f64_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f64_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_wassersteinprocrustes_packed_workspace_f64_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_wassersteinprocrustes_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f64_serial,
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_wassersteinprocrustes_packed_f64_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_wassersteinprocrustes_packed_f64_capabilities();
    nk_wassersteinprocrustes_packed_punned_t const kernel = (nk_wassersteinprocrustes_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_gromovwassersteins_packed_workspace_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f64_serial,
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_workspace_f64_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_gromovwassersteins_packed_workspace_f64_capabilities();
    nk_shapes_packed_workspace_punned_t const kernel = (nk_shapes_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_gromovwassersteins_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f64_serial,
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_gromovwassersteins_packed_f64_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE, cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_gromovwassersteins_packed_f64_capabilities();
    nk_gromovwassersteins_packed_punned_t const kernel = (nk_gromovwassersteins_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_warpingprocrustes_packed_workspace_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f64_powervsx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_warpingprocrustes_packed_workspace_f64_capabilities();
    nk_warpingprocrustes_packed_workspace_punned_t const kernel =
        (nk_warpingprocrustes_packed_workspace_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_warpingprocrustes_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f64_powervsx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_warpingprocrustes_packed_f64_capabilities();
    nk_warpingprocrustes_packed_punned_t const kernel = (nk_warpingprocrustes_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_warpingprocrustes_packed_workspace_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_warpingprocrustes_packed_workspace_f32_capabilities();
    nk_warpingprocrustes_packed_workspace_punned_t const kernel =
        (nk_warpingprocrustes_packed_workspace_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_warpingprocrustes_packed_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_warpingprocrustes_packed_f32_capabilities();
    nk_warpingprocrustes_packed_punned_t const kernel = (nk_warpingprocrustes_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_warpingprocrustes_packed_workspace_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_workspace_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_warpingprocrustes_packed_workspace_f16_capabilities();
    nk_warpingprocrustes_packed_workspace_punned_t const kernel =
        (nk_warpingprocrustes_packed_workspace_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(row_points, column_points, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_warpingprocrustes_packed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SHAPES && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_powervsx,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_warpingprocrustes_packed_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_warpingprocrustes_packed_f16_capabilities();
    nk_warpingprocrustes_packed_punned_t const kernel = (nk_warpingprocrustes_packed_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(a_host, a_device, b_host, b_device, results, results_stride, rows_begin, rows_end, rotations,
                           workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_shapes_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                              nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_capability_kernels_t const *lists = NUMKONG_NULL;
    switch (dtype) {
    case nk_f64_k:
        switch (kind) {
        case nk_kernel_shapes_pack_size_k: lists = nk_shapes_pack_size_f64_capabilities(); break;
        case nk_kernel_shapes_pack_k: lists = nk_shapes_pack_f64_capabilities(); break;
        case nk_kernel_shapes_pack_normalized_k: lists = nk_shapes_pack_normalized_f64_capabilities(); break;
        case nk_kernel_shapes_packed_poses_k: lists = nk_shapes_packed_poses_f64_capabilities(); break;
        case nk_kernel_shapes_unpack_k: lists = nk_shapes_unpack_f64_capabilities(); break;
        case nk_kernel_rmsds_packed_k: lists = nk_rmsds_packed_f64_capabilities(); break;
        case nk_kernel_hausdorffs_packed_k: lists = nk_hausdorffs_packed_f64_capabilities(); break;
        case nk_kernel_chamfers_packed_k: lists = nk_chamfers_packed_f64_capabilities(); break;
        case nk_kernel_chamfers_packed_workspace_k: lists = nk_chamfers_packed_workspace_f64_capabilities(); break;
        case nk_kernel_wassersteinprocrustes_packed_workspace_k:
            lists = nk_wassersteinprocrustes_packed_workspace_f64_capabilities();
            break;
        case nk_kernel_wassersteinprocrustes_packed_k:
            lists = nk_wassersteinprocrustes_packed_f64_capabilities();
            break;
        case nk_kernel_gromovwassersteins_packed_workspace_k:
            lists = nk_gromovwassersteins_packed_workspace_f64_capabilities();
            break;
        case nk_kernel_gromovwassersteins_packed_k: lists = nk_gromovwassersteins_packed_f64_capabilities(); break;
        case nk_kernel_warpingprocrustes_packed_workspace_k:
            lists = nk_warpingprocrustes_packed_workspace_f64_capabilities();
            break;
        case nk_kernel_warpingprocrustes_packed_k: lists = nk_warpingprocrustes_packed_f64_capabilities(); break;
        default: break;
        }
        break;
    case nk_f16_k:
        switch (kind) {
        case nk_kernel_shapes_pack_size_k: lists = nk_shapes_pack_size_f16_capabilities(); break;
        case nk_kernel_shapes_pack_k: lists = nk_shapes_pack_f16_capabilities(); break;
        case nk_kernel_shapes_pack_normalized_k: lists = nk_shapes_pack_normalized_f16_capabilities(); break;
        case nk_kernel_shapes_packed_poses_k: lists = nk_shapes_packed_poses_f16_capabilities(); break;
        case nk_kernel_shapes_unpack_k: lists = nk_shapes_unpack_f16_capabilities(); break;
        case nk_kernel_rmsds_packed_k: lists = nk_rmsds_packed_f16_capabilities(); break;
        case nk_kernel_hausdorffs_packed_k: lists = nk_hausdorffs_packed_f16_capabilities(); break;
        case nk_kernel_chamfers_packed_k: lists = nk_chamfers_packed_f16_capabilities(); break;
        case nk_kernel_chamfers_packed_workspace_k: lists = nk_chamfers_packed_workspace_f16_capabilities(); break;
        case nk_kernel_wassersteinprocrustes_packed_workspace_k:
            lists = nk_wassersteinprocrustes_packed_workspace_f16_capabilities();
            break;
        case nk_kernel_wassersteinprocrustes_packed_k:
            lists = nk_wassersteinprocrustes_packed_f16_capabilities();
            break;
        case nk_kernel_gromovwassersteins_packed_workspace_k:
            lists = nk_gromovwassersteins_packed_workspace_f16_capabilities();
            break;
        case nk_kernel_gromovwassersteins_packed_k: lists = nk_gromovwassersteins_packed_f16_capabilities(); break;
        case nk_kernel_warpingprocrustes_packed_workspace_k:
            lists = nk_warpingprocrustes_packed_workspace_f16_capabilities();
            break;
        case nk_kernel_warpingprocrustes_packed_k: lists = nk_warpingprocrustes_packed_f16_capabilities(); break;
        default: break;
        }
        break;
    case nk_f32_k:
        switch (kind) {
        case nk_kernel_shapes_pack_size_k: lists = nk_shapes_pack_size_f32_capabilities(); break;
        case nk_kernel_shapes_pack_k: lists = nk_shapes_pack_f32_capabilities(); break;
        case nk_kernel_shapes_pack_normalized_k: lists = nk_shapes_pack_normalized_f32_capabilities(); break;
        case nk_kernel_shapes_packed_poses_k: lists = nk_shapes_packed_poses_f32_capabilities(); break;
        case nk_kernel_shapes_unpack_k: lists = nk_shapes_unpack_f32_capabilities(); break;
        case nk_kernel_rmsds_packed_k: lists = nk_rmsds_packed_f32_capabilities(); break;
        case nk_kernel_hausdorffs_packed_k: lists = nk_hausdorffs_packed_f32_capabilities(); break;
        case nk_kernel_chamfers_packed_k: lists = nk_chamfers_packed_f32_capabilities(); break;
        case nk_kernel_chamfers_packed_workspace_k: lists = nk_chamfers_packed_workspace_f32_capabilities(); break;
        case nk_kernel_wassersteinprocrustes_packed_workspace_k:
            lists = nk_wassersteinprocrustes_packed_workspace_f32_capabilities();
            break;
        case nk_kernel_wassersteinprocrustes_packed_k:
            lists = nk_wassersteinprocrustes_packed_f32_capabilities();
            break;
        case nk_kernel_gromovwassersteins_packed_workspace_k:
            lists = nk_gromovwassersteins_packed_workspace_f32_capabilities();
            break;
        case nk_kernel_gromovwassersteins_packed_k: lists = nk_gromovwassersteins_packed_f32_capabilities(); break;
        case nk_kernel_warpingprocrustes_packed_workspace_k:
            lists = nk_warpingprocrustes_packed_workspace_f32_capabilities();
            break;
        case nk_kernel_warpingprocrustes_packed_k: lists = nk_warpingprocrustes_packed_f32_capabilities(); break;
        default: break;
        }
        break;
    default: break;
    }
    *kernel = lists ? nk_kernel_pick_(capabilities, lists) : (nk_kernel_punned_t)NUMKONG_NULL;
    *capability = *kernel ? nk_capability_pick_(capabilities, lists) : 0;
    return *kernel ? nk_success_k : lists ? nk_kernel_miss_(lists) : nk_missing_kernel_k;
}
