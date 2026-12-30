/**
 *  @file src/dispatch/each.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Dispatch points of the element-wise operations: scale, sum, blend, FMA and SwiGLU.
 */
#include "dispatch.h" // `nk_capability_kernels_t`

static nk_capability_kernels_t const *nk_each_scale_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_f64_best(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_f64_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_f32_best(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_f32_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_f16_best(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_f16_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_serial,
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_AMPERE  ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_bf16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_bf16_best(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_bf16_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_bf16_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_i8_best(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_i8_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_u8_best(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_u8_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_i16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i16_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_i16_best(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_i16_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_u16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u16_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_u16_best(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_u16_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_i32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i32_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_i32_best(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_i32_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_u32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u32_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_u32_best(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_u32_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_i64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i64_neon,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_i64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_i64_best(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_i64_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_u64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u64_neon,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_u64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_u64_best(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_u64_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_rvv,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e4m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_e4m3_best(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e4m3_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_e4m3_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_rvv,
#endif
    };
    enum {
        cuda_best_k = !kept_k    ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED ? 0
        : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
        : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e5m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_e5m2_best(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e5m2_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_e5m2_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e2m3_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e2m3_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e2m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e2m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_e2m3_best(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e2m3_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_e2m3_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e3m2_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e3m2_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e3m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_e3m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_e3m2_best(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e3m2_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_e3m2_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_f32c_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32C,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32c_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32c_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32c_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32c_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32c_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32c_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32c_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f32c_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_f32c_best(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                nk_f32c_t const *beta, nk_f32c_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_f32c_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_scale_f64c_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F64C,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64c_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64c_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64c_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64c_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64c_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64c_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_scale_f64c_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_scale_f64c_best(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                nk_f64c_t const *beta, nk_f64c_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_scale_f64c_capabilities();
    nk_each_scale_punned_t const kernel = (nk_each_scale_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_f64_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_V128    ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_v128,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_f32_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIRE    ? nk_cap_sapphire_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONHALF    ? nk_cap_neonhalf_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_serial,
#if NUMKONG_TARGET_NEONHALF
        best_k > nk_cap_neonhalf_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_neonhalf,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_haswell,
#endif
#if NUMKONG_TARGET_SAPPHIRE
        best_k > nk_cap_sapphire_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_sapphire,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonhalf_k * NUMKONG_TARGET_NEONHALF | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_sapphire_k * NUMKONG_TARGET_SAPPHIRE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_f16_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_V128      ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV       ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE   ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL   ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_serial,
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_v128,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_AMPERE  ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_bf16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_bf16_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I8,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_V128    ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_ICELAKE ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_icelake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_v128,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_i8_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U8,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_V128    ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_ICELAKE ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_icelake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_v128,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_u8_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_i16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_ICELAKE ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i16_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i16_icelake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i16_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_i16_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_u16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_ICELAKE ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u16_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u16_icelake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u16_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_u16_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_i32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_ICELAKE ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i32_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i32_icelake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i32_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i32_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i32_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_i32_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_u32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_ICELAKE ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u32_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u32_icelake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u32_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u32_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u32_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_u32_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_i64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_ICELAKE ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i64_neon,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i64_icelake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i64_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_i64_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_i64_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_u64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_ICELAKE ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u64_neon,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u64_icelake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u64_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_u64_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_u64_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                   ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED  ? 0
                 : NUMKONG_TARGET_RVV      ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIRE ? nk_cap_sapphire_index_k
                 : NUMKONG_TARGET_SKYLAKE  ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL  ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONFHM  ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON     ? nk_cap_neon_index_k
                                           : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIRE
        best_k > nk_cap_sapphire_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_sapphire,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_rvv,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e4m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphire_k * NUMKONG_TARGET_SAPPHIRE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_e4m3_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_rvv,
#endif
    };
    enum {
        cuda_best_k = !kept_k    ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED ? 0
        : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
        : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e5m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_e5m2_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e2m3_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e2m3_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e2m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e2m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_e2m3_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e3m2_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e3m2_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e3m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_e3m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_e3m2_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_f32c_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32C };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32c_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32c_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32c_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f32c_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_f32c_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_add_f64c_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F64C };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64c_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64c_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_add_f64c_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_add_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_add_f64c_capabilities();
    nk_each_add_punned_t const kernel = (nk_each_add_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_f64_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_f32_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_f16_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_serial,
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_AMPERE  ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_bf16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_bf16_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_i8_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_u8_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_i16_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I16 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i16_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_i16_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_u16_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U16 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u16_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_u16_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_i32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i32_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_i32_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_u32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u32_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_u32_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_i64_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I64 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i64_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_i64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_i64_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_u64_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U64 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u64_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_u64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_u64_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_rvv,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e4m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_e4m3_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_rvv,
#endif
    };
    enum {
        cuda_best_k = !kept_k    ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED ? 0
        : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
        : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e5m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_e5m2_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e2m3_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e2m3_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e2m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e2m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_e2m3_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e3m2_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e3m2_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e3m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_e3m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_e3m2_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_f32c_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32C,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32c_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32c_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32c_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32c_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32c_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32c_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32c_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f32c_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_f32c_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_blend_f64c_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F64C,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64c_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64c_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64c_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64c_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64c_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64c_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_blend_f64c_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_blend_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_blend_f64c_capabilities();
    nk_each_blend_punned_t const kernel = (nk_each_blend_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_f64_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_f32_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_f16_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_serial,
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_AMPERE  ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_bf16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_bf16_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_i8_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_u8_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_i16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i16_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_i16_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_u16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u16_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u16_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_u16_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_i32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i32_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_i32_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_u32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u32_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_u32_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_i64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i64_neon,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_i64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_i64_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_u64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U64,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u64_neon,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u64_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_u64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_u64_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_rvv,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e4m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_e4m3_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_rvv,
#endif
    };
    enum {
        cuda_best_k = !kept_k    ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED ? 0
        : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
        : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e5m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_e5m2_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e2m3_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e2m3_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e2m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e2m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_e2m3_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e3m2_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e3m2_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e3m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_e3m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_e3m2_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_f32c_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32C,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32c_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32c_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32c_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32c_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32c_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32c_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32c_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f32c_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                              nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_f32c_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_fma_f64c_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F64C,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_RVV     ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64c_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64c_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64c_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64c_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64c_rvv,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64c_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_fma_f64c_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_fma_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                              nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_fma_f64c_capabilities();
    nk_each_fma_punned_t const kernel = (nk_each_fma_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b, c, n, alpha, beta, result, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_swiglu_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f32_skylake,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f32_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f32_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_swiglu_f32_best(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_swiglu_f32_capabilities();
    nk_each_swiglu_punned_t const kernel = (nk_each_swiglu_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel
               ? kernel(gate, up, y, rows, columns, gate_stride, up_stride, y_stride, gate_scale, output_scale, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_swiglu_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f16_skylake,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_swiglu_f16_best(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_swiglu_f16_capabilities();
    nk_each_swiglu_punned_t const kernel = (nk_each_swiglu_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel
               ? kernel(gate, up, y, rows, columns, gate_stride, up_stride, y_stride, gate_scale, output_scale, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_swiglu_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_bf16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_bf16_skylake,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_AMPERE  ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_bf16_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_bf16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_bf16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_swiglu_bf16_best(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_swiglu_bf16_capabilities();
    nk_each_swiglu_punned_t const kernel = (nk_each_swiglu_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel
               ? kernel(gate, up, y, rows, columns, gate_stride, up_stride, y_stride, gate_scale, output_scale, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_swiglu_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_e4m3_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_e4m3_skylake,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_e4m3_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_e4m3_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_e4m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_swiglu_e4m3_best(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_swiglu_e4m3_capabilities();
    nk_each_swiglu_punned_t const kernel = (nk_each_swiglu_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel
               ? kernel(gate, up, y, rows, columns, gate_stride, up_stride, y_stride, gate_scale, output_scale, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmsnorm_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f32_skylake,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f32_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmsnorm_f32_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmsnorm_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f16_skylake,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f16_best(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmsnorm_f16_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmsnorm_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_GENOA   ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_genoa,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_AMPERE  ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_bf16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_best(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmsnorm_bf16_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmsnorm_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_GENOA   ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_genoa,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_e4m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_best(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmsnorm_e4m3_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_bf16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_bf16_skylake,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_AMPERE  ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_bf16_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_bf16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_bf16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_bf16_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_bf16_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f16_neon,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f16_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_f16_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_f16_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e4m3_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e4m3_skylake,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e4m3_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e4m3_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e4m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_e4m3_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_e4m3_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_e5m2_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E5M2 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e5m2_serial,
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ADA     ? nk_cap_ada_index_k
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e5m2_cuda,
#endif
#if NUMKONG_TARGET_ADA
        cuda_best_k > nk_cap_ada_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e5m2_ada,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e5m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e5m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ada_k * NUMKONG_TARGET_ADA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_e5m2_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_e5m2_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_e2m3_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E2M3 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e2m3_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e2m3_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e2m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e2m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_e2m3_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e2m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_e2m3_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_e3m2_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_E3M2 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e3m2_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e3m2_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e3m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_e3m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_e3m2_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e3m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_e3m2_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f32_skylake,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_f32_best(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_f32_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_i8_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_I8 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_i8_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_i8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_i8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_i8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_i8_best(nk_i32_t const *x, nk_f32_t const *gamma, nk_i8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_i8_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_u8_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_U8 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_u8_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_u8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_u8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_u8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_u8_best(nk_u32_t const *x, nk_f32_t const *gamma, nk_u8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_u8_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_nvfp4_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_NVFP4 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_nvfp4_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_nvfp4_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_nvfp4_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_nvfp4_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_nvfp4_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_nvfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_nvfp4_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, (void *)y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_mxfp4_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_MXFP4 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp4_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp4_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp4_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp4_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp4_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_mxfp4_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, (void *)y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_mxfp6e2m3_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_MXFP6E2M3 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp6e2m3_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp6e2m3_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp6e2m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp6e2m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e2m3_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e2m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_mxfp6e2m3_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, (void *)y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_mxfp6e3m2_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_MXFP6E3M2 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp6e3m2_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp6e3m2_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp6e3m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp6e3m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e3m2_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e3m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_mxfp6e3m2_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, (void *)y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_mxfp8e4m3_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_MXFP8E4M3 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp8e4m3_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp8e4m3_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp8e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp8e4m3_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e4m3_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e4m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_mxfp8e4m3_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, (void *)y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_mxfp8e5m2_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_MXFP8E5M2 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp8e5m2_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp8e5m2_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp8e5m2_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxfp8e5m2_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e5m2_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e5m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_mxfp8e5m2_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, (void *)y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmscast_mxint8_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_MXINT8 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxint8_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxint8_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxint8_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmscast_mxint8_metal,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k, cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxint8_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxint8_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmscast_mxint8_capabilities();
    nk_each_rmsnorm_punned_t const kernel = (nk_each_rmsnorm_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, gamma, (void *)y, rows, groups, columns, x_stride, y_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_swiglu_gradients_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_f32_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_best(
    nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_swiglu_gradients_f32_capabilities();
    nk_each_swiglu_gradients_punned_t const kernel = (nk_each_swiglu_gradients_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel
               ? kernel(gate, up, y_gradient, gate_gradient, up_gradient, rows, columns, gate_stride, up_stride,
                        y_gradient_stride, gate_gradient_stride, up_gradient_stride, gate_scale, output_scale, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_swiglu_gradients_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_f16_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_best(
    nk_f16_t const *gate, nk_f16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_swiglu_gradients_f16_capabilities();
    nk_each_swiglu_gradients_punned_t const kernel = (nk_each_swiglu_gradients_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel
               ? kernel(gate, up, y_gradient, gate_gradient, up_gradient, rows, columns, gate_stride, up_stride,
                        y_gradient_stride, gate_gradient_stride, up_gradient_stride, gate_scale, output_scale, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_swiglu_gradients_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_bf16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_swiglu_gradients_bf16_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_best(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_swiglu_gradients_bf16_capabilities();
    nk_each_swiglu_gradients_punned_t const kernel = (nk_each_swiglu_gradients_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel
               ? kernel(gate, up, y_gradient, gate_gradient, up_gradient, rows, columns, gate_stride, up_stride,
                        y_gradient_stride, gate_gradient_stride, up_gradient_stride, gate_scale, output_scale, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmsnorm_gradients_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_f32_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmsnorm_gradients_f32_capabilities();
    nk_each_rmsnorm_gradients_punned_t const kernel = (nk_each_rmsnorm_gradients_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(x, gamma, y_gradient, x_gradient, gamma_gradient, rows, groups, columns, x_stride,
                           y_gradient_stride, x_gradient_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmsnorm_gradients_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_f16_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_best(nk_f16_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmsnorm_gradients_f16_capabilities();
    nk_each_rmsnorm_gradients_punned_t const kernel = (nk_each_rmsnorm_gradients_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(x, gamma, y_gradient, x_gradient, gamma_gradient, rows, groups, columns, x_stride,
                           y_gradient_stride, x_gradient_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_rmsnorm_gradients_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_GENOA   ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_bf16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_rmsnorm_gradients_bf16_genoa,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_best(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                            nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                            nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                            nk_size_t columns, nk_size_t x_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                            nk_f32_t epsilon, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_rmsnorm_gradients_bf16_capabilities();
    nk_each_rmsnorm_gradients_punned_t const kernel = (nk_each_rmsnorm_gradients_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(x, gamma, y_gradient, x_gradient, gamma_gradient, rows, groups, columns, x_stride,
                           y_gradient_stride, x_gradient_stride, epsilon, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_crossentropy_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_F32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_crossentropy_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_crossentropy_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_crossentropy_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_crossentropy_f32_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_crossentropy_f32_best(nk_f32_t const *logits, nk_u32_t const *targets, nk_f32_t *losses,
                                                      nk_f32_t *log_sum_exp, nk_f32_t *logits_gradient, nk_size_t rows,
                                                      nk_size_t classes, nk_size_t logits_stride,
                                                      nk_size_t logits_gradient_stride, nk_f32_t gradient_scale,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_crossentropy_f32_capabilities();
    nk_each_crossentropy_punned_t const kernel = (nk_each_crossentropy_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(logits, targets, losses, log_sum_exp, logits_gradient, rows, classes, logits_stride,
                           logits_gradient_stride, gradient_scale, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_each_crossentropy_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_EACH && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_crossentropy_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_crossentropy_bf16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_crossentropy_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_each_crossentropy_bf16_skylake,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_each_crossentropy_bf16_best(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                       nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                       nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                       nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                       nk_f32_t gradient_scale, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_each_crossentropy_bf16_capabilities();
    nk_each_crossentropy_punned_t const kernel = (nk_each_crossentropy_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(logits, targets, losses, log_sum_exp, logits_gradient, rows, classes, logits_stride,
                           logits_gradient_stride, gradient_scale, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_each_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                            nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_capability_kernels_t const *lists = NUMKONG_NULL;
    switch (dtype) {
    case nk_f64c_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_f64c_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_f64c_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_f64c_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_f64c_capabilities(); break;
        default: break;
        }
        break;
    case nk_f32c_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_f32c_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_f32c_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_f32c_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_f32c_capabilities(); break;
        default: break;
        }
        break;
    case nk_f64_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_f64_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_f64_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_f64_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_f64_capabilities(); break;
        default: break;
        }
        break;
    case nk_f32_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_f32_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_f32_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_f32_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_f32_capabilities(); break;
        case nk_kernel_each_swiglu_k: lists = nk_each_swiglu_f32_capabilities(); break;
        case nk_kernel_each_rmsnorm_k: lists = nk_each_rmsnorm_f32_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_f32_capabilities(); break;
        case nk_kernel_each_swiglu_gradients_k: lists = nk_each_swiglu_gradients_f32_capabilities(); break;
        case nk_kernel_each_rmsnorm_gradients_k: lists = nk_each_rmsnorm_gradients_f32_capabilities(); break;
        case nk_kernel_each_crossentropy_k: lists = nk_each_crossentropy_f32_capabilities(); break;
        default: break;
        }
        break;
    case nk_bf16_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_bf16_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_bf16_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_bf16_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_bf16_capabilities(); break;
        case nk_kernel_each_swiglu_k: lists = nk_each_swiglu_bf16_capabilities(); break;
        case nk_kernel_each_rmsnorm_k: lists = nk_each_rmsnorm_bf16_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_bf16_capabilities(); break;
        case nk_kernel_each_swiglu_gradients_k: lists = nk_each_swiglu_gradients_bf16_capabilities(); break;
        case nk_kernel_each_rmsnorm_gradients_k: lists = nk_each_rmsnorm_gradients_bf16_capabilities(); break;
        case nk_kernel_each_crossentropy_k: lists = nk_each_crossentropy_bf16_capabilities(); break;
        default: break;
        }
        break;
    case nk_f16_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_f16_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_f16_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_f16_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_f16_capabilities(); break;
        case nk_kernel_each_rmsnorm_k: lists = nk_each_rmsnorm_f16_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_f16_capabilities(); break;
        case nk_kernel_each_swiglu_k: lists = nk_each_swiglu_f16_capabilities(); break;
        case nk_kernel_each_swiglu_gradients_k: lists = nk_each_swiglu_gradients_f16_capabilities(); break;
        case nk_kernel_each_rmsnorm_gradients_k: lists = nk_each_rmsnorm_gradients_f16_capabilities(); break;
        default: break;
        }
        break;
    case nk_e5m2_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_e5m2_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_e5m2_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_e5m2_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_e5m2_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_e5m2_capabilities(); break;
        default: break;
        }
        break;
    case nk_e4m3_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_e4m3_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_e4m3_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_e4m3_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_e4m3_capabilities(); break;
        case nk_kernel_each_swiglu_k: lists = nk_each_swiglu_e4m3_capabilities(); break;
        case nk_kernel_each_rmsnorm_k: lists = nk_each_rmsnorm_e4m3_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_e4m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_e3m2_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_e3m2_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_e3m2_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_e3m2_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_e3m2_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_e3m2_capabilities(); break;
        default: break;
        }
        break;
    case nk_e2m3_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_e2m3_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_e2m3_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_e2m3_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_e2m3_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_e2m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_i64_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_i64_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_i64_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_i64_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_i64_capabilities(); break;
        default: break;
        }
        break;
    case nk_i32_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_i32_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_i32_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_i32_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_i32_capabilities(); break;
        default: break;
        }
        break;
    case nk_i16_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_i16_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_i16_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_i16_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_i16_capabilities(); break;
        default: break;
        }
        break;
    case nk_i8_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_i8_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_i8_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_i8_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_i8_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_i8_capabilities(); break;
        default: break;
        }
        break;
    case nk_u64_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_u64_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_u64_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_u64_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_u64_capabilities(); break;
        default: break;
        }
        break;
    case nk_u32_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_u32_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_u32_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_u32_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_u32_capabilities(); break;
        default: break;
        }
        break;
    case nk_u16_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_u16_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_u16_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_u16_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_u16_capabilities(); break;
        default: break;
        }
        break;
    case nk_u8_k:
        switch (kind) {
        case nk_kernel_each_scale_k: lists = nk_each_scale_u8_capabilities(); break;
        case nk_kernel_each_add_k: lists = nk_each_add_u8_capabilities(); break;
        case nk_kernel_each_blend_k: lists = nk_each_blend_u8_capabilities(); break;
        case nk_kernel_each_fma_k: lists = nk_each_fma_u8_capabilities(); break;
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_u8_capabilities(); break;
        default: break;
        }
        break;
    case nk_nvfp4_k:
        switch (kind) {
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_nvfp4_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp4_k:
        switch (kind) {
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_mxfp4_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp6e2m3_k:
        switch (kind) {
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_mxfp6e2m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp6e3m2_k:
        switch (kind) {
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_mxfp6e3m2_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp8e4m3_k:
        switch (kind) {
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_mxfp8e4m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp8e5m2_k:
        switch (kind) {
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_mxfp8e5m2_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxint8_k:
        switch (kind) {
        case nk_kernel_each_rmscast_k: lists = nk_each_rmscast_mxint8_capabilities(); break;
        default: break;
        }
        break;
    default: break;
    }
    *kernel = lists ? nk_kernel_pick_(capabilities, lists) : (nk_kernel_punned_t)NUMKONG_NULL;
    *capability = *kernel ? nk_capability_pick_(capabilities, lists) : 0;
    return *kernel ? nk_success_k : lists ? nk_kernel_miss_(lists) : nk_missing_kernel_k;
}
