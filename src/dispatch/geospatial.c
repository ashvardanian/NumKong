/**
 *  @file src/dispatch/geospatial.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Dispatch points of the geospatial kernels: 3D squares, Haversine, Vincenty and terrain.
 */
#include "dispatch.h" // `nk_capability_kernels_t`

static nk_capability_kernels_t const *nk_sqeuclideans3d_i32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_I32,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_i32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_i32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_i32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_i32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_i32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_i32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_i32_powervsx,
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

static nk_capability_kernels_t const *nk_sqeuclideans3d_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_sqeuclideans3d_f64_powervsx,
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

static nk_capability_kernels_t const *nk_haversines_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_f64_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_vincentys_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_f64_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_haversines_pack_size_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64,
        best_k = !kept_k             ? nk_cap_end_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_size_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_size_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_size_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_size_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_size_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_haversines_pack_size_f64_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_size_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_size_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_haversines_pack_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64,
        best_k = !kept_k             ? nk_cap_end_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_f64_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_pack_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_vincentys_pack_size_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64,
        best_k = !kept_k             ? nk_cap_end_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_size_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_size_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_size_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_size_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_size_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_vincentys_pack_size_f64_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_size_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_size_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_vincentys_pack_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64,
        best_k = !kept_k             ? nk_cap_end_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_f64_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_f64_v128relaxed,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_pack_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_haversines_packed_shape_f64_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_shape_f64_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_shape_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_haversines_packed_shape_f64_rocm,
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

static nk_capability_kernels_t const *nk_vincentys_packed_shape_f64_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F64 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_shape_f64_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_shape_f64_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_vincentys_packed_shape_f64_rocm,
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

static nk_capability_kernels_t const *nk_terrain_pack_size_f32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_pack_size_f32_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_pack_size_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_pack_size_f32_rocm,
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

static nk_capability_kernels_t const *nk_terrain_pack_f32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_pack_f32_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_pack_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_pack_f32_rocm,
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

static nk_capability_kernels_t const *nk_terrain_packed_shape_f32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_packed_shape_f32_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_packed_shape_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_packed_shape_f32_rocm,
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

static nk_capability_kernels_t const *nk_terrain_heights_packed_f32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_heights_packed_f32_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_heights_packed_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_terrain_heights_packed_f32_rocm,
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

static nk_capability_kernels_t const *nk_clearances_packed_f32_capabilities(void) {
    enum { kept_k = NUMKONG_FAMILY_GEOSPATIAL && NUMKONG_DTYPE_F32 };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_clearances_packed_f32_serial,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_clearances_packed_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_clearances_packed_f32_rocm,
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

NUMKONG_API nk_status_t nk_sqeuclideans3d_i32_best(nk_i32_t const *a, nk_size_t rows, nk_i32_t const *b,
                                                   nk_size_t columns, nk_u64_t *results, nk_size_t results_stride,
                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_sqeuclideans3d_i32_capabilities();
    nk_sqeuclideans3d_punned_t const kernel = (nk_sqeuclideans3d_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, rows, b, columns, results, results_stride, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_sqeuclideans3d_f64_best(nk_f64_t const *a, nk_size_t rows, nk_f64_t const *b,
                                                   nk_size_t columns, nk_f64_t *results, nk_size_t results_stride,
                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_sqeuclideans3d_f64_capabilities();
    nk_sqeuclideans3d_punned_t const kernel = (nk_sqeuclideans3d_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, rows, b, columns, results, results_stride, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_haversines_pack_size_f64_best(nk_size_t points, nk_workspace_t *workspace,
                                                         nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_haversines_pack_size_f64_capabilities();
    nk_geospatial_pack_size_punned_t const kernel = (nk_geospatial_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                      lists);
    if (kernel) return kernel(points, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_vincentys_pack_size_f64_best(nk_size_t points, nk_workspace_t *workspace,
                                                        nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_vincentys_pack_size_f64_capabilities();
    nk_geospatial_pack_size_punned_t const kernel = (nk_geospatial_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                      lists);
    if (kernel) return kernel(points, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_haversines_pack_f64_best(nk_f64_t const *latitudes, nk_f64_t const *longitudes,
                                                    nk_size_t count, void *packed, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_haversines_pack_f64_capabilities();
    nk_geospatial_pack_punned_t const kernel = (nk_geospatial_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(latitudes, longitudes, count, packed, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_vincentys_pack_f64_best(nk_f64_t const *latitudes, nk_f64_t const *longitudes,
                                                   nk_size_t count, void *packed, nk_capability_t capabilities,
                                                   nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_vincentys_pack_f64_capabilities();
    nk_geospatial_pack_punned_t const kernel = (nk_geospatial_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(latitudes, longitudes, count, packed, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_haversines_packed_shape_f64_best(void const *packed, nk_size_t *points,
                                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_haversines_packed_shape_f64_capabilities();
    nk_geospatial_packed_shape_punned_t const kernel = (nk_geospatial_packed_shape_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(packed, points, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_vincentys_packed_shape_f64_best(void const *packed, nk_size_t *points,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_vincentys_packed_shape_f64_capabilities();
    nk_geospatial_packed_shape_punned_t const kernel = (nk_geospatial_packed_shape_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(packed, points, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_haversines_packed_f64_best(void const *a_packed, nk_size_t rows, void const *b_packed,
                                                      nk_size_t columns, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_haversines_packed_f64_capabilities();
    nk_geospatial_packed_punned_t const kernel = (nk_geospatial_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_packed, rows, b_packed, columns, results, results_stride, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_vincentys_packed_f64_best(void const *a_packed, nk_size_t rows, void const *b_packed,
                                                     nk_size_t columns, nk_f64_t *results, nk_size_t results_stride,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_vincentys_packed_f64_capabilities();
    nk_geospatial_packed_punned_t const kernel = (nk_geospatial_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a_packed, rows, b_packed, columns, results, results_stride, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_terrain_pack_size_f32_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_terrain_pack_size_f32_capabilities();
    nk_terrain_pack_size_punned_t const kernel = (nk_terrain_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    if (kernel) return kernel(rows, columns, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_terrain_pack_f32_best(nk_f32_t const *heights, nk_size_t rows, nk_size_t columns,
                                                 nk_size_t heights_stride, nk_f64_t row_metres, nk_f64_t column_metres,
                                                 void *packed, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_terrain_pack_f32_capabilities();
    nk_terrain_pack_punned_t const kernel = (nk_terrain_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(heights, rows, columns, heights_stride, row_metres, column_metres, packed, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_terrain_packed_shape_f32_best(void const *packed, nk_size_t *rows, nk_size_t *columns,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_terrain_packed_shape_f32_capabilities();
    nk_terrain_packed_shape_punned_t const kernel = (nk_terrain_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                      lists);
    return kernel ? kernel(packed, rows, columns, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_terrain_heights_packed_f32_best(nk_f32_t const *heights, void const *packed,
                                                           nk_f32_t const *points, nk_size_t count, nk_f32_t *results,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_terrain_heights_packed_f32_capabilities();
    nk_terrain_heights_packed_punned_t const kernel = (nk_terrain_heights_packed_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(heights, packed, points, count, results, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_clearances_packed_f32_best(nk_f32_t const *heights, void const *packed,
                                                      nk_f32_t const *viewpoints, nk_f32_t const *views, nk_size_t rows,
                                                      nk_f32_t const *targets, nk_size_t columns, nk_f64_t refraction,
                                                      nk_f32_t *results, nk_size_t results_stride,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_clearances_packed_f32_capabilities();
    nk_clearances_packed_punned_t const kernel = (nk_clearances_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(heights, packed, viewpoints, views, rows, targets, columns, refraction, results,
                           results_stride, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_geospatial_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                                  nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_capability_kernels_t const *lists = NUMKONG_NULL;
    switch (dtype) {
    case nk_i32_k:
        if (kind == nk_kernel_sqeuclideans3d_k) lists = nk_sqeuclideans3d_i32_capabilities();
        break;
    case nk_f64_k:
        switch (kind) {
        case nk_kernel_sqeuclideans3d_k: lists = nk_sqeuclideans3d_f64_capabilities(); break;
        case nk_kernel_haversines_pack_size_k: lists = nk_haversines_pack_size_f64_capabilities(); break;
        case nk_kernel_haversines_pack_k: lists = nk_haversines_pack_f64_capabilities(); break;
        case nk_kernel_haversines_packed_shape_k: lists = nk_haversines_packed_shape_f64_capabilities(); break;
        case nk_kernel_haversines_packed_k: lists = nk_haversines_packed_f64_capabilities(); break;
        case nk_kernel_vincentys_pack_size_k: lists = nk_vincentys_pack_size_f64_capabilities(); break;
        case nk_kernel_vincentys_pack_k: lists = nk_vincentys_pack_f64_capabilities(); break;
        case nk_kernel_vincentys_packed_shape_k: lists = nk_vincentys_packed_shape_f64_capabilities(); break;
        case nk_kernel_vincentys_packed_k: lists = nk_vincentys_packed_f64_capabilities(); break;
        default: break;
        }
        break;
    case nk_f32_k:
        switch (kind) {
        case nk_kernel_terrain_pack_size_k: lists = nk_terrain_pack_size_f32_capabilities(); break;
        case nk_kernel_terrain_pack_k: lists = nk_terrain_pack_f32_capabilities(); break;
        case nk_kernel_terrain_packed_shape_k: lists = nk_terrain_packed_shape_f32_capabilities(); break;
        case nk_kernel_terrain_heights_packed_k: lists = nk_terrain_heights_packed_f32_capabilities(); break;
        case nk_kernel_clearances_packed_k: lists = nk_clearances_packed_f32_capabilities(); break;
        default: break;
        }
        break;
    default: break;
    }
    *kernel = lists ? nk_kernel_pick_(capabilities, lists) : (nk_kernel_punned_t)NUMKONG_NULL;
    *capability = *kernel ? nk_capability_pick_(capabilities, lists) : 0;
    return *kernel ? nk_success_k : lists ? nk_kernel_miss_(lists) : nk_missing_kernel_k;
}
