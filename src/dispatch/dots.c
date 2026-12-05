/**
 *  @file src/dispatch/dots.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Batched dot products: capability lists, @c _best dispatch points, @c nk_dots_find_kernel.
 */
#include "dispatch.h"
#include "numkong/dots.h"

static nk_capability_kernels_t const *nk_dots_pack_size_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_bf16_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                    nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_bf16_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_skylake,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_f16_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                   nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_f16_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_e4m3_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                    nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_e4m3_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_sapphireamx,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_e5m2_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                    nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_e5m2_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_e2m3_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                    nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_e2m3_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_e2m1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e2m1_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_e2m1_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                    nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_e2m1_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_nvfp4_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                     nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_nvfp4_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_pack_size_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_pack_size_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                   ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED  ? 0
                 : NUMKONG_TARGET_SKYLAKE  ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME      ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON     ? nk_cap_neon_index_k
                                           : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e2m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e2m3_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_pack_size_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e3m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e3m2_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_pack_size_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_mxfp4_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                     nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_mxfp4_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_pack_size_mxfp8e4m3_best(nk_size_t columns, nk_size_t depth,
                                                         nk_capability_t capabilities, nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_mxfp8e4m3_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_pack_size_mxfp6e2m3_best(nk_size_t columns, nk_size_t depth,
                                                         nk_capability_t capabilities, nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_mxfp6e2m3_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_pack_size_mxfp6e3m2_best(nk_size_t columns, nk_size_t depth,
                                                         nk_capability_t capabilities, nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_mxfp6e3m2_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_pack_size_mxfp8e5m2_best(nk_size_t columns, nk_size_t depth,
                                                         nk_capability_t capabilities, nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_mxfp8e5m2_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_e3m2_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                    nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_e3m2_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_powermma,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_f32_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                   nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_f32_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_loongsonasx,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_f64_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                   nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_f64_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_i8_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                  nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_i8_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_u8_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                  nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_u8_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_i4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_i4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_i4_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                  nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_i4_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_u4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_u4_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                  nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_u4_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_size_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEBI32     ? nk_cap_smebi32_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_size_u1_loongsonasx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smebi32_k * NUMKONG_TARGET_SMEBI32 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX |
             nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_size_u1_best(nk_size_t columns, nk_size_t depth, nk_capability_t capabilities,
                                                  nk_size_t *bytes) {
    nk_capability_kernels_t const *lists = nk_dots_pack_size_u1_capabilities();
    nk_dots_pack_size_punned_t const kernel = (nk_dots_pack_size_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(columns, depth, bytes) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_bf16_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_bf16_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_skylake,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_f16_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_f16_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e4m3_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_e4m3_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_sapphireamx,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e5m2_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_e5m2_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e2m3_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_e2m3_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_e2m1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e2m1_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e2m1_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_e2m1_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_nvfp4_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                        nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_nvfp4_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_packed_shape_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_packed_shape_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                   ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED  ? 0
                 : NUMKONG_TARGET_SKYLAKE  ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME      ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON     ? nk_cap_neon_index_k
                                           : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e2m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e2m3_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_packed_shape_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e3m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e3m2_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_packed_shape_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_shape_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp4_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                        nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_mxfp4_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp8e4m3_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_mxfp8e4m3_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp6e2m3_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_mxfp6e2m3_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp6e3m2_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_mxfp6e3m2_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_packed_shape_mxfp8e5m2_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_mxfp8e5m2_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_e3m2_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_e3m2_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_powermma,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_f32_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_f32_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_loongsonasx,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_f64_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_f64_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_i8_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_i8_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_u8_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_u8_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_i4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_i4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_i4_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_i4_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_u4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_u4_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_u4_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_shape_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEBI32     ? nk_cap_smebi32_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_shape_u1_loongsonasx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smebi32_k * NUMKONG_TARGET_SMEBI32 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX |
             nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_shape_u1_best(void const *packed, nk_size_t *columns, nk_size_t *depth,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_shape_u1_capabilities();
    nk_dots_packed_shape_punned_t const kernel = (nk_dots_packed_shape_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(packed, columns, depth, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_bf16_best(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                               nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                               nk_size_t columns_end, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_bf16_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_skylake,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_f16_best(nk_f16_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                              void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_f16_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_e4m3_best(nk_e4m3_t const *b, nk_size_t columns, nk_size_t depth,
                                               nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                               nk_size_t columns_end, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_e4m3_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_sapphireamx,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_e5m2_best(nk_e5m2_t const *b, nk_size_t columns, nk_size_t depth,
                                               nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                               nk_size_t columns_end, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_e5m2_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_e2m3_best(nk_e2m3_t const *b, nk_size_t columns, nk_size_t depth,
                                               nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                               nk_size_t columns_end, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_e2m3_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_e2m1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e2m1_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_e2m1_best(nk_e2m1x2_t const *b, nk_size_t columns, nk_size_t depth,
                                               nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                               nk_size_t columns_end, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_e2m1_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_nvfp4_best(nk_nvfp4_cref_t const *b, nk_size_t columns, nk_size_t depth,
                                                nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                nk_size_t columns_end, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_nvfp4_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_pack_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_pack_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                   ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED  ? 0
                 : NUMKONG_TARGET_SKYLAKE  ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME      ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON     ? nk_cap_neon_index_k
                                           : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e2m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e2m3_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_pack_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e3m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e3m2_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_pack_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_mxfp4_best(nk_mxfp4_cref_t const *b, nk_size_t columns, nk_size_t depth,
                                                nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                nk_size_t columns_end, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_mxfp4_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_pack_mxfp8e4m3_best(nk_mxfp8e4m3_cref_t const *b, nk_size_t columns, nk_size_t depth,
                                                    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                    nk_size_t columns_end, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_mxfp8e4m3_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_pack_mxfp6e2m3_best(nk_mxfp6e2m3_cref_t const *b, nk_size_t columns, nk_size_t depth,
                                                    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                    nk_size_t columns_end, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_mxfp6e2m3_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_pack_mxfp6e3m2_best(nk_mxfp6e3m2_cref_t const *b, nk_size_t columns, nk_size_t depth,
                                                    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                    nk_size_t columns_end, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_mxfp6e3m2_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_pack_mxfp8e5m2_best(nk_mxfp8e5m2_cref_t const *b, nk_size_t columns, nk_size_t depth,
                                                    nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                    nk_size_t columns_end, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_mxfp8e5m2_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_e3m2_best(nk_e3m2_t const *b, nk_size_t columns, nk_size_t depth,
                                               nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                               nk_size_t columns_end, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_e3m2_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_powermma,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_f32_best(nk_f32_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                              void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_f32_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_loongsonasx,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_f64_best(nk_f64_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                              void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_f64_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_i8_best(nk_i8_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                             void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_i8_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_u8_best(nk_u8_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                             void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_u8_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_i4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_i4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_i4_best(nk_i4x2_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                             void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_i4_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_u4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_u4_best(nk_u4x2_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                             void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_u4_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEBI32     ? nk_cap_smebi32_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_u1_loongsonasx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smebi32_k * NUMKONG_TARGET_SMEBI32 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX |
             nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_u1_best(nk_u1x8_t const *b, nk_size_t columns, nk_size_t depth, nk_size_t b_stride,
                                             void *b_packed, nk_size_t columns_begin, nk_size_t columns_end,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_u1_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_bf16_best(nk_bf16_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                 nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_bf16_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_skylake,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_f16_best(nk_f16_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_f16_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_e4m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_e4m3_best(nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                 nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_e4m3_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_sapphireamx,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_e5m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_e5m2_best(nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                 nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_e5m2_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_e2m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_e2m3_best(nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                 nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_e2m3_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_e2m1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_e2m1_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e2m1_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_e2m1_best(nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                 nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_e2m1_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_nvfp4_best(nk_nvfp4_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                  nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                  nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                  nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                  nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_nvfp4_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_packed_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_packed_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                   ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED  ? 0
                 : NUMKONG_TARGET_SKYLAKE  ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME      ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON     ? nk_cap_neon_index_k
                                           : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e2m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e2m3_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_packed_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e3m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e3m2_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_packed_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_mxfp4_best(nk_mxfp4_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                  nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                  nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                  nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                  nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_mxfp4_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_packed_mxfp8e4m3_best(nk_mxfp8e4m3_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                      nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                      nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                      nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_mxfp8e4m3_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_packed_mxfp6e2m3_best(nk_mxfp6e2m3_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                      nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                      nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                      nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_mxfp6e2m3_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_packed_mxfp6e3m2_best(nk_mxfp6e3m2_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                      nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                      nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                      nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_mxfp6e3m2_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_packed_mxfp8e5m2_best(nk_mxfp8e5m2_cref_t const *a, void const *b_packed, nk_f32_t *c,
                                                      nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                      nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                      nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_mxfp8e5m2_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_e3m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_e3m2_best(nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                 nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_e3m2_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_powermma,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_f32_best(nk_f32_t const *a, void const *b_packed, nk_f64_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_f32_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_loongsonasx,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_f64_best(nk_f64_t const *a, void const *b_packed, nk_f64_t *c, nk_size_t rows,
                                                nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                                nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_f64_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_i8_best(nk_i8_t const *a, void const *b_packed, nk_i32_t *c, nk_size_t rows,
                                               nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                               nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                               nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_i8_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_u8_best(nk_u8_t const *a, void const *b_packed, nk_u32_t *c, nk_size_t rows,
                                               nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                               nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                               nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_u8_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_i4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_i4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_i4_best(nk_i4x2_t const *a, void const *b_packed, nk_i32_t *c, nk_size_t rows,
                                               nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                               nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                               nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_i4_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_u4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_u4_best(nk_u4x2_t const *a, void const *b_packed, nk_u32_t *c, nk_size_t rows,
                                               nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                               nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                               nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_u4_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEBI32     ? nk_cap_smebi32_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_u1_loongsonasx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smebi32_k * NUMKONG_TARGET_SMEBI32 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX |
             nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_u1_best(nk_u1x8_t const *a, void const *b_packed, nk_u32_t *c, nk_size_t rows,
                                               nk_size_t columns, nk_size_t depth, nk_size_t a_stride,
                                               nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes,
                                               nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_u1_capabilities();
    nk_dots_packed_punned_t const kernel = (nk_dots_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_bf16_best(nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_bf16_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_skylake,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_f16_best(nk_f16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                   nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_f16_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e4m3_best(nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_e4m3_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_sapphireamx,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e5m2_best(nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_e5m2_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e2m3_best(nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_e2m3_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_e2m1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e2m1_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e2m1_best(nk_e2m1x2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_e2m1_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_nvfp4_best(nk_nvfp4_cref_t const *vectors, nk_size_t vector_count,
                                                     nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                     nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end,
                                                     void *workspace, nk_size_t workspace_bytes,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_nvfp4_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_symmetric_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_symmetric_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                   ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED  ? 0
                 : NUMKONG_TARGET_SKYLAKE  ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME      ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON     ? nk_cap_neon_index_k
                                           : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e2m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e2m3_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

static nk_capability_kernels_t const *nk_dots_symmetric_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e3m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e3m2_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}
static nk_capability_kernels_t const *nk_dots_symmetric_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_mxfp4_best(nk_mxfp4_cref_t const *vectors, nk_size_t vector_count,
                                                     nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                     nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end,
                                                     void *workspace, nk_size_t workspace_bytes,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_mxfp4_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_symmetric_mxfp8e4m3_best(nk_mxfp8e4m3_cref_t const *vectors, nk_size_t vector_count,
                                                         nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                         nk_size_t result_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_mxfp8e4m3_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_symmetric_mxfp6e2m3_best(nk_mxfp6e2m3_cref_t const *vectors, nk_size_t vector_count,
                                                         nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                         nk_size_t result_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_mxfp6e2m3_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_symmetric_mxfp6e3m2_best(nk_mxfp6e3m2_cref_t const *vectors, nk_size_t vector_count,
                                                         nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                         nk_size_t result_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_mxfp6e3m2_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}
NUMKONG_API nk_status_t nk_dots_symmetric_mxfp8e5m2_best(nk_mxfp8e5m2_cref_t const *vectors, nk_size_t vector_count,
                                                         nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                         nk_size_t result_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_mxfp8e5m2_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_e3m2_best(nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                    nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_e3m2_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_powermma,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_f32_best(nk_f32_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f64_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                   nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_f32_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_loongsonasx,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_f64_best(nk_f64_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                   nk_size_t stride, nk_f64_t *result, nk_size_t result_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                   nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_f64_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_i8_best(nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                  nk_size_t stride, nk_i32_t *result, nk_size_t result_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                  nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                  nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_i8_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_u8_best(nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                  nk_size_t stride, nk_u32_t *result, nk_size_t result_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                  nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                  nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_u8_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_i4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_i4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_i4_best(nk_i4x2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                  nk_size_t stride, nk_i32_t *result, nk_size_t result_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                  nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                  nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_i4_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_u4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_u4_best(nk_u4x2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                  nk_size_t stride, nk_u32_t *result, nk_size_t result_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                  nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                  nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_u4_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEBI32     ? nk_cap_smebi32_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_u1_loongsonasx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smebi32_k * NUMKONG_TARGET_SMEBI32 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX |
             nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_u1_best(nk_u1x8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                  nk_size_t stride, nk_u32_t *result, nk_size_t result_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                  nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                  nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_u1_capabilities();
    nk_dots_symmetric_punned_t const kernel = (nk_dots_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_bf16_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_workspace_t *workspace, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_bf16_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_skylake,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_f16_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities,
                                                          nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_f16_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e4m3_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_workspace_t *workspace, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_e4m3_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_sapphireamx,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e5m2_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_workspace_t *workspace, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_e5m2_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e2m3_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_workspace_t *workspace, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_e2m3_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_e2m1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_e2m1_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e2m1_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_workspace_t *workspace, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_e2m1_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_nvfp4_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_workspace_t *workspace, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_nvfp4_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp4_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_workspace_t *workspace, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_mxfp4_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp8e4m3_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_mxfp8e4m3_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                   ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED  ? 0
                 : NUMKONG_TARGET_SKYLAKE  ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME      ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON     ? nk_cap_neon_index_k
                                           : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e2m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e2m3_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp6e2m3_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_mxfp6e2m3_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e3m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e3m2_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp6e3m2_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_mxfp6e3m2_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_mxfp8e5m2_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_mxfp8e5m2_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_packed_workspace_e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_e3m2_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_workspace_t *workspace, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_e3m2_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_powermma,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_f32_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities,
                                                          nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_f32_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_loongsonasx,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_f64_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities,
                                                          nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_f64_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_i8_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities,
                                                         nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_i8_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_u8_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities,
                                                         nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_u8_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_i4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_i4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_i4_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities,
                                                         nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_i4_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_u4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_u4_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities,
                                                         nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_u4_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_workspace_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEBI32     ? nk_cap_smebi32_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_workspace_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_packed_workspace_u1_loongsonasx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smebi32_k * NUMKONG_TARGET_SMEBI32 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX |
             nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_packed_workspace_u1_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities,
                                                         nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_workspace_u1_capabilities();
    nk_dots_packed_workspace_punned_t const kernel = (nk_dots_packed_workspace_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_bf16_best(nk_size_t vector_count, nk_size_t depth,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_bf16_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_skylake,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_f16_best(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_f16_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e4m3_best(nk_size_t vector_count, nk_size_t depth,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_e4m3_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_DIAMOND     ? nk_cap_diamond_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_serial,
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_genoa,
#endif
#if NUMKONG_TARGET_DIAMOND
        best_k > nk_cap_diamond_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_diamond,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_sapphireamx,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_diamond_k * NUMKONG_TARGET_DIAMOND | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e5m2_best(nk_size_t vector_count, nk_size_t depth,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_e5m2_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e2m3_best(nk_size_t vector_count, nk_size_t depth,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_e2m3_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_e2m1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_sierra,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_skylake,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER       ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e2m1_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_alder_k * NUMKONG_TARGET_ALDER | nk_cap_sierra_k * NUMKONG_TARGET_SIERRA |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e2m1_best(nk_size_t vector_count, nk_size_t depth,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_e2m1_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_nvfp4_best(nk_size_t vector_count, nk_size_t depth,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_workspace_t *workspace, nk_capability_t capabilities,
                                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_nvfp4_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp4_best(nk_size_t vector_count, nk_size_t depth,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_workspace_t *workspace, nk_capability_t capabilities,
                                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_mxfp4_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp8e4m3_best(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace,
                                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_mxfp8e4m3_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                   ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED  ? 0
                 : NUMKONG_TARGET_SKYLAKE  ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME      ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON     ? nk_cap_neon_index_k
                                           : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e2m3_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e2m3_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e2m3_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp6e2m3_best(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace,
                                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_mxfp6e2m3_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e3m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e3m2_skylake,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp6e3m2_best(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace,
                                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_mxfp6e3m2_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_sme,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_sapphireamx,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_blackwell,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {0, nk_no_kernels_},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_mxfp8e5m2_best(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace,
                                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_mxfp8e5m2_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_E3M2,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFP8     ? nk_cap_neonfp8_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_neonsdot,
#endif
#if NUMKONG_TARGET_NEONFP8
        best_k > nk_cap_neonfp8_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_neonfp8,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_skylake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                       ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED      ? 0
                      : NUMKONG_TARGET_BLACKWELLRTX ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL    ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE       ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA         ? nk_cap_cuda_index_k
                                                    : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_blackwellrtx,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_cdna5,
#endif
    };
    enum {
        metal_best_k = !kept_k                  ? nk_cap_end_index_k
                       : NUMKONG_MULTIVERSIONED ? 0
                       : NUMKONG_TARGET_APPLE10 ? nk_cap_apple10_index_k
                       : NUMKONG_TARGET_APPLE9  ? nk_cap_apple9_index_k
                       : NUMKONG_TARGET_METAL   ? nk_cap_metal_index_k
                                                : 0,
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_neonfp8_k * NUMKONG_TARGET_NEONFP8 |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_e3m2_best(nk_size_t vector_count, nk_size_t depth,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_e3m2_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_powermma,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f32_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_f32_best(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_f32_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_f64_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F64,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_loongsonasx,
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
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_ampere,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_f64_rocm,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_f64_best(nk_size_t vector_count, nk_size_t depth,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_workspace_t *workspace, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_f64_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_i8_best(nk_size_t vector_count, nk_size_t depth,
                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                            nk_workspace_t *workspace, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_i8_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_u8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_SIERRA      ? nk_cap_sierra_index_k
                 : NUMKONG_TARGET_ALDER       ? nk_cap_alder_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_haswell,
#endif
#if NUMKONG_TARGET_ALDER
        best_k > nk_cap_alder_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_alder,
#endif
#if NUMKONG_TARGET_SIERRA
        best_k > nk_cap_sierra_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_sierra,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_powermma,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_alder_k * NUMKONG_TARGET_ALDER |
             nk_cap_sierra_k * NUMKONG_TARGET_SIERRA | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_u8_best(nk_size_t vector_count, nk_size_t depth,
                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                            nk_workspace_t *workspace, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_u8_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_i4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_I4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_i4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_i4_best(nk_size_t vector_count, nk_size_t depth,
                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                            nk_workspace_t *workspace, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_i4_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_u4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U4,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_serial,
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_icelake,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                    ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED   ? 0
                      : NUMKONG_TARGET_BLACKWELL ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER    ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE    ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA      ? nk_cap_cuda_index_k
                                                 : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_blackwell,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_CDNA3   ? nk_cap_cdna3_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT | nk_cap_sme_k * NUMKONG_TARGET_SME |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_u4_best(nk_size_t vector_count, nk_size_t depth,
                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                            nk_workspace_t *workspace, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_u4_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_symmetric_workspace_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_U1,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEBI32     ? nk_cap_smebi32_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_symmetric_workspace_u1_loongsonasx,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smebi32_k * NUMKONG_TARGET_SMEBI32 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX |
             nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_symmetric_workspace_u1_best(nk_size_t vector_count, nk_size_t depth,
                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                            nk_workspace_t *workspace, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_symmetric_workspace_u1_capabilities();
    nk_dots_symmetric_workspace_punned_t const kernel = (nk_dots_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_transposed_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_V128        ? nk_cap_v128_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT   ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_v128,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_bf16_powermma,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128_k * NUMKONG_TARGET_V128 | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_best(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                          nk_size_t columns_end, nk_capability_t capabilities,
                                                          nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_transposed_bf16_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_transposed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_GRANITEAMX  ? nk_cap_graniteamx_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_skylake,
#endif
#if NUMKONG_TARGET_GRANITEAMX
        best_k > nk_cap_graniteamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_graniteamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f16_powermma,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_graniteamx_k * NUMKONG_TARGET_GRANITEAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_best(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                         nk_size_t columns_end, nk_capability_t capabilities,
                                                         nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_transposed_f16_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_pack_transposed_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F32,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_POWERMMA    ? nk_cap_powermma_index_k
                 : NUMKONG_TARGET_LOONGSONASX ? nk_cap_loongsonasx_index_k
                 : NUMKONG_TARGET_POWERVSX    ? nk_cap_powervsx_index_k
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SMEF64      ? nk_cap_smef64_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_neon,
#endif
#if NUMKONG_TARGET_SMEF64
        best_k > nk_cap_smef64_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_smef64,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_skylake,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_v128relaxed,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_loongsonasx,
#endif
#if NUMKONG_TARGET_POWERMMA
        best_k > nk_cap_powermma_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_pack_transposed_f32_powermma,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_smef64_k * NUMKONG_TARGET_SMEF64 |
             nk_cap_haswell_k * NUMKONG_TARGET_HASWELL | nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED |
             nk_cap_powervsx_k * NUMKONG_TARGET_POWERVSX | nk_cap_loongsonasx_k * NUMKONG_TARGET_LOONGSONASX |
             nk_cap_powermma_k * NUMKONG_TARGET_POWERMMA,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_dots_pack_transposed_f32_best(nk_f32_t const *b, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                         nk_size_t columns_end, nk_capability_t capabilities,
                                                         nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_pack_transposed_f32_capabilities();
    nk_dots_pack_punned_t const kernel = (nk_dots_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(b, columns, depth, b_stride, b_packed, columns_begin, columns_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_gradients_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_gradients_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_gradients_bf16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_gradients_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_gradients_bf16_skylake,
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

NUMKONG_API nk_status_t nk_dots_packed_gradients_bf16_best(nk_f32_t const *c_gradient, nk_bf16_t const *a,
                                                           nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t depth, nk_size_t c_gradient_stride,
                                                           nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_gradients_bf16_capabilities();
    nk_dots_packed_gradients_punned_t const kernel = (nk_dots_packed_gradients_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(c_gradient, a, b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                           b_gradient_stride, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_dots_packed_gradients_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_DOTS && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_gradients_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_gradients_f16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_gradients_f16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_dots_packed_gradients_f16_skylake,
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

NUMKONG_API nk_status_t nk_dots_packed_gradients_f16_best(nk_f32_t const *c_gradient, nk_f16_t const *a,
                                                          nk_f32_t *b_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t depth, nk_size_t c_gradient_stride,
                                                          nk_size_t a_stride, nk_size_t b_gradient_stride,
                                                          nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_dots_packed_gradients_f16_capabilities();
    nk_dots_packed_gradients_punned_t const kernel = (nk_dots_packed_gradients_punned_t)nk_kernel_pick_(capabilities,
                                                                                                        lists);
    return kernel ? kernel(c_gradient, a, b_gradient, rows, columns, depth, c_gradient_stride, a_stride,
                           b_gradient_stride, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_dots_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                            nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_capability_kernels_t const *lists = NUMKONG_NULL;
    switch (dtype) {
    case nk_f64_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_f64_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_f64_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_f64_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_f64_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_f64_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_f64_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_f64_capabilities(); break;
        default: break;
        }
        break;
    case nk_f32_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_f32_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_f32_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_f32_capabilities(); break;
        case nk_kernel_dots_pack_transposed_k: lists = nk_dots_pack_transposed_f32_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_f32_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_f32_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_f32_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_f32_capabilities(); break;
        default: break;
        }
        break;
    case nk_bf16_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_bf16_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_bf16_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_bf16_capabilities(); break;
        case nk_kernel_dots_pack_transposed_k: lists = nk_dots_pack_transposed_bf16_capabilities(); break;
        case nk_kernel_dots_packed_gradients_k: lists = nk_dots_packed_gradients_bf16_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_bf16_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_bf16_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_bf16_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_bf16_capabilities(); break;
        default: break;
        }
        break;
    case nk_f16_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_f16_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_f16_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_f16_capabilities(); break;
        case nk_kernel_dots_pack_transposed_k: lists = nk_dots_pack_transposed_f16_capabilities(); break;
        case nk_kernel_dots_packed_gradients_k: lists = nk_dots_packed_gradients_f16_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_f16_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_f16_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_f16_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_f16_capabilities(); break;
        default: break;
        }
        break;
    case nk_e5m2_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_e5m2_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_e5m2_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_e5m2_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_e5m2_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_e5m2_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_e5m2_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_e5m2_capabilities(); break;
        default: break;
        }
        break;
    case nk_e4m3_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_e4m3_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_e4m3_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_e4m3_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_e4m3_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_e4m3_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_e4m3_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_e4m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_e3m2_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_e3m2_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_e3m2_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_e3m2_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_e3m2_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_e3m2_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_e3m2_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_e3m2_capabilities(); break;
        default: break;
        }
        break;
    case nk_e2m3_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_e2m3_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_e2m3_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_e2m3_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_e2m3_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_e2m3_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_e2m3_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_e2m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_e2m1_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_e2m1_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_e2m1_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_e2m1_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_e2m1_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_e2m1_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_e2m1_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_e2m1_capabilities(); break;
        default: break;
        }
        break;
    case nk_nvfp4_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_nvfp4_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_nvfp4_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_nvfp4_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_nvfp4_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_nvfp4_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_nvfp4_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_nvfp4_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp4_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_mxfp4_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_mxfp4_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_mxfp4_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_mxfp4_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_mxfp4_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_mxfp4_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_mxfp4_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp8e4m3_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_mxfp8e4m3_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_mxfp8e4m3_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_mxfp8e4m3_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_mxfp8e4m3_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_mxfp8e4m3_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_mxfp8e4m3_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_mxfp8e4m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp6e2m3_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_mxfp6e2m3_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_mxfp6e2m3_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_mxfp6e2m3_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_mxfp6e2m3_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_mxfp6e2m3_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_mxfp6e2m3_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_mxfp6e2m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp6e3m2_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_mxfp6e3m2_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_mxfp6e3m2_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_mxfp6e3m2_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_mxfp6e3m2_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_mxfp6e3m2_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_mxfp6e3m2_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_mxfp6e3m2_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp8e5m2_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_mxfp8e5m2_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_mxfp8e5m2_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_mxfp8e5m2_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_mxfp8e5m2_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_mxfp8e5m2_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_mxfp8e5m2_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_mxfp8e5m2_capabilities(); break;
        default: break;
        }
        break;
    case nk_i8_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_i8_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_i8_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_i8_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_i8_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_i8_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_i8_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_i8_capabilities(); break;
        default: break;
        }
        break;
    case nk_i4_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_i4_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_i4_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_i4_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_i4_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_i4_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_i4_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_i4_capabilities(); break;
        default: break;
        }
        break;
    case nk_u8_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_u8_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_u8_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_u8_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_u8_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_u8_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_u8_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_u8_capabilities(); break;
        default: break;
        }
        break;
    case nk_u4_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_u4_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_u4_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_u4_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_u4_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_u4_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_u4_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_u4_capabilities(); break;
        default: break;
        }
        break;
    case nk_u1_k:
        switch (kind) {
        case nk_kernel_dots_pack_size_k: lists = nk_dots_pack_size_u1_capabilities(); break;
        case nk_kernel_dots_packed_shape_k: lists = nk_dots_packed_shape_u1_capabilities(); break;
        case nk_kernel_dots_pack_k: lists = nk_dots_pack_u1_capabilities(); break;
        case nk_kernel_dots_packed_k: lists = nk_dots_packed_u1_capabilities(); break;
        case nk_kernel_dots_symmetric_k: lists = nk_dots_symmetric_u1_capabilities(); break;
        case nk_kernel_dots_packed_workspace_k: lists = nk_dots_packed_workspace_u1_capabilities(); break;
        case nk_kernel_dots_symmetric_workspace_k: lists = nk_dots_symmetric_workspace_u1_capabilities(); break;
        default: break;
        }
        break;
    default: break;
    }
    *kernel = lists ? nk_kernel_pick_(capabilities, lists) : (nk_kernel_punned_t)NUMKONG_NULL;
    *capability = *kernel ? nk_capability_pick_(capabilities, lists) : 0;
    return *kernel ? nk_success_k : lists ? nk_kernel_miss_(lists) : nk_missing_kernel_k;
}
