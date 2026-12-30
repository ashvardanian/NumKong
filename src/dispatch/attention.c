/**
 *  @file src/dispatch/attention.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief The attention capability lists, @c _best dispatch points and @c nk_attention_find_kernel.
 */
#include "dispatch.h"          // `nk_capability_kernels_t`
#include "numkong/attention.h" // `nk_attention_pack_size_bf16_best`

static nk_capability_kernels_t const *nk_attention_pack_size_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_bf16_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_pack_size_f16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_size_f16_blackwellultra,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_size_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_f16_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_DIAMONDAMX  ? nk_cap_diamondamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_DIAMONDAMX
        best_k > nk_cap_diamondamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_diamondamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_blackwellultra,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_diamondamx_k * NUMKONG_TARGET_DIAMONDAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 |
             nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_e4m3_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_pack_size_i8_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_size_i8_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_i8_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_NVFP4,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_pack_size_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_nvfp4_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP4,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_mxfp4_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E2M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_mxfp6e2m3_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E3M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_mxfp6e3m2_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E4M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_mxfp8e4m3_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_size_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E5M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_pack_size_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_capability_kernels_t const *lists = nk_attention_pack_size_mxfp8e5m2_capabilities();
    nk_attention_pack_size_punned_t const kernel = (nk_attention_pack_size_punned_t)nk_kernel_pick_(capabilities,
                                                                                                    lists);
    if (kernel) return kernel(key_value_head_count, depth, token_count, segment_count, workspace);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_best(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_bf16_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_blackwellultra,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_best(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_f16_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_DIAMONDAMX  ? nk_cap_diamondamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_DIAMONDAMX
        best_k > nk_cap_diamondamx_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_diamondamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_blackwellultra,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_diamondamx_k * NUMKONG_TARGET_DIAMONDAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 |
             nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_best(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_e4m3_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_best(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_i8_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_NVFP4,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_best(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_nvfp4_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP4,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_best(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_mxfp4_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E2M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_mxfp6e2m3_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E3M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_mxfp6e3m2_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E4M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_mxfp8e4m3_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_shape_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E5M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_shape_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_shape_mxfp8e5m2_capabilities();
    nk_attention_packed_shape_punned_t const kernel = (nk_attention_packed_shape_punned_t)nk_kernel_pick_(capabilities,
                                                                                                          lists);
    return kernel ? kernel(key_value_packed, key_value_head_count, depth, segments, key_offsets, key_lengths, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_bf16_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_pack_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_bf16_t const *keys,
                                                    nk_size_t key_stride, nk_bf16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_bf16_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_f16_blackwellultra,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                   nk_f16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_f16_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_DIAMONDAMX  ? nk_cap_diamondamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_DIAMONDAMX
        best_k > nk_cap_diamondamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_diamondamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_pack_e4m3_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_e4m3_blackwellultra,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_diamondamx_k * NUMKONG_TARGET_DIAMONDAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 |
             nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_e4m3_t const *keys,
                                                    nk_size_t key_stride, nk_e4m3_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_e4m3_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_i8_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                  nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                  nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_i8_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_append_bf16_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_append_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_bf16_t const *keys, nk_size_t key_stride,
                                                      nk_bf16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_bf16_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_append_f16_blackwellultra,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_append_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_f16_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_DIAMONDAMX  ? nk_cap_diamondamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_DIAMONDAMX
        best_k > nk_cap_diamondamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_diamondamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_append_e4m3_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_append_e4m3_blackwellultra,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_diamondamx_k * NUMKONG_TARGET_DIAMONDAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 |
             nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_e4m3_t const *keys, nk_size_t key_stride,
                                                      nk_e4m3_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_e4m3_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_append_i8_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_append_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_i8_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_NVFP4,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_append_nvfp4_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_append_nvfp4_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_append_nvfp4_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_append_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_nvfp4_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP4,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_mxfp4_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E2M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_append_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_mxfp6e2m3_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E3M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_append_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_mxfp6e3m2_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E4M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_append_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_mxfp8e4m3_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_append_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E5M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_append_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_append_mxfp8e5m2_capabilities();
    nk_attention_append_punned_t const kernel = (nk_attention_append_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, append_counts, segment_count, keys, key_stride, values,
                           value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_NVFP4,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_nvfp4_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP4,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_mxfp4_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E2M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_mxfp6e2m3_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E3M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_mxfp6e3m2_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E4M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_mxfp8e4m3_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_pack_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E5M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_pack_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_pack_mxfp8e5m2_capabilities();
    nk_attention_pack_punned_t const kernel = (nk_attention_pack_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(key_value_head_count, depth, key_offsets, key_lengths, segment_count, keys, key_stride,
                           values, value_stride, key_value_packed, tasks_begin, tasks_end, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_packed_bf16_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_packed_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_bf16_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_cdna5,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_bf16_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_packed_f16_blackwellultra,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_f16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_f16_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_f16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_F16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_ampere,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_blackwellultra,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_f16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL | nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_capability_t capabilities,
                                                               nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_f16_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k             ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED     ? 0
        : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_cdna5,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_gradients_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_bf16_capabilities();
    nk_attention_packed_gradients_punned_t const kernel = (nk_attention_packed_gradients_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel
               ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
                        keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
                        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient,
                        key_value_gradient_stride, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_workspace_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k             ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED     ? 0
        : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL
                                      : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_cdna5,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_bf16_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_rvv_k * NUMKONG_TARGET_RVV |
             nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_workspace_bf16_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_NVFP4,
        best_k = !kept_k         ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED ? 0
        : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
        : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                 : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_gradients_nvfp4_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_nvfp4_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_nvfp4_capabilities();
    nk_attention_packed_gradients_punned_t const kernel = (nk_attention_packed_gradients_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel
               ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
                        keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
                        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient,
                        key_value_gradient_stride, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_workspace_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_NVFP4,
        best_k = !kept_k         ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED ? 0
        : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
        : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                 : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_nvfp4_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_nvfp4_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_workspace_nvfp4_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP4,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp4_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp4_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_mxfp4_capabilities();
    nk_attention_packed_gradients_punned_t const kernel = (nk_attention_packed_gradients_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel
               ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
                        keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
                        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient,
                        key_value_gradient_stride, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_workspace_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP4,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp4_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp4_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_workspace_mxfp4_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E2M3,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp6e2m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp6e2m3_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_mxfp6e2m3_capabilities();
    nk_attention_packed_gradients_punned_t const kernel = (nk_attention_packed_gradients_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel
               ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
                        keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
                        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient,
                        key_value_gradient_stride, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_workspace_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E2M3,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp6e2m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp6e2m3_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_workspace_mxfp6e2m3_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E3M2,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp6e3m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp6e3m2_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_mxfp6e3m2_capabilities();
    nk_attention_packed_gradients_punned_t const kernel = (nk_attention_packed_gradients_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel
               ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
                        keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
                        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient,
                        key_value_gradient_stride, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_workspace_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E3M2,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp6e3m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp6e3m2_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_workspace_mxfp6e3m2_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E4M3,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp8e4m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp8e4m3_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_mxfp8e4m3_capabilities();
    nk_attention_packed_gradients_punned_t const kernel = (nk_attention_packed_gradients_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel
               ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
                        keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
                        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient,
                        key_value_gradient_stride, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_workspace_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E4M3,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp8e4m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp8e4m3_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_workspace_mxfp8e4m3_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E5M2,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp8e5m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_gradients_mxfp8e5m2_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_mxfp8e5m2_capabilities();
    nk_attention_packed_gradients_punned_t const kernel = (nk_attention_packed_gradients_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel
               ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
                        keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
                        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient,
                        key_value_gradient_stride, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
               : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_gradients_workspace_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E5M2,
        best_k = !kept_k           ? nk_cap_end_index_k
        : NUMKONG_MULTIVERSIONED   ? 0
        : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
        : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
        : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                   : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL
                                     : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp8e5m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL
                                    : (nk_kernel_punned_t)&nk_attention_packed_gradients_workspace_mxfp8e5m2_sme,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
        {0, nk_no_kernels_},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_gradients_workspace_mxfp8e5m2_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_DIAMONDAMX  ? nk_cap_diamondamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_DIAMONDAMX
        best_k > nk_cap_diamondamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_diamondamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_packed_e4m3_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_packed_e4m3_blackwellultra,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_diamondamx_k * NUMKONG_TARGET_DIAMONDAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 |
             nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_e4m3_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_DIAMONDAMX  ? nk_cap_diamondamx_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_GENOA       ? nk_cap_genoa_index_k
                 : NUMKONG_TARGET_SKYLAKE     ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM     ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_skylake,
#endif
#if NUMKONG_TARGET_GENOA
        best_k > nk_cap_genoa_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_genoa,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_sapphireamx,
#endif
#if NUMKONG_TARGET_DIAMONDAMX
        best_k > nk_cap_diamondamx_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_diamondamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_blackwellultra,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CDNA5   ? nk_cap_cdna5_index_k
                      : NUMKONG_TARGET_CDNA4   ? nk_cap_cdna4_index_k
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_rocm,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_cdna5,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_skylake_k * NUMKONG_TARGET_SKYLAKE | nk_cap_genoa_k * NUMKONG_TARGET_GENOA |
             nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX | nk_cap_diamondamx_k * NUMKONG_TARGET_DIAMONDAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 |
             nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_e4m3_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_packed_i8_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_i8_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_i8_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_I8,
        best_k = !kept_k                      ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED     ? 0
                 : NUMKONG_TARGET_V128RELAXED ? nk_cap_v128relaxed_index_k
                 : NUMKONG_TARGET_RVV         ? nk_cap_rvv_index_k
                 : NUMKONG_TARGET_SAPPHIREAMX ? nk_cap_sapphireamx_index_k
                 : NUMKONG_TARGET_ICELAKE     ? nk_cap_icelake_index_k
                 : NUMKONG_TARGET_HASWELL     ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_SME         ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONSDOT    ? nk_cap_neonsdot_index_k
                 : NUMKONG_TARGET_NEON        ? nk_cap_neon_index_k
                                              : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_neon,
#endif
#if NUMKONG_TARGET_NEONSDOT
        best_k > nk_cap_neonsdot_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_neonsdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_sme,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_icelake,
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        best_k > nk_cap_sapphireamx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_sapphireamx,
#endif
#if NUMKONG_TARGET_RVV
        best_k > nk_cap_rvv_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_rvv,
#endif
#if NUMKONG_TARGET_V128RELAXED
        best_k > nk_cap_v128relaxed_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_v128relaxed,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_cdna5,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_metal,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_i8_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonsdot_k * NUMKONG_TARGET_NEONSDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME | nk_cap_haswell_k * NUMKONG_TARGET_HASWELL |
             nk_cap_icelake_k * NUMKONG_TARGET_ICELAKE | nk_cap_sapphireamx_k * NUMKONG_TARGET_SAPPHIREAMX |
             nk_cap_rvv_k * NUMKONG_TARGET_RVV | nk_cap_v128relaxed_k * NUMKONG_TARGET_V128RELAXED,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
         cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM | nk_cap_cdna3_k * NUMKONG_TARGET_CDNA3 |
             nk_cap_cdna4_k * NUMKONG_TARGET_CDNA4 | nk_cap_cdna5_k * NUMKONG_TARGET_CDNA5,
         rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple10_k * NUMKONG_TARGET_APPLE10, metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_i8_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_NVFP4,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k ? NUMKONG_NULL
                                                  : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k ? NUMKONG_NULL
                                                    : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_cdna5,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_nvfp4_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_nvfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_NVFP4,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SME     ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONFHM ? nk_cap_neonfhm_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_neon,
#endif
#if NUMKONG_TARGET_NEONFHM
        best_k > nk_cap_neonfhm_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_neonfhm,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                         ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED        ? 0
                      : NUMKONG_TARGET_BLACKWELLULTRA ? nk_cap_blackwellultra_index_k
                      : NUMKONG_TARGET_BLACKWELLRTX   ? nk_cap_blackwellrtx_index_k
                      : NUMKONG_TARGET_BLACKWELL      ? nk_cap_blackwell_index_k
                      : NUMKONG_TARGET_HOPPER         ? nk_cap_hopper_index_k
                      : NUMKONG_TARGET_AMPERE         ? nk_cap_ampere_index_k
                      : NUMKONG_TARGET_CUDA           ? nk_cap_cuda_index_k
                                                      : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_cuda,
#endif
#if NUMKONG_TARGET_AMPERE
        cuda_best_k > nk_cap_ampere_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_ampere,
#endif
#if NUMKONG_TARGET_HOPPER
        cuda_best_k > nk_cap_hopper_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_hopper,
#endif
#if NUMKONG_TARGET_BLACKWELL
        cuda_best_k > nk_cap_blackwell_index_k ? NUMKONG_NULL
                                               : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_blackwell,
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
        cuda_best_k > nk_cap_blackwellrtx_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_blackwellrtx,
#endif
#if NUMKONG_TARGET_BLACKWELLULTRA
        cuda_best_k > nk_cap_blackwellultra_index_k
            ? NUMKONG_NULL
            : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_blackwellultra,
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
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_rocm,
#endif
#if NUMKONG_TARGET_CDNA3
        rocm_best_k > nk_cap_cdna3_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_cdna3,
#endif
#if NUMKONG_TARGET_CDNA4
        rocm_best_k > nk_cap_cdna4_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_cdna4,
#endif
#if NUMKONG_TARGET_CDNA5
        rocm_best_k > nk_cap_cdna5_index_k ? NUMKONG_NULL
                                           : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_cdna5,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_nvfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonfhm_k * NUMKONG_TARGET_NEONFHM |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA | nk_cap_ampere_k * NUMKONG_TARGET_AMPERE |
             nk_cap_hopper_k * NUMKONG_TARGET_HOPPER | nk_cap_blackwell_k * NUMKONG_TARGET_BLACKWELL |
             nk_cap_blackwellrtx_k * NUMKONG_TARGET_BLACKWELLRTX |
             nk_cap_blackwellultra_k * NUMKONG_TARGET_BLACKWELLULTRA,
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

NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_nvfp4_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP4,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_mxfp4_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_mxfp4_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP4,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp4_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_mxfp4_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E2M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_mxfp6e2m3_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_mxfp6e2m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E2M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e2m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_mxfp6e2m3_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E3M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_mxfp6e3m2_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_mxfp6e3m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP6E3M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp6e3m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_mxfp6e3m2_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E4M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_mxfp8e4m3_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_mxfp8e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E4M3,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e4m3_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_mxfp8e4m3_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E5M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_rocm,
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
        metal_best_k > nk_cap_metal_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_mxfp8e5m2_capabilities();
    nk_attention_packed_punned_t const kernel = (nk_attention_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                           keys_before, keys_after, queries, query_stride, key_value_packed, output, output_stride,
                           log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_packed_workspace_mxfp8e5m2_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_MXFP8E5M2,
        best_k = !kept_k                    ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED   ? 0
                 : NUMKONG_TARGET_SME       ? nk_cap_sme_index_k
                 : NUMKONG_TARGET_NEONBFDOT ? nk_cap_neonbfdot_index_k
                 : NUMKONG_TARGET_NEON      ? nk_cap_neon_index_k
                                            : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL
                                       : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_neon,
#endif
#if NUMKONG_TARGET_NEONBFDOT
        best_k > nk_cap_neonbfdot_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_neonbfdot,
#endif
#if NUMKONG_TARGET_SME
        best_k > nk_cap_sme_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_sme,
#endif
    };
    enum {
        cuda_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_CUDA    ? nk_cap_cuda_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        cuda_best_k > nk_cap_cuda_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_cuda,
#endif
    };
    enum {
        rocm_best_k = !kept_k                  ? nk_cap_end_index_k
                      : NUMKONG_MULTIVERSIONED ? 0
                      : NUMKONG_TARGET_ROCM    ? nk_cap_rocm_index_k
                                               : 0,
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        rocm_best_k > nk_cap_rocm_index_k ? NUMKONG_NULL
                                          : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_rocm,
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
                                            : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_metal,
#endif
#if NUMKONG_TARGET_APPLE9
        metal_best_k > nk_cap_apple9_index_k ? NUMKONG_NULL
                                             : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_apple9,
#endif
#if NUMKONG_TARGET_APPLE10
        metal_best_k > nk_cap_apple10_index_k ? NUMKONG_NULL
                                              : (nk_kernel_punned_t)&nk_attention_packed_workspace_mxfp8e5m2_apple10,
#endif
    };
    static nk_capability_kernels_t const lists[nk_capability_groups_k] = {
        {nk_cap_serial_k | nk_cap_neon_k * NUMKONG_TARGET_NEON | nk_cap_neonbfdot_k * NUMKONG_TARGET_NEONBFDOT |
             nk_cap_sme_k * NUMKONG_TARGET_SME,
         cpu},
        {nk_cap_cuda_k * NUMKONG_TARGET_CUDA, cuda},
        {nk_cap_rocm_k * NUMKONG_TARGET_ROCM, rocm},
        {nk_cap_metal_k * NUMKONG_TARGET_METAL | nk_cap_apple9_k * NUMKONG_TARGET_APPLE9 |
             nk_cap_apple10_k * NUMKONG_TARGET_APPLE10,
         metal},
    };
    return kept_k ? lists : nk_left_out_kernels_;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_packed_workspace_mxfp8e5m2_capabilities();
    nk_attention_packed_workspace_punned_t const kernel = (nk_attention_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                           workspace, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_rope_f32_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_F32,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_f32_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_f32_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_f32_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_f32_skylake,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_f32_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_f32_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_f32_metal,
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

NUMKONG_API nk_status_t nk_attention_rope_f32_best(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                   nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_capability_t capabilities,
                                                   nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_rope_f32_capabilities();
    nk_attention_rope_punned_t const kernel = (nk_attention_rope_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, cos, sin, y, rows, head_count, depth, x_stride, y_stride, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_rope_bf16_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_BF16,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_bf16_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_bf16_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_bf16_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_bf16_skylake,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_bf16_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_bf16_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_bf16_metal,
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

NUMKONG_API nk_status_t nk_attention_rope_bf16_best(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_bf16_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_rope_bf16_capabilities();
    nk_attention_rope_punned_t const kernel = (nk_attention_rope_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, cos, sin, y, rows, head_count, depth, x_stride, y_stride, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_attention_rope_e4m3_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_ATTENTION && NUMKONG_DTYPE_E4M3,
        best_k = !kept_k                  ? nk_cap_end_index_k
                 : NUMKONG_MULTIVERSIONED ? 0
                 : NUMKONG_TARGET_SKYLAKE ? nk_cap_skylake_index_k
                 : NUMKONG_TARGET_HASWELL ? nk_cap_haswell_index_k
                 : NUMKONG_TARGET_NEON    ? nk_cap_neon_index_k
                                          : nk_cap_serial_index_k,
    };
    static nk_kernel_punned_t const cpu[] = {
        NUMKONG_NULL,
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_e4m3_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_e4m3_neon,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_e4m3_haswell,
#endif
#if NUMKONG_TARGET_SKYLAKE
        best_k > nk_cap_skylake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_e4m3_skylake,
#endif
    };
    static nk_kernel_punned_t const cuda[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_CUDA
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_e4m3_cuda,
#endif
    };
    static nk_kernel_punned_t const rocm[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_ROCM
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_e4m3_rocm,
#endif
    };
    static nk_kernel_punned_t const metal[] = {
        NUMKONG_NULL,
#if NUMKONG_TARGET_METAL
        !kept_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_attention_rope_e4m3_metal,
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

NUMKONG_API nk_status_t nk_attention_rope_e4m3_best(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_attention_rope_e4m3_capabilities();
    nk_attention_rope_punned_t const kernel = (nk_attention_rope_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(x, cos, sin, y, rows, head_count, depth, x_stride, y_stride, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_attention_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                                 nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_capability_kernels_t const *lists = NUMKONG_NULL;
    switch (dtype) {
    case nk_f32_k:
        switch (kind) {
        case nk_kernel_attention_rope_k: lists = nk_attention_rope_f32_capabilities(); break;
        default: break;
        }
        break;
    case nk_bf16_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_bf16_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_bf16_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_bf16_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_bf16_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k: lists = nk_attention_packed_workspace_bf16_capabilities(); break;
        case nk_kernel_attention_packed_gradients_workspace_k:
            lists = nk_attention_packed_gradients_workspace_bf16_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_k: lists = nk_attention_packed_gradients_bf16_capabilities(); break;
        case nk_kernel_attention_rope_k: lists = nk_attention_rope_bf16_capabilities(); break;
        default: break;
        }
        break;
    case nk_f16_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_f16_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_f16_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_f16_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_f16_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k: lists = nk_attention_packed_workspace_f16_capabilities(); break;
        default: break;
        }
        break;
    case nk_e4m3_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_e4m3_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_e4m3_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_e4m3_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_e4m3_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k: lists = nk_attention_packed_workspace_e4m3_capabilities(); break;
        case nk_kernel_attention_rope_k: lists = nk_attention_rope_e4m3_capabilities(); break;
        default: break;
        }
        break;
    case nk_i8_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_i8_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_i8_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_i8_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_i8_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k: lists = nk_attention_packed_workspace_i8_capabilities(); break;
        default: break;
        }
        break;
    case nk_nvfp4_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_nvfp4_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_nvfp4_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_nvfp4_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_nvfp4_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k: lists = nk_attention_packed_workspace_nvfp4_capabilities(); break;
        case nk_kernel_attention_packed_gradients_workspace_k:
            lists = nk_attention_packed_gradients_workspace_nvfp4_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_k: lists = nk_attention_packed_gradients_nvfp4_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp4_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_mxfp4_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_mxfp4_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_mxfp4_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_mxfp4_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k: lists = nk_attention_packed_workspace_mxfp4_capabilities(); break;
        case nk_kernel_attention_packed_gradients_workspace_k:
            lists = nk_attention_packed_gradients_workspace_mxfp4_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_k: lists = nk_attention_packed_gradients_mxfp4_capabilities(); break;
        default: break;
        }
        break;
    case nk_mxfp6e2m3_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_mxfp6e2m3_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_mxfp6e2m3_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_mxfp6e2m3_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_mxfp6e2m3_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k:
            lists = nk_attention_packed_workspace_mxfp6e2m3_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_workspace_k:
            lists = nk_attention_packed_gradients_workspace_mxfp6e2m3_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_k:
            lists = nk_attention_packed_gradients_mxfp6e2m3_capabilities();
            break;
        default: break;
        }
        break;
    case nk_mxfp6e3m2_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_mxfp6e3m2_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_mxfp6e3m2_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_mxfp6e3m2_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_mxfp6e3m2_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k:
            lists = nk_attention_packed_workspace_mxfp6e3m2_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_workspace_k:
            lists = nk_attention_packed_gradients_workspace_mxfp6e3m2_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_k:
            lists = nk_attention_packed_gradients_mxfp6e3m2_capabilities();
            break;
        default: break;
        }
        break;
    case nk_mxfp8e4m3_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_mxfp8e4m3_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_mxfp8e4m3_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_mxfp8e4m3_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_mxfp8e4m3_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k:
            lists = nk_attention_packed_workspace_mxfp8e4m3_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_workspace_k:
            lists = nk_attention_packed_gradients_workspace_mxfp8e4m3_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_k:
            lists = nk_attention_packed_gradients_mxfp8e4m3_capabilities();
            break;
        default: break;
        }
        break;
    case nk_mxfp8e5m2_k:
        switch (kind) {
        case nk_kernel_attention_pack_size_k: lists = nk_attention_pack_size_mxfp8e5m2_capabilities(); break;
        case nk_kernel_attention_packed_shape_k: lists = nk_attention_packed_shape_mxfp8e5m2_capabilities(); break;
        case nk_kernel_attention_pack_k: lists = nk_attention_pack_mxfp8e5m2_capabilities(); break;
        case nk_kernel_attention_packed_k: lists = nk_attention_packed_mxfp8e5m2_capabilities(); break;
        case nk_kernel_attention_packed_workspace_k:
            lists = nk_attention_packed_workspace_mxfp8e5m2_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_workspace_k:
            lists = nk_attention_packed_gradients_workspace_mxfp8e5m2_capabilities();
            break;
        case nk_kernel_attention_packed_gradients_k:
            lists = nk_attention_packed_gradients_mxfp8e5m2_capabilities();
            break;
        default: break;
        }
        break;
    default: break;
    }
    *kernel = lists ? nk_kernel_pick_(capabilities, lists) : (nk_kernel_punned_t)NUMKONG_NULL;
    *capability = *kernel ? nk_capability_pick_(capabilities, lists) : 0;
    return *kernel ? nk_success_k : lists ? nk_kernel_miss_(lists) : nk_missing_kernel_k;
}
