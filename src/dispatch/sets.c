/**
 *  @file src/dispatch/sets.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Batched set distances: capability lists, @c _best points and @c nk_sets_find_kernel.
 */
#include "dispatch.h"     // `nk_capability_kernels_t`
#include "numkong/sets.h" // `nk_hammings_packed_u1_best`

static nk_capability_kernels_t const *nk_hammings_packed_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SETS && NUMKONG_DTYPE_U1,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_u1_loongsonasx,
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

static nk_capability_kernels_t const *nk_hammings_packed_workspace_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SETS && NUMKONG_DTYPE_U1,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_workspace_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_workspace_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_workspace_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_workspace_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_workspace_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_workspace_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_packed_workspace_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_hammings_packed_workspace_u1_loongsonasx,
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

NUMKONG_API nk_status_t nk_hammings_packed_workspace_u1_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                             nk_workspace_t *workspace, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_hammings_packed_workspace_u1_capabilities();
    nk_hammings_packed_workspace_punned_t const kernel = (nk_hammings_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_hammings_packed_u1_best(nk_u1x8_t const *a, void const *b_packed, nk_u32_t *c,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                   nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                   nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                   nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_hammings_packed_u1_capabilities();
    nk_hammings_packed_punned_t const kernel = (nk_hammings_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_hammings_symmetric_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SETS && NUMKONG_DTYPE_U1,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_u1_loongsonasx,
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

static nk_capability_kernels_t const *nk_hammings_symmetric_workspace_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SETS && NUMKONG_DTYPE_U1,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_workspace_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_workspace_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_hammings_symmetric_workspace_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_hammings_symmetric_workspace_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_hammings_symmetric_workspace_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_hammings_symmetric_workspace_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_hammings_symmetric_workspace_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_hammings_symmetric_workspace_u1_loongsonasx,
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

NUMKONG_API nk_status_t nk_hammings_symmetric_workspace_u1_best(nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_hammings_symmetric_workspace_u1_capabilities();
    nk_hammings_symmetric_workspace_punned_t const kernel = (nk_hammings_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_hammings_symmetric_u1_best(nk_u1x8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                      nk_size_t stride, nk_u32_t *result, nk_size_t result_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                      nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_hammings_symmetric_u1_capabilities();
    nk_hammings_symmetric_punned_t const kernel = (nk_hammings_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_jaccards_packed_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SETS && NUMKONG_DTYPE_U1,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_u1_loongsonasx,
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

static nk_capability_kernels_t const *nk_jaccards_packed_workspace_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SETS && NUMKONG_DTYPE_U1,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_workspace_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_workspace_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_workspace_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_workspace_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_workspace_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_workspace_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_packed_workspace_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_jaccards_packed_workspace_u1_loongsonasx,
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

NUMKONG_API nk_status_t nk_jaccards_packed_workspace_u1_best(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                             nk_workspace_t *workspace, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_jaccards_packed_workspace_u1_capabilities();
    nk_jaccards_packed_workspace_punned_t const kernel = (nk_jaccards_packed_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(rows, columns, depth, workspace, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_jaccards_packed_u1_best(nk_u1x8_t const *a, void const *b_packed, nk_f32_t *c,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                   nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                   nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                   nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_jaccards_packed_u1_capabilities();
    nk_jaccards_packed_punned_t const kernel = (nk_jaccards_packed_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(a, b_packed, c, rows, columns, depth, a_stride, c_stride, workspace, workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

static nk_capability_kernels_t const *nk_jaccards_symmetric_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SETS && NUMKONG_DTYPE_U1,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_u1_loongsonasx,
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

static nk_capability_kernels_t const *nk_jaccards_symmetric_workspace_u1_capabilities(void) {
    enum {
        kept_k = NUMKONG_FAMILY_SETS && NUMKONG_DTYPE_U1,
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
        best_k > nk_cap_serial_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_workspace_u1_serial,
#if NUMKONG_TARGET_NEON
        best_k > nk_cap_neon_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_workspace_u1_neon,
#endif
#if NUMKONG_TARGET_SMEBI32
        best_k > nk_cap_smebi32_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_jaccards_symmetric_workspace_u1_smebi32,
#endif
#if NUMKONG_TARGET_HASWELL
        best_k > nk_cap_haswell_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_jaccards_symmetric_workspace_u1_haswell,
#endif
#if NUMKONG_TARGET_ICELAKE
        best_k > nk_cap_icelake_index_k ? NUMKONG_NULL
                                        : (nk_kernel_punned_t)&nk_jaccards_symmetric_workspace_u1_icelake,
#endif
#if NUMKONG_TARGET_V128
        best_k > nk_cap_v128_index_k ? NUMKONG_NULL : (nk_kernel_punned_t)&nk_jaccards_symmetric_workspace_u1_v128,
#endif
#if NUMKONG_TARGET_POWERVSX
        best_k > nk_cap_powervsx_index_k ? NUMKONG_NULL
                                         : (nk_kernel_punned_t)&nk_jaccards_symmetric_workspace_u1_powervsx,
#endif
#if NUMKONG_TARGET_LOONGSONASX
        best_k > nk_cap_loongsonasx_index_k ? NUMKONG_NULL
                                            : (nk_kernel_punned_t)&nk_jaccards_symmetric_workspace_u1_loongsonasx,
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

NUMKONG_API nk_status_t nk_jaccards_symmetric_workspace_u1_best(nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_jaccards_symmetric_workspace_u1_capabilities();
    nk_jaccards_symmetric_workspace_punned_t const kernel = (nk_jaccards_symmetric_workspace_punned_t)nk_kernel_pick_(
        capabilities, lists);
    return kernel ? kernel(vector_count, depth, rows_begin, rows_end, workspace, stream) : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_jaccards_symmetric_u1_best(nk_u1x8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
                                                      nk_size_t stride, nk_f32_t *result, nk_size_t result_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
                                                      nk_size_t workspace_bytes, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_capability_kernels_t const *lists = nk_jaccards_symmetric_u1_capabilities();
    nk_jaccards_symmetric_punned_t const kernel = (nk_jaccards_symmetric_punned_t)nk_kernel_pick_(capabilities, lists);
    return kernel ? kernel(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end, workspace,
                           workspace_bytes, stream)
                  : nk_kernel_miss_(lists);
}

NUMKONG_API nk_status_t nk_sets_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                            nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_capability_kernels_t const *lists = NUMKONG_NULL;
    switch (dtype) {
    case nk_u1_k:
        switch (kind) {
        case nk_kernel_hammings_packed_k: lists = nk_hammings_packed_u1_capabilities(); break;
        case nk_kernel_hammings_symmetric_k: lists = nk_hammings_symmetric_u1_capabilities(); break;
        case nk_kernel_jaccards_packed_k: lists = nk_jaccards_packed_u1_capabilities(); break;
        case nk_kernel_jaccards_symmetric_k: lists = nk_jaccards_symmetric_u1_capabilities(); break;
        case nk_kernel_hammings_packed_workspace_k: lists = nk_hammings_packed_workspace_u1_capabilities(); break;
        case nk_kernel_hammings_symmetric_workspace_k: lists = nk_hammings_symmetric_workspace_u1_capabilities(); break;
        case nk_kernel_jaccards_packed_workspace_k: lists = nk_jaccards_packed_workspace_u1_capabilities(); break;
        case nk_kernel_jaccards_symmetric_workspace_k: lists = nk_jaccards_symmetric_workspace_u1_capabilities(); break;
        default: break;
        }
        break;
    default: break;
    }
    *kernel = lists ? nk_kernel_pick_(capabilities, lists) : (nk_kernel_punned_t)NUMKONG_NULL;
    *capability = *kernel ? nk_capability_pick_(capabilities, lists) : 0;
    return *kernel ? nk_success_k : lists ? nk_kernel_miss_(lists) : nk_missing_kernel_k;
}
