/**
 *  @file src/capabilities/cdna4.hip
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c cdna4 kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_ROCM
#define NUMKONG_TARGET_ROCM 0
#undef NUMKONG_TARGET_CDNA3
#define NUMKONG_TARGET_CDNA3 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dots/cdna4.cuh"      // `nk_define_dots_entries_rocm_`
#include "numkong/spatials/cdna4.cuh"  // `nk_define_dots_entries_rocm_`
#include "numkong/attention/cdna4.cuh" // `nk_define_attention_packed_entries_simt_`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { nk_probe_threads_cdna4_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(nk_probe_threads_cdna4_k) nk_probe_cdna4_kernel_(void) {}

/** One of this unit's kernels, which @c nk_capabilities_compiled_rocm asks the runtime to load. */
extern "C" void const *nk_probe_cdna4_(void) { return (void const *)&nk_probe_cdna4_kernel_; }
