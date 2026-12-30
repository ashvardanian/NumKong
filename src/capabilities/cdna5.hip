/**
 *  @file src/capabilities/cdna5.hip
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c cdna5 kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_ROCM
#define NUMKONG_TARGET_ROCM 0
#undef NUMKONG_TARGET_CDNA3
#define NUMKONG_TARGET_CDNA3 0
#undef NUMKONG_TARGET_CDNA4
#define NUMKONG_TARGET_CDNA4 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dots/cdna5.cuh"      // `nk_define_dots_entries_rocm_`
#include "numkong/spatials/cdna5.cuh"  // `nk_define_dots_entries_rocm_`
#include "numkong/attention/cdna5.cuh" // `nk_define_attention_packed_entries_simt_`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { nk_probe_threads_cdna5_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(nk_probe_threads_cdna5_k) nk_probe_cdna5_kernel_(void) {}

/** One of this unit's kernels, which @c nk_capabilities_compiled_rocm asks the runtime to load. */
extern "C" void const *nk_probe_cdna5_(void) { return (void const *)&nk_probe_cdna5_kernel_; }
