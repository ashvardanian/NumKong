/**
 *  @file src/capabilities/ampere.cu
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c ampere kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dots/ampere.cuh"      // `nk_dots_packed_f64_ampere`
#include "numkong/spatials/ampere.cuh"  // `nk_angulars_packed_f64_ampere`
#include "numkong/attention/ampere.cuh" // `nk_define_attention_packed_entries_simt_`
#include "numkong/each/ampere.cuh"      // `nk_define_each_rmsnorm_simt_`
#include "numkong/cast/ampere.cuh"      // `nk_cast_ampere`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { nk_probe_threads_ampere_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(nk_probe_threads_ampere_k) nk_probe_ampere_kernel_(void) {}

/** One of this unit's kernels, which @c nk_capabilities_compiled_cuda asks the runtime to load. */
extern "C" void const *nk_probe_ampere_(void) { return (void const *)&nk_probe_ampere_kernel_; }
