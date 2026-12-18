/**
 *  @file src/capabilities/ada.cu
 *  @author Ash Vardanian
 *  @date October 6, 2026
 *  @brief Every family's @c ada kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0
#undef NUMKONG_TARGET_AMPERE
#define NUMKONG_TARGET_AMPERE 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/each/ada.cuh" // `nk_define_each_rmsnorm_simt_`
#include "numkong/cast/ada.cuh" // `nk_cast_ada`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { nk_probe_threads_ada_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(nk_probe_threads_ada_k) nk_probe_ada_kernel_(void) {}

/** One of this unit's kernels, which @c nk_capabilities_compiled_cuda asks the runtime to load. */
extern "C" void const *nk_probe_ada_(void) { return (void const *)&nk_probe_ada_kernel_; }
