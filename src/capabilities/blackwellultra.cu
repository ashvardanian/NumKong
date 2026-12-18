/**
 *  @file src/capabilities/blackwellultra.cu
 *  @author Ash Vardanian
 *  @date October 7, 2026
 *  @brief Every family's @c blackwellultra kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0
#undef NUMKONG_TARGET_AMPERE
#define NUMKONG_TARGET_AMPERE 0
#undef NUMKONG_TARGET_ADA
#define NUMKONG_TARGET_ADA 0
#undef NUMKONG_TARGET_BLACKWELL
#define NUMKONG_TARGET_BLACKWELL 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/attention/blackwellultra.cuh" // `nk_attention_pack_i8_blackwellultra`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { nk_probe_threads_blackwellultra_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(nk_probe_threads_blackwellultra_k) nk_probe_blackwellultra_kernel_(void) {}

/** One of this unit's kernels, which @c nk_capabilities_compiled_cuda asks the runtime to load. */
extern "C" void const *nk_probe_blackwellultra_(void) { return (void const *)&nk_probe_blackwellultra_kernel_; }
