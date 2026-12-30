/**
 *  @file src/capabilities/blackwell.cu
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c blackwell kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0
#undef NUMKONG_TARGET_AMPERE
#define NUMKONG_TARGET_AMPERE 0
#undef NUMKONG_TARGET_ADA
#define NUMKONG_TARGET_ADA 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dots/blackwell.cuh"      // `nk_dots_pack_i8_blackwell`
#include "numkong/spatials/blackwell.cuh"  // `nk_define_dots_tma_entries_blackwell_`
#include "numkong/attention/blackwell.cuh" // `nk_attention_pack_i8_blackwell`
#include "numkong/shapes/blackwell.cuh"    // `nk_rmsds_packed_f16_blackwell`

/** The width of this unit's empty probe kernel, which the runtime loads but never launches. */
enum { nk_probe_threads_blackwell_k = 1 };

/** An empty kernel, kept whatever families the build leaves out. */
static __global__ void __launch_bounds__(nk_probe_threads_blackwell_k) nk_probe_blackwell_kernel_(void) {}

/** One of this unit's kernels, which @c nk_capabilities_compiled_cuda asks the runtime to load. */
extern "C" void const *nk_probe_blackwell_(void) { return (void const *)&nk_probe_blackwell_kernel_; }
