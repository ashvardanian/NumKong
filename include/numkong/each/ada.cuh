/**
 *  @file include/numkong/each/ada.cuh
 *  @author Ash Vardanian
 *  @date October 6, 2026
 *  @brief Element-wise E4M3 and E5M2 scales, sums, blends and FMAs, and E4M3 SwiGLU and RMSNorm,
 *      for NVIDIA Ada, compute capability 8.9, and every GPU since.
 *
 *  @sa include/numkong/each/cuda.cuh
 *  @sa include/numkong/cast/ada.cuh
 *
 *  The kernels of <tt>each/simt.cuh</tt> through the launches of <tt>each/cuda.cuh</tt>, widening E4M3 inputs
 *  and narrowing results to E4M3 or E5M2 in one instruction rather than in branches, RMSNorm
 *  reading E4M3 or the F32 of the dot products, which it also narrows to E5M2.
 */
#ifndef NUMKONG_EACH_ADA_CUH
#define NUMKONG_EACH_ADA_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_ADA_

#include "numkong/each/cuda.cuh" // `nk_each_elementwise_launch_cuda_`, `nk_define_each_sum_simt_`
#include "numkong/cast/ada.cuh"  // `nk_e4m3_to_f32_ada_`, `nk_f32_to_e4m3_ada_`, `nk_f32_to_e5m2_ada_`

#if defined(__cplusplus)
extern "C" {
#endif

nk_define_each_rmsnorm_simt_(rmsnorm, e4m3, e4m3, f32, f32, nk_each_inverse_rms_f32_simt_, ada, cuda,
                             nk_e4m3_to_f32_ada_, nk_f32_to_e4m3_ada_)
nk_define_each_rmsnorm_simt_(rmscast, f32, e4m3, f32, f32, nk_each_inverse_rms_f32_simt_, ada, cuda, nk_assign_from_to_,
                             nk_f32_to_e4m3_ada_)
nk_define_each_rmsnorm_simt_(rmscast, f32, e5m2, f32, f32, nk_each_inverse_rms_f32_simt_, ada, cuda, nk_assign_from_to_,
                             nk_f32_to_e5m2_ada_)

#if NUMKONG_TARGET_ADA
#if NUMKONG_FAMILY_EACH
#if NUMKONG_DTYPE_E4M3
nk_define_each_sum_simt_(e4m3, f32, ada, cuda, nk_e4m3_to_f32_ada_, nk_f32_to_e4m3_ada_)
nk_define_each_scale_simt_(e4m3, f32, ada, cuda, nk_e4m3_to_f32_ada_, nk_f32_to_e4m3_ada_)
nk_define_each_blend_simt_(e4m3, f32, ada, cuda, nk_e4m3_to_f32_ada_, nk_f32_to_e4m3_ada_)
nk_define_each_fma_simt_(e4m3, f32, ada, cuda, nk_e4m3_to_f32_ada_, nk_f32_to_e4m3_ada_)
nk_define_each_swiglu_simt_(e4m3, ada, cuda, nk_e4m3_to_f32_ada_, nk_f32_to_e4m3_ada_)
nk_define_each_rmsnorm_kernel_simt_(rmsnorm, e4m3, e4m3, ada, cuda)
nk_define_each_rmsnorm_kernel_simt_(rmscast, f32, e4m3, ada, cuda)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_each_sum_simt_(e5m2, f32, ada, cuda, nk_e5m2_to_f32_simt_, nk_f32_to_e5m2_ada_)
nk_define_each_scale_simt_(e5m2, f32, ada, cuda, nk_e5m2_to_f32_simt_, nk_f32_to_e5m2_ada_)
nk_define_each_blend_simt_(e5m2, f32, ada, cuda, nk_e5m2_to_f32_simt_, nk_f32_to_e5m2_ada_)
nk_define_each_fma_simt_(e5m2, f32, ada, cuda, nk_e5m2_to_f32_simt_, nk_f32_to_e5m2_ada_)
nk_define_each_rmsnorm_kernel_simt_(rmscast, f32, e5m2, ada, cuda)
#endif
#endif // NUMKONG_FAMILY_EACH
#endif // NUMKONG_TARGET_ADA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ADA_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_EACH_ADA_CUH
