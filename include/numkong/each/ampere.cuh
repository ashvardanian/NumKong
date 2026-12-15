/**
 *  @file include/numkong/each/ampere.cuh
 *  @author Ash Vardanian
 *  @date October 6, 2026
 *  @brief Element-wise BF16 scales, sums, blends, FMAs, SwiGLU and RMSNorm for NVIDIA Ampere,
 *      compute capability 8.0, and every GPU since.
 *
 *  @sa include/numkong/each/cuda.cuh
 *  @sa include/numkong/cast/ampere.cuh
 *
 *  The kernels of <tt>each/simt.cuh</tt> through the launches of <tt>each/cuda.cuh</tt>, narrowing every result
 *  to BF16 in one instruction rather than with integer rounding, RMSNorm reading BF16 or the F32 of
 *  the dot products.
 */
#ifndef NUMKONG_EACH_AMPERE_CUH
#define NUMKONG_EACH_AMPERE_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_AMPERE_

#include "numkong/each/cuda.cuh"   // `nk_define_each_sum_cuda_`, `nk_define_each_rmsnorm_simt_`
#include "numkong/cast/ampere.cuh" // `nk_f32_to_bf16_ampere_`

#if defined(__cplusplus)
extern "C" {
#endif

nk_define_each_rmsnorm_simt_(rmsnorm, bf16, bf16, f32, f32, nk_each_inverse_rms_f32_simt_, ampere, cuda,
                             nk_bf16_to_f32_simt_, nk_f32_to_bf16_ampere_)
nk_define_each_rmsnorm_simt_(rmscast, f32, bf16, f32, f32, nk_each_inverse_rms_f32_simt_, ampere, cuda,
                             nk_assign_from_to_, nk_f32_to_bf16_ampere_)

#if NUMKONG_TARGET_AMPERE
#if NUMKONG_FAMILY_EACH
#if NUMKONG_DTYPE_BF16
nk_define_each_sum_simt_(bf16, f32, ampere, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_ampere_)
nk_define_each_scale_simt_(bf16, f32, ampere, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_ampere_)
nk_define_each_blend_simt_(bf16, f32, ampere, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_ampere_)
nk_define_each_fma_simt_(bf16, f32, ampere, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_ampere_)
nk_define_each_swiglu_simt_(bf16, ampere, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_ampere_)
nk_define_each_rmsnorm_kernel_simt_(rmsnorm, bf16, bf16, ampere, cuda)
nk_define_each_rmsnorm_kernel_simt_(rmscast, f32, bf16, ampere, cuda)
#endif
#endif // NUMKONG_FAMILY_EACH
#endif // NUMKONG_TARGET_AMPERE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_AMPERE_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_EACH_AMPERE_CUH
