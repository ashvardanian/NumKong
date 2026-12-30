/**
 *  @file include/numkong/spatials/blackwellrtx.cuh
 *  @author Ash Vardanian
 *  @date September 22, 2026
 *  @brief SIMD-accelerated batched spatial distances for the NVIDIA compute capability 12.x family.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/blackwellrtx.cuh
 *
 *  The native Float8, Float6 and Float4 products with the Ampere norm updates, whose widenings read
 *  a Float6 code from its low 6 bits exactly as the MMA does, so both see the same values. NVFP4
 *  takes its rows' norms as its packs store them, rebased to each row's largest scale.
 */
#ifndef NUMKONG_SPATIALS_BLACKWELLRTX_CUH
#define NUMKONG_SPATIALS_BLACKWELLRTX_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_BLACKWELLRTX_

#include "numkong/dots/blackwellrtx.cuh" // `nk_define_dots_entries_cuda_`
#include "numkong/spatials/ampere.cuh"   // `nk_define_dots_entries_cuda_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_BLACKWELLRTX
#if NUMKONG_FAMILY_SPATIALS

/*  Kernels several dtypes launch to join split depths. */
#if NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E2M1
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_f32_blackwellrtx_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_f32_blackwellrtx_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
#endif

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_dots_entries_cuda_(angular, e5m2, blackwellrtx, f32, nk_dots_tile_e5m2_blackwellrtx_,
                             nk_angulars_join_f32_blackwellrtx_kernel_, ampere)
nk_define_dots_entries_cuda_(euclidean, e5m2, blackwellrtx, f32, nk_dots_tile_e5m2_blackwellrtx_,
                             nk_euclideans_join_f32_blackwellrtx_kernel_, ampere)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_dots_entries_cuda_(angular, e4m3, blackwellrtx, f32, nk_dots_tile_e4m3_blackwellrtx_,
                             nk_angulars_join_f32_blackwellrtx_kernel_, ampere)
nk_define_dots_entries_cuda_(euclidean, e4m3, blackwellrtx, f32, nk_dots_tile_e4m3_blackwellrtx_,
                             nk_euclideans_join_f32_blackwellrtx_kernel_, ampere)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_dots_entries_cuda_(angular, e3m2, blackwellrtx, f32, nk_dots_tile_e3m2_blackwellrtx_,
                             nk_angulars_join_f32_blackwellrtx_kernel_, ampere)
nk_define_dots_entries_cuda_(euclidean, e3m2, blackwellrtx, f32, nk_dots_tile_e3m2_blackwellrtx_,
                             nk_euclideans_join_f32_blackwellrtx_kernel_, ampere)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_dots_entries_cuda_(angular, e2m3, blackwellrtx, f32, nk_dots_tile_e2m3_blackwellrtx_,
                             nk_angulars_join_f32_blackwellrtx_kernel_, ampere)
nk_define_dots_entries_cuda_(euclidean, e2m3, blackwellrtx, f32, nk_dots_tile_e2m3_blackwellrtx_,
                             nk_euclideans_join_f32_blackwellrtx_kernel_, ampere)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_dots_entries_cuda_(angular, e2m1, blackwellrtx, f32, nk_dots_tile_e2m1_blackwellrtx_,
                             nk_angulars_join_f32_blackwellrtx_kernel_, ampere)
nk_define_dots_entries_cuda_(euclidean, e2m1, blackwellrtx, f32, nk_dots_tile_e2m1_blackwellrtx_,
                             nk_euclideans_join_f32_blackwellrtx_kernel_, ampere)
#endif

#pragma endregion E2M1

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_cuda_(angular, nvfp4, blackwellrtx, f32, nk_dots_tile_nvfp4_blackwellrtx_, NUMKONG_NULL,
                             scaled_ampere)
nk_define_dots_entries_cuda_(euclidean, nvfp4, blackwellrtx, f32, nk_dots_tile_nvfp4_blackwellrtx_, NUMKONG_NULL,
                             scaled_ampere)
#endif

#pragma endregion NVFP4
#endif // NUMKONG_FAMILY_SPATIALS

#endif // NUMKONG_TARGET_BLACKWELLRTX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_BLACKWELLRTX_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_SPATIALS_BLACKWELLRTX_CUH
