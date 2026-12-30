/**
 *  @file include/numkong/spatials/hopper.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief SIMD-accelerated batched spatial distances for NVIDIA Hopper, compute capability 9.0.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/hopper.cuh
 *
 *  Warpgroup <tt>wgmma.mma_async</tt> over shared-memory descriptors, which only the "90a" code carries,
 *  so no other generation compiles these kernels. The dots tile with a metric in its epilogue:
 *  squared norms of A, and for @c symmetric of the column vectors too, accumulate from each staged
 *  slab through Ampere's norm updates before any widening, and @c packed reads the column norms
 *  its pack stored. Norm precision, zero-norm handling and the triangle @c symmetric writes follow
 *  the Ampere kernels.
 */
#ifndef NUMKONG_SPATIALS_HOPPER_CUH
#define NUMKONG_SPATIALS_HOPPER_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_HOPPER_

#include "numkong/dots/hopper.cuh"     // `nk_define_dots_entries_cuda_`
#include "numkong/spatials/ampere.cuh" // `nk_define_dots_entries_cuda_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_HOPPER
#if NUMKONG_FAMILY_SPATIALS

/*  Kernels several dtypes launch to join split depths. */
#if NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_f32_hopper_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_f32_hopper_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_BF16
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_bf16_hopper_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_bf16_hopper_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_I4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_i32_hopper_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_i32_hopper_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_U4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_u32_hopper_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_u32_hopper_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
#endif

#pragma region BF16

#if NUMKONG_DTYPE_BF16
nk_define_dots_entries_cuda_(angular, bf16, hopper, f32, nk_dots_tile_bf16_hopper_,
                             nk_angulars_join_bf16_hopper_kernel_, hopper)
nk_define_dots_entries_cuda_(euclidean, bf16, hopper, f32, nk_dots_tile_bf16_hopper_,
                             nk_euclideans_join_bf16_hopper_kernel_, hopper)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_dots_entries_cuda_(angular, f16, hopper, f32, nk_dots_tile_f16_hopper_, nk_angulars_join_f32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, f16, hopper, f32, nk_dots_tile_f16_hopper_,
                             nk_euclideans_join_f32_hopper_kernel_, hopper)
#endif

#pragma endregion F16

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_dots_entries_cuda_(angular, e5m2, hopper, f32, nk_dots_tile_e5m2_hopper_, nk_angulars_join_f32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, e5m2, hopper, f32, nk_dots_tile_e5m2_hopper_,
                             nk_euclideans_join_f32_hopper_kernel_, hopper)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_dots_entries_cuda_(angular, e4m3, hopper, f32, nk_dots_tile_e4m3_hopper_, nk_angulars_join_f32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, e4m3, hopper, f32, nk_dots_tile_e4m3_hopper_,
                             nk_euclideans_join_f32_hopper_kernel_, hopper)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_dots_entries_cuda_(angular, e3m2, hopper, f32, nk_dots_tile_e3m2_hopper_, nk_angulars_join_f32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, e3m2, hopper, f32, nk_dots_tile_e3m2_hopper_,
                             nk_euclideans_join_f32_hopper_kernel_, hopper)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_dots_entries_cuda_(angular, e2m3, hopper, f32, nk_dots_tile_e2m3_hopper_, nk_angulars_join_f32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, e2m3, hopper, f32, nk_dots_tile_e2m3_hopper_,
                             nk_euclideans_join_f32_hopper_kernel_, hopper)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_dots_entries_cuda_(angular, e2m1, hopper, f32, nk_dots_tile_e2m1_hopper_, nk_angulars_join_f32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, e2m1, hopper, f32, nk_dots_tile_e2m1_hopper_,
                             nk_euclideans_join_f32_hopper_kernel_, hopper)
#endif

#pragma endregion E2M1

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_dots_entries_cuda_(angular, i8, hopper, f32, nk_dots_tile_i8_hopper_, nk_angulars_join_i32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, i8, hopper, f32, nk_dots_tile_i8_hopper_, nk_euclideans_join_i32_hopper_kernel_,
                             hopper)
#endif

#pragma endregion I8

#pragma region I4

#if NUMKONG_DTYPE_I4
nk_define_dots_entries_cuda_(angular, i4, hopper, f32, nk_dots_tile_i4_hopper_, nk_angulars_join_i32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, i4, hopper, f32, nk_dots_tile_i4_hopper_, nk_euclideans_join_i32_hopper_kernel_,
                             hopper)
#endif

#pragma endregion I4

#pragma region U8

#if NUMKONG_DTYPE_U8
nk_define_dots_entries_cuda_(angular, u8, hopper, f32, nk_dots_tile_u8_hopper_, nk_angulars_join_u32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, u8, hopper, f32, nk_dots_tile_u8_hopper_, nk_euclideans_join_u32_hopper_kernel_,
                             hopper)
#endif

#pragma endregion U8

#pragma region U4

#if NUMKONG_DTYPE_U4
nk_define_dots_entries_cuda_(angular, u4, hopper, f32, nk_dots_tile_u4_hopper_, nk_angulars_join_u32_hopper_kernel_,
                             hopper)
nk_define_dots_entries_cuda_(euclidean, u4, hopper, f32, nk_dots_tile_u4_hopper_, nk_euclideans_join_u32_hopper_kernel_,
                             hopper)
#endif

#pragma endregion U4

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_cuda_(angular, nvfp4, hopper, f32, nk_dots_tile_nvfp4_hopper_, NUMKONG_NULL, hopper)
nk_define_dots_entries_cuda_(euclidean, nvfp4, hopper, f32, nk_dots_tile_nvfp4_hopper_, NUMKONG_NULL, hopper)
#endif

#pragma endregion NVFP4
#endif // NUMKONG_FAMILY_SPATIALS

#endif // NUMKONG_TARGET_HOPPER

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_HOPPER_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_SPATIALS_HOPPER_CUH
