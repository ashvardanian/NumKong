/**
 *  @file include/numkong/spatials/cdna4.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief SIMD-accelerated batched spatial distances for AMD Instinct MI350, gfx950.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/cdna4.cuh
 *
 *  The CDNA3 dots tile with a metric in its epilogue: squared norms of A, and for @c symmetric of
 *  the column vectors too, accumulate from the staged chunks while the products do, and @c packed
 *  reads the column norms its pack stored. Integer codes square exactly through @c v_dot4, E2M3 and
 *  E2M1 included; the other narrow floats sum in F32. F32 and F64 use @c rocm. Metric precision,
 *  output precision, zero-norm handling and the triangle @c symmetric writes follow the serial
 *  backends: F32 metrics and outputs, with I8 and I4 norms read as I32.
 */
#ifndef NUMKONG_SPATIALS_CDNA4_CUH
#define NUMKONG_SPATIALS_CDNA4_CUH

#if NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_ROCM_CDNA4_

#include "numkong/dots/cdna4.cuh"    // `nk_define_dots_entries_rocm_`
#include "numkong/spatials/rocm.cuh" // `nk_define_dots_entries_rocm_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_CDNA4
#if NUMKONG_FAMILY_SPATIALS

/*  Kernels several dtypes launch to join split depths. */
#if NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_f32_cdna4_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_f32_cdna4_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_BF16
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_bf16_cdna4_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_bf16_cdna4_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_I4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_i32_cdna4_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_angular_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_i32_cdna4_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_euclidean_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_U4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_u32_cdna4_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_angular_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_u32_cdna4_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_euclidean_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
#endif
#pragma region BF16

#if NUMKONG_DTYPE_BF16
nk_define_dots_entries_rocm_(angular, bf16, cdna4, f32, nk_dots_tile_bf16_cdna4_, nk_angulars_join_bf16_cdna4_kernel_,
                             cdna3)
nk_define_dots_entries_rocm_(euclidean, bf16, cdna4, f32, nk_dots_tile_bf16_cdna4_,
                             nk_euclideans_join_bf16_cdna4_kernel_, cdna3)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_dots_entries_rocm_(angular, f16, cdna4, f32, nk_dots_tile_f16_cdna4_, nk_angulars_join_f32_cdna4_kernel_,
                             cdna3)
nk_define_dots_entries_rocm_(euclidean, f16, cdna4, f32, nk_dots_tile_f16_cdna4_, nk_euclideans_join_f32_cdna4_kernel_,
                             cdna3)
#endif

#pragma endregion F16

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_dots_entries_rocm_(angular, e5m2, cdna4, f32, nk_dots_tile_e5m2_cdna4_, nk_angulars_join_f32_cdna4_kernel_,
                             cdna3)
nk_define_dots_entries_rocm_(euclidean, e5m2, cdna4, f32, nk_dots_tile_e5m2_cdna4_,
                             nk_euclideans_join_f32_cdna4_kernel_, cdna3)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_dots_entries_rocm_(angular, e4m3, cdna4, f32, nk_dots_tile_e4m3_cdna4_, nk_angulars_join_f32_cdna4_kernel_,
                             cdna3)
nk_define_dots_entries_rocm_(euclidean, e4m3, cdna4, f32, nk_dots_tile_e4m3_cdna4_,
                             nk_euclideans_join_f32_cdna4_kernel_, cdna3)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_dots_entries_rocm_(angular, e3m2, cdna4, f32, nk_dots_tile_e3m2_cdna4_, nk_angulars_join_f32_cdna4_kernel_,
                             cdna3)
nk_define_dots_entries_rocm_(euclidean, e3m2, cdna4, f32, nk_dots_tile_e3m2_cdna4_,
                             nk_euclideans_join_f32_cdna4_kernel_, cdna3)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_dots_entries_rocm_(angular, e2m3, cdna4, f32, nk_dots_tile_e2m3_cdna4_, nk_angulars_join_f32_cdna4_kernel_,
                             cdna3)
nk_define_dots_entries_rocm_(euclidean, e2m3, cdna4, f32, nk_dots_tile_e2m3_cdna4_,
                             nk_euclideans_join_f32_cdna4_kernel_, cdna3)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_dots_entries_rocm_(angular, e2m1, cdna4, f32, nk_dots_tile_e2m1_cdna4_, nk_angulars_join_f32_cdna4_kernel_,
                             cdna3)
nk_define_dots_entries_rocm_(euclidean, e2m1, cdna4, f32, nk_dots_tile_e2m1_cdna4_,
                             nk_euclideans_join_f32_cdna4_kernel_, cdna3)
#endif

#pragma endregion E2M1

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_dots_entries_rocm_(angular, i8, cdna4, f32, nk_dots_tile_i8_cdna4_, nk_angulars_join_i32_cdna4_kernel_, cdna3)
nk_define_dots_entries_rocm_(euclidean, i8, cdna4, f32, nk_dots_tile_i8_cdna4_, nk_euclideans_join_i32_cdna4_kernel_,
                             cdna3)
#endif

#pragma endregion I8

#pragma region I4

#if NUMKONG_DTYPE_I4
nk_define_dots_entries_rocm_(angular, i4, cdna4, f32, nk_dots_tile_i4_cdna4_, nk_angulars_join_i32_cdna4_kernel_, cdna3)
nk_define_dots_entries_rocm_(euclidean, i4, cdna4, f32, nk_dots_tile_i4_cdna4_, nk_euclideans_join_i32_cdna4_kernel_,
                             cdna3)
#endif

#pragma endregion I4

#pragma region U8

#if NUMKONG_DTYPE_U8
nk_define_dots_entries_rocm_(angular, u8, cdna4, f32, nk_dots_tile_u8_cdna4_, nk_angulars_join_u32_cdna4_kernel_, cdna3)
nk_define_dots_entries_rocm_(euclidean, u8, cdna4, f32, nk_dots_tile_u8_cdna4_, nk_euclideans_join_u32_cdna4_kernel_,
                             cdna3)
#endif

#pragma endregion U8

#pragma region U4

#if NUMKONG_DTYPE_U4
nk_define_dots_entries_rocm_(angular, u4, cdna4, f32, nk_dots_tile_u4_cdna4_, nk_angulars_join_u32_cdna4_kernel_, cdna3)
nk_define_dots_entries_rocm_(euclidean, u4, cdna4, f32, nk_dots_tile_u4_cdna4_, nk_euclideans_join_u32_cdna4_kernel_,
                             cdna3)
#endif

#pragma endregion U4

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_rocm_(angular, nvfp4, cdna4, f32, nk_dots_tile_nvfp4_cdna4_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, nvfp4, cdna4, f32, nk_dots_tile_nvfp4_cdna4_, NUMKONG_NULL, simt)
#endif

#pragma endregion NVFP4

#pragma region MX

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_rocm_(angular, mxfp4, cdna4, f32, nk_dots_tile_mxfp4_cdna4_, NUMKONG_NULL, cdna3)
nk_define_dots_entries_rocm_(euclidean, mxfp4, cdna4, f32, nk_dots_tile_mxfp4_cdna4_, NUMKONG_NULL, cdna3)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_rocm_(angular, mxfp6e2m3, cdna4, f32, nk_dots_tile_mxfp6e2m3_cdna4_, NUMKONG_NULL, cdna3)
nk_define_dots_entries_rocm_(euclidean, mxfp6e2m3, cdna4, f32, nk_dots_tile_mxfp6e2m3_cdna4_, NUMKONG_NULL, cdna3)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_entries_rocm_(angular, mxfp6e3m2, cdna4, f32, nk_dots_tile_mxfp6e3m2_cdna4_, NUMKONG_NULL, cdna3)
nk_define_dots_entries_rocm_(euclidean, mxfp6e3m2, cdna4, f32, nk_dots_tile_mxfp6e3m2_cdna4_, NUMKONG_NULL, cdna3)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_entries_rocm_(angular, mxfp8e4m3, cdna4, f32, nk_dots_tile_mxfp8e4m3_cdna4_, NUMKONG_NULL, cdna3)
nk_define_dots_entries_rocm_(euclidean, mxfp8e4m3, cdna4, f32, nk_dots_tile_mxfp8e4m3_cdna4_, NUMKONG_NULL, cdna3)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_entries_rocm_(angular, mxfp8e5m2, cdna4, f32, nk_dots_tile_mxfp8e5m2_cdna4_, NUMKONG_NULL, cdna3)
nk_define_dots_entries_rocm_(euclidean, mxfp8e5m2, cdna4, f32, nk_dots_tile_mxfp8e5m2_cdna4_, NUMKONG_NULL, cdna3)
#endif

#pragma endregion MX
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_CDNA4

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_CDNA4_
#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_SPATIALS_CDNA4_CUH
