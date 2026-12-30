/**
 *  @file include/numkong/spatials/blackwell.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief SIMD-accelerated batched spatial distances for the NVIDIA compute capability 10.x family.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/blackwell.cuh
 *
 *  The @c tcgen05 dots tile with a metric in its epilogue. While the tensor cores multiply a stage,
 *  the epilogue warps square the A rows they will drain, and for @c symmetric the B rows too, with
 *  the Ampere norm updates over the codes as loaded, before any Float6 widening; @c packed reads
 *  the column norms its pack stored. Output precision, zero-norm handling and the triangle
 *  @c symmetric writes follow the Ampere capability.
 */
#ifndef NUMKONG_SPATIALS_BLACKWELL_CUH
#define NUMKONG_SPATIALS_BLACKWELL_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_BLACKWELL_

#include "numkong/dots/blackwell.cuh" // `nk_define_dots_tma_entries_blackwell_`
#include "numkong/spatials/ampere.cuh" // `NUMKONG_FAMILY_SPATIALS`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_BLACKWELL
#if NUMKONG_FAMILY_SPATIALS

/*  Kernels several dtypes launch to join split depths. */
#if NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_f32_blackwell_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_f32_blackwell_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_BF16
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_bf16_blackwell_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_bf16_blackwell_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_I4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_i32_blackwell_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_i32_blackwell_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_U4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_u32_blackwell_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_u32_blackwell_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
#endif
#pragma region BF16

#if NUMKONG_DTYPE_BF16
nk_define_dots_tma_entries_blackwell_(angular, bf16, f32, nk_dots_tile_bf16_blackwell_,
                                      nk_angulars_join_bf16_blackwell_kernel_, 128, 256)
nk_define_dots_tma_entries_blackwell_(euclidean, bf16, f32, nk_dots_tile_bf16_blackwell_,
                                      nk_euclideans_join_bf16_blackwell_kernel_, 128, 256)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_dots_tma_entries_blackwell_(angular, f16, f32, nk_dots_tile_f16_blackwell_,
                                      nk_angulars_join_f32_blackwell_kernel_, 128, 256)
nk_define_dots_tma_entries_blackwell_(euclidean, f16, f32, nk_dots_tile_f16_blackwell_,
                                      nk_euclideans_join_f32_blackwell_kernel_, 128, 256)
#endif

#pragma endregion F16

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_dots_tma_entries_blackwell_(angular, e5m2, f32, nk_dots_tile_e5m2_blackwell_,
                                      nk_angulars_join_f32_blackwell_kernel_, 128, 256)
nk_define_dots_tma_entries_blackwell_(euclidean, e5m2, f32, nk_dots_tile_e5m2_blackwell_,
                                      nk_euclideans_join_f32_blackwell_kernel_, 128, 256)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_dots_tma_entries_blackwell_(angular, e4m3, f32, nk_dots_tile_e4m3_blackwell_,
                                      nk_angulars_join_f32_blackwell_kernel_, 128, 256)
nk_define_dots_tma_entries_blackwell_(euclidean, e4m3, f32, nk_dots_tile_e4m3_blackwell_,
                                      nk_euclideans_join_f32_blackwell_kernel_, 128, 256)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_dots_tma_entries_blackwell_(angular, e3m2, f32, nk_dots_tile_e3m2_blackwell_,
                                      nk_angulars_join_f32_blackwell_kernel_, 128, 256)
nk_define_dots_tma_entries_blackwell_(euclidean, e3m2, f32, nk_dots_tile_e3m2_blackwell_,
                                      nk_euclideans_join_f32_blackwell_kernel_, 128, 256)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_dots_tma_entries_blackwell_(angular, e2m3, f32, nk_dots_tile_e2m3_blackwell_,
                                      nk_angulars_join_f32_blackwell_kernel_, 128, 256)
nk_define_dots_tma_entries_blackwell_(euclidean, e2m3, f32, nk_dots_tile_e2m3_blackwell_,
                                      nk_euclideans_join_f32_blackwell_kernel_, 128, 256)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_dots_tma_entries_blackwell_(angular, e2m1, f32, nk_dots_tile_e2m1_blackwell_,
                                      nk_angulars_join_f32_blackwell_kernel_, 128, 224)
nk_define_dots_tma_entries_blackwell_(euclidean, e2m1, f32, nk_dots_tile_e2m1_blackwell_,
                                      nk_euclideans_join_f32_blackwell_kernel_, 128, 224)
#endif

#pragma endregion E2M1

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_dots_tma_entries_blackwell_(angular, i8, f32, nk_dots_tile_i8_blackwell_,
                                      nk_angulars_join_i32_blackwell_kernel_, 64, 128)
nk_define_dots_tma_entries_blackwell_(euclidean, i8, f32, nk_dots_tile_i8_blackwell_,
                                      nk_euclideans_join_i32_blackwell_kernel_, 64, 128)
#endif

#pragma endregion I8

#pragma region I4

#if NUMKONG_DTYPE_I4
nk_define_dots_tma_entries_blackwell_(angular, i4, f32, nk_dots_tile_i4_blackwell_,
                                      nk_angulars_join_i32_blackwell_kernel_, 32, 128)
nk_define_dots_tma_entries_blackwell_(euclidean, i4, f32, nk_dots_tile_i4_blackwell_,
                                      nk_euclideans_join_i32_blackwell_kernel_, 32, 128)
#endif

#pragma endregion I4

#pragma region U8

#if NUMKONG_DTYPE_U8
nk_define_dots_tma_entries_blackwell_(angular, u8, f32, nk_dots_tile_u8_blackwell_,
                                      nk_angulars_join_u32_blackwell_kernel_, 64, 128)
nk_define_dots_tma_entries_blackwell_(euclidean, u8, f32, nk_dots_tile_u8_blackwell_,
                                      nk_euclideans_join_u32_blackwell_kernel_, 64, 128)
#endif

#pragma endregion U8

#pragma region U4

#if NUMKONG_DTYPE_U4
nk_define_dots_tma_entries_blackwell_(angular, u4, f32, nk_dots_tile_u4_blackwell_,
                                      nk_angulars_join_u32_blackwell_kernel_, 32, 128)
nk_define_dots_tma_entries_blackwell_(euclidean, u4, f32, nk_dots_tile_u4_blackwell_,
                                      nk_euclideans_join_u32_blackwell_kernel_, 32, 128)
#endif

#pragma endregion U4

#pragma region Block Scaled Floats

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_tma_entries_blackwell_(angular, nvfp4, f32, nk_dots_tile_nvfp4_blackwell_, NUMKONG_NULL, 128, 224)
nk_define_dots_tma_entries_blackwell_(euclidean, nvfp4, f32, nk_dots_tile_nvfp4_blackwell_, NUMKONG_NULL, 128, 224)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_tma_entries_blackwell_(angular, mxfp4, f32, nk_dots_tile_mxfp4_blackwell_, NUMKONG_NULL, 128, 224)
nk_define_dots_tma_entries_blackwell_(euclidean, mxfp4, f32, nk_dots_tile_mxfp4_blackwell_, NUMKONG_NULL, 128, 224)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_tma_entries_blackwell_(angular, mxfp8e4m3, f32, nk_dots_tile_mxfp8e4m3_blackwell_, NUMKONG_NULL, 128,
                                      224)
nk_define_dots_tma_entries_blackwell_(euclidean, mxfp8e4m3, f32, nk_dots_tile_mxfp8e4m3_blackwell_, NUMKONG_NULL, 128,
                                      224)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_tma_entries_blackwell_(angular, mxfp8e5m2, f32, nk_dots_tile_mxfp8e5m2_blackwell_, NUMKONG_NULL, 128,
                                      224)
nk_define_dots_tma_entries_blackwell_(euclidean, mxfp8e5m2, f32, nk_dots_tile_mxfp8e5m2_blackwell_, NUMKONG_NULL, 128,
                                      224)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_tma_entries_blackwell_(angular, mxfp6e2m3, f32, nk_dots_tile_mxfp6e2m3_blackwell_, NUMKONG_NULL, 128,
                                      224)
nk_define_dots_tma_entries_blackwell_(euclidean, mxfp6e2m3, f32, nk_dots_tile_mxfp6e2m3_blackwell_, NUMKONG_NULL, 128,
                                      224)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_tma_entries_blackwell_(angular, mxfp6e3m2, f32, nk_dots_tile_mxfp6e3m2_blackwell_, NUMKONG_NULL, 128,
                                      224)
nk_define_dots_tma_entries_blackwell_(euclidean, mxfp6e3m2, f32, nk_dots_tile_mxfp6e3m2_blackwell_, NUMKONG_NULL, 128,
                                      224)
#endif

#pragma endregion Block Scaled Floats
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_BLACKWELL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_BLACKWELL_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_SPATIALS_BLACKWELL_CUH
