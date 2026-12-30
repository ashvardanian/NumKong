/**
 *  @file include/numkong/spatials/cuda.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batched spatial distances on the SIMT cores of every CUDA device, the @c cuda exports.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/cuda.cuh
 *
 *  The baseline dots tiles with a metric in their epilogue: squared norms of A, and for
 *  @c symmetric of the column vectors too, accumulate while the products do, and @c packed reads
 *  the column norms its pack stored. Norm types, output precision, zero-norm handling and the
 *  triangle @c symmetric writes follow the serial backends: F64 outputs for F64 and F32 inputs,
 *  and F32 outputs for every other type.
 */
#ifndef NUMKONG_SPATIALS_CUDA_CUH
#define NUMKONG_SPATIALS_CUDA_CUH

#if NUMKONG_ARCH_CUDA_

#include "numkong/dots/cuda.cuh" // `nk_define_dots_entries_cuda_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_CUDA
#if NUMKONG_FAMILY_SPATIALS

/*  Kernels several dtypes launch to join split depths. */
#if NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_f32_cuda_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_f32_cuda_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_BF16
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_bf16_cuda_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_bf16_cuda_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_I4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_i32_cuda_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_i32_cuda_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_U4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_u32_cuda_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_u32_cuda_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_F64
nk_define_dots_entries_cuda_(angular, f64, cuda, f64, nk_dots_tile_f64_cuda_, NUMKONG_NULL, simt)
nk_define_dots_entries_cuda_(euclidean, f64, cuda, f64, nk_dots_tile_f64_cuda_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_F32
nk_define_dots_entries_cuda_(angular, f32, cuda, f64, nk_dots_tile_f32_cuda_, NUMKONG_NULL, simt)
nk_define_dots_entries_cuda_(euclidean, f32, cuda, f64, nk_dots_tile_f32_cuda_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_dots_entries_cuda_(angular, bf16, cuda, f32, nk_dots_tile_bf16_cuda_, nk_angulars_join_bf16_cuda_kernel_,
                             simt)
nk_define_dots_entries_cuda_(euclidean, bf16, cuda, f32, nk_dots_tile_bf16_cuda_, nk_euclideans_join_bf16_cuda_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_F16
nk_define_dots_entries_cuda_(angular, f16, cuda, f32, nk_dots_tile_f16_cuda_, nk_angulars_join_f32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, f16, cuda, f32, nk_dots_tile_f16_cuda_, nk_euclideans_join_f32_cuda_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_dots_entries_cuda_(angular, e5m2, cuda, f32, nk_dots_tile_e5m2_cuda_, nk_angulars_join_f32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, e5m2, cuda, f32, nk_dots_tile_e5m2_cuda_, nk_euclideans_join_f32_cuda_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_dots_entries_cuda_(angular, e4m3, cuda, f32, nk_dots_tile_e4m3_cuda_, nk_angulars_join_f32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, e4m3, cuda, f32, nk_dots_tile_e4m3_cuda_, nk_euclideans_join_f32_cuda_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_dots_entries_cuda_(angular, e3m2, cuda, f32, nk_dots_tile_e3m2_cuda_, nk_angulars_join_f32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, e3m2, cuda, f32, nk_dots_tile_e3m2_cuda_, nk_euclideans_join_f32_cuda_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_dots_entries_cuda_(angular, e2m3, cuda, f32, nk_dots_tile_e2m3_cuda_, nk_angulars_join_f32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, e2m3, cuda, f32, nk_dots_tile_e2m3_cuda_, nk_euclideans_join_f32_cuda_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_dots_entries_cuda_(angular, e2m1, cuda, f32, nk_dots_tile_e2m1_cuda_, nk_angulars_join_f32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, e2m1, cuda, f32, nk_dots_tile_e2m1_cuda_, nk_euclideans_join_f32_cuda_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_I8
nk_define_dots_entries_cuda_(angular, i8, cuda, f32, nk_dots_tile_i8_cuda_, nk_angulars_join_i32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, i8, cuda, f32, nk_dots_tile_i8_cuda_, nk_euclideans_join_i32_cuda_kernel_, simt)
#endif
#if NUMKONG_DTYPE_U8
nk_define_dots_entries_cuda_(angular, u8, cuda, f32, nk_dots_tile_u8_cuda_, nk_angulars_join_u32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, u8, cuda, f32, nk_dots_tile_u8_cuda_, nk_euclideans_join_u32_cuda_kernel_, simt)
#endif
#if NUMKONG_DTYPE_I4
nk_define_dots_entries_cuda_(angular, i4, cuda, f32, nk_dots_tile_i4_cuda_, nk_angulars_join_i32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, i4, cuda, f32, nk_dots_tile_i4_cuda_, nk_euclideans_join_i32_cuda_kernel_, simt)
#endif
#if NUMKONG_DTYPE_U4
nk_define_dots_entries_cuda_(angular, u4, cuda, f32, nk_dots_tile_u4_cuda_, nk_angulars_join_u32_cuda_kernel_, simt)
nk_define_dots_entries_cuda_(euclidean, u4, cuda, f32, nk_dots_tile_u4_cuda_, nk_euclideans_join_u32_cuda_kernel_, simt)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_cuda_(angular, nvfp4, cuda, f32, nk_dots_tile_nvfp4_cuda_, NUMKONG_NULL, simt)
nk_define_dots_entries_cuda_(euclidean, nvfp4, cuda, f32, nk_dots_tile_nvfp4_cuda_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_cuda_(angular, mxfp4, cuda, f32, nk_dots_tile_mxfp4_cuda_, NUMKONG_NULL, simt)
nk_define_dots_entries_cuda_(euclidean, mxfp4, cuda, f32, nk_dots_tile_mxfp4_cuda_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_entries_cuda_(angular, mxfp8e4m3, cuda, f32, nk_dots_tile_mxfp8e4m3_cuda_, NUMKONG_NULL, simt)
nk_define_dots_entries_cuda_(euclidean, mxfp8e4m3, cuda, f32, nk_dots_tile_mxfp8e4m3_cuda_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_entries_cuda_(angular, mxfp8e5m2, cuda, f32, nk_dots_tile_mxfp8e5m2_cuda_, NUMKONG_NULL, simt)
nk_define_dots_entries_cuda_(euclidean, mxfp8e5m2, cuda, f32, nk_dots_tile_mxfp8e5m2_cuda_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_cuda_(angular, mxfp6e2m3, cuda, f32, nk_dots_tile_mxfp6e2m3_cuda_, NUMKONG_NULL, simt)
nk_define_dots_entries_cuda_(euclidean, mxfp6e2m3, cuda, f32, nk_dots_tile_mxfp6e2m3_cuda_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_entries_cuda_(angular, mxfp6e3m2, cuda, f32, nk_dots_tile_mxfp6e3m2_cuda_, NUMKONG_NULL, simt)
nk_define_dots_entries_cuda_(euclidean, mxfp6e3m2, cuda, f32, nk_dots_tile_mxfp6e3m2_cuda_, NUMKONG_NULL, simt)
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_SPATIALS_CUDA_CUH
