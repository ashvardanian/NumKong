/**
 *  @file include/numkong/spatials/rocm.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batched spatial distances on the SIMT cores of every ROCm device, the @c rocm exports.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/rocm.cuh
 *
 *  The baseline dots tiles with a metric in their epilogue: squared norms of A, and for
 *  @c symmetric of the column vectors too, accumulate while the products do, and @c packed reads
 *  the column norms its pack stored. Norm types, output precision, zero-norm handling and the
 *  triangle @c symmetric writes follow the serial backends: F64 outputs for F64 and F32 inputs,
 *  and F32 outputs for every other type.
 */
#ifndef NUMKONG_SPATIALS_ROCM_CUH
#define NUMKONG_SPATIALS_ROCM_CUH

#if NUMKONG_ARCH_ROCM_

#include "numkong/dots/rocm.cuh" // `nk_define_dots_entries_rocm_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_ROCM
#if NUMKONG_FAMILY_SPATIALS

/*  Kernels several dtypes launch to join split depths. */
#if NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_f32_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_f32_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_BF16
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_bf16_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_bf16_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_I4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_i32_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_angular_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_i32_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_euclidean_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_U4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_u32_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_angular_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_u32_rocm_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_rocm_(nk_dots_metric_euclidean_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_F64
nk_define_dots_entries_rocm_(angular, f64, rocm, f64, nk_dots_tile_f64_rocm_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, f64, rocm, f64, nk_dots_tile_f64_rocm_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_F32
nk_define_dots_entries_rocm_(angular, f32, rocm, f64, nk_dots_tile_f32_rocm_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, f32, rocm, f64, nk_dots_tile_f32_rocm_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_dots_entries_rocm_(angular, bf16, rocm, f32, nk_dots_tile_bf16_rocm_, nk_angulars_join_bf16_rocm_kernel_,
                             simt)
nk_define_dots_entries_rocm_(euclidean, bf16, rocm, f32, nk_dots_tile_bf16_rocm_, nk_euclideans_join_bf16_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_F16
nk_define_dots_entries_rocm_(angular, f16, rocm, f32, nk_dots_tile_f16_rocm_, nk_angulars_join_f32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, f16, rocm, f32, nk_dots_tile_f16_rocm_, nk_euclideans_join_f32_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_dots_entries_rocm_(angular, e5m2, rocm, f32, nk_dots_tile_e5m2_rocm_, nk_angulars_join_f32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, e5m2, rocm, f32, nk_dots_tile_e5m2_rocm_, nk_euclideans_join_f32_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_dots_entries_rocm_(angular, e4m3, rocm, f32, nk_dots_tile_e4m3_rocm_, nk_angulars_join_f32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, e4m3, rocm, f32, nk_dots_tile_e4m3_rocm_, nk_euclideans_join_f32_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_dots_entries_rocm_(angular, e3m2, rocm, f32, nk_dots_tile_e3m2_rocm_, nk_angulars_join_f32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, e3m2, rocm, f32, nk_dots_tile_e3m2_rocm_, nk_euclideans_join_f32_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_dots_entries_rocm_(angular, e2m3, rocm, f32, nk_dots_tile_e2m3_rocm_, nk_angulars_join_f32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, e2m3, rocm, f32, nk_dots_tile_e2m3_rocm_, nk_euclideans_join_f32_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_dots_entries_rocm_(angular, e2m1, rocm, f32, nk_dots_tile_e2m1_rocm_, nk_angulars_join_f32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, e2m1, rocm, f32, nk_dots_tile_e2m1_rocm_, nk_euclideans_join_f32_rocm_kernel_,
                             simt)
#endif
#if NUMKONG_DTYPE_I8
nk_define_dots_entries_rocm_(angular, i8, rocm, f32, nk_dots_tile_i8_rocm_, nk_angulars_join_i32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, i8, rocm, f32, nk_dots_tile_i8_rocm_, nk_euclideans_join_i32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_U8
nk_define_dots_entries_rocm_(angular, u8, rocm, f32, nk_dots_tile_u8_rocm_, nk_angulars_join_u32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, u8, rocm, f32, nk_dots_tile_u8_rocm_, nk_euclideans_join_u32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_I4
nk_define_dots_entries_rocm_(angular, i4, rocm, f32, nk_dots_tile_i4_rocm_, nk_angulars_join_i32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, i4, rocm, f32, nk_dots_tile_i4_rocm_, nk_euclideans_join_i32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_U4
nk_define_dots_entries_rocm_(angular, u4, rocm, f32, nk_dots_tile_u4_rocm_, nk_angulars_join_u32_rocm_kernel_, simt)
nk_define_dots_entries_rocm_(euclidean, u4, rocm, f32, nk_dots_tile_u4_rocm_, nk_euclideans_join_u32_rocm_kernel_, simt)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_rocm_(angular, nvfp4, rocm, f32, nk_dots_tile_nvfp4_rocm_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, nvfp4, rocm, f32, nk_dots_tile_nvfp4_rocm_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_rocm_(angular, mxfp4, rocm, f32, nk_dots_tile_mxfp4_rocm_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, mxfp4, rocm, f32, nk_dots_tile_mxfp4_rocm_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_rocm_(angular, mxfp6e2m3, rocm, f32, nk_dots_tile_mxfp6e2m3_rocm_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, mxfp6e2m3, rocm, f32, nk_dots_tile_mxfp6e2m3_rocm_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_entries_rocm_(angular, mxfp6e3m2, rocm, f32, nk_dots_tile_mxfp6e3m2_rocm_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, mxfp6e3m2, rocm, f32, nk_dots_tile_mxfp6e3m2_rocm_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_entries_rocm_(angular, mxfp8e4m3, rocm, f32, nk_dots_tile_mxfp8e4m3_rocm_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, mxfp8e4m3, rocm, f32, nk_dots_tile_mxfp8e4m3_rocm_, NUMKONG_NULL, simt)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_entries_rocm_(angular, mxfp8e5m2, rocm, f32, nk_dots_tile_mxfp8e5m2_rocm_, NUMKONG_NULL, simt)
nk_define_dots_entries_rocm_(euclidean, mxfp8e5m2, rocm, f32, nk_dots_tile_mxfp8e5m2_rocm_, NUMKONG_NULL, simt)
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_SPATIALS_ROCM_CUH
