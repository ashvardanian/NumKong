/**
 *  @file include/numkong/spatials/ampere.cuh
 *  @author Ash Vardanian
 *  @date September 22, 2026
 *  @brief SIMD-accelerated batched spatial distances for NVIDIA Ampere and newer.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/ampere.cuh
 *
 *  The dots tile with a metric in its epilogue: squared norms of A, and for @c symmetric of the
 *  column vectors too, accumulate from the staged slabs while the products do, and @c packed reads
 *  the column norms its pack stored. Integer codes square exactly through @c dp4a, E2M3 and E2M1
 *  included; the other narrow floats sum each slab apart in F32 before adding it to the running F32
 *  sum. F32 squares its rows in Dot2 before the first slab, as the @c cuda tile orders them, and
 *  outputs F64. F64 squares its rows in Dot2 while it scales them onto their grids. Output
 *  precision, zero-norm handling and the triangle @c symmetric writes follow the serial kernels:
 *  F32 outputs for the other types, with I8 and I4 norms read as I32.
 */
#ifndef NUMKONG_SPATIALS_AMPERE_CUH
#define NUMKONG_SPATIALS_AMPERE_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_AMPERE_

#include "numkong/dots/ampere.cuh"   // `nk_dots_packed_f64_ampere_`
#include "numkong/spatials/cuda.cuh" // `nk_define_dots_entries_cuda_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  Later generations include this header and emit only their own kernels. */
#if NUMKONG_TARGET_AMPERE
#if NUMKONG_FAMILY_SPATIALS

/*  Kernels several dtypes launch to join split depths. */
#if NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_f32_ampere_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_f32_ampere_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_BF16
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_bf16_ampere_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_bf16_ampere_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_f32_k, /*bf16=*/1, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_I4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_i32_ampere_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_i32_ampere_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_i32_k, /*bf16=*/0, band, &arguments);
}
#endif
#if NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_U4
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_angulars_join_u32_ampere_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_angular_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
static __global__ void __launch_bounds__(nk_dots_threads_simt_k, 1)
    nk_euclideans_join_u32_ampere_kernel_(nk_dots_tile_arguments_t arguments, nk_diagonal_band_t band) {
    nk_dots_join_metric_cuda_(nk_dots_metric_euclidean_k, nk_dots_norm_u32_k, /*bf16=*/0, band, &arguments);
}
#endif

#pragma region F64

#if NUMKONG_DTYPE_F64
NUMKONG_API nk_status_t nk_angulars_packed_workspace_f64_ampere(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    return nk_dots_workspace_packed_f64_ampere_(rows, columns, depth, workspace, stream);
}

NUMKONG_API nk_status_t nk_angulars_packed_f64_ampere(nk_f64_t const *a, void const *b_packed, nk_f64_t *c,
                                                      nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                      nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                      nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_dots_packed_f64_ampere_(nk_dots_metric_angular_k, a, b_packed, c, rows, columns, depth, a_stride,
                                      c_stride, workspace, workspace_bytes, stream);
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_f64_ampere(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    return nk_dots_workspace_symmetric_f64_ampere_(vector_count, depth, rows_begin, rows_end, workspace, stream);
}

NUMKONG_API nk_status_t nk_angulars_symmetric_f64_ampere(nk_f64_t const *vectors, nk_size_t vector_count,
                                                         nk_size_t depth, nk_size_t stride, nk_f64_t *result,
                                                         nk_size_t result_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
                                                         nk_stream_t stream) {
    return nk_dots_symmetric_f64_ampere_(nk_dots_metric_angular_k, vectors, vector_count, depth, stride, result,
                                         result_stride, rows_begin, rows_end, workspace, workspace_bytes, stream);
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_f64_ampere(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    return nk_dots_workspace_packed_f64_ampere_(rows, columns, depth, workspace, stream);
}

NUMKONG_API nk_status_t nk_euclideans_packed_f64_ampere(nk_f64_t const *a, void const *b_packed, nk_f64_t *c,
                                                        nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                        nk_size_t a_stride, nk_size_t c_stride, void *workspace,
                                                        nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_dots_packed_f64_ampere_(nk_dots_metric_euclidean_k, a, b_packed, c, rows, columns, depth, a_stride,
                                      c_stride, workspace, workspace_bytes, stream);
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_f64_ampere(nk_size_t vector_count, nk_size_t depth,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_workspace_t *workspace, nk_stream_t stream) {
    return nk_dots_workspace_symmetric_f64_ampere_(vector_count, depth, rows_begin, rows_end, workspace, stream);
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_f64_ampere(nk_f64_t const *vectors, nk_size_t vector_count,
                                                           nk_size_t depth, nk_size_t stride, nk_f64_t *result,
                                                           nk_size_t result_stride, nk_size_t rows_begin,
                                                           nk_size_t rows_end, void *workspace,
                                                           nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_dots_symmetric_f64_ampere_(nk_dots_metric_euclidean_k, vectors, vector_count, depth, stride, result,
                                         result_stride, rows_begin, rows_end, workspace, workspace_bytes, stream);
}
#endif

#pragma endregion F64

#pragma region F32

#if NUMKONG_DTYPE_F32
nk_define_dots_entries_cuda_(angular, f32, ampere, f64, nk_dots_tile_f32_ampere_, NUMKONG_NULL, f32_ampere)
nk_define_dots_entries_cuda_(euclidean, f32, ampere, f64, nk_dots_tile_f32_ampere_, NUMKONG_NULL, f32_ampere)
#endif

#pragma endregion F32

#pragma region BF16

#if NUMKONG_DTYPE_BF16
nk_define_dots_entries_cuda_(angular, bf16, ampere, f32, nk_dots_tile_bf16_ampere_,
                             nk_angulars_join_bf16_ampere_kernel_, ampere)
nk_define_dots_entries_cuda_(euclidean, bf16, ampere, f32, nk_dots_tile_bf16_ampere_,
                             nk_euclideans_join_bf16_ampere_kernel_, ampere)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_dots_entries_cuda_(angular, f16, ampere, f32, nk_dots_tile_f16_ampere_, nk_angulars_join_f32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, f16, ampere, f32, nk_dots_tile_f16_ampere_,
                             nk_euclideans_join_f32_ampere_kernel_, ampere)
#endif

#pragma endregion F16

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_dots_entries_cuda_(angular, e5m2, ampere, f32, nk_dots_tile_e5m2_ampere_, nk_angulars_join_f32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, e5m2, ampere, f32, nk_dots_tile_e5m2_ampere_,
                             nk_euclideans_join_f32_ampere_kernel_, ampere)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_dots_entries_cuda_(angular, e4m3, ampere, f32, nk_dots_tile_e4m3_ampere_, nk_angulars_join_f32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, e4m3, ampere, f32, nk_dots_tile_e4m3_ampere_,
                             nk_euclideans_join_f32_ampere_kernel_, ampere)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_dots_entries_cuda_(angular, e3m2, ampere, f32, nk_dots_tile_e3m2_ampere_, nk_angulars_join_f32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, e3m2, ampere, f32, nk_dots_tile_e3m2_ampere_,
                             nk_euclideans_join_f32_ampere_kernel_, ampere)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_dots_entries_simt_(angular, e2m3, ampere, f32, nk_dots_tile_e2m3_ampere_, nk_dots_tile_symmetric_e2m3_ampere_,
                             nk_angulars_join_f32_ampere_kernel_, ampere, nk_dots_tile_ampere_k,
                             nk_dots_slab_bytes_ampere_k, nk_dots_tile_arguments_t, cuda)
nk_define_dots_entries_simt_(euclidean, e2m3, ampere, f32, nk_dots_tile_e2m3_ampere_,
                             nk_dots_tile_symmetric_e2m3_ampere_, nk_euclideans_join_f32_ampere_kernel_, ampere,
                             nk_dots_tile_ampere_k, nk_dots_slab_bytes_ampere_k, nk_dots_tile_arguments_t, cuda)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_dots_entries_cuda_(angular, e2m1, ampere, f32, nk_dots_tile_e2m1_ampere_, nk_angulars_join_f32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, e2m1, ampere, f32, nk_dots_tile_e2m1_ampere_,
                             nk_euclideans_join_f32_ampere_kernel_, ampere)
#endif

#pragma endregion E2M1

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_dots_entries_cuda_(angular, i8, ampere, f32, nk_dots_tile_i8_ampere_, nk_angulars_join_i32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, i8, ampere, f32, nk_dots_tile_i8_ampere_, nk_euclideans_join_i32_ampere_kernel_,
                             ampere)
#endif

#pragma endregion I8

#pragma region I4

#if NUMKONG_DTYPE_I4
nk_define_dots_entries_cuda_(angular, i4, ampere, f32, nk_dots_tile_i4_ampere_, nk_angulars_join_i32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, i4, ampere, f32, nk_dots_tile_i4_ampere_, nk_euclideans_join_i32_ampere_kernel_,
                             ampere)
#endif

#pragma endregion I4

#pragma region U8

#if NUMKONG_DTYPE_U8
nk_define_dots_entries_cuda_(angular, u8, ampere, f32, nk_dots_tile_u8_ampere_, nk_angulars_join_u32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, u8, ampere, f32, nk_dots_tile_u8_ampere_, nk_euclideans_join_u32_ampere_kernel_,
                             ampere)
#endif

#pragma endregion U8

#pragma region U4

#if NUMKONG_DTYPE_U4
nk_define_dots_entries_cuda_(angular, u4, ampere, f32, nk_dots_tile_u4_ampere_, nk_angulars_join_u32_ampere_kernel_,
                             ampere)
nk_define_dots_entries_cuda_(euclidean, u4, ampere, f32, nk_dots_tile_u4_ampere_, nk_euclideans_join_u32_ampere_kernel_,
                             ampere)
#endif

#pragma endregion U4

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_cuda_(angular, nvfp4, ampere, f32, nk_dots_tile_nvfp4_ampere_, NUMKONG_NULL, scaled_ampere)
nk_define_dots_entries_cuda_(euclidean, nvfp4, ampere, f32, nk_dots_tile_nvfp4_ampere_, NUMKONG_NULL, scaled_ampere)
#endif

#pragma endregion NVFP4
#endif // NUMKONG_FAMILY_SPATIALS

#endif // NUMKONG_TARGET_AMPERE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_AMPERE_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_SPATIALS_AMPERE_CUH
