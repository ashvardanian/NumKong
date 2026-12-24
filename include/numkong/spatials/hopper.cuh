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

#include "numkong/dots/hopper.cuh"     // `nk_define_cross_cuda_`
#include "numkong/spatials/ampere.cuh" // `nk_define_cross_cuda_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_HOPPER
#if NUMKONG_FAMILY_SPATIALS

#pragma region BF16

#if NUMKONG_DTYPE_BF16
nk_define_cross_cuda_(angular, bf16, hopper, bf16_hopper, bf16, bf16, f32, /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1)
nk_define_cross_cuda_(euclidean, bf16, hopper, bf16_hopper, bf16, bf16, f32, /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_cross_cuda_(angular, f16, hopper, f16_hopper, f16, f16, f32, /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1)
nk_define_cross_cuda_(euclidean, f16, hopper, f16_hopper, f16, f16, f32, /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion F16

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_cross_cuda_(angular, e5m2, hopper, e5m2_hopper, e5m2, e5m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
nk_define_cross_cuda_(euclidean, e5m2, hopper, e5m2_hopper, e5m2, e5m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_cross_cuda_(angular, e4m3, hopper, e4m3_hopper, e4m3, e4m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
nk_define_cross_cuda_(euclidean, e4m3, hopper, e4m3_hopper, e4m3, e4m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_cross_cuda_(angular, e3m2, hopper, e3m2_hopper, e3m2, e3m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
nk_define_cross_cuda_(euclidean, e3m2, hopper, e3m2_hopper, e3m2, e3m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_cross_cuda_(angular, e2m3, hopper, e2m3_hopper, e2m3, e2m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
nk_define_cross_cuda_(euclidean, e2m3, hopper, e2m3_hopper, e2m3, e2m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_cross_cuda_(angular, e2m1, hopper, e2m1_hopper, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
nk_define_cross_cuda_(euclidean, e2m1, hopper, e2m1_hopper, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion E2M1

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_cross_cuda_(angular, i8, hopper, i8_hopper, i8, i8, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
nk_define_cross_cuda_(euclidean, i8, hopper, i8_hopper, i8, i8, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion I8

#pragma region I4

#if NUMKONG_DTYPE_I4
nk_define_cross_cuda_(angular, i4, hopper, i4_hopper, i4x2, i4x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
nk_define_cross_cuda_(euclidean, i4, hopper, i4_hopper, i4x2, i4x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion I4

#pragma region U8

#if NUMKONG_DTYPE_U8
nk_define_cross_cuda_(angular, u8, hopper, u8_hopper, u8, u8, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
nk_define_cross_cuda_(euclidean, u8, hopper, u8_hopper, u8, u8, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion U8

#pragma region U4

#if NUMKONG_DTYPE_U4
nk_define_cross_cuda_(angular, u4, hopper, u4_hopper, u4x2, u4x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
nk_define_cross_cuda_(euclidean, u4, hopper, u4_hopper, u4x2, u4x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion U4

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_cuda_(angular, nvfp4, hopper, nvfp4_hopper, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
nk_define_cross_cuda_(euclidean, nvfp4, hopper, nvfp4_hopper, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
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
