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

#include "numkong/dots/rocm.cuh" // `nk_define_cross_rocm_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_ROCM
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F64
nk_define_cross_rocm_(angular, f64, rocm, f64_rocm, f64, f64, f64, 2, 1)
nk_define_cross_rocm_(euclidean, f64, rocm, f64_rocm, f64, f64, f64, 2, 1)
#endif
#if NUMKONG_DTYPE_F32
nk_define_cross_rocm_(angular, f32, rocm, f32_rocm, f32, f32, f64, 4, 1)
nk_define_cross_rocm_(euclidean, f32, rocm, f32_rocm, f32, f32, f64, 4, 1)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_cross_rocm_(angular, bf16, rocm, bf16_rocm, bf16, bf16, f32, 8, 1)
nk_define_cross_rocm_(euclidean, bf16, rocm, bf16_rocm, bf16, bf16, f32, 8, 1)
#endif
#if NUMKONG_DTYPE_F16
nk_define_cross_rocm_(angular, f16, rocm, f16_rocm, f16, f16, f32, 8, 1)
nk_define_cross_rocm_(euclidean, f16, rocm, f16_rocm, f16, f16, f32, 8, 1)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_cross_rocm_(angular, e5m2, rocm, e5m2_rocm, e5m2, e5m2, f32, 16, 1)
nk_define_cross_rocm_(euclidean, e5m2, rocm, e5m2_rocm, e5m2, e5m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_cross_rocm_(angular, e4m3, rocm, e4m3_rocm, e4m3, e4m3, f32, 16, 1)
nk_define_cross_rocm_(euclidean, e4m3, rocm, e4m3_rocm, e4m3, e4m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_cross_rocm_(angular, e3m2, rocm, e3m2_rocm, e3m2, e3m2, f32, 16, 1)
nk_define_cross_rocm_(euclidean, e3m2, rocm, e3m2_rocm, e3m2, e3m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_cross_rocm_(angular, e2m3, rocm, e2m3_rocm, e2m3, e2m3, f32, 16, 1)
nk_define_cross_rocm_(euclidean, e2m3, rocm, e2m3_rocm, e2m3, e2m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_cross_rocm_(angular, e2m1, rocm, e2m1_rocm, e2m1x2, e2m1x2, f32, 32, 2)
nk_define_cross_rocm_(euclidean, e2m1, rocm, e2m1_rocm, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_I8
nk_define_cross_rocm_(angular, i8, rocm, i8_rocm, i8, i8, f32, 16, 1)
nk_define_cross_rocm_(euclidean, i8, rocm, i8_rocm, i8, i8, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_U8
nk_define_cross_rocm_(angular, u8, rocm, u8_rocm, u8, u8, f32, 16, 1)
nk_define_cross_rocm_(euclidean, u8, rocm, u8_rocm, u8, u8, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_I4
nk_define_cross_rocm_(angular, i4, rocm, i4_rocm, i4x2, i4x2, f32, 32, 2)
nk_define_cross_rocm_(euclidean, i4, rocm, i4_rocm, i4x2, i4x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_U4
nk_define_cross_rocm_(angular, u4, rocm, u4_rocm, u4x2, u4x2, f32, 32, 2)
nk_define_cross_rocm_(euclidean, u4, rocm, u4_rocm, u4x2, u4x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_cross_rocm_(angular, nvfp4, rocm, nvfp4_rocm, e2m1x2, e2m1x2, f32, 32, 2)
nk_define_cross_rocm_(euclidean, nvfp4, rocm, nvfp4_rocm, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_cross_rocm_(angular, mxfp4, rocm, mxfp4_rocm, e2m1x2, e2m1x2, f32, 32, 2)
nk_define_cross_rocm_(euclidean, mxfp4, rocm, mxfp4_rocm, e2m1x2, e2m1x2, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_rocm_(angular, mxfp6e2m3, rocm, mxfp6e2m3_rocm, e2m3, e2m3, f32, 16, 1)
nk_define_cross_rocm_(euclidean, mxfp6e2m3, rocm, mxfp6e2m3_rocm, e2m3, e2m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_rocm_(angular, mxfp6e3m2, rocm, mxfp6e3m2_rocm, e3m2, e3m2, f32, 16, 1)
nk_define_cross_rocm_(euclidean, mxfp6e3m2, rocm, mxfp6e3m2_rocm, e3m2, e3m2, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_rocm_(angular, mxfp8e4m3, rocm, mxfp8e4m3_rocm, e4m3, e4m3, f32, 16, 1)
nk_define_cross_rocm_(euclidean, mxfp8e4m3, rocm, mxfp8e4m3_rocm, e4m3, e4m3, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_rocm_(angular, mxfp8e5m2, rocm, mxfp8e5m2_rocm, e5m2, e5m2, f32, 16, 1)
nk_define_cross_rocm_(euclidean, mxfp8e5m2, rocm, mxfp8e5m2_rocm, e5m2, e5m2, f32, 16, 1)
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_SPATIALS_ROCM_CUH
