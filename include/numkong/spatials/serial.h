/**
 *  @file include/numkong/spatials/serial.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for serial, non-SIMD, backends.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_SERIAL_H
#define NUMKONG_SPATIALS_SERIAL_H

#include "numkong/dots/serial.h"

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_SPATIALS

/*  Keep the serial instantiations below actually scalar, regardless of build type: they are the
 *  dispatch floor that runs on every CPU of the architecture. See dots/serial.h. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

/* Size bias for release. Gated on NDEBUG so Debug builds keep -O0 for stepping. */
#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("s", on)
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif
#endif

#if NUMKONG_DTYPE_F64
nk_define_cross_normalized_packed_(angular, f64, serial, f64, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f64_serial, nk_angular_through_f64_from_dot_serial_,
                                   nk_dots_reduce_sumsq_f64_serial_, nk_load_b256_serial_,
                                   nk_partial_load_b64x4_serial_, nk_store_b256_serial_, nk_partial_store_b64x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, f64, serial, f64, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f64_serial, nk_euclidean_through_f64_from_dot_serial_,
                                   nk_dots_reduce_sumsq_f64_serial_, nk_load_b256_serial_,
                                   nk_partial_load_b64x4_serial_, nk_store_b256_serial_, nk_partial_store_b64x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, f64, serial, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f64_serial, nk_angular_through_f64_from_dot_serial_,
                                      nk_dots_reduce_sumsq_f64_serial_, nk_load_b256_serial_,
                                      nk_partial_load_b64x4_serial_, nk_store_b256_serial_,
                                      nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f64, serial, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f64_serial, nk_euclidean_through_f64_from_dot_serial_,
                                      nk_dots_reduce_sumsq_f64_serial_, nk_load_b256_serial_,
                                      nk_partial_load_b64x4_serial_, nk_store_b256_serial_,
                                      nk_partial_store_b64x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_F32
nk_define_cross_normalized_packed_(angular, f32, serial, f32, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f32_serial, nk_angular_through_f64_from_dot_serial_,
                                   nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_serial_,
                                   nk_partial_load_b64x4_serial_, nk_store_b256_serial_, nk_partial_store_b64x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, f32, serial, f32, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f32_serial, nk_euclidean_through_f64_from_dot_serial_,
                                   nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_serial_,
                                   nk_partial_load_b64x4_serial_, nk_store_b256_serial_, nk_partial_store_b64x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, f32, serial, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f32_serial, nk_angular_through_f64_from_dot_serial_,
                                      nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_serial_,
                                      nk_partial_load_b64x4_serial_, nk_store_b256_serial_,
                                      nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f32, serial, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f32_serial, nk_euclidean_through_f64_from_dot_serial_,
                                      nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_serial_,
                                      nk_partial_load_b64x4_serial_, nk_store_b256_serial_,
                                      nk_partial_store_b64x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_F16
nk_define_cross_normalized_packed_(angular, f16, serial, f16, f32, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_f16_serial, nk_angular_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, f16, serial, f16, f32, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_f16_serial, nk_euclidean_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, f16, serial, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_serial, nk_angular_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f16, serial, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_serial, nk_euclidean_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_cross_normalized_packed_(angular, bf16, serial, bf16, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_bf16_serial, nk_angular_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, bf16, serial, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_serial, nk_euclidean_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, bf16, serial, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_serial, nk_angular_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, bf16, serial, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_serial, nk_euclidean_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_normalized_packed_(angular, e4m3, serial, e4m3, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_serial, nk_angular_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e4m3_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, e4m3, serial, e4m3, e4m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_serial, nk_euclidean_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e4m3_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, e4m3, serial, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_serial, nk_angular_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e4m3_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e4m3, serial, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_serial, nk_euclidean_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e4m3_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_normalized_packed_(angular, e5m2, serial, e5m2, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_serial, nk_angular_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e5m2_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, e5m2, serial, e5m2, e5m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_serial, nk_euclidean_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e5m2_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, e5m2, serial, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_serial, nk_angular_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e5m2_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e5m2, serial, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_serial, nk_euclidean_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e5m2_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_normalized_packed_(angular, e2m3, serial, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_serial, nk_angular_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e2m3_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, e2m3, serial, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_serial, nk_euclidean_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e2m3_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, e2m3, serial, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_serial, nk_angular_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e2m3_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e2m3, serial, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_serial, nk_euclidean_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e2m3_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_normalized_packed_(angular, e2m1, serial, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_serial, nk_angular_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   2)
nk_define_cross_normalized_packed_(euclidean, e2m1, serial, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_serial, nk_euclidean_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   2)
nk_define_cross_normalized_symmetric_(angular, e2m1, serial, e2m1x2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_serial, nk_angular_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(euclidean, e2m1, serial, e2m1x2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_serial, nk_euclidean_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 2)
#endif

#if NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3
/*  Block-scaled distances take every output from wide exact sums, as the serial dots do */
nk_define_cross_scaled_serial_(angulars, nvfp4, nk_angular_from_wide_f32_serial_)
nk_define_cross_scaled_serial_(euclideans, nvfp4, nk_euclidean_from_wide_f32_serial_)
#endif
#if NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0
nk_define_cross_scaled_serial_(angulars, mxfp4, nk_angular_from_wide_f32_serial_)
nk_define_cross_scaled_serial_(euclideans, mxfp4, nk_euclidean_from_wide_f32_serial_)
#endif
#if NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0
nk_define_cross_scaled_serial_(angulars, mxfp8e4m3, nk_angular_from_wide_f32_serial_)
nk_define_cross_scaled_serial_(euclideans, mxfp8e4m3, nk_euclidean_from_wide_f32_serial_)
#endif
#if NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0
nk_define_cross_scaled_serial_(angulars, mxfp6e2m3, nk_angular_from_wide_f32_serial_)
nk_define_cross_scaled_serial_(euclideans, mxfp6e2m3, nk_euclidean_from_wide_f32_serial_)
#endif
#if NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0
nk_define_cross_scaled_serial_(angulars, mxfp6e3m2, nk_angular_from_wide_f32_serial_)
nk_define_cross_scaled_serial_(euclideans, mxfp6e3m2, nk_euclidean_from_wide_f32_serial_)
#endif
#if NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0
nk_define_cross_scaled_serial_(angulars, mxfp8e5m2, nk_angular_from_wide_f32_serial_)
nk_define_cross_scaled_serial_(euclideans, mxfp8e5m2, nk_euclidean_from_wide_f32_serial_)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_normalized_packed_(angular, e3m2, serial, e3m2, e3m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e3m2_serial, nk_angular_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e3m2_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, e3m2, serial, e3m2, e3m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e3m2_serial, nk_euclidean_through_f32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_e3m2_serial_, nk_load_b128_serial_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_serial_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, e3m2, serial, e3m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e3m2_serial, nk_angular_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e3m2_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e3m2, serial, e3m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e3m2_serial, nk_euclidean_through_f32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_e3m2_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_I8
nk_define_cross_normalized_packed_(angular, i8, serial, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_serial, nk_angular_through_i32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, i8, serial, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_serial, nk_euclidean_through_i32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, i8, serial, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_serial, nk_angular_through_i32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, i8, serial, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_serial, nk_euclidean_through_i32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_normalized_packed_(angular, u8, serial, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_serial, nk_angular_through_u32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, u8, serial, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_serial, nk_euclidean_through_u32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, u8, serial, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_serial, nk_angular_through_u32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, u8, serial, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_serial, nk_euclidean_through_u32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_I4
nk_define_cross_normalized_packed_(angular, i4, serial, i4x2, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i4_serial, nk_angular_through_i32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_i4_serial_, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_packed_(euclidean, i4, serial, i4x2, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i4_serial, nk_euclidean_through_i32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_i4_serial_, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(angular, i4, serial, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i4_serial, nk_angular_through_i32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_i4_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(euclidean, i4, serial, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i4_serial, nk_euclidean_through_i32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_i4_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 2)
#endif

#if NUMKONG_DTYPE_U4
nk_define_cross_normalized_packed_(angular, u4, serial, u4x2, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u4_serial, nk_angular_through_u32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_u4_serial_, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_packed_(euclidean, u4, serial, u4x2, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u4_serial, nk_euclidean_through_u32_from_dot_serial_,
                                   nk_dots_reduce_sumsq_u4_serial_, nk_load_b128_serial_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(angular, u4, serial, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u4_serial, nk_angular_through_u32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_u4_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(euclidean, u4, serial, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u4_serial, nk_euclidean_through_u32_from_dot_serial_,
                                      nk_dots_reduce_sumsq_u4_serial_, nk_load_b128_serial_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                      nk_partial_store_b32x4_serial_, 2)
#endif

#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("", on)
#elif defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#endif // NUMKONG_TARGET_SERIAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_SPATIALS_SERIAL_H
