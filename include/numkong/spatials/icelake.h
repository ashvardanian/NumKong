/**
 *  @file include/numkong/spatials/icelake.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for Ice Lake, AVX-512 VNNI/VBMI.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_ICELAKE_H
#define NUMKONG_SPATIALS_ICELAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_ICELAKE_

#include "numkong/spatial/haswell.h"
#include "numkong/dots/icelake.h"
#include "numkong/dots/serial.h"
#include "numkong/reduce/skylake.h" // `nk_reduce_add_f32x16_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_ICELAKE // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_I4 || NUMKONG_DTYPE_U4 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1
#if defined(__clang__)
#pragma clang attribute push(                                                                                        \
    __attribute__((                                                                                                  \
        target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512vnni,avx512vbmi,avx512vpopcntdq,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512vnni", "avx512vbmi", \
                   "avx512vpopcntdq", "f16c", "fma", "bmi", "bmi2")
#endif
#endif

#if NUMKONG_DTYPE_I8
nk_define_cross_normalized_packed_(angular, i8, icelake, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_icelake, nk_angular_through_i32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_i8_icelake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, i8, icelake, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_icelake, nk_euclidean_through_i32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_i8_icelake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, i8, icelake, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_icelake, nk_angular_through_i32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_i8_icelake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, i8, icelake, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_icelake, nk_euclidean_through_i32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_i8_icelake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_normalized_packed_(angular, u8, icelake, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_icelake, nk_angular_through_u32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_u8_icelake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, u8, icelake, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_icelake, nk_euclidean_through_u32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_u8_icelake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, u8, icelake, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_icelake, nk_angular_through_u32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_u8_icelake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, u8, icelake, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_icelake, nk_euclidean_through_u32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_u8_icelake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_I4
nk_define_cross_normalized_packed_(angular, i4, icelake, i4x2, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i4_icelake, nk_angular_through_i32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_i4_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_packed_(euclidean, i4, icelake, i4x2, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i4_icelake, nk_euclidean_through_i32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_i4_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_symmetric_(angular, i4, icelake, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i4_icelake, nk_angular_through_i32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_i4_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_symmetric_(euclidean, i4, icelake, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i4_icelake, nk_euclidean_through_i32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_i4_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 2)
#endif

#if NUMKONG_DTYPE_U4
nk_define_cross_normalized_packed_(angular, u4, icelake, u4x2, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u4_icelake, nk_angular_through_u32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_u4_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_packed_(euclidean, u4, icelake, u4x2, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u4_icelake, nk_euclidean_through_u32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_u4_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_symmetric_(angular, u4, icelake, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u4_icelake, nk_angular_through_u32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_u4_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_symmetric_(euclidean, u4, icelake, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u4_icelake, nk_euclidean_through_u32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_u4_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 2)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_cross_normalized_packed_(angular, e2m3, icelake, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_icelake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e2m3_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, e2m3, icelake, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_icelake,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e2m3_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, e2m3, icelake, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_icelake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m3_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e2m3, icelake, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_icelake, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m3_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_normalized_packed_(angular, e2m1, icelake, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_icelake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_packed_(euclidean, e2m1, icelake, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_icelake,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e2m1_serial_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_symmetric_(angular, e2m1, icelake, e2m1x2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_icelake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_symmetric_(euclidean, e2m1, icelake, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m1_icelake,
                                      nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e2m1_serial_,
                                      nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 2)
#endif

#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_I4 || NUMKONG_DTYPE_U4 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_ICELAKE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_ICELAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIALS_ICELAKE_H
