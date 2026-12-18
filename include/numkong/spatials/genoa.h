/**
 *  @file include/numkong/spatials/genoa.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for Genoa, AVX-512 BF16.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_GENOA_H
#define NUMKONG_SPATIALS_GENOA_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_GENOA_

#include "numkong/spatial/haswell.h" // `nk_angular_through_f32_from_dot_haswell_`
#include "numkong/dots/genoa.h"      // `nk_dots_reduce_sumsq_bf16_genoa_`
#include "numkong/dots/serial.h"     // `nk_define_cross_normalized_packed_`
#include "numkong/cast/icelake.h"   // `nk_e5m2x32_to_bf16x32_icelake_`
#include "numkong/dot/skylake.h"    // `nk_dot_through_f32_finalize_skylake_`
#include "numkong/reduce/skylake.h" // `nk_reduce_add_f32x16_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_GENOA // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2
#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512bf16", "f16c", "fma", "bmi", "bmi2")
#endif
#endif

#if NUMKONG_DTYPE_BF16
nk_define_cross_normalized_packed_(angular, bf16, genoa, bf16, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_bf16_genoa, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_bf16_genoa_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, bf16, genoa, bf16, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_bf16_genoa, nk_euclidean_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_bf16_genoa_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, bf16, genoa, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_genoa, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_bf16_genoa_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, bf16, genoa, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_genoa, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_bf16_genoa_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_normalized_packed_(angular, e4m3, genoa, e4m3, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_genoa, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e4m3_genoa_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, e4m3, genoa, e4m3, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_genoa, nk_euclidean_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e4m3_genoa_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, e4m3, genoa, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_genoa, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e4m3_genoa_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e4m3, genoa, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_genoa, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e4m3_genoa_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_normalized_packed_(angular, e5m2, genoa, e5m2, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_genoa, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e5m2_genoa_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, e5m2, genoa, e5m2, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_genoa, nk_euclidean_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e5m2_genoa_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, e5m2, genoa, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_genoa, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e5m2_genoa_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e5m2, genoa, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_genoa, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e5m2_genoa_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_GENOA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_GENOA_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIALS_GENOA_H
