/**
 *  @file include/numkong/spatials/alder.h
 *  @author Ash Vardanian
 *  @date March 4, 2026
 *  @brief Batched spatial distances for Alder Lake, AVX-VNNI.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_ALDER_H
#define NUMKONG_SPATIALS_ALDER_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_ALDER_

#include "numkong/spatial/haswell.h" // `nk_angular_through_f32_from_dot_haswell_`
#include "numkong/dots/alder.h"      // `nk_dots_reduce_sumsq_i8_alder_`
#include "numkong/dots/serial.h"     // `nk_define_cross_normalized_packed_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,avxvnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "avxvnni")
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_scaled_packed_tile_(angulars, mxfp4, alder, u16, nk_dot_nvfp4x128_operand_haswell_t,
                                    nk_dot_nvfp4x128_state_haswell_t, nk_dot_scaled_mxfp4x128_init_haswell_,
                                    nk_load_scaled_mxfp4x128_haswell_, nk_dot_scaled_nvfp4x128_update_alder_,
                                    nk_dot_scaled_mxfp4x128_reduce_haswell_, nk_angular_f32x4_from_prepared_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp4_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp4, alder, u16, nk_dot_nvfp4x128_operand_haswell_t,
                                    nk_dot_nvfp4x128_state_haswell_t, nk_dot_scaled_mxfp4x128_init_haswell_,
                                    nk_load_scaled_mxfp4x128_haswell_, nk_dot_scaled_nvfp4x128_update_alder_,
                                    nk_dot_scaled_mxfp4x128_reduce_haswell_, nk_euclidean_f32x4_from_relative_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp4_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e2m3, alder, i8, nk_dot_scaled_e2m3x32_operand_haswell_t,
                                    nk_dot_through_f32_state_haswell_t_, nk_dot_scaled_f32_init_haswell_,
                                    nk_load_scaled_mxfp6e2m3x32_haswell_, nk_dot_scaled_e2m3x32_update_alder_,
                                    nk_dot_scaled_f32_reduce_haswell_, nk_angular_f32x4_from_prepared_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e2m3, alder, i8, nk_dot_scaled_e2m3x32_operand_haswell_t,
                                    nk_dot_through_f32_state_haswell_t_, nk_dot_scaled_f32_init_haswell_,
                                    nk_load_scaled_mxfp6e2m3x32_haswell_, nk_dot_scaled_e2m3x32_update_alder_,
                                    nk_dot_scaled_f32_reduce_haswell_, nk_euclidean_f32x4_from_relative_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_ALDER // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_MXFP4 || \
    NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,avxvnni"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "avxvnni")
#endif
#endif

#if NUMKONG_DTYPE_I8
nk_define_cross_normalized_packed_(angular, i8, alder, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_alder, nk_angular_through_i32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_i8_alder_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, 1)
nk_define_cross_normalized_symmetric_(angular, i8, alder, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_alder, nk_angular_through_i32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_i8_alder_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_, 1)

nk_define_cross_normalized_packed_(euclidean, i8, alder, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_alder, nk_euclidean_through_i32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_i8_alder_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, 1)
nk_define_cross_normalized_symmetric_(euclidean, i8, alder, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_alder, nk_euclidean_through_i32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_i8_alder_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_, 1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_normalized_packed_(angular, u8, alder, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_alder, nk_angular_through_u32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_u8_alder_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, 1)
nk_define_cross_normalized_symmetric_(angular, u8, alder, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_alder, nk_angular_through_u32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_u8_alder_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_, 1)

nk_define_cross_normalized_packed_(euclidean, u8, alder, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_alder, nk_euclidean_through_u32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_u8_alder_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, 1)
nk_define_cross_normalized_symmetric_(euclidean, u8, alder, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_alder, nk_euclidean_through_u32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_u8_alder_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_, 1)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_normalized_packed_(angular, e2m3, alder, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_alder, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e2m3_alder_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, 1)
nk_define_cross_normalized_packed_(euclidean, e2m3, alder, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_alder, nk_euclidean_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e2m3_alder_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, 1)
nk_define_cross_normalized_symmetric_(angular, e2m3, alder, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_alder, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m3_alder_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e2m3, alder, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_alder, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m3_alder_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_normalized_packed_(angular, e2m1, alder, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_alder, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, 2)
nk_define_cross_normalized_packed_(euclidean, e2m1, alder, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_alder, nk_euclidean_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, 2)
nk_define_cross_normalized_symmetric_(angular, e2m1, alder, e2m1x2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_alder, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_, 2)
nk_define_cross_normalized_symmetric_(euclidean, e2m1, alder, e2m1x2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_alder, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_, 2)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_scaled_packed_(angulars, mxfp4, alder, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp4, alder, u16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp4, alder, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp4, alder, u16, nk_euclidean_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_(angulars, mxfp6e2m3, alder, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e2m3, alder, i8, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e2m3, alder, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e2m3, alder, i8, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_MXFP4 || \
    NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_ALDER

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_ALDER_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIALS_ALDER_H
