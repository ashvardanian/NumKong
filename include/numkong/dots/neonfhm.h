/**
 *  @file include/numkong/dots/neonfhm.h
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief SIMD-accelerated Batched Dot Products for NEON FHM.
 *
 *  @sa c/numkong/dots.h
 *
 *  Uses FMLAL, FEAT_FHM, for widening fp16 → f32 multiply-accumulate, which is 20-48% faster than
 *  the convert-then-FMA approach used in neonhalf.h.
 */
#ifndef NUMKONG_DOTS_NEONFHM_H
#define NUMKONG_DOTS_NEONFHM_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONFHM_

#include "numkong/dots/serial.h" // `nk_cross_packed_buffer_header_t`
#include "numkong/dots/neon.h" // `nk_cross_scaled_exact_wide_mxfp8e4m3_neon_`
#include "numkong/dot/neonfhm.h"    // `nk_dot_f16x8_state_neonfhm_t`
#include "numkong/reduce/neonfhm.h" // `nk_reduce_moments_chunked_e4m3_neonfhm_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16+fp16fml"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16+fp16fml")
#endif

#pragma region Norms

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e4m3_neonfhm_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e4m3_neonfhm_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e5m2_neonfhm_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e5m2_neonfhm_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

#pragma endregion Norms

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F16
nk_define_cross_pack_rows_(dots, f16, neonfhm, f16, f16, nk_b128_vec_t, nk_load_b128_neon_, nk_partial_load_b16x8_neon_,
                           nk_store_b128_neon_, nk_partial_store_b16x8_neon_, /*simd_width=*/8,
                           /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, f16, neonfhm, f16, f16, f32, nk_b128_vec_t, nk_dot_f16x8_state_neonfhm_t,
                             nk_b128_vec_t, nk_dot_f16x8_init_neonfhm, nk_load_b128_neon_, nk_partial_load_b16x8_neon_,
                             nk_load_b128_neon_, nk_partial_load_b16x8_neon_, nk_dot_f16x8_update_neonfhm,
                             nk_dot_f16x8_finalize_neonfhm, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_rows_(dots, e4m3, neonfhm, e4m3, f16, nk_b256_vec_t, nk_load_e4m3x16_to_f16x16_shifted_neon_,
                           nk_partial_load_e4m3x16_to_f16x16_shifted_neon_, nk_store_b256_neon_,
                           nk_partial_store_b16x16_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e4m3, neonfhm, e4m3, f16, f32, nk_b256_vec_t, nk_dot_through_f16_state_neonfhm_t_,
                             nk_b128_vec_t, nk_dot_through_f16_init_neonfhm_, nk_load_e4m3x16_to_f16x16_shifted_neon_,
                             nk_partial_load_e4m3x16_to_f16x16_shifted_neon_, nk_load_b256_neon_,
                             nk_partial_load_b16x16_neon_, nk_dot_through_f16_update_neonfhm_,
                             nk_dot_e4m3_through_f16_finalize_neonfhm_, nk_store_b128_neon_,
                             nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_rows_(dots, e5m2, neonfhm, e5m2, f16, nk_b256_vec_t, nk_load_e5m2x16_to_f16x16_neon_,
                           nk_partial_load_e5m2x16_to_f16x16_neon_, nk_store_b256_neon_, nk_partial_store_b16x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e5m2, neonfhm, e5m2, f16, f32, nk_b256_vec_t, nk_dot_through_f16_state_neonfhm_t_,
                             nk_b128_vec_t, nk_dot_through_f16_init_neonfhm_, nk_load_e5m2x16_to_f16x16_neon_,
                             nk_partial_load_e5m2x16_to_f16x16_neon_, nk_load_b256_neon_, nk_partial_load_b16x16_neon_,
                             nk_dot_through_f16_update_neonfhm_, nk_dot_through_f16_finalize_neonfhm_,
                             nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_rows_(dots, mxfp8e4m3, neonfhm, e4m3, f16, nk_b256_vec_t, nk_load_e4m3x16_to_f16x16_neon_,
                           nk_partial_load_e4m3x16_to_f16x16_neon_, nk_store_b256_neon_, nk_partial_store_b16x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp8e4m3, neonfhm, f16, nk_dot_scaled_f16x32_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_f16x32_neon_, nk_dot_scaled_f16x32_update_neonfhm,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_neon_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_, /*normalized=*/0,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_rows_(dots, mxfp8e5m2, neonfhm, e5m2, f16, nk_b256_vec_t, nk_load_e5m2x16_to_f16x16_neon_,
                           nk_partial_load_e5m2x16_to_f16x16_neon_, nk_store_b256_neon_, nk_partial_store_b16x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp8e5m2, neonfhm, f16, nk_dot_scaled_f16x32_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_f16x32_neon_, nk_dot_scaled_f16x32_update_neonfhm,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_neon_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_, /*normalized=*/0,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_NEONFHM
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F16
/* F16 GEMM using FMLAL: depth_simd_dimensions=8 (8 f16s = 16 bytes = NEON register width) */
nk_define_cross_pack_size_(dots, f16, neonfhm, f16, f16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f16, neonfhm)
nk_define_cross_pack_(dots, f16, neonfhm, f16, f16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_f16_neon_,
                      /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f16, neonfhm, f16, f32, nk_b128_vec_t, nk_dot_f16x8_state_neonfhm_t, nk_b128_vec_t,
                           nk_dot_f16x8_init_neonfhm, nk_load_b128_neon_, nk_partial_load_b16x8_neon_,
                           nk_dot_f16x8_update_neonfhm, nk_dot_f16x8_finalize_neonfhm, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f16, neonfhm, f16, f32, /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
#endif

/*  E4M3 GEMM via FMLAL: B packs widened to F16 at 2⁻⁸, A widens in the loader by the same shift */
#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_size_(dots, e4m3, neonfhm, e4m3, f16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e4m3, neonfhm)
nk_define_cross_pack_(dots, e4m3, neonfhm, e4m3, f16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e4m3_neonfhm_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e4m3, neonfhm, e4m3, f32, nk_b256_vec_t, nk_dot_through_f16_state_neonfhm_t_,
                           nk_b128_vec_t, nk_dot_through_f16_init_neonfhm_, nk_load_e4m3x16_to_f16x16_shifted_neon_,
                           nk_partial_load_e4m3x16_to_f16x16_shifted_neon_, nk_dot_through_f16_update_neonfhm_,
                           nk_dot_e4m3_through_f16_finalize_neonfhm_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e4m3, neonfhm, e4m3, f32, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

/*  E5M2 GEMM via FMLAL: B packs widened to F16, A widens in the loader by the same shift */
#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_size_(dots, e5m2, neonfhm, e5m2, f16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e5m2, neonfhm)
nk_define_cross_pack_(dots, e5m2, neonfhm, e5m2, f16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e5m2_neonfhm_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e5m2, neonfhm, e5m2, f32, nk_b256_vec_t, nk_dot_through_f16_state_neonfhm_t_,
                           nk_b128_vec_t, nk_dot_through_f16_init_neonfhm_, nk_load_e5m2x16_to_f16x16_neon_,
                           nk_partial_load_e5m2x16_to_f16x16_neon_, nk_dot_through_f16_update_neonfhm_,
                           nk_dot_through_f16_finalize_neonfhm_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e5m2, neonfhm, e5m2, f32, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
/*  MXFP8 shares the base NEON F16 packs, accumulating each block with FMLAL */
nk_define_cross_pack_size_(dots, mxfp8e4m3, neonfhm, e4m3, f16, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp8e4m3, neonfhm)
nk_define_cross_pack_(dots, mxfp8e4m3, neonfhm, e4m3, f16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e4m3_neonfhm_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp8e4m3, neonfhm, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp8e4m3, neonfhm, f16, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_size_(dots, mxfp8e5m2, neonfhm, e5m2, f16, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp8e5m2, neonfhm)
nk_define_cross_pack_(dots, mxfp8e5m2, neonfhm, e5m2, f16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e5m2_neonfhm_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp8e5m2, neonfhm, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp8e5m2, neonfhm, f16, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_neonfhm(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_neonfhm_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/8, sizeof(nk_f16_t),
                                                                 columns_begin);
    nk_f16_t *packed = (nk_f16_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_neon_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                     (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_reduce_sumsq_f16_neon_(packed + column * values_stride, depth, sizeof(nk_f16_t));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_NEONFHM

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONFHM_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOTS_NEONFHM_H
