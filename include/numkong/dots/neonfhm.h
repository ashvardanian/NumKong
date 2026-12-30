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

#include "numkong/dots/serial.h"    // `nk_dots_packed_buffer_header_t`
#include "numkong/dots/neon.h"      // `nk_dots_recompute_mxfp8e4m3_neon_`
#include "numkong/dot/neonfhm.h"    // `nk_dot_state_f16x8_neonfhm_t`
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

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e4m3_neonfhm_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e4m3_neonfhm_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e5m2_neonfhm_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e5m2_neonfhm_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

#pragma endregion Norms

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F16
nk_define_dots_pack_(nk_dots_pack_f16_neonfhm_, nk_f16_k, nk_f16_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b16x8_neon_, nk_store_b128_neon_, nk_partial_store_b16x8_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_f16_neon_, /*simd_width=*/8,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_f16_neonfhm_, nk_f16_t, nk_f16_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_f16x8_neonfhm_t, nk_b128_vec_t, nk_dot_init_f16x8_neonfhm, nk_load_b128_neon_,
                     nk_partial_load_b16x8_neon_, nk_load_b128_neon_, nk_partial_load_b16x8_neon_,
                     nk_dot_update_f16x8_neonfhm, nk_dot_finalize_f16x8_neonfhm, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_f16_neonfhm_, nk_dots_tile_f16_neonfhm_, nk_f16_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_f16_neonfhm_, nk_dots_tile_f16_neonfhm_, nk_dots_sums_none_serial_,
                          nk_f16_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_(nk_dots_pack_e4m3_neonfhm_, nk_e4m3_k, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e4m3x16_to_f16x16_shifted_neon_, nk_partial_load_e4m3x16_to_f16x16_shifted_neon_,
                     nk_store_b256_neon_, nk_partial_store_b16x16_neon_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e4m3_neonfhm_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e4m3_neonfhm_, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f16_neonfhm_t_, nk_b128_vec_t, nk_dot_init_through_f16_neonfhm_,
                     nk_load_e4m3x16_to_f16x16_shifted_neon_, nk_partial_load_e4m3x16_to_f16x16_shifted_neon_,
                     nk_load_b256_neon_, nk_partial_load_b16x16_neon_, nk_dot_update_through_f16_neonfhm_,
                     nk_dot_finalize_e4m3_through_f16_neonfhm_, nk_store_b128_neon_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e4m3_neonfhm_, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f16_neonfhm_t_, nk_b128_vec_t, nk_dot_init_through_f16_neonfhm_,
                     nk_load_e4m3x16_to_f16x16_shifted_neon_, nk_partial_load_e4m3x16_to_f16x16_shifted_neon_,
                     nk_load_e4m3x16_to_f16x16_shifted_neon_, nk_partial_load_e4m3x16_to_f16x16_shifted_neon_,
                     nk_dot_update_through_f16_neonfhm_, nk_dot_finalize_e4m3_through_f16_neonfhm_, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e4m3_neonfhm_, nk_dots_tile_e4m3_neonfhm_, nk_e4m3_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e4m3_neonfhm_, nk_dots_tile_symmetric_e4m3_neonfhm_,
                          nk_dots_sums_none_serial_, nk_e4m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_(nk_dots_pack_e5m2_neonfhm_, nk_e5m2_k, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e5m2x16_to_f16x16_neon_, nk_partial_load_e5m2x16_to_f16x16_neon_, nk_store_b256_neon_,
                     nk_partial_store_b16x16_neon_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e5m2_neonfhm_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e5m2_neonfhm_, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f16_neonfhm_t_, nk_b128_vec_t, nk_dot_init_through_f16_neonfhm_,
                     nk_load_e5m2x16_to_f16x16_neon_, nk_partial_load_e5m2x16_to_f16x16_neon_, nk_load_b256_neon_,
                     nk_partial_load_b16x16_neon_, nk_dot_update_through_f16_neonfhm_,
                     nk_dot_finalize_through_f16_neonfhm_, nk_store_b128_neon_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e5m2_neonfhm_, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_through_f16_neonfhm_t_, nk_b128_vec_t, nk_dot_init_through_f16_neonfhm_,
                     nk_load_e5m2x16_to_f16x16_neon_, nk_partial_load_e5m2x16_to_f16x16_neon_,
                     nk_load_e5m2x16_to_f16x16_neon_, nk_partial_load_e5m2x16_to_f16x16_neon_,
                     nk_dot_update_through_f16_neonfhm_, nk_dot_finalize_through_f16_neonfhm_, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e5m2_neonfhm_, nk_dots_tile_e5m2_neonfhm_, nk_e5m2_t, nk_f16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e5m2_neonfhm_, nk_dots_tile_symmetric_e5m2_neonfhm_,
                          nk_dots_sums_none_serial_, nk_e5m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_neonfhm_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e4m3x16_to_f16x16_neon_, nk_partial_load_e4m3x16_to_f16x16_neon_, nk_store_b256_neon_,
                     nk_partial_store_b16x16_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e4m3_neonfhm_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_neonfhm_, nk_f16_t, nk_dot_operand_scaled_f16x32_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_f16x32_neon_, nk_dot_update_scaled_f16x32_neonfhm,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_neonfhm_, nk_f16_t, nk_dot_operand_scaled_f16x32_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_f16x32_neon_, nk_dot_update_scaled_f16x32_neonfhm,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_neonfhm_, nk_dots_pack_mxfp8e4m3_neonfhm_,
                                    nk_dots_tile_mxfp8e4m3_neonfhm_, nk_dots_sumsq_mxfp8e4m3_neonfhm_,
                                    nk_dots_recompute_mxfp8e4m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k,
                                    nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_neonfhm_, nk_dots_pack_mxfp8e4m3_neonfhm_,
                                       nk_dots_tile_mxfp8e4m3_neonfhm_, nk_dots_sumsq_mxfp8e4m3_neonfhm_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_neonfhm_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_f16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e5m2x16_to_f16x16_neon_, nk_partial_load_e5m2x16_to_f16x16_neon_, nk_store_b256_neon_,
                     nk_partial_store_b16x16_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e5m2_neonfhm_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_neonfhm_, nk_f16_t, nk_dot_operand_scaled_f16x32_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_f16x32_neon_, nk_dot_update_scaled_f16x32_neonfhm,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_neonfhm_, nk_f16_t, nk_dot_operand_scaled_f16x32_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_f16x32_neon_, nk_dot_update_scaled_f16x32_neonfhm,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_neonfhm_, nk_dots_pack_mxfp8e5m2_neonfhm_,
                                    nk_dots_tile_mxfp8e5m2_neonfhm_, nk_dots_sumsq_mxfp8e5m2_neonfhm_,
                                    nk_dots_recompute_mxfp8e5m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k,
                                    nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_neonfhm_, nk_dots_pack_mxfp8e5m2_neonfhm_,
                                       nk_dots_tile_mxfp8e5m2_neonfhm_, nk_dots_sumsq_mxfp8e5m2_neonfhm_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_NEONFHM
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F16
/* F16 GEMM using FMLAL: depth_simd_dimensions=8 (8 f16s = 16 bytes = NEON register width) */
nk_define_dots_pack_entries_(f16, neonfhm, nk_f16_t, nk_f32_t, nk_dots_pack_f16_neonfhm_, /*depth_simd_dimensions=*/8,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, f16, neonfhm, nk_f32_t, nk_dots_packed_f16_neonfhm_, nk_dots_symmetric_f16_neonfhm_)
#endif

/*  E4M3 GEMM via FMLAL: B packs widened to F16 at 2⁻⁸, A widens in the loader by the same shift */
#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_entries_(e4m3, neonfhm, nk_f16_t, nk_f32_t, nk_dots_pack_e4m3_neonfhm_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e4m3, neonfhm, nk_f32_t, nk_dots_packed_e4m3_neonfhm_, nk_dots_symmetric_e4m3_neonfhm_)
#endif

/*  E5M2 GEMM via FMLAL: B packs widened to F16, A widens in the loader by the same shift */
#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_entries_(e5m2, neonfhm, nk_f16_t, nk_f32_t, nk_dots_pack_e5m2_neonfhm_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e5m2, neonfhm, nk_f32_t, nk_dots_packed_e5m2_neonfhm_, nk_dots_symmetric_e5m2_neonfhm_)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
/*  MXFP8 shares the base NEON F16 packs, accumulating each block with FMLAL */
nk_define_dots_pack_entries_(mxfp8e4m3, neonfhm, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_neonfhm_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e4m3, neonfhm, nk_f32_t, nk_dots_packed_mxfp8e4m3_neonfhm_,
                        nk_dots_symmetric_mxfp8e4m3_neonfhm_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_(mxfp8e5m2, neonfhm, nk_f16_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_neonfhm_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e5m2, neonfhm, nk_f32_t, nk_dots_packed_mxfp8e5m2_neonfhm_,
                        nk_dots_symmetric_mxfp8e5m2_neonfhm_)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_neonfhm(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_dots_pack_init_serial_(b_packed, columns, depth,
                                                              /*depth_simd_dimensions=*/8, sizeof(nk_f16_t),
                                                              columns_begin);
    nk_f16_t *packed = (nk_f16_t *)nk_advance_bytes_(b_packed, sizeof(nk_dots_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_transpose_rows_b16_neon_((nk_u16_t const *)b, b_stride, columns_begin, columns_end, depth,
                                     (nk_u16_t *)(packed + columns_begin * values_stride), values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; ++column)
        norms[column] = nk_dots_sumsq_f16_neon_(packed + column * values_stride, depth, sizeof(nk_f16_t));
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
