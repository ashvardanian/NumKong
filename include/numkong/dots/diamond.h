/**
 *  @file include/numkong/dots/diamond.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated Batched Dot Products for Diamond Rapids.
 *
 *  @sa c/numkong/dots.h
 *
 *  Uses VCVTHF82PH/VCVTBF82PH for native FP8 → FP16 conversion, then VDPPHPS for FP16-pair dot
 *  products accumulating into FP32. Processes 32 FP8 elements per iteration.
 */
#ifndef NUMKONG_DOTS_DIAMOND_H
#define NUMKONG_DOTS_DIAMOND_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_DIAMOND_

#include "numkong/dot/diamond.h"  // `nk_dot_state_through_f16_diamond_t_`
#include "numkong/dots/serial.h"  // `nk_define_dots_pack_`
#include "numkong/dots/skylake.h" // `nk_dots_sumsq_e4m3_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__) && __clang_major__ >= 22
#pragma clang attribute push(                                                                                \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                                    \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2-512,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "avx10.2", "f16c", "fma", \
                   "bmi", "bmi2")
#endif

NUMKONG_INLINE void nk_dot_update_scaled_nvfp4x128_diamond_(nk_dot_state_nvfp4x128_skylake_t *state,
                                                            nk_dot_operand_nvfp4x128_skylake_t a,
                                                            nk_dot_operand_nvfp4x128_skylake_t b) {
    nk_dot_update_nvfp4x128_diamond(state, a, b, 0, 128);
}

/** Two E2M3 blocks: VPDPBSSD gives lane j four products of block j / 8, flushed with the scale
 *  products, the 64 the two lifts put in taken back after them. */
NUMKONG_INLINE void nk_dot_update_scaled_e2m3x64_diamond_(nk_dot_state_through_f32_skylake_t_ *state,
                                                          nk_dot_operand_scaled_e2m3x64_skylake_t a,
                                                          nk_dot_operand_scaled_e2m3x64_skylake_t b) {
    __m512i const blocks_i32x16 = _mm512_dpbssd_epi32(_mm512_setzero_si512(), a.values_i8x64, b.values_i8x64);
    __m512 const scales_f32x16 = _mm512_mul_ps(_mm512_mul_ps(a.scales_f32x16, b.scales_f32x16),
                                               _mm512_set1_ps(0x1p-6f));
    state->sum_f32x16 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blocks_i32x16), scales_f32x16, state->sum_f32x16);
}

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_(nk_dots_pack_e4m3_diamond_, nk_e4m3_k, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e4m3_skylake_,
                     /*simd_width=*/64, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e4m3_diamond_, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_through_f16_diamond_t_, nk_b128_vec_t, nk_dot_init_through_f16_diamond_,
                     nk_load_e4m3x32_to_f16x32_diamond_, nk_partial_load_e4m3x32_to_f16x32_diamond_,
                     nk_load_e4m3x32_to_f16x32_diamond_, nk_partial_load_e4m3x32_to_f16x32_diamond_,
                     nk_dot_update_through_f16_diamond_, nk_dot_finalize_through_f16_diamond_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e4m3_diamond_, nk_dots_tile_e4m3_diamond_, nk_e4m3_t, nk_e4m3_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e4m3_diamond_, nk_dots_tile_e4m3_diamond_, nk_dots_sums_none_serial_,
                          nk_e4m3_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_(nk_dots_pack_e5m2_diamond_, nk_e5m2_k, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e5m2_skylake_,
                     /*simd_width=*/64, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e5m2_diamond_, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_through_f16_diamond_t_, nk_b128_vec_t, nk_dot_init_through_f16_diamond_,
                     nk_load_e5m2x32_to_f16x32_diamond_, nk_partial_load_e5m2x32_to_f16x32_diamond_,
                     nk_load_e5m2x32_to_f16x32_diamond_, nk_partial_load_e5m2x32_to_f16x32_diamond_,
                     nk_dot_update_through_f16_diamond_, nk_dot_finalize_through_f16_diamond_, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e5m2_diamond_, nk_dots_tile_e5m2_diamond_, nk_e5m2_t, nk_e5m2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e5m2_diamond_, nk_dots_tile_e5m2_diamond_, nk_dots_sums_none_serial_,
                          nk_e5m2_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_diamond_, nk_nvfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_haswell_, nk_partial_load_e2m1x64_to_i8x64_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_i8x64_haswell_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e2m1_skylake_, /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_diamond_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                  nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_nvfp4x128_skylake_,
                                  nk_load_scaled_nvfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_diamond_,
                                  nk_dot_reduce_scaled_nvfp4x128_skylake_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_diamond_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                   nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_nvfp4x128_skylake_,
                                   nk_load_scaled_nvfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_diamond_,
                                   nk_dot_reduce_scaled_nvfp4x128_skylake_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_diamond_, nk_dots_pack_nvfp4_diamond_,
                                    nk_dots_tile_nvfp4_diamond_, nk_dots_sumsq_nvfp4_diamond_,
                                    nk_dots_recompute_nvfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_diamond_, nk_dots_pack_nvfp4_diamond_,
                                       nk_dots_tile_nvfp4_diamond_, nk_dots_sumsq_nvfp4_diamond_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_diamond_, nk_mxfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_haswell_, nk_partial_load_e2m1x64_to_i8x64_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_i8x64_haswell_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m1_skylake_, /*simd_width=*/32,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_diamond_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                  nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_mxfp4x128_skylake_,
                                  nk_load_scaled_mxfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_diamond_,
                                  nk_dot_reduce_scaled_mxfp4x128_skylake_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_diamond_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                   nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_mxfp4x128_skylake_,
                                   nk_load_scaled_mxfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_diamond_,
                                   nk_dot_reduce_scaled_mxfp4x128_skylake_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_diamond_, nk_dots_pack_mxfp4_diamond_,
                                    nk_dots_tile_mxfp4_diamond_, nk_dots_sumsq_mxfp4_diamond_,
                                    nk_dots_recompute_mxfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_diamond_, nk_dots_pack_mxfp4_diamond_,
                                       nk_dots_tile_mxfp4_diamond_, nk_dots_sumsq_mxfp4_diamond_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_diamond_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m3x64_to_i8x64_skylake_, nk_partial_load_e2m3x64_to_i8x64_skylake_,
                     nk_store_b512_skylake_, nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m3_skylake_, /*simd_width=*/64,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_diamond_, nk_i8_t, nk_dot_operand_scaled_e2m3x64_skylake_t,
                                  nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                  nk_load_scaled_mxfp6e2m3x64_skylake_, nk_dot_update_scaled_e2m3x64_diamond_,
                                  nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/64, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_diamond_, nk_i8_t, nk_dot_operand_scaled_e2m3x64_skylake_t,
                                   nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                   nk_load_scaled_mxfp6e2m3x64_skylake_, nk_dot_update_scaled_e2m3x64_diamond_,
                                   nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/64)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_diamond_, nk_dots_pack_mxfp6e2m3_diamond_,
                                    nk_dots_tile_mxfp6e2m3_diamond_, nk_dots_sumsq_mxfp6e2m3_diamond_,
                                    nk_dots_recompute_mxfp6e2m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_diamond_, nk_dots_pack_mxfp6e2m3_diamond_,
                                       nk_dots_tile_mxfp6e2m3_diamond_, nk_dots_sumsq_mxfp6e2m3_diamond_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_DIAMOND // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__) && __clang_major__ >= 22
#pragma clang attribute push(                                                                                \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                                    \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2-512,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "avx10.2", "f16c", "fma", \
                   "bmi", "bmi2")
#endif

#if NUMKONG_DTYPE_E4M3
/* E4M3 GEMM: depth_simd_dimensions=32 (32 e4m3s = 32 bytes), FP16 intermediate, F32 accumulator */
nk_define_dots_pack_entries_(e4m3, diamond, nk_e4m3_t, nk_f32_t, nk_dots_pack_e4m3_diamond_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e4m3, diamond, nk_f32_t, nk_dots_packed_e4m3_diamond_, nk_dots_symmetric_e4m3_diamond_)
#endif

#if NUMKONG_DTYPE_E5M2
/* E5M2 GEMM: depth_simd_dimensions=32 (32 e5m2s = 32 bytes), FP16 intermediate, F32 accumulator */
nk_define_dots_pack_entries_(e5m2, diamond, nk_e5m2_t, nk_f32_t, nk_dots_pack_e5m2_diamond_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e5m2, diamond, nk_f32_t, nk_dots_packed_e5m2_diamond_, nk_dots_symmetric_e5m2_diamond_)
#endif

/*  NVFP4 GEMM on the streaming kit over Haswell's packs, two rows per register tile */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_entries_(nvfp4, diamond, nk_u16_t, nk_f32_t, nk_dots_pack_nvfp4_diamond_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, nvfp4, diamond, nk_f32_t, nk_dots_packed_nvfp4_diamond_, nk_dots_symmetric_nvfp4_diamond_)
#endif

/*  MX GEMMs: one rebased scale byte per block, staged per call, block partials exact in integers,
 *  one flush per block */
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_(mxfp4, diamond, nk_u16_t, nk_f32_t, nk_dots_pack_mxfp4_diamond_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp4, diamond, nk_f32_t, nk_dots_packed_mxfp4_diamond_, nk_dots_symmetric_mxfp4_diamond_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, diamond, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_diamond_,
                             /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, diamond, nk_f32_t, nk_dots_packed_mxfp6e2m3_diamond_,
                        nk_dots_symmetric_mxfp6e2m3_diamond_)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_DOTS
#endif // NUMKONG_TARGET_DIAMOND

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_DIAMOND_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_DOTS_DIAMOND_H
