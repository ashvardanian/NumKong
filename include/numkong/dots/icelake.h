/**
 *  @file include/numkong/dots/icelake.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SIMD-accelerated Batched Dot Products for Ice Lake.
 *
 *  @sa c/numkong/dots.h
 *
 *  @section ice_dots_instructions Relevant Instructions
 *
 *  @verbatim
 *  Intrinsic             Instruction               Icelake    Genoa
 *  _mm512_dpbusd_epi32   VPDPBUSD (ZMM, ZMM, ZMM)  5cy @ p0   4cy @ p01
 *  _mm512_dpwssd_epi32   VPDPWSSD (ZMM, ZMM, ZMM)  5cy @ p0   4cy @ p01
 *  _mm512_cvtepi8_epi32  VPMOVSXBD (ZMM, XMM)      3cy @ p5   3cy @ p12
 *  _mm512_loadu_si512    VMOVDQU64 (ZMM, M512)     7cy @ p23  7cy @ p23
 *  @endverbatim
 *
 *  Ice Lake's VNNI instructions accelerate int8 GEMM by computing 4-element dot products per lane.
 *  VPDPBUSD/VPDPWSSD bottleneck on port 0, limiting throughput to 1/cy. AMD Genoa achieves 0.5/cy
 *  via dual-issue on ports 0-1, making it significantly faster for quantized inference workloads.
 */
#ifndef NUMKONG_DOTS_ICELAKE_H
#define NUMKONG_DOTS_ICELAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_ICELAKE_

#include "numkong/dot/icelake.h"    // `nk_dot_state_i8x64_icelake_t`
#include "numkong/cast/haswell.h"   // `nk_load_b128_haswell_`
#include "numkong/cast/skylake.h"   // `nk_load_b512_skylake_`
#include "numkong/dots/serial.h"    // `nk_define_dots_pack_`
#include "numkong/dots/skylake.h"   // `nk_dots_sumsq_u4_skylake_`
#include "numkong/reduce/skylake.h" // `nk_reduce_add_f32x16_skylake_`
#include "numkong/reduce/icelake.h" // `nk_reduce_moments_contiguous_i8_icelake_`

#if defined(__cplusplus)
extern "C" {
#endif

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

#pragma region Norms

NUMKONG_INLINE void nk_dots_moments_i8_icelake_(nk_i8_t const *data, nk_size_t count, nk_size_t stride, nk_i32_t *sum,
                                                nk_u32_t *norm) {
    nk_i64_t row_sum;
    nk_u64_t row_sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i8_icelake_(data, count, &row_sum, &row_sumsq);
    *sum = (nk_i32_t)row_sum, *norm = (nk_u32_t)row_sumsq;
}

NUMKONG_INLINE void nk_dots_moments_u8_icelake_(nk_u8_t const *data, nk_size_t count, nk_size_t stride, nk_u32_t *sum,
                                                nk_u32_t *norm) {
    nk_u64_t row_sum, row_sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u8_icelake_(data, count, &row_sum, &row_sumsq);
    *sum = (nk_u32_t)row_sum, *norm = (nk_u32_t)row_sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i8_icelake_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i32_t sum;
    nk_u32_t norm;
    nk_dots_moments_i8_icelake_(data, count, stride, &sum, &norm);
    return norm;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u8_icelake_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u32_t sum, norm;
    nk_dots_moments_u8_icelake_(data, count, stride, &sum, &norm);
    return norm;
}

#pragma endregion Norms

NUMKONG_INLINE void nk_dot_update_scaled_nvfp4x128_icelake_(nk_dot_state_nvfp4x128_skylake_t *state,
                                                            nk_dot_operand_nvfp4x128_skylake_t a,
                                                            nk_dot_operand_nvfp4x128_skylake_t b) {
    nk_dot_update_nvfp4x128_icelake(state, a, b, 0, 128);
}

/** Two E2M3 blocks: VPDPBUSD gives lane j four products of block j / 8 with B's signs moved onto A,
 *  flushed with the scale products, the 64 the two lifts put in taken back after them. */
NUMKONG_INLINE void nk_dot_update_scaled_e2m3x64_icelake_(nk_dot_state_through_f32_skylake_t_ *state,
                                                          nk_dot_operand_scaled_e2m3x64_skylake_t a,
                                                          nk_dot_operand_scaled_e2m3x64_skylake_t b) {
    __m512i const signed_i8x64 = _mm512_mask_sub_epi8(b.values_i8x64, _mm512_movepi8_mask(a.values_i8x64),
                                                      _mm512_setzero_si512(), b.values_i8x64);
    __m512i const blocks_i32x16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(a.values_i8x64),
                                                      signed_i8x64);
    __m512 const scales_f32x16 = _mm512_mul_ps(_mm512_mul_ps(a.scales_f32x16, b.scales_f32x16),
                                               _mm512_set1_ps(0x1p-6f));
    state->sum_f32x16 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blocks_i32x16), scales_f32x16, state->sum_f32x16);
}

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_I8
nk_define_dots_pack_compensated_(nk_dots_pack_i8_icelake_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b512_vec_t,
                                 nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                                 nk_partial_store_b8x64_skylake_, nk_dots_moments_i8_icelake_, /*simd_width=*/64,
                                 /*dimensions_per_value=*/1)
nk_define_dots_tile_compensated_(nk_dots_tile_i8_icelake_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b512_vec_t,
                                 nk_dot_state_i8x64_icelake_t, nk_b128_vec_t, nk_dot_init_i8x64_icelake,
                                 nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_load_b512_skylake_,
                                 nk_partial_load_b8x64_skylake_, nk_dot_update_i8x64_icelake,
                                 nk_dot_finalize_i8x64_icelake, nk_store_b128_haswell_, nk_partial_load_b32x4_skylake_,
                                 /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_i8_icelake_, nk_dots_tile_i8_icelake_, nk_i8_t, nk_i8_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i8_icelake_, nk_dots_tile_i8_icelake_, nk_dots_moments_i8_icelake_, nk_i8_t,
                          nk_i32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_pack_compensated_(nk_dots_pack_u8_icelake_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b512_vec_t,
                                 nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                                 nk_partial_store_b8x64_skylake_, nk_dots_moments_u8_icelake_, /*simd_width=*/64,
                                 /*dimensions_per_value=*/1)
nk_define_dots_tile_compensated_(nk_dots_tile_u8_icelake_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b512_vec_t,
                                 nk_dot_state_u8x64_icelake_t, nk_b128_vec_t, nk_dot_init_u8x64_icelake,
                                 nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_load_b512_skylake_,
                                 nk_partial_load_b8x64_skylake_, nk_dot_update_u8x64_icelake,
                                 nk_dot_finalize_u8x64_icelake, nk_store_b128_haswell_, nk_partial_load_b32x4_skylake_,
                                 /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_u8_icelake_, nk_dots_tile_u8_icelake_, nk_u8_t, nk_u8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u8_icelake_, nk_dots_tile_u8_icelake_, nk_dots_moments_u8_icelake_, nk_u8_t,
                          nk_u32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_I4
nk_define_dots_pack_compensated_(nk_dots_pack_i4_icelake_, nk_i4x2_t, nk_i4x2_t, nk_i32_t, nk_b512_vec_t,
                                 nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                                 nk_partial_store_b8x64_skylake_, nk_dots_moments_i4_skylake_, /*simd_width=*/64,
                                 /*dimensions_per_value=*/2)
nk_define_dots_tile_compensated_(nk_dots_tile_i4_icelake_, nk_i4x2_t, nk_i4x2_t, nk_i32_t, nk_b512_vec_t,
                                 nk_dot_state_i4x128_icelake_t, nk_b128_vec_t, nk_dot_init_i4x128_icelake,
                                 nk_load_b512_skylake_, nk_partial_load_b4x128_skylake_, nk_load_b512_skylake_,
                                 nk_partial_load_b4x128_skylake_, nk_dot_update_i4x128_icelake,
                                 nk_dot_finalize_i4x128_icelake, nk_store_b128_haswell_, nk_partial_load_b32x4_skylake_,
                                 /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_i4_icelake_, nk_dots_tile_i4_icelake_, nk_i4x2_t, nk_i4x2_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i4_icelake_, nk_dots_tile_i4_icelake_, nk_dots_moments_i4_skylake_,
                          nk_i4x2_t, nk_i32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U4
nk_define_dots_pack_(nk_dots_pack_u4_icelake_, nk_u4_k, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u4_skylake_,
                     /*simd_width=*/64, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_u4_icelake_, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b512_vec_t,
                     nk_dot_state_u4x128_icelake_t, nk_b128_vec_t, nk_dot_init_u4x128_icelake, nk_load_b512_skylake_,
                     nk_partial_load_b4x128_skylake_, nk_load_b512_skylake_, nk_partial_load_b4x128_skylake_,
                     nk_dot_update_u4x128_icelake, nk_dot_finalize_u4x128_icelake, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_u4_icelake_, nk_dots_tile_u4_icelake_, nk_u4x2_t, nk_u4x2_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u4_icelake_, nk_dots_tile_u4_icelake_, nk_dots_sums_none_serial_, nk_u4x2_t,
                          nk_u32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U1
nk_define_dots_pack_(nk_dots_pack_u1_icelake_, nk_u1_k, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sum_u1_skylake_,
                     /*simd_width=*/64, /*dimensions_per_value=*/8)

nk_define_dots_tile_(nk_dots_tile_u1_icelake_, nk_u1x8_t, nk_u1x8_t, nk_u32_t, nk_b512_vec_t,
                     nk_dot_state_u1x512_icelake_t, nk_b128_vec_t, nk_dot_init_u1x512_icelake, nk_load_b512_skylake_,
                     nk_partial_load_b1x512_skylake_, nk_load_b512_skylake_, nk_partial_load_b1x512_skylake_,
                     nk_dot_update_u1x512_icelake, nk_dot_finalize_u1x512_icelake, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/512, /*dimensions_per_value=*/8)
nk_define_dots_packed_(nk_dots_packed_u1_icelake_, nk_dots_tile_u1_icelake_, nk_u1x8_t, nk_u1x8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u1_icelake_, nk_dots_tile_u1_icelake_, nk_dots_sums_none_serial_, nk_u1x8_t,
                          nk_u32_t, /*dimensions_per_value=*/8, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_(nk_dots_pack_e2m3_icelake_, nk_e2m3_k, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m3_skylake_,
                     /*simd_width=*/64, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e2m3_icelake_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_e2m3x64_skylake_t, nk_b128_vec_t, nk_dot_init_e2m3x64_skylake,
                     nk_load_e2m3x64_to_i8x64_icelake_, nk_partial_load_e2m3x64_to_i8x64_icelake_,
                     nk_load_e2m3x64_to_i8x64_icelake_, nk_partial_load_e2m3x64_to_i8x64_icelake_,
                     nk_dot_update_e2m3x64_icelake, nk_dot_finalize_e2m3x64_skylake, nk_store_b128_haswell_,
                     /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e2m3_icelake_, nk_dots_tile_e2m3_icelake_, nk_e2m3_t, nk_e2m3_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m3_icelake_, nk_dots_tile_e2m3_icelake_, nk_dots_sums_none_serial_,
                          nk_e2m3_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_(nk_dots_pack_e2m1_icelake_, nk_e2m1_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_b512_skylake_, nk_partial_load_b8x64_skylake_, nk_store_b512_skylake_,
                     nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_skylake_,
                     /*simd_width=*/64, /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_e2m1_icelake_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b512_vec_t,
                     nk_dot_state_e2m1x128_skylake_t, nk_b128_vec_t, nk_dot_init_e2m1x128_skylake,
                     nk_load_b512_skylake_, nk_partial_load_b4x128_skylake_, nk_load_b512_skylake_,
                     nk_partial_load_b4x128_skylake_, nk_dot_update_e2m1x128_icelake, nk_dot_finalize_e2m1x128_skylake,
                     nk_store_b128_haswell_, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_e2m1_icelake_, nk_dots_tile_e2m1_icelake_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m1_icelake_, nk_dots_tile_e2m1_icelake_, nk_dots_sums_none_serial_,
                          nk_e2m1x2_t, nk_f32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_icelake_, nk_nvfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_haswell_, nk_partial_load_e2m1x64_to_i8x64_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_i8x64_haswell_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e2m1_skylake_, /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_icelake_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                  nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_nvfp4x128_skylake_,
                                  nk_load_scaled_nvfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_icelake_,
                                  nk_dot_reduce_scaled_nvfp4x128_skylake_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_icelake_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                   nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_nvfp4x128_skylake_,
                                   nk_load_scaled_nvfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_icelake_,
                                   nk_dot_reduce_scaled_nvfp4x128_skylake_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_icelake_, nk_dots_pack_nvfp4_icelake_,
                                    nk_dots_tile_nvfp4_icelake_, nk_dots_sumsq_nvfp4_icelake_,
                                    nk_dots_recompute_nvfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_icelake_, nk_dots_pack_nvfp4_icelake_,
                                       nk_dots_tile_nvfp4_icelake_, nk_dots_sumsq_nvfp4_icelake_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_icelake_, nk_mxfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m1x64_to_i8x64_haswell_, nk_partial_load_e2m1x64_to_i8x64_haswell_,
                     nk_store_b512_haswell_, nk_partial_store_i8x64_haswell_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m1_skylake_, /*simd_width=*/32,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_icelake_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                  nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_mxfp4x128_skylake_,
                                  nk_load_scaled_mxfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_icelake_,
                                  nk_dot_reduce_scaled_mxfp4x128_skylake_, /*depth_simd_dimensions=*/128,
                                  /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_icelake_, nk_u16_t, nk_dot_operand_nvfp4x128_skylake_t,
                                   nk_dot_state_nvfp4x128_skylake_t, nk_dot_init_scaled_mxfp4x128_skylake_,
                                   nk_load_scaled_mxfp4x128_skylake_, nk_dot_update_scaled_nvfp4x128_icelake_,
                                   nk_dot_reduce_scaled_mxfp4x128_skylake_, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_icelake_, nk_dots_pack_mxfp4_icelake_,
                                    nk_dots_tile_mxfp4_icelake_, nk_dots_sumsq_mxfp4_icelake_,
                                    nk_dots_recompute_mxfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_icelake_, nk_dots_pack_mxfp4_icelake_,
                                       nk_dots_tile_mxfp4_icelake_, nk_dots_sumsq_mxfp4_icelake_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_icelake_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b512_vec_t,
                     nk_load_e2m3x64_to_i8x64_skylake_, nk_partial_load_e2m3x64_to_i8x64_skylake_,
                     nk_store_b512_skylake_, nk_partial_store_b8x64_skylake_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m3_skylake_, /*simd_width=*/64,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_icelake_, nk_i8_t, nk_dot_operand_scaled_e2m3x64_skylake_t,
                                  nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                  nk_load_scaled_mxfp6e2m3x64_skylake_, nk_dot_update_scaled_e2m3x64_icelake_,
                                  nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/64, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_icelake_, nk_i8_t, nk_dot_operand_scaled_e2m3x64_skylake_t,
                                   nk_dot_state_through_f32_skylake_t_, nk_dot_init_scaled_f32_skylake_,
                                   nk_load_scaled_mxfp6e2m3x64_skylake_, nk_dot_update_scaled_e2m3x64_icelake_,
                                   nk_dot_reduce_scaled_f32_skylake_, /*depth_simd_dimensions=*/64)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_icelake_, nk_dots_pack_mxfp6e2m3_icelake_,
                                    nk_dots_tile_mxfp6e2m3_icelake_, nk_dots_sumsq_mxfp6e2m3_icelake_,
                                    nk_dots_recompute_mxfp6e2m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_dot_f32x4_from_relative_skylake_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_icelake_, nk_dots_pack_mxfp6e2m3_icelake_,
                                       nk_dots_tile_mxfp6e2m3_icelake_, nk_dots_sumsq_mxfp6e2m3_icelake_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_dot_f32x4_from_relative_skylake_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_ICELAKE
#if NUMKONG_FAMILY_DOTS

#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=64 — compensated (B sums precomputed in pack) */
nk_define_dots_pack_entries_(i8, icelake, nk_i8_t, nk_u32_t, nk_dots_pack_i8_icelake_, /*depth_simd_dimensions=*/64,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/4)
nk_define_dots_entries_(dots, i8, icelake, nk_i32_t, nk_dots_packed_i8_icelake_, nk_dots_symmetric_i8_icelake_)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=64 — compensated (operand swap, B sums precomputed) */
nk_define_dots_pack_entries_(u8, icelake, nk_u8_t, nk_u32_t, nk_dots_pack_u8_icelake_, /*depth_simd_dimensions=*/64,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/4)
nk_define_dots_entries_(dots, u8, icelake, nk_u32_t, nk_dots_packed_u8_icelake_, nk_dots_symmetric_u8_icelake_)
#endif

#if NUMKONG_DTYPE_I4
/* I4 GEMM: depth_simd_dimensions=128, compensated (B sums precomputed in pack) */
nk_define_dots_pack_entries_(i4, icelake, nk_i4x2_t, nk_u32_t, nk_dots_pack_i4_icelake_, /*depth_simd_dimensions=*/128,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/4)
nk_define_dots_entries_(dots, i4, icelake, nk_i32_t, nk_dots_packed_i4_icelake_, nk_dots_symmetric_i4_icelake_)
#endif

#if NUMKONG_DTYPE_U4
/* U4 GEMM: depth_simd_dimensions=128 (128 nibbles = 64 bytes = full cache line) */
nk_define_dots_pack_entries_(u4, icelake, nk_u4x2_t, nk_u32_t, nk_dots_pack_u4_icelake_, /*depth_simd_dimensions=*/128,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)

nk_define_dots_entries_(dots, u4, icelake, nk_u32_t, nk_dots_packed_u4_icelake_, nk_dots_symmetric_u4_icelake_)
#endif

#if NUMKONG_DTYPE_U1
/* U1 GEMM: depth_simd_dimensions=512 (512 bits = 64 bytes = full cache line) */
nk_define_dots_pack_entries_(u1, icelake, nk_u1x8_t, nk_u32_t, nk_dots_pack_u1_icelake_, /*depth_simd_dimensions=*/512,
                             /*dimensions_per_value=*/8, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u1, icelake, nk_u32_t, nk_dots_packed_u1_icelake_, nk_dots_symmetric_u1_icelake_)
#endif

#if NUMKONG_DTYPE_E2M3
/*  E2M3 GEMM via the integer LUT path: depth_simd_dimensions = 64, as 64 e2m3s span the 64 bytes of
 *  an AVX-512 register. */
nk_define_dots_pack_entries_(e2m3, icelake, nk_e2m3_t, nk_f32_t, nk_dots_pack_e2m3_icelake_,
                             /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m3, icelake, nk_f32_t, nk_dots_packed_e2m3_icelake_, nk_dots_symmetric_e2m3_icelake_)
#endif

#if NUMKONG_DTYPE_E2M1
/*  E2M1 GEMM via the integer LUT path: depth_simd_dimensions = 128, as 128 nibbles span the 64
 *  bytes of an AVX-512 register. */
nk_define_dots_pack_entries_(e2m1, icelake, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_e2m1_icelake_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m1, icelake, nk_f32_t, nk_dots_packed_e2m1_icelake_, nk_dots_symmetric_e2m1_icelake_)
#endif

/*  NVFP4 GEMM on the streaming kit over Haswell's packs, two rows per register tile */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_entries_(nvfp4, icelake, nk_u16_t, nk_f32_t, nk_dots_pack_nvfp4_icelake_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, nvfp4, icelake, nk_f32_t, nk_dots_packed_nvfp4_icelake_, nk_dots_symmetric_nvfp4_icelake_)
#endif

/*  MX GEMMs: one rebased scale byte per block, staged per call, block partials exact in integers,
 *  one flush per block */
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_(mxfp4, icelake, nk_u16_t, nk_f32_t, nk_dots_pack_mxfp4_icelake_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp4, icelake, nk_f32_t, nk_dots_packed_mxfp4_icelake_, nk_dots_symmetric_mxfp4_icelake_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, icelake, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_icelake_,
                             /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, icelake, nk_f32_t, nk_dots_packed_mxfp6e2m3_icelake_,
                        nk_dots_symmetric_mxfp6e2m3_icelake_)
#endif
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_ICELAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_ICELAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_DOTS_ICELAKE_H
