/**
 *  @file include/numkong/dots/genoa.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SIMD-accelerated Batched Dot Products for Genoa.
 *
 *  @sa c/numkong/dots.h
 */
#ifndef NUMKONG_DOTS_GENOA_H
#define NUMKONG_DOTS_GENOA_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_GENOA_

#include "numkong/dot/genoa.h"      // `nk_dot_through_bf16_state_genoa_t_`, `nk_dot_through_bf16_init_genoa_`
#include "numkong/dots/serial.h"    // `nk_define_cross_pack_size_`
#include "numkong/dots/haswell.h"   // `nk_dots_pack_transposed_b16_haswell_`
#include "numkong/cast/icelake.h"   // `nk_load_e4m3x32_to_bf16x32_icelake_`
#include "numkong/dot/skylake.h"    // `nk_dot_through_f32_finalize_skylake_`
#include "numkong/reduce/skylake.h" // `nk_reduce_add_f32x16_skylake_`
#include "numkong/reduce/genoa.h"   // `nk_reduce_moments_contiguous_bf16_genoa_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512bf16", "f16c", "fma", "bmi", "bmi2")
#endif

#pragma region Norms

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_bf16_genoa_(nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_bf16_genoa_(data, count, &sum, &sumsq);
    nk_reduce_moments_rescan_bf16_serial_(data, count, sizeof(nk_bf16_t), &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e4m3_genoa_(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e4m3_genoa_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e5m2_genoa_(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e5m2_genoa_(data, count, &sum, &sumsq);
    return sumsq;
}

#pragma endregion Norms

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_BF16
nk_define_cross_pack_rows_(dots, bf16, genoa, bf16, bf16, nk_b512_vec_t, nk_load_b512_skylake_,
                           nk_partial_load_b16x32_skylake_, nk_store_b512_skylake_, nk_partial_store_b16x32_skylake_,
                           /*simd_width=*/32, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, bf16, genoa, bf16, bf16, f32, nk_b512_vec_t, nk_dot_through_bf16_state_genoa_t_,
                             nk_b128_vec_t, nk_dot_through_bf16_init_genoa_, nk_load_b512_skylake_,
                             nk_partial_load_b16x32_skylake_, nk_load_b512_skylake_, nk_partial_load_b16x32_skylake_,
                             nk_dot_through_bf16_update_genoa_, nk_dot_through_bf16_finalize_genoa_,
                             nk_store_b128_haswell_, nk_partial_store_b32x4_skylake_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_rows_(dots, e4m3, genoa, e4m3, bf16, nk_b512_vec_t, nk_load_e4m3x32_to_bf16x32_icelake_,
                           nk_partial_load_e4m3x32_to_bf16x32_icelake_, nk_store_b512_skylake_,
                           nk_partial_store_b16x32_skylake_, /*simd_width=*/32, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e4m3, genoa, e4m3, bf16, f32, nk_b512_vec_t, nk_dot_through_bf16_state_genoa_t_,
                             nk_b128_vec_t, nk_dot_through_bf16_init_genoa_, nk_load_e4m3x32_to_bf16x32_icelake_,
                             nk_partial_load_e4m3x32_to_bf16x32_icelake_, nk_load_b512_skylake_,
                             nk_partial_load_b16x32_skylake_, nk_dot_through_bf16_update_genoa_,
                             nk_dot_through_bf16_finalize_genoa_, nk_store_b128_haswell_,
                             nk_partial_store_b32x4_skylake_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_rows_(dots, e5m2, genoa, e5m2, bf16, nk_b512_vec_t, nk_load_e5m2x32_to_bf16x32_icelake_,
                           nk_partial_load_e5m2x32_to_bf16x32_icelake_, nk_store_b512_skylake_,
                           nk_partial_store_b16x32_skylake_, /*simd_width=*/32, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e5m2, genoa, e5m2, bf16, f32, nk_b512_vec_t, nk_dot_through_bf16_state_genoa_t_,
                             nk_b128_vec_t, nk_dot_through_bf16_init_genoa_, nk_load_e5m2x32_to_bf16x32_icelake_,
                             nk_partial_load_e5m2x32_to_bf16x32_icelake_, nk_load_b512_skylake_,
                             nk_partial_load_b16x32_skylake_, nk_dot_through_bf16_update_genoa_,
                             nk_dot_through_bf16_finalize_genoa_, nk_store_b128_haswell_,
                             nk_partial_store_b32x4_skylake_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif
#endif // NUMKONG_FAMILY_DOTS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_GENOA
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_BF16
/* BF16 GEMM: depth_simd_dimensions=32 (32 bf16s = 64 bytes = 1 cache line) */
nk_define_cross_pack_size_(dots, bf16, genoa, bf16, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, bf16, genoa)
nk_define_cross_pack_(dots, bf16, genoa, bf16, bf16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_bf16_genoa_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, bf16, genoa, bf16, f32, nk_b512_vec_t, nk_dot_through_bf16_state_genoa_t_,
                           nk_b128_vec_t, nk_dot_through_bf16_init_genoa_, nk_load_b512_skylake_,
                           nk_partial_load_b16x32_skylake_, nk_dot_through_bf16_update_genoa_,
                           nk_dot_through_bf16_finalize_genoa_, nk_store_b128_haswell_, nk_partial_store_b32x4_skylake_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, bf16, genoa, bf16, f32, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E4M3
/* E4M3 GEMM: depth_simd_dimensions=32 (32 e4m3s = 32 bytes = half cache line), F32 accumulator */
nk_define_cross_pack_size_(dots, e4m3, genoa, e4m3, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e4m3, genoa)
nk_define_cross_pack_(dots, e4m3, genoa, e4m3, bf16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e4m3_genoa_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e4m3, genoa, e4m3, f32, nk_b512_vec_t, nk_dot_through_bf16_state_genoa_t_,
                           nk_b128_vec_t, nk_dot_through_bf16_init_genoa_, nk_load_e4m3x32_to_bf16x32_icelake_,
                           nk_partial_load_e4m3x32_to_bf16x32_icelake_, nk_dot_through_bf16_update_genoa_,
                           nk_dot_through_bf16_finalize_genoa_, nk_store_b128_haswell_, nk_partial_store_b32x4_skylake_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e4m3, genoa, e4m3, f32, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E5M2
/* E5M2 GEMM: depth_simd_dimensions=32 (32 e5m2s = 32 bytes = half cache line), F32 accumulator */
nk_define_cross_pack_size_(dots, e5m2, genoa, e5m2, bf16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e5m2, genoa)
nk_define_cross_pack_(dots, e5m2, genoa, e5m2, bf16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e5m2_genoa_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e5m2, genoa, e5m2, f32, nk_b512_vec_t, nk_dot_through_bf16_state_genoa_t_,
                           nk_b128_vec_t, nk_dot_through_bf16_init_genoa_, nk_load_e5m2x32_to_bf16x32_icelake_,
                           nk_partial_load_e5m2x32_to_bf16x32_icelake_, nk_dot_through_bf16_update_genoa_,
                           nk_dot_through_bf16_finalize_genoa_, nk_store_b128_haswell_, nk_partial_store_b32x4_skylake_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e5m2, genoa, e5m2, f32, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1)
#endif

NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_genoa(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                           nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                           nk_size_t columns_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const values_stride = nk_cross_pack_layout_serial_(b_packed, nk_cap_genoa_k, columns, depth,
                                                                 /*depth_simd_dimensions=*/32, sizeof(nk_bf16_t),
                                                                 columns_begin);
    nk_bf16_t *packed = (nk_bf16_t *)nk_advance_bytes_(b_packed, sizeof(nk_cross_packed_buffer_header_t));
    nk_f32_t *norms = (nk_f32_t *)(packed + columns * values_stride);
    nk_dots_pack_transposed_b16_haswell_(b, depth, b_stride, columns_begin, columns_end, (nk_u16_t *)packed,
                                         values_stride);
    for (nk_size_t column = columns_begin; column < columns_end; column++)
        norms[column] = nk_dots_reduce_sumsq_bf16_genoa_(packed + column * values_stride, depth, sizeof(nk_bf16_t));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_GENOA

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_GENOA_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_DOTS_GENOA_H
