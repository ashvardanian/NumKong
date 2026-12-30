/**
 *  @file include/numkong/spatial/rvvbf16.h
 *  @author Ash Vardanian
 *  @date January 5, 2026
 *  @brief SIMD-accelerated spatial similarity measures for RISC-V BF16.
 *
 *  @sa c/numkong/spatial.h
 *
 *  Zvfbfwma adds @c vfwmaccbf16, a widening fused multiply-accumulate of bf16 × bf16 into f32,
 *  which angular distances accumulate through. L2 distances widen with @c vfwcvtbf16 and square F32
 *  differences instead, as a² + b² − 2 × a × b cancels for close vectors.
 *
 *  Requires RVV 1.0 with Zvfbfwma, from GCC 14 or Clang 18.
 */
#ifndef NUMKONG_SPATIAL_RVVBF16_H
#define NUMKONG_SPATIAL_RVVBF16_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVVBF16_

#include "numkong/types.h"       // `nk_f32_t`
#include "numkong/spatial/rvv.h" // `nk_rsqrt_f32_rvv_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v,+zvfbfwma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v,+zvfbfwma")
#endif

NUMKONG_INLINE void nk_squared_distance_bf16_rvvbf16_(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                                      nk_size_t count_scalars, nk_f32_t *result) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t sum_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(count_scalars);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((unsigned short const *)a_scalars, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((unsigned short const *)b_scalars, vector_length);
        vbfloat16m1_t a_bf16m1 = __riscv_vreinterpret_v_u16m1_bf16m1(a_u16m1);
        vbfloat16m1_t b_bf16m1 = __riscv_vreinterpret_v_u16m1_bf16m1(b_u16m1);
        vfloat32m2_t a_f32m2 = __riscv_vfwcvtbf16_f_f_v_f32m2(a_bf16m1, vector_length);
        vfloat32m2_t b_f32m2 = __riscv_vfwcvtbf16_f_f_v_f32m2(b_bf16m1, vector_length);
        vfloat32m2_t diff_f32m2 = __riscv_vfsub_vv_f32m2(a_f32m2, b_f32m2, vector_length);
        sum_f32m2 = __riscv_vfmacc_vv_f32m2_tu(sum_f32m2, diff_f32m2, diff_f32m2, vector_length);
    }
    vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    *result = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sum_f32m2, zero_f32m1, max_vector_length));
}

#if NUMKONG_TARGET_RVVBF16
#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_sqeuclidean_bf16_rvvbf16(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                                    nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_bf16_rvvbf16_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_bf16_rvvbf16(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                                  nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t distance_sq;
    nk_squared_distance_bf16_rvvbf16_(a_scalars, b_scalars, count_scalars, &distance_sq);
    *result = nk_euclidean_recompute_bf16_serial_(
        a_scalars, b_scalars, count_scalars,
        __riscv_vfmv_f_s_f32m1_f32(__riscv_vfsqrt_v_f32m1(__riscv_vfmv_s_f_f32m1(distance_sq, 1), 1)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_bf16_rvvbf16(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                                nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_bf16_t const *const a_row = a_scalars, *const b_row = b_scalars;
    nk_size_t const depth = count_scalars;
    // Per-lane accumulators — deferred horizontal reduction
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t dot_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
    vfloat32m2_t a_sq_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
    vfloat32m2_t b_sq_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);

    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(count_scalars);
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((unsigned short const *)a_scalars, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((unsigned short const *)b_scalars, vector_length);
        vbfloat16m1_t a_bf16m1 = __riscv_vreinterpret_v_u16m1_bf16m1(a_u16m1);
        vbfloat16m1_t b_bf16m1 = __riscv_vreinterpret_v_u16m1_bf16m1(b_u16m1);

        // dot += a × b
        dot_f32m2 = __riscv_vfwmaccbf16_vv_f32m2_tu(dot_f32m2, a_bf16m1, b_bf16m1, vector_length);
        // a_sq += a × a
        a_sq_f32m2 = __riscv_vfwmaccbf16_vv_f32m2_tu(a_sq_f32m2, a_bf16m1, a_bf16m1, vector_length);
        // b_sq += b × b
        b_sq_f32m2 = __riscv_vfwmaccbf16_vv_f32m2_tu(b_sq_f32m2, b_bf16m1, b_bf16m1, vector_length);
    }

    // Single horizontal reduction after the loop
    vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    nk_f32_t dot = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m2_f32m1(dot_f32m2, zero_f32m1, max_vector_length));
    nk_f32_t a_sq = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m2_f32m1(a_sq_f32m2, zero_f32m1, max_vector_length));
    nk_f32_t b_sq = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m2_f32m1(b_sq_f32m2, zero_f32m1, max_vector_length));

    // Normalize: 1 − dot / sqrt(‖a‖² × ‖b‖²)
    nk_f32_t distance;
    if (a_sq == 0.0f && b_sq == 0.0f) { distance = 0.0f; }
    else if (dot == 0.0f) { distance = 1.0f; }
    else {
        nk_f32_t unclipped = 1.0f - dot * nk_rsqrt_f32_rvv_(a_sq) * nk_rsqrt_f32_rvv_(b_sq);
        distance = unclipped < 0.0f ? 0.0f : unclipped;
    }
    *result = nk_angular_recompute_bf16_serial_(a_row, b_row, depth, a_sq, b_sq, distance);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

#endif // NUMKONG_TARGET_RVVBF16

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVVBF16_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_SPATIAL_RVVBF16_H
