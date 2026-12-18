/**
 *  @file include/numkong/spatial/neonfhm.h
 *  @author Ash Vardanian
 *  @date December 10, 2026
 *  @brief SIMD-accelerated spatial similarity measures for NEON FHM.
 *
 *  @sa c/numkong/spatial.h
 *
 *  MXFP8 distances through FMLAL: F16 pairs multiply exactly into F32 lanes, one wide sum per lane.
 */
#ifndef NUMKONG_SPATIAL_NEONFHM_H
#define NUMKONG_SPATIAL_NEONFHM_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONFHM_

#include "numkong/types.h"        // `nk_size_t`
#include "numkong/dot/neonfhm.h"  // `nk_dot_ue8m0_f16x128_update_neonfhm`
#include "numkong/spatial/neon.h" // `nk_angular_from_wide_f32_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_NEONFHM // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16+fp16fml"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16+fp16fml")
#endif

/** @copydoc nk_mxfp6e3m2_squared_differences_neon_ */
NUMKONG_INLINE void nk_mxfp8e4m3_squared_differences_neonfhm_(nk_mxfp8e4m3_cref_t const *a,
                                                              nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                                              nk_dot_ue8m0_state_neon_t *state) {
    nk_dot_ue8m0_f16x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f16x128_differences_update_neonfhm(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp6e3m2_squared_differences_neon_ */
NUMKONG_INLINE void nk_mxfp8e5m2_squared_differences_neonfhm_(nk_mxfp8e5m2_cref_t const *a,
                                                              nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                                              nk_dot_ue8m0_state_neon_t *state) {
    nk_dot_ue8m0_f16x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f16x128_differences_update_neonfhm(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_angular_mxfp8e4m3_neonfhm(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_neon_t dot_state, a_state, b_state;
    nk_dot_ue8m0_f16x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&dot_state), nk_dot_ue8m0_init_neon(&a_state), nk_dot_ue8m0_init_neon(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f16x128_update_neonfhm(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f16x128_update_neonfhm(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f16x128_update_neonfhm(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_neon_(&dot_state, &a_state, &b_state, n, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp8e4m3_neonfhm(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                       nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_mxfp8e4m3_squared_differences_neonfhm_(a, b, n, &state);
    *result = nk_euclidean_from_wide_differences_neon_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp8e4m3_neonfhm(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_mxfp8e4m3_squared_differences_neonfhm_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_differences_neon_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp8e5m2_neonfhm(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_neon_t dot_state, a_state, b_state;
    nk_dot_ue8m0_f16x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&dot_state), nk_dot_ue8m0_init_neon(&a_state), nk_dot_ue8m0_init_neon(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_ue8m0_f16x128_update_neonfhm(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f16x128_update_neonfhm(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f16x128_update_neonfhm(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_neon_(&dot_state, &a_state, &b_state, n, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp8e5m2_neonfhm(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                       nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_mxfp8e5m2_squared_differences_neonfhm_(a, b, n, &state);
    *result = nk_euclidean_from_wide_differences_neon_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp8e5m2_neonfhm(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_mxfp8e5m2_squared_differences_neonfhm_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_differences_neon_(&state, n);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONFHM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONFHM_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIAL_NEONFHM_H
