/**
 *  @file include/numkong/spatial/serial.h
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief SWAR-accelerated spatial similarity measures for SIMD-free CPUs.
 *
 *  @sa c/numkong/spatial.h
 */
#ifndef NUMKONG_SPATIAL_SERIAL_H
#define NUMKONG_SPATIAL_SERIAL_H

#include "numkong/types.h"
#include "numkong/scalar/serial.h" // `nk_rsqrt_f32_serial_`
#include "numkong/cast/serial.h"
#include "numkong/dot/serial.h" // `nk_dot_f64x2_state_serial_t`

#if defined(__cplusplus)
extern "C" {
#endif

/** Generates @c nk_sqeuclidean_<input_type>_, a squared distance with simple accumulation. */
#define nk_define_sqeuclidean_(input_type, accumulator_type, output_type, load_and_convert)                      \
    NUMKONG_INLINE void nk_sqeuclidean_##input_type##_serial_(                                                   \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_size_t n, nk_##output_type##_t *result) { \
        nk_##accumulator_type##_t sum = 0, a_value, b_value;                                                     \
        for (nk_size_t i = 0; i != n; ++i) {                                                                     \
            load_and_convert(a + i, &a_value);                                                                   \
            load_and_convert(b + i, &b_value);                                                                   \
            nk_##accumulator_type##_t diff = a_value - b_value;                                                  \
            sum += diff * diff;                                                                                  \
        }                                                                                                        \
        *result = (nk_##output_type##_t)sum;                                                                     \
    }

/** Generates @c nk_sqeuclidean_<input_type>_serial, the public kernel over its helper. */
#define nk_define_sqeuclidean_serial_(input_type, output_type)                                                       \
    NUMKONG_API nk_status_t nk_sqeuclidean_##input_type##_serial(nk_##input_type##_t const *a,                       \
                                                                 nk_##input_type##_t const *b, nk_size_t n,          \
                                                                 nk_##output_type##_t *result, nk_stream_t stream) { \
        nk_assert_(stream == NUMKONG_NULL);                                                                          \
        nk_sqeuclidean_##input_type##_serial_(a, b, n, result);                                                      \
        return nk_success_k;                                                                                         \
    }

#define nk_define_euclidean_(input_type, accumulator_type, l2sq_output_type, output_type, load_and_convert,        \
                             compute_sqrt)                                                                         \
    NUMKONG_API nk_status_t nk_euclidean_##input_type##_serial(nk_##input_type##_t const *a,                       \
                                                               nk_##input_type##_t const *b, nk_size_t n,          \
                                                               nk_##output_type##_t *result, nk_stream_t stream) { \
        nk_assert_(stream == NUMKONG_NULL);                                                                        \
        nk_##l2sq_output_type##_t distance_sq;                                                                     \
        nk_sqeuclidean_##input_type##_serial_(a, b, n, &distance_sq);                                              \
        *result = compute_sqrt((nk_##output_type##_t)distance_sq);                                                 \
        return nk_success_k;                                                                                       \
    }

/** Generates @c nk_angular_<input_type>_serial, an angular distance with simple accumulation. */
#define nk_define_angular_(input_type, accumulator_type, output_type, load_and_convert, compute_rsqrt)           \
    NUMKONG_API nk_status_t nk_angular_##input_type##_serial(nk_##input_type##_t const *a,                       \
                                                             nk_##input_type##_t const *b, nk_size_t n,          \
                                                             nk_##output_type##_t *result, nk_stream_t stream) { \
        nk_assert_(stream == NUMKONG_NULL);                                                                      \
        nk_##accumulator_type##_t dot_product = 0, a_norm_sq = 0, b_norm_sq = 0, a_value, b_value;               \
        for (nk_size_t i = 0; i != n; ++i) {                                                                     \
            load_and_convert(a + i, &a_value);                                                                   \
            load_and_convert(b + i, &b_value);                                                                   \
            dot_product += a_value * b_value;                                                                    \
            a_norm_sq += a_value * a_value;                                                                      \
            b_norm_sq += b_value * b_value;                                                                      \
        }                                                                                                        \
        if (a_norm_sq == 0 && b_norm_sq == 0) { *result = 0; }                                                   \
        else if (dot_product == 0) { *result = 1; }                                                              \
        else {                                                                                                   \
            nk_##output_type##_t unclipped_distance = (nk_##output_type##_t)(                                    \
                1 - (nk_##output_type##_t)dot_product * compute_rsqrt((nk_##output_type##_t)a_norm_sq) *         \
                        compute_rsqrt((nk_##output_type##_t)b_norm_sq));                                         \
            *result = unclipped_distance < 0 ? 0 : unclipped_distance;                                           \
        }                                                                                                        \
        return nk_success_k;                                                                                     \
    }

/*  GCC inlines a helper only into callers whose targets include its own, so serial code builds at
 *  the Armv8-A floor. */
#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

nk_define_sqeuclidean_(f32, f64, f64, nk_assign_from_to_)      // nk_sqeuclidean_f32_serial_
nk_define_sqeuclidean_(f16, f32, f32, nk_f16_to_f32_serial_)   // nk_sqeuclidean_f16_serial_
nk_define_sqeuclidean_(bf16, f32, f32, nk_bf16_to_f32_serial_) // nk_sqeuclidean_bf16_serial_
nk_define_sqeuclidean_(e4m3, f32, f32, nk_e4m3_to_f32_serial_) // nk_sqeuclidean_e4m3_serial_
nk_define_sqeuclidean_(e5m2, f32, f32, nk_e5m2_to_f32_serial_) // nk_sqeuclidean_e5m2_serial_
nk_define_sqeuclidean_(e2m3, f32, f32, nk_e2m3_to_f32_serial_) // nk_sqeuclidean_e2m3_serial_
nk_define_sqeuclidean_(e3m2, f32, f32, nk_e3m2_to_f32_serial_) // nk_sqeuclidean_e3m2_serial_
nk_define_sqeuclidean_(i8, i32, u32, nk_assign_from_to_)       // nk_sqeuclidean_i8_serial_
nk_define_sqeuclidean_(u8, u32, u32, nk_assign_from_to_)       // nk_sqeuclidean_u8_serial_

#undef nk_define_sqeuclidean_

/** Squared Euclidean distance between @p n F64 values, summed in Dot2. */
NUMKONG_INLINE void nk_sqeuclidean_f64_serial_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result) {
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f64_t difference = a[i] - b[i];
        nk_dot2_f64_serial_(&sum, &compensation, difference, difference);
    }
    *result = nk_f64_compensated_sum_(sum, compensation);
}

/** Euclidean distance between @p n F64 values, each difference divided by the largest one's power
 *  of two before squaring, so the largest square stays in range, and IEEE NaN or +Inf when a
 *  difference is not finite. */
NUMKONG_OUTLINED nk_f64_t nk_euclidean_rescaled_f64_serial_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n) {
    nk_f64_t largest = 0;
    int infinite = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f64_t const magnitude = nk_f64_abs_(a[i] - b[i]);
        if (magnitude != magnitude) return magnitude;
        // A difference of finite values past the range bounds the distance past it too
        if (magnitude == NUMKONG_F64_INF) infinite = 1;
        else largest = magnitude > largest ? magnitude : largest;
    }
    if (infinite) return NUMKONG_F64_INF;
    if (largest == 0) return 0;
    nk_fui64_t unit;
    unit.f = largest, unit.u &= 0x7FF0000000000000ull;
    // Clamped to normal powers of two, so the inverse stays normal under flush-to-zero too
    unit.u = unit.u == 0 ? 0x0010000000000000ull : unit.u == 0x7FE0000000000000ull ? 0x7FD0000000000000ull : unit.u;
    nk_f64_t const inverse = 1 / unit.f;
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        // Fast2Sum, larger operand first, recovers the residual a rounded difference drops
        nk_f64_t const difference = a[i] - b[i];
        nk_f64_t const residual = nk_f64_abs_(a[i]) >= nk_f64_abs_(b[i]) ? (a[i] - difference) - b[i]
                                                                         : a[i] - (difference + b[i]);
        nk_f64_t const rescaled = difference * inverse, rescaled_residual = residual * inverse;
        nk_dot2_f64_serial_(&sum, &compensation, rescaled, rescaled);
        nk_dot2_f64_serial_(&sum, &compensation, 2 * rescaled, rescaled_residual);
        nk_dot2_f64_serial_(&sum, &compensation, rescaled_residual, rescaled_residual);
        // Fast2Sum folds the compensation back, so its own rounding grows with n rather than n²
        nk_f64_t const renormalized = sum + compensation;
        compensation -= renormalized - sum, sum = renormalized;
    }
    nk_f64_t const distance = nk_sqrt_f64_serial_(sum) * unit.f;
    if (distance < 0x1p1023) return distance;
    // The sum strays at most 16n × 2^-106 of itself, so only an excess past twice that overflows
    nk_f64_t const grow = 0x1p1023 / unit.f, factor = grow * grow;
    nk_f64_t const excess = (sum - 0x1.fffffffffffffp1 * factor) + compensation;
    if (excess >= 0x1p-106 * factor + (nk_f64_t)n * 0x1p-101 * sum) return NUMKONG_F64_INF;
    return distance < NUMKONG_F64_INF ? distance : 0x1.fffffffffffffp1023;
}

/** Euclidean distance @p distance between @p n F64 values, recomputed when its squares left the
 *  range: overflowed, or fell into subnormals or to zero. */
NUMKONG_INLINE nk_f64_t nk_euclidean_rescan_f64_serial_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                        nk_f64_t distance) {
    return distance >= 0x1p-484 && distance < NUMKONG_F64_INF ? distance : nk_euclidean_rescaled_f64_serial_(a, b, n);
}

/** BF16 values in pairs, as packs lay out a column: value k at
 *  first + (k / 2) · pair_stride + (k % 2) · value_stride bytes. */
typedef struct nk_bf16_strided_t {
    nk_byte_t const *first;
    nk_size_t pair_stride, value_stride;
} nk_bf16_strided_t;

/** Value @p index of @p values as an F32. */
NUMKONG_INLINE nk_f32_t nk_bf16_strided_load_f32_serial_(nk_bf16_strided_t values, nk_size_t index) {
    nk_bf16_t value;
    nk_f32_t result;
    nk_copy_bytes_(&value, values.first + index / 2 * values.pair_stride + index % 2 * values.value_stride,
                   sizeof(value));
    nk_bf16_to_f32_serial_(&value, &result);
    return result;
}

/** Euclidean distance between @p n BF16 values in F32, each difference divided by the largest one's
 *  power of two before squaring, so the largest square stays in range, and IEEE NaN or +Inf when a
 *  difference is not finite. */
NUMKONG_OUTLINED nk_f32_t nk_euclidean_rescaled_bf16_serial_(nk_bf16_t const *a, nk_bf16_strided_t b, nk_size_t n) {
    nk_bf16_strided_t const a_values = {(nk_byte_t const *)a, 2 * sizeof(nk_bf16_t), sizeof(nk_bf16_t)};
    nk_f32_t largest = 0, a_value, b_value;
    int infinite = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        a_value = nk_bf16_strided_load_f32_serial_(a_values, i), b_value = nk_bf16_strided_load_f32_serial_(b, i);
        nk_f32_t const magnitude = nk_f32_abs_(a_value - b_value);
        if (magnitude != magnitude) return magnitude;
        // A difference of finite values past the range bounds the distance past it too
        if (magnitude == NUMKONG_F32_INF) infinite = 1;
        else largest = magnitude > largest ? magnitude : largest;
    }
    if (infinite) return NUMKONG_F32_INF;
    if (largest == 0) return 0;
    nk_fui32_t unit;
    unit.f = largest, unit.u &= 0x7F800000u;
    // Clamped to normal powers of two, so the inverse stays normal under flush-to-zero too
    unit.u = unit.u == 0 ? 0x00800000u : unit.u == 0x7F000000u ? 0x7E800000u : unit.u;
    nk_f32_t const inverse = 1 / unit.f;
    nk_f32_t sum = 0, compensation = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        a_value = nk_bf16_strided_load_f32_serial_(a_values, i), b_value = nk_bf16_strided_load_f32_serial_(b, i);
        // Fast2Sum, larger operand first, recovers the residual a rounded difference drops
        nk_f32_t const difference = a_value - b_value;
        nk_f32_t const residual = nk_f32_abs_(a_value) >= nk_f32_abs_(b_value) ? (a_value - difference) - b_value
                                                                               : a_value - (difference + b_value);
        nk_f32_t const rescaled = difference * inverse, rescaled_residual = residual * inverse;
        nk_f32_t const multiplicands[3] = {rescaled, 2 * rescaled, rescaled_residual};
        nk_f32_t const multipliers[3] = {rescaled, rescaled_residual, rescaled_residual};
        for (nk_size_t term = 0; term != 3; ++term) {
            nk_f32_t const product = multiplicands[term] * multipliers[term];
            nk_f32_t const product_error = nk_fma_f32_serial_(multiplicands[term], multipliers[term], -product);
            nk_f32_t const running_sum = sum + product, recovered_product = running_sum - sum;
            compensation += (sum - (running_sum - recovered_product)) + (product - recovered_product) + product_error;
            sum = running_sum;
        }
        // Fast2Sum folds the compensation back, so its own rounding grows with n rather than n²
        nk_f32_t const renormalized = sum + compensation;
        compensation -= renormalized - sum, sum = renormalized;
    }
    nk_f32_t const distance = nk_sqrt_f32_serial_(sum) * unit.f;
    if (distance < 0x1p127f) return distance;
    // The sum strays at most 16n × 2^-48 of itself, so only an excess past twice that overflows
    nk_f32_t const grow = 0x1p127f / unit.f, factor = grow * grow;
    nk_f32_t const excess = (sum - 0x1.fffffep1f * factor) + compensation;
    if (excess >= 0x1p-48f * factor + (nk_f32_t)n * 0x1p-43f * sum) return NUMKONG_F32_INF;
    return distance < NUMKONG_F32_INF ? distance : 0x1.fffffep127f;
}

/** Euclidean distance @p distance between @p n BF16 values, recomputed when its F32 squares left
 *  the range: overflowed, or fell into subnormals or to zero. */
NUMKONG_INLINE nk_f32_t nk_euclidean_rescan_bf16_serial_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                         nk_f32_t distance) {
    nk_bf16_strided_t const b_values = {(nk_byte_t const *)b, 2 * sizeof(nk_bf16_t), sizeof(nk_bf16_t)};
    return distance >= 0x1p-50f && distance < NUMKONG_F32_INF ? distance
                                                              : nk_euclidean_rescaled_bf16_serial_(a, b_values, n);
}

/** Angular distance between @p n BF16 values @p a and @p b in F32, each row divided by its largest
 *  value's power of two before the dot and norms, so neither leaves the range: 0 for two zero rows,
 *  1 for one, a NaN for a NaN, and NaN for an infinity, as the plain formula's ∞ × 0 gives. */
NUMKONG_OUTLINED nk_f32_t nk_angular_rescaled_bf16_serial_(nk_bf16_t const *a, nk_bf16_strided_t b, nk_size_t n) {
    nk_bf16_strided_t const a_values = {(nk_byte_t const *)a, 2 * sizeof(nk_bf16_t), sizeof(nk_bf16_t)};
    nk_f32_t a_largest = 0, b_largest = 0, a_value, b_value;
    int infinite = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        a_value = nk_bf16_strided_load_f32_serial_(a_values, i), b_value = nk_bf16_strided_load_f32_serial_(b, i);
        nk_f32_t const a_magnitude = nk_f32_abs_(a_value), b_magnitude = nk_f32_abs_(b_value);
        if (a_magnitude != a_magnitude) return a_magnitude;
        if (b_magnitude != b_magnitude) return b_magnitude;
        if (a_magnitude == NUMKONG_F32_INF || b_magnitude == NUMKONG_F32_INF) infinite = 1;
        a_largest = a_magnitude > a_largest ? a_magnitude : a_largest;
        b_largest = b_magnitude > b_largest ? b_magnitude : b_largest;
    }
    if (infinite) return NUMKONG_F32_INF - NUMKONG_F32_INF;
    if (a_largest == 0 && b_largest == 0) return 0;
    if (a_largest == 0 || b_largest == 0) return 1;
    nk_fui32_t a_unit, b_unit;
    a_unit.f = a_largest, b_unit.f = b_largest;
    a_unit.u &= 0x7F800000u, b_unit.u &= 0x7F800000u;
    // Clamped to normal powers of two, so each inverse stays normal under flush-to-zero too
    a_unit.u = a_unit.u == 0 ? 0x00800000u : a_unit.u == 0x7F000000u ? 0x7E800000u : a_unit.u;
    b_unit.u = b_unit.u == 0 ? 0x00800000u : b_unit.u == 0x7F000000u ? 0x7E800000u : b_unit.u;
    nk_f32_t const a_inverse = 1 / a_unit.f, b_inverse = 1 / b_unit.f;
    nk_f32_t dot = 0, a_sumsq = 0, b_sumsq = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        a_value = nk_bf16_strided_load_f32_serial_(a_values, i), b_value = nk_bf16_strided_load_f32_serial_(b, i);
        nk_f32_t const a_scaled = a_value * a_inverse, b_scaled = b_value * b_inverse;
        dot = nk_fma_f32_serial_(a_scaled, b_scaled, dot);
        a_sumsq = nk_fma_f32_serial_(a_scaled, a_scaled, a_sumsq);
        b_sumsq = nk_fma_f32_serial_(b_scaled, b_scaled, b_sumsq);
    }
    if (dot == 0) return 1;
    nk_f32_t const angular = 1 - dot * nk_rsqrt_f32_serial_(a_sumsq) * nk_rsqrt_f32_serial_(b_sumsq);
    return angular < 0 ? 0 : angular;
}

/** Angular distance @p distance between @p n BF16 values, recounted when a plain F32 squared norm
 *  left the window of @c nk_reduce_moments_in_range_bf16_serial_, zero included, as a plain sum
 *  flushes every square below 2^-150. */
NUMKONG_INLINE nk_f32_t nk_angular_rescan_bf16_serial_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                       nk_f32_t a_sumsq, nk_f32_t b_sumsq, nk_f32_t distance) {
    nk_bf16_strided_t const b_values = {(nk_byte_t const *)b, 2 * sizeof(nk_bf16_t), sizeof(nk_bf16_t)};
    return nk_reduce_moments_in_range_bf16_serial_(a_sumsq, n) && nk_reduce_moments_in_range_bf16_serial_(b_sumsq, n)
               ? distance
               : nk_angular_rescaled_bf16_serial_(a, b_values, n);
}

/** Squared Euclidean distance between @p n packed I4 values, exact in I32. */
NUMKONG_INLINE void nk_sqeuclidean_i4_serial_(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_u32_t *result) {
    nk_assert_dims_(n, nk_i4_k);
    // i4 values are packed as nibbles: two 4-bit signed values per byte.
    // Sign extension: (nibble ^ 8) - 8 maps [0,15] to [-8,7]
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    nk_i32_t sum = 0;
    for (nk_size_t i = 0; i < n_bytes; ++i) {
        nk_i32_t a_low = (nk_i32_t)nk_i4x2_low_(a[i]);
        nk_i32_t b_low = (nk_i32_t)nk_i4x2_low_(b[i]);
        nk_i32_t a_high = (nk_i32_t)nk_i4x2_high_(a[i]);
        nk_i32_t b_high = (nk_i32_t)nk_i4x2_high_(b[i]);
        nk_i32_t diff_low = a_low - b_low, diff_high = a_high - b_high;
        sum += diff_low * diff_low + diff_high * diff_high;
    }
    *result = (nk_u32_t)sum;
}

/** Squared Euclidean distance between @p n packed U4 values, exact in U32. */
NUMKONG_INLINE void nk_sqeuclidean_u4_serial_(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result) {
    nk_assert_dims_(n, nk_u4_k);
    // u4 values are packed as nibbles: two 4-bit unsigned values per byte.
    // No sign extension needed - values are in [0,15].
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    nk_u32_t sum = 0;
    for (nk_size_t i = 0; i < n_bytes; ++i) {
        nk_i32_t a_low = (nk_i32_t)nk_u4x2_low_(a[i]);
        nk_i32_t b_low = (nk_i32_t)nk_u4x2_low_(b[i]);
        nk_i32_t a_high = (nk_i32_t)nk_u4x2_high_(a[i]);
        nk_i32_t b_high = (nk_i32_t)nk_u4x2_high_(b[i]);
        nk_i32_t diff_low = a_low - b_low, diff_high = a_high - b_high;
        sum += (nk_u32_t)(diff_low * diff_low + diff_high * diff_high);
    }
    *result = sum;
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_SPATIAL

/*  Keep the serial instantiations below actually scalar, regardless of build type.
 *  See dots/serial.h for rationale. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API nk_status_t nk_angular_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t dot_product = 0, a_norm_sq = 0, b_norm_sq = 0;
    nk_f64_t dot_compensation = 0, a_compensation = 0, b_compensation = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_dot2_f64_serial_(&dot_product, &dot_compensation, a[i], b[i]);
        nk_dot2_f64_serial_(&a_norm_sq, &a_compensation, a[i], a[i]);
        nk_dot2_f64_serial_(&b_norm_sq, &b_compensation, b[i], b[i]);
    }
    dot_product = nk_f64_compensated_sum_(dot_product, dot_compensation);
    a_norm_sq = nk_f64_compensated_sum_(a_norm_sq, a_compensation);
    b_norm_sq = nk_f64_compensated_sum_(b_norm_sq, b_compensation);
    if (a_norm_sq == 0 && b_norm_sq == 0) { *result = 0; }
    else if (dot_product == 0) { *result = 1; }
    else {
        nk_f64_t unclipped_distance = 1 -
                                      dot_product * nk_rsqrt_f64_serial_(a_norm_sq) * nk_rsqrt_f64_serial_(b_norm_sq);
        *result = unclipped_distance < 0 ? 0 : unclipped_distance;
    }
    return nk_success_k;
}
#if NUMKONG_DTYPE_F64
nk_define_sqeuclidean_serial_(f64, f64)                                    // nk_sqeuclidean_f64_serial
#endif
NUMKONG_API nk_status_t nk_euclidean_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_f64_t distance_sq;
    nk_sqeuclidean_f64_serial_(a, b, n, &distance_sq);
    *result = nk_euclidean_rescan_f64_serial_(a, b, n, nk_sqrt_f64_serial_(distance_sq));
    return nk_success_k;
}

#if NUMKONG_DTYPE_F32
nk_define_angular_(f32, f64, f64, nk_assign_from_to_, nk_rsqrt_f64_serial_) // nk_angular_f32_serial
nk_define_sqeuclidean_serial_(f32, f64)                                    // nk_sqeuclidean_f32_serial
nk_define_euclidean_(f32, f64, f64, f64, nk_assign_from_to_, nk_sqrt_f64_serial_) // nk_euclidean_f32_serial
#endif

#if NUMKONG_DTYPE_F16
nk_define_angular_(f16, f32, f32, nk_f16_to_f32_serial_, nk_rsqrt_f32_serial_) // nk_angular_f16_serial
nk_define_sqeuclidean_serial_(f16, f32)                                // nk_sqeuclidean_f16_serial
nk_define_euclidean_(f16, f32, f32, f32, nk_f16_to_f32_serial_, nk_sqrt_f32_serial_) // nk_euclidean_f16_serial
#endif

#if NUMKONG_DTYPE_BF16
nk_define_sqeuclidean_serial_(bf16, f32)                                 // nk_sqeuclidean_bf16_serial
#endif
NUMKONG_API nk_status_t nk_angular_bf16_serial(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t dot_product = 0, a_norm_sq = 0, b_norm_sq = 0, a_value, b_value;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_bf16_to_f32_serial_(a + i, &a_value), nk_bf16_to_f32_serial_(b + i, &b_value);
        dot_product += a_value * b_value, a_norm_sq += a_value * a_value, b_norm_sq += b_value * b_value;
    }
    nk_f32_t distance = a_norm_sq == 0 && b_norm_sq == 0 ? 0 : 1;
    if (distance != 0 && dot_product != 0) {
        distance = 1 - dot_product * nk_rsqrt_f32_serial_(a_norm_sq) * nk_rsqrt_f32_serial_(b_norm_sq);
        distance = distance < 0 ? 0 : distance;
    }
    *result = nk_angular_rescan_bf16_serial_(a, b, n, a_norm_sq, b_norm_sq, distance);
    return nk_success_k;
}
NUMKONG_API nk_status_t nk_euclidean_bf16_serial(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_f32_t distance_sq;
    nk_sqeuclidean_bf16_serial_(a, b, n, &distance_sq);
    *result = nk_euclidean_rescan_bf16_serial_(a, b, n, nk_sqrt_f32_serial_(distance_sq));
    return nk_success_k;
}

#if NUMKONG_DTYPE_E4M3
nk_define_angular_(e4m3, f32, f32, nk_e4m3_to_f32_serial_, nk_rsqrt_f32_serial_) // nk_angular_e4m3_serial
nk_define_sqeuclidean_serial_(e4m3, f32)                                 // nk_sqeuclidean_e4m3_serial
nk_define_euclidean_(e4m3, f32, f32, f32, nk_e4m3_to_f32_serial_, nk_sqrt_f32_serial_) // nk_euclidean_e4m3_serial
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_angular_(e5m2, f32, f32, nk_e5m2_to_f32_serial_, nk_rsqrt_f32_serial_) // nk_angular_e5m2_serial
nk_define_sqeuclidean_serial_(e5m2, f32)                                 // nk_sqeuclidean_e5m2_serial
nk_define_euclidean_(e5m2, f32, f32, f32, nk_e5m2_to_f32_serial_, nk_sqrt_f32_serial_) // nk_euclidean_e5m2_serial
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_angular_(e2m3, f32, f32, nk_e2m3_to_f32_serial_, nk_rsqrt_f32_serial_) // nk_angular_e2m3_serial
nk_define_sqeuclidean_serial_(e2m3, f32)                                 // nk_sqeuclidean_e2m3_serial
nk_define_euclidean_(e2m3, f32, f32, f32, nk_e2m3_to_f32_serial_, nk_sqrt_f32_serial_) // nk_euclidean_e2m3_serial
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_angular_(e3m2, f32, f32, nk_e3m2_to_f32_serial_, nk_rsqrt_f32_serial_) // nk_angular_e3m2_serial
nk_define_sqeuclidean_serial_(e3m2, f32)                                 // nk_sqeuclidean_e3m2_serial
nk_define_euclidean_(e3m2, f32, f32, f32, nk_e3m2_to_f32_serial_, nk_sqrt_f32_serial_) // nk_euclidean_e3m2_serial
#endif

#if NUMKONG_DTYPE_I8
nk_define_angular_(i8, i32, f32, nk_assign_from_to_, nk_rsqrt_f32_serial_) // nk_angular_i8_serial
nk_define_sqeuclidean_serial_(i8, u32)                                    // nk_sqeuclidean_i8_serial
nk_define_euclidean_(i8, i32, u32, f32, nk_assign_from_to_, nk_sqrt_f32_serial_) // nk_euclidean_i8_serial
#endif

#if NUMKONG_DTYPE_U8
nk_define_angular_(u8, u32, f32, nk_assign_from_to_, nk_rsqrt_f32_serial_) // nk_angular_u8_serial
nk_define_sqeuclidean_serial_(u8, u32)                                    // nk_sqeuclidean_u8_serial
nk_define_euclidean_(u8, u32, u32, f32, nk_assign_from_to_, nk_sqrt_f32_serial_) // nk_euclidean_u8_serial
#endif

NUMKONG_API nk_status_t nk_sqeuclidean_i4_serial(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_sqeuclidean_i4_serial_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_i4_serial(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_u32_t distance_sq;
    nk_sqeuclidean_i4_serial_(a, b, n, &distance_sq);
    *result = nk_sqrt_f32_serial_((nk_f32_t)distance_sq);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_i4_serial(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_dims_(n, nk_i4_k);
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    nk_i32_t dot_sum = 0, a_norm_sq = 0, b_norm_sq = 0;
    for (nk_size_t i = 0; i < n_bytes; ++i) {
        nk_i32_t a_low = (nk_i32_t)nk_i4x2_low_(a[i]);
        nk_i32_t b_low = (nk_i32_t)nk_i4x2_low_(b[i]);
        nk_i32_t a_high = (nk_i32_t)nk_i4x2_high_(a[i]);
        nk_i32_t b_high = (nk_i32_t)nk_i4x2_high_(b[i]);
        dot_sum += a_low * b_low + a_high * b_high;
        a_norm_sq += a_low * a_low + a_high * a_high;
        b_norm_sq += b_low * b_low + b_high * b_high;
    }
    if (a_norm_sq == 0 && b_norm_sq == 0) { *result = 0; }
    else if (dot_sum == 0) { *result = 1; }
    else {
        nk_f32_t unclipped = 1.0f - (nk_f32_t)dot_sum * nk_rsqrt_f32_serial_((nk_f32_t)a_norm_sq) *
                                        nk_rsqrt_f32_serial_((nk_f32_t)b_norm_sq);
        *result = unclipped < 0 ? 0 : unclipped;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_u4_serial(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_sqeuclidean_u4_serial_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_u4_serial(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_u32_t distance_sq;
    nk_sqeuclidean_u4_serial_(a, b, n, &distance_sq);
    *result = nk_sqrt_f32_serial_((nk_f32_t)distance_sq);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_u4_serial(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_dims_(n, nk_u4_k);
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    nk_u32_t dot_sum = 0, a_norm_sq = 0, b_norm_sq = 0;
    for (nk_size_t i = 0; i < n_bytes; ++i) {
        nk_u32_t a_low = (nk_u32_t)nk_u4x2_low_(a[i]);
        nk_u32_t b_low = (nk_u32_t)nk_u4x2_low_(b[i]);
        nk_u32_t a_high = (nk_u32_t)nk_u4x2_high_(a[i]);
        nk_u32_t b_high = (nk_u32_t)nk_u4x2_high_(b[i]);
        dot_sum += a_low * b_low + a_high * b_high;
        a_norm_sq += a_low * a_low + a_high * a_high;
        b_norm_sq += b_low * b_low + b_high * b_high;
    }
    if (a_norm_sq == 0 && b_norm_sq == 0) { *result = 0; }
    else if (dot_sum == 0) { *result = 1; }
    else {
        nk_f32_t unclipped = 1.0f - (nk_f32_t)dot_sum * nk_rsqrt_f32_serial_((nk_f32_t)a_norm_sq) *
                                        nk_rsqrt_f32_serial_((nk_f32_t)b_norm_sq);
        *result = unclipped < 0 ? 0 : unclipped;
    }
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_SPATIAL

#endif // NUMKONG_TARGET_SERIAL

#undef nk_define_sqeuclidean_serial_
#undef nk_define_euclidean_
#undef nk_define_angular_

/** Angular from_dot: computes 1 − dot × rsqrt(q) × rsqrt(t) for 4 pairs (serial), where q is
 *  @p query_sumsq and t each target's sum of squares. A NaN dot gives NaN, two zero norms 0, and
 *  one zero norm or a zero dot 1. Separate reciprocal square roots avoid overflowing the product
 *  of two finite-but-large norms, and are 0 for an infinite norm. */
NUMKONG_INLINE void nk_angular_through_f32_from_dot_serial_(nk_b128_vec_t const *dots_vec, nk_f32_t query_sumsq,
                                                            nk_b128_vec_t const *target_sumsqs_vec,
                                                            nk_b128_vec_t *result_vec) {
    nk_f32_t const query_rsqrt = nk_rsqrt_f32_serial_(query_sumsq);
    for (int i = 0; i < 4; ++i) {
        nk_f32_t const dot = dots_vec->f32s[i], target_sumsq = target_sumsqs_vec->f32s[i];
        nk_f32_t angular = 1.0f - dot * query_rsqrt * nk_rsqrt_f32_serial_(target_sumsq);
        if (dot != dot) angular = dot;
        else if (query_sumsq == 0 && target_sumsq == 0) angular = 0;
        else if (dot == 0 || query_sumsq == 0 || target_sumsq == 0) angular = 1;
        result_vec->f32s[i] = angular < 0 ? 0 : angular;
    }
}

/** Euclidean from_dot: computes √(q + t − 2 × dot) for 4 pairs (serial), where q is @p query_sumsq
 *  and t each target's sum of squares. */
NUMKONG_INLINE void nk_euclidean_through_f32_from_dot_serial_(nk_b128_vec_t const *dots_vec, nk_f32_t query_sumsq,
                                                              nk_b128_vec_t const *target_sumsqs_vec,
                                                              nk_b128_vec_t *result_vec) {
    for (int i = 0; i < 4; ++i) {
        nk_f32_t dist_sq = query_sumsq + target_sumsqs_vec->f32s[i] - 2.0f * dots_vec->f32s[i];
        result_vec->f32s[i] = nk_sqrt_f32_serial_(dist_sq);
    }
}

/** Angular from_dot for f64 precision, with the rules of the f32 variant. */
NUMKONG_INLINE void nk_angular_through_f64_from_dot_serial_(nk_b256_vec_t const *dots_vec, nk_f64_t query_sumsq,
                                                            nk_b256_vec_t const *target_sumsqs_vec,
                                                            nk_b256_vec_t *result_vec) {
    nk_f64_t const query_rsqrt = nk_rsqrt_f64_serial_(query_sumsq);
    for (int i = 0; i < 4; ++i) {
        nk_f64_t const dot = dots_vec->f64s[i], target_sumsq = target_sumsqs_vec->f64s[i];
        nk_f64_t angular = 1.0 - dot * query_rsqrt * nk_rsqrt_f64_serial_(target_sumsq);
        if (dot != dot) angular = dot;
        else if (query_sumsq == 0 && target_sumsq == 0) angular = 0;
        else if (dot == 0 || query_sumsq == 0 || target_sumsq == 0) angular = 1;
        result_vec->f64s[i] = angular < 0 ? 0 : angular;
    }
}

/** Euclidean from_dot for f64 precision. */
NUMKONG_INLINE void nk_euclidean_through_f64_from_dot_serial_(nk_b256_vec_t const *dots_vec, nk_f64_t query_sumsq,
                                                              nk_b256_vec_t const *target_sumsqs_vec,
                                                              nk_b256_vec_t *result_vec) {
    for (int i = 0; i < 4; ++i) {
        nk_f64_t dist_sq = query_sumsq + target_sumsqs_vec->f64s[i] - 2.0 * dots_vec->f64s[i];
        result_vec->f64s[i] = nk_sqrt_f64_serial_(dist_sq);
    }
}

/** Angular from_dot for i32 dots d against u32 norms a, b, with the rules of the f32 variant.
 *  With s = √(ab), a positive dot takes 1 − d / s as (ab − d²) / (ab + d · s), whose
 *  numerator is an exact integer by Cauchy–Schwarz, so equal vectors give exactly 0. A native
 *  64-bit multiply forms each product exactly, each rounds once into F32, and an F32 tail with
 *  one FMA keeps results within 3 F32 ulps. */
NUMKONG_INLINE void nk_angular_through_i32_from_dot_serial_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                            nk_b128_vec_t const *target_sumsqs_vec,
                                                            nk_b128_vec_t *result_vec) {
    for (int i = 0; i < 4; ++i) {
        nk_i64_t const dot = dots_vec->i32s[i];
        nk_u32_t const target_sumsq = target_sumsqs_vec->u32s[i];
        nk_u64_t const product = (nk_u64_t)query_sumsq * target_sumsq;
        nk_f32_t const product_f32 = (nk_f32_t)product, root_f32 = nk_sqrt_f32_serial_(product_f32);
        nk_f32_t angular;
        if (product == 0) angular = (query_sumsq | target_sumsq) != 0;
        else if (dot > 0)
            angular = (nk_f32_t)(product - (nk_u64_t)(dot * dot)) /
                      nk_fma_f32_serial_((nk_f32_t)dot, root_f32, product_f32);
        else angular = 1 + (nk_f32_t)(-dot) / root_f32;
        result_vec->f32s[i] = angular;
    }
}

/** Euclidean from_dot for i32 dots d against u32 norms a, b: a + b − 2d is the exact squared
 *  distance, below 2³⁵, and rounds once into F32 before its root. */
NUMKONG_INLINE void nk_euclidean_through_i32_from_dot_serial_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                              nk_b128_vec_t const *target_sumsqs_vec,
                                                              nk_b128_vec_t *result_vec) {
    for (int i = 0; i < 4; ++i) {
        nk_i64_t const distance_sq = (nk_i64_t)query_sumsq + target_sumsqs_vec->u32s[i] -
                                     2 * (nk_i64_t)dots_vec->i32s[i];
        result_vec->f32s[i] = nk_sqrt_f32_serial_((nk_f32_t)distance_sq);
    }
}

/** Angular from_dot for u32 dots d and norms a, b: (ab − d²) / (ab + d · √(ab)) as in the i32
 *  variant, where an unsigned dot is never negative and a zero dot gives exactly 1. */
NUMKONG_INLINE void nk_angular_through_u32_from_dot_serial_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                            nk_b128_vec_t const *target_sumsqs_vec,
                                                            nk_b128_vec_t *result_vec) {
    for (int i = 0; i < 4; ++i) {
        nk_u64_t const dot = dots_vec->u32s[i];
        nk_u32_t const target_sumsq = target_sumsqs_vec->u32s[i];
        nk_u64_t const product = (nk_u64_t)query_sumsq * target_sumsq;
        nk_f32_t const product_f32 = (nk_f32_t)product;
        nk_f32_t angular;
        if (product == 0) angular = (query_sumsq | target_sumsq) != 0;
        else
            angular = (nk_f32_t)(product - dot * dot) /
                      nk_fma_f32_serial_((nk_f32_t)dot, nk_sqrt_f32_serial_(product_f32), product_f32);
        result_vec->f32s[i] = angular;
    }
}

/** Euclidean from_dot for u32 dots d and norms a, b: a + b − 2d is exact in 64 bits and rounds
 *  once into F32 before its root. */
NUMKONG_INLINE void nk_euclidean_through_u32_from_dot_serial_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                              nk_b128_vec_t const *target_sumsqs_vec,
                                                              nk_b128_vec_t *result_vec) {
    for (int i = 0; i < 4; ++i) {
        nk_u64_t const distance_sq = (nk_u64_t)query_sumsq + target_sumsqs_vec->u32s[i] -
                                     2 * (nk_u64_t)dots_vec->u32s[i];
        result_vec->f32s[i] = nk_sqrt_f32_serial_((nk_f32_t)distance_sq);
    }
}

#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_SPATIAL_SERIAL_H
