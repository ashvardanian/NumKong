/**
 *  @file include/numkong/scalar/serial.h
 *  @author Ash Vardanian
 *  @date January 3, 2026
 *  @brief Software-emulated scalar math helpers for SIMD-free CPUs.
 *
 *  @sa c/numkong/scalar.h
 *
 *  Uses the Quake 3 fast inverse square root trick with Newton-Raphson refinement: three iterations
 *  for f32, ~34.9 correct bits, and four for f64, ~69.3 correct bits.
 */
#ifndef NUMKONG_SCALAR_SERIAL_H
#define NUMKONG_SCALAR_SERIAL_H

#include "numkong/types.h"       // `nk_i32_t`
#include "numkong/cast/serial.h" // `nk_f16_to_f32_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  GCC inlines a helper only into callers whose targets include its own, so serial code builds at
 *  the Armv8-A floor. */
#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

/** Whether @p x is a NaN, read from its bits so that fast-math builds keep the test. */
NUMKONG_INLINE int nk_f32_is_nan_serial_(nk_f32_t x) NUMKONG_STREAMABLE_ {
    nk_fui32_t bits;
    bits.f = x;
    return (bits.u & 0x7FFFFFFFu) > 0x7F800000u;
}

/** Whether @p x is neither infinite nor NaN, read from its bits so fast-math builds keep it. */
NUMKONG_INLINE int nk_f32_is_finite_serial_(nk_f32_t x) NUMKONG_STREAMABLE_ {
    nk_fui32_t bits;
    bits.f = x;
    return (bits.u & 0x7F800000u) != 0x7F800000u;
}

/** @copydoc nk_f32_is_finite_serial_ */
NUMKONG_INLINE int nk_f64_is_finite_serial_(nk_f64_t x) NUMKONG_STREAMABLE_ {
    nk_fui64_t bits;
    bits.f = x;
    return (bits.u & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

/** Adds @p addend to a compensated sum by TwoSum, with no product for an emulated FMA to split. */
NUMKONG_INLINE void nk_f64_two_sum_serial_(nk_f64_t *sum, nk_f64_t *compensation, nk_f64_t addend) {
    nk_f64_t const running_sum = *sum + addend, recovered_addend = running_sum - *sum;
    *compensation += (*sum - (running_sum - recovered_addend)) + (addend - recovered_addend);
    *sum = running_sum;
}

/** @copydoc nk_f64_two_sum_serial_ */
NUMKONG_INLINE void nk_f32_two_sum_serial_(nk_f32_t *sum, nk_f32_t *compensation, nk_f32_t addend) NUMKONG_STREAMABLE_ {
    nk_f32_t const running_sum = *sum + addend, recovered_addend = running_sum - *sum;
    *compensation += (*sum - (running_sum - recovered_addend)) + (addend - recovered_addend);
    *sum = running_sum;
}

/** A zero times @p a and @p b from their bits: the zero takes the product's sign, and an infinite
 *  or NaN factor gives a NaN, as IEEE multiplication does and fast-math folding might not. */
NUMKONG_INLINE nk_f32_t nk_f32_zero_product_serial_(nk_f32_t a, nk_f32_t b) NUMKONG_STREAMABLE_ {
    nk_fui32_t first, second, result;
    first.f = a, second.f = b;
    int const special = (first.u & 0x7F800000u) == 0x7F800000u || (second.u & 0x7F800000u) == 0x7F800000u;
    result.u = special ? 0x7FC00000u : (first.u ^ second.u) & 0x80000000u;
    return result.f;
}

/** Reciprocal square root of @p number: a bit-trick seed and three Newton steps, ~34.9 bits. */
NUMKONG_INLINE nk_f32_t nk_rsqrt_f32_serial_(nk_f32_t number) {
    nk_fui32_t conv;
    conv.f = number;
    nk_u32_t const result_mask = (nk_u32_t)0 - (conv.u != 0x7F800000u);
    int const subnormal = conv.u - 1 < 0x007FFFFFu;
    // Normalize the seed input and keep infinity out of the Newton products.
    number = (number == NUMKONG_F32_INF ? 1.0f : number) * (subnormal ? 0x1p24f : 1.0f);
    conv.f = number;
    conv.u = 0x5F375A86 - (conv.u >> 1);
    nk_f32_t y = conv.f, half_number_y_squared;
    // Subtracting in a separate statement keeps compilers from fusing the step into an FMA
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    conv.f = subnormal ? 0x1p12f : 1.0f;
    conv.u &= result_mask;
    return y * conv.f;
}

/** Square root of @p number as its product with its reciprocal square root, 0 if negative. */
NUMKONG_INLINE nk_f32_t nk_sqrt_f32_serial_(nk_f32_t number) {
    nk_f32_t positive = !(number <= 0) ? number : 0;
    nk_f32_t finite = number > 0 && number < NUMKONG_F32_INF ? number : 1.0f;
    return positive * nk_rsqrt_f32_serial_(finite);
}

/** Reciprocal square root of @p number: a bit-trick seed and four Newton steps, ~69.3 bits. */
NUMKONG_INLINE nk_f64_t nk_rsqrt_f64_serial_(nk_f64_t number) {
    nk_fui64_t conv;
    conv.f = number;
    nk_u64_t const result_mask = (nk_u64_t)0 - (conv.u != 0x7FF0000000000000ULL);
    int const subnormal = conv.u - 1 < 0x000FFFFFFFFFFFFFULL;
    number = (number == NUMKONG_F64_INF ? 1.0 : number) * (subnormal ? 0x1p54 : 1.0);
    conv.f = number;
    conv.u = 0x5FE6EB50C7B537A9ULL - (conv.u >> 1);
    nk_f64_t y = conv.f, half_number_y_squared;
    half_number_y_squared = 0.5 * number * y * y;
    y = y * (1.5 - half_number_y_squared);
    half_number_y_squared = 0.5 * number * y * y;
    y = y * (1.5 - half_number_y_squared);
    half_number_y_squared = 0.5 * number * y * y;
    y = y * (1.5 - half_number_y_squared);
    half_number_y_squared = 0.5 * number * y * y;
    y = y * (1.5 - half_number_y_squared);
    conv.f = subnormal ? 0x1p27 : 1.0;
    conv.u &= result_mask;
    return y * conv.f;
}

/** Square root of @p number as its product with its reciprocal square root, 0 if negative. */
NUMKONG_INLINE nk_f64_t nk_sqrt_f64_serial_(nk_f64_t number) {
    nk_f64_t positive = !(number <= 0) ? number : 0;
    nk_f64_t finite = number > 0 && number < NUMKONG_F64_INF ? number : 1.0;
    return positive * nk_rsqrt_f64_serial_(finite);
}

/** Fused multiply-add emulated in F64 with Dekker's TwoProduct and Knuth's TwoSum error terms. */
NUMKONG_CONSTEXPR nk_f64_t nk_fma_f64_serial_(nk_f64_t multiplicand, nk_f64_t multiplier,
                                              nk_f64_t addend) NUMKONG_STREAMABLE_ {
    nk_f64_t product = multiplicand * multiplier;
    // Dekker splitting: break each operand into non-overlapping high and low halves
    nk_f64_t const dekker_split = 134217729.0; // 2^27 + 1 for double precision
    nk_f64_t multiplicand_high = dekker_split * multiplicand;
    nk_f64_t multiplicand_low = multiplicand - (multiplicand_high - (multiplicand_high - multiplicand));
    multiplicand_high = multiplicand_high - (multiplicand_high - multiplicand);
    nk_f64_t multiplier_high = dekker_split * multiplier;
    nk_f64_t multiplier_low = multiplier - (multiplier_high - (multiplier_high - multiplier));
    multiplier_high = multiplier_high - (multiplier_high - multiplier);
    // Exact multiplication error from the four cross-products
    nk_f64_t product_error = ((multiplicand_high * multiplier_high - product) + multiplicand_high * multiplier_low +
                              multiplicand_low * multiplier_high) +
                             multiplicand_low * multiplier_low;
    // Knuth TwoSum: add the addend with error tracking
    nk_f64_t result = product + addend;
    nk_f64_t addend_recovered = result - product;
    nk_f64_t product_recovered = result - addend_recovered;
    nk_f64_t addition_error = (product - product_recovered) + (addend - addend_recovered);
    return result + (product_error + addition_error);
}

/** @p value, hidden from cross-statement contraction and fast-math reassociation, so a rounded step
 *  stays the rounded step wherever an error term relies on it. GCC and Clang pin it with an empty
 *  asm. MSVC reorders intrinsics too wherever it defines @c _M_FP_CONTRACT , under @c /fp:fast and
 *  @c /fp:contract, so there a call it never inlines hides the value. Other compilers and MSVC's
 *  precise modes take the value as written. */
#if (defined(__GNUC__) || defined(__clang__)) && NUMKONG_ARCH_ARM64_
NUMKONG_INLINE nk_f32_t nk_f32_opaque_serial_(nk_f32_t value) NUMKONG_STREAMABLE_ {
    __asm__("" : "+w"(value));
    return value;
}
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__SSE2__)
NUMKONG_INLINE nk_f32_t nk_f32_opaque_serial_(nk_f32_t value) NUMKONG_STREAMABLE_ {
    __asm__("" : "+x"(value));
    return value;
}
#elif defined(__GNUC__) || defined(__clang__)
NUMKONG_INLINE nk_f32_t nk_f32_opaque_serial_(nk_f32_t value) NUMKONG_STREAMABLE_ {
    __asm__("" : "+g"(value));
    return value;
}
#elif defined(_MSC_VER) && defined(_M_FP_CONTRACT)
NUMKONG_OUTLINED nk_f32_t nk_f32_opaque_serial_(nk_f32_t value) NUMKONG_STREAMABLE_ { return value; }
#else
NUMKONG_INLINE nk_f32_t nk_f32_opaque_serial_(nk_f32_t value) NUMKONG_STREAMABLE_ { return value; }
#endif

/** Fused multiply-add in F32: the scalar FMADD on Arm64, which streaming mode keeps, VFMADD231SS on
 *  x86 builds with FMA, and Dekker's TwoProduct with Knuth's TwoSum error terms elsewhere. */
#if NUMKONG_ARCH_ARM64_ && !defined(_MSC_VER)
NUMKONG_INLINE nk_f32_t nk_fma_f32_serial_(nk_f32_t multiplicand, nk_f32_t multiplier,
                                           nk_f32_t addend) NUMKONG_STREAMABLE_ {
    nk_f32_t result;
    __asm__("fmadd %s0, %s1, %s2, %s3" : "=w"(result) : "w"(multiplicand), "w"(multiplier), "w"(addend));
    return result;
}
#elif defined(__FMA__) && !defined(_MSC_VER)
NUMKONG_INLINE nk_f32_t nk_fma_f32_serial_(nk_f32_t multiplicand, nk_f32_t multiplier,
                                           nk_f32_t addend) NUMKONG_STREAMABLE_ {
    __asm__("vfmadd231ss %2, %1, %0" : "+x"(addend) : "x"(multiplicand), "x"(multiplier));
    return addend;
}
#else
NUMKONG_INLINE nk_f32_t nk_fma_f32_serial_(nk_f32_t multiplicand, nk_f32_t multiplier,
                                           nk_f32_t addend) NUMKONG_STREAMABLE_ {
    nk_f32_t const product = nk_f32_opaque_serial_(multiplicand * multiplier);
    // Dekker splitting: break each operand into non-overlapping high and low halves
    nk_f32_t const dekker_split = 4097.0f; // 2^12 + 1 for single precision
    nk_f32_t const multiplicand_scaled = nk_f32_opaque_serial_(dekker_split * multiplicand);
    nk_f32_t const multiplicand_high = nk_f32_opaque_serial_(multiplicand_scaled -
                                                             nk_f32_opaque_serial_(multiplicand_scaled - multiplicand));
    nk_f32_t const multiplicand_low = nk_f32_opaque_serial_(multiplicand - multiplicand_high);
    nk_f32_t const multiplier_scaled = nk_f32_opaque_serial_(dekker_split * multiplier);
    nk_f32_t const multiplier_high = nk_f32_opaque_serial_(multiplier_scaled -
                                                           nk_f32_opaque_serial_(multiplier_scaled - multiplier));
    nk_f32_t const multiplier_low = nk_f32_opaque_serial_(multiplier - multiplier_high);
    // Exact multiplication error from the four cross-products
    nk_f32_t const high_error = nk_f32_opaque_serial_(multiplicand_high * multiplier_high - product);
    nk_f32_t const middle_error = nk_f32_opaque_serial_(
        nk_f32_opaque_serial_(high_error + multiplicand_high * multiplier_low) + multiplicand_low * multiplier_high);
    nk_f32_t const product_error = middle_error + multiplicand_low * multiplier_low;
    // Knuth TwoSum: add the addend with error tracking
    nk_f32_t const result = nk_f32_opaque_serial_(product + addend);
    nk_f32_t const addend_recovered = nk_f32_opaque_serial_(result - product);
    nk_f32_t const product_recovered = nk_f32_opaque_serial_(result - addend_recovered);
    nk_f32_t const addition_error = nk_f32_opaque_serial_(product - product_recovered) +
                                    nk_f32_opaque_serial_(addend - addend_recovered);
    return result + (product_error + addition_error);
}
#endif

/*  Keep the serial instantiations below actually scalar, regardless of build type.
 *  See dots/serial.h for rationale. */
#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API nk_f32_t nk_f32_rsqrt_serial(nk_f32_t number) { return nk_rsqrt_f32_serial_(number); }
NUMKONG_API nk_f32_t nk_f32_sqrt_serial(nk_f32_t number) { return nk_sqrt_f32_serial_(number); }
NUMKONG_API nk_f64_t nk_f64_rsqrt_serial(nk_f64_t number) { return nk_rsqrt_f64_serial_(number); }
NUMKONG_API nk_f64_t nk_f64_sqrt_serial(nk_f64_t number) { return nk_sqrt_f64_serial_(number); }

NUMKONG_API nk_f16_t nk_f16_sqrt_serial(nk_f16_t x) {
    nk_f32_t x_f32;
    nk_f16_to_f32_serial_(&x, &x_f32);
    x_f32 = nk_sqrt_f32_serial_(x_f32);
    nk_f16_t result;
    nk_f32_to_f16_serial_(&x_f32, &result);
    return result;
}

NUMKONG_API nk_f16_t nk_f16_rsqrt_serial(nk_f16_t x) {
    nk_f32_t x_f32;
    nk_f16_to_f32_serial_(&x, &x_f32);
    x_f32 = nk_rsqrt_f32_serial_(x_f32);
    nk_f16_t result;
    nk_f32_to_f16_serial_(&x_f32, &result);
    return result;
}

NUMKONG_API nk_f64_t nk_f64_fma_serial(nk_f64_t multiplicand, nk_f64_t multiplier, nk_f64_t addend) {
    return nk_fma_f64_serial_(multiplicand, multiplier, addend);
}
NUMKONG_API nk_f32_t nk_f32_fma_serial(nk_f32_t multiplicand, nk_f32_t multiplier, nk_f32_t addend) {
    return nk_fma_f32_serial_(multiplicand, multiplier, addend);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

/** Scalar Dot2 accumulator: sum += a × b with error compensation, using the TwoProd, via FMA, and
 *  TwoSum error-free transformations from "Accurate Sum and Dot Product" by T. Ogita, S. M. Rump
 *  and S. Oishi, 2005. */
NUMKONG_INLINE void nk_dot2_f64_serial_(nk_f64_t *sum, nk_f64_t *compensation, nk_f64_t a,
                                        nk_f64_t b) NUMKONG_STREAMABLE_ {
    nk_f64_t product = a * b;
    nk_f64_t product_error = nk_fma_f64_serial_(a, b, -product);
    nk_f64_t running_sum = *sum + product;
    nk_f64_t recovered_addend = running_sum - *sum;
    nk_f64_t sum_error = (*sum - (running_sum - recovered_addend)) + (product - recovered_addend);
    *sum = running_sum;
    *compensation += sum_error + product_error;
}

/** Sum of @p a and @p b clamped to the U16 range. */
NUMKONG_CONSTEXPR nk_u16_t nk_saturating_add_u16_serial_(nk_u16_t a, nk_u16_t b) {
    nk_u32_t result = (nk_u32_t)a + (nk_u32_t)b;
    return (result > 65535u) ? (nk_u16_t)65535u : (nk_u16_t)result;
}

/** Sum of @p a and @p b clamped to the U32 range. */
NUMKONG_CONSTEXPR nk_u32_t nk_saturating_add_u32_serial_(nk_u32_t a, nk_u32_t b) {
    nk_u64_t result = (nk_u64_t)a + (nk_u64_t)b;
    return (result > 4294967295u) ? (nk_u32_t)4294967295u : (nk_u32_t)result;
}

/** Sum of @p a and @p b clamped to the U64 range. */
NUMKONG_CONSTEXPR nk_u64_t nk_saturating_add_u64_serial_(nk_u64_t a, nk_u64_t b) {
    return (a + b < a) ? 18446744073709551615ull : (a + b);
}

/** Sum of @p a and @p b clamped to the I16 range. */
NUMKONG_CONSTEXPR nk_i16_t nk_saturating_add_i16_serial_(nk_i16_t a, nk_i16_t b) {
    nk_i32_t result = (nk_i32_t)a + (nk_i32_t)b;
    return (result > 32767) ? 32767 : (result < -32768 ? -32768 : result);
}

/** Sum of @p a and @p b clamped to the I32 range. */
NUMKONG_CONSTEXPR nk_i32_t nk_saturating_add_i32_serial_(nk_i32_t a, nk_i32_t b) {
    nk_i64_t result = (nk_i64_t)a + (nk_i64_t)b;
    return (result > 2147483647ll) ? 2147483647ll : (result < -2147483648ll ? -2147483648ll : (nk_i32_t)result);
}

/** Sum of @p a and @p b clamped to the I64 range, checked before adding. */
NUMKONG_CONSTEXPR nk_i64_t nk_saturating_add_i64_serial_(nk_i64_t a, nk_i64_t b) {
    //? We can't just write `-9223372036854775808ll`, even though it's the smallest signed 64-bit value.
    //? The compiler will complain about the number being too large for the type, as it will process the
    //? constant and the sign separately. So we use the same hint that compilers use to define the `INT64_MIN`.
    if ((b > 0) && (a > (9223372036854775807ll) - b)) return 9223372036854775807ll;
    if ((b < 0) && (a < (-9223372036854775807ll - 1ll) - b)) return -9223372036854775807ll - 1ll;
    return a + b;
}

/** Product of @p a and @p b clamped to the U64 range, from four 32-bit partial products. */
NUMKONG_CONSTEXPR nk_u64_t nk_saturating_mul_u64_serial_(nk_u64_t a, nk_u64_t b) {
    // Split the inputs into high and low 32-bit parts
    nk_u64_t a_high = a >> 32;
    nk_u64_t a_low = a & 0xFFFFFFFF;
    nk_u64_t b_high = b >> 32;
    nk_u64_t b_low = b & 0xFFFFFFFF;

    // Compute partial products
    nk_u64_t upper_product = a_high * b_high;
    nk_u64_t cross_ab = a_high * b_low;
    nk_u64_t cross_ba = a_low * b_high;
    nk_u64_t lower_product = a_low * b_low;

    // Check if the high part of the result overflows
    nk_u64_t cross_sum = cross_ab + cross_ba;
    if (upper_product || (cross_ab >> 32) || (cross_ba >> 32) || (cross_sum < cross_ab) || (cross_sum >> 32))
        return 18446744073709551615ull;
    nk_u64_t result = (cross_sum << 32) + lower_product;
    if (result < lower_product) return 18446744073709551615ull;
    return result;
}

/** Product of @p a and @p b clamped to the I64 range, from the magnitudes' 32-bit halves. */
NUMKONG_CONSTEXPR nk_i64_t nk_saturating_mul_i64_serial_(nk_i64_t a, nk_i64_t b) {
    int sign = ((a < 0) ^ (b < 0)) ? -1 : 1; // Track the sign of the result

    // Take absolute values for easy multiplication and overflow detection
    nk_u64_t abs_a = (a < 0) ? (0u - (nk_u64_t)a) : (nk_u64_t)a;
    nk_u64_t abs_b = (b < 0) ? (0u - (nk_u64_t)b) : (nk_u64_t)b;

    // Split the absolute values into high and low 32-bit parts
    nk_u64_t a_high = abs_a >> 32;
    nk_u64_t a_low = abs_a & 0xFFFFFFFF;
    nk_u64_t b_high = abs_b >> 32;
    nk_u64_t b_low = abs_b & 0xFFFFFFFF;

    // Compute partial products
    nk_u64_t upper_product = a_high * b_high;
    nk_u64_t cross_ab = a_high * b_low;
    nk_u64_t cross_ba = a_low * b_high;
    nk_u64_t lower_product = a_low * b_low;

    // Check for overflow and saturate based on sign
    nk_u64_t cross_sum = cross_ab + cross_ba;
    if (upper_product || (cross_ab >> 32) || (cross_ba >> 32) || (cross_sum < cross_ab) || (cross_sum >> 32))
        return (sign > 0) ? 9223372036854775807ll : (-9223372036854775807ll - 1ll);
    // Combine parts if no overflow, then apply the sign
    nk_u64_t result = (cross_sum << 32) + lower_product;
    if (result < lower_product || result > 9223372036854775807ull + (sign < 0))
        return (sign > 0) ? 9223372036854775807ll : (-9223372036854775807ll - 1ll);
    return (sign < 0) ? (nk_i64_t)(0u - result) : (nk_i64_t)result;
}

/** Orders two E4M3 values by sign-magnitude bits: negative, zero or positive, NaNs outermost. */
NUMKONG_CONSTEXPR int nk_order_e4m3_serial_(nk_e4m3_t a, nk_e4m3_t b) {
    int sign_a = a >> 7, sign_b = b >> 7;
    return (a ^ -sign_a) - (b ^ -sign_b);
}

/** Orders two E5M2 values by sign-magnitude bits: negative, zero or positive, NaNs outermost. */
NUMKONG_CONSTEXPR int nk_order_e5m2_serial_(nk_e5m2_t a, nk_e5m2_t b) {
    int sign_a = a >> 7, sign_b = b >> 7;
    return (a ^ -sign_a) - (b ^ -sign_b);
}

/** Orders two E2M3 values by their 6 sign-magnitude bits: negative, zero or positive. */
NUMKONG_CONSTEXPR int nk_order_e2m3_serial_(nk_e2m3_t a, nk_e2m3_t b) {
    int value_a = a & 0x3F, value_b = b & 0x3F;
    int sign_a = value_a >> 5, sign_b = value_b >> 5;
    return (value_a ^ -sign_a) - (value_b ^ -sign_b);
}

/** Orders two E3M2 values by their 6 sign-magnitude bits: negative, zero or positive. */
NUMKONG_CONSTEXPR int nk_order_e3m2_serial_(nk_e3m2_t a, nk_e3m2_t b) {
    int value_a = a & 0x3F, value_b = b & 0x3F;
    int sign_a = value_a >> 5, sign_b = value_b >> 5;
    return (value_a ^ -sign_a) - (value_b ^ -sign_b);
}

/** Orders two BF16 values by sign-magnitude bits: negative, zero or positive, NaNs outermost. */
NUMKONG_INLINE int nk_order_bf16_serial_(nk_bf16_t a, nk_bf16_t b) {
    nk_fui16_t a_fui, b_fui;
    a_fui.bf = a, b_fui.bf = b;
    int sign_a = a_fui.u >> 15, sign_b = b_fui.u >> 15;
    return ((int)a_fui.u ^ -sign_a) - ((int)b_fui.u ^ -sign_b);
}

/** Orders two F16 values by sign-magnitude bits: negative, zero or positive, NaNs outermost. */
NUMKONG_INLINE int nk_order_f16_serial_(nk_f16_t a, nk_f16_t b) {
    nk_fui16_t a_fui, b_fui;
    a_fui.f = a, b_fui.f = b;
    int sign_a = a_fui.u >> 15, sign_b = b_fui.u >> 15;
    return ((int)a_fui.u ^ -sign_a) - ((int)b_fui.u ^ -sign_b);
}

#if NUMKONG_TARGET_SERIAL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API nk_f16_t nk_f16_fma_serial(nk_f16_t a, nk_f16_t b, nk_f16_t c) {
    nk_f32_t a_f32, b_f32, c_f32;
    nk_f16_to_f32_serial_(&a, &a_f32);
    nk_f16_to_f32_serial_(&b, &b_f32);
    nk_f16_to_f32_serial_(&c, &c_f32);
    nk_f32_t result_f32 = nk_fma_f32_serial_(a_f32, b_f32, c_f32);
    nk_f16_t result;
    nk_f32_to_f16_serial_(&result_f32, &result);
    return result;
}

NUMKONG_API nk_u8_t nk_u8_saturating_add_serial(nk_u8_t a, nk_u8_t b) {
    nk_u16_t result = (nk_u16_t)a + (nk_u16_t)b;
    return (result > 255u) ? (nk_u8_t)255u : (nk_u8_t)result;
}
NUMKONG_API nk_u16_t nk_u16_saturating_add_serial(nk_u16_t a, nk_u16_t b) {
    return nk_saturating_add_u16_serial_(a, b);
}
NUMKONG_API nk_u32_t nk_u32_saturating_add_serial(nk_u32_t a, nk_u32_t b) {
    return nk_saturating_add_u32_serial_(a, b);
}
NUMKONG_API nk_u64_t nk_u64_saturating_add_serial(nk_u64_t a, nk_u64_t b) {
    return nk_saturating_add_u64_serial_(a, b);
}
NUMKONG_API nk_i8_t nk_i8_saturating_add_serial(nk_i8_t a, nk_i8_t b) {
    nk_i16_t result = (nk_i16_t)a + (nk_i16_t)b;
    return (result > 127) ? 127 : (result < -128 ? -128 : result);
}
NUMKONG_API nk_i16_t nk_i16_saturating_add_serial(nk_i16_t a, nk_i16_t b) {
    return nk_saturating_add_i16_serial_(a, b);
}
NUMKONG_API nk_i32_t nk_i32_saturating_add_serial(nk_i32_t a, nk_i32_t b) {
    return nk_saturating_add_i32_serial_(a, b);
}
NUMKONG_API nk_i64_t nk_i64_saturating_add_serial(nk_i64_t a, nk_i64_t b) {
    return nk_saturating_add_i64_serial_(a, b);
}

NUMKONG_API nk_u8_t nk_u8_saturating_mul_serial(nk_u8_t a, nk_u8_t b) {
    nk_u16_t result = (nk_u16_t)a * (nk_u16_t)b;
    return (result > 255) ? 255 : (nk_u8_t)result;
}

NUMKONG_API nk_u16_t nk_u16_saturating_mul_serial(nk_u16_t a, nk_u16_t b) {
    nk_u32_t result = (nk_u32_t)a * (nk_u32_t)b;
    return (result > 65535) ? 65535 : (nk_u16_t)result;
}

NUMKONG_API nk_u32_t nk_u32_saturating_mul_serial(nk_u32_t a, nk_u32_t b) {
    nk_u64_t result = (nk_u64_t)a * (nk_u64_t)b;
    return (result > 4294967295u) ? 4294967295u : (nk_u32_t)result;
}

NUMKONG_API nk_u64_t nk_u64_saturating_mul_serial(nk_u64_t a, nk_u64_t b) {
    return nk_saturating_mul_u64_serial_(a, b);
}

NUMKONG_API nk_i8_t nk_i8_saturating_mul_serial(nk_i8_t a, nk_i8_t b) {
    nk_i16_t result = (nk_i16_t)a * (nk_i16_t)b;
    return (result > 127) ? 127 : (result < -128 ? -128 : (nk_i8_t)result);
}

NUMKONG_API nk_i16_t nk_i16_saturating_mul_serial(nk_i16_t a, nk_i16_t b) {
    nk_i32_t result = (nk_i32_t)a * (nk_i32_t)b;
    return (result > 32767) ? 32767 : (result < -32768 ? -32768 : (nk_i16_t)result);
}

NUMKONG_API nk_i32_t nk_i32_saturating_mul_serial(nk_i32_t a, nk_i32_t b) {
    nk_i64_t result = (nk_i64_t)a * (nk_i64_t)b;
    return (result > 2147483647ll) ? 2147483647ll : (result < -2147483648ll ? -2147483648ll : (nk_i32_t)result);
}

NUMKONG_API nk_i64_t nk_i64_saturating_mul_serial(nk_i64_t a, nk_i64_t b) {
    return nk_saturating_mul_i64_serial_(a, b);
}

NUMKONG_API nk_i4x2_t nk_i4x2_saturating_add_serial(nk_i4x2_t a, nk_i4x2_t b) {
    nk_i8_t low = nk_i4x2_low_(a) + nk_i4x2_low_(b);
    nk_i8_t high = nk_i4x2_high_(a) + nk_i4x2_high_(b);
    low = (low > 7) ? 7 : (low < -8 ? -8 : low);
    high = (high > 7) ? 7 : (high < -8 ? -8 : high);
    return (nk_i4x2_t)((low & 0x0F) | ((high & 0x0F) << 4));
}
NUMKONG_API nk_u4x2_t nk_u4x2_saturating_add_serial(nk_u4x2_t a, nk_u4x2_t b) {
    nk_u8_t low = nk_u4x2_low_(a) + nk_u4x2_low_(b);
    nk_u8_t high = nk_u4x2_high_(a) + nk_u4x2_high_(b);
    low = (low > 15) ? 15 : low;
    high = (high > 15) ? 15 : high;
    return (nk_u4x2_t)((low & 0x0F) | ((high & 0x0F) << 4));
}
NUMKONG_API nk_i4x2_t nk_i4x2_saturating_mul_serial(nk_i4x2_t a, nk_i4x2_t b) {
    nk_i8_t low = nk_i4x2_low_(a) * nk_i4x2_low_(b);
    nk_i8_t high = nk_i4x2_high_(a) * nk_i4x2_high_(b);
    low = (low > 7) ? 7 : (low < -8 ? -8 : low);
    high = (high > 7) ? 7 : (high < -8 ? -8 : high);
    return (nk_i4x2_t)((low & 0x0F) | ((high & 0x0F) << 4));
}
NUMKONG_API nk_u4x2_t nk_u4x2_saturating_mul_serial(nk_u4x2_t a, nk_u4x2_t b) {
    nk_u8_t low = nk_u4x2_low_(a) * nk_u4x2_low_(b);
    nk_u8_t high = nk_u4x2_high_(a) * nk_u4x2_high_(b);
    low = (low > 15) ? 15 : low;
    high = (high > 15) ? 15 : high;
    return (nk_u4x2_t)((low & 0x0F) | ((high & 0x0F) << 4));
}

NUMKONG_API int nk_e4m3_order_serial(nk_e4m3_t a, nk_e4m3_t b) { return nk_order_e4m3_serial_(a, b); }
NUMKONG_API int nk_e5m2_order_serial(nk_e5m2_t a, nk_e5m2_t b) { return nk_order_e5m2_serial_(a, b); }
NUMKONG_API int nk_e2m3_order_serial(nk_e2m3_t a, nk_e2m3_t b) { return nk_order_e2m3_serial_(a, b); }
NUMKONG_API int nk_e3m2_order_serial(nk_e3m2_t a, nk_e3m2_t b) { return nk_order_e3m2_serial_(a, b); }
NUMKONG_API int nk_bf16_order_serial(nk_bf16_t a, nk_bf16_t b) { return nk_order_bf16_serial_(a, b); }
NUMKONG_API int nk_f16_order_serial(nk_f16_t a, nk_f16_t b) { return nk_order_f16_serial_(a, b); }

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

/** Sine of @p angle_radians: Cody-Waite reduction by π and an odd minimax polynomial. */
NUMKONG_INLINE nk_f32_t nk_sin_f32_serial_(nk_f32_t const angle_radians) {

    // Cody-Waite constants: π split into 12-bit parts, whose products stay exact without an FMA
    nk_f32_t const pi_part_1 = 3.140625f;
    nk_f32_t const pi_part_2 = 9.67502593994140625e-4f;
    nk_f32_t const pi_part_3 = 1.50990672409534454346e-7f;
    nk_f32_t const pi_part_4 = 5.12668813651417920596e-12f;
    nk_f32_t const pi_reciprocal = 0.31830988618379067154f; // 1/π

    // Degree-9 minimax coefficients for the relative error over [-π/2, π/2]
    nk_f32_t const coeff_9 = +2.6057805e-6f;
    nk_f32_t const coeff_7 = -1.9809602e-4f;
    nk_f32_t const coeff_5 = +8.3330665e-3f;
    nk_f32_t const coeff_3 = -1.6666660e-1f;

    // Compute (multiple_of_pi) = round(angle / π)
    nk_f32_t const quotient = angle_radians * pi_reciprocal;
    int const multiple_of_pi = (int)(quotient < 0 ? quotient - 0.5f : quotient + 0.5f);

    // Cody-Waite range reduction: angle = angle_radians - multiple * π
    nk_f32_t const multiple = (nk_f32_t)multiple_of_pi;
    nk_f32_t angle = angle_radians - multiple * pi_part_1;
    angle -= multiple * pi_part_2;
    angle -= multiple * pi_part_3;
    angle -= multiple * pi_part_4;
    nk_f32_t const angle_squared = angle * angle;
    nk_f32_t const angle_cubed = angle * angle_squared;

    // Degree-9 polynomial via Horner's method
    nk_f32_t polynomial = coeff_9;
    polynomial = polynomial * angle_squared + coeff_7;
    polynomial = polynomial * angle_squared + coeff_5;
    polynomial = polynomial * angle_squared + coeff_3;
    nk_f32_t result = polynomial * angle_cubed + angle;

    // If multiple_of_pi is odd, flip the sign of the result
    if ((multiple_of_pi & 1) != 0) result = -result;
    return result;
}

/** Cosine of @p angle_radians: Cody-Waite reduction by π around π/2 and an odd polynomial. */
NUMKONG_INLINE nk_f32_t nk_cos_f32_serial_(nk_f32_t const angle_radians) {

    // Cody-Waite constants: π split into 12-bit parts, whose products stay exact without an FMA
    nk_f32_t const pi_part_1 = 3.140625f;
    nk_f32_t const pi_part_2 = 9.67502593994140625e-4f;
    nk_f32_t const pi_part_3 = 1.50990672409534454346e-7f;
    nk_f32_t const pi_part_4 = 5.12668813651417920596e-12f;
    nk_f32_t const pi_reciprocal = 0.31830988618379067154f; // 1/π

    // Degree-9 minimax coefficients for the relative error over [-π/2, π/2]
    nk_f32_t const coeff_9 = +2.6057805e-6f;
    nk_f32_t const coeff_7 = -1.9809602e-4f;
    nk_f32_t const coeff_5 = +8.3330665e-3f;
    nk_f32_t const coeff_3 = -1.6666660e-1f;

    // Compute (multiple_of_pi) = round(angle / π - 0.5)
    nk_f32_t const quotient = angle_radians * pi_reciprocal - 0.5f;
    int const multiple_of_pi = (int)(quotient < 0 ? quotient - 0.5f : quotient + 0.5f);

    // Reduce by the odd multiple of π/2, never subtracting a rounded π/2 on its own
    nk_f32_t const offset = (nk_f32_t)multiple_of_pi + 0.5f;
    nk_f32_t angle = angle_radians - offset * pi_part_1;
    angle -= offset * pi_part_2;
    angle -= offset * pi_part_3;
    angle -= offset * pi_part_4;
    nk_f32_t const angle_squared = angle * angle;
    nk_f32_t const angle_cubed = angle * angle_squared;

    // Degree-9 polynomial via Horner's method
    nk_f32_t polynomial = coeff_9;
    polynomial = polynomial * angle_squared + coeff_7;
    polynomial = polynomial * angle_squared + coeff_5;
    polynomial = polynomial * angle_squared + coeff_3;
    nk_f32_t result = polynomial * angle_cubed + angle;

    // If multiple_of_pi is even, flip the sign of the result
    if ((multiple_of_pi & 1) == 0) result = -result;
    return result;
}

/** Arctangent of @p input: reciprocal folding into [0, 1] and a degree-8 polynomial in x². */
NUMKONG_INLINE nk_f32_t nk_atan_f32_serial_(nk_f32_t const input) {
    // Polynomial coefficients for atan approximation
    nk_f32_t const coeff_8 = -0.333331018686294555664062f;
    nk_f32_t const coeff_7 = +0.199926957488059997558594f;
    nk_f32_t const coeff_6 = -0.142027363181114196777344f;
    nk_f32_t const coeff_5 = +0.106347933411598205566406f;
    nk_f32_t const coeff_4 = -0.0748900920152664184570312f;
    nk_f32_t const coeff_3 = +0.0425049886107444763183594f;
    nk_f32_t const coeff_2 = -0.0159569028764963150024414f;
    nk_f32_t const coeff_1 = +0.00282363896258175373077393f;

    // Quadrant adjustment
    int quadrant = 0;
    nk_f32_t value = input;
    if (value < 0.0f) value = -value, quadrant |= 2;
    if (value > 1.0f) value = 1.0f / value, quadrant |= 1;

    // Argument reduction
    nk_f32_t const value_squared = value * value;
    nk_f32_t const value_cubed = value * value_squared;

    // Polynomial evaluation using FMA for improved precision
    nk_f32_t polynomial = coeff_1;
    polynomial = nk_fma_f32_serial_(polynomial, value_squared, coeff_2);
    polynomial = nk_fma_f32_serial_(polynomial, value_squared, coeff_3);
    polynomial = nk_fma_f32_serial_(polynomial, value_squared, coeff_4);
    polynomial = nk_fma_f32_serial_(polynomial, value_squared, coeff_5);
    polynomial = nk_fma_f32_serial_(polynomial, value_squared, coeff_6);
    polynomial = nk_fma_f32_serial_(polynomial, value_squared, coeff_7);
    polynomial = nk_fma_f32_serial_(polynomial, value_squared, coeff_8);

    // Adjust for quadrant
    nk_f32_t result = nk_fma_f32_serial_(polynomial, value_cubed, value);
    nk_f32_t const pi_half = 1.5707963267948966f; // π/2
    if ((quadrant & 1) != 0) result = pi_half - result;
    if ((quadrant & 2) != 0) result = -result;
    return result;
}

/** Sine of an F16 @p angle_radians widened to F32, within one F16 ULP: a degree-5 polynomial. */
NUMKONG_INLINE nk_f32_t nk_f32_sin_for_f16_serial_(nk_f32_t const angle_radians) {
    // π in three parts, the first two of 8 bits, keeping their products exact for every F16 angle
    nk_f32_t const pi_high = 3.140625f, pi_middle = 9.68933105468750e-4f, pi_low = -1.2795157e-6f;
    nk_f32_t const pi_reciprocal = 0.31830988618379067154f; // 1/π
    nk_f32_t const coeff_5 = +7.601828013e-3f, coeff_3 = -1.659576743e-1f, coeff_1 = +9.998911284e-1f;

    nk_f32_t const quotient = angle_radians * pi_reciprocal;
    int const multiple_of_pi = (int)(quotient < 0 ? quotient - 0.5f : quotient + 0.5f);
    nk_f32_t const multiple = (nk_f32_t)multiple_of_pi;
    nk_f32_t angle = angle_radians - multiple * pi_high;
    angle -= multiple * pi_middle;
    angle -= multiple * pi_low;

    nk_f32_t const angle_squared = angle * angle;
    nk_f32_t const result = ((coeff_5 * angle_squared + coeff_3) * angle_squared + coeff_1) * angle;
    return (multiple_of_pi & 1) != 0 ? -result : result;
}

/** Cosine of an F16 @p angle_radians widened to F32, within one F16 ULP: a degree-5 polynomial. */
NUMKONG_INLINE nk_f32_t nk_f32_cos_for_f16_serial_(nk_f32_t const angle_radians) {
    nk_f32_t const pi_high = 3.140625f, pi_middle = 9.68933105468750e-4f, pi_low = -1.2795157e-6f;
    nk_f32_t const pi_reciprocal = 0.31830988618379067154f; // 1/π
    nk_f32_t const coeff_5 = +7.601828013e-3f, coeff_3 = -1.659576743e-1f, coeff_1 = +9.998911284e-1f;

    // Reduce by the odd multiple of π/2, never subtracting a rounded π/2 on its own
    nk_f32_t const quotient = angle_radians * pi_reciprocal - 0.5f;
    int const multiple_of_pi = (int)(quotient < 0 ? quotient - 0.5f : quotient + 0.5f);
    nk_f32_t const offset = (nk_f32_t)multiple_of_pi + 0.5f;
    nk_f32_t angle = angle_radians - offset * pi_high;
    angle -= offset * pi_middle;
    angle -= offset * pi_low;

    nk_f32_t const angle_squared = angle * angle;
    nk_f32_t const result = ((coeff_5 * angle_squared + coeff_3) * angle_squared + coeff_1) * angle;
    return (multiple_of_pi & 1) == 0 ? -result : result;
}

/** Arctangent of an F16 @p input widened to F32, within one F16 ULP: a degree-9 polynomial. */
NUMKONG_INLINE nk_f32_t nk_f32_atan_for_f16_serial_(nk_f32_t const input) {
    nk_f32_t const coeff_9 = +2.384410794e-2f, coeff_7 = -9.189231944e-2f, coeff_5 = +1.851973596e-1f;
    nk_f32_t const coeff_3 = -3.316979017e-1f, coeff_1 = +9.999699700e-1f;
    nk_f32_t const pi_half = 1.5707963267948966f; // π/2

    // Fold |input| > 1 into [0, 1] through atan(x) = π/2 - atan(1/x)
    nk_f32_t const magnitude = input < 0 ? -input : input;
    int const reciprocal = magnitude > 1.0f;
    nk_f32_t const value = reciprocal ? 1.0f / magnitude : magnitude;

    nk_f32_t const value_squared = value * value;
    nk_f32_t polynomial = coeff_9;
    polynomial = polynomial * value_squared + coeff_7;
    polynomial = polynomial * value_squared + coeff_5;
    polynomial = polynomial * value_squared + coeff_3;
    polynomial = polynomial * value_squared + coeff_1;
    nk_f32_t result = polynomial * value;
    if (reciprocal) result = pi_half - result;
    return input < 0 ? -result : result;
}

/** Four-quadrant arctangent of @p y_input / @p x_input, with IEEE signed zeros and infinities. */
NUMKONG_INLINE nk_f32_t nk_atan2_f32_serial_(nk_f32_t const y_input, nk_f32_t const x_input) {

    // Polynomial coefficients for atan2 approximation
    nk_f32_t const coeff_8 = -0.333331018686294555664062f;
    nk_f32_t const coeff_7 = +0.199926957488059997558594f;
    nk_f32_t const coeff_6 = -0.142027363181114196777344f;
    nk_f32_t const coeff_5 = +0.106347933411598205566406f;
    nk_f32_t const coeff_4 = -0.0748900920152664184570312f;
    nk_f32_t const coeff_3 = +0.0425049886107444763183594f;
    nk_f32_t const coeff_2 = -0.0159569028764963150024414f;
    nk_f32_t const coeff_1 = +0.00282363896258175373077393f;

    // Convert to bit representation
    nk_fui32_t const x_bits = *(nk_fui32_t *)&x_input;
    nk_fui32_t const y_bits = *(nk_fui32_t *)&y_input;
    nk_fui32_t x_abs, y_abs;
    y_abs.u = y_bits.u & 0x7FFFFFFFu;

    // Quadrant adjustment
    int quadrant = 0;
    if (x_input < 0.0f) { x_abs.f = -x_input, quadrant = -2; }
    else { x_abs.f = x_input; }
    // Ensure proper fraction where the numerator is smaller than the denominator
    if (y_abs.f > x_abs.f) {
        nk_f32_t const previous_x_abs = x_abs.f;
        x_abs.f = y_abs.f;
        y_abs.f = -previous_x_abs;
        quadrant += 1;
    }

    // Argument reduction
    nk_f32_t const ratio = y_abs.f / x_abs.f;
    nk_f32_t const ratio_squared = ratio * ratio;
    nk_f32_t const ratio_cubed = ratio * ratio_squared;

    // Polynomial evaluation using FMA for improved precision
    nk_f32_t polynomial = coeff_1;
    polynomial = nk_fma_f32_serial_(polynomial, ratio_squared, coeff_2);
    polynomial = nk_fma_f32_serial_(polynomial, ratio_squared, coeff_3);
    polynomial = nk_fma_f32_serial_(polynomial, ratio_squared, coeff_4);
    polynomial = nk_fma_f32_serial_(polynomial, ratio_squared, coeff_5);
    polynomial = nk_fma_f32_serial_(polynomial, ratio_squared, coeff_6);
    polynomial = nk_fma_f32_serial_(polynomial, ratio_squared, coeff_7);
    polynomial = nk_fma_f32_serial_(polynomial, ratio_squared, coeff_8);

    // Compute the result using FMA
    nk_f32_t const pi_half = 1.5707963267948966f; // π/2
    nk_f32_t result = nk_fma_f32_serial_(polynomial, ratio_cubed, ratio);
    result = nk_fma_f32_serial_((nk_f32_t)quadrant, pi_half, result); // quadrant * (π/2)

    // Adjust sign
    nk_u32_t const negative_zero = 0x80000000u;
    nk_fui32_t result_bits;
    result_bits.f = result;
    result_bits.u ^= x_bits.u & negative_zero;
    result_bits.u ^= y_bits.u & negative_zero;
    return result_bits.f;
}

/** Sine of @p angle_radians: Cody-Waite reduction by π and an Estrin-evaluated odd polynomial. */
NUMKONG_INLINE nk_f64_t nk_sin_f64_serial_(nk_f64_t const angle_radians) {

    // Constants for argument reduction
    nk_f64_t const pi_high = 3.141592653589793116;                         // High-digits part of π
    nk_f64_t const pi_low = 1.2246467991473532072e-16;                     // Low-digits part of π
    nk_f64_t const pi_reciprocal = 0.318309886183790671537767526745028724; // 1/π
    nk_i64_t const negative_zero = 0x8000000000000000LL;                   // Hexadecimal value of -0.0 in IEEE 754

    // Polynomial coefficients for sine/cosine approximation (minimax polynomial)
    nk_f64_t const coeff_0 = +0.00833333333333332974823815;
    nk_f64_t const coeff_1 = -0.000198412698412696162806809;
    nk_f64_t const coeff_2 = +2.75573192239198747630416e-06;
    nk_f64_t const coeff_3 = -2.50521083763502045810755e-08;
    nk_f64_t const coeff_4 = +1.60590430605664501629054e-10;
    nk_f64_t const coeff_5 = -7.64712219118158833288484e-13;
    nk_f64_t const coeff_6 = +2.81009972710863200091251e-15;
    nk_f64_t const coeff_7 = -7.97255955009037868891952e-18;
    nk_f64_t const coeff_8 = -0.166666666666666657414808;

    // Compute (multiple_of_pi) = round(angle / π)
    nk_f64_t const quotient = angle_radians * pi_reciprocal;
    int const multiple_of_pi = (int)(quotient < 0 ? quotient - 0.5 : quotient + 0.5);

    // Reduce the angle to: (angle - (multiple_of_pi * π)) ∈ [0, π]
    nk_f64_t angle = angle_radians;
    angle = angle - (multiple_of_pi * pi_high);
    angle = angle - (multiple_of_pi * pi_low);
    if ((multiple_of_pi & 1) != 0) angle = -angle;
    nk_f64_t const angle_squared = angle * angle;
    nk_f64_t const angle_cubed = angle * angle_squared;
    nk_f64_t const angle_quartic = angle_squared * angle_squared;
    nk_f64_t const angle_octic = angle_quartic * angle_quartic;

    // Compute higher-degree polynomial terms using FMA
    nk_f64_t const poly_67 = nk_fma_f64_serial_(angle_squared, coeff_7, coeff_6);
    nk_f64_t const poly_45 = nk_fma_f64_serial_(angle_squared, coeff_5, coeff_4);
    nk_f64_t const poly_4567 = nk_fma_f64_serial_(angle_quartic, poly_67, poly_45);

    // Compute lower-degree polynomial terms using FMA
    nk_f64_t const poly_23 = nk_fma_f64_serial_(angle_squared, coeff_3, coeff_2);
    nk_f64_t const poly_01 = nk_fma_f64_serial_(angle_squared, coeff_1, coeff_0);
    nk_f64_t const poly_0123 = nk_fma_f64_serial_(angle_quartic, poly_23, poly_01);

    // Combine polynomial terms using FMA
    nk_f64_t result = nk_fma_f64_serial_(angle_octic, poly_4567, poly_0123);
    result = nk_fma_f64_serial_(result, angle_squared, coeff_8);
    result = nk_fma_f64_serial_(result, angle_cubed, angle);

    // Handle the special case of negative zero input
    nk_fui64_t converter;
    converter.f = angle_radians;
    if ((nk_i64_t)converter.u == negative_zero) result = angle;
    return result;
}

/** Cosine of @p angle_radians: Cody-Waite reduction around π/2 and an Estrin polynomial. */
NUMKONG_INLINE nk_f64_t nk_cos_f64_serial_(nk_f64_t const angle_radians) {

    // Constants for argument reduction
    nk_f64_t const pi_high_half = 3.141592653589793116 * 0.5;              // High-digits part of π
    nk_f64_t const pi_low_half = 1.2246467991473532072e-16 * 0.5;          // Low-digits part of π
    nk_f64_t const pi_reciprocal = 0.318309886183790671537767526745028724; // 1/π

    // Polynomial coefficients for sine/cosine approximation (minimax polynomial)
    nk_f64_t const coeff_0 = +0.00833333333333332974823815;
    nk_f64_t const coeff_1 = -0.000198412698412696162806809;
    nk_f64_t const coeff_2 = +2.75573192239198747630416e-06;
    nk_f64_t const coeff_3 = -2.50521083763502045810755e-08;
    nk_f64_t const coeff_4 = +1.60590430605664501629054e-10;
    nk_f64_t const coeff_5 = -7.64712219118158833288484e-13;
    nk_f64_t const coeff_6 = +2.81009972710863200091251e-15;
    nk_f64_t const coeff_7 = -7.97255955009037868891952e-18;
    nk_f64_t const coeff_8 = -0.166666666666666657414808;

    // Compute (multiple_of_pi) = 2 * round(angle / π - 0.5) + 1
    nk_f64_t const quotient = angle_radians * pi_reciprocal - 0.5;
    int const multiple_of_pi = 2 * (int)(quotient < 0 ? quotient - 0.5 : quotient + 0.5) + 1;

    // Reduce the angle to: (angle - (multiple_of_pi * π)) in [-π/2, π/2]
    nk_f64_t angle = angle_radians;
    angle = angle - (multiple_of_pi * pi_high_half);
    angle = angle - (multiple_of_pi * pi_low_half);
    if ((multiple_of_pi & 2) == 0) angle = -angle;
    nk_f64_t const angle_squared = angle * angle;
    nk_f64_t const angle_cubed = angle * angle_squared;
    nk_f64_t const angle_quartic = angle_squared * angle_squared;
    nk_f64_t const angle_octic = angle_quartic * angle_quartic;

    // Compute higher-degree polynomial terms using FMA
    nk_f64_t const poly_67 = nk_fma_f64_serial_(angle_squared, coeff_7, coeff_6);
    nk_f64_t const poly_45 = nk_fma_f64_serial_(angle_squared, coeff_5, coeff_4);
    nk_f64_t const poly_4567 = nk_fma_f64_serial_(angle_quartic, poly_67, poly_45);

    // Compute lower-degree polynomial terms using FMA
    nk_f64_t const poly_23 = nk_fma_f64_serial_(angle_squared, coeff_3, coeff_2);
    nk_f64_t const poly_01 = nk_fma_f64_serial_(angle_squared, coeff_1, coeff_0);
    nk_f64_t const poly_0123 = nk_fma_f64_serial_(angle_quartic, poly_23, poly_01);

    // Combine polynomial terms using FMA
    nk_f64_t result = nk_fma_f64_serial_(angle_octic, poly_4567, poly_0123);
    result = nk_fma_f64_serial_(result, angle_squared, coeff_8);
    result = nk_fma_f64_serial_(result, angle_cubed, angle);
    return result;
}

/** Arctangent of @p input: reciprocal folding into [0, 1] and a degree-19 polynomial in x². */
NUMKONG_INLINE nk_f64_t nk_atan_f64_serial_(nk_f64_t const input) {
    // Polynomial coefficients for atan approximation
    nk_f64_t const coeff_19 = -1.88796008463073496563746e-05;
    nk_f64_t const coeff_18 = +0.000209850076645816976906797;
    nk_f64_t const coeff_17 = -0.00110611831486672482563471;
    nk_f64_t const coeff_16 = +0.00370026744188713119232403;
    nk_f64_t const coeff_15 = -0.00889896195887655491740809;
    nk_f64_t const coeff_14 = +0.016599329773529201970117;
    nk_f64_t const coeff_13 = -0.0254517624932312641616861;
    nk_f64_t const coeff_12 = +0.0337852580001353069993897;
    nk_f64_t const coeff_11 = -0.0407629191276836500001934;
    nk_f64_t const coeff_10 = +0.0466667150077840625632675;
    nk_f64_t const coeff_9 = -0.0523674852303482457616113;
    nk_f64_t const coeff_8 = +0.0587666392926673580854313;
    nk_f64_t const coeff_7 = -0.0666573579361080525984562;
    nk_f64_t const coeff_6 = +0.0769219538311769618355029;
    nk_f64_t const coeff_5 = -0.090908995008245008229153;
    nk_f64_t const coeff_4 = +0.111111105648261418443745;
    nk_f64_t const coeff_3 = -0.14285714266771329383765;
    nk_f64_t const coeff_2 = +0.199999999996591265594148;
    nk_f64_t const coeff_1 = -0.333333333333311110369124;

    // Quadrant adjustment
    int quadrant = 0;
    nk_f64_t value = input;
    if (value < 0) value = -value, quadrant |= 2;
    if (value > 1) value = 1.0 / value, quadrant |= 1;
    nk_f64_t const value_squared = value * value;
    nk_f64_t const value_cubed = value * value_squared;

    // Polynomial evaluation using FMA for improved precision
    nk_f64_t polynomial = coeff_19;
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_18);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_17);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_16);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_15);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_14);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_13);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_12);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_11);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_10);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_9);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_8);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_7);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_6);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_5);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_4);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_3);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_2);
    polynomial = nk_fma_f64_serial_(polynomial, value_squared, coeff_1);

    // Adjust for quadrant
    nk_f64_t const pi_half = 1.5707963267948966; // π/2
    nk_f64_t result = nk_fma_f64_serial_(polynomial, value_cubed, value);
    if (quadrant & 1) result = pi_half - result;
    if (quadrant & 2) result = -result;

    return result;
}

/** Four-quadrant arctangent of @p y_input / @p x_input, with IEEE signed zeros and infinities. */
NUMKONG_INLINE nk_f64_t nk_atan2_f64_serial_(nk_f64_t const y_input, nk_f64_t const x_input) {
    // Polynomial coefficients for atan2 approximation
    nk_f64_t const coeff_19 = -1.88796008463073496563746e-05;
    nk_f64_t const coeff_18 = +0.000209850076645816976906797;
    nk_f64_t const coeff_17 = -0.00110611831486672482563471;
    nk_f64_t const coeff_16 = +0.00370026744188713119232403;
    nk_f64_t const coeff_15 = -0.00889896195887655491740809;
    nk_f64_t const coeff_14 = +0.016599329773529201970117;
    nk_f64_t const coeff_13 = -0.0254517624932312641616861;
    nk_f64_t const coeff_12 = +0.0337852580001353069993897;
    nk_f64_t const coeff_11 = -0.0407629191276836500001934;
    nk_f64_t const coeff_10 = +0.0466667150077840625632675;
    nk_f64_t const coeff_9 = -0.0523674852303482457616113;
    nk_f64_t const coeff_8 = +0.0587666392926673580854313;
    nk_f64_t const coeff_7 = -0.0666573579361080525984562;
    nk_f64_t const coeff_6 = +0.0769219538311769618355029;
    nk_f64_t const coeff_5 = -0.090908995008245008229153;
    nk_f64_t const coeff_4 = +0.111111105648261418443745;
    nk_f64_t const coeff_3 = -0.14285714266771329383765;
    nk_f64_t const coeff_2 = +0.199999999996591265594148;
    nk_f64_t const coeff_1 = -0.333333333333311110369124;

    nk_fui64_t x_bits, y_bits;
    x_bits.f = x_input, y_bits.f = y_input;
    nk_fui64_t x_abs, y_abs;
    y_abs.u = y_bits.u & 0x7FFFFFFFFFFFFFFFull;

    // Quadrant adjustment
    int quadrant = 0;
    if (x_input < 0) { x_abs.f = -x_input, quadrant = -2; }
    else { x_abs.f = x_input; }
    // Swap the absolute values into a proper fraction, the numerator below the denominator, keeping
    // `x_bits` and `y_bits` as they are for the final quadrant adjustment.
    if (y_abs.f > x_abs.f) {
        nk_f64_t const previous_x_abs = x_abs.f;
        x_abs.f = y_abs.f;
        y_abs.f = -previous_x_abs;
        quadrant += 1;
    }

    // Argument reduction
    nk_f64_t const ratio = y_abs.f / x_abs.f;
    nk_f64_t const ratio_squared = ratio * ratio;
    nk_f64_t const ratio_cubed = ratio * ratio_squared;

    // Polynomial evaluation using FMA for improved precision
    nk_f64_t polynomial = nk_fma_f64_serial_(coeff_19, ratio_squared, coeff_18);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_17);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_16);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_15);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_14);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_13);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_12);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_11);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_10);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_9);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_8);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_7);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_6);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_5);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_4);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_3);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_2);
    polynomial = nk_fma_f64_serial_(polynomial, ratio_squared, coeff_1);

    // Adjust for quadrant
    nk_f64_t const pi = 3.14159265358979323846;     // π
    nk_f64_t const pi_half = 1.5707963267948966;    // π/2
    nk_f64_t const pi_quarter = 0.7853981633974483; // π/4
    nk_u64_t const negative_zero = 0x8000000000000000ull;
    nk_u64_t const positive_infinity = 0x7FF0000000000000ull;
    nk_u64_t const negative_infinity = 0xFFF0000000000000ull;
    nk_f64_t result = nk_fma_f64_serial_(polynomial, ratio_cubed, ratio);
    result = nk_fma_f64_serial_((nk_f64_t)quadrant, pi_half, result);

    // Special cases handling using bit reinterpretation
    int const x_is_inf = (x_bits.u == positive_infinity) | (x_bits.u == negative_infinity);
    int const y_is_inf = (y_bits.u == positive_infinity) | (y_bits.u == negative_infinity);

    // Perform the sign multiplication and infer the right quadrant
    nk_fui64_t result_bits;
    result_bits.f = result;
    // Sign transfer:
    result_bits.u ^= x_bits.u & negative_zero;
    // Quadrant adjustments:
    if (x_is_inf | (x_bits.f == 0)) result_bits.f = pi_half - (x_is_inf ? (x_bits.f < 0 ? pi_half : 0) : 0);
    if (y_is_inf) result_bits.f = pi_half - (x_is_inf ? (x_bits.f < 0 ? pi_half : pi_quarter) : 0);
    if (y_bits.f == 0) result_bits.f = (x_bits.f < 0 ? pi : 0);
    if (x_is_inf | y_is_inf) result_bits.u = 0x7FF8000000000000ull;
    // Sign transfer back:
    else { result_bits.u ^= y_bits.u & negative_zero; }
    return result_bits.f;
}

#if NUMKONG_TARGET_SERIAL
NUMKONG_API nk_f32_t nk_f32_sin_serial(nk_f32_t const angle_radians) { return nk_sin_f32_serial_(angle_radians); }
NUMKONG_API nk_f32_t nk_f32_cos_serial(nk_f32_t const angle_radians) { return nk_cos_f32_serial_(angle_radians); }
NUMKONG_API nk_f32_t nk_f32_atan_serial(nk_f32_t const input) { return nk_atan_f32_serial_(input); }
NUMKONG_API nk_f32_t nk_f32_atan2_serial(nk_f32_t const y_input, nk_f32_t const x_input) {
    return nk_atan2_f32_serial_(y_input, x_input);
}
NUMKONG_API nk_f64_t nk_f64_sin_serial(nk_f64_t const angle_radians) { return nk_sin_f64_serial_(angle_radians); }
NUMKONG_API nk_f64_t nk_f64_cos_serial(nk_f64_t const angle_radians) { return nk_cos_f64_serial_(angle_radians); }
NUMKONG_API nk_f64_t nk_f64_atan_serial(nk_f64_t const input) { return nk_atan_f64_serial_(input); }
NUMKONG_API nk_f64_t nk_f64_atan2_serial(nk_f64_t const y_input, nk_f64_t const x_input) {
    return nk_atan2_f64_serial_(y_input, x_input);
}
#endif // NUMKONG_TARGET_SERIAL

/** Splits @p value into a mantissa in [1, 2) and a power of two, subnormals included; zeros,
 *  infinities and NaNs return themselves with a zero exponent. */
NUMKONG_INLINE nk_f32_t nk_split_f32_serial_(nk_f32_t value, nk_i32_t *exponent) NUMKONG_STREAMABLE_ {
    nk_fui32_t bits;
    bits.f = value;
    nk_u32_t const biased = (bits.u >> 23) & 0xFF;
    *exponent = 0;
    if (biased == 0xFF || (bits.u & 0x7FFFFFFFu) == 0) return value;
    nk_i32_t shift = 0;
    if (biased == 0) bits.f = value * 16777216.0f, shift = 24;
    *exponent = (nk_i32_t)((bits.u >> 23) & 0xFF) - 127 - shift;
    bits.u = (bits.u & 0x807FFFFFu) | 0x3F800000u;
    return bits.f;
}

/** The exponent of the largest power of two at or below the magnitude of @p value : −127 for zeros
 *  and subnormals, and 128 for infinities and NaNs. */
NUMKONG_INLINE nk_i32_t nk_f32_exponent_serial_(nk_f32_t value) NUMKONG_STREAMABLE_ {
    nk_fui32_t bits;
    bits.f = value;
    return (nk_i32_t)((bits.u >> 23) & 0xFF) - 127;
}

/** 2^exponent for exponents of normal F32 values, −126 to 127. */
NUMKONG_INLINE nk_f32_t nk_f32_power_of_two_serial_(nk_i32_t exponent) NUMKONG_STREAMABLE_ {
    nk_fui32_t bits;
    bits.u = (nk_u32_t)(exponent + 127) << 23;
    return bits.f;
}

/** @p value times two to the power of @p exponent, for any exponent, rounding once: the value's own
 *  exponent folds in first, so subnormal results never round through an intermediate. */
NUMKONG_INLINE nk_f32_t nk_scale_f32_serial_(nk_f32_t value, nk_i32_t exponent) NUMKONG_STREAMABLE_ {
    nk_i32_t own;
    nk_f32_t const unit = nk_split_f32_serial_(value, &own);
    if (unit == 0 || !nk_f32_is_finite_serial_(unit)) return unit;
    exponent = (exponent < -378 ? -378 : exponent > 381 ? 381 : exponent) + own;
    exponent = exponent < -152 ? -152 : exponent > 129 ? 129 : exponent;
    nk_i32_t const half = exponent / 2;
    nk_fui32_t low, high;
    low.u = (nk_u32_t)(half + 127) << 23, high.u = (nk_u32_t)(exponent - half + 127) << 23;
    return nk_f32_opaque_serial_(unit * low.f) * high.f;
}

/** @p value times the F32 tensor scales behind @p first and @p second, null reading as 1: their
 *  mantissas multiply and their exponents add, so the product never leaves F32's range on its own,
 *  and the power of two applies through @c nk_scale_f32_serial_, rounding once. */
NUMKONG_INLINE nk_f32_t nk_f32_tensor_scaled_serial_(nk_f32_t value, nk_f32_t const *first,
                                                     nk_f32_t const *second) NUMKONG_STREAMABLE_ {
    nk_i32_t first_exponent = 0, second_exponent = 0;
    nk_f32_t const first_mantissa = first ? nk_split_f32_serial_(*first, &first_exponent) : 1;
    nk_f32_t const second_mantissa = second ? nk_split_f32_serial_(*second, &second_exponent) : 1;
    return nk_scale_f32_serial_(value * (first_mantissa * second_mantissa), first_exponent + second_exponent);
}

/** Splits 2ˣ into a degree-7 polynomial mantissa in [2^−½, 2^½] and @p exponent = round(x), for x
 *  clamped to ±100000, so that 2ˣ = mantissa × 2^exponent past F32's range on both sides. −∞ gives
 *  a zero mantissa, and +∞ and NaN return themselves, all with a zero exponent. */
NUMKONG_INLINE nk_f32_t nk_f32_exp2_split_serial_(nk_f32_t x, nk_i32_t *exponent) NUMKONG_STREAMABLE_ {
    *exponent = 0;
    if (nk_f32_is_nan_serial_(x) || x == NUMKONG_F32_INF) return x;
    if (x == -NUMKONG_F32_INF) return 0;
    x = x < -100000.0f ? -100000.0f : x > 100000.0f ? 100000.0f : x;
    nk_i32_t const whole = (nk_i32_t)(x >= 0 ? x + 0.5f : x - 0.5f);
    nk_f32_t const reduced = x - (nk_f32_t)whole;
    nk_f32_t poly = 1.52527338e-5f;
    poly = poly * reduced + 1.54035304e-4f;
    poly = poly * reduced + 1.33335581e-3f;
    poly = poly * reduced + 9.61812910e-3f;
    poly = poly * reduced + 5.55041087e-2f;
    poly = poly * reduced + 2.40226507e-1f;
    poly = poly * reduced + 6.93147181e-1f;
    poly = poly * reduced + 1.0f;
    *exponent = whole;
    return poly;
}

/** Scalar 2ˣ, shared by sigmoid and softmax: NaN stays NaN, 128 and up give +∞, −150 and down give
 *  0, and the rest reconstruct from @c nk_f32_exp2_split_serial_ through two normal powers of two,
 *  so subnormal results round once. */
NUMKONG_INLINE nk_f32_t nk_f32_exp2_serial_(nk_f32_t x) NUMKONG_STREAMABLE_ {
    if (nk_f32_is_nan_serial_(x)) return x;
    if (x >= 128.0f) return NUMKONG_F32_INF;
    if (x <= -150.0f) return 0;
    nk_i32_t whole;
    nk_f32_t const poly = nk_f32_exp2_split_serial_(x, &whole);
    nk_i32_t const half = whole / 2;
    nk_fui32_t low, high;
    low.u = (nk_u32_t)(half + 127) << 23, high.u = (nk_u32_t)(whole - half + 127) << 23;
    return nk_f32_opaque_serial_(poly * low.f) * high.f;
}

/** 2 to the power of @p reduced + @p reduced_low, for |reduced| ≤ ½, as a head and a tail in
 *  @p low, within about 2⁻⁴⁴: a degree-11 polynomial in head-and-tail arithmetic, for
 *  classifications that one F32 exponential cannot settle. */
NUMKONG_INLINE nk_f32_t nk_f32_exp2_compensated_serial_(nk_f32_t reduced, nk_f32_t reduced_low,
                                                        nk_f32_t *low) NUMKONG_STREAMABLE_ {
    // (ln 2)ᵏ / k! as heads and tails; past k = 6 the tails fall under 2⁻⁴⁴
    nk_f32_t const heads[12] = {0x1p0f,          0x1.62e43p-1f,   0x1.ebfbep-3f,   0x1.c6b08ep-5f,
                                0x1.3b2ab6p-7f,  0x1.5d87fep-10f, 0x1.430912p-13f, 0x1.ffcbfcp-17f,
                                0x1.62c022p-20f, 0x1.b5253ep-24f, 0x1.e4cf52p-28f, 0x1.e8cac8p-32f};
    nk_f32_t const tails[7] = {
        0, -0x1.05c61p-29f, -0x1.f4e9c6p-33f, -0x1.1f6be8p-30f, 0x1.f749cep-32f, 0x1.e299ccp-36f, 0x1.f0d8fp-38f};
    nk_f32_t sum = heads[11], sum_low = 0;
    for (int degree = 10; degree >= 0; --degree) {
        nk_f32_t const product = nk_f32_opaque_serial_(sum * reduced);
        nk_f32_t const product_low = nk_fma_f32_serial_(sum, reduced, -product) +
                                     (sum * reduced_low + sum_low * reduced);
        nk_f32_t const next = nk_f32_opaque_serial_(heads[degree] + product);
        nk_f32_t const recovered = nk_f32_opaque_serial_(next - heads[degree]);
        sum_low = (nk_f32_opaque_serial_(heads[degree] - nk_f32_opaque_serial_(next - recovered)) +
                   nk_f32_opaque_serial_(product - recovered)) +
                  ((degree < 7 ? tails[degree] : 0) + product_low);
        sum = next;
    }
    nk_f32_t const head = nk_f32_opaque_serial_(sum + sum_low);
    *low = sum_low - nk_f32_opaque_serial_(head - sum);
    return head;
}

/** SwiGLU's element, the SiLU of @p gate × @p gate_scale, times @p up × @p output_scale. The gate,
 *  both scales, @p up and eᶻ's split each keep their own exponent, so no factor overflows or
 *  flushes before the one reconstruction, and eᶻ's argument carries the low parts of z and of z ×
 *  log₂e. A result past F32 is ±∞, and one inside it is finite: near FLT_MAX the products and the
 *  quotient run error-free before that classification. −∞ gates give −0 times the rest, as
 *  silu(−∞) = −0. */
NUMKONG_INLINE nk_f32_t nk_f32_swiglu_scaled_serial_(nk_f32_t gate, nk_f32_t gate_scale, nk_f32_t up,
                                                     nk_f32_t output_scale) NUMKONG_STREAMABLE_ {
    nk_f32_t const log2e_low = 1.925963033500011e-8f; // log₂e − NUMKONG_F32_LOG2E_
    nk_f32_t const scaled = gate * gate_scale;
    if (scaled == -NUMKONG_F32_INF) return nk_f32_zero_product_serial_(-up, output_scale);
    nk_i32_t gate_exponent, scale_exponent, up_exponent, output_exponent;
    nk_f32_t const gate_mantissa = nk_split_f32_serial_(gate, &gate_exponent),
                   scale_mantissa = nk_split_f32_serial_(gate_scale, &scale_exponent),
                   up_mantissa = nk_split_f32_serial_(up, &up_exponent),
                   output_mantissa = nk_split_f32_serial_(output_scale, &output_exponent);
    // Low parts matter only while eᶻ does, and the emulated FMA overflows past 2¹¹⁵
    int const moderate = scaled < 0x1p64f && scaled > -0x1p64f;
    nk_f32_t const gated = nk_f32_opaque_serial_(gate_mantissa * scale_mantissa);
    nk_f32_t const scaled_low = moderate
                                    ? nk_scale_f32_serial_(nk_fma_f32_serial_(gate_mantissa, scale_mantissa, -gated),
                                                           gate_exponent + scale_exponent)
                                    : 0;
    int const negative = scaled < 0;
    nk_f32_t const falling = negative ? scaled : -scaled, falling_low = negative ? scaled_low : -scaled_low;
    nk_f32_t const power = nk_f32_opaque_serial_(falling * NUMKONG_F32_LOG2E_);
    // Below 2⁻¹⁰²⁴ eˣ has left F32, and a correction to a clamped split could flip its sign
    nk_f32_t const power_low = moderate && power > -1024.0f
                                   ? nk_fma_f32_serial_(
                                         falling_low, NUMKONG_F32_LOG2E_,
                                         nk_fma_f32_serial_(falling, log2e_low,
                                                            nk_fma_f32_serial_(falling, NUMKONG_F32_LOG2E_, -power)))
                                   : 0;
    nk_i32_t decay_exponent;
    nk_f32_t decay = nk_f32_exp2_split_serial_(power, &decay_exponent);
    decay += decay * (power_low * NUMKONG_F32_LN2_);
    nk_f32_t const tail = nk_scale_f32_serial_(decay, decay_exponent);
    nk_f32_t const denominator = 1.0f + tail;
    nk_f32_t numerator = gated * up_mantissa * output_mantissa;
    nk_i32_t exponent = gate_exponent + scale_exponent + up_exponent + output_exponent;
    if (negative) numerator *= decay, exponent += decay_exponent;
    nk_f32_t const quotient = numerator / denominator;
    nk_i32_t quotient_exponent;
    nk_f32_t quotient_mantissa = nk_split_f32_serial_(quotient, &quotient_exponent);
    nk_i32_t total = exponent + quotient_exponent;
    // A rounded quotient can straddle FLT_MAX or the first subnormal's rounding midpoint
    int const upper = total == 127 || total == 128, lower = total == -151 || total == -150;
    if (!(upper || lower) || quotient == 0 || !nk_f32_is_finite_serial_(quotient))
        return nk_scale_f32_serial_(quotient, exponent);
    // eᶻ, the numerator and the quotient carry their errors into the classification; below
    // 2⁻¹⁰²⁴, ±∞ included, eᶻ is too small to move a result at either edge
    nk_f32_t decay_low = 0;
    nk_f32_t const decay_head = power > -1024.0f ? nk_f32_exp2_compensated_serial_(power - (nk_f32_t)decay_exponent,
                                                                                   power_low, &decay_low)
                                                 : decay;
    nk_f32_t const tail_head = nk_scale_f32_serial_(decay_head, decay_exponent),
                   tail_low = nk_scale_f32_serial_(decay_low, decay_exponent);
    nk_f32_t const compensated_denominator = nk_f32_opaque_serial_(1.0f + tail_head);
    nk_f32_t const denominator_low =
        nk_f32_opaque_serial_(nk_f32_opaque_serial_(1.0f - compensated_denominator) + tail_head) + tail_low;
    nk_f32_t product = gated, product_low = nk_fma_f32_serial_(gate_mantissa, scale_mantissa, -gated);
    nk_f32_t const factors[3] = {up_mantissa, output_mantissa, negative ? decay_head : 1.0f};
    nk_f32_t const factor_lows[3] = {0, 0, negative ? decay_low : 0};
    for (int index = 0; index != 3; ++index) {
        nk_f32_t const next = nk_f32_opaque_serial_(product * factors[index]);
        product_low = nk_fma_f32_serial_(product, factors[index], -next) +
                      (product_low * factors[index] + product * factor_lows[index]);
        product = next;
    }
    nk_f32_t const head = product / compensated_denominator;
    nk_f32_t const residual = nk_fma_f32_serial_(-head, compensated_denominator, product) + product_low -
                              head * denominator_low;
    nk_f32_t quotient_low = residual / compensated_denominator;
    nk_i32_t head_exponent;
    quotient_mantissa = nk_split_f32_serial_(head, &head_exponent);
    total = exponent + head_exponent;
    nk_fui32_t step;
    step.u = (nk_u32_t)(127 - head_exponent) << 23;
    quotient_low *= step.f;
    if (total == 128) total = 127, quotient_mantissa *= 2, quotient_low *= 2;
    if (total > 127) return quotient_mantissa * NUMKONG_F32_INF;
    nk_f32_t const magnitude = quotient_mantissa < 0 ? -quotient_mantissa : quotient_mantissa;
    nk_f32_t const magnitude_low = quotient_mantissa < 0 ? -quotient_low : quotient_low;
    if (total == -151 || total == -150) {
        // Half of 2⁻¹⁴⁹ sits at 2 × 2⁻¹⁵¹ and 1 × 2⁻¹⁵⁰, and its ties go to the even zero
        nk_fui32_t rounded;
        rounded.f = quotient_mantissa;
        rounded.u = (rounded.u & 0x80000000u) |
                    (nk_f32_opaque_serial_(magnitude - (total == -151 ? 2.0f : 1.0f)) + magnitude_low > 0);
        return rounded.f;
    }
    if (total < 127) return nk_scale_f32_serial_(quotient_mantissa + quotient_low, total);
    // The numerator meets the overflow midpoint 2¹²⁸ − 2¹⁰³ times the denominator in its own scale,
    // the denominator's low part on the other side, as the rounded quotient may have lost it
    nk_f32_t const midpoint = nk_scale_f32_serial_(1.0f, 128 - exponent),
                   midpoint_low = nk_scale_f32_serial_(1.0f, 103 - exponent);
    nk_f32_t const product_magnitude = product < 0 ? -product : product;
    nk_f32_t const product_magnitude_low = product < 0 ? -product_low : product_low;
    nk_f32_t const excess = nk_f32_opaque_serial_(
                                nk_fma_f32_serial_(-midpoint, compensated_denominator, product_magnitude) +
                                midpoint_low * compensated_denominator) +
                            product_magnitude_low;
    // A bound rounded to zero is still positive above the denominator's 1, and zero only when z < 0
    nk_f32_t const bound = midpoint * denominator_low - midpoint_low * denominator_low;
    if (excess > bound || (excess == bound && (bound != 0 || negative))) return quotient_mantissa * NUMKONG_F32_INF;
    // Under the midpoint, a quotient that still rounds to 2¹²⁸ is FLT_MAX
    nk_f32_t const rounded = nk_scale_f32_serial_(quotient_mantissa + quotient_low, 127);
    return nk_f32_is_finite_serial_(rounded) ? rounded : quotient_mantissa < 0 ? -0x1.fffffep127f : 0x1.fffffep127f;
}

#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_SCALAR_SERIAL_H
