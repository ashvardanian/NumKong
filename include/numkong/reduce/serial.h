/**
 *  @file include/numkong/reduce/serial.h
 *  @author Ash Vardanian
 *  @date February 11, 2026
 *  @brief Serial fallbacks for the redesigned reduction API, moments and minmax.
 *
 *  @sa c/numkong/reduce.h
 *
 *  Provides serial (non-SIMD) implementations of:
 *  - @c nk_reduce_moments_*_serial — sum + sum-of-squares in one pass
 *  - @c nk_reduce_minmax_*_serial — min + max with indices in one pass
 */
#ifndef NUMKONG_REDUCE_SERIAL_H
#define NUMKONG_REDUCE_SERIAL_H

#include "numkong/types.h"         // `nk_i8_t`
#include "numkong/cast/serial.h"   // `nk_f16_to_f32_serial_`
#include "numkong/scalar/serial.h" // `nk_saturating_add_u64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  GCC inlines a helper only into callers whose targets include its own, so serial code builds at
 *  the Armv8-A floor. */
#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

NUMKONG_INLINE nk_f64_t nk_reduce_sum_f64_serial_(nk_f64_t const *values, nk_f64_t const *compensations, int count) {
    nk_f64_t running_sum = 0, accumulated_error = 0;
    for (int i = 0; i < count; i++) {
        // TwoSum: fold in values[i]
        nk_f64_t tentative_sum = running_sum + values[i];
        nk_f64_t virtual_addend = tentative_sum - running_sum;
        accumulated_error += (running_sum - (tentative_sum - virtual_addend)) + (values[i] - virtual_addend);
        running_sum = tentative_sum;
        // TwoSum: fold in compensations[i], which overflow can turn NaN while values[i] stays ±∞
        nk_f64_t const compensation = compensations[i] == compensations[i] ? compensations[i] : 0;
        tentative_sum = running_sum + compensation;
        virtual_addend = tentative_sum - running_sum;
        accumulated_error += (running_sum - (tentative_sum - virtual_addend)) + (compensation - virtual_addend);
        running_sum = tentative_sum;
    }
    return nk_f64_compensated_sum_(running_sum, accumulated_error);
}

/** First index holding @p value, or @c NUMKONG_SIZE_MAX. Minmax kernels call it only for a side
 *  still at its infinite sentinel, which nothing but that infinity and NaNs leave in place. */
NUMKONG_INLINE nk_size_t nk_reduce_find_f32_serial_(nk_f32_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_f32_t value) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_f32_t element;
        nk_copy_bytes_(&element, source + i * stride, sizeof(element));
        if (element == value) return i;
    }
    return NUMKONG_SIZE_MAX;
}

/** First index holding @p value, or @c NUMKONG_SIZE_MAX, for the f64 minmax kernels. */
NUMKONG_INLINE nk_size_t nk_reduce_find_f64_serial_(nk_f64_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_f64_t value) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_f64_t element;
        nk_copy_bytes_(&element, source + i * stride, sizeof(element));
        if (element == value) return i;
    }
    return NUMKONG_SIZE_MAX;
}

/** Extract n-th nibble (n=0: low, n=1: high) — branchless. */
NUMKONG_CONSTEXPR nk_u8_t nk_get_u4x2_serial_(nk_u4x2_t byte_val, int n) { return (byte_val >> ((n & 1) * 4)) & 0x0F; }
NUMKONG_CONSTEXPR nk_i8_t nk_get_i4x2_serial_(nk_i4x2_t byte_val, int n) {
    nk_u8_t nibble = (byte_val >> ((n & 1) * 4)) & 0x0F;
    return (nk_i8_t)((nibble ^ 8) - 8);
}

/** E4M3: NaN when (raw & 0x7F) == 0x7F (two NaN values: 0x7F, 0xFF). */
NUMKONG_CONSTEXPR int nk_is_nan_e4m3_serial_(nk_e4m3_t x) { return (x & 0x7F) == 0x7F; }

/** E5M2: NaN when exponent=31 and mantissa!=0, i.e. (raw & 0x7F) > 0x7C. Values: 0x7D-0x7F
 *  (positive), 0xFD-0xFF (negative). Infinity = 0x7C/0xFC is not NaN. */
NUMKONG_CONSTEXPR int nk_is_nan_e5m2_serial_(nk_e5m2_t x) { return (x & 0x7F) > 0x7C; }

/** F16: NaN when (raw & 0x7FFF) > 0x7C00. */
NUMKONG_CONSTEXPR int nk_is_nan_f16_serial_(nk_f16_t x) {
    nk_fui16_t x_fui;
    x_fui.f = x;
    return (x_fui.u & 0x7FFF) > 0x7C00;
}

/** BF16: NaN when (raw & 0x7FFF) > 0x7F80. */
NUMKONG_CONSTEXPR int nk_is_nan_bf16_serial_(nk_bf16_t x) {
    nk_fui16_t x_fui;
    x_fui.bf = x;
    return (x_fui.u & 0x7FFF) > 0x7F80;
}

/** Sums F32 values @p stride apart, and their squares, in F64. */
NUMKONG_INLINE void nk_reduce_moments_strided_f32_serial_(   //
    nk_f32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f64_t *sum_ptr, nk_f64_t *sumsq_ptr) {
    nk_f64_t sum = 0, sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_f32_t value;
        nk_copy_bytes_(&value, source + i * stride, sizeof(value));
        nk_f64_t const val = value;
        sum += val, sumsq += val * val;
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums F64 values @p stride apart, and their squares, with Neumaier compensation. */
NUMKONG_INLINE void nk_reduce_moments_strided_f64_serial_(   //
    nk_f64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f64_t *sum_ptr, nk_f64_t *sumsq_ptr) {
    nk_f64_t running_sum = 0, sum_compensation = 0;
    nk_f64_t running_sumsq = 0, sumsq_compensation = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_f64_t raw;
        nk_copy_bytes_(&raw, source + i * stride, sizeof(raw));
        nk_f64_t val = raw;
        nk_f64_t tentative_sum = running_sum + val;
        if (nk_f64_abs_(running_sum) >= nk_f64_abs_(val)) sum_compensation += (running_sum - tentative_sum) + val;
        else sum_compensation += (val - tentative_sum) + running_sum;
        running_sum = tentative_sum;

        nk_f64_t squared_value = val * val;
        nk_f64_t tentative_sumsq = running_sumsq + squared_value;
        if (running_sumsq >= squared_value) sumsq_compensation += (running_sumsq - tentative_sumsq) + squared_value;
        else sumsq_compensation += (squared_value - tentative_sumsq) + running_sumsq;
        running_sumsq = tentative_sumsq;
    }
    *sum_ptr = nk_f64_compensated_sum_(running_sum, sum_compensation),
    *sumsq_ptr = nk_f64_compensated_sum_(running_sumsq, sumsq_compensation);
}

/** The compensated sum of F64 values @p stride apart, accumulated in units of 2⁶⁴, so it overflows
 *  only where the exact sum does. */
NUMKONG_INLINE nk_f64_t nk_reduce_sum_rescaled_f64_serial_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t i = 0; i != count; ++i) {
        nk_f64_t value;
        nk_copy_bytes_(&value, source + i * stride, sizeof(value));
        nk_f64_two_sum_serial_(&sum, &compensation, value * 0x1p-64);
    }
    return nk_f64_compensated_sum_(sum, compensation) * 0x1p64;
}

/** Sums I8 values @p stride apart, and their squares, in 64-bit integers. */
NUMKONG_INLINE void nk_reduce_moments_strided_i8_serial_(   //
    nk_i8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_i64_t sum = 0;
    nk_u64_t sumsq = 0;
    unsigned char const *ptr = (unsigned char const *)data;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_i64_t val = (nk_i64_t)(*(nk_i8_t const *)ptr);
        sum += val;
        sumsq += (nk_u64_t)(val * val);
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums U8 values @p stride apart, and their squares, in 64-bit integers. */
NUMKONG_INLINE void nk_reduce_moments_strided_u8_serial_(   //
    nk_u8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_u64_t sum = 0, sumsq = 0;
    unsigned char const *ptr = (unsigned char const *)data;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_u64_t val = (nk_u64_t)(*(nk_u8_t const *)ptr);
        sum += val;
        sumsq += val * val;
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums I16 values @p stride apart, and their squares, in 64-bit integers. */
NUMKONG_INLINE void nk_reduce_moments_strided_i16_serial_(   //
    nk_i16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_i64_t sum = 0;
    nk_u64_t sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_i16_t raw;
        nk_copy_bytes_(&raw, source + i * stride, sizeof(raw));
        nk_i64_t val = (nk_i64_t)raw;
        sum += val;
        sumsq += (nk_u64_t)(val * val);
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums U16 values @p stride apart, and their squares, in 64-bit integers. */
NUMKONG_INLINE void nk_reduce_moments_strided_u16_serial_(   //
    nk_u16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_u64_t sum = 0, sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_u16_t raw;
        nk_copy_bytes_(&raw, source + i * stride, sizeof(raw));
        nk_u64_t val = (nk_u64_t)raw;
        sum += val;
        sumsq += val * val;
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums I32 values @p stride apart, and their squares, saturating both at 64 bits. */
NUMKONG_INLINE void nk_reduce_moments_strided_i32_serial_(   //
    nk_i32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_u64_t sum_low = 0;
    nk_i64_t sum_high = 0;
    nk_u64_t sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_i32_t raw;
        nk_copy_bytes_(&raw, source + i * stride, sizeof(raw));
        nk_i64_t val = (nk_i64_t)raw;
        nk_u64_t product = (nk_u64_t)(val * val);
        nk_u64_t sum_before = sum_low;
        sum_low += (nk_u64_t)val;
        if (sum_low < sum_before) sum_high++;
        sum_high += (val >> 63);
        sumsq = nk_saturating_add_u64_serial_(sumsq, product);
    }
    nk_i64_t sum_low_signed = (nk_i64_t)sum_low;
    if (sum_high == (sum_low_signed >> 63)) *sum_ptr = sum_low_signed;
    else if (sum_high >= 0) *sum_ptr = NUMKONG_I64_MAX;
    else *sum_ptr = NUMKONG_I64_MIN;
    *sumsq_ptr = sumsq;
}

/** Sums U32 values @p stride apart, and their squares, saturating both at 64 bits. */
NUMKONG_INLINE void nk_reduce_moments_strided_u32_serial_(   //
    nk_u32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_u64_t sum = 0, sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_u32_t raw;
        nk_copy_bytes_(&raw, source + i * stride, sizeof(raw));
        nk_u64_t val = (nk_u64_t)raw;
        nk_u64_t product = val * val;
        sum = nk_saturating_add_u64_serial_(sum, val);
        sumsq = nk_saturating_add_u64_serial_(sumsq, product);
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums I64 values @p stride apart, and their squares, saturating both at 64 bits. */
NUMKONG_INLINE void nk_reduce_moments_strided_i64_serial_(   //
    nk_i64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_u64_t sum_low = 0;
    nk_i64_t sum_high = 0;
    nk_u64_t sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_i64_t raw;
        nk_copy_bytes_(&raw, source + i * stride, sizeof(raw));
        nk_i64_t val = raw;
        nk_i64_t product = nk_saturating_mul_i64_serial_(val, val);
        nk_u64_t unsigned_product = (nk_u64_t)product;
        sumsq = nk_saturating_add_u64_serial_(sumsq, unsigned_product);
        nk_u64_t sum_before = sum_low;
        sum_low += (nk_u64_t)val;
        if (sum_low < sum_before) sum_high++;
        sum_high += (val >> 63);
    }
    nk_i64_t sum_low_signed = (nk_i64_t)sum_low;
    if (sum_high == (sum_low_signed >> 63)) *sum_ptr = sum_low_signed;
    else if (sum_high >= 0) *sum_ptr = NUMKONG_I64_MAX;
    else *sum_ptr = NUMKONG_I64_MIN;
    *sumsq_ptr = sumsq;
}

/** Sums U64 values @p stride apart, and their squares, saturating both at 64 bits. */
NUMKONG_INLINE void nk_reduce_moments_strided_u64_serial_(   //
    nk_u64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_u64_t sum = 0, sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_u64_t raw;
        nk_copy_bytes_(&raw, source + i * stride, sizeof(raw));
        nk_u64_t val = raw;
        nk_u64_t product = nk_saturating_mul_u64_serial_(val, val);
        sum = nk_saturating_add_u64_serial_(sum, val);
        sumsq = nk_saturating_add_u64_serial_(sumsq, product);
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums F16 values @p stride apart, and their squares, in F32. */
NUMKONG_INLINE void nk_reduce_moments_strided_f16_serial_(   //
    nk_f16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_f32_t sum = 0, sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_f16_t encoded;
        nk_copy_bytes_(&encoded, source + i * stride, sizeof(encoded));
        nk_f32_t val;
        nk_f16_to_f32_serial_(&encoded, &val);
        sum += val, sumsq += val * val;
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums BF16 values @p stride apart, and their squares, in F32. */
NUMKONG_INLINE void nk_reduce_moments_strided_bf16_serial_(   //
    nk_bf16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_f32_t sum = 0, sumsq = 0;
    nk_byte_t const *source = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_bf16_t encoded;
        nk_copy_bytes_(&encoded, source + i * stride, sizeof(encoded));
        nk_f32_t val;
        nk_bf16_to_f32_serial_(&encoded, &val);
        sum += val, sumsq += val * val;
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** BF16 moments in fixed point: the sum in units of 2^-133 and the sum of squares in units of
 *  2^-266, both exact, as signed 32-bit digits whose upper halves absorb carries, plus the
 *  non-finite values seen. Sums of 2^64 values below 2^128 span 11 digits and their squares 19. */
typedef struct {
    nk_i64_t sum_digits[11];
    nk_i64_t sumsq_digits[19];
    int saw_nan;
    int saw_positive_infinity;
    int saw_negative_infinity;
} nk_reduce_bf16_fixed_moments_t;

/** Adds @p significand, shifted left by @p shift bits, to the 32-bit @p digits, or subtracts it if
 *  @p negative is set. */
NUMKONG_CONSTEXPR void nk_reduce_fixed_add_serial_(nk_i64_t *digits, nk_u64_t significand, nk_size_t shift,
                                                   int negative) {
    nk_u64_t const shifted = significand << (shift % 32);
    nk_i64_t const low = (nk_i64_t)(shifted & 0xFFFFFFFFull), high = (nk_i64_t)(shifted >> 32);
    nk_size_t const digit = shift / 32;
    if (negative) digits[digit] -= low, digits[digit + 1] -= high;
    else digits[digit] += low, digits[digit + 1] += high;
}

/** Carries @p count 32-bit @p digits, leaving all but the last in [0, 2^32) and the sign in the
 *  last. */
NUMKONG_CONSTEXPR void nk_reduce_fixed_carry_serial_(nk_i64_t *digits, nk_size_t count) {
    for (nk_size_t i = 0; i + 1 < count; ++i) {
        nk_i64_t const low = (nk_i64_t)((nk_u64_t)digits[i] & 0xFFFFFFFFull);
        digits[i + 1] += (digits[i] - low) / 4294967296ll;
        digits[i] = low;
    }
}

/** Rounds @p count 32-bit @p digits, whose unit is 2 to the power of minus @p unit_exponent, to the
 *  nearest F32, ties to even, carrying and negating them in place. */
NUMKONG_CONSTEXPR nk_f32_t nk_reduce_fixed_to_f32_serial_(nk_i64_t *digits, nk_size_t count, int unit_exponent) {
    nk_fui32_t result;
    result.u = 0;
    nk_reduce_fixed_carry_serial_(digits, count);
    if (digits[count - 1] < 0) {
        for (nk_size_t i = 0; i != count; ++i) digits[i] = -digits[i];
        nk_reduce_fixed_carry_serial_(digits, count);
        result.u = 0x80000000u;
    }
    nk_size_t top = count;
    while (top && !digits[top - 1]) --top;
    if (!top) return result.f;
    int top_bit = 32 * (int)(top - 1);
    for (nk_u64_t rest = (nk_u64_t)digits[top - 1] >> 1; rest; rest >>= 1) ++top_bit;
    if (top_bit - unit_exponent >= 128) {
        result.u |= 0x7F800000u;
        return result.f;
    }
    // The last kept bit sits 23 below the leading one, or at F32's subnormal step 2^-149.
    int const last_exponent = nk_max_of_two(top_bit - unit_exponent - 23, -149);
    int const last_bit = last_exponent + unit_exponent;
    nk_u32_t rounded = 0;
    if (last_bit <= 0) rounded = (nk_u32_t)digits[0] << -last_bit;
    else {
        for (int bit = top_bit; bit >= last_bit; --bit)
            rounded = rounded << 1 | (nk_u32_t)((nk_u64_t)digits[bit / 32] >> (bit % 32) & 1);
        int const guard_bit = last_bit - 1;
        nk_u64_t const guard = (nk_u64_t)digits[guard_bit / 32] >> (guard_bit % 32) & 1;
        nk_u64_t sticky = (nk_u64_t)digits[guard_bit / 32] & ((1ull << (guard_bit % 32)) - 1);
        for (int digit = 0; digit < guard_bit / 32; ++digit) sticky |= (nk_u64_t)digits[digit];
        rounded += (nk_u32_t)(guard & (sticky != 0 || (rounded & 1)));
    }
    nk_u32_t const bits = ((nk_u32_t)(last_exponent + 149) << 23) + rounded;
    result.u |= bits < 0x7F800000u ? bits : 0x7F800000u;
    return result.f;
}

/** Adds the BF16 value with the given @p bits, and its square, to the fixed-point @p moments. */
NUMKONG_CONSTEXPR void nk_reduce_fixed_moments_add_bf16_serial_(nk_reduce_bf16_fixed_moments_t *moments,
                                                                nk_u16_t bits) {
    nk_u32_t const exponent = (bits >> 7) & 0xFFu, mantissa = bits & 0x7Fu;
    int const negative = bits >> 15;
    if (exponent == 0xFFu) {
        if (mantissa) moments->saw_nan = 1;
        else if (negative) moments->saw_negative_infinity = 1;
        else moments->saw_positive_infinity = 1;
        return;
    }
    nk_u64_t const significand = exponent ? 0x80u | mantissa : mantissa;
    nk_size_t const shift = exponent ? exponent - 1 : 0;
    nk_reduce_fixed_add_serial_(moments->sum_digits, significand, shift, negative);
    nk_reduce_fixed_add_serial_(moments->sumsq_digits, significand * significand, 2 * shift, 0);
}

/** Carries the fixed-point @p moments, which then absorb another 2^30 values at least. */
NUMKONG_CONSTEXPR void nk_reduce_fixed_moments_carry_bf16_serial_(nk_reduce_bf16_fixed_moments_t *moments) {
    nk_reduce_fixed_carry_serial_(moments->sum_digits, 11);
    nk_reduce_fixed_carry_serial_(moments->sumsq_digits, 19);
}

/** Rounds the fixed-point @p moments into @p sum_ptr and @p sumsq_ptr, with IEEE results for the
 *  non-finite values seen. */
NUMKONG_CONSTEXPR void nk_reduce_fixed_moments_round_bf16_serial_(nk_reduce_bf16_fixed_moments_t *moments,
                                                                  nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_fui32_t sum, sumsq;
    sum.f = nk_reduce_fixed_to_f32_serial_(moments->sum_digits, 11, 133);
    sumsq.f = nk_reduce_fixed_to_f32_serial_(moments->sumsq_digits, 19, 266);
    if (moments->saw_nan || (moments->saw_positive_infinity && moments->saw_negative_infinity)) sum.u = 0x7FC00000u;
    else if (moments->saw_positive_infinity) sum.u = 0x7F800000u;
    else if (moments->saw_negative_infinity) sum.u = 0xFF800000u;
    if (moments->saw_nan) sumsq.u = 0x7FC00000u;
    else if (moments->saw_positive_infinity || moments->saw_negative_infinity) sumsq.u = 0x7F800000u;
    *sum_ptr = sum.f, *sumsq_ptr = sumsq.f;
}

/** Whether F32 moments of @p count BF16 values with the sum of squares @p sumsq kept clear of both
 *  ends of F32's range, so they need no fixed-point rescan, as a NaN one also needs none. */
NUMKONG_CONSTEXPR int nk_reduce_moments_in_range_bf16_serial_(nk_f32_t sumsq, nk_size_t count) NUMKONG_STREAMABLE_ {
    nk_fui32_t bits;
    bits.f = sumsq;
    // Up to two ulp roundings per value, as BFDOT rounds to odd, keep the true sum below 2^127;
    // testing against 2^126 leaves room for this F32 product's own rounding. Below 2^-100 a square
    // may have flushed, so the sum of squares leaves no room for squares that did.
    nk_f32_t const padding = 1 + (4.0f * (nk_f32_t)count + 256) * 0x1p-24f;
    return (sumsq >= 0x1p-100f && sumsq * padding < 0x1p126f) || (bits.u & 0x7FFFFFFFu) > 0x7F800000u;
}

/** Adds BF16 values @p stride apart, and their squares, to the fixed-point @p moments value by
 *  value, for sums F32 can't hold. */
NUMKONG_OUTLINED void nk_reduce_moments_fixed_bf16_serial_(nk_reduce_bf16_fixed_moments_t *moments, //
                                                           nk_bf16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_byte_t const *bytes = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_u16_t bits;
        nk_copy_bytes_(&bits, bytes + i * stride, sizeof(bits));
        nk_reduce_fixed_moments_add_bf16_serial_(moments, bits);
        if ((i & 0x3FFFFFFFu) == 0x3FFFFFFFu) nk_reduce_fixed_moments_carry_bf16_serial_(moments);
    }
}

/** Adds a chunk's F32 sum and sum of squares of BF16 values to the fixed-point @p moments without
 *  rounding: the sum is a multiple of 2^-133, and an in-range sum of squares one of 2^-266. */
NUMKONG_CONSTEXPR void nk_reduce_fixed_moments_add_f32_serial_(nk_reduce_bf16_fixed_moments_t *moments, nk_f32_t sum,
                                                               nk_f32_t sumsq) {
    nk_fui32_t sum_bits, sumsq_bits;
    sum_bits.f = sum, sumsq_bits.f = sumsq;
    if ((sum_bits.u & 0x7FFFFFFFu) > 0x7F800000u || (sumsq_bits.u & 0x7FFFFFFFu) > 0x7F800000u) {
        moments->saw_nan = 1;
        return;
    }
    nk_u32_t const sum_exponent = (sum_bits.u >> 23) & 0xFFu, sumsq_exponent = (sumsq_bits.u >> 23) & 0xFFu;
    nk_u64_t const sum_significand = (sum_bits.u & 0x7FFFFFu) | (sum_exponent ? 0x800000u : 0u);
    nk_u64_t const sumsq_significand = (sumsq_bits.u & 0x7FFFFFu) | (sumsq_exponent ? 0x800000u : 0u);
    // An F32 is significand times 2^(max(exponent, 1) - 150), so 2^-133 units shift by that less 17
    int const sum_shift = (int)nk_max_of_two(sum_exponent, 1u) - 17;
    nk_reduce_fixed_add_serial_(moments->sum_digits, sum_shift < 0 ? sum_significand >> -sum_shift : sum_significand,
                                sum_shift < 0 ? 0 : (nk_size_t)sum_shift, (int)(sum_bits.u >> 31));
    nk_reduce_fixed_add_serial_(moments->sumsq_digits, sumsq_significand,
                                (nk_size_t)nk_max_of_two(sumsq_exponent, 1u) + 116, 0);
}

/** Adds one chunk of @p count BF16 values to the fixed-point @p moments: its F32 @p sum and
 *  @p sumsq when they stay in range, else its values one by one in fixed point, then carries the
 *  digits, so no number of chunks overflows them. */
NUMKONG_INLINE void nk_reduce_fixed_moments_add_chunk_bf16_serial_(                  //
    nk_reduce_bf16_fixed_moments_t *moments, nk_bf16_t const *data, nk_size_t count, //
    nk_size_t stride, nk_f32_t sum, nk_f32_t sumsq) {
    if (nk_reduce_moments_in_range_bf16_serial_(sumsq, count))
        nk_reduce_fixed_moments_add_f32_serial_(moments, sum, sumsq);
    else nk_reduce_moments_fixed_bf16_serial_(moments, data, count, stride);
    nk_reduce_fixed_moments_carry_bf16_serial_(moments);
}

/** Rescans BF16 values @p stride apart in fixed point when their F32 moments in @p sum_ptr and
 *  @p sumsq_ptr may have left either end of F32's range. */
NUMKONG_INLINE void nk_reduce_moments_recompute_bf16_serial_( //
    nk_bf16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) NUMKONG_STREAMABLE_ {
    if (nk_reduce_moments_in_range_bf16_serial_(*sumsq_ptr, count)) return;
    nk_reduce_bf16_fixed_moments_t moments = {{0}, {0}, 0, 0, 0};
    nk_reduce_moments_fixed_bf16_serial_(&moments, data, count, stride);
    nk_reduce_fixed_moments_round_bf16_serial_(&moments, sum_ptr, sumsq_ptr);
}

/** Rounds the fixed-point @p moments of the @p count BF16 values @p stride apart into @p sum_ptr
 *  and @p sumsq_ptr, rescanning every value in fixed point when the F32 sums of in-range chunks add
 *  up near F32's upper end, as @c nk_reduce_moments_finish_bf16_simt_ does after the GPU blocks. */
NUMKONG_INLINE void nk_reduce_moments_finish_bf16_serial_(                           //
    nk_reduce_bf16_fixed_moments_t *moments, nk_bf16_t const *data, nk_size_t count, //
    nk_size_t stride, nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_reduce_fixed_moments_round_bf16_serial_(moments, sum_ptr, sumsq_ptr);
    // Sums of in-range chunks never fall below 2^-100, so only the upper end needs the rescan
    if (*sumsq_ptr >= 0x1p-100f) nk_reduce_moments_recompute_bf16_serial_(data, count, stride, sum_ptr, sumsq_ptr);
}

/** Sums E4M3 values @p stride apart, and their squares, in F32. */
NUMKONG_INLINE void nk_reduce_moments_strided_e4m3_serial_(   //
    nk_e4m3_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_f32_t sum = 0, sumsq = 0;
    unsigned char const *ptr = (unsigned char const *)data;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_f32_t val;
        nk_e4m3_to_f32_serial_((nk_e4m3_t const *)ptr, &val);
        sum += val, sumsq += val * val;
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums E5M2 values @p stride apart, and their squares, in F32. */
NUMKONG_INLINE void nk_reduce_moments_strided_e5m2_serial_(   //
    nk_e5m2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_f32_t sum = 0, sumsq = 0;
    unsigned char const *ptr = (unsigned char const *)data;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_f32_t val;
        nk_e5m2_to_f32_serial_((nk_e5m2_t const *)ptr, &val);
        sum += val, sumsq += val * val;
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums E2M3 values @p stride apart, and their squares, exactly in integers: E2M3 values times
 *  8 are integers, so both totals convert to F32 once. */
NUMKONG_INLINE void nk_reduce_moments_strided_e2m3_serial_(   //
    nk_e2m3_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_i64_t lifted_sum = 0, lifted_sumsq = 0;
    nk_byte_t const *ptr = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_f32_t value;
        nk_e2m3_to_f32_serial_((nk_e2m3_t const *)ptr, &value);
        nk_i64_t const lifted = (nk_i64_t)(value * 8);
        lifted_sum += lifted, lifted_sumsq += lifted * lifted;
    }
    *sum_ptr = (nk_f32_t)lifted_sum * 0.125f, *sumsq_ptr = (nk_f32_t)lifted_sumsq * 0.015625f;
}

/** Sums E2M1 nibbles in bytes @p stride apart, and their squares, exactly in integers. */
NUMKONG_INLINE void nk_reduce_moments_strided_e2m1_serial_(     //
    nk_e2m1x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_i64_t doubled_sum = 0, quadrupled_sumsq = 0; // twice every E2M1 value is an integer, so both are exact
    unsigned char const *ptr = (unsigned char const *)data;
    for (nk_size_t i = 0; i < count; ++i) {
        unsigned char byte_val = ptr[(i / 2) * stride];
        nk_i64_t doubled = nk_e2m1_nibble_to_i8x2_serial_((i & 1) ? (byte_val >> 4) : (byte_val & 0x0F));
        doubled_sum += doubled, quadrupled_sumsq += doubled * doubled;
    }
    *sum_ptr = (nk_f32_t)doubled_sum * 0.5f, *sumsq_ptr = (nk_f32_t)quadrupled_sumsq * 0.25f;
}

/** Sums E3M2 values @p stride apart, and their squares, exactly in integers: E3M2 values times
 *  16 are integers, so both totals convert to F32 once. */
NUMKONG_INLINE void nk_reduce_moments_strided_e3m2_serial_(   //
    nk_e3m2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_i64_t lifted_sum = 0, lifted_sumsq = 0;
    nk_byte_t const *ptr = (nk_byte_t const *)data;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_f32_t value;
        nk_e3m2_to_f32_serial_((nk_e3m2_t const *)ptr, &value);
        nk_i64_t const lifted = (nk_i64_t)(value * 16);
        lifted_sum += lifted, lifted_sumsq += lifted * lifted;
    }
    *sum_ptr = (nk_f32_t)lifted_sum * 0.0625f, *sumsq_ptr = (nk_f32_t)lifted_sumsq * 0x1p-8f;
}

/** Sums I4 nibble pairs in bytes @p stride apart, and their squares, in 64-bit integers. */
NUMKONG_INLINE void nk_reduce_moments_strided_i4_serial_(     //
    nk_i4x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_assert_dims_(count, nk_i4_k);
    nk_i64_t sum = 0;
    nk_u64_t sumsq = 0;
    unsigned char const *ptr = (unsigned char const *)data;
    for (nk_size_t i = 0; i < count; i += 2) {
        unsigned char byte_val = ptr[(i / 2) * stride];
        nk_i64_t low = (nk_i64_t)nk_i4x2_low_(byte_val);
        nk_i64_t high = (nk_i64_t)nk_i4x2_high_(byte_val);
        sum += low + high;
        sumsq += (nk_u64_t)(low * low) + (nk_u64_t)(high * high);
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Sums U4 nibble pairs in bytes @p stride apart, and their squares, in 64-bit integers. */
NUMKONG_INLINE void nk_reduce_moments_strided_u4_serial_(     //
    nk_u4x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_assert_dims_(count, nk_u4_k);
    nk_u64_t sum = 0, sumsq = 0;
    unsigned char const *ptr = (unsigned char const *)data;
    for (nk_size_t i = 0; i < count; i += 2) {
        unsigned char byte_val = ptr[(i / 2) * stride];
        nk_u64_t low = nk_u4x2_low_(byte_val);
        nk_u64_t high = nk_u4x2_high_(byte_val);
        sum += low + high, sumsq += low * low + high * high;
    }
    *sum_ptr = sum, *sumsq_ptr = sumsq;
}

/** Counts set bits in bytes @p stride apart, as both the sum and the sum of squares. */
NUMKONG_INLINE void nk_reduce_moments_strided_u1_serial_(     //
    nk_u1x8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_assert_dims_(count, nk_u1_k);
    nk_u64_t sum = 0;
    unsigned char const *ptr = (unsigned char const *)data;
    for (nk_size_t i = 0; i < count; i += 8) {
        unsigned char byte_val = ptr[(i / 8) * stride];
        sum += nk_u64_popcount_(byte_val);
    }
    *sum_ptr = sum, *sumsq_ptr = sum; // 0^2 = 0, 1^2 = 1, so sumsq == sum
}

/** Finds the first minimum and maximum of F32 values @p stride apart, skipping NaNs. */
NUMKONG_INLINE void nk_reduce_minmax_strided_f32_serial_(    //
    nk_f32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_f32_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_f32_t min_value = NUMKONG_F32_INF, max_value = -NUMKONG_F32_INF;
    nk_size_t min_idx = NUMKONG_SIZE_MAX, max_idx = NUMKONG_SIZE_MAX;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_f32_t val;
        nk_copy_bytes_(&val, source + i * stride, sizeof(val));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    if (min_value == NUMKONG_F32_INF) min_idx = nk_reduce_find_f32_serial_(data, count, stride, NUMKONG_F32_INF);
    if (max_value == -NUMKONG_F32_INF) max_idx = nk_reduce_find_f32_serial_(data, count, stride, -NUMKONG_F32_INF);
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of F64 values @p stride apart, skipping NaNs. */
NUMKONG_INLINE void nk_reduce_minmax_strided_f64_serial_(    //
    nk_f64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f64_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_f64_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_f64_t min_value = NUMKONG_F64_INF, max_value = -NUMKONG_F64_INF;
    nk_size_t min_idx = NUMKONG_SIZE_MAX, max_idx = NUMKONG_SIZE_MAX;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_f64_t val;
        nk_copy_bytes_(&val, source + i * stride, sizeof(val));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    if (min_value == NUMKONG_F64_INF) min_idx = nk_reduce_find_f64_serial_(data, count, stride, NUMKONG_F64_INF);
    if (max_value == -NUMKONG_F64_INF) max_idx = nk_reduce_find_f64_serial_(data, count, stride, -NUMKONG_F64_INF);
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of I8 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_i8_serial_(    //
    nk_i8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i8_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_i8_t *max_value_ptr, nk_size_t *max_index_ptr) {
    unsigned char const *ptr = (unsigned char const *)data;
    nk_i8_t min_value = NUMKONG_I8_MAX, max_value = NUMKONG_I8_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_i8_t val = *(nk_i8_t const *)ptr;
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of U8 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_u8_serial_(    //
    nk_u8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u8_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_u8_t *max_value_ptr, nk_size_t *max_index_ptr) {
    unsigned char const *ptr = (unsigned char const *)data;
    nk_u8_t min_value = NUMKONG_U8_MAX, max_value = NUMKONG_U8_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_u8_t val = *(nk_u8_t const *)ptr;
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of I16 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_i16_serial_(    //
    nk_i16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i16_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_i16_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_i16_t min_value = NUMKONG_I16_MAX, max_value = NUMKONG_I16_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_i16_t val;
        nk_copy_bytes_(&val, source + i * stride, sizeof(val));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of U16 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_u16_serial_(    //
    nk_u16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u16_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_u16_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_u16_t min_value = NUMKONG_U16_MAX, max_value = NUMKONG_U16_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_u16_t val;
        nk_copy_bytes_(&val, source + i * stride, sizeof(val));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of I32 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_i32_serial_(    //
    nk_i32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i32_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_i32_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_i32_t min_value = NUMKONG_I32_MAX, max_value = NUMKONG_I32_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_i32_t val;
        nk_copy_bytes_(&val, source + i * stride, sizeof(val));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of U32 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_u32_serial_(    //
    nk_u32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u32_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_u32_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_u32_t min_value = NUMKONG_U32_MAX, max_value = NUMKONG_U32_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_u32_t val;
        nk_copy_bytes_(&val, source + i * stride, sizeof(val));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of I64 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_i64_serial_(    //
    nk_i64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_i64_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_i64_t min_value = NUMKONG_I64_MAX, max_value = NUMKONG_I64_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_i64_t val;
        nk_copy_bytes_(&val, source + i * stride, sizeof(val));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of U64 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_u64_serial_(    //
    nk_u64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_u64_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_u64_t min_value = NUMKONG_U64_MAX, max_value = NUMKONG_U64_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_u64_t val;
        nk_copy_bytes_(&val, source + i * stride, sizeof(val));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of F16 values @p stride apart, skipping NaNs. */
NUMKONG_INLINE void nk_reduce_minmax_strided_f16_serial_(    //
    nk_f16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f16_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_f16_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_f16_t min_value = NUMKONG_F16_MAX, max_value = NUMKONG_F16_MIN;
    nk_size_t min_idx = NUMKONG_SIZE_MAX, max_idx = NUMKONG_SIZE_MAX;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_f16_t raw_value;
        nk_copy_bytes_(&raw_value, source + i * stride, sizeof(raw_value));
        if (nk_is_nan_f16_serial_(raw_value)) continue;
        if (min_idx == NUMKONG_SIZE_MAX || nk_order_f16_serial_(raw_value, min_value) < 0)
            min_value = raw_value, min_idx = i;
        if (max_idx == NUMKONG_SIZE_MAX || nk_order_f16_serial_(raw_value, max_value) > 0)
            max_value = raw_value, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of BF16 values @p stride apart, skipping NaNs. */
NUMKONG_INLINE void nk_reduce_minmax_strided_bf16_serial_(    //
    nk_bf16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_bf16_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_bf16_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_byte_t const *source = (nk_byte_t const *)data;
    nk_bf16_t min_value = NUMKONG_BF16_MAX, max_value = NUMKONG_BF16_MIN;
    nk_size_t min_idx = NUMKONG_SIZE_MAX, max_idx = NUMKONG_SIZE_MAX;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_bf16_t raw_value;
        nk_copy_bytes_(&raw_value, source + i * stride, sizeof(raw_value));
        if (nk_is_nan_bf16_serial_(raw_value)) continue;
        if (min_idx == NUMKONG_SIZE_MAX || nk_order_bf16_serial_(raw_value, min_value) < 0)
            min_value = raw_value, min_idx = i;
        if (max_idx == NUMKONG_SIZE_MAX || nk_order_bf16_serial_(raw_value, max_value) > 0)
            max_value = raw_value, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of E4M3 values @p stride apart, skipping NaNs. */
NUMKONG_INLINE void nk_reduce_minmax_strided_e4m3_serial_(    //
    nk_e4m3_t const *data, nk_size_t count, nk_size_t stride, //
    nk_e4m3_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_e4m3_t *max_value_ptr, nk_size_t *max_index_ptr) {
    unsigned char const *ptr = (unsigned char const *)data;
    nk_e4m3_t min_value = NUMKONG_E4M3_MAX, max_value = NUMKONG_E4M3_MIN;
    nk_size_t min_idx = NUMKONG_SIZE_MAX, max_idx = NUMKONG_SIZE_MAX;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_e4m3_t raw_value = *(nk_e4m3_t const *)ptr;
        if (nk_is_nan_e4m3_serial_(raw_value)) continue;
        if (min_idx == NUMKONG_SIZE_MAX || nk_order_e4m3_serial_(raw_value, min_value) < 0)
            min_value = raw_value, min_idx = i;
        if (max_idx == NUMKONG_SIZE_MAX || nk_order_e4m3_serial_(raw_value, max_value) > 0)
            max_value = raw_value, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of E5M2 values @p stride apart, skipping NaNs. */
NUMKONG_INLINE void nk_reduce_minmax_strided_e5m2_serial_(    //
    nk_e5m2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_e5m2_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_e5m2_t *max_value_ptr, nk_size_t *max_index_ptr) {
    unsigned char const *ptr = (unsigned char const *)data;
    nk_e5m2_t min_value = NUMKONG_E5M2_MAX, max_value = NUMKONG_E5M2_MIN;
    nk_size_t min_idx = NUMKONG_SIZE_MAX, max_idx = NUMKONG_SIZE_MAX;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_e5m2_t raw_value = *(nk_e5m2_t const *)ptr;
        if (nk_is_nan_e5m2_serial_(raw_value)) continue;
        if (min_idx == NUMKONG_SIZE_MAX || nk_order_e5m2_serial_(raw_value, min_value) < 0)
            min_value = raw_value, min_idx = i;
        if (max_idx == NUMKONG_SIZE_MAX || nk_order_e5m2_serial_(raw_value, max_value) > 0)
            max_value = raw_value, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of E2M3 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_e2m3_serial_(    //
    nk_e2m3_t const *data, nk_size_t count, nk_size_t stride, //
    nk_e2m3_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_e2m3_t *max_value_ptr, nk_size_t *max_index_ptr) {
    unsigned char const *ptr = (unsigned char const *)data;
    nk_e2m3_t min_value = NUMKONG_E2M3_MAX, max_value = NUMKONG_E2M3_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_e2m3_t raw_value = *(nk_e2m3_t const *)ptr;
        if (nk_order_e2m3_serial_(raw_value, min_value) < 0) min_value = raw_value, min_idx = i;
        if (nk_order_e2m3_serial_(raw_value, max_value) > 0) max_value = raw_value, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of E3M2 values @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_e3m2_serial_(    //
    nk_e3m2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_e3m2_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_e3m2_t *max_value_ptr, nk_size_t *max_index_ptr) {
    unsigned char const *ptr = (unsigned char const *)data;
    nk_e3m2_t min_value = NUMKONG_E3M2_MAX, max_value = NUMKONG_E3M2_MIN;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i, ptr += stride) {
        nk_e3m2_t raw_value = *(nk_e3m2_t const *)ptr;
        if (nk_order_e3m2_serial_(raw_value, min_value) < 0) min_value = raw_value, min_idx = i;
        if (nk_order_e3m2_serial_(raw_value, max_value) > 0) max_value = raw_value, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of I4 nibbles in bytes @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_i4_serial_(      //
    nk_i4x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i8_t *min_value_ptr, nk_size_t *min_index_ptr,         //
    nk_i8_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_assert_dims_(count, nk_i4_k);
    unsigned char const *ptr = (unsigned char const *)data;
    nk_i8_t min_value = 7, max_value = -8; // i4 range: -8 to 7
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_size_t byte_idx = i / 2;
        unsigned char byte_val = ptr[byte_idx * stride];
        nk_i8_t val = nk_get_i4x2_serial_(byte_val, (int)(i & 1));
        if (val < min_value) min_value = val, min_idx = i;
        if (val > max_value) max_value = val, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first minimum and maximum of U4 nibbles in bytes @p stride apart. */
NUMKONG_INLINE void nk_reduce_minmax_strided_u4_serial_(      //
    nk_u4x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u8_t *min_value_ptr, nk_size_t *min_index_ptr,         //
    nk_u8_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_assert_dims_(count, nk_u4_k);
    unsigned char const *ptr = (unsigned char const *)data;
    nk_u8_t min_value = 15, max_value = 0; // u4 range: 0 to 15
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_size_t byte_idx = i / 2;
        unsigned char byte_val = ptr[byte_idx * stride];
        nk_u8_t nibble = nk_get_u4x2_serial_(byte_val, (int)(i & 1));
        if (nibble < min_value) min_value = nibble, min_idx = i;
        if (nibble > max_value) max_value = nibble, max_idx = i;
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

/** Finds the first clear and set bits in bytes @p stride apart, stopping once both appear. */
NUMKONG_INLINE void nk_reduce_minmax_strided_u1_serial_(      //
    nk_u1x8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u8_t *min_value_ptr, nk_size_t *min_index_ptr,         //
    nk_u8_t *max_value_ptr, nk_size_t *max_index_ptr) {
    nk_assert_dims_(count, nk_u1_k);
    unsigned char const *ptr = (unsigned char const *)data;
    nk_u8_t min_value = 1, max_value = 0;
    nk_size_t min_idx = count ? 0 : NUMKONG_SIZE_MAX, max_idx = min_idx;
    for (nk_size_t i = 0; i < count; ++i) {
        nk_size_t byte_idx = i / 8;
        unsigned char byte_val = ptr[byte_idx * stride];
        nk_u8_t bit = (byte_val >> (i % 8)) & 1;
        if (bit < min_value) {
            min_value = bit;
            min_idx = i;
            if (min_value == 0 && max_value == 1) {
                *min_value_ptr = min_value, *min_index_ptr = min_idx;
                *max_value_ptr = max_value, *max_index_ptr = max_idx;
                return;
            }
        }
        if (bit > max_value) {
            max_value = bit;
            max_idx = i;
            if (min_value == 0 && max_value == 1) {
                *min_value_ptr = min_value, *min_index_ptr = min_idx;
                *max_value_ptr = max_value, *max_index_ptr = max_idx;
                return;
            }
        }
    }
    *min_value_ptr = min_value, *min_index_ptr = min_idx;
    *max_value_ptr = max_value, *max_index_ptr = max_idx;
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_REDUCE

/*  Keep the serial instantiations below actually scalar, regardless of build type.
 *  See dots/serial.h for rationale. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API nk_status_t nk_reduce_moments_f32_serial(        //
    nk_f32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f64_t *sum_ptr, nk_f64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_f32_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_f64_serial(        //
    nk_f64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f64_t *sum_ptr, nk_f64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_f64_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    if (!nk_f64_is_finite_serial_(*sum_ptr)) *sum_ptr = nk_reduce_sum_rescaled_f64_serial_(data, count, stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_i8_serial(        //
    nk_i8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_i8_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_u8_serial(        //
    nk_u8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_u8_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_i16_serial(        //
    nk_i16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_i16_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_u16_serial(        //
    nk_u16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_u16_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_i32_serial(        //
    nk_i32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_i32_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_u32_serial(        //
    nk_u32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_u32_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_i64_serial(        //
    nk_i64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_i64_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_u64_serial(        //
    nk_u64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_u64_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_f16_serial(        //
    nk_f16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_f16_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_bf16_serial(        //
    nk_bf16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const chunk_limit = (nk_size_t)(NUMKONG_U16_MAX + 1);
    nk_reduce_bf16_fixed_moments_t moments = {{0}, {0}, 0, 0, 0};
    for (nk_size_t start = 0; start < count; start += chunk_limit) {
        nk_bf16_t const *chunk_ptr = (nk_bf16_t const *)nk_advance_bytes_const_(data, start * stride);
        nk_size_t chunk_count = count - start < chunk_limit ? count - start : chunk_limit;
        nk_f32_t sum, sumsq;
        nk_reduce_moments_strided_bf16_serial_(chunk_ptr, chunk_count, stride, &sum, &sumsq);
        if (chunk_count == count && nk_reduce_moments_in_range_bf16_serial_(sumsq, count)) {
            *sum_ptr = sum, *sumsq_ptr = sumsq;
            return nk_success_k;
        }
        nk_reduce_fixed_moments_add_chunk_bf16_serial_(&moments, chunk_ptr, chunk_count, stride, sum, sumsq);
    }
    nk_reduce_moments_finish_bf16_serial_(&moments, data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_e4m3_serial(        //
    nk_e4m3_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_e4m3_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_e5m2_serial(        //
    nk_e5m2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_e5m2_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_e2m3_serial(        //
    nk_e2m3_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_e2m3_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_e2m1_serial(          //
    nk_e2m1x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_e2m1_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_e3m2_serial(        //
    nk_e3m2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_e3m2_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_i4_serial(          //
    nk_i4x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_i4_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_u4_serial(          //
    nk_u4x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_u4_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_u1_serial(          //
    nk_u1x8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_strided_u1_serial_(data, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_f32_serial(         //
    nk_f32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_f32_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_f32_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_f64_serial(         //
    nk_f64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f64_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_f64_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_f64_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_i8_serial(         //
    nk_i8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i8_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_i8_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_i8_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                        max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_u8_serial(         //
    nk_u8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u8_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_u8_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_u8_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                        max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_i16_serial(         //
    nk_i16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i16_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_i16_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_i16_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_u16_serial(         //
    nk_u16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u16_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_u16_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_u16_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_i32_serial(         //
    nk_i32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i32_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_i32_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_i32_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_u32_serial(         //
    nk_u32_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u32_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_u32_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_u32_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_i64_serial(         //
    nk_i64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i64_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_i64_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_i64_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_u64_serial(         //
    nk_u64_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u64_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_u64_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_u64_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_f16_serial(         //
    nk_f16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f16_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_f16_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_f16_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                         max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_bf16_serial(         //
    nk_bf16_t const *data, nk_size_t count, nk_size_t stride, //
    nk_bf16_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_bf16_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_bf16_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                          max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_e4m3_serial(         //
    nk_e4m3_t const *data, nk_size_t count, nk_size_t stride, //
    nk_e4m3_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_e4m3_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_e4m3_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                          max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_e5m2_serial(         //
    nk_e5m2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_e5m2_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_e5m2_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_e5m2_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                          max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_e2m3_serial(         //
    nk_e2m3_t const *data, nk_size_t count, nk_size_t stride, //
    nk_e2m3_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_e2m3_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_e2m3_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                          max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_e3m2_serial(         //
    nk_e3m2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_e3m2_t *min_value_ptr, nk_size_t *min_index_ptr,       //
    nk_e3m2_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_e3m2_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                          max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_i4_serial(           //
    nk_i4x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_i8_t *min_value_ptr, nk_size_t *min_index_ptr,         //
    nk_i8_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_i4_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                        max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_u4_serial(           //
    nk_u4x2_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u8_t *min_value_ptr, nk_size_t *min_index_ptr,         //
    nk_u8_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_u4_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                        max_index_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_minmax_u1_serial(           //
    nk_u1x8_t const *data, nk_size_t count, nk_size_t stride, //
    nk_u8_t *min_value_ptr, nk_size_t *min_index_ptr,         //
    nk_u8_t *max_value_ptr, nk_size_t *max_index_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_minmax_strided_u1_serial_(data, count, stride, min_value_ptr, min_index_ptr, max_value_ptr,
                                        max_index_ptr);
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_REDUCE

#endif // NUMKONG_TARGET_SERIAL

#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_REDUCE_SERIAL_H
