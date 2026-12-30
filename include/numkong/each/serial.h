/**
 *  @file include/numkong/each/serial.h
 *  @author Ash Vardanian
 *  @date October 18, 2024
 *  @brief SWAR-accelerated elementwise arithmetic for SIMD-free CPUs.
 *
 *  @sa c/numkong/each.h
 */
#ifndef NUMKONG_EACH_SERIAL_H
#define NUMKONG_EACH_SERIAL_H

#include "numkong/types.h"              // `nk_byte_t`
#include "numkong/cast/serial.h"        // `nk_f16_to_f32_serial_`
#include "numkong/reduce/serial.h"      // `nk_reduce_moments_strided_f32_serial_`
#include "numkong/scalar/serial.h"      // `nk_f32_swiglu_scaled_serial_`
#include "numkong/probability/serial.h" // `nk_f64_log_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#define nk_define_each_scale_entries_(input_type, accumulator_type, load_and_convert, convert_and_store) \
    NUMKONG_API nk_status_t nk_each_scale_##input_type##_serial(                                         \
        nk_##input_type##_t const *a, nk_size_t n, nk_##accumulator_type##_t const *alpha,               \
        nk_##accumulator_type##_t const *beta, nk_##input_type##_t *result, nk_stream_t stream) {        \
        if (stream) return nk_device_memory_mismatch_k;                                                  \
        nk_##accumulator_type##_t alpha_val = *alpha;                                                    \
        nk_##accumulator_type##_t beta_val = *beta;                                                      \
        nk_##accumulator_type##_t ai, sum;                                                               \
        for (nk_size_t i = 0; i != n; ++i) {                                                             \
            load_and_convert(a + i, &ai);                                                                \
            sum = (nk_##accumulator_type##_t)(alpha_val * ai + beta_val);                                \
            convert_and_store(&sum, result + i);                                                         \
        }                                                                                                \
        return nk_success_k;                                                                             \
    }
#define nk_define_each_add_entries_(input_type, accumulator_type, load_and_convert, convert_and_store)           \
    NUMKONG_API nk_status_t nk_each_add_##input_type##_serial(nk_##input_type##_t const *a,                      \
                                                              nk_##input_type##_t const *b, nk_size_t n,         \
                                                              nk_##input_type##_t *result, nk_stream_t stream) { \
        if (stream) return nk_device_memory_mismatch_k;                                                          \
        nk_##accumulator_type##_t ai, bi, sum;                                                                   \
        for (nk_size_t i = 0; i != n; ++i) {                                                                     \
            load_and_convert(a + i, &ai);                                                                        \
            load_and_convert(b + i, &bi);                                                                        \
            sum = ai + bi;                                                                                       \
            convert_and_store(&sum, result + i);                                                                 \
        }                                                                                                        \
        return nk_success_k;                                                                                     \
    }

#define nk_define_each_blend_entries_(input_type, accumulator_type, load_and_convert, convert_and_store)            \
    NUMKONG_API nk_status_t nk_each_blend_##input_type##_serial(                                                    \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_size_t n,                                    \
        nk_##accumulator_type##_t const *alpha, nk_##accumulator_type##_t const *beta, nk_##input_type##_t *result, \
        nk_stream_t stream) {                                                                                       \
        if (stream) return nk_device_memory_mismatch_k;                                                             \
        nk_##accumulator_type##_t alpha_val = *alpha;                                                               \
        nk_##accumulator_type##_t beta_val = *beta;                                                                 \
        nk_##accumulator_type##_t ai, bi, ai_scaled, bi_scaled, sum;                                                \
        for (nk_size_t i = 0; i != n; ++i) {                                                                        \
            load_and_convert(a + i, &ai);                                                                           \
            load_and_convert(b + i, &bi);                                                                           \
            ai_scaled = ai * alpha_val;                                                                             \
            bi_scaled = bi * beta_val;                                                                              \
            sum = ai_scaled + bi_scaled;                                                                            \
            convert_and_store(&sum, result + i);                                                                    \
        }                                                                                                           \
        return nk_success_k;                                                                                        \
    }

#define nk_define_each_fma_entries_(input_type, accumulator_type, load_and_convert, convert_and_store)              \
    NUMKONG_API nk_status_t nk_each_fma_##input_type##_serial(                                                      \
        nk_##input_type##_t const *a, nk_##input_type##_t const *b, nk_##input_type##_t const *c, nk_size_t n,      \
        nk_##accumulator_type##_t const *alpha, nk_##accumulator_type##_t const *beta, nk_##input_type##_t *result, \
        nk_stream_t stream) {                                                                                       \
        if (stream) return nk_device_memory_mismatch_k;                                                             \
        nk_##accumulator_type##_t alpha_val = *alpha;                                                               \
        nk_##accumulator_type##_t beta_val = *beta;                                                                 \
        nk_##accumulator_type##_t ai, bi, ci, abi_scaled, ci_scaled, sum;                                           \
        for (nk_size_t i = 0; i != n; ++i) {                                                                        \
            load_and_convert(a + i, &ai);                                                                           \
            load_and_convert(b + i, &bi);                                                                           \
            load_and_convert(c + i, &ci);                                                                           \
            abi_scaled = ai * bi * alpha_val;                                                                       \
            ci_scaled = ci * beta_val;                                                                              \
            sum = abi_scaled + ci_scaled;                                                                           \
            convert_and_store(&sum, result + i);                                                                    \
        }                                                                                                           \
        return nk_success_k;                                                                                        \
    }

/** A power of two to apply before squaring and again before the inverse root. */
NUMKONG_INLINE nk_f32_t nk_each_rms_scale_f32_serial_(nk_f32_t sumsq, nk_f32_t epsilon) {
    if (sumsq >= 0x1p126f) return 0x1p-96f;
    if (sumsq < 0x1p-96f && epsilon < 0x1p-96f) return 0x1p96f;
    return 1.0f;
}

/** As @c nk_each_rms_scale_f32_serial_ for F64 sums, where even the smallest positive F32 epsilon
 *  dominates an underflowed sum. */
NUMKONG_INLINE nk_f64_t nk_each_rms_scale_f64_serial_(nk_f64_t sumsq, nk_f32_t epsilon) {
    if (sumsq > 0x1p968) return 0x1p-768;
    if (sumsq < 0x1p-968 && epsilon == 0) return 0x1p768;
    return 1.0;
}

/** Sums the squares of @p count F64 values, each multiplied by @p scale first. */
NUMKONG_INLINE nk_f64_t nk_each_sumsq_f64_serial_(nk_f64_t const *data, nk_size_t count, nk_f64_t scale) {
    nk_f64_t sum = 0;
    for (nk_size_t i = 0; i != count; ++i) {
        nk_f64_t const value = data[i] * scale;
        sum += value * value;
    }
    return sum;
}

/** Splits the F64 @p inverse_rms of an F32 row into a power of two @p prescale for its values and
 *  the F32 @p factor rounded from the rest within 2⁶⁴ of one, so their F32 products scale any
 *  finite row without overflowing or flushing. The @p prescale stays one unless the inverse leaves
 *  the range of 2⁻⁶⁴ to 2⁶⁴. */
NUMKONG_INLINE void nk_each_prescale_f32_serial_(nk_f64_t inverse_rms, nk_f32_t *prescale, nk_f32_t *factor) {
    nk_fui64_t bits, power, remainder;
    bits.f = inverse_rms;
    int const exponent = (int)((bits.u >> 52) & 0x7FFu) - 1023;
    int const shift = exponent > 64 ? exponent - 64 : exponent < -64 ? exponent + 64 : 0;
    power.u = (nk_u64_t)(1023 + shift) << 52, remainder.u = (nk_u64_t)(1023 - shift) << 52;
    *prescale = (nk_f32_t)power.f, *factor = (nk_f32_t)(inverse_rms * remainder.f);
}

/** Everything one RMSNorm launch on the SIMT cores shares, passed by value as the kernels' only
 *  argument. Host code fills it, so a caller launching the kernels through its own loader needs no
 *  GPU header to plan one. A block-scaled @c y also names its block scales, their row stride in
 *  bytes, and its tensor scale. */
typedef struct {
    unsigned char const *x;
    nk_f32_t const *gamma;
    unsigned char *y;
    nk_size_t groups;
    nk_size_t columns;
    nk_size_t vectors;
    nk_size_t x_stride;
    nk_size_t y_stride;
    nk_f32_t epsilon;
    nk_byte_t *y_scales;
    nk_size_t y_scales_stride;
    nk_f32_t *y_tensor_scale;
} nk_each_rmsnorm_arguments_t;

/** 2ˣ in F64 for x in [−1022, 1000], through the F32 exponential's polynomial on the fraction and
 *  the whole power in the exponent bits, accurate to F32. */
NUMKONG_INLINE nk_f64_t nk_each_exp2_f64_serial_(nk_f64_t x) {
    nk_f64_t const whole = (nk_f64_t)(nk_i64_t)(x >= 0 ? x + 0.5 : x - 0.5);
    nk_f64_t const reduced = x - whole;
    nk_f64_t poly = 1.52527338e-5;
    poly = poly * reduced + 1.54035304e-4;
    poly = poly * reduced + 1.33335581e-3;
    poly = poly * reduced + 9.61812910e-3;
    poly = poly * reduced + 5.55041087e-2;
    poly = poly * reduced + 2.40226507e-1;
    poly = poly * reduced + 6.93147181e-1;
    poly = poly * reduced + 1.0;
    nk_fui64_t power;
    power.u = (nk_u64_t)((nk_i64_t)whole + 1023) << 52;
    return poly * power.f;
}

/** The SwiGLU gradients of one element: t × silu(z) into @p up_gradient, and t × @p up ×
 *  @p gate_scale × silu′(z) into @p gate_gradient, where z = @p gate_scale × @p gate, t is
 *  @p output_scale × @p y_gradient, silu(z) = z × σ and silu′(z) = σ × (1 + z × e⁻ᶻ × σ). Up to six
 *  F32 factors stay inside F64, so finite results never turn Inf; e⁻ᶻ clamps where no F32 product
 *  could recover, and infinite gates take silu′'s limits, 1 and −0. */
NUMKONG_INLINE void nk_each_swiglu_gradients_f32_serial_(nk_f32_t gate, nk_f32_t up, nk_f32_t y_gradient,
                                                         nk_f32_t gate_scale, nk_f32_t output_scale,
                                                         nk_f32_t *gate_gradient, nk_f32_t *up_gradient) {
    nk_f64_t const scaled_gate = (nk_f64_t)gate * gate_scale;
    nk_f64_t const power = -scaled_gate * NUMKONG_F64_LOG2E_;
    nk_f64_t const exponential = nk_each_exp2_f64_serial_(!(power >= -1022) ? -1022 : power > 1000 ? 1000 : power);
    nk_f64_t const sigmoid = 1 / (1 + exponential);
    nk_f64_t const scaled_gradient = (nk_f64_t)y_gradient * output_scale;
    nk_f64_t silu = scaled_gate * sigmoid, slope = (1 + scaled_gate * (exponential * sigmoid)) * sigmoid;
    if (scaled_gate == NUMKONG_F64_INF) slope = 1;
    if (scaled_gate == -NUMKONG_F64_INF) silu = -0.0, slope = -0.0;
    *up_gradient = (nk_f32_t)(scaled_gradient * silu);
    *gate_gradient = (nk_f32_t)(scaled_gradient * ((nk_f64_t)up * gate_scale) * slope);
}

/** Whether a vector's RMSNorm gradients stay inside F32's range through the F32 pass, which NaN
 *  fails: s, @p inverse_rms, within 2^±100, c, @p correction, within 2^90, every |γ × dy| within
 *  2^120, and times s, |γ × dy| and |x × s × c| below 2^126, with |x × s| at most @p columns.
 *  When s grows a value, the moments' absolute underflow error, up to 2⁻¹⁵⁰ per column, grows by
 *  s² in dx, so every nonzero |γ × dy| must reach 2⁻¹²⁶ × s × columns, and c must be normal unless
 *  every γ × dy is zero. */
NUMKONG_INLINE int nk_each_rmsnorm_gradients_narrow_serial_(nk_f32_t inverse_rms, nk_f32_t correction,
                                                            nk_f32_t largest_gained, nk_f32_t smallest_gained,
                                                            nk_size_t columns) {
    nk_f32_t const magnitude = correction < 0 ? -correction : correction;
    nk_f32_t const limit = inverse_rms > 1 ? 0x1p126f / inverse_rms : 0x1p126f;
    return inverse_rms >= 0x1p-100f && inverse_rms <= 0x1p100f && magnitude <= 0x1p90f && largest_gained <= 0x1p120f &&
           largest_gained <= limit && magnitude <= limit / (nk_f32_t)columns &&
           (inverse_rms <= 1 || (smallest_gained >= 0x1p-126f * inverse_rms * (nk_f32_t)columns &&
                                 (magnitude >= 0x1p-126f || smallest_gained == NUMKONG_F32_INF)));
}

/** How far to raise @p gamma_base, the power of two the gain's gradient accumulates divided by,
 *  so a vector whose |dy| reaches @p largest_gradient adds at most 2¹⁰⁰ per column: each
 *  |dy × x × s| is below |dy| × √columns. Non-finite gradients raise nothing. */
NUMKONG_INLINE nk_i32_t nk_each_rmsnorm_gradients_rebase_serial_(nk_f32_t largest_gradient, nk_size_t columns,
                                                                 nk_i32_t gamma_base) {
    nk_fui32_t bits;
    bits.f = largest_gradient;
    nk_i32_t const exponent = (nk_i32_t)((bits.u >> 23) & 0xFF) - 126;
    if (exponent > 128) return 0;
    nk_i32_t columns_exponent = 0;
    while (((nk_size_t)1 << columns_exponent) < columns) ++columns_exponent;
    nk_i32_t const raise = exponent + (nk_i32_t)nk_size_divide_round_up_((nk_size_t)columns_exponent, 2) - 100 -
                           gamma_base;
    return raise > 0 ? raise : 0;
}

/** Two to the power @p exponent, for one in [−126, 127]. */
NUMKONG_INLINE nk_f32_t nk_each_power_f32_serial_(nk_i32_t exponent) {
    nk_fui32_t bits;
    bits.u = (nk_u32_t)(exponent + 127) << 23;
    return bits.f;
}

/** Finishes one cross-entropy row from its largest logit, the sum of its exponentials relative to
 *  that logit, and its @p target's logit: the log-sum-exp, the loss formed as (maximum − target) +
 *  log Σ so neither rounds into the other, then the @p shift and the @p scale that turn each logit
 *  z into its probability, exp(z − shift) × scale. An ignored target, not below @p classes, takes
 *  precedence with a zero loss and scale; a row of −∞ logits has an infinite loss and a zero scale,
 *  NaN for a non-finite @p gradient_scale, and a NaN or +∞ log-sum-exp makes the scale NaN. */
NUMKONG_INLINE void nk_each_crossentropy_finalize_serial_(nk_f32_t maximum, nk_f32_t sum, nk_f32_t target_logit,
                                                          nk_u32_t target, nk_size_t classes, nk_f32_t gradient_scale,
                                                          nk_f32_t *loss, nk_f32_t *log_sum_exp, nk_f32_t *shift,
                                                          nk_f32_t *scale) {
    // Only a finite maximum has a meaningful sum, so ±∞ and NaN pass straight through
    nk_f64_t const log_sum = maximum - maximum == 0 ? nk_f64_log_serial_((nk_f64_t)sum) : 0;
    nk_f32_t const result = maximum - maximum == 0 ? (nk_f32_t)(maximum + log_sum) : maximum;
    nk_f32_t const undefined = result - result; // Zero for a finite log-sum-exp, NaN for ±∞ and NaN
    *log_sum_exp = result;
    *shift = undefined == 0 ? maximum : 0;
    if (target >= classes) {
        *loss = 0, *scale = 0;
        return;
    }
    *loss = maximum == -NUMKONG_F32_INF ? NUMKONG_F32_INF : (nk_f32_t)(((nk_f64_t)maximum - target_logit) + log_sum);
    *scale = undefined == 0 ? gradient_scale / sum : maximum == -NUMKONG_F32_INF ? 0.0f * gradient_scale : undefined;
}

/** @p product times two to the power of @p exponent, rounded once, except that exactly half the
 *  smallest subnormal keeps it: a cross-entropy gradient lands there when its weight and its
 *  complement round to shares their rounding cannot order, and flushing it would lose the class. */
NUMKONG_INLINE nk_f32_t nk_each_crossentropy_scale_serial_(nk_f32_t product, nk_i32_t exponent) {
    nk_i32_t own;
    nk_f32_t const unit = nk_split_f32_serial_(product, &own);
    if ((unit == 1.0f || unit == -1.0f) && exponent + own == -150) return unit * 0x1p-149f;
    return nk_scale_f32_serial_(product, exponent);
}

/** Cross-entropy gradients of a row of F32 logits at an infinite @p gradient_scale : every finite
 *  logit's is infinite even when its weight rounds to zero, so presence comes from the logits. */
NUMKONG_INLINE void nk_each_crossentropy_saturate_f32_serial_(nk_f32_t const *logits_row, nk_size_t classes,
                                                              nk_u32_t target, nk_f32_t gradient_scale,
                                                              nk_f32_t *gradient_row) {
    int finite_others = 0;
    for (nk_size_t column = 0; column != classes; ++column) {
        int const finite = logits_row[column] != -NUMKONG_F32_INF;
        finite_others |= finite && column != target;
        gradient_row[column] = finite ? gradient_scale : 0.0f * gradient_scale;
    }
    gradient_row[target] = finite_others ? -gradient_scale : 0.0f * gradient_scale;
}

/** Cross-entropy gradients of a row of BF16 logits at an infinite @p gradient_scale , as
 *  @c nk_each_crossentropy_saturate_f32_serial_ . */
NUMKONG_INLINE void nk_each_crossentropy_saturate_bf16_serial_(nk_bf16_t const *logits_row, nk_size_t classes,
                                                               nk_u32_t target, nk_f32_t gradient_scale,
                                                               nk_f32_t *gradient_row) {
    int finite_others = 0;
    for (nk_size_t column = 0; column != classes; ++column) {
        nk_f32_t logit;
        nk_bf16_to_f32_serial_(logits_row + column, &logit);
        int const finite = logit != -NUMKONG_F32_INF;
        finite_others |= finite && column != target;
        gradient_row[column] = finite ? gradient_scale : 0.0f * gradient_scale;
    }
    gradient_row[target] = finite_others ? -gradient_scale : 0.0f * gradient_scale;
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_EACH
/*  Keep the serial instantiations below actually scalar, regardless of build type: they are the
 *  dispatch floor that runs on every CPU of the architecture. See dots/serial.h. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

/* Size bias for release. Gated on NDEBUG so Debug builds keep -O0 for stepping. */
#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("s", on)
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif
#endif

#if NUMKONG_DTYPE_F64
nk_define_each_add_entries_(f64, f64, nk_assign_from_to_, nk_assign_from_to_) // nk_each_add_f64_serial
#endif
#if NUMKONG_DTYPE_F32
nk_define_each_add_entries_(f32, f32, nk_assign_from_to_, nk_assign_from_to_) // nk_each_add_f32_serial
#endif
#if NUMKONG_DTYPE_F16
nk_define_each_add_entries_(f16, f32, nk_f16_to_f32_serial_, nk_f32_to_f16_serial_) // nk_each_add_f16_serial
#endif
#if NUMKONG_DTYPE_BF16
nk_define_each_add_entries_(bf16, f32, nk_bf16_to_f32_serial_, nk_f32_to_bf16_serial_) // nk_each_add_bf16_serial
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_each_add_entries_(e4m3, f32, nk_e4m3_to_f32_serial_, nk_f32_to_e4m3_serial_) // nk_each_add_e4m3_serial
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_each_add_entries_(e5m2, f32, nk_e5m2_to_f32_serial_, nk_f32_to_e5m2_serial_) // nk_each_add_e5m2_serial
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_each_add_entries_(e2m3, f32, nk_e2m3_to_f32_serial_, nk_f32_to_e2m3_serial_) // nk_each_add_e2m3_serial
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_each_add_entries_(e3m2, f32, nk_e3m2_to_f32_serial_, nk_f32_to_e3m2_serial_) // nk_each_add_e3m2_serial
#endif
#if NUMKONG_DTYPE_I8
nk_define_each_add_entries_(i8, i64, nk_assign_from_to_, nk_i64_to_i8_serial_) // nk_each_add_i8_serial
#endif
#if NUMKONG_DTYPE_U8
nk_define_each_add_entries_(u8, i64, nk_assign_from_to_, nk_i64_to_u8_serial_) // nk_each_add_u8_serial
#endif
#if NUMKONG_DTYPE_I16
nk_define_each_add_entries_(i16, i64, nk_assign_from_to_, nk_i64_to_i16_serial_) // nk_each_add_i16_serial
#endif
#if NUMKONG_DTYPE_U16
nk_define_each_add_entries_(u16, i64, nk_assign_from_to_, nk_i64_to_u16_serial_) // nk_each_add_u16_serial
#endif
#if NUMKONG_DTYPE_I32
nk_define_each_add_entries_(i32, i64, nk_assign_from_to_, nk_i64_to_i32_serial_) // nk_each_add_i32_serial
#endif
#if NUMKONG_DTYPE_U32
nk_define_each_add_entries_(u32, i64, nk_assign_from_to_, nk_i64_to_u32_serial_) // nk_each_add_u32_serial
#endif

NUMKONG_API nk_status_t nk_each_add_i64_serial(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t i = 0; i != n; ++i) result[i] = nk_saturating_add_i64_serial_(a[i], b[i]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_u64_serial(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t i = 0; i != n; ++i) result[i] = nk_saturating_add_u64_serial_(a[i], b[i]);
    return nk_success_k;
}

#if NUMKONG_DTYPE_F64
nk_define_each_scale_entries_(f64, f64, nk_assign_from_to_, nk_assign_from_to_) // nk_each_scale_f64_serial
#endif
#if NUMKONG_DTYPE_F32
nk_define_each_scale_entries_(f32, f32, nk_assign_from_to_, nk_assign_from_to_) // nk_each_scale_f32_serial
#endif
#if NUMKONG_DTYPE_F16
nk_define_each_scale_entries_(f16, f32, nk_f16_to_f32_serial_, nk_f32_to_f16_serial_) // nk_each_scale_f16_serial
#endif
#if NUMKONG_DTYPE_BF16
nk_define_each_scale_entries_(bf16, f32, nk_bf16_to_f32_serial_, nk_f32_to_bf16_serial_) // nk_each_scale_bf16_serial
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_each_scale_entries_(e4m3, f32, nk_e4m3_to_f32_serial_, nk_f32_to_e4m3_serial_) // nk_each_scale_e4m3_serial
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_each_scale_entries_(e5m2, f32, nk_e5m2_to_f32_serial_, nk_f32_to_e5m2_serial_) // nk_each_scale_e5m2_serial
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_each_scale_entries_(e2m3, f32, nk_e2m3_to_f32_serial_, nk_f32_to_e2m3_serial_) // nk_each_scale_e2m3_serial
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_each_scale_entries_(e3m2, f32, nk_e3m2_to_f32_serial_, nk_f32_to_e3m2_serial_) // nk_each_scale_e3m2_serial
#endif
#if NUMKONG_DTYPE_I8
nk_define_each_scale_entries_(i8, f32, nk_assign_from_to_, nk_f32_to_i8_serial_) // nk_each_scale_i8_serial
#endif
#if NUMKONG_DTYPE_U8
nk_define_each_scale_entries_(u8, f32, nk_assign_from_to_, nk_f32_to_u8_serial_) // nk_each_scale_u8_serial
#endif
#if NUMKONG_DTYPE_I16
nk_define_each_scale_entries_(i16, f32, nk_assign_from_to_, nk_f32_to_i16_serial_) // nk_each_scale_i16_serial
#endif
#if NUMKONG_DTYPE_U16
nk_define_each_scale_entries_(u16, f32, nk_assign_from_to_, nk_f32_to_u16_serial_) // nk_each_scale_u16_serial
#endif
#if NUMKONG_DTYPE_I32
nk_define_each_scale_entries_(i32, f64, nk_assign_from_to_, nk_f64_to_i32_serial_) // nk_each_scale_i32_serial
#endif
#if NUMKONG_DTYPE_U32
nk_define_each_scale_entries_(u32, f64, nk_assign_from_to_, nk_f64_to_u32_serial_) // nk_each_scale_u32_serial
#endif
#if NUMKONG_DTYPE_I64
nk_define_each_scale_entries_(i64, f64, nk_f64_from_i64_, nk_f64_to_i64_serial_) // nk_each_scale_i64_serial
#endif
#if NUMKONG_DTYPE_U64
nk_define_each_scale_entries_(u64, f64, nk_f64_from_u64_, nk_f64_to_u64_serial_) // nk_each_scale_u64_serial
#endif

#if NUMKONG_DTYPE_F64
nk_define_each_blend_entries_(f64, f64, nk_assign_from_to_, nk_assign_from_to_) // nk_each_blend_f64_serial
#endif
#if NUMKONG_DTYPE_F32
nk_define_each_blend_entries_(f32, f32, nk_assign_from_to_, nk_assign_from_to_) // nk_each_blend_f32_serial
#endif
#if NUMKONG_DTYPE_F16
nk_define_each_blend_entries_(f16, f32, nk_f16_to_f32_serial_, nk_f32_to_f16_serial_) // nk_each_blend_f16_serial
#endif
#if NUMKONG_DTYPE_BF16
nk_define_each_blend_entries_(bf16, f32, nk_bf16_to_f32_serial_, nk_f32_to_bf16_serial_) // nk_each_blend_bf16_serial
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_each_blend_entries_(e4m3, f32, nk_e4m3_to_f32_serial_, nk_f32_to_e4m3_serial_) // nk_each_blend_e4m3_serial
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_each_blend_entries_(e5m2, f32, nk_e5m2_to_f32_serial_, nk_f32_to_e5m2_serial_) // nk_each_blend_e5m2_serial
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_each_blend_entries_(e2m3, f32, nk_e2m3_to_f32_serial_, nk_f32_to_e2m3_serial_) // nk_each_blend_e2m3_serial
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_each_blend_entries_(e3m2, f32, nk_e3m2_to_f32_serial_, nk_f32_to_e3m2_serial_) // nk_each_blend_e3m2_serial
#endif
#if NUMKONG_DTYPE_I8
nk_define_each_blend_entries_(i8, f32, nk_assign_from_to_, nk_f32_to_i8_serial_) // nk_each_blend_i8_serial
#endif
#if NUMKONG_DTYPE_U8
nk_define_each_blend_entries_(u8, f32, nk_assign_from_to_, nk_f32_to_u8_serial_) // nk_each_blend_u8_serial
#endif
#if NUMKONG_DTYPE_I16
nk_define_each_blend_entries_(i16, f32, nk_assign_from_to_, nk_f32_to_i16_serial_) // nk_each_blend_i16_serial
#endif
#if NUMKONG_DTYPE_U16
nk_define_each_blend_entries_(u16, f32, nk_assign_from_to_, nk_f32_to_u16_serial_) // nk_each_blend_u16_serial
#endif
#if NUMKONG_DTYPE_I32
nk_define_each_blend_entries_(i32, f64, nk_assign_from_to_, nk_f64_to_i32_serial_) // nk_each_blend_i32_serial
#endif
#if NUMKONG_DTYPE_U32
nk_define_each_blend_entries_(u32, f64, nk_assign_from_to_, nk_f64_to_u32_serial_) // nk_each_blend_u32_serial
#endif
#if NUMKONG_DTYPE_I64
nk_define_each_blend_entries_(i64, f64, nk_f64_from_i64_, nk_f64_to_i64_serial_) // nk_each_blend_i64_serial
#endif
#if NUMKONG_DTYPE_U64
nk_define_each_blend_entries_(u64, f64, nk_f64_from_u64_, nk_f64_to_u64_serial_) // nk_each_blend_u64_serial
#endif

#if NUMKONG_DTYPE_F64
nk_define_each_fma_entries_(f64, f64, nk_assign_from_to_, nk_assign_from_to_) // nk_each_fma_f64_serial
#endif
#if NUMKONG_DTYPE_F32
nk_define_each_fma_entries_(f32, f32, nk_assign_from_to_, nk_assign_from_to_) // nk_each_fma_f32_serial
#endif
#if NUMKONG_DTYPE_F16
nk_define_each_fma_entries_(f16, f32, nk_f16_to_f32_serial_, nk_f32_to_f16_serial_) // nk_each_fma_f16_serial
#endif
#if NUMKONG_DTYPE_BF16
nk_define_each_fma_entries_(bf16, f32, nk_bf16_to_f32_serial_, nk_f32_to_bf16_serial_) // nk_each_fma_bf16_serial
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_each_fma_entries_(e4m3, f32, nk_e4m3_to_f32_serial_, nk_f32_to_e4m3_serial_) // nk_each_fma_e4m3_serial
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_each_fma_entries_(e5m2, f32, nk_e5m2_to_f32_serial_, nk_f32_to_e5m2_serial_) // nk_each_fma_e5m2_serial
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_each_fma_entries_(e2m3, f32, nk_e2m3_to_f32_serial_, nk_f32_to_e2m3_serial_) // nk_each_fma_e2m3_serial
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_each_fma_entries_(e3m2, f32, nk_e3m2_to_f32_serial_, nk_f32_to_e3m2_serial_) // nk_each_fma_e3m2_serial
#endif
#if NUMKONG_DTYPE_I8
nk_define_each_fma_entries_(i8, f32, nk_assign_from_to_, nk_f32_to_i8_serial_) // nk_each_fma_i8_serial
#endif
#if NUMKONG_DTYPE_U8
nk_define_each_fma_entries_(u8, f32, nk_assign_from_to_, nk_f32_to_u8_serial_) // nk_each_fma_u8_serial
#endif
#if NUMKONG_DTYPE_I16
nk_define_each_fma_entries_(i16, f32, nk_assign_from_to_, nk_f32_to_i16_serial_) // nk_each_fma_i16_serial
#endif
#if NUMKONG_DTYPE_U16
nk_define_each_fma_entries_(u16, f32, nk_assign_from_to_, nk_f32_to_u16_serial_) // nk_each_fma_u16_serial
#endif
#if NUMKONG_DTYPE_I32
nk_define_each_fma_entries_(i32, f64, nk_assign_from_to_, nk_f64_to_i32_serial_) // nk_each_fma_i32_serial
#endif
#if NUMKONG_DTYPE_U32
nk_define_each_fma_entries_(u32, f64, nk_assign_from_to_, nk_f64_to_u32_serial_) // nk_each_fma_u32_serial
#endif
#if NUMKONG_DTYPE_I64
nk_define_each_fma_entries_(i64, f64, nk_f64_from_i64_, nk_f64_to_i64_serial_) // nk_each_fma_i64_serial
#endif
#if NUMKONG_DTYPE_U64
nk_define_each_fma_entries_(u64, f64, nk_f64_from_u64_, nk_f64_to_u64_serial_) // nk_each_fma_u64_serial
#endif

#undef nk_define_each_scale_entries_
#undef nk_define_each_add_entries_
#undef nk_define_each_blend_entries_
#undef nk_define_each_fma_entries_

NUMKONG_API nk_status_t nk_each_add_f32c_serial(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const *a_scalars = (nk_f32_t const *)a, *b_scalars = (nk_f32_t const *)b;
    nk_f32_t *result_scalars = (nk_f32_t *)result;
    for (nk_size_t i = 0; i != 2 * n; ++i) result_scalars[i] = a_scalars[i] + b_scalars[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_add_f64c_serial(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t const *a_scalars = (nk_f64_t const *)a, *b_scalars = (nk_f64_t const *)b;
    nk_f64_t *result_scalars = (nk_f64_t *)result;
    for (nk_size_t i = 0; i != 2 * n; ++i) result_scalars[i] = a_scalars[i] + b_scalars[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32c_serial(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                  nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f32_t beta_real = beta->real, beta_imag = beta->imag;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f32_t a_real = a[i].real, a_imag = a[i].imag;
        result[i].real = alpha_real * a_real - alpha_imag * a_imag + beta_real;
        result[i].imag = alpha_real * a_imag + alpha_imag * a_real + beta_imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64c_serial(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                  nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f64_t beta_real = beta->real, beta_imag = beta->imag;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f64_t a_real = a[i].real, a_imag = a[i].imag;
        result[i].real = alpha_real * a_real - alpha_imag * a_imag + beta_real;
        result[i].imag = alpha_real * a_imag + alpha_imag * a_real + beta_imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32c_serial(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                  nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f32_t beta_real = beta->real, beta_imag = beta->imag;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f32_t a_real = a[i].real, a_imag = a[i].imag;
        nk_f32_t b_real = b[i].real, b_imag = b[i].imag;
        nk_f32_t alpha_a_real = alpha_real * a_real - alpha_imag * a_imag;
        nk_f32_t alpha_a_imag = alpha_real * a_imag + alpha_imag * a_real;
        nk_f32_t beta_b_real = beta_real * b_real - beta_imag * b_imag;
        nk_f32_t beta_b_imag = beta_real * b_imag + beta_imag * b_real;
        result[i].real = alpha_a_real + beta_b_real;
        result[i].imag = alpha_a_imag + beta_b_imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64c_serial(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                  nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f64_t beta_real = beta->real, beta_imag = beta->imag;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f64_t a_real = a[i].real, a_imag = a[i].imag;
        nk_f64_t b_real = b[i].real, b_imag = b[i].imag;
        nk_f64_t alpha_a_real = alpha_real * a_real - alpha_imag * a_imag;
        nk_f64_t alpha_a_imag = alpha_real * a_imag + alpha_imag * a_real;
        nk_f64_t beta_b_real = beta_real * b_real - beta_imag * b_imag;
        nk_f64_t beta_b_imag = beta_real * b_imag + beta_imag * b_real;
        result[i].real = alpha_a_real + beta_b_real;
        result[i].imag = alpha_a_imag + beta_b_imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32c_serial(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f32_t beta_real = beta->real, beta_imag = beta->imag;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f32_t a_real = a[i].real, a_imag = a[i].imag;
        nk_f32_t b_real = b[i].real, b_imag = b[i].imag;
        nk_f32_t c_real = c[i].real, c_imag = c[i].imag;
        nk_f32_t product_real = a_real * b_real - a_imag * b_imag;
        nk_f32_t product_imag = a_real * b_imag + a_imag * b_real;
        nk_f32_t alpha_product_real = alpha_real * product_real - alpha_imag * product_imag;
        nk_f32_t alpha_product_imag = alpha_real * product_imag + alpha_imag * product_real;
        nk_f32_t beta_c_real = beta_real * c_real - beta_imag * c_imag;
        nk_f32_t beta_c_imag = beta_real * c_imag + beta_imag * c_real;
        result[i].real = alpha_product_real + beta_c_real;
        result[i].imag = alpha_product_imag + beta_c_imag;
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64c_serial(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t alpha_real = alpha->real, alpha_imag = alpha->imag;
    nk_f64_t beta_real = beta->real, beta_imag = beta->imag;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f64_t a_real = a[i].real, a_imag = a[i].imag;
        nk_f64_t b_real = b[i].real, b_imag = b[i].imag;
        nk_f64_t c_real = c[i].real, c_imag = c[i].imag;
        nk_f64_t product_real = a_real * b_real - a_imag * b_imag;
        nk_f64_t product_imag = a_real * b_imag + a_imag * b_real;
        nk_f64_t alpha_product_real = alpha_real * product_real - alpha_imag * product_imag;
        nk_f64_t alpha_product_imag = alpha_real * product_imag + alpha_imag * product_real;
        nk_f64_t beta_c_real = beta_real * c_real - beta_imag * c_imag;
        nk_f64_t beta_c_imag = beta_real * c_imag + beta_imag * c_real;
        result[i].real = alpha_product_real + beta_c_real;
        result[i].imag = alpha_product_imag + beta_c_imag;
    }
    return nk_success_k;
}

#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("", on)
#elif defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

/** SwiGLU: y = silu(gate_scale × gate) ⊙ up × output_scale, and a NULL @c up collapses it to plain
 *  SiLU, y = silu(gate_scale × gate) × output_scale. Separate gate and up pointers with their own
 *  byte row-strides let UForm's fused @b [rows,2×ffn] output pass gate = base and up = base + ffn,
 *  let other split-weight models fit without a v2, and let the FFN head's fc1 → SiLU → fc2 pass a
 *  NULL @c up. The scales fold an E4M3 descale and requantization. */
#define nk_define_each_swiglu_entries_(input_type, load_and_convert, convert_and_store)                         \
    NUMKONG_API nk_status_t nk_each_swiglu_##input_type##_serial(                                               \
        nk_##input_type##_t const *gate, nk_##input_type##_t const *up, nk_##input_type##_t *y, nk_size_t rows, \
        nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale, \
        nk_f32_t output_scale, nk_stream_t stream) {                                                            \
        if (stream) return nk_device_memory_mismatch_k;                                                         \
        for (nk_size_t row = 0; row != rows; ++row) {                                                           \
            nk_##input_type##_t const *gate_row = /**/                                                          \
                (nk_##input_type##_t const *)nk_advance_bytes_const_(gate, row * gate_stride);                  \
            nk_##input_type##_t const *up_row = /**/                                                            \
                up ? (nk_##input_type##_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;  \
            nk_##input_type##_t *y_row = /**/                                                                   \
                (nk_##input_type##_t *)nk_advance_bytes_(y, row * y_stride);                                    \
            for (nk_size_t col = 0; col != columns; ++col) {                                                    \
                nk_f32_t gate_value, up_value = 1;                                                              \
                load_and_convert(gate_row + col, &gate_value);                                                  \
                if (up_row) load_and_convert(up_row + col, &up_value);                                          \
                nk_f32_t result = nk_f32_swiglu_scaled_serial_(gate_value, gate_scale, up_value, output_scale); \
                convert_and_store(&result, y_row + col);                                                        \
            }                                                                                                   \
        }                                                                                                       \
        return nk_success_k;                                                                                    \
    }

#if NUMKONG_DTYPE_E4M3
nk_define_each_swiglu_entries_(e4m3, nk_e4m3_to_f32_serial_, nk_f32_to_e4m3_serial_)
#endif
#if NUMKONG_DTYPE_F16
nk_define_each_swiglu_entries_(f16, nk_f16_to_f32_serial_, nk_f32_to_f16_serial_)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_each_swiglu_entries_(bf16, nk_bf16_to_f32_serial_, nk_f32_to_bf16_serial_)
#endif
#if NUMKONG_DTYPE_F32
nk_define_each_swiglu_entries_(f32, nk_assign_from_to_, nk_assign_from_to_)
#endif
#undef nk_define_each_swiglu_entries_

/** RMSNorm: y = x × rsqrt(mean(x²) + epsilon) × γ, where a NULL γ means unit scale. Each row, with
 *  byte strides @c x_stride and @c y_stride, holds @c groups independent vectors of
 *  @c columns elements, each normalized separately. One group with a learned γ covers the pre,
 *  post, final and head norms, while groups = heads, columns = depth and a NULL γ give the in-place
 *  unit QK-norm over the strided sections of a fused @b [tokens,3×hidden] QKV buffer. Pass 1 sums
 *  squares in F32, where epsilon adds to their mean and the inverse root is taken. Pass 2 widens
 *  every value to F32 and multiplies it there by the inverse RMS and γ, rounding once into the
 *  output. A row whose squares leave the normal range sums them again under a power of two s,
 *  dividing s · x by √(mean((s · x)²) + s² · ε).
 *  The @c rmscast verb reads what a dot product of the output type writes, F32 or a 32-bit integer,
 *  and rounds like the cast into that type. */
#define nk_define_each_rmsnorm_entries_(verb, input_type, output_type, load_and_convert, convert_and_store)           \
    NUMKONG_API nk_status_t nk_each_##verb##_##output_type##_serial(                                                  \
        nk_##input_type##_t const *x, nk_f32_t const *gamma, nk_##output_type##_t *y, nk_size_t rows,                 \
        nk_size_t groups, nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,                \
        nk_stream_t stream) {                                                                                         \
        if (stream) return nk_device_memory_mismatch_k;                                                               \
        for (nk_size_t r = 0; r != rows; ++r) {                                                                       \
            nk_##input_type##_t const *x_row = (nk_##input_type##_t const *)nk_advance_bytes_const_(x, r * x_stride); \
            nk_##output_type##_t *y_row = (nk_##output_type##_t *)nk_advance_bytes_(y, r * y_stride);                 \
            for (nk_size_t group = 0; group != groups; ++group) {                                                     \
                nk_##input_type##_t const *group_input = x_row + group * columns;                                     \
                nk_##output_type##_t *group_output = y_row + group * columns;                                         \
                nk_f32_t sumsq = 0;                                                                                   \
                for (nk_size_t c = 0; c != columns; ++c) {                                                            \
                    nk_f32_t value;                                                                                   \
                    load_and_convert(group_input + c, &value);                                                        \
                    sumsq += value * value;                                                                           \
                }                                                                                                     \
                nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);                                 \
                if (scale != 1) {                                                                                     \
                    sumsq = 0;                                                                                        \
                    for (nk_size_t c = 0; c != columns; ++c) {                                                        \
                        nk_f32_t value;                                                                               \
                        load_and_convert(group_input + c, &value);                                                    \
                        value *= scale;                                                                               \
                        sumsq += value * value;                                                                       \
                    }                                                                                                 \
                }                                                                                                     \
                nk_f32_t const inverse_rms = nk_rsqrt_f32_serial_(sumsq / (nk_f32_t)columns +                         \
                                                                  epsilon * scale * scale);                           \
                for (nk_size_t c = 0; c != columns; ++c) {                                                            \
                    nk_f32_t value;                                                                                   \
                    load_and_convert(group_input + c, &value);                                                        \
                    nk_f32_t gamma_value = gamma ? gamma[c] : 1.0f;                                                   \
                    nk_f32_t result = value * scale * inverse_rms * gamma_value;                                      \
                    convert_and_store(&result, group_output + c);                                                     \
                }                                                                                                     \
            }                                                                                                         \
        }                                                                                                             \
        return nk_success_k;                                                                                          \
    }

#if NUMKONG_DTYPE_E4M3
nk_define_each_rmsnorm_entries_(rmsnorm, e4m3, e4m3, nk_e4m3_to_f32_serial_, nk_f32_to_e4m3_serial_)
#endif
#if NUMKONG_DTYPE_F16
nk_define_each_rmsnorm_entries_(rmsnorm, f16, f16, nk_f16_to_f32_serial_, nk_f32_to_f16_serial_)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_each_rmsnorm_entries_(rmsnorm, bf16, bf16, nk_bf16_to_f32_serial_, nk_f32_to_bf16_serial_)
nk_define_each_rmsnorm_entries_(rmscast, f32, bf16, nk_assign_from_to_, nk_f32_to_bf16_serial_)
#endif
#if NUMKONG_DTYPE_F16
nk_define_each_rmsnorm_entries_(rmscast, f32, f16, nk_assign_from_to_, nk_f32_to_f16_serial_)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_each_rmsnorm_entries_(rmscast, f32, e4m3, nk_assign_from_to_, nk_f32_to_e4m3_serial_)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_each_rmsnorm_entries_(rmscast, f32, e5m2, nk_assign_from_to_, nk_f32_to_e5m2_serial_)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_each_rmsnorm_entries_(rmscast, f32, e2m3, nk_assign_from_to_, nk_f32_to_e2m3_serial_)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_each_rmsnorm_entries_(rmscast, f32, e3m2, nk_assign_from_to_, nk_f32_to_e3m2_serial_)
#endif
#if NUMKONG_DTYPE_I8
nk_define_each_rmsnorm_entries_(rmscast, i32, i8, nk_assign_from_to_, nk_f32_to_i8_serial_)
#endif
#if NUMKONG_DTYPE_U8
nk_define_each_rmsnorm_entries_(rmscast, u32, u8, nk_assign_from_to_, nk_f32_to_u8_serial_)
#endif
#undef nk_define_each_rmsnorm_entries_

/** Generates RMSCast from F32 into the block-scaled @p output_type, the sibling of
 *  @c nk_define_each_rmsnorm_entries_ that stores per block: every vector normalizes like it, then
 *  encodes 32 values at a time through the serial cast's encoder of the type, with the codes of
 *  each row @c y_stride bytes apart, its scales that over the block's code bytes, and
 *  @p tensor_scale a field of @c y or NULL. */
#define nk_define_each_rmscast_block_scaled_entries_(output_type, tensor_scale)                                        \
    NUMKONG_API nk_status_t nk_each_rmscast_##output_type##_serial(                                                    \
        nk_f32_t const *x, nk_f32_t const *gamma, nk_##output_type##_ref_t const *y, nk_size_t rows, nk_size_t groups, \
        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {             \
        nk_block_scaled_format_t const format = nk_##output_type();                                                    \
        nk_f32_t const *tensor_scale_pointer = (tensor_scale);                                                         \
        nk_f32_t const tensor = tensor_scale_pointer ? *tensor_scale_pointer : 1.0f;                                   \
        nk_f32_t values[32];                                                                                           \
        if (stream) return nk_device_memory_mismatch_k;                                                                \
        if (columns % format.block_size || y_stride % format.block_bytes) return nk_unexpected_dimensions_k;           \
        for (nk_size_t vector = 0; vector != rows * groups; ++vector) {                                                \
            nk_size_t const row = vector / groups, first = vector % groups * columns;                                  \
            nk_f32_t const *input = (nk_f32_t const *)nk_advance_bytes_const_(x, row * x_stride) + first;              \
            nk_byte_t *codes = (nk_byte_t *)y->elements + row * y_stride;                                              \
            nk_u8_t *scales = (nk_u8_t *)y->scales + row * (y_stride / format.block_bytes);                            \
            nk_f32_t sumsq = 0;                                                                                        \
            for (nk_size_t c = 0; c != columns; ++c) sumsq += input[c] * input[c];                                     \
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);                                      \
            if (scale != 1) {                                                                                          \
                sumsq = 0;                                                                                             \
                for (nk_size_t c = 0; c != columns; ++c) {                                                             \
                    nk_f32_t const value = input[c] * scale;                                                           \
                    sumsq += value * value;                                                                            \
                }                                                                                                      \
            }                                                                                                          \
            nk_f32_t const inverse_rms = nk_rsqrt_f32_serial_(sumsq / (nk_f32_t)columns + epsilon * scale * scale);    \
            for (nk_size_t start = 0; start < columns; start += 32) {                                                  \
                nk_size_t const valid = columns - start < 32 ? columns - start : 32;                                   \
                for (nk_size_t c = 0; c != valid; ++c)                                                                 \
                    values[c] = input[start + c] * scale * inverse_rms * (gamma ? gamma[start + c] : 1.0f);            \
                nk_f32_to_##output_type##_codes_serial_(values, first + start, valid, codes, scales, tensor);          \
            }                                                                                                          \
        }                                                                                                              \
        return nk_success_k;                                                                                           \
    }

#if NUMKONG_DTYPE_NVFP4
nk_define_each_rmscast_block_scaled_entries_(nvfp4, y->tensor_scale)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_each_rmscast_block_scaled_entries_(mxfp4, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_each_rmscast_block_scaled_entries_(mxfp6e2m3, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_each_rmscast_block_scaled_entries_(mxfp6e3m2, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_each_rmscast_block_scaled_entries_(mxfp8e4m3, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_each_rmscast_block_scaled_entries_(mxfp8e5m2, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXINT8
nk_define_each_rmscast_block_scaled_entries_(mxint8, NUMKONG_NULL)
#endif
#undef nk_define_each_rmscast_block_scaled_entries_

NUMKONG_API nk_status_t nk_each_rmsnorm_f32_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *x_row = (nk_f32_t const *)nk_advance_bytes_const_(x, r * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)nk_advance_bytes_(y, r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f32_t const *group_input = x_row + group * columns;
            nk_f32_t *group_output = y_row + group * columns;
            nk_f64_t sum, sumsq;
            nk_reduce_moments_strided_f32_serial_(group_input, columns, sizeof(nk_f32_t), &sum, &sumsq);
            nk_f32_t prescale, factor;
            nk_each_prescale_f32_serial_(nk_rsqrt_f64_serial_(sumsq / (nk_f64_t)columns + epsilon), &prescale, &factor);
            for (nk_size_t c = 0; c != columns; ++c)
                group_output[c] = group_input[c] * prescale * factor * (gamma ? gamma[c] : 1.0f);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f32_serial(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f64_t const *x_row = (nk_f64_t const *)nk_advance_bytes_const_(x, r * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)nk_advance_bytes_(y, r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_f64_t const *group_input = x_row + group * columns;
            nk_f32_t *group_output = y_row + group * columns;
            nk_f64_t sumsq = nk_each_sumsq_f64_serial_(group_input, columns, 1);
            nk_f64_t const scale = nk_each_rms_scale_f64_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_f64_serial_(group_input, columns, scale);
            nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sumsq / (nk_f64_t)columns + epsilon * scale * scale);
            for (nk_size_t c = 0; c != columns; ++c) {
                nk_f64_t const result = group_input[c] * scale * inverse_rms * (gamma ? gamma[c] : 1.0);
                nk_f64_to_f32_serial_(&result, group_output + c);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_serial(nk_f32_t const *gate, nk_f32_t const *up,
                                                            nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                            nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                            nk_size_t gate_stride, nk_size_t up_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                            nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                            nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *gate_row = (nk_f32_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_f32_t const *up_row = up ? (nk_f32_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)nk_advance_bytes_(gate_gradient, row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)nk_advance_bytes_(up_gradient, row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t gate_value = gate_row[column], up_value = up_row ? up_row[column] : 1.0f;
            nk_f32_t up_result;
            nk_each_swiglu_gradients_f32_serial_(gate_value, up_value, y_gradient_row[column], gate_scale, output_scale,
                                                 gate_gradient_row + column, &up_result);
            if (up_gradient_row) up_gradient_row[column] = up_result;
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_serial(nk_f16_t const *gate, nk_f16_t const *up,
                                                            nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                            nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                            nk_size_t gate_stride, nk_size_t up_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                            nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                            nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f16_t const *gate_row = (nk_f16_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_f16_t const *up_row = up ? (nk_f16_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)nk_advance_bytes_(gate_gradient, row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)nk_advance_bytes_(up_gradient, row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t gate_value, up_value = 1.0f;
            nk_f16_to_f32_serial_(gate_row + column, &gate_value);
            if (up_row) nk_f16_to_f32_serial_(up_row + column, &up_value);
            nk_f32_t up_result;
            nk_each_swiglu_gradients_f32_serial_(gate_value, up_value, y_gradient_row[column], gate_scale, output_scale,
                                                 gate_gradient_row + column, &up_result);
            if (up_gradient_row) up_gradient_row[column] = up_result;
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_serial(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *gate_row = (nk_bf16_t const *)nk_advance_bytes_const_(gate, row * gate_stride);
        nk_bf16_t const *up_row = up ? (nk_bf16_t const *)nk_advance_bytes_const_(up, row * up_stride) : NUMKONG_NULL;
        nk_f32_t const *y_gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride);
        nk_f32_t *gate_gradient_row = (nk_f32_t *)nk_advance_bytes_(gate_gradient, row * gate_gradient_stride);
        nk_f32_t *up_gradient_row = up ? (nk_f32_t *)nk_advance_bytes_(up_gradient, row * up_gradient_stride)
                                       : NUMKONG_NULL;
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t gate_value, up_value = 1.0f;
            nk_bf16_to_f32_serial_(gate_row + column, &gate_value);
            if (up_row) nk_bf16_to_f32_serial_(up_row + column, &up_value);
            nk_f32_t up_result;
            nk_each_swiglu_gradients_f32_serial_(gate_value, up_value, y_gradient_row[column], gate_scale, output_scale,
                                                 gate_gradient_row + column, &up_result);
            if (up_gradient_row) up_gradient_row[column] = up_result;
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_serial(nk_f32_t const *x, nk_f32_t const *gamma,
                                                             nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                             nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                             nk_size_t columns, nk_size_t x_stride,
                                                             nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                             nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_i32_t gamma_base = 0;
    for (nk_size_t column = 0; gamma_gradient && column != columns; ++column) gamma_gradient[column] = 0;
    for (nk_size_t vector = 0; vector != rows * groups; ++vector) {
        nk_size_t const row = vector / groups, offset = vector % groups * columns;
        nk_f32_t const *x_values = (nk_f32_t const *)nk_advance_bytes_const_(x, row * x_stride) + offset;
        nk_f32_t const *y_gradient_values = /**/
            (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride) + offset;
        nk_f32_t *x_gradient_values = (nk_f32_t *)nk_advance_bytes_(x_gradient, row * x_gradient_stride) + offset;
        nk_f64_t sum_squares = 0, sum_products = 0;
        nk_f32_t largest_gradient = 0;
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t const value = x_values[column];
            nk_f32_t const output_gradient = y_gradient_values[column];
            nk_f32_t const magnitude = output_gradient < 0 ? -output_gradient : output_gradient;
            if (magnitude < NUMKONG_F32_INF && magnitude > largest_gradient) largest_gradient = magnitude;
            sum_squares += (nk_f64_t)value * value;
            sum_products += (nk_f64_t)(gamma ? gamma[column] : 1.0f) * output_gradient * value;
        }
        // The gain's base rises before a vector could carry its gradient past F32
        nk_i32_t const raise = gamma_gradient
                                   ? nk_each_rmsnorm_gradients_rebase_serial_(largest_gradient, columns, gamma_base)
                                   : 0;
        for (nk_size_t column = 0; raise && column != columns; ++column)
            gamma_gradient[column] *= nk_each_power_f32_serial_(-raise);
        gamma_base += raise;
        nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
        nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
        nk_f64_t const gamma_scale = nk_each_power_f32_serial_(-gamma_base);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t const value = x_values[column];
            nk_f64_t const normalized = value * inverse_rms, output_gradient = y_gradient_values[column];
            if (gamma_gradient)
                gamma_gradient[column] = (nk_f32_t)(gamma_gradient[column] +
                                                    output_gradient * normalized * gamma_scale);
            x_gradient_values[column] =
                (nk_f32_t)(((gamma ? gamma[column] : 1.0) * output_gradient - normalized * correction) * inverse_rms);
        }
    }
    for (nk_size_t column = 0; gamma_base && column != columns; ++column)
        gamma_gradient[column] *= nk_each_power_f32_serial_(gamma_base);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_serial(nk_f16_t const *x, nk_f32_t const *gamma,
                                                             nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                             nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                             nk_size_t columns, nk_size_t x_stride,
                                                             nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                             nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_i32_t gamma_base = 0;
    for (nk_size_t column = 0; gamma_gradient && column != columns; ++column) gamma_gradient[column] = 0;
    for (nk_size_t vector = 0; vector != rows * groups; ++vector) {
        nk_size_t const row = vector / groups, offset = vector % groups * columns;
        nk_f16_t const *x_values = (nk_f16_t const *)nk_advance_bytes_const_(x, row * x_stride) + offset;
        nk_f32_t const *y_gradient_values = /**/
            (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride) + offset;
        nk_f32_t *x_gradient_values = (nk_f32_t *)nk_advance_bytes_(x_gradient, row * x_gradient_stride) + offset;
        nk_f64_t sum_squares = 0, sum_products = 0;
        nk_f32_t largest_gradient = 0;
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t value;
            nk_f16_to_f32_serial_(x_values + column, &value);
            nk_f32_t const output_gradient = y_gradient_values[column];
            nk_f32_t const magnitude = output_gradient < 0 ? -output_gradient : output_gradient;
            if (magnitude < NUMKONG_F32_INF && magnitude > largest_gradient) largest_gradient = magnitude;
            sum_squares += (nk_f64_t)value * value;
            sum_products += (nk_f64_t)(gamma ? gamma[column] : 1.0f) * output_gradient * value;
        }
        // The gain's base rises before a vector could carry its gradient past F32
        nk_i32_t const raise = gamma_gradient
                                   ? nk_each_rmsnorm_gradients_rebase_serial_(largest_gradient, columns, gamma_base)
                                   : 0;
        for (nk_size_t column = 0; raise && column != columns; ++column)
            gamma_gradient[column] *= nk_each_power_f32_serial_(-raise);
        gamma_base += raise;
        nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
        nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
        nk_f64_t const gamma_scale = nk_each_power_f32_serial_(-gamma_base);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t value;
            nk_f16_to_f32_serial_(x_values + column, &value);
            nk_f64_t const normalized = value * inverse_rms, output_gradient = y_gradient_values[column];
            if (gamma_gradient)
                gamma_gradient[column] = (nk_f32_t)(gamma_gradient[column] +
                                                    output_gradient * normalized * gamma_scale);
            x_gradient_values[column] =
                (nk_f32_t)(((gamma ? gamma[column] : 1.0) * output_gradient - normalized * correction) * inverse_rms);
        }
    }
    for (nk_size_t column = 0; gamma_base && column != columns; ++column)
        gamma_gradient[column] *= nk_each_power_f32_serial_(gamma_base);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_serial(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_i32_t gamma_base = 0;
    for (nk_size_t column = 0; gamma_gradient && column != columns; ++column) gamma_gradient[column] = 0;
    for (nk_size_t vector = 0; vector != rows * groups; ++vector) {
        nk_size_t const row = vector / groups, offset = vector % groups * columns;
        nk_bf16_t const *x_values = (nk_bf16_t const *)nk_advance_bytes_const_(x, row * x_stride) + offset;
        nk_f32_t const *y_gradient_values = /**/
            (nk_f32_t const *)nk_advance_bytes_const_(y_gradient, row * y_gradient_stride) + offset;
        nk_f32_t *x_gradient_values = (nk_f32_t *)nk_advance_bytes_(x_gradient, row * x_gradient_stride) + offset;
        nk_f64_t sum_squares = 0, sum_products = 0;
        nk_f32_t largest_gradient = 0;
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t value;
            nk_bf16_to_f32_serial_(x_values + column, &value);
            nk_f32_t const output_gradient = y_gradient_values[column];
            nk_f32_t const magnitude = output_gradient < 0 ? -output_gradient : output_gradient;
            if (magnitude < NUMKONG_F32_INF && magnitude > largest_gradient) largest_gradient = magnitude;
            sum_squares += (nk_f64_t)value * value;
            sum_products += (nk_f64_t)(gamma ? gamma[column] : 1.0f) * output_gradient * value;
        }
        // The gain's base rises before a vector could carry its gradient past F32
        nk_i32_t const raise = gamma_gradient
                                   ? nk_each_rmsnorm_gradients_rebase_serial_(largest_gradient, columns, gamma_base)
                                   : 0;
        for (nk_size_t column = 0; raise && column != columns; ++column)
            gamma_gradient[column] *= nk_each_power_f32_serial_(-raise);
        gamma_base += raise;
        nk_f64_t const inverse_rms = nk_rsqrt_f64_serial_(sum_squares / (nk_f64_t)columns + epsilon);
        nk_f64_t const correction = inverse_rms * sum_products / (nk_f64_t)columns;
        nk_f64_t const gamma_scale = nk_each_power_f32_serial_(-gamma_base);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t value;
            nk_bf16_to_f32_serial_(x_values + column, &value);
            nk_f64_t const normalized = value * inverse_rms, output_gradient = y_gradient_values[column];
            if (gamma_gradient)
                gamma_gradient[column] = (nk_f32_t)(gamma_gradient[column] +
                                                    output_gradient * normalized * gamma_scale);
            x_gradient_values[column] =
                (nk_f32_t)(((gamma ? gamma[column] : 1.0) * output_gradient - normalized * correction) * inverse_rms);
        }
    }
    for (nk_size_t column = 0; gamma_base && column != columns; ++column)
        gamma_gradient[column] *= nk_each_power_f32_serial_(gamma_base);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_f32_serial(nk_f32_t const *logits, nk_u32_t const *targets,
                                                        nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                        nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                        nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                        nk_f32_t gradient_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *logits_row = (nk_f32_t const *)nk_advance_bytes_const_(logits, row * logits_stride);
        nk_f32_t maximum = -NUMKONG_F32_INF, sum = 0;
        for (nk_size_t start = 0; start < classes && !nk_f32_is_nan_serial_(maximum); start += 256) {
            nk_size_t const end = classes - start < 256 ? classes : start + 256;
            nk_f32_t chunk_maximum = maximum;
            for (nk_size_t column = start; column != end; ++column) {
                nk_f32_t const logit = logits_row[column];
                chunk_maximum = logit > chunk_maximum || nk_f32_is_nan_serial_(logit) ? logit : chunk_maximum;
            }
            nk_f32_t const shift = chunk_maximum == -NUMKONG_F32_INF || nk_f32_is_nan_serial_(chunk_maximum)
                                       ? 0
                                       : chunk_maximum;
            nk_f32_t chunk_sum = 0;
            for (nk_size_t column = start; column != end && !nk_f32_is_nan_serial_(chunk_maximum); ++column) {
                nk_f32_t const logit = logits_row[column];
                chunk_sum += nk_f32_exp2_serial_((logit - shift) * NUMKONG_F32_LOG2E_);
            }
            sum = sum * nk_f32_exp2_serial_((maximum - shift) * NUMKONG_F32_LOG2E_) + chunk_sum;
            maximum = chunk_maximum;
        }
        nk_u32_t const target = targets[row];
        nk_f32_t target_logit = 0, loss, row_log_sum_exp, shift, scale;
        if (target < classes) target_logit = logits_row[target];
        nk_each_crossentropy_finalize_serial_(maximum, sum, target_logit, target, classes, gradient_scale, &loss,
                                              &row_log_sum_exp, &shift, &scale);
        if (losses) losses[row] = loss;
        if (log_sum_exp) log_sum_exp[row] = row_log_sum_exp;
        if (!logits_gradient) continue;
        nk_f32_t *gradient_row = (nk_f32_t *)nk_advance_bytes_(logits_gradient, row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column != classes; ++column) gradient_row[column] = 0;
            continue;
        }
        if (nk_f32_is_finite_serial_(maximum) &&
            (gradient_scale == NUMKONG_F32_INF || gradient_scale == -NUMKONG_F32_INF)) {
            nk_each_crossentropy_saturate_f32_serial_(logits_row, classes, target, gradient_scale, gradient_row);
            continue;
        }
        nk_i32_t scale_exponent;
        nk_f32_t scale_mantissa = nk_split_f32_serial_(scale, &scale_exponent);
        // A subnormal scale lost digits dividing, so the gradient scale's split divides instead
        int const subnormal = nk_f32_is_finite_serial_(maximum) && gradient_scale != 0 && scale > -0x1p-126f &&
                              scale < 0x1p-126f;
        if (subnormal) scale_mantissa = nk_split_f32_serial_(gradient_scale, &scale_exponent) / sum;
        nk_f32_t others = 0, lifted = 0;
        for (nk_size_t column = 0; column != classes; ++column) {
            nk_f32_t const logit = logits_row[column];
            nk_i32_t whole;
            nk_f32_t const mantissa = nk_f32_exp2_split_serial_((logit - shift) * NUMKONG_F32_LOG2E_, &whole);
            // The weight's exponent meets the scale's before rounding, so a huge scale keeps it
            nk_f32_t const gradient = nk_each_crossentropy_scale_serial_(mantissa * scale_mantissa,
                                                                         whole + scale_exponent);
            if (column != target && whole >= -126) others += nk_scale_f32_serial_(mantissa, whole);
            else if (column != target) lifted += nk_scale_f32_serial_(mantissa, whole + 149);
            gradient_row[column] = gradient;
        }
        // The target's gradient sums the others' weights, so it never rounds through 1, and sums
        // them 2¹⁴⁹ higher once they fall too far under F32's normals to carry it
        gradient_row[target] =
            maximum == -NUMKONG_F32_INF    ? -gradient_scale
            : nk_f32_is_nan_serial_(scale) ? scale
            : others >= 0x1p-100f
                ? subnormal
                      ? -nk_each_crossentropy_scale_serial_(nk_min_of_two(others, sum) * scale_mantissa, scale_exponent)
                      : -(nk_min_of_two(others, sum) / sum) * gradient_scale
                : -nk_each_crossentropy_scale_serial_((nk_scale_f32_serial_(others, 149) + lifted) * scale_mantissa,
                                                      scale_exponent - 149);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_bf16_serial(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                         nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                         nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                         nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                         nk_f32_t gradient_scale, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_bf16_t const *logits_row = (nk_bf16_t const *)nk_advance_bytes_const_(logits, row * logits_stride);
        nk_f32_t maximum = -NUMKONG_F32_INF, sum = 0;
        for (nk_size_t start = 0; start < classes && !nk_f32_is_nan_serial_(maximum); start += 256) {
            nk_size_t const end = classes - start < 256 ? classes : start + 256;
            nk_f32_t chunk_maximum = maximum;
            for (nk_size_t column = start; column != end; ++column) {
                nk_f32_t logit;
                nk_bf16_to_f32_serial_(logits_row + column, &logit);
                chunk_maximum = logit > chunk_maximum || nk_f32_is_nan_serial_(logit) ? logit : chunk_maximum;
            }
            nk_f32_t const shift = chunk_maximum == -NUMKONG_F32_INF || nk_f32_is_nan_serial_(chunk_maximum)
                                       ? 0
                                       : chunk_maximum;
            nk_f32_t chunk_sum = 0;
            for (nk_size_t column = start; column != end && !nk_f32_is_nan_serial_(chunk_maximum); ++column) {
                nk_f32_t logit;
                nk_bf16_to_f32_serial_(logits_row + column, &logit);
                chunk_sum += nk_f32_exp2_serial_((logit - shift) * NUMKONG_F32_LOG2E_);
            }
            sum = sum * nk_f32_exp2_serial_((maximum - shift) * NUMKONG_F32_LOG2E_) + chunk_sum;
            maximum = chunk_maximum;
        }
        nk_u32_t const target = targets[row];
        nk_f32_t target_logit = 0, loss, row_log_sum_exp, shift, scale;
        if (target < classes) nk_bf16_to_f32_serial_(logits_row + target, &target_logit);
        nk_each_crossentropy_finalize_serial_(maximum, sum, target_logit, target, classes, gradient_scale, &loss,
                                              &row_log_sum_exp, &shift, &scale);
        if (losses) losses[row] = loss;
        if (log_sum_exp) log_sum_exp[row] = row_log_sum_exp;
        if (!logits_gradient) continue;
        nk_f32_t *gradient_row = (nk_f32_t *)nk_advance_bytes_(logits_gradient, row * logits_gradient_stride);
        if (target >= classes) {
            for (nk_size_t column = 0; column != classes; ++column) gradient_row[column] = 0;
            continue;
        }
        if (nk_f32_is_finite_serial_(maximum) &&
            (gradient_scale == NUMKONG_F32_INF || gradient_scale == -NUMKONG_F32_INF)) {
            nk_each_crossentropy_saturate_bf16_serial_(logits_row, classes, target, gradient_scale, gradient_row);
            continue;
        }
        nk_i32_t scale_exponent;
        nk_f32_t scale_mantissa = nk_split_f32_serial_(scale, &scale_exponent);
        // A subnormal scale lost digits dividing, so the gradient scale's split divides instead
        int const subnormal = nk_f32_is_finite_serial_(maximum) && gradient_scale != 0 && scale > -0x1p-126f &&
                              scale < 0x1p-126f;
        if (subnormal) scale_mantissa = nk_split_f32_serial_(gradient_scale, &scale_exponent) / sum;
        nk_f32_t others = 0, lifted = 0;
        for (nk_size_t column = 0; column != classes; ++column) {
            nk_f32_t logit;
            nk_bf16_to_f32_serial_(logits_row + column, &logit);
            nk_i32_t whole;
            nk_f32_t const mantissa = nk_f32_exp2_split_serial_((logit - shift) * NUMKONG_F32_LOG2E_, &whole);
            // The weight's exponent meets the scale's before rounding, so a huge scale keeps it
            nk_f32_t const gradient = nk_each_crossentropy_scale_serial_(mantissa * scale_mantissa,
                                                                         whole + scale_exponent);
            if (column != target && whole >= -126) others += nk_scale_f32_serial_(mantissa, whole);
            else if (column != target) lifted += nk_scale_f32_serial_(mantissa, whole + 149);
            gradient_row[column] = gradient;
        }
        // The target's gradient sums the others' weights, so it never rounds through 1, and sums
        // them 2¹⁴⁹ higher once they fall too far under F32's normals to carry it
        gradient_row[target] =
            maximum == -NUMKONG_F32_INF    ? -gradient_scale
            : nk_f32_is_nan_serial_(scale) ? scale
            : others >= 0x1p-100f
                ? subnormal
                      ? -nk_each_crossentropy_scale_serial_(nk_min_of_two(others, sum) * scale_mantissa, scale_exponent)
                      : -(nk_min_of_two(others, sum) / sum) * gradient_scale
                : -nk_each_crossentropy_scale_serial_((nk_scale_f32_serial_(others, 149) + lifted) * scale_mantissa,
                                                      scale_exponent - 149);
    }
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_EACH
#endif // NUMKONG_TARGET_SERIAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_EACH_SERIAL_H
