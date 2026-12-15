/**
 *  @file include/numkong/dot/neon.h
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief SIMD-accelerated dot products for NEON.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_neon_instructions NEON Dot Product Instructions
 *
 *  Key NEON instructions for dot products:
 *
 *  @verbatim
 *  Intrinsic     Instruction                  A76       M5
 *  vfmaq_f32     FMLA (V.4S, V.4S, V.4S)      4cy @ 2p  3cy @ 4p
 *  vfmaq_f64     FMLA (V.2D, V.2D, V.2D)      4cy @ 2p  4cy @ 4p
 *  vfmsq_f64     FMLS (V.2D, V.2D, V.2D)      4cy @ 2p  4cy @ 4p
 *  vmulq_f32     FMUL (V.4S, V.4S, V.4S)      3cy @ 2p  3cy @ 4p
 *  vmulq_f64     FMUL (V.2D, V.2D, V.2D)      3cy @ 2p  3cy @ 4p
 *  vaddvq_f32    FADDP+FADDP (reduce)         5cy @ 1p  8cy @ 1p
 *  vaddvq_f64    FADDP (V.2D to scalar)       3cy @ 1p  3cy @ 1p
 *  vpaddq_f32    FADDP (V.4S, V.4S, V.4S)     2cy @ 2p  3cy @ 4p
 *  vpaddq_f64    FADDP (V.2D, V.2D, V.2D)     2cy @ 2p  3cy @ 4p
 *  vcvt_f64_f32  FCVTL (V.2D, V.2S)           3cy @ 2p  3cy @ 2p
 *  vld2_f32      LD2 ({Vt.2S, Vt2.2S}, [Xn])  4cy @ 1p  4cy @ 1p
 *  @endverbatim
 *
 *  FMA throughput doubles on cores with 4 SIMD pipes (Apple M4+, Graviton3+, Oryon), but horizontal
 *  reductions remain at 1/cy on all cores and become the main bottleneck.
 *
 *  For f32 dot products, we upcast to f64 for accumulation to preserve precision and avoid
 *  catastrophic cancellation in large-magnitude sums.
 *
 *  Block-scaled updates flush one exact integer or F32 block partial per block in F32.
 *  MX scales rebase to each row's and column's largest exponent less 31, so every scale product
 *  stays a normal F32 while a row and a column span 156 binades together.
 *  The epilogue applies both bases once.
 *
 *  @section dot_neon_stateful Stateful Streaming Logic
 *
 *  To build memory-optimal tiled algorithms, this file defines following structures and
 *  force-inlined @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_f32x2 state for f32 inputs with double-precision accumulation,
 *  - nk_dot_f64x2 state with Dot2 stable dot-products for f64 inputs.
 *
 *  @code{.c}
 *  nk_dot_f32x2_state_neon_t state_first, state_second, state_third, state_fourth;
 *  float32x2_t query_f32x2, target_first_f32x2, target_second_f32x2, target_third_f32x2, target_fourth_f32x2;
 *  nk_dot_f32x2_init_neon(&state_first);
 *  nk_dot_f32x2_init_neon(&state_second);
 *  nk_dot_f32x2_init_neon(&state_third);
 *  nk_dot_f32x2_init_neon(&state_fourth);
 *  for (nk_size_t index = 0; index + 2 <= depth; index += 2) {
 *      query_f32x2 = vld1_f32(query_ptr + index);
 *      target_first_f32x2 = vld1_f32(target_first_ptr + index);
 *      target_second_f32x2 = vld1_f32(target_second_ptr + index);
 *      target_third_f32x2 = vld1_f32(target_third_ptr + index);
 *      target_fourth_f32x2 = vld1_f32(target_fourth_ptr + index);
 *      nk_dot_f32x2_update_neon(&state_first, query_f32x2, target_first_f32x2, index, 2);
 *      nk_dot_f32x2_update_neon(&state_second, query_f32x2, target_second_f32x2, index, 2);
 *      nk_dot_f32x2_update_neon(&state_third, query_f32x2, target_third_f32x2, index, 2);
 *      nk_dot_f32x2_update_neon(&state_fourth, query_f32x2, target_fourth_f32x2, index, 2);
 *  }
 *  float32x4_t results_f32x4;
 *  nk_dot_f32x2_finalize_neon(&state_first, &state_second, &state_third, &state_fourth, depth, &results_f32x4);
 *  @endcode
 *
 *  For f64 inputs, Dot2 compensated summation provides numerical stability:
 *
 *  @code{.c}
 *  nk_dot_f64x2_state_neon_t state_first, state_second, state_third, state_fourth;
 *  float64x2_t query_f64x2, target_first_f64x2, target_second_f64x2, target_third_f64x2, target_fourth_f64x2;
 *  nk_dot_f64x2_init_neon(&state_first);
 *  nk_dot_f64x2_init_neon(&state_second);
 *  nk_dot_f64x2_init_neon(&state_third);
 *  nk_dot_f64x2_init_neon(&state_fourth);
 *  for (nk_size_t index = 0; index + 2 <= depth; index += 2) {
 *      query_f64x2 = vld1q_f64(query_ptr + index);
 *      target_first_f64x2 = vld1q_f64(target_first_ptr + index);
 *      target_second_f64x2 = vld1q_f64(target_second_ptr + index);
 *      target_third_f64x2 = vld1q_f64(target_third_ptr + index);
 *      target_fourth_f64x2 = vld1q_f64(target_fourth_ptr + index);
 *      nk_dot_f64x2_update_neon(&state_first, query_f64x2, target_first_f64x2, index, 2);
 *      nk_dot_f64x2_update_neon(&state_second, query_f64x2, target_second_f64x2, index, 2);
 *      nk_dot_f64x2_update_neon(&state_third, query_f64x2, target_third_f64x2, index, 2);
 *      nk_dot_f64x2_update_neon(&state_fourth, query_f64x2, target_fourth_f64x2, index, 2);
 *  }
 *  float64x4_t results_f64x4;
 *  nk_dot_f64x2_finalize_neon(&state_first, &state_second, &state_third, &state_fourth, depth, &results_f64x4);
 *  @endcode
 */
#ifndef NUMKONG_DOT_NEON_H
#define NUMKONG_DOT_NEON_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEON_

#include "numkong/cast/neon.h"  // `nk_e4m3x8_to_f16x8_neon_`
#include "numkong/dot/serial.h" // `nk_dot_f16c_serial_`, `nk_vdot_f16c_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif

/** Compensated horizontal sum of 2 f64 lanes via TwoSum. */
NUMKONG_INLINE nk_f64_t nk_dot_stable_sum_f64x2_neon_(float64x2_t sum_f64x2, float64x2_t compensation_f64x2) {
    // Zero NaN compensation lanes, which overflow leaves beside infinite sums
    compensation_f64x2 = vreinterpretq_f64_u64(
        vandq_u64(vreinterpretq_u64_f64(compensation_f64x2), vceqq_f64(compensation_f64x2, compensation_f64x2)));
    // TwoSum merge of sum + compensation (2-wide)
    float64x2_t tentative_sum_f64x2 = vaddq_f64(sum_f64x2, compensation_f64x2);
    float64x2_t virtual_addend_f64x2 = vsubq_f64(tentative_sum_f64x2, sum_f64x2);
    float64x2_t rounding_error_f64x2 = vaddq_f64(
        vsubq_f64(sum_f64x2, vsubq_f64(tentative_sum_f64x2, virtual_addend_f64x2)),
        vsubq_f64(compensation_f64x2, virtual_addend_f64x2));
    // Scalar TwoSum 2→1
    nk_f64_t lower_sum = vgetq_lane_f64(tentative_sum_f64x2, 0);
    nk_f64_t upper_sum = vgetq_lane_f64(tentative_sum_f64x2, 1);
    nk_f64_t lower_error = vgetq_lane_f64(rounding_error_f64x2, 0);
    nk_f64_t upper_error = vgetq_lane_f64(rounding_error_f64x2, 1);
    nk_f64_t tentative_sum = lower_sum + upper_sum;
    nk_f64_t virtual_addend = tentative_sum - lower_sum;
    nk_f64_t rounding_error = (lower_sum - (tentative_sum - virtual_addend)) + (upper_sum - virtual_addend);
    return nk_f64_compensated_sum_(tentative_sum, lower_error + upper_error + rounding_error);
}

/** Dot2 step, sum += a × b, mirroring @c nk_dot2_f64_serial_: TwoProd through FMA, then TwoSum. */
NUMKONG_INLINE void nk_dot2_f64x2_neon_(float64x2_t *sum_f64x2, float64x2_t *compensation_f64x2, float64x2_t a_f64x2,
                                        float64x2_t b_f64x2) {
    float64x2_t product_f64x2 = vmulq_f64(a_f64x2, b_f64x2);
    float64x2_t product_error_f64x2 = vnegq_f64(vfmsq_f64(product_f64x2, a_f64x2, b_f64x2));
    float64x2_t tentative_sum_f64x2 = vaddq_f64(*sum_f64x2, product_f64x2);
    float64x2_t virtual_addend_f64x2 = vsubq_f64(tentative_sum_f64x2, *sum_f64x2);
    float64x2_t sum_error_f64x2 = vaddq_f64(vsubq_f64(*sum_f64x2, vsubq_f64(tentative_sum_f64x2, virtual_addend_f64x2)),
                                            vsubq_f64(product_f64x2, virtual_addend_f64x2));
    *sum_f64x2 = tentative_sum_f64x2;
    *compensation_f64x2 = vaddq_f64(*compensation_f64x2, vaddq_f64(sum_error_f64x2, product_error_f64x2));
}

#pragma region Block Scaled Floats

/** Block partials summed in F32 lanes, relative to their row and column bases until the end. */
typedef struct nk_dot_scaled_f32_state_neon_t {
    float32x4_t sum_f32x4;
} nk_dot_scaled_f32_state_neon_t;

/** Starts a sum at @p seed, the raw partial an earlier depth chunk stored. */
NUMKONG_INLINE void nk_dot_scaled_f32_init_neon(nk_dot_scaled_f32_state_neon_t *state, nk_f32_t seed) {
    state->sum_f32x4 = vsetq_lane_f32(seed, vdupq_n_f32(0), 0);
}

/** Four sums with their lanes added. */
NUMKONG_INLINE void nk_dot_scaled_f32_finalize_neon(nk_dot_scaled_f32_state_neon_t const *state_a,
                                                    nk_dot_scaled_f32_state_neon_t const *state_b,
                                                    nk_dot_scaled_f32_state_neon_t const *state_c,
                                                    nk_dot_scaled_f32_state_neon_t const *state_d,
                                                    nk_b128_vec_t *result) {
    result->f32x4 = vpaddq_f32(vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4),
                               vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4));
}

/** Multiplies lane i of @p values by @p mantissa and by two to the power of @p exponent plus
 *  @p lane_exponents[i] in three power-of-two steps, so only subnormal results round twice. */
NUMKONG_INLINE void nk_f32x4_scale_neon_(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t exponent,
                                         nk_i32_t const *lane_exponents) {
    int32x4_t exponents_i32x4 = vaddq_s32(vld1q_s32(lane_exponents), vdupq_n_s32(exponent));
    exponents_i32x4 = vmaxq_s32(vminq_s32(exponents_i32x4, vdupq_n_s32(381)), vdupq_n_s32(-378));
    float32x4_t values_f32x4 = vmulq_n_f32(values->f32x4, mantissa);
    for (int step = 0; step != 3; ++step) {
        int32x4_t const part_i32x4 = vmaxq_s32(vminq_s32(exponents_i32x4, vdupq_n_s32(127)), vdupq_n_s32(-126));
        int32x4_t const bits_i32x4 = vshlq_n_s32(vaddq_s32(part_i32x4, vdupq_n_s32(127)), 23);
        values_f32x4 = vmulq_f32(values_f32x4, vreinterpretq_f32_s32(bits_i32x4));
        exponents_i32x4 = vsubq_s32(exponents_i32x4, part_i32x4);
    }
    values->f32x4 = values_f32x4;
}

/** Lane i is two to the power of lane i of @p exponents_i32x4, each in [−126, 127]. */
NUMKONG_INLINE float32x4_t nk_f32x4_powers_of_two_neon_(int32x4_t exponents_i32x4) {
    return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(exponents_i32x4, vdupq_n_s32(127)), 23));
}

/** Squared norms as mantissas times four to the power of @p halves_i32x4, clamped to [−63, 63]:
 *  normal norms take mantissas in [1, 4), and zeros, NaNs and infinities stay themselves. */
NUMKONG_INLINE float32x4_t nk_f32x4_split_squares_neon_(float32x4_t squares_f32x4, int32x4_t *halves_i32x4) {
    uint32x4_t const biased_u32x4 = vandq_u32(vshrq_n_u32(vreinterpretq_u32_f32(squares_f32x4), 23), vdupq_n_u32(0xFF));
    int32x4_t const exponents_i32x4 = vshrq_n_s32(vsubq_s32(vreinterpretq_s32_u32(biased_u32x4), vdupq_n_s32(127)), 1);
    *halves_i32x4 = vmaxq_s32(vminq_s32(exponents_i32x4, vdupq_n_s32(63)), vdupq_n_s32(-63));
    return vmulq_f32(squares_f32x4, nk_f32x4_powers_of_two_neon_(vmulq_n_s32(*halves_i32x4, -2)));
}

/*  Finishers of four relative sums, for rebased kernels and the SME epilogue alike: lane i's dot is
 *  values[i] · mantissa · 2^(row_exponent + column_exponents[i]), and its squared norms are
 *  row_norm · 4^row_exponent and column_norms[i] · 4^column_exponents[i]. */

/** Dot products; the norms go unused. */
NUMKONG_INLINE void nk_dot_f32x4_from_relative_neon_(nk_b128_vec_t *values, nk_f32_t mantissa, nk_i32_t row_exponent,
                                                     nk_i32_t const *column_exponents, nk_f32_t row_norm,
                                                     nk_f32_t const *column_norms) {
    nk_unused_(row_norm), nk_unused_(column_norms);
    nk_f32x4_scale_neon_(values, mantissa, row_exponent, column_exponents);
}

/** Angular distances, where the exponents cancel: 0 for two zero vectors, else 1 for a zero dot,
 *  else max(0, 1 − cosine); NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_relative_neon_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                         nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                         nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    int32x4_t row_halves_i32x4, column_halves_i32x4;
    float32x4_t const row_norms_f32x4 = vdupq_n_f32(row_norm), column_norms_f32x4 = vld1q_f32(column_norms);
    float32x4_t const row_mantissas_f32x4 = nk_f32x4_split_squares_neon_(row_norms_f32x4, &row_halves_i32x4);
    float32x4_t const column_mantissas_f32x4 = nk_f32x4_split_squares_neon_(column_norms_f32x4, &column_halves_i32x4);
    float32x4_t const dots_f32x4 = vmulq_n_f32(values->f32x4, mantissa);
    // Over both halves the dot is the cosine times the root of the mantissas' product, at most 4
    float32x4_t const scaled_f32x4 = vmulq_f32(
        dots_f32x4, nk_f32x4_powers_of_two_neon_(vnegq_s32(vaddq_s32(row_halves_i32x4, column_halves_i32x4))));
    float32x4_t const cosines_f32x4 = vdivq_f32(scaled_f32x4,
                                                vsqrtq_f32(vmulq_f32(row_mantissas_f32x4, column_mantissas_f32x4)));
    float32x4_t angular_f32x4 = vmaxq_f32(vsubq_f32(vdupq_n_f32(1), cosines_f32x4), vdupq_n_f32(0));
    angular_f32x4 = vbslq_f32(vceqzq_f32(dots_f32x4), vdupq_n_f32(1), angular_f32x4);
    uint32x4_t const empty_u32x4 = vandq_u32(vceqzq_f32(row_norms_f32x4), vceqzq_f32(column_norms_f32x4));
    values->f32x4 = vbslq_f32(empty_u32x4, vdupq_n_f32(0), angular_f32x4);
}

/** Euclidean distances from dots over the leading squared norm's even power of two, clamped
 *  at zero, with the root scaled back by half that power and rounded once. A NaN in any
 *  operand gives NaN. */
NUMKONG_INLINE void nk_euclidean_f32x4_from_relative_neon_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                           nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                           nk_f32_t row_norm, nk_f32_t const *column_norms) {
    int32x4_t row_halves_i32x4, column_halves_i32x4;
    float32x4_t const row_norms_f32x4 = vdupq_n_f32(row_norm), column_norms_f32x4 = vld1q_f32(column_norms);
    float32x4_t const row_mantissas_f32x4 = nk_f32x4_split_squares_neon_(row_norms_f32x4, &row_halves_i32x4);
    float32x4_t const column_mantissas_f32x4 = nk_f32x4_split_squares_neon_(column_norms_f32x4, &column_halves_i32x4);
    // Squared norms are their mantissas times 2^powers, even powers, and zero norms never lead
    int32x4_t const lowest_i32x4 = vdupq_n_s32(-126), floor_i32x4 = vdupq_n_s32(-(1 << 20));
    int32x4_t const row_powers_i32x4 = vbslq_s32(
        vceqzq_f32(row_norms_f32x4), floor_i32x4,
        vshlq_n_s32(vaddq_s32(vdupq_n_s32(row_exponent), row_halves_i32x4), 1));
    int32x4_t const column_powers_i32x4 = vbslq_s32(
        vceqzq_f32(column_norms_f32x4), floor_i32x4,
        vshlq_n_s32(vaddq_s32(vld1q_s32(column_exponents), column_halves_i32x4), 1));
    int32x4_t const top_i32x4 = vmaxq_s32(row_powers_i32x4, column_powers_i32x4);
    // Each term over 2^top is at most 8, so shifts clamped at 2^-126 only drop negligible bits
    float32x4_t const row_terms_f32x4 = vmulq_f32(
        row_mantissas_f32x4,
        nk_f32x4_powers_of_two_neon_(vmaxq_s32(vsubq_s32(row_powers_i32x4, top_i32x4), lowest_i32x4)));
    float32x4_t const column_terms_f32x4 = vmulq_f32(
        column_mantissas_f32x4,
        nk_f32x4_powers_of_two_neon_(vmaxq_s32(vsubq_s32(column_powers_i32x4, top_i32x4), lowest_i32x4)));
    int32x4_t const mean_powers_i32x4 = vshrq_n_s32(vaddq_s32(row_powers_i32x4, column_powers_i32x4), 1);
    float32x4_t dot_terms_f32x4 = vmulq_n_f32(values->f32x4, 2 * mantissa);
    dot_terms_f32x4 = vmulq_f32(
        dot_terms_f32x4, nk_f32x4_powers_of_two_neon_(vnegq_s32(vaddq_s32(row_halves_i32x4, column_halves_i32x4))));
    dot_terms_f32x4 = vmulq_f32(dot_terms_f32x4, nk_f32x4_powers_of_two_neon_(
                                                     vmaxq_s32(vsubq_s32(mean_powers_i32x4, top_i32x4), lowest_i32x4)));
    float32x4_t const squares_f32x4 = vmaxq_f32(
        vsubq_f32(vaddq_f32(row_terms_f32x4, column_terms_f32x4), dot_terms_f32x4), vdupq_n_f32(0));
    // Nonzero roots lie in 2^-75 … 4, so two powers of two reach every finite result
    int32x4_t const halves_i32x4 = vmaxq_s32(vminq_s32(vshrq_n_s32(top_i32x4, 1), vdupq_n_s32(254)), vdupq_n_s32(-252));
    int32x4_t const first_i32x4 = vmaxq_s32(vminq_s32(halves_i32x4, vdupq_n_s32(127)), lowest_i32x4);
    float32x4_t const roots_f32x4 = vmulq_f32(vsqrtq_f32(squares_f32x4), nk_f32x4_powers_of_two_neon_(first_i32x4));
    values->f32x4 = vmulq_f32(roots_f32x4, nk_f32x4_powers_of_two_neon_(vsubq_s32(halves_i32x4, first_i32x4)));
}

/** 64 i8-lifted elements, SDOT lane j of every register summing a 16-element group of block j, and
 *  their four F32 block scales. */
typedef struct nk_dot_scaled_i8x64_operand_neon_t {
    int8x16_t values_i8x16[4];
    float32x4_t scales_f32x4;
} nk_dot_scaled_i8x64_operand_neon_t;

/** 128 i8-lifted elements, SDOT lane j of every register summing MX block j, and their four F32
 *  block scales. */
typedef struct nk_dot_scaled_i8x128_operand_neon_t {
    int8x16_t values_i8x16[8];
    float32x4_t scales_f32x4;
} nk_dot_scaled_i8x128_operand_neon_t;

/** Doubled E2M1 values of 16 code bytes as signed bytes: the low nibbles, even elements, in one
 *  register and the high nibbles, odd elements, in the other. */
NUMKONG_INLINE void nk_e2m1x32_to_i8x16x2_neon_(uint8x16_t codes_u8x16, int8x16_t *low_i8x16, int8x16_t *high_i8x16) {
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    int8x16_t const lut_i8x16 = vld1q_s8(lut_data);
    *low_i8x16 = vqtbl1q_s8(lut_i8x16, vandq_u8(codes_u8x16, vdupq_n_u8(0x0F)));
    *high_i8x16 = vqtbl1q_s8(lut_i8x16, vshrq_n_u8(codes_u8x16, 4));
}

/** 32 E2M1 code bytes, 64 elements, as doubled bytes in lane order: word w of every register holds
 *  four elements of NVFP4 block w. */
NUMKONG_INLINE void nk_e2m1x64_to_i8x64_neon_(void const *codes, nk_b512_vec_t *dst) {
    nk_u8_t const *source = (nk_u8_t const *)codes;
    int8x16_t low_first_i8x16, high_first_i8x16, low_second_i8x16, high_second_i8x16;
    nk_e2m1x32_to_i8x16x2_neon_(vld1q_u8(source), &low_first_i8x16, &high_first_i8x16);
    nk_e2m1x32_to_i8x16x2_neon_(vld1q_u8(source + 16), &low_second_i8x16, &high_second_i8x16);
    uint32x4_t const low_first_u32x4 = vreinterpretq_u32_s8(low_first_i8x16);
    uint32x4_t const low_second_u32x4 = vreinterpretq_u32_s8(low_second_i8x16);
    uint32x4_t const high_first_u32x4 = vreinterpretq_u32_s8(high_first_i8x16);
    uint32x4_t const high_second_u32x4 = vreinterpretq_u32_s8(high_second_i8x16);
    dst->u8x16s[0] = vreinterpretq_u8_u32(vuzp1q_u32(low_first_u32x4, low_second_u32x4));
    dst->u8x16s[1] = vreinterpretq_u8_u32(vuzp2q_u32(low_first_u32x4, low_second_u32x4));
    dst->u8x16s[2] = vreinterpretq_u8_u32(vuzp1q_u32(high_first_u32x4, high_second_u32x4));
    dst->u8x16s[3] = vreinterpretq_u8_u32(vuzp2q_u32(high_first_u32x4, high_second_u32x4));
}

/** The first @p n code bytes of a 64-element E2M1 step, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m1x64_to_i8x64_neon_(void const *codes, nk_b512_vec_t *dst, nk_size_t n) {
    nk_b256_vec_t codes_vec;
    nk_partial_load_b8x32_neon_(codes, &codes_vec, n);
    nk_e2m1x64_to_i8x64_neon_(&codes_vec, dst);
}

/** 64 E2M1 code bytes, 128 elements, as doubled bytes with word j of every register in MX block
 *  j: the even elements of each block's code words 0-3 fill registers 0-3, and the odd elements
 *  of the same words fill registers 4-7. */
NUMKONG_INLINE void nk_e2m1x128_to_i8x128_neon_(void const *codes, nk_b1024_vec_t *dst) {
    // Lane j of word register k is code word k of block j
    uint32x4x4_t const words_u32x4x4 = vld4q_u32((nk_u32_t const *)codes);
    for (nk_size_t word = 0; word != 4; ++word) {
        int8x16_t even_i8x16, odd_i8x16;
        nk_e2m1x32_to_i8x16x2_neon_(vreinterpretq_u8_u32(words_u32x4x4.val[word]), &even_i8x16, &odd_i8x16);
        dst->u8x16s[word] = vreinterpretq_u8_s8(even_i8x16), dst->u8x16s[word + 4] = vreinterpretq_u8_s8(odd_i8x16);
    }
}

/** The first @p n code bytes of a 128-element E2M1 step, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m1x128_to_i8x128_neon_(void const *codes, nk_b1024_vec_t *dst, nk_size_t n) {
    nk_b512_vec_t codes_vec;
    nk_byte_t const *bytes = (nk_byte_t const *)codes;
    for (nk_size_t register_index = 0; register_index != 4; ++register_index) {
        nk_size_t const offset = 16 * register_index;
        nk_b128_vec_t bytes_vec;
        nk_partial_load_b8x16_neon_(bytes + offset, &bytes_vec, n > offset ? n - offset : 0);
        codes_vec.u8x16s[register_index] = bytes_vec.u8x16;
    }
    nk_e2m1x128_to_i8x128_neon_(&codes_vec, dst);
}

/** 128 E2M3 codes as bytes times eight with word j of register r holding elements 4r to 4r + 3 of
 *  MX block j. */
NUMKONG_INLINE void nk_e2m3x128_to_i8x128_neon_(void const *codes, nk_b1024_vec_t *dst) {
    // Lanes of word register k hold words k and k + 4 of blocks 0 and 1, then of blocks 2 and 3
    uint32x4x4_t const leading_u32x4x4 = vld4q_u32((nk_u32_t const *)codes);
    uint32x4x4_t const trailing_u32x4x4 = vld4q_u32((nk_u32_t const *)codes + 16);
    for (nk_size_t word = 0; word != 4; ++word) {
        uint32x4_t const leading_u32x4 = leading_u32x4x4.val[word], trailing_u32x4 = trailing_u32x4x4.val[word];
        dst->u8x16s[word] = vreinterpretq_u8_s8(
            nk_e2m3x16_to_i8x16_neon_(vreinterpretq_u8_u32(vuzp1q_u32(leading_u32x4, trailing_u32x4))));
        dst->u8x16s[word + 4] = vreinterpretq_u8_s8(
            nk_e2m3x16_to_i8x16_neon_(vreinterpretq_u8_u32(vuzp2q_u32(leading_u32x4, trailing_u32x4))));
    }
}

/** The first @p n codes of a 128-element E2M3 step, zero-padded. */
NUMKONG_INLINE void nk_partial_load_e2m3x128_to_i8x128_neon_(void const *codes, nk_b1024_vec_t *dst, nk_size_t n) {
    nk_b1024_vec_t codes_vec;
    nk_byte_t const *bytes = (nk_byte_t const *)codes;
    for (nk_size_t register_index = 0; register_index != 8; ++register_index) {
        nk_size_t const offset = 16 * register_index;
        nk_b128_vec_t bytes_vec;
        nk_partial_load_b8x16_neon_(bytes + offset, &bytes_vec, n > offset ? n - offset : 0);
        codes_vec.u8x16s[register_index] = bytes_vec.u8x16;
    }
    nk_e2m3x128_to_i8x128_neon_(&codes_vec, dst);
}

/** Stores 64 lane-ordered bytes. A tail step stores all 64 too: packs zero a row's padding first,
 *  and every row spans whole 64-element steps. */
NUMKONG_INLINE void nk_partial_store_i8x64_neon_(nk_b512_vec_t const *src, void *dst, nk_size_t n) {
    nk_unused_(n);
    nk_store_b512_neon_(src, dst);
}

NUMKONG_INLINE void nk_store_i8x128_neon_(nk_b1024_vec_t const *src, void *dst) {
    nk_u8_t *target = (nk_u8_t *)dst;
    vst1q_u8(target, src->u8x16s[0]), vst1q_u8(target + 16, src->u8x16s[1]);
    vst1q_u8(target + 32, src->u8x16s[2]), vst1q_u8(target + 48, src->u8x16s[3]);
    vst1q_u8(target + 64, src->u8x16s[4]), vst1q_u8(target + 80, src->u8x16s[5]);
    vst1q_u8(target + 96, src->u8x16s[6]), vst1q_u8(target + 112, src->u8x16s[7]);
}

/** Stores 128 lane-ordered bytes, a tail step too, as rows span whole 128-element steps. */
NUMKONG_INLINE void nk_partial_store_i8x128_neon_(nk_b1024_vec_t const *src, void *dst, nk_size_t n) {
    nk_unused_(n);
    nk_store_i8x128_neon_(src, dst);
}

/*  Loaders of one depth step of a pack or panel, @p offset in dims: lifted values and their F32
 *  scales, one per block, in every lane for one-block steps. */

/** Four scales @c nk_cross_scales_to_f32_neon_ staged, from block @p first on, a multiple of 4, in
 *  block order. */
NUMKONG_INLINE float32x4_t nk_load_staged_scales_f32x4_neon_(nk_u8_t const *scales, nk_size_t first) {
    return vld1q_f32((nk_f32_t const *)(scales - 16 * (first / 4 + 1)));
}

/** One 64-element NVFP4 step of doubled codes and its four staged block scales, whose halving for
 *  the doubling the NVFP4 updates fold into their conversion. */
NUMKONG_INLINE void nk_load_scaled_nvfp4x64_neon_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                  nk_dot_scaled_i8x64_operand_neon_t *dst) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    dst->values_i8x16[0] = vld1q_s8(source), dst->values_i8x16[1] = vld1q_s8(source + 16);
    dst->values_i8x16[2] = vld1q_s8(source + 32), dst->values_i8x16[3] = vld1q_s8(source + 48);
    dst->scales_f32x4 = nk_load_staged_scales_f32x4_neon_(scales, offset / 16);
}

/** One 128-element MXFP4 step of doubled codes and its four staged block scales, halved. */
NUMKONG_INLINE void nk_load_scaled_e2m1x128_neon_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                  nk_dot_scaled_i8x128_operand_neon_t *dst) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    dst->values_i8x16[0] = vld1q_s8(source), dst->values_i8x16[1] = vld1q_s8(source + 16);
    dst->values_i8x16[2] = vld1q_s8(source + 32), dst->values_i8x16[3] = vld1q_s8(source + 48);
    dst->values_i8x16[4] = vld1q_s8(source + 64), dst->values_i8x16[5] = vld1q_s8(source + 80);
    dst->values_i8x16[6] = vld1q_s8(source + 96), dst->values_i8x16[7] = vld1q_s8(source + 112);
    dst->scales_f32x4 = vmulq_n_f32(nk_load_staged_scales_f32x4_neon_(scales, offset / 32), 0.5f);
}

/** One 128-element MXFP6 E2M3 step of codes times eight and its four staged scales over eight. */
NUMKONG_INLINE void nk_load_scaled_e2m3x128_neon_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                  nk_dot_scaled_i8x128_operand_neon_t *dst) {
    nk_i8_t const *source = (nk_i8_t const *)values + offset;
    dst->values_i8x16[0] = vld1q_s8(source), dst->values_i8x16[1] = vld1q_s8(source + 16);
    dst->values_i8x16[2] = vld1q_s8(source + 32), dst->values_i8x16[3] = vld1q_s8(source + 48);
    dst->values_i8x16[4] = vld1q_s8(source + 64), dst->values_i8x16[5] = vld1q_s8(source + 80);
    dst->values_i8x16[6] = vld1q_s8(source + 96), dst->values_i8x16[7] = vld1q_s8(source + 112);
    dst->scales_f32x4 = vmulq_n_f32(nk_load_staged_scales_f32x4_neon_(scales, offset / 32), 0.125f);
}

/** Pack-time decoders of 16 codes per call into F16. */
NUMKONG_INLINE void nk_load_e4m3x16_to_f16x16_neon_(void const *src, nk_b256_vec_t *dst) {
    float16x8_t low_f16x8, high_f16x8;
    nk_e4m3x16_to_f16x8x2_neon_(vld1q_u8((nk_u8_t const *)src), &low_f16x8, &high_f16x8);
    dst->u16x8s[0] = vreinterpretq_u16_f16(low_f16x8), dst->u16x8s[1] = vreinterpretq_u16_f16(high_f16x8);
}

NUMKONG_INLINE void nk_partial_load_e4m3x16_to_f16x16_neon_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_neon_(src, &codes_vec, n);
    nk_load_e4m3x16_to_f16x16_neon_(&codes_vec, dst);
}

/** 16 E5M2 codes widened by a shift, as they are the F16 high bytes; NaNs keep their payloads. */
NUMKONG_INLINE void nk_load_e5m2x16_to_f16x16_neon_(void const *src, nk_b256_vec_t *dst) {
    uint8x16_t const codes_u8x16 = vld1q_u8((nk_u8_t const *)src);
    dst->u16x8s[0] = vshll_n_u8(vget_low_u8(codes_u8x16), 8);
    dst->u16x8s[1] = vshll_high_n_u8(codes_u8x16, 8);
}

NUMKONG_INLINE void nk_partial_load_e5m2x16_to_f16x16_neon_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_neon_(src, &codes_vec, n);
    nk_load_e5m2x16_to_f16x16_neon_(&codes_vec, dst);
}

/** One 64-element NVFP4 step through SMULL and SMLAL pairs into SADALP, the lane partials SDOT
 *  would give: lifted products reach 144, so each pair fits a halfword. One F32 flush applies the
 *  block scales, the conversion dividing by 4 for the doubled codes. */
NUMKONG_INLINE void nk_dot_scaled_nvfp4x64_update_neon(nk_dot_scaled_f32_state_neon_t *state,
                                                       nk_dot_scaled_i8x64_operand_neon_t a,
                                                       nk_dot_scaled_i8x64_operand_neon_t b) {
    int16x8_t first_i16x8 = vmull_s8(vget_low_s8(a.values_i8x16[0]), vget_low_s8(b.values_i8x16[0]));
    first_i16x8 = vmlal_s8(first_i16x8, vget_low_s8(a.values_i8x16[1]), vget_low_s8(b.values_i8x16[1]));
    int16x8_t second_i16x8 = vmull_high_s8(a.values_i8x16[0], b.values_i8x16[0]);
    second_i16x8 = vmlal_high_s8(second_i16x8, a.values_i8x16[1], b.values_i8x16[1]);
    int16x8_t third_i16x8 = vmull_s8(vget_low_s8(a.values_i8x16[2]), vget_low_s8(b.values_i8x16[2]));
    third_i16x8 = vmlal_s8(third_i16x8, vget_low_s8(a.values_i8x16[3]), vget_low_s8(b.values_i8x16[3]));
    int16x8_t fourth_i16x8 = vmull_high_s8(a.values_i8x16[2], b.values_i8x16[2]);
    fourth_i16x8 = vmlal_high_s8(fourth_i16x8, a.values_i8x16[3], b.values_i8x16[3]);
    int32x4_t const low_i32x4 = vpadalq_s16(vpaddlq_s16(first_i16x8), third_i16x8);
    int32x4_t const high_i32x4 = vpadalq_s16(vpaddlq_s16(second_i16x8), fourth_i16x8);
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, vcvtq_n_f32_s32(vpaddq_s32(low_i32x4, high_i32x4), 2),
                                 vmulq_f32(a.scales_f32x4, b.scales_f32x4));
}

/** One 128-element step through 16 SMULL and SMLAL into two halfword sums of 8 lifted products, at
 *  most 3600 each; two SADDLP and one ADDP leave block j's partial in lane j, and one F32 flush
 *  applies the block scales. */
NUMKONG_INLINE void nk_dot_scaled_i8x128_update_neon(nk_dot_scaled_f32_state_neon_t *state,
                                                     nk_dot_scaled_i8x128_operand_neon_t a,
                                                     nk_dot_scaled_i8x128_operand_neon_t b) {
    int16x8_t low_i16x8 = vmull_s8(vget_low_s8(a.values_i8x16[0]), vget_low_s8(b.values_i8x16[0]));
    int16x8_t high_i16x8 = vmull_high_s8(a.values_i8x16[0], b.values_i8x16[0]);
    for (nk_size_t index = 1; index != 8; ++index) {
        low_i16x8 = vmlal_s8(low_i16x8, vget_low_s8(a.values_i8x16[index]), vget_low_s8(b.values_i8x16[index]));
        high_i16x8 = vmlal_high_s8(high_i16x8, a.values_i8x16[index], b.values_i8x16[index]);
    }
    int32x4_t const blocks_i32x4 = vpaddq_s32(vpaddlq_s16(low_i16x8), vpaddlq_s16(high_i16x8));
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, vcvtq_f32_s32(blocks_i32x4),
                                 vmulq_f32(a.scales_f32x4, b.scales_f32x4));
}

/** One MX block of 32 E3M2 elements times sixteen, with its decoded scale in every lane. */
typedef struct nk_dot_scaled_e3m2x32_operand_neon_t {
    int16x8_t values_i16x8[4];
    float32x4_t scales_f32x4;
} nk_dot_scaled_e3m2x32_operand_neon_t;

/** One MX block of 32 FP8 elements widened to F16, with its decoded scale in every lane. */
typedef struct nk_dot_scaled_f16x32_operand_neon_t {
    float16x8_t values_f16x8[4];
    float32x4_t scales_f32x4;
} nk_dot_scaled_f16x32_operand_neon_t;

/** Pack-time decoders of 16 E3M2 codes into the halfwords sixteen times their values. */
NUMKONG_INLINE void nk_load_e3m2x16_to_i16x16_neon_(void const *src, nk_b256_vec_t *dst) {
    nk_e3m2x16_to_i16x8x2_neon_(vld1q_u8((nk_u8_t const *)src), &dst->i16x8s[0], &dst->i16x8s[1]);
}

NUMKONG_INLINE void nk_partial_load_e3m2x16_to_i16x16_neon_(void const *src, nk_b256_vec_t *dst, nk_size_t n) {
    nk_b128_vec_t codes_vec;
    nk_partial_load_b8x16_neon_(src, &codes_vec, n);
    nk_e3m2x16_to_i16x8x2_neon_(codes_vec.u8x16, &dst->i16x8s[0], &dst->i16x8s[1]);
}

NUMKONG_INLINE void nk_load_scaled_e3m2x32_neon_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                 nk_dot_scaled_e3m2x32_operand_neon_t *dst) {
    nk_i16_t const *source = (nk_i16_t const *)values + offset;
    dst->values_i16x8[0] = vld1q_s16(source), dst->values_i16x8[1] = vld1q_s16(source + 8);
    dst->values_i16x8[2] = vld1q_s16(source + 16), dst->values_i16x8[3] = vld1q_s16(source + 24);
    // The rebased scale over sixteen, the lift of the halfword values
    dst->scales_f32x4 = vdupq_n_f32(nk_ue8m0_rebased_to_f32_(scales[offset / 32]) * 0.0625f);
}

NUMKONG_INLINE void nk_load_scaled_f16x32_neon_(void const *values, nk_u8_t const *scales, nk_size_t offset,
                                                nk_dot_scaled_f16x32_operand_neon_t *dst) {
    nk_u16_t const *source = (nk_u16_t const *)values + offset;
    dst->values_f16x8[0] = vreinterpretq_f16_u16(vld1q_u16(source));
    dst->values_f16x8[1] = vreinterpretq_f16_u16(vld1q_u16(source + 8));
    dst->values_f16x8[2] = vreinterpretq_f16_u16(vld1q_u16(source + 16));
    dst->values_f16x8[3] = vreinterpretq_f16_u16(vld1q_u16(source + 24));
    dst->scales_f32x4 = vdupq_n_f32(nk_ue8m0_rebased_to_f32_(scales[offset / 32]));
}

/** One E3M2 block: lane sums of 8 products under 2^20.6 convert exactly, then one F32 flush. */
NUMKONG_INLINE void nk_dot_scaled_e3m2x32_update_neon(nk_dot_scaled_f32_state_neon_t *state,
                                                      nk_dot_scaled_e3m2x32_operand_neon_t a,
                                                      nk_dot_scaled_e3m2x32_operand_neon_t b) {
    int32x4_t sums_i32x4 = vmull_s16(vget_low_s16(a.values_i16x8[0]), vget_low_s16(b.values_i16x8[0]));
    sums_i32x4 = vmlal_high_s16(sums_i32x4, a.values_i16x8[0], b.values_i16x8[0]);
    for (nk_size_t index = 1; index != 4; ++index) {
        sums_i32x4 = vmlal_s16(sums_i32x4, vget_low_s16(a.values_i16x8[index]), vget_low_s16(b.values_i16x8[index]));
        sums_i32x4 = vmlal_high_s16(sums_i32x4, a.values_i16x8[index], b.values_i16x8[index]);
    }
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, vcvtq_f32_s32(sums_i32x4),
                                 vmulq_f32(a.scales_f32x4, b.scales_f32x4));
}

/** One FP8 block widened to F32: products of E4M3 or E5M2 values are exact, the block sum rounds,
 *  and one F32 flush applies the scales. */
NUMKONG_INLINE void nk_dot_scaled_f16x32_update_neon(nk_dot_scaled_f32_state_neon_t *state,
                                                     nk_dot_scaled_f16x32_operand_neon_t a,
                                                     nk_dot_scaled_f16x32_operand_neon_t b) {
    float32x4_t sums_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a.values_f16x8[0])),
                                       vcvt_f32_f16(vget_low_f16(b.values_f16x8[0])));
    sums_f32x4 = vfmaq_f32(sums_f32x4, vcvt_high_f32_f16(a.values_f16x8[0]), vcvt_high_f32_f16(b.values_f16x8[0]));
    sums_f32x4 = vfmaq_f32(sums_f32x4, vcvt_f32_f16(vget_low_f16(a.values_f16x8[1])),
                           vcvt_f32_f16(vget_low_f16(b.values_f16x8[1])));
    sums_f32x4 = vfmaq_f32(sums_f32x4, vcvt_high_f32_f16(a.values_f16x8[1]), vcvt_high_f32_f16(b.values_f16x8[1]));
    sums_f32x4 = vfmaq_f32(sums_f32x4, vcvt_f32_f16(vget_low_f16(a.values_f16x8[2])),
                           vcvt_f32_f16(vget_low_f16(b.values_f16x8[2])));
    sums_f32x4 = vfmaq_f32(sums_f32x4, vcvt_high_f32_f16(a.values_f16x8[2]), vcvt_high_f32_f16(b.values_f16x8[2]));
    sums_f32x4 = vfmaq_f32(sums_f32x4, vcvt_f32_f16(vget_low_f16(a.values_f16x8[3])),
                           vcvt_f32_f16(vget_low_f16(b.values_f16x8[3])));
    sums_f32x4 = vfmaq_f32(sums_f32x4, vcvt_high_f32_f16(a.values_f16x8[3]), vcvt_high_f32_f16(b.values_f16x8[3]));
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, sums_f32x4, vmulq_f32(a.scales_f32x4, b.scales_f32x4));
}

/** 128 NVFP4 values of one planar row: doubled codes as signed bytes, even elements in @c low_i8x16
 *  and odd ones in @c high_i8x16, so lanes 0-1 of register r hold block 2r and lanes 2-3 its
 *  successor, and the eight block scales in F32 times 2⁻⁸. */
typedef struct nk_dot_nvfp4x128_operand_neon_t {
    int8x16_t low_i8x16[4], high_i8x16[4];
    float32x4_t scales_f32x4[2];
} nk_dot_nvfp4x128_operand_neon_t;

/** Block partials times their scale products, relative to both tensor scales, times 2⁻¹⁴. */
typedef struct nk_dot_nvfp4x128_state_neon_t {
    float32x4_t sum_f32x4;
} nk_dot_nvfp4x128_state_neon_t;

/** Lifts 64 code bytes and 8 scale bytes into the operand both loaders fill. */
NUMKONG_INLINE void nk_nvfp4x128_to_operand_neon_(uint8x16x4_t codes_u8x16x4, uint8x8_t scales_u8x8,
                                                  nk_dot_nvfp4x128_operand_neon_t *destination) {
    nk_e2m1x32_to_i8x16x2_neon_(codes_u8x16x4.val[0], &destination->low_i8x16[0], &destination->high_i8x16[0]);
    nk_e2m1x32_to_i8x16x2_neon_(codes_u8x16x4.val[1], &destination->low_i8x16[1], &destination->high_i8x16[1]);
    nk_e2m1x32_to_i8x16x2_neon_(codes_u8x16x4.val[2], &destination->low_i8x16[2], &destination->high_i8x16[2]);
    nk_e2m1x32_to_i8x16x2_neon_(codes_u8x16x4.val[3], &destination->low_i8x16[3], &destination->high_i8x16[3]);
    float16x8_t const scales_f16x8 = nk_ue4m3x8_to_f16x8_shifted_neon_(scales_u8x8);
    destination->scales_f32x4[0] = vcvt_f32_f16(vget_low_f16(scales_f16x8));
    destination->scales_f32x4[1] = vcvt_high_f32_f16(scales_f16x8);
}

NUMKONG_INLINE void nk_load_nvfp4x128_neon_(nk_nvfp4_cref_t source, nk_dot_nvfp4x128_operand_neon_t *destination) {
    nk_nvfp4x128_to_operand_neon_(vld1q_u8_x4((nk_u8_t const *)source.elements),
                                  vld1_u8((nk_u8_t const *)source.scales), destination);
}

/** The first @p dimensions of a step, a multiple of 16; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_nvfp4x128_neon_(nk_nvfp4_cref_t source,
                                                    nk_dot_nvfp4x128_operand_neon_t *destination,
                                                    nk_size_t dimensions) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    nk_size_t const code_bytes = dimensions / 2;
    nk_b128_vec_t first_vec, second_vec, third_vec, fourth_vec;
    nk_b64_vec_t scales_vec;
    nk_partial_load_b8x16_neon_(codes, &first_vec, code_bytes < 16 ? code_bytes : 16);
    nk_partial_load_b8x16_neon_(codes + 16, &second_vec, code_bytes > 16 ? code_bytes - 16 : 0);
    nk_partial_load_b8x16_neon_(codes + 32, &third_vec, code_bytes > 32 ? code_bytes - 32 : 0);
    nk_partial_load_b8x16_neon_(codes + 48, &fourth_vec, code_bytes > 48 ? code_bytes - 48 : 0);
    nk_partial_load_b8x8_neon_(source.scales, &scales_vec, dimensions / 16);
    uint8x16x4_t const codes_u8x16x4 = {{first_vec.u8x16, second_vec.u8x16, third_vec.u8x16, fourth_vec.u8x16}};
    nk_nvfp4x128_to_operand_neon_(codes_u8x16x4, scales_vec.u8x8, destination);
}

NUMKONG_INLINE void nk_dot_nvfp4x128_init_neon(nk_dot_nvfp4x128_state_neon_t *state) {
    state->sum_f32x4 = vdupq_n_f32(0);
}

/** Without SDOT: SMULL and SMLAL pair two doubled products, at most 288, and three pairwise adds
 *  reach a block's 2304, all within i16. */
NUMKONG_INLINE void nk_dot_nvfp4x128_update_neon(nk_dot_nvfp4x128_state_neon_t *state,
                                                 nk_dot_nvfp4x128_operand_neon_t a, nk_dot_nvfp4x128_operand_neon_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    int16x8_t const block0_i16x8 = vmlal_s8(vmull_s8(vget_low_s8(a.low_i8x16[0]), vget_low_s8(b.low_i8x16[0])),
                                            vget_low_s8(a.high_i8x16[0]), vget_low_s8(b.high_i8x16[0]));
    int16x8_t const block1_i16x8 = vmlal_high_s8(vmull_high_s8(a.low_i8x16[0], b.low_i8x16[0]), a.high_i8x16[0],
                                                 b.high_i8x16[0]);
    int16x8_t const block2_i16x8 = vmlal_s8(vmull_s8(vget_low_s8(a.low_i8x16[1]), vget_low_s8(b.low_i8x16[1])),
                                            vget_low_s8(a.high_i8x16[1]), vget_low_s8(b.high_i8x16[1]));
    int16x8_t const block3_i16x8 = vmlal_high_s8(vmull_high_s8(a.low_i8x16[1], b.low_i8x16[1]), a.high_i8x16[1],
                                                 b.high_i8x16[1]);
    int16x8_t const block4_i16x8 = vmlal_s8(vmull_s8(vget_low_s8(a.low_i8x16[2]), vget_low_s8(b.low_i8x16[2])),
                                            vget_low_s8(a.high_i8x16[2]), vget_low_s8(b.high_i8x16[2]));
    int16x8_t const block5_i16x8 = vmlal_high_s8(vmull_high_s8(a.low_i8x16[2], b.low_i8x16[2]), a.high_i8x16[2],
                                                 b.high_i8x16[2]);
    int16x8_t const block6_i16x8 = vmlal_s8(vmull_s8(vget_low_s8(a.low_i8x16[3]), vget_low_s8(b.low_i8x16[3])),
                                            vget_low_s8(a.high_i8x16[3]), vget_low_s8(b.high_i8x16[3]));
    int16x8_t const block7_i16x8 = vmlal_high_s8(vmull_high_s8(a.low_i8x16[3], b.low_i8x16[3]), a.high_i8x16[3],
                                                 b.high_i8x16[3]);
    int16x8_t const leading_i16x8 = vpaddq_s16(vpaddq_s16(block0_i16x8, block1_i16x8),
                                               vpaddq_s16(block2_i16x8, block3_i16x8));
    int16x8_t const trailing_i16x8 = vpaddq_s16(vpaddq_s16(block4_i16x8, block5_i16x8),
                                                vpaddq_s16(block6_i16x8, block7_i16x8));
    int16x8_t const blocks_i16x8 = vpaddq_s16(leading_i16x8, trailing_i16x8);
    float32x4_t const sum_f32x4 = vfmaq_f32(state->sum_f32x4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(blocks_i16x8))),
                                            vmulq_f32(a.scales_f32x4[0], b.scales_f32x4[0]));
    state->sum_f32x4 = vfmaq_f32(sum_f32x4, vcvtq_f32_s32(vmovl_high_s16(blocks_i16x8)),
                                 vmulq_f32(a.scales_f32x4[1], b.scales_f32x4[1]));
}

NUMKONG_INLINE void nk_dot_nvfp4x128_finalize_neon(                                             //
    nk_dot_nvfp4x128_state_neon_t const *state_a, nk_dot_nvfp4x128_state_neon_t const *state_b, //
    nk_dot_nvfp4x128_state_neon_t const *state_c, nk_dot_nvfp4x128_state_neon_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // Doubled codes give 4, and scales held at 2⁻⁸ give 2⁻¹⁶: 2¹⁶ / 4
    result->f32x4 = vmulq_n_f32(vpaddq_f32(vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4),
                                           vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4)),
                                16384.0f);
}

/** Adds a step's squared differences to @p squares_f32x4, given @p code_squares_i32x4, the squared
 *  code differences of each register with lanes 0-1 in its first block and 2-3 in its second.
 *  Blocks whose scaled scales match take those exact integers times the scale squared; the rest
 *  subtract exact F32 elements once. The step sums apart from the total, so error grows slower. */
NUMKONG_INLINE void nk_dot_nvfp4x128_differences_join_neon_(float32x4_t *squares_f32x4,
                                                            nk_dot_nvfp4x128_operand_neon_t a,
                                                            nk_dot_nvfp4x128_operand_neon_t b, nk_f32_t a_factor,
                                                            nk_f32_t b_factor, int32x4_t const *code_squares_i32x4) {
    float32x4_t const a_scales_f32x4[2] = {vmulq_n_f32(a.scales_f32x4[0], a_factor),
                                           vmulq_n_f32(a.scales_f32x4[1], a_factor)};
    float32x4_t const b_scales_f32x4[2] = {vmulq_n_f32(b.scales_f32x4[0], b_factor),
                                           vmulq_n_f32(b.scales_f32x4[1], b_factor)};
    uint32x4_t const first_matched_u32x4 = vceqq_f32(a_scales_f32x4[0], b_scales_f32x4[0]);
    uint32x4_t const second_matched_u32x4 = vceqq_f32(a_scales_f32x4[1], b_scales_f32x4[1]);
    static nk_u32_t const block_bits[4] = {1, 2, 4, 8};
    uint32x4_t const block_bits_u32x4 = vld1q_u32(block_bits);
    nk_u32_t const differing_bits = ~(vaddvq_u32(vandq_u32(first_matched_u32x4, block_bits_u32x4)) |
                                      vaddvq_u32(vandq_u32(second_matched_u32x4, block_bits_u32x4)) << 4);
    float32x4_t const first_squares_f32x4 = vmulq_f32(
        vcvtq_f32_s32(vpaddq_s32(code_squares_i32x4[0], code_squares_i32x4[1])),
        vmulq_f32(a_scales_f32x4[0], a_scales_f32x4[0]));
    float32x4_t const second_squares_f32x4 = vmulq_f32(
        vcvtq_f32_s32(vpaddq_s32(code_squares_i32x4[2], code_squares_i32x4[3])),
        vmulq_f32(a_scales_f32x4[1], a_scales_f32x4[1]));
    float32x4_t step_f32x4 = vaddq_f32(
        vreinterpretq_f32_u32(vandq_u32(first_matched_u32x4, vreinterpretq_u32_f32(first_squares_f32x4))),
        vreinterpretq_f32_u32(vandq_u32(second_matched_u32x4, vreinterpretq_u32_f32(second_squares_f32x4))));
    float32x4_t a_scale_f32x4, b_scale_f32x4, difference_f32x4;
    int16x8_t a_i16x8, b_i16x8;
    if (differing_bits & 0x01) {
        a_scale_f32x4 = vdupq_laneq_f32(a_scales_f32x4[0], 0);
        b_scale_f32x4 = vdupq_laneq_f32(b_scales_f32x4[0], 0);
        a_i16x8 = vmovl_s8(vget_low_s8(a.low_i8x16[0])), b_i16x8 = vmovl_s8(vget_low_s8(b.low_i8x16[0]));
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        a_i16x8 = vmovl_s8(vget_low_s8(a.high_i8x16[0])), b_i16x8 = vmovl_s8(vget_low_s8(b.high_i8x16[0]));
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
    }
    if (differing_bits & 0x02) {
        a_scale_f32x4 = vdupq_laneq_f32(a_scales_f32x4[0], 1);
        b_scale_f32x4 = vdupq_laneq_f32(b_scales_f32x4[0], 1);
        a_i16x8 = vmovl_high_s8(a.low_i8x16[0]), b_i16x8 = vmovl_high_s8(b.low_i8x16[0]);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        a_i16x8 = vmovl_high_s8(a.high_i8x16[0]), b_i16x8 = vmovl_high_s8(b.high_i8x16[0]);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
    }
    if (differing_bits & 0x04) {
        a_scale_f32x4 = vdupq_laneq_f32(a_scales_f32x4[0], 2);
        b_scale_f32x4 = vdupq_laneq_f32(b_scales_f32x4[0], 2);
        a_i16x8 = vmovl_s8(vget_low_s8(a.low_i8x16[1])), b_i16x8 = vmovl_s8(vget_low_s8(b.low_i8x16[1]));
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        a_i16x8 = vmovl_s8(vget_low_s8(a.high_i8x16[1])), b_i16x8 = vmovl_s8(vget_low_s8(b.high_i8x16[1]));
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
    }
    if (differing_bits & 0x08) {
        a_scale_f32x4 = vdupq_laneq_f32(a_scales_f32x4[0], 3);
        b_scale_f32x4 = vdupq_laneq_f32(b_scales_f32x4[0], 3);
        a_i16x8 = vmovl_high_s8(a.low_i8x16[1]), b_i16x8 = vmovl_high_s8(b.low_i8x16[1]);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        a_i16x8 = vmovl_high_s8(a.high_i8x16[1]), b_i16x8 = vmovl_high_s8(b.high_i8x16[1]);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
    }
    if (differing_bits & 0x10) {
        a_scale_f32x4 = vdupq_laneq_f32(a_scales_f32x4[1], 0);
        b_scale_f32x4 = vdupq_laneq_f32(b_scales_f32x4[1], 0);
        a_i16x8 = vmovl_s8(vget_low_s8(a.low_i8x16[2])), b_i16x8 = vmovl_s8(vget_low_s8(b.low_i8x16[2]));
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        a_i16x8 = vmovl_s8(vget_low_s8(a.high_i8x16[2])), b_i16x8 = vmovl_s8(vget_low_s8(b.high_i8x16[2]));
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
    }
    if (differing_bits & 0x20) {
        a_scale_f32x4 = vdupq_laneq_f32(a_scales_f32x4[1], 1);
        b_scale_f32x4 = vdupq_laneq_f32(b_scales_f32x4[1], 1);
        a_i16x8 = vmovl_high_s8(a.low_i8x16[2]), b_i16x8 = vmovl_high_s8(b.low_i8x16[2]);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        a_i16x8 = vmovl_high_s8(a.high_i8x16[2]), b_i16x8 = vmovl_high_s8(b.high_i8x16[2]);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
    }
    if (differing_bits & 0x40) {
        a_scale_f32x4 = vdupq_laneq_f32(a_scales_f32x4[1], 2);
        b_scale_f32x4 = vdupq_laneq_f32(b_scales_f32x4[1], 2);
        a_i16x8 = vmovl_s8(vget_low_s8(a.low_i8x16[3])), b_i16x8 = vmovl_s8(vget_low_s8(b.low_i8x16[3]));
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        a_i16x8 = vmovl_s8(vget_low_s8(a.high_i8x16[3])), b_i16x8 = vmovl_s8(vget_low_s8(b.high_i8x16[3]));
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
    }
    if (differing_bits & 0x80) {
        a_scale_f32x4 = vdupq_laneq_f32(a_scales_f32x4[1], 3);
        b_scale_f32x4 = vdupq_laneq_f32(b_scales_f32x4[1], 3);
        a_i16x8 = vmovl_high_s8(a.low_i8x16[3]), b_i16x8 = vmovl_high_s8(b.low_i8x16[3]);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        a_i16x8 = vmovl_high_s8(a.high_i8x16[3]), b_i16x8 = vmovl_high_s8(b.high_i8x16[3]);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_i16x8))), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_i16x8))), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
        difference_f32x4 = vfmsq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_i16x8)), a_scale_f32x4),
                                     vcvtq_f32_s32(vmovl_high_s16(b_i16x8)), b_scale_f32x4);
        step_f32x4 = vfmaq_f32(step_f32x4, difference_f32x4, difference_f32x4);
    }
    *squares_f32x4 = vaddq_f32(*squares_f32x4, step_f32x4);
}

/** Adds a step's squared differences to @p squares_f32x4: elements are doubled codes under block
 *  scales held at 2⁻⁸ and times @p a_factor or @p b_factor, so the sum is 2⁻¹⁴ of the squares. */
NUMKONG_INLINE void nk_dot_nvfp4x128_differences_update_neon(float32x4_t *squares_f32x4,
                                                             nk_dot_nvfp4x128_operand_neon_t a,
                                                             nk_dot_nvfp4x128_operand_neon_t b, nk_f32_t a_factor,
                                                             nk_f32_t b_factor) {
    int32x4_t code_squares_i32x4[4];
    int8x16_t low_i8x16, high_i8x16;
    low_i8x16 = vsubq_s8(a.low_i8x16[0], b.low_i8x16[0]), high_i8x16 = vsubq_s8(a.high_i8x16[0], b.high_i8x16[0]);
    code_squares_i32x4[0] = vpaddq_s32(
        vpaddlq_s16(vmlal_s8(vmull_s8(vget_low_s8(low_i8x16), vget_low_s8(low_i8x16)), vget_low_s8(high_i8x16),
                             vget_low_s8(high_i8x16))),
        vpaddlq_s16(vmlal_high_s8(vmull_high_s8(low_i8x16, low_i8x16), high_i8x16, high_i8x16)));
    low_i8x16 = vsubq_s8(a.low_i8x16[1], b.low_i8x16[1]), high_i8x16 = vsubq_s8(a.high_i8x16[1], b.high_i8x16[1]);
    code_squares_i32x4[1] = vpaddq_s32(
        vpaddlq_s16(vmlal_s8(vmull_s8(vget_low_s8(low_i8x16), vget_low_s8(low_i8x16)), vget_low_s8(high_i8x16),
                             vget_low_s8(high_i8x16))),
        vpaddlq_s16(vmlal_high_s8(vmull_high_s8(low_i8x16, low_i8x16), high_i8x16, high_i8x16)));
    low_i8x16 = vsubq_s8(a.low_i8x16[2], b.low_i8x16[2]), high_i8x16 = vsubq_s8(a.high_i8x16[2], b.high_i8x16[2]);
    code_squares_i32x4[2] = vpaddq_s32(
        vpaddlq_s16(vmlal_s8(vmull_s8(vget_low_s8(low_i8x16), vget_low_s8(low_i8x16)), vget_low_s8(high_i8x16),
                             vget_low_s8(high_i8x16))),
        vpaddlq_s16(vmlal_high_s8(vmull_high_s8(low_i8x16, low_i8x16), high_i8x16, high_i8x16)));
    low_i8x16 = vsubq_s8(a.low_i8x16[3], b.low_i8x16[3]), high_i8x16 = vsubq_s8(a.high_i8x16[3], b.high_i8x16[3]);
    code_squares_i32x4[3] = vpaddq_s32(
        vpaddlq_s16(vmlal_s8(vmull_s8(vget_low_s8(low_i8x16), vget_low_s8(low_i8x16)), vget_low_s8(high_i8x16),
                             vget_low_s8(high_i8x16))),
        vpaddlq_s16(vmlal_high_s8(vmull_high_s8(low_i8x16, low_i8x16), high_i8x16, high_i8x16)));
    nk_dot_nvfp4x128_differences_join_neon_(squares_f32x4, a, b, a_factor, b_factor, code_squares_i32x4);
}

/** The operand of 128 values of 1 under unit scales, whose dot with a row sums the row. */
NUMKONG_INLINE void nk_nvfp4x128_ones_neon_(nk_dot_nvfp4x128_operand_neon_t *destination) {
    int8x16_t const twos_i8x16 = vdupq_n_s8(2);
    destination->low_i8x16[0] = destination->low_i8x16[1] = destination->low_i8x16[2] = twos_i8x16;
    destination->low_i8x16[3] = destination->high_i8x16[0] = destination->high_i8x16[1] = twos_i8x16;
    destination->high_i8x16[2] = destination->high_i8x16[3] = twos_i8x16;
    destination->scales_f32x4[0] = destination->scales_f32x4[1] = vdupq_n_f32(0x1p-8f);
}

#pragma endregion Block Scaled Floats

#pragma region MX One To One

/*  One-to-one MX kits: four 32-element blocks per step, each block's partial an exact integer for
 *  MXFP4 and MXFP6 or one rounded F32 sum for MXFP8, added to lane j as a wide sum: an F32 sum
 *  relative to two to the power of its lane's largest scale-code sum so far. */

/** 128 i8-lifted MXFP4 or MXFP6 E2M3 values, word j of every register in block j, and the four
 *  block scale codes. */
typedef struct nk_dot_ue8m0_i8x128_operand_neon_t {
    int8x16_t values_i8x16[8];
    int32x4_t scales_i32x4;
} nk_dot_ue8m0_i8x128_operand_neon_t;

/** 128 MXFP8 values widened to F32, registers 8j to 8j + 7 in block j, and the four block scales
 *  codes. */
typedef struct nk_dot_ue8m0_f32x128_operand_neon_t {
    float32x4_t values_f32x4[32];
    int32x4_t scales_i32x4;
} nk_dot_ue8m0_f32x128_operand_neon_t;

/** 128 MXFP8 values widened to F16, registers 4j to 4j + 3 in block j, and the four block scale
 *  codes, for the FMLAL tier. */
typedef struct nk_dot_ue8m0_f16x128_operand_neon_t {
    float16x8_t values_f16x8[16];
    int32x4_t scales_i32x4;
} nk_dot_ue8m0_f16x128_operand_neon_t;

/** Lane j sums the partials of the blocks at position j of every step: each lane's sum is relative
 *  to two to the power of its exponent, the largest code sum of its nonzero partials, less 254. */
typedef struct nk_dot_ue8m0_state_neon_t {
    float32x4_t sums_f32x4;
    int32x4_t exponents_i32x4;
} nk_dot_ue8m0_state_neon_t;

/** The first four UE8M0 codes of @p codes_u8x8 widened to words. */
NUMKONG_INLINE int32x4_t nk_ue8m0x4_to_i32x4_neon_(uint8x8_t codes_u8x8) {
    return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(codes_u8x8))));
}

/** The first @p blocks scale codes of a step, zero past them. */
NUMKONG_INLINE uint8x8_t nk_partial_load_ue8m0x4_neon_(nk_ue8m0_t const *scales, nk_size_t blocks) {
    nk_b64_vec_t scales_vec;
    nk_partial_load_b8x8_neon_(scales, &scales_vec, blocks);
    return scales_vec.u8x8;
}

NUMKONG_INLINE void nk_load_mxfp4x128_neon_(nk_mxfp4_cref_t source, nk_dot_ue8m0_i8x128_operand_neon_t *destination) {
    nk_b1024_vec_t values_vec;
    nk_e2m1x128_to_i8x128_neon_(source.elements, &values_vec);
    for (nk_size_t register_index = 0; register_index != 8; ++register_index)
        destination->values_i8x16[register_index] = vreinterpretq_s8_u8(values_vec.u8x16s[register_index]);
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(
        vreinterpret_u8_u32(vld1_dup_u32((nk_u32_t const *)source.scales)));
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp4x128_neon_(nk_mxfp4_cref_t source,
                                                    nk_dot_ue8m0_i8x128_operand_neon_t *destination,
                                                    nk_size_t dimensions) {
    nk_b1024_vec_t values_vec;
    nk_partial_load_e2m1x128_to_i8x128_neon_(source.elements, &values_vec, dimensions / 2);
    for (nk_size_t register_index = 0; register_index != 8; ++register_index)
        destination->values_i8x16[register_index] = vreinterpretq_s8_u8(values_vec.u8x16s[register_index]);
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(
        nk_partial_load_ue8m0x4_neon_(source.scales, dimensions / 32));
}

NUMKONG_INLINE void nk_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_t source,
                                                nk_dot_ue8m0_i8x128_operand_neon_t *destination) {
    nk_b1024_vec_t values_vec;
    nk_e2m3x128_to_i8x128_neon_(source.elements, &values_vec);
    for (nk_size_t register_index = 0; register_index != 8; ++register_index)
        destination->values_i8x16[register_index] = vreinterpretq_s8_u8(values_vec.u8x16s[register_index]);
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(
        vreinterpret_u8_u32(vld1_dup_u32((nk_u32_t const *)source.scales)));
}

NUMKONG_INLINE void nk_partial_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_t source,
                                                        nk_dot_ue8m0_i8x128_operand_neon_t *destination,
                                                        nk_size_t dimensions) {
    nk_b1024_vec_t values_vec;
    nk_partial_load_e2m3x128_to_i8x128_neon_(source.elements, &values_vec, dimensions);
    for (nk_size_t register_index = 0; register_index != 8; ++register_index)
        destination->values_i8x16[register_index] = vreinterpretq_s8_u8(values_vec.u8x16s[register_index]);
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(
        nk_partial_load_ue8m0x4_neon_(source.scales, dimensions / 32));
}

/** Widens 16 F16 values of one register pair into four F32 registers of the operand. */
NUMKONG_INLINE void nk_f16x8x2_to_f32x16_neon_(float16x8_t low_f16x8, float16x8_t high_f16x8,
                                               float32x4_t *destination_f32x4) {
    destination_f32x4[0] = vcvt_f32_f16(vget_low_f16(low_f16x8));
    destination_f32x4[1] = vcvt_high_f32_f16(low_f16x8);
    destination_f32x4[2] = vcvt_f32_f16(vget_low_f16(high_f16x8));
    destination_f32x4[3] = vcvt_high_f32_f16(high_f16x8);
}

/** The 128 code bytes of an MXFP6 or MXFP8 step: the first @p dimensions read, the rest zero. */
NUMKONG_INLINE void nk_partial_load_b8x128_neon_(void const *codes, nk_size_t dimensions, uint8x16x4_t *leading_u8x16x4,
                                                 uint8x16x4_t *trailing_u8x16x4) {
    nk_b1024_vec_t codes_vec;
    nk_byte_t const *bytes = (nk_byte_t const *)codes;
    for (nk_size_t register_index = 0; register_index != 8; ++register_index) {
        nk_size_t const offset = 16 * register_index;
        nk_b128_vec_t bytes_vec;
        nk_partial_load_b8x16_neon_(bytes + offset, &bytes_vec, dimensions > offset ? dimensions - offset : 0);
        codes_vec.u8x16s[register_index] = bytes_vec.u8x16;
    }
    leading_u8x16x4->val[0] = codes_vec.u8x16s[0], leading_u8x16x4->val[1] = codes_vec.u8x16s[1];
    leading_u8x16x4->val[2] = codes_vec.u8x16s[2], leading_u8x16x4->val[3] = codes_vec.u8x16s[3];
    trailing_u8x16x4->val[0] = codes_vec.u8x16s[4], trailing_u8x16x4->val[1] = codes_vec.u8x16s[5];
    trailing_u8x16x4->val[2] = codes_vec.u8x16s[6], trailing_u8x16x4->val[3] = codes_vec.u8x16s[7];
}

/** Widens 128 E3M2 code bytes and four scale codes into the operand both loaders fill: E3M2
 *  products are multiples of 2⁻⁸ under 2¹⁰, so a block's 32 of them sum exactly in F32. */
NUMKONG_INLINE void nk_mxfp6e3m2x128_to_operand_neon_(uint8x16x4_t leading_u8x16x4, uint8x16x4_t trailing_u8x16x4,
                                                      uint8x8_t scales_u8x8,
                                                      nk_dot_ue8m0_f32x128_operand_neon_t *destination) {
    float16x8_t low_f16x8, high_f16x8;
    for (nk_size_t register_index = 0; register_index != 4; ++register_index) {
        nk_e3m2x16_to_f16x8x2_neon_(leading_u8x16x4.val[register_index], &low_f16x8, &high_f16x8);
        nk_f16x8x2_to_f32x16_neon_(low_f16x8, high_f16x8, &destination->values_f32x4[4 * register_index]);
        nk_e3m2x16_to_f16x8x2_neon_(trailing_u8x16x4.val[register_index], &low_f16x8, &high_f16x8);
        nk_f16x8x2_to_f32x16_neon_(low_f16x8, high_f16x8, &destination->values_f32x4[16 + 4 * register_index]);
    }
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(scales_u8x8);
}

NUMKONG_INLINE void nk_load_mxfp6e3m2x128_neon_(nk_mxfp6e3m2_cref_t source,
                                                nk_dot_ue8m0_f32x128_operand_neon_t *destination) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    nk_mxfp6e3m2x128_to_operand_neon_(vld1q_u8_x4(codes), vld1q_u8_x4(codes + 64),
                                      vreinterpret_u8_u32(vld1_dup_u32((nk_u32_t const *)source.scales)), destination);
}

NUMKONG_INLINE void nk_partial_load_mxfp6e3m2x128_neon_(nk_mxfp6e3m2_cref_t source,
                                                        nk_dot_ue8m0_f32x128_operand_neon_t *destination,
                                                        nk_size_t dimensions) {
    uint8x16x4_t leading_u8x16x4, trailing_u8x16x4;
    nk_partial_load_b8x128_neon_(source.elements, dimensions, &leading_u8x16x4, &trailing_u8x16x4);
    nk_mxfp6e3m2x128_to_operand_neon_(leading_u8x16x4, trailing_u8x16x4,
                                      nk_partial_load_ue8m0x4_neon_(source.scales, dimensions / 32), destination);
}

/** Widens 128 E4M3 code bytes and four scale codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp8e4m3x128_to_operand_neon_(uint8x16x4_t leading_u8x16x4, uint8x16x4_t trailing_u8x16x4,
                                                      uint8x8_t scales_u8x8,
                                                      nk_dot_ue8m0_f32x128_operand_neon_t *destination) {
    float16x8_t low_f16x8, high_f16x8;
    for (nk_size_t register_index = 0; register_index != 4; ++register_index) {
        nk_e4m3x16_to_f16x8x2_neon_(leading_u8x16x4.val[register_index], &low_f16x8, &high_f16x8);
        nk_f16x8x2_to_f32x16_neon_(low_f16x8, high_f16x8, &destination->values_f32x4[4 * register_index]);
        nk_e4m3x16_to_f16x8x2_neon_(trailing_u8x16x4.val[register_index], &low_f16x8, &high_f16x8);
        nk_f16x8x2_to_f32x16_neon_(low_f16x8, high_f16x8, &destination->values_f32x4[16 + 4 * register_index]);
    }
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(scales_u8x8);
}

/** Widens 128 E5M2 code bytes and four scale codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp8e5m2x128_to_operand_neon_(uint8x16x4_t leading_u8x16x4, uint8x16x4_t trailing_u8x16x4,
                                                      uint8x8_t scales_u8x8,
                                                      nk_dot_ue8m0_f32x128_operand_neon_t *destination) {
    for (nk_size_t register_index = 0; register_index != 4; ++register_index) {
        nk_f16x8x2_to_f32x16_neon_(nk_e5m2x8_to_f16x8_neon_(vget_low_u8(leading_u8x16x4.val[register_index])),
                                   nk_e5m2x8_to_f16x8_neon_(vget_high_u8(leading_u8x16x4.val[register_index])),
                                   &destination->values_f32x4[4 * register_index]);
        nk_f16x8x2_to_f32x16_neon_(nk_e5m2x8_to_f16x8_neon_(vget_low_u8(trailing_u8x16x4.val[register_index])),
                                   nk_e5m2x8_to_f16x8_neon_(vget_high_u8(trailing_u8x16x4.val[register_index])),
                                   &destination->values_f32x4[16 + 4 * register_index]);
    }
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(scales_u8x8);
}

NUMKONG_INLINE void nk_load_mxfp8e4m3x128_neon_(nk_mxfp8e4m3_cref_t source,
                                                nk_dot_ue8m0_f32x128_operand_neon_t *destination) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    nk_mxfp8e4m3x128_to_operand_neon_(vld1q_u8_x4(codes), vld1q_u8_x4(codes + 64),
                                      vreinterpret_u8_u32(vld1_dup_u32((nk_u32_t const *)source.scales)), destination);
}

NUMKONG_INLINE void nk_partial_load_mxfp8e4m3x128_neon_(nk_mxfp8e4m3_cref_t source,
                                                        nk_dot_ue8m0_f32x128_operand_neon_t *destination,
                                                        nk_size_t dimensions) {
    uint8x16x4_t leading_u8x16x4, trailing_u8x16x4;
    nk_partial_load_b8x128_neon_(source.elements, dimensions, &leading_u8x16x4, &trailing_u8x16x4);
    nk_mxfp8e4m3x128_to_operand_neon_(leading_u8x16x4, trailing_u8x16x4,
                                      nk_partial_load_ue8m0x4_neon_(source.scales, dimensions / 32), destination);
}

NUMKONG_INLINE void nk_load_mxfp8e5m2x128_neon_(nk_mxfp8e5m2_cref_t source,
                                                nk_dot_ue8m0_f32x128_operand_neon_t *destination) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    nk_mxfp8e5m2x128_to_operand_neon_(vld1q_u8_x4(codes), vld1q_u8_x4(codes + 64),
                                      vreinterpret_u8_u32(vld1_dup_u32((nk_u32_t const *)source.scales)), destination);
}

NUMKONG_INLINE void nk_partial_load_mxfp8e5m2x128_neon_(nk_mxfp8e5m2_cref_t source,
                                                        nk_dot_ue8m0_f32x128_operand_neon_t *destination,
                                                        nk_size_t dimensions) {
    uint8x16x4_t leading_u8x16x4, trailing_u8x16x4;
    nk_partial_load_b8x128_neon_(source.elements, dimensions, &leading_u8x16x4, &trailing_u8x16x4);
    nk_mxfp8e5m2x128_to_operand_neon_(leading_u8x16x4, trailing_u8x16x4,
                                      nk_partial_load_ue8m0x4_neon_(source.scales, dimensions / 32), destination);
}

/** Widens 128 E4M3 code bytes and four scale codes into the F16 operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp8e4m3x128_to_f16_operand_neon_(uint8x16x4_t leading_u8x16x4, uint8x16x4_t trailing_u8x16x4,
                                                          uint8x8_t scales_u8x8,
                                                          nk_dot_ue8m0_f16x128_operand_neon_t *destination) {
    for (nk_size_t register_index = 0; register_index != 4; ++register_index) {
        nk_e4m3x16_to_f16x8x2_neon_(leading_u8x16x4.val[register_index], &destination->values_f16x8[2 * register_index],
                                    &destination->values_f16x8[2 * register_index + 1]);
        nk_e4m3x16_to_f16x8x2_neon_(trailing_u8x16x4.val[register_index],
                                    &destination->values_f16x8[8 + 2 * register_index],
                                    &destination->values_f16x8[9 + 2 * register_index]);
    }
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(scales_u8x8);
}

NUMKONG_INLINE void nk_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_t source,
                                                       nk_dot_ue8m0_f16x128_operand_neon_t *destination) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    nk_mxfp8e4m3x128_to_f16_operand_neon_(vld1q_u8_x4(codes), vld1q_u8_x4(codes + 64),
                                          vreinterpret_u8_u32(vld1_dup_u32((nk_u32_t const *)source.scales)),
                                          destination);
}

NUMKONG_INLINE void nk_partial_load_mxfp8e4m3x128_to_f16_neon_(nk_mxfp8e4m3_cref_t source,
                                                               nk_dot_ue8m0_f16x128_operand_neon_t *destination,
                                                               nk_size_t dimensions) {
    uint8x16x4_t leading_u8x16x4, trailing_u8x16x4;
    nk_partial_load_b8x128_neon_(source.elements, dimensions, &leading_u8x16x4, &trailing_u8x16x4);
    nk_mxfp8e4m3x128_to_f16_operand_neon_(leading_u8x16x4, trailing_u8x16x4,
                                          nk_partial_load_ue8m0x4_neon_(source.scales, dimensions / 32), destination);
}

/** Widens 128 E5M2 code bytes and four scale codes into the F16 operand both loaders fill: each
 *  code is the top byte of its F16, NaN codes stay NaN, so a shift is the whole conversion. */
NUMKONG_INLINE void nk_mxfp8e5m2x128_to_f16_operand_neon_(uint8x16x4_t leading_u8x16x4, uint8x16x4_t trailing_u8x16x4,
                                                          uint8x8_t scales_u8x8,
                                                          nk_dot_ue8m0_f16x128_operand_neon_t *destination) {
    for (nk_size_t register_index = 0; register_index != 4; ++register_index) {
        uint8x16_t const leading_u8x16 = leading_u8x16x4.val[register_index];
        uint8x16_t const trailing_u8x16 = trailing_u8x16x4.val[register_index];
        destination->values_f16x8[2 * register_index] = vreinterpretq_f16_u16(
            vshll_n_u8(vget_low_u8(leading_u8x16), 8));
        destination->values_f16x8[2 * register_index + 1] = vreinterpretq_f16_u16(vshll_high_n_u8(leading_u8x16, 8));
        destination->values_f16x8[8 + 2 * register_index] = vreinterpretq_f16_u16(
            vshll_n_u8(vget_low_u8(trailing_u8x16), 8));
        destination->values_f16x8[9 + 2 * register_index] = vreinterpretq_f16_u16(vshll_high_n_u8(trailing_u8x16, 8));
    }
    destination->scales_i32x4 = nk_ue8m0x4_to_i32x4_neon_(scales_u8x8);
}

NUMKONG_INLINE void nk_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_t source,
                                                       nk_dot_ue8m0_f16x128_operand_neon_t *destination) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    nk_mxfp8e5m2x128_to_f16_operand_neon_(vld1q_u8_x4(codes), vld1q_u8_x4(codes + 64),
                                          vreinterpret_u8_u32(vld1_dup_u32((nk_u32_t const *)source.scales)),
                                          destination);
}

NUMKONG_INLINE void nk_partial_load_mxfp8e5m2x128_to_f16_neon_(nk_mxfp8e5m2_cref_t source,
                                                               nk_dot_ue8m0_f16x128_operand_neon_t *destination,
                                                               nk_size_t dimensions) {
    uint8x16x4_t leading_u8x16x4, trailing_u8x16x4;
    nk_partial_load_b8x128_neon_(source.elements, dimensions, &leading_u8x16x4, &trailing_u8x16x4);
    nk_mxfp8e5m2x128_to_f16_operand_neon_(leading_u8x16x4, trailing_u8x16x4,
                                          nk_partial_load_ue8m0x4_neon_(source.scales, dimensions / 32), destination);
}

NUMKONG_INLINE void nk_dot_ue8m0_init_neon(nk_dot_ue8m0_state_neon_t *state) {
    state->sums_f32x4 = vdupq_n_f32(0), state->exponents_i32x4 = vdupq_n_s32(0);
}

/** Adds block j's partial in lane j of @p partials_f32x4 at the sum of its scale codes, rescaling
 *  the lane to the larger exponent by powers of two clamped at 2⁻¹²⁶, so each add rounds once:
 *  0x00 codes zero their block, 0xFF codes make it NaN, and zero partials keep the exponent. */
NUMKONG_INLINE void nk_dot_ue8m0_flush_neon_(nk_dot_ue8m0_state_neon_t *state, float32x4_t partials_f32x4,
                                             int32x4_t a_scales_i32x4, int32x4_t b_scales_i32x4) {
    int32x4_t const zero_i32x4 = vdupq_n_s32(0), lowest_i32x4 = vdupq_n_s32(-126), nan_code_i32x4 = vdupq_n_s32(0xFF);
    uint32x4_t const zeroed_u32x4 = vorrq_u32(vceqzq_s32(a_scales_i32x4), vceqzq_s32(b_scales_i32x4));
    uint32x4_t const undefined_u32x4 = vorrq_u32(vceqq_s32(a_scales_i32x4, nan_code_i32x4),
                                                 vceqq_s32(b_scales_i32x4, nan_code_i32x4));
    partials_f32x4 = vbslq_f32(zeroed_u32x4, vdupq_n_f32(0), partials_f32x4);
    partials_f32x4 = vbslq_f32(undefined_u32x4, vreinterpretq_f32_u32(vdupq_n_u32(0x7FC00000)), partials_f32x4);
    int32x4_t const exponents_i32x4 = vaddq_s32(a_scales_i32x4, b_scales_i32x4);
    // An empty lane takes the block's exponent, so cancelled blocks never clamp later ones
    int32x4_t const raised_i32x4 = vbslq_s32(vceqzq_f32(state->sums_f32x4), exponents_i32x4,
                                             vmaxq_s32(state->exponents_i32x4, exponents_i32x4));
    int32x4_t const top_i32x4 = vbslq_s32(vceqzq_f32(partials_f32x4), state->exponents_i32x4, raised_i32x4);
    float32x4_t const kept_f32x4 = vmulq_f32(
        state->sums_f32x4, nk_f32x4_powers_of_two_neon_(vmaxq_s32(
                               vminq_s32(vsubq_s32(state->exponents_i32x4, top_i32x4), zero_i32x4), lowest_i32x4)));
    state->sums_f32x4 = vfmaq_f32(kept_f32x4, partials_f32x4,
                                  nk_f32x4_powers_of_two_neon_(vmaxq_s32(
                                      vminq_s32(vsubq_s32(exponents_i32x4, top_i32x4), zero_i32x4), lowest_i32x4)));
    state->exponents_i32x4 = top_i32x4;
}

/** Without SDOT: SMULL and SMLAL sum 8 lifted products per halfword, at most 28,800, and two SADDLP
 *  and one ADDP leave block j's exact partial in lane j. */
NUMKONG_INLINE void nk_dot_ue8m0_i8x128_update_neon(nk_dot_ue8m0_state_neon_t *state,
                                                    nk_dot_ue8m0_i8x128_operand_neon_t a,
                                                    nk_dot_ue8m0_i8x128_operand_neon_t b, nk_size_t depth_offset,
                                                    nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    int16x8_t low_i16x8 = vmull_s8(vget_low_s8(a.values_i8x16[0]), vget_low_s8(b.values_i8x16[0]));
    int16x8_t high_i16x8 = vmull_high_s8(a.values_i8x16[0], b.values_i8x16[0]);
    for (nk_size_t index = 1; index != 8; ++index) {
        low_i16x8 = vmlal_s8(low_i16x8, vget_low_s8(a.values_i8x16[index]), vget_low_s8(b.values_i8x16[index]));
        high_i16x8 = vmlal_high_s8(high_i16x8, a.values_i8x16[index], b.values_i8x16[index]);
    }
    nk_dot_ue8m0_flush_neon_(state, vcvtq_f32_s32(vpaddq_s32(vpaddlq_s16(low_i16x8), vpaddlq_s16(high_i16x8))),
                             a.scales_i32x4, b.scales_i32x4);
}

/** Exact F32 products, 8 per lane per block, then two FADDP levels: each block sum is exact for
 *  E3M2 and rounds in F32 for FP8. */
NUMKONG_INLINE void nk_dot_ue8m0_f32x128_update_neon(nk_dot_ue8m0_state_neon_t *state,
                                                     nk_dot_ue8m0_f32x128_operand_neon_t a,
                                                     nk_dot_ue8m0_f32x128_operand_neon_t b, nk_size_t depth_offset,
                                                     nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    float32x4_t first_f32x4 = vmulq_f32(a.values_f32x4[0], b.values_f32x4[0]);
    float32x4_t second_f32x4 = vmulq_f32(a.values_f32x4[8], b.values_f32x4[8]);
    float32x4_t third_f32x4 = vmulq_f32(a.values_f32x4[16], b.values_f32x4[16]);
    float32x4_t fourth_f32x4 = vmulq_f32(a.values_f32x4[24], b.values_f32x4[24]);
    for (nk_size_t offset = 1; offset != 8; ++offset) {
        first_f32x4 = vfmaq_f32(first_f32x4, a.values_f32x4[offset], b.values_f32x4[offset]);
        second_f32x4 = vfmaq_f32(second_f32x4, a.values_f32x4[8 + offset], b.values_f32x4[8 + offset]);
        third_f32x4 = vfmaq_f32(third_f32x4, a.values_f32x4[16 + offset], b.values_f32x4[16 + offset]);
        fourth_f32x4 = vfmaq_f32(fourth_f32x4, a.values_f32x4[24 + offset], b.values_f32x4[24 + offset]);
    }
    nk_dot_ue8m0_flush_neon_(state,
                             vpaddq_f32(vpaddq_f32(first_f32x4, second_f32x4), vpaddq_f32(third_f32x4, fourth_f32x4)),
                             a.scales_i32x4, b.scales_i32x4);
}

/** Each state's lanes added in descending exponent order by the flush's rule, so lanes that cancel
 *  exactly empty the sum before smaller ones join: @p sums gets the sums and @p exponents their
 *  powers of two, the code sums less 254. */
NUMKONG_INLINE void nk_dot_ue8m0_finalize_neon(                                         //
    nk_dot_ue8m0_state_neon_t const *state_a, nk_dot_ue8m0_state_neon_t const *state_b, //
    nk_dot_ue8m0_state_neon_t const *state_c, nk_dot_ue8m0_state_neon_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *sums, nk_b128_vec_t *exponents) {
    nk_unused_(total_dimensions);
    nk_dot_ue8m0_state_neon_t const *states[4] = {state_a, state_b, state_c, state_d};
    for (nk_size_t index = 0; index != 4; ++index) {
        nk_b128_vec_t lane_sums_vec, lane_exponents_vec;
        lane_sums_vec.f32x4 = states[index]->sums_f32x4, lane_exponents_vec.i32x4 = states[index]->exponents_i32x4;
        // Sorting network of 4 lanes by descending exponent
        nk_size_t order[4] = {0, 1, 2, 3}, swap;
        if (lane_exponents_vec.i32s[order[0]] < lane_exponents_vec.i32s[order[1]])
            swap = order[0], order[0] = order[1], order[1] = swap;
        if (lane_exponents_vec.i32s[order[2]] < lane_exponents_vec.i32s[order[3]])
            swap = order[2], order[2] = order[3], order[3] = swap;
        if (lane_exponents_vec.i32s[order[0]] < lane_exponents_vec.i32s[order[2]])
            swap = order[0], order[0] = order[2], order[2] = swap;
        if (lane_exponents_vec.i32s[order[1]] < lane_exponents_vec.i32s[order[3]])
            swap = order[1], order[1] = order[3], order[3] = swap;
        if (lane_exponents_vec.i32s[order[1]] < lane_exponents_vec.i32s[order[2]])
            swap = order[1], order[1] = order[2], order[2] = swap;
        nk_f32_t sum = 0;
        nk_i32_t exponent = 0;
        for (nk_size_t rank = 0; rank != 4; ++rank) {
            nk_f32_t const lane_sum = lane_sums_vec.f32s[order[rank]];
            nk_i32_t const lane_exponent = lane_exponents_vec.i32s[order[rank]];
            if (lane_sum == 0) continue;
            if (sum == 0) {
                sum = lane_sum, exponent = lane_exponent;
                continue;
            }
            nk_i32_t const shift = lane_exponent - exponent < -126 ? -126 : lane_exponent - exponent;
            nk_fui32_t factor;
            factor.u = (nk_u32_t)(shift + 127) << 23;
            sum += lane_sum * factor.f;
        }
        sums->f32s[index] = sum, exponents->i32s[index] = exponent - 254;
    }
}

/** The dot from a state summed relative to powers of two, times 2 to the power of @p lift, which
 *  undoes the lift of the decoded values. */
NUMKONG_INLINE nk_f32_t nk_dot_from_wide_f32_neon_(nk_dot_ue8m0_state_neon_t const *state, nk_size_t n, nk_i32_t lift) {
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_ue8m0_finalize_neon(state, state, state, state, n, &sums_vec, &exponents_vec);
    nk_f32x4_scale_neon_(&sums_vec, 1, exponents_vec.i32s[0] + lift, lanes);
    return sums_vec.f32s[0];
}

/** Squared differences of four blocks: both blocks of each lane align to its larger scale code, so
 *  each difference subtracts before it rounds, and the sums of squares join the wide sums at twice
 *  that code; a 0x00 scale reads its block as zeros and 0xFF makes the lane NaN. */
NUMKONG_INLINE void nk_dot_ue8m0_f32x128_differences_update_neon(nk_dot_ue8m0_state_neon_t *state,
                                                                 nk_dot_ue8m0_f32x128_operand_neon_t a,
                                                                 nk_dot_ue8m0_f32x128_operand_neon_t b,
                                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    int32x4_t const larger_i32x4 = vmaxq_s32(a.scales_i32x4, b.scales_i32x4);
    int32x4_t const lowest_i32x4 = vdupq_n_s32(-126);
    float32x4_t const a_factors_f32x4 = vbslq_f32(
        vceqzq_s32(a.scales_i32x4), vdupq_n_f32(0),
        nk_f32x4_powers_of_two_neon_(vmaxq_s32(vsubq_s32(a.scales_i32x4, larger_i32x4), lowest_i32x4)));
    float32x4_t const b_factors_f32x4 = vbslq_f32(
        vceqzq_s32(b.scales_i32x4), vdupq_n_f32(0),
        nk_f32x4_powers_of_two_neon_(vmaxq_s32(vsubq_s32(b.scales_i32x4, larger_i32x4), lowest_i32x4)));
    float32x4_t const a_first_factor_f32x4 = vdupq_laneq_f32(a_factors_f32x4, 0);
    float32x4_t const b_first_factor_f32x4 = vdupq_laneq_f32(b_factors_f32x4, 0);
    float32x4_t const a_second_factor_f32x4 = vdupq_laneq_f32(a_factors_f32x4, 1);
    float32x4_t const b_second_factor_f32x4 = vdupq_laneq_f32(b_factors_f32x4, 1);
    float32x4_t const a_third_factor_f32x4 = vdupq_laneq_f32(a_factors_f32x4, 2);
    float32x4_t const b_third_factor_f32x4 = vdupq_laneq_f32(b_factors_f32x4, 2);
    float32x4_t const a_fourth_factor_f32x4 = vdupq_laneq_f32(a_factors_f32x4, 3);
    float32x4_t const b_fourth_factor_f32x4 = vdupq_laneq_f32(b_factors_f32x4, 3);
    float32x4_t first_f32x4 = vdupq_n_f32(0), second_f32x4 = vdupq_n_f32(0);
    float32x4_t third_f32x4 = vdupq_n_f32(0), fourth_f32x4 = vdupq_n_f32(0);
    for (nk_size_t offset = 0; offset != 8; ++offset) {
        float32x4_t const first_difference_f32x4 = vfmsq_f32(vmulq_f32(a.values_f32x4[offset], a_first_factor_f32x4),
                                                             b.values_f32x4[offset], b_first_factor_f32x4);
        first_f32x4 = vfmaq_f32(first_f32x4, first_difference_f32x4, first_difference_f32x4);
        float32x4_t const second_difference_f32x4 = vfmsq_f32(
            vmulq_f32(a.values_f32x4[8 + offset], a_second_factor_f32x4), b.values_f32x4[8 + offset],
            b_second_factor_f32x4);
        second_f32x4 = vfmaq_f32(second_f32x4, second_difference_f32x4, second_difference_f32x4);
        float32x4_t const third_difference_f32x4 = vfmsq_f32(
            vmulq_f32(a.values_f32x4[16 + offset], a_third_factor_f32x4), b.values_f32x4[16 + offset],
            b_third_factor_f32x4);
        third_f32x4 = vfmaq_f32(third_f32x4, third_difference_f32x4, third_difference_f32x4);
        float32x4_t const fourth_difference_f32x4 = vfmsq_f32(
            vmulq_f32(a.values_f32x4[24 + offset], a_fourth_factor_f32x4), b.values_f32x4[24 + offset],
            b_fourth_factor_f32x4);
        fourth_f32x4 = vfmaq_f32(fourth_f32x4, fourth_difference_f32x4, fourth_difference_f32x4);
    }
    nk_dot_ue8m0_flush_neon_(state,
                             vpaddq_f32(vpaddq_f32(first_f32x4, second_f32x4), vpaddq_f32(third_f32x4, fourth_f32x4)),
                             larger_i32x4, larger_i32x4);
}

/** Squared differences of four MXFP4 or MXFP6 E2M3 blocks as
 *  @c nk_dot_ue8m0_f32x128_differences_update_neon takes them, from codes lifted by the inverse of
 *  @p unlift: word j of every register widens to F32 times block j's factor and @p unlift, both
 *  powers of two, so each difference subtracts before it rounds. */
NUMKONG_INLINE void nk_dot_ue8m0_i8x128_differences_update_neon(nk_dot_ue8m0_state_neon_t *state,
                                                                nk_dot_ue8m0_i8x128_operand_neon_t a,
                                                                nk_dot_ue8m0_i8x128_operand_neon_t b, nk_f32_t unlift) {
    int32x4_t const larger_i32x4 = vmaxq_s32(a.scales_i32x4, b.scales_i32x4);
    int32x4_t const lowest_i32x4 = vdupq_n_s32(-126);
    float32x4_t const a_factors_f32x4 = vbslq_f32(
        vceqzq_s32(a.scales_i32x4), vdupq_n_f32(0),
        vmulq_n_f32(nk_f32x4_powers_of_two_neon_(vmaxq_s32(vsubq_s32(a.scales_i32x4, larger_i32x4), lowest_i32x4)),
                    unlift));
    float32x4_t const b_factors_f32x4 = vbslq_f32(
        vceqzq_s32(b.scales_i32x4), vdupq_n_f32(0),
        vmulq_n_f32(nk_f32x4_powers_of_two_neon_(vmaxq_s32(vsubq_s32(b.scales_i32x4, larger_i32x4), lowest_i32x4)),
                    unlift));
    float32x4_t const a_block_factors_f32x4[4] = {
        vdupq_laneq_f32(a_factors_f32x4, 0), vdupq_laneq_f32(a_factors_f32x4, 1), vdupq_laneq_f32(a_factors_f32x4, 2),
        vdupq_laneq_f32(a_factors_f32x4, 3)};
    float32x4_t const b_block_factors_f32x4[4] = {
        vdupq_laneq_f32(b_factors_f32x4, 0), vdupq_laneq_f32(b_factors_f32x4, 1), vdupq_laneq_f32(b_factors_f32x4, 2),
        vdupq_laneq_f32(b_factors_f32x4, 3)};
    float32x4_t sums_f32x4[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (nk_size_t index = 0; index != 8; ++index) {
        int16x8_t const a_low_i16x8 = vmovl_s8(vget_low_s8(a.values_i8x16[index]));
        int16x8_t const a_high_i16x8 = vmovl_high_s8(a.values_i8x16[index]);
        int16x8_t const b_low_i16x8 = vmovl_s8(vget_low_s8(b.values_i8x16[index]));
        int16x8_t const b_high_i16x8 = vmovl_high_s8(b.values_i8x16[index]);
        float32x4_t const a_blocks_f32x4[4] = {
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_low_i16x8))), vcvtq_f32_s32(vmovl_high_s16(a_low_i16x8)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_high_i16x8))), vcvtq_f32_s32(vmovl_high_s16(a_high_i16x8))};
        float32x4_t const b_blocks_f32x4[4] = {
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_low_i16x8))), vcvtq_f32_s32(vmovl_high_s16(b_low_i16x8)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_high_i16x8))), vcvtq_f32_s32(vmovl_high_s16(b_high_i16x8))};
        for (nk_size_t block = 0; block != 4; ++block) {
            float32x4_t const difference_f32x4 = vfmsq_f32(
                vmulq_f32(a_blocks_f32x4[block], a_block_factors_f32x4[block]), b_blocks_f32x4[block],
                b_block_factors_f32x4[block]);
            sums_f32x4[block] = vfmaq_f32(sums_f32x4[block], difference_f32x4, difference_f32x4);
        }
    }
    nk_dot_ue8m0_flush_neon_(
        state, vpaddq_f32(vpaddq_f32(sums_f32x4[0], sums_f32x4[1]), vpaddq_f32(sums_f32x4[2], sums_f32x4[3])),
        larger_i32x4, larger_i32x4);
}

#pragma endregion MX One To One

#pragma region F32 and F64 Floats

/** Dot product of F32 vectors, widened to F64 and accumulated in F64. */
NUMKONG_INLINE void nk_dot_f32_through_f64_neon_(nk_f32_t const *a_scalars, nk_f32_t const *b_scalars,
                                                 nk_size_t count_scalars, nk_f64_t *result) {
    // Upcast f32 to f64 via FCVTL/FCVTL2, two independent FMA chains for ILP
    float64x2_t sum_low_f64x2 = vdupq_n_f64(0);
    float64x2_t sum_high_f64x2 = vdupq_n_f64(0);
    nk_size_t idx_scalars = 0;
    for (; idx_scalars + 4 <= count_scalars; idx_scalars += 4) {
        float32x4_t a_f32x4 = vld1q_f32(a_scalars + idx_scalars);
        float32x4_t b_f32x4 = vld1q_f32(b_scalars + idx_scalars);
        float64x2_t a_low_f64x2 = vcvt_f64_f32(vget_low_f32(a_f32x4));
        float64x2_t a_high_f64x2 = vcvt_high_f64_f32(a_f32x4);
        float64x2_t b_low_f64x2 = vcvt_f64_f32(vget_low_f32(b_f32x4));
        float64x2_t b_high_f64x2 = vcvt_high_f64_f32(b_f32x4);
        sum_low_f64x2 = vfmaq_f64(sum_low_f64x2, a_low_f64x2, b_low_f64x2);
        sum_high_f64x2 = vfmaq_f64(sum_high_f64x2, a_high_f64x2, b_high_f64x2);
    }
    nk_f64_t sum_f64 = vaddvq_f64(vaddq_f64(sum_low_f64x2, sum_high_f64x2));
    for (; idx_scalars < count_scalars; ++idx_scalars)
        sum_f64 += (nk_f64_t)a_scalars[idx_scalars] * (nk_f64_t)b_scalars[idx_scalars];
    *result = sum_f64;
}

/**
 *  @brief Running state for 64-bit dot accumulation over f32 scalars on NEON.
 *
 *  Processes 2 f32 values at a time, upcasting to f64 for accumulation to avoid
 *  catastrophic cancellation in long reductions.
 */
typedef struct nk_dot_f32x2_state_neon_t {
    float64x2_t sum_f64x2;
} nk_dot_f32x2_state_neon_t;

NUMKONG_INLINE void nk_dot_f32x2_init_neon(nk_dot_f32x2_state_neon_t *state) { state->sum_f64x2 = vdupq_n_f64(0); }

NUMKONG_INLINE void nk_dot_f32x2_update_neon(nk_dot_f32x2_state_neon_t *state, nk_b64_vec_t a, nk_b64_vec_t b,
                                             nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Upcast 2 f32s to f64s for high-precision accumulation
    float32x2_t a_f32x2 = vreinterpret_f32_u32(a.u32x2);
    float32x2_t b_f32x2 = vreinterpret_f32_u32(b.u32x2);
    float64x2_t a_f64x2 = vcvt_f64_f32(a_f32x2);
    float64x2_t b_f64x2 = vcvt_f64_f32(b_f32x2);
    state->sum_f64x2 = vfmaq_f64(state->sum_f64x2, a_f64x2, b_f64x2);
}

NUMKONG_INLINE void nk_dot_f32x2_finalize_neon(                                         //
    nk_dot_f32x2_state_neon_t const *state_a, nk_dot_f32x2_state_neon_t const *state_b, //
    nk_dot_f32x2_state_neon_t const *state_c, nk_dot_f32x2_state_neon_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    float64x2_t ab_f64x2 = vpaddq_f64(state_a->sum_f64x2, state_b->sum_f64x2);
    float64x2_t cd_f64x2 = vpaddq_f64(state_c->sum_f64x2, state_d->sum_f64x2);
    vst1q_f64(&result->f64s[0], ab_f64x2);
    vst1q_f64(&result->f64s[2], cd_f64x2);
}

/**
 *  @brief Running state for 128-bit dot accumulation over f64 scalars on NEON.
 *
 *  Uses the Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated dot product.
 */
typedef struct nk_dot_f64x2_state_neon_t {
    float64x2_t sum_f64x2;
    float64x2_t compensation_f64x2;
} nk_dot_f64x2_state_neon_t;

NUMKONG_INLINE void nk_dot_f64x2_init_neon(nk_dot_f64x2_state_neon_t *state) {
    state->sum_f64x2 = vdupq_n_f64(0);
    state->compensation_f64x2 = vdupq_n_f64(0);
}

NUMKONG_INLINE void nk_dot_f64x2_update_neon(nk_dot_f64x2_state_neon_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                             nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    float64x2_t sum_f64x2 = state->sum_f64x2;
    float64x2_t compensation_f64x2 = state->compensation_f64x2;
    float64x2_t a_f64x2 = vreinterpretq_f64_u64(a.u64x2);
    float64x2_t b_f64x2 = vreinterpretq_f64_u64(b.u64x2);

    // TwoProd: h = a × b, r = fma(a, b, -h) captures the rounding error
    float64x2_t product_f64x2 = vmulq_f64(a_f64x2, b_f64x2);
    float64x2_t product_error_f64x2 = vnegq_f64(vfmsq_f64(product_f64x2, a_f64x2, b_f64x2));

    // TwoSum: (t, q) = TwoSum(sum, h) where t = sum + h rounded, q = error
    float64x2_t tentative_sum_f64x2 = vaddq_f64(sum_f64x2, product_f64x2);
    float64x2_t virtual_addend_f64x2 = vsubq_f64(tentative_sum_f64x2, sum_f64x2);
    float64x2_t sum_error_f64x2 = vaddq_f64(vsubq_f64(sum_f64x2, vsubq_f64(tentative_sum_f64x2, virtual_addend_f64x2)),
                                            vsubq_f64(product_f64x2, virtual_addend_f64x2));

    // Update: sum = t, compensation += q + r
    state->sum_f64x2 = tentative_sum_f64x2;
    state->compensation_f64x2 = vaddq_f64(compensation_f64x2, vaddq_f64(sum_error_f64x2, product_error_f64x2));
}

NUMKONG_INLINE void nk_dot_f64x2_finalize_neon(                                         //
    nk_dot_f64x2_state_neon_t const *state_a, nk_dot_f64x2_state_neon_t const *state_b, //
    nk_dot_f64x2_state_neon_t const *state_c, nk_dot_f64x2_state_neon_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    // Compensated horizontal reduction preserving Dot2 error tracking per state
    result->f64s[0] = nk_dot_stable_sum_f64x2_neon_(state_a->sum_f64x2, state_a->compensation_f64x2);
    result->f64s[1] = nk_dot_stable_sum_f64x2_neon_(state_b->sum_f64x2, state_b->compensation_f64x2);
    result->f64s[2] = nk_dot_stable_sum_f64x2_neon_(state_c->sum_f64x2, state_c->compensation_f64x2);
    result->f64s[3] = nk_dot_stable_sum_f64x2_neon_(state_d->sum_f64x2, state_d->compensation_f64x2);
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

/** Dot product of BF16 vectors, widened to F32 by shifts and accumulated in F32. */
NUMKONG_INLINE void nk_dot_bf16_through_f32_neon_(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                                  nk_size_t count_scalars, nk_f32_t *result) {
    uint16x8_t a_u16x8, b_u16x8;
    float32x4_t sum_low_f32x4 = vdupq_n_f32(0), sum_high_f32x4 = vdupq_n_f32(0);
nk_dot_bf16_through_f32_neon_cycle:
    if (count_scalars < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b16x8_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b16x8_neon_(b_scalars, &b_vec, count_scalars);
        a_u16x8 = a_vec.u16x8;
        b_u16x8 = b_vec.u16x8;
        count_scalars = 0;
    }
    else {
        a_u16x8 = vld1q_u16((nk_u16_t const *)a_scalars);
        b_u16x8 = vld1q_u16((nk_u16_t const *)b_scalars);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    float32x4_t a_low_f32x4 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a_u16x8), 16));
    float32x4_t a_high_f32x4 = vreinterpretq_f32_u32(vshll_high_n_u16(a_u16x8, 16));
    float32x4_t b_low_f32x4 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b_u16x8), 16));
    float32x4_t b_high_f32x4 = vreinterpretq_f32_u32(vshll_high_n_u16(b_u16x8, 16));
    sum_low_f32x4 = vfmaq_f32(sum_low_f32x4, a_low_f32x4, b_low_f32x4);
    sum_high_f32x4 = vfmaq_f32(sum_high_f32x4, a_high_f32x4, b_high_f32x4);
    if (count_scalars) goto nk_dot_bf16_through_f32_neon_cycle;
    *result = vaddvq_f32(vaddq_f32(sum_low_f32x4, sum_high_f32x4));
}

/**
 *  @brief Running state for 128-bit dot accumulation over bf16 scalars on plain NEON.
 *
 *  Processes 8 bf16 values at a time (128 bits), converting to f32 via USHLL shift-16
 *  for accumulation without requiring the ARMv8.6-BF16 extension.
 */
typedef struct nk_dot_bf16x8_state_neon_t {
    float32x4_t sum_f32x4;
} nk_dot_bf16x8_state_neon_t;

NUMKONG_INLINE void nk_dot_bf16x8_init_neon(nk_dot_bf16x8_state_neon_t *state) { state->sum_f32x4 = vdupq_n_f32(0); }

NUMKONG_INLINE void nk_dot_bf16x8_update_neon(nk_dot_bf16x8_state_neon_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                              nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Convert bf16 to f32 via USHLL shift-16 (low and high halves)
    float32x4_t a_low_f32x4 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a.u16x8), 16));
    float32x4_t a_high_f32x4 = vreinterpretq_f32_u32(vshll_high_n_u16(a.u16x8, 16));
    float32x4_t b_low_f32x4 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b.u16x8), 16));
    float32x4_t b_high_f32x4 = vreinterpretq_f32_u32(vshll_high_n_u16(b.u16x8, 16));
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, a_low_f32x4, b_low_f32x4);
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, a_high_f32x4, b_high_f32x4);
}

NUMKONG_INLINE void nk_dot_bf16x8_finalize_neon(                                          //
    nk_dot_bf16x8_state_neon_t const *state_a, nk_dot_bf16x8_state_neon_t const *state_b, //
    nk_dot_bf16x8_state_neon_t const *state_c, nk_dot_bf16x8_state_neon_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    float32x4_t ab_f32x4 = vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4);
    float32x4_t cd_f32x4 = vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4);
    result->f32x4 = vpaddq_f32(ab_f32x4, cd_f32x4);
}

/** Dot product of F16 vectors, widened to F32 and accumulated in F32. */
NUMKONG_INLINE void nk_dot_f16_through_f32_neon_(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars,
                                                 nk_size_t count_scalars, nk_f32_t *result) {
    uint16x8_t a_u16x8, b_u16x8;
    float32x4_t sum_low_f32x4 = vdupq_n_f32(0), sum_high_f32x4 = vdupq_n_f32(0);
nk_dot_f16_through_f32_neon_cycle:
    if (count_scalars < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b16x8_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b16x8_neon_(b_scalars, &b_vec, count_scalars);
        a_u16x8 = a_vec.u16x8;
        b_u16x8 = b_vec.u16x8;
        count_scalars = 0;
    }
    else {
        a_u16x8 = vld1q_u16((nk_u16_t const *)a_scalars);
        b_u16x8 = vld1q_u16((nk_u16_t const *)b_scalars);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    float16x8_t a_f16x8 = vreinterpretq_f16_u16(a_u16x8);
    float16x8_t b_f16x8 = vreinterpretq_f16_u16(b_u16x8);
    float32x4_t a_low_f32x4 = vcvt_f32_f16(vget_low_f16(a_f16x8));
    float32x4_t a_high_f32x4 = vcvt_high_f32_f16(a_f16x8);
    float32x4_t b_low_f32x4 = vcvt_f32_f16(vget_low_f16(b_f16x8));
    float32x4_t b_high_f32x4 = vcvt_high_f32_f16(b_f16x8);
    sum_low_f32x4 = vfmaq_f32(sum_low_f32x4, a_low_f32x4, b_low_f32x4);
    sum_high_f32x4 = vfmaq_f32(sum_high_f32x4, a_high_f32x4, b_high_f32x4);
    if (count_scalars) goto nk_dot_f16_through_f32_neon_cycle;
    *result = vaddvq_f32(vaddq_f32(sum_low_f32x4, sum_high_f32x4));
}

/**
 *  @brief Running state for 128-bit dot accumulation over f16 scalars on plain NEON.
 *
 *  Processes 8 f16 values at a time (128 bits), converting to f32 via FCVTL
 *  for accumulation without requiring the ARMv8.2-A FP16 arithmetic extension.
 */
typedef struct nk_dot_f16x8_state_neon_t {
    float32x4_t sum_f32x4;
} nk_dot_f16x8_state_neon_t;

NUMKONG_INLINE void nk_dot_f16x8_init_neon(nk_dot_f16x8_state_neon_t *state) { state->sum_f32x4 = vdupq_n_f32(0); }

NUMKONG_INLINE void nk_dot_f16x8_update_neon(nk_dot_f16x8_state_neon_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                             nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Convert f16 to f32 via FCVTL / FCVTL2 (low and high halves)
    float16x8_t a_f16x8 = vreinterpretq_f16_u16(a.u16x8);
    float16x8_t b_f16x8 = vreinterpretq_f16_u16(b.u16x8);
    float32x4_t a_low_f32x4 = vcvt_f32_f16(vget_low_f16(a_f16x8));
    float32x4_t a_high_f32x4 = vcvt_high_f32_f16(a_f16x8);
    float32x4_t b_low_f32x4 = vcvt_f32_f16(vget_low_f16(b_f16x8));
    float32x4_t b_high_f32x4 = vcvt_high_f32_f16(b_f16x8);
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, a_low_f32x4, b_low_f32x4);
    state->sum_f32x4 = vfmaq_f32(state->sum_f32x4, a_high_f32x4, b_high_f32x4);
}

NUMKONG_INLINE void nk_dot_f16x8_finalize_neon(                                         //
    nk_dot_f16x8_state_neon_t const *state_a, nk_dot_f16x8_state_neon_t const *state_b, //
    nk_dot_f16x8_state_neon_t const *state_c, nk_dot_f16x8_state_neon_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    float32x4_t ab_f32x4 = vpaddq_f32(state_a->sum_f32x4, state_b->sum_f32x4);
    float32x4_t cd_f32x4 = vpaddq_f32(state_c->sum_f32x4, state_d->sum_f32x4);
    result->f32x4 = vpaddq_f32(ab_f32x4, cd_f32x4);
}

#pragma endregion F16 and BF16 Floats

#pragma region Binary

typedef struct nk_dot_u1x128_state_neon_t {
    uint32x4_t dot_count_u32x4;
} nk_dot_u1x128_state_neon_t;

NUMKONG_INLINE void nk_dot_u1x128_init_neon(nk_dot_u1x128_state_neon_t *state) {
    state->dot_count_u32x4 = vdupq_n_u32(0);
}

NUMKONG_INLINE void nk_dot_u1x128_update_neon(nk_dot_u1x128_state_neon_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                              nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    uint8x16_t and_u8x16 = vandq_u8(a.u8x16, b.u8x16);
    uint8x16_t popcount_u8x16 = vcntq_u8(and_u8x16);
    uint16x8_t popcount_u16x8 = vpaddlq_u8(popcount_u8x16);
    uint32x4_t popcount_u32x4 = vpaddlq_u16(popcount_u16x8);
    state->dot_count_u32x4 = vaddq_u32(state->dot_count_u32x4, popcount_u32x4);
}

NUMKONG_INLINE void nk_dot_u1x128_finalize_neon( //
    nk_dot_u1x128_state_neon_t const *state_a, nk_dot_u1x128_state_neon_t const *state_b,
    nk_dot_u1x128_state_neon_t const *state_c, nk_dot_u1x128_state_neon_t const *state_d, nk_size_t total_dimensions,
    nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    uint32x4_t ab_sum_u32x4 = vpaddq_u32(state_a->dot_count_u32x4, state_b->dot_count_u32x4);
    uint32x4_t cd_sum_u32x4 = vpaddq_u32(state_c->dot_count_u32x4, state_d->dot_count_u32x4);
    result->u32x4 = vpaddq_u32(ab_sum_u32x4, cd_sum_u32x4);
}

#pragma endregion Binary

#if NUMKONG_TARGET_NEON
#if NUMKONG_FAMILY_DOT

#pragma region F32 and F64 Floats

NUMKONG_API nk_status_t nk_dot_f32_neon(nk_f32_t const *a_scalars, nk_f32_t const *b_scalars, nk_size_t count_scalars,
                                        nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_f32_through_f64_neon_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f32c_neon(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                         nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Upcast f32 to f64 for accumulation (2 complex pairs per iteration, avoids slow vget_low/high)
    float64x2_t sum_real_real_f64x2 = vdupq_n_f64(0), sum_imag_imag_f64x2 = vdupq_n_f64(0);
    float64x2_t sum_real_imag_f64x2 = vdupq_n_f64(0), sum_imag_real_f64x2 = vdupq_n_f64(0);
    nk_size_t idx_pairs = 0;
    // ARMv8.3-A FCMLA (`vcmlaq_rot0/rot90_f32`) was benchmarked as an alternative to the
    // deinterleave+4FMA pattern below. FCMLA processes only 2 complex pairs per iteration
    // (interleaved 128-bit operands, 2x `vcmlaq`), while `vld2_f32` deinterleaves 2 pairs
    // with 4 independent FMA instructions that fully utilize M4's 4 SIMD pipes. Result on
    // Apple M4 at n=4096: manual f32 39.7 GB/s, FCMLA 17.1 GB/s (2.3x slower).
    // The f64 upcast here trades throughput for precision — FCMLA offers neither advantage.
    for (; idx_pairs + 2 <= count_pairs; idx_pairs += 2) {
        // Unpack 2 complex pairs into real and imaginary parts:
        float32x2x2_t a_f32x2x2 = vld2_f32((nk_f32_t const *)(a_pairs + idx_pairs));
        float32x2x2_t b_f32x2x2 = vld2_f32((nk_f32_t const *)(b_pairs + idx_pairs));
        // Upcast to f64
        float64x2_t a_real_f64x2 = vcvt_f64_f32(a_f32x2x2.val[0]);
        float64x2_t a_imag_f64x2 = vcvt_f64_f32(a_f32x2x2.val[1]);
        float64x2_t b_real_f64x2 = vcvt_f64_f32(b_f32x2x2.val[0]);
        float64x2_t b_imag_f64x2 = vcvt_f64_f32(b_f32x2x2.val[1]);
        // Compute the dot product: real = aᵣ × bᵣ - aᵢ × bᵢ, imag = aᵣ × bᵢ + aᵢ × bᵣ
        sum_real_real_f64x2 = vfmaq_f64(sum_real_real_f64x2, a_real_f64x2, b_real_f64x2);
        sum_imag_imag_f64x2 = vfmaq_f64(sum_imag_imag_f64x2, a_imag_f64x2, b_imag_f64x2);
        sum_real_imag_f64x2 = vfmaq_f64(sum_real_imag_f64x2, a_real_f64x2, b_imag_f64x2);
        sum_imag_real_f64x2 = vfmaq_f64(sum_imag_real_f64x2, a_imag_f64x2, b_real_f64x2);
    }
    // Reduce horizontal sums:
    nk_f64_t sum_real_f64 = vaddvq_f64(vsubq_f64(sum_real_real_f64x2, sum_imag_imag_f64x2));
    nk_f64_t sum_imag_f64 = vaddvq_f64(vaddq_f64(sum_real_imag_f64x2, sum_imag_real_f64x2));
    // Handle the tail:
    for (; idx_pairs != count_pairs; ++idx_pairs) {
        nk_f32c_t a_pair = a_pairs[idx_pairs], b_pair = b_pairs[idx_pairs];
        nk_f64_t ar = a_pair.real, ai = a_pair.imag, br = b_pair.real, bi = b_pair.imag;
        sum_real_f64 += ar * br - ai * bi;
        sum_imag_f64 += ar * bi + ai * br;
    }
    result->real = sum_real_f64;
    result->imag = sum_imag_f64;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f32c_neon(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                          nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Upcast f32 to f64 for accumulation (2 complex pairs per iteration, avoids slow vget_low/high)
    float64x2_t sum_real_real_f64x2 = vdupq_n_f64(0), sum_imag_imag_f64x2 = vdupq_n_f64(0);
    float64x2_t sum_real_imag_f64x2 = vdupq_n_f64(0), sum_imag_real_f64x2 = vdupq_n_f64(0);
    nk_size_t idx_pairs = 0;
    for (; idx_pairs + 2 <= count_pairs; idx_pairs += 2) {
        // Unpack 2 complex pairs into real and imaginary parts:
        float32x2x2_t a_f32x2x2 = vld2_f32((nk_f32_t const *)(a_pairs + idx_pairs));
        float32x2x2_t b_f32x2x2 = vld2_f32((nk_f32_t const *)(b_pairs + idx_pairs));
        // Upcast to f64
        float64x2_t a_real_f64x2 = vcvt_f64_f32(a_f32x2x2.val[0]);
        float64x2_t a_imag_f64x2 = vcvt_f64_f32(a_f32x2x2.val[1]);
        float64x2_t b_real_f64x2 = vcvt_f64_f32(b_f32x2x2.val[0]);
        float64x2_t b_imag_f64x2 = vcvt_f64_f32(b_f32x2x2.val[1]);
        // Compute conjugate dot product: real = aᵣ × bᵣ + aᵢ × bᵢ, imag = aᵣ × bᵢ - aᵢ × bᵣ
        sum_real_real_f64x2 = vfmaq_f64(sum_real_real_f64x2, a_real_f64x2, b_real_f64x2);
        sum_imag_imag_f64x2 = vfmaq_f64(sum_imag_imag_f64x2, a_imag_f64x2, b_imag_f64x2);
        sum_real_imag_f64x2 = vfmaq_f64(sum_real_imag_f64x2, a_real_f64x2, b_imag_f64x2);
        sum_imag_real_f64x2 = vfmaq_f64(sum_imag_real_f64x2, a_imag_f64x2, b_real_f64x2);
    }
    // Reduce horizontal sums:
    nk_f64_t sum_real_f64 = vaddvq_f64(vaddq_f64(sum_real_real_f64x2, sum_imag_imag_f64x2));
    nk_f64_t sum_imag_f64 = vaddvq_f64(vsubq_f64(sum_real_imag_f64x2, sum_imag_real_f64x2));
    // Handle the tail:
    for (; idx_pairs != count_pairs; ++idx_pairs) {
        nk_f32c_t a_pair = a_pairs[idx_pairs], b_pair = b_pairs[idx_pairs];
        nk_f64_t ar = a_pair.real, ai = a_pair.imag, br = b_pair.real, bi = b_pair.imag;
        sum_real_f64 += ar * br + ai * bi;
        sum_imag_f64 += ar * bi - ai * br;
    }
    result->real = sum_real_f64;
    result->imag = sum_imag_f64;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64_neon(nk_f64_t const *a_scalars, nk_f64_t const *b_scalars, nk_size_t count_scalars,
                                        nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated dot product
    float64x2_t sum_f64x2 = vdupq_n_f64(0);
    float64x2_t compensation_f64x2 = vdupq_n_f64(0);
    float64x2_t a_f64x2, b_f64x2;

nk_dot_f64_neon_cycle:
    if (count_scalars < 2) {
        nk_b128_vec_t a_tail, b_tail;
        nk_partial_load_b64x2_neon_(a_scalars, &a_tail, count_scalars);
        nk_partial_load_b64x2_neon_(b_scalars, &b_tail, count_scalars);
        a_f64x2 = a_tail.f64x2;
        b_f64x2 = b_tail.f64x2;
        count_scalars = 0;
    }
    else {
        a_f64x2 = vld1q_f64(a_scalars);
        b_f64x2 = vld1q_f64(b_scalars);
        a_scalars += 2, b_scalars += 2, count_scalars -= 2;
    }

    // TwoProd: h = a × b, r = fma(a, b, -h) captures the rounding error
    float64x2_t product_f64x2 = vmulq_f64(a_f64x2, b_f64x2);
    float64x2_t product_error_f64x2 = vnegq_f64(vfmsq_f64(product_f64x2, a_f64x2, b_f64x2));
    // TwoSum: (t, q) = TwoSum(sum, h) where t = sum + h rounded, q = error
    float64x2_t tentative_sum_f64x2 = vaddq_f64(sum_f64x2, product_f64x2);
    float64x2_t virtual_addend_f64x2 = vsubq_f64(tentative_sum_f64x2, sum_f64x2);
    float64x2_t sum_error_f64x2 = vaddq_f64(vsubq_f64(sum_f64x2, vsubq_f64(tentative_sum_f64x2, virtual_addend_f64x2)),
                                            vsubq_f64(product_f64x2, virtual_addend_f64x2));
    // Update: sum = t, compensation += q + r
    sum_f64x2 = tentative_sum_f64x2;
    compensation_f64x2 = vaddq_f64(compensation_f64x2, vaddq_f64(sum_error_f64x2, product_error_f64x2));

    if (count_scalars) goto nk_dot_f64_neon_cycle;
    // Compensated horizontal reduction preserving Dot2 error tracking
    *result = nk_dot_stable_sum_f64x2_neon_(sum_f64x2, compensation_f64x2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64c_neon(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                         nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated complex dot product
    float64x2_t sum_real_f64x2 = vdupq_n_f64(0);
    float64x2_t sum_imag_f64x2 = vdupq_n_f64(0);
    float64x2_t compensation_real_f64x2 = vdupq_n_f64(0);
    float64x2_t compensation_imag_f64x2 = vdupq_n_f64(0);
    float64x2_t a_real_f64x2, a_imag_f64x2, b_real_f64x2, b_imag_f64x2;

nk_dot_f64c_neon_cycle:
    if (count_pairs < 2) {
        nk_b128_vec_t a_tail, b_tail;
        nk_partial_load_b64x2_neon_(a_pairs, &a_tail, count_pairs * 2);
        nk_partial_load_b64x2_neon_(b_pairs, &b_tail, count_pairs * 2);
        float64x2_t zeros_f64x2 = vdupq_n_f64(0);
        a_real_f64x2 = vzip1q_f64(a_tail.f64x2, zeros_f64x2);
        a_imag_f64x2 = vzip2q_f64(a_tail.f64x2, zeros_f64x2);
        b_real_f64x2 = vzip1q_f64(b_tail.f64x2, zeros_f64x2);
        b_imag_f64x2 = vzip2q_f64(b_tail.f64x2, zeros_f64x2);
        count_pairs = 0;
    }
    else {
        float64x2x2_t a_f64x2x2 = vld2q_f64((nk_f64_t const *)a_pairs);
        float64x2x2_t b_f64x2x2 = vld2q_f64((nk_f64_t const *)b_pairs);
        a_real_f64x2 = a_f64x2x2.val[0];
        a_imag_f64x2 = a_f64x2x2.val[1];
        b_real_f64x2 = b_f64x2x2.val[0];
        b_imag_f64x2 = b_f64x2x2.val[1];
        a_pairs += 2, b_pairs += 2, count_pairs -= 2;
    }

    // Real part: aᵣ × bᵣ - aᵢ × bᵢ (using TwoProd and TwoSum)
    // First term: +aᵣ × bᵣ
    float64x2_t product_rr_f64x2 = vmulq_f64(a_real_f64x2, b_real_f64x2);
    float64x2_t error_rr_f64x2 = vnegq_f64(vfmsq_f64(product_rr_f64x2, a_real_f64x2, b_real_f64x2));
    float64x2_t tentative_sum_real_f64x2 = vaddq_f64(sum_real_f64x2, product_rr_f64x2);
    float64x2_t virtual_addend_real_f64x2 = vsubq_f64(tentative_sum_real_f64x2, sum_real_f64x2);
    float64x2_t error_sum_real_f64x2 = vaddq_f64(
        vsubq_f64(sum_real_f64x2, vsubq_f64(tentative_sum_real_f64x2, virtual_addend_real_f64x2)),
        vsubq_f64(product_rr_f64x2, virtual_addend_real_f64x2));
    sum_real_f64x2 = tentative_sum_real_f64x2;
    compensation_real_f64x2 = vaddq_f64(compensation_real_f64x2, vaddq_f64(error_sum_real_f64x2, error_rr_f64x2));
    // Second term: -aᵢ × bᵢ (negate product and error, then standard TwoSum)
    float64x2_t product_ii_f64x2 = vmulq_f64(a_imag_f64x2, b_imag_f64x2);
    float64x2_t error_ii_f64x2 = vnegq_f64(vfmsq_f64(product_ii_f64x2, a_imag_f64x2, b_imag_f64x2));
    float64x2_t neg_product_ii_f64x2 = vnegq_f64(product_ii_f64x2);
    float64x2_t neg_error_ii_f64x2 = vnegq_f64(error_ii_f64x2);
    tentative_sum_real_f64x2 = vaddq_f64(sum_real_f64x2, neg_product_ii_f64x2);
    virtual_addend_real_f64x2 = vsubq_f64(tentative_sum_real_f64x2, sum_real_f64x2);
    error_sum_real_f64x2 = vaddq_f64(
        vsubq_f64(sum_real_f64x2, vsubq_f64(tentative_sum_real_f64x2, virtual_addend_real_f64x2)),
        vsubq_f64(neg_product_ii_f64x2, virtual_addend_real_f64x2));
    sum_real_f64x2 = tentative_sum_real_f64x2;
    compensation_real_f64x2 = vaddq_f64(compensation_real_f64x2, vaddq_f64(error_sum_real_f64x2, neg_error_ii_f64x2));

    // Imag part: aᵣ × bᵢ + aᵢ × bᵣ (using TwoProd and TwoSum)
    // First term: +aᵣ × bᵢ
    float64x2_t product_ri_f64x2 = vmulq_f64(a_real_f64x2, b_imag_f64x2);
    float64x2_t error_ri_f64x2 = vnegq_f64(vfmsq_f64(product_ri_f64x2, a_real_f64x2, b_imag_f64x2));
    float64x2_t tentative_sum_imag_f64x2 = vaddq_f64(sum_imag_f64x2, product_ri_f64x2);
    float64x2_t virtual_addend_imag_f64x2 = vsubq_f64(tentative_sum_imag_f64x2, sum_imag_f64x2);
    float64x2_t error_sum_imag_f64x2 = vaddq_f64(
        vsubq_f64(sum_imag_f64x2, vsubq_f64(tentative_sum_imag_f64x2, virtual_addend_imag_f64x2)),
        vsubq_f64(product_ri_f64x2, virtual_addend_imag_f64x2));
    sum_imag_f64x2 = tentative_sum_imag_f64x2;
    compensation_imag_f64x2 = vaddq_f64(compensation_imag_f64x2, vaddq_f64(error_sum_imag_f64x2, error_ri_f64x2));
    // Second term: +aᵢ × bᵣ
    float64x2_t product_ir_f64x2 = vmulq_f64(a_imag_f64x2, b_real_f64x2);
    float64x2_t error_ir_f64x2 = vnegq_f64(vfmsq_f64(product_ir_f64x2, a_imag_f64x2, b_real_f64x2));
    tentative_sum_imag_f64x2 = vaddq_f64(sum_imag_f64x2, product_ir_f64x2);
    virtual_addend_imag_f64x2 = vsubq_f64(tentative_sum_imag_f64x2, sum_imag_f64x2);
    error_sum_imag_f64x2 = vaddq_f64(
        vsubq_f64(sum_imag_f64x2, vsubq_f64(tentative_sum_imag_f64x2, virtual_addend_imag_f64x2)),
        vsubq_f64(product_ir_f64x2, virtual_addend_imag_f64x2));
    sum_imag_f64x2 = tentative_sum_imag_f64x2;
    compensation_imag_f64x2 = vaddq_f64(compensation_imag_f64x2, vaddq_f64(error_sum_imag_f64x2, error_ir_f64x2));

    if (count_pairs) goto nk_dot_f64c_neon_cycle;
    // Compensated horizontal reduction preserving Dot2 error tracking
    result->real = nk_dot_stable_sum_f64x2_neon_(sum_real_f64x2, compensation_real_f64x2);
    result->imag = nk_dot_stable_sum_f64x2_neon_(sum_imag_f64x2, compensation_imag_f64x2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f64c_neon(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                          nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated conjugate dot product
    float64x2_t sum_real_f64x2 = vdupq_n_f64(0);
    float64x2_t sum_imag_f64x2 = vdupq_n_f64(0);
    float64x2_t compensation_real_f64x2 = vdupq_n_f64(0);
    float64x2_t compensation_imag_f64x2 = vdupq_n_f64(0);
    float64x2_t a_real_f64x2, a_imag_f64x2, b_real_f64x2, b_imag_f64x2;

nk_vdot_f64c_neon_cycle:
    if (count_pairs < 2) {
        nk_b128_vec_t a_tail, b_tail;
        nk_partial_load_b64x2_neon_(a_pairs, &a_tail, count_pairs * 2);
        nk_partial_load_b64x2_neon_(b_pairs, &b_tail, count_pairs * 2);
        float64x2_t zeros_f64x2 = vdupq_n_f64(0);
        a_real_f64x2 = vzip1q_f64(a_tail.f64x2, zeros_f64x2);
        a_imag_f64x2 = vzip2q_f64(a_tail.f64x2, zeros_f64x2);
        b_real_f64x2 = vzip1q_f64(b_tail.f64x2, zeros_f64x2);
        b_imag_f64x2 = vzip2q_f64(b_tail.f64x2, zeros_f64x2);
        count_pairs = 0;
    }
    else {
        float64x2x2_t a_f64x2x2 = vld2q_f64((nk_f64_t const *)a_pairs);
        float64x2x2_t b_f64x2x2 = vld2q_f64((nk_f64_t const *)b_pairs);
        a_real_f64x2 = a_f64x2x2.val[0];
        a_imag_f64x2 = a_f64x2x2.val[1];
        b_real_f64x2 = b_f64x2x2.val[0];
        b_imag_f64x2 = b_f64x2x2.val[1];
        a_pairs += 2, b_pairs += 2, count_pairs -= 2;
    }

    // Real part: aᵣ × bᵣ + aᵢ × bᵢ (using TwoProd and TwoSum)
    // First term: +aᵣ × bᵣ
    float64x2_t product_rr_f64x2 = vmulq_f64(a_real_f64x2, b_real_f64x2);
    float64x2_t error_rr_f64x2 = vnegq_f64(vfmsq_f64(product_rr_f64x2, a_real_f64x2, b_real_f64x2));
    float64x2_t tentative_sum_real_f64x2 = vaddq_f64(sum_real_f64x2, product_rr_f64x2);
    float64x2_t virtual_addend_real_f64x2 = vsubq_f64(tentative_sum_real_f64x2, sum_real_f64x2);
    float64x2_t error_sum_real_f64x2 = vaddq_f64(
        vsubq_f64(sum_real_f64x2, vsubq_f64(tentative_sum_real_f64x2, virtual_addend_real_f64x2)),
        vsubq_f64(product_rr_f64x2, virtual_addend_real_f64x2));
    sum_real_f64x2 = tentative_sum_real_f64x2;
    compensation_real_f64x2 = vaddq_f64(compensation_real_f64x2, vaddq_f64(error_sum_real_f64x2, error_rr_f64x2));
    // Second term: +aᵢ × bᵢ (conjugate: add instead of subtract)
    float64x2_t product_ii_f64x2 = vmulq_f64(a_imag_f64x2, b_imag_f64x2);
    float64x2_t error_ii_f64x2 = vnegq_f64(vfmsq_f64(product_ii_f64x2, a_imag_f64x2, b_imag_f64x2));
    tentative_sum_real_f64x2 = vaddq_f64(sum_real_f64x2, product_ii_f64x2);
    virtual_addend_real_f64x2 = vsubq_f64(tentative_sum_real_f64x2, sum_real_f64x2);
    error_sum_real_f64x2 = vaddq_f64(
        vsubq_f64(sum_real_f64x2, vsubq_f64(tentative_sum_real_f64x2, virtual_addend_real_f64x2)),
        vsubq_f64(product_ii_f64x2, virtual_addend_real_f64x2));
    sum_real_f64x2 = tentative_sum_real_f64x2;
    compensation_real_f64x2 = vaddq_f64(compensation_real_f64x2, vaddq_f64(error_sum_real_f64x2, error_ii_f64x2));

    // Imag part: aᵣ × bᵢ - aᵢ × bᵣ (using TwoProd and TwoSum)
    // First term: +aᵣ × bᵢ
    float64x2_t product_ri_f64x2 = vmulq_f64(a_real_f64x2, b_imag_f64x2);
    float64x2_t error_ri_f64x2 = vnegq_f64(vfmsq_f64(product_ri_f64x2, a_real_f64x2, b_imag_f64x2));
    float64x2_t tentative_sum_imag_f64x2 = vaddq_f64(sum_imag_f64x2, product_ri_f64x2);
    float64x2_t virtual_addend_imag_f64x2 = vsubq_f64(tentative_sum_imag_f64x2, sum_imag_f64x2);
    float64x2_t error_sum_imag_f64x2 = vaddq_f64(
        vsubq_f64(sum_imag_f64x2, vsubq_f64(tentative_sum_imag_f64x2, virtual_addend_imag_f64x2)),
        vsubq_f64(product_ri_f64x2, virtual_addend_imag_f64x2));
    sum_imag_f64x2 = tentative_sum_imag_f64x2;
    compensation_imag_f64x2 = vaddq_f64(compensation_imag_f64x2, vaddq_f64(error_sum_imag_f64x2, error_ri_f64x2));
    // Second term: -aᵢ × bᵣ (conjugate: negate product and error, then standard TwoSum)
    float64x2_t product_ir_f64x2 = vmulq_f64(a_imag_f64x2, b_real_f64x2);
    float64x2_t error_ir_f64x2 = vnegq_f64(vfmsq_f64(product_ir_f64x2, a_imag_f64x2, b_real_f64x2));
    float64x2_t neg_product_ir_f64x2 = vnegq_f64(product_ir_f64x2);
    float64x2_t neg_error_ir_f64x2 = vnegq_f64(error_ir_f64x2);
    tentative_sum_imag_f64x2 = vaddq_f64(sum_imag_f64x2, neg_product_ir_f64x2);
    virtual_addend_imag_f64x2 = vsubq_f64(tentative_sum_imag_f64x2, sum_imag_f64x2);
    error_sum_imag_f64x2 = vaddq_f64(
        vsubq_f64(sum_imag_f64x2, vsubq_f64(tentative_sum_imag_f64x2, virtual_addend_imag_f64x2)),
        vsubq_f64(neg_product_ir_f64x2, virtual_addend_imag_f64x2));
    sum_imag_f64x2 = tentative_sum_imag_f64x2;
    compensation_imag_f64x2 = vaddq_f64(compensation_imag_f64x2, vaddq_f64(error_sum_imag_f64x2, neg_error_ir_f64x2));

    if (count_pairs) goto nk_vdot_f64c_neon_cycle;
    // Compensated horizontal reduction preserving Dot2 error tracking
    result->real = nk_dot_stable_sum_f64x2_neon_(sum_real_f64x2, compensation_real_f64x2);
    result->imag = nk_dot_stable_sum_f64x2_neon_(sum_imag_f64x2, compensation_imag_f64x2);
    return nk_success_k;
}
#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

NUMKONG_API nk_status_t nk_dot_bf16_neon(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                         nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_bf16_through_f32_neon_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f16_neon(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars, nk_size_t count_scalars,
                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_dot_f16_through_f32_neon_(a_scalars, b_scalars, count_scalars, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e4m3_neon(nk_e4m3_t const *a_scalars, nk_e4m3_t const *b_scalars,
                                         nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float16x8_t a_f16x8, b_f16x8;
    float32x4_t sum_low_f32x4 = vdupq_n_f32(0), sum_high_f32x4 = vdupq_n_f32(0);
nk_dot_e4m3_neon_cycle:
    if (count_scalars < 8) {
        nk_b64_vec_t a_vec, b_vec;
        nk_partial_load_b8x8_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x8_neon_(b_scalars, &b_vec, count_scalars);
        a_f16x8 = nk_e4m3x8_to_f16x8_neon_(a_vec.u8x8);
        b_f16x8 = nk_e4m3x8_to_f16x8_neon_(b_vec.u8x8);
        count_scalars = 0;
    }
    else {
        a_f16x8 = nk_e4m3x8_to_f16x8_neon_(vld1_u8(a_scalars));
        b_f16x8 = nk_e4m3x8_to_f16x8_neon_(vld1_u8(b_scalars));
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    float32x4_t a_low_f32x4 = vcvt_f32_f16(vget_low_f16(a_f16x8));
    float32x4_t a_high_f32x4 = vcvt_high_f32_f16(a_f16x8);
    float32x4_t b_low_f32x4 = vcvt_f32_f16(vget_low_f16(b_f16x8));
    float32x4_t b_high_f32x4 = vcvt_high_f32_f16(b_f16x8);
    sum_low_f32x4 = vfmaq_f32(sum_low_f32x4, a_low_f32x4, b_low_f32x4);
    sum_high_f32x4 = vfmaq_f32(sum_high_f32x4, a_high_f32x4, b_high_f32x4);
    if (count_scalars) goto nk_dot_e4m3_neon_cycle;
    *result = vaddvq_f32(vaddq_f32(sum_low_f32x4, sum_high_f32x4));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_neon(nk_e5m2_t const *a_scalars, nk_e5m2_t const *b_scalars,
                                         nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float16x8_t a_f16x8, b_f16x8;
    float32x4_t sum_low_f32x4 = vdupq_n_f32(0), sum_high_f32x4 = vdupq_n_f32(0);
nk_dot_e5m2_neon_cycle:
    if (count_scalars < 8) {
        nk_b64_vec_t a_vec, b_vec;
        nk_partial_load_b8x8_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x8_neon_(b_scalars, &b_vec, count_scalars);
        a_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(a_vec.u8x8, 8));
        b_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(b_vec.u8x8, 8));
        count_scalars = 0;
    }
    else {
        a_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vld1_u8(a_scalars), 8));
        b_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vld1_u8(b_scalars), 8));
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    float32x4_t a_low_f32x4 = vcvt_f32_f16(vget_low_f16(a_f16x8));
    float32x4_t a_high_f32x4 = vcvt_high_f32_f16(a_f16x8);
    float32x4_t b_low_f32x4 = vcvt_f32_f16(vget_low_f16(b_f16x8));
    float32x4_t b_high_f32x4 = vcvt_high_f32_f16(b_f16x8);
    sum_low_f32x4 = vfmaq_f32(sum_low_f32x4, a_low_f32x4, b_low_f32x4);
    sum_high_f32x4 = vfmaq_f32(sum_high_f32x4, a_high_f32x4, b_high_f32x4);
    if (count_scalars) goto nk_dot_e5m2_neon_cycle;
    *result = vaddvq_f32(vaddq_f32(sum_low_f32x4, sum_high_f32x4));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e2m3_neon(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars,
                                         nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float16x8_t a_low_f16x8, a_high_f16x8, b_low_f16x8, b_high_f16x8;
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
    // x16 TBL path: process 16 elements per iteration via lookup table upcast
nk_dot_e2m3_neon_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_neon_(b_scalars, &b_vec, count_scalars);
        nk_e2m3x16_to_f16x8x2_neon_(a_vec.u8x16, &a_low_f16x8, &a_high_f16x8);
        nk_e2m3x16_to_f16x8x2_neon_(b_vec.u8x16, &b_low_f16x8, &b_high_f16x8);
        count_scalars = 0;
    }
    else {
        nk_e2m3x16_to_f16x8x2_neon_(vld1q_u8(a_scalars), &a_low_f16x8, &a_high_f16x8);
        nk_e2m3x16_to_f16x8x2_neon_(vld1q_u8(b_scalars), &b_low_f16x8, &b_high_f16x8);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }
    sum_f32x4 = vfmaq_f32(sum_f32x4, vcvt_f32_f16(vget_low_f16(a_low_f16x8)), vcvt_f32_f16(vget_low_f16(b_low_f16x8)));
    sum_f32x4 = vfmaq_f32(sum_f32x4, vcvt_high_f32_f16(a_low_f16x8), vcvt_high_f32_f16(b_low_f16x8));
    sum_f32x4 = vfmaq_f32(sum_f32x4, vcvt_f32_f16(vget_low_f16(a_high_f16x8)),
                          vcvt_f32_f16(vget_low_f16(b_high_f16x8)));
    sum_f32x4 = vfmaq_f32(sum_f32x4, vcvt_high_f32_f16(a_high_f16x8), vcvt_high_f32_f16(b_high_f16x8));
    if (count_scalars) goto nk_dot_e2m3_neon_cycle;
    *result = vaddvq_f32(sum_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e3m2_neon(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars,
                                         nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float16x8_t a_low_f16x8, a_high_f16x8, b_low_f16x8, b_high_f16x8;
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
    // x16 TBL path: process 16 elements per iteration via lookup table upcast
nk_dot_e3m2_neon_cycle:
    if (count_scalars < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_neon_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b8x16_neon_(b_scalars, &b_vec, count_scalars);
        nk_e3m2x16_to_f16x8x2_neon_(a_vec.u8x16, &a_low_f16x8, &a_high_f16x8);
        nk_e3m2x16_to_f16x8x2_neon_(b_vec.u8x16, &b_low_f16x8, &b_high_f16x8);
        count_scalars = 0;
    }
    else {
        nk_e3m2x16_to_f16x8x2_neon_(vld1q_u8(a_scalars), &a_low_f16x8, &a_high_f16x8);
        nk_e3m2x16_to_f16x8x2_neon_(vld1q_u8(b_scalars), &b_low_f16x8, &b_high_f16x8);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }
    sum_f32x4 = vfmaq_f32(sum_f32x4, vcvt_f32_f16(vget_low_f16(a_low_f16x8)), vcvt_f32_f16(vget_low_f16(b_low_f16x8)));
    sum_f32x4 = vfmaq_f32(sum_f32x4, vcvt_high_f32_f16(a_low_f16x8), vcvt_high_f32_f16(b_low_f16x8));
    sum_f32x4 = vfmaq_f32(sum_f32x4, vcvt_f32_f16(vget_low_f16(a_high_f16x8)),
                          vcvt_f32_f16(vget_low_f16(b_high_f16x8)));
    sum_f32x4 = vfmaq_f32(sum_f32x4, vcvt_high_f32_f16(a_high_f16x8), vcvt_high_f32_f16(b_high_f16x8));
    if (count_scalars) goto nk_dot_e3m2_neon_cycle;
    *result = vaddvq_f32(sum_f32x4);
    return nk_success_k;
}
#pragma endregion F16 and BF16 Floats

#pragma region Binary

NUMKONG_API nk_status_t nk_dot_u1_neon(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n_bits / NUMKONG_BITS_PER_BYTE;
    nk_u32_t dot = 0;
    nk_size_t i = 0;
    while (i + 16 <= n_bytes) {
        uint8x16_t popcount_u8x16 = vdupq_n_u8(0);
        for (nk_size_t cycle = 0; cycle < 31 && i + 16 <= n_bytes; ++cycle, i += 16) {
            uint8x16_t a_u8x16 = vld1q_u8(a + i);
            uint8x16_t b_u8x16 = vld1q_u8(b + i);
            popcount_u8x16 = vaddq_u8(popcount_u8x16, vcntq_u8(vandq_u8(a_u8x16, b_u8x16)));
        }
        dot += (nk_u32_t)vaddlvq_u8(popcount_u8x16);
    }
    for (; i != n_bytes; ++i) dot += nk_u1x8_popcount_(a[i] & b[i]);
    *result = dot;
    return nk_success_k;
}
#pragma endregion Binary

NUMKONG_API nk_status_t nk_dot_f16c_neon(nk_f16c_t const *a_pairs, nk_f16c_t const *b_pairs, nk_size_t count_pairs,
                                         nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t sum_real_f32x4 = vdupq_n_f32(0);
    float32x4_t sum_imag_f32x4 = vdupq_n_f32(0);
    while (count_pairs >= 4) {
        int16x4x2_t a_i16x4x2 = vld2_s16((short *)a_pairs);
        int16x4x2_t b_i16x4x2 = vld2_s16((short *)b_pairs);
        float32x4_t a_real_f32x4 = vcvt_f32_f16(vreinterpret_f16_s16(a_i16x4x2.val[0]));
        float32x4_t a_imag_f32x4 = vcvt_f32_f16(vreinterpret_f16_s16(a_i16x4x2.val[1]));
        float32x4_t b_real_f32x4 = vcvt_f32_f16(vreinterpret_f16_s16(b_i16x4x2.val[0]));
        float32x4_t b_imag_f32x4 = vcvt_f32_f16(vreinterpret_f16_s16(b_i16x4x2.val[1]));
        sum_real_f32x4 = vfmaq_f32(sum_real_f32x4, a_real_f32x4, b_real_f32x4);
        sum_real_f32x4 = vfmsq_f32(sum_real_f32x4, a_imag_f32x4, b_imag_f32x4);
        sum_imag_f32x4 = vfmaq_f32(sum_imag_f32x4, a_real_f32x4, b_imag_f32x4);
        sum_imag_f32x4 = vfmaq_f32(sum_imag_f32x4, a_imag_f32x4, b_real_f32x4);
        count_pairs -= 4, a_pairs += 4, b_pairs += 4;
    }
    nk_f32c_t tail_result;
    nk_dot_f16c_serial_(a_pairs, b_pairs, count_pairs, &tail_result);
    result->real = tail_result.real + vaddvq_f32(sum_real_f32x4);
    result->imag = tail_result.imag + vaddvq_f32(sum_imag_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f16c_neon(nk_f16c_t const *a_pairs, nk_f16c_t const *b_pairs, nk_size_t count_pairs,
                                          nk_f32c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    float32x4_t sum_real_f32x4 = vdupq_n_f32(0);
    float32x4_t sum_imag_f32x4 = vdupq_n_f32(0);
    while (count_pairs >= 4) {
        int16x4x2_t a_i16x4x2 = vld2_s16((short *)a_pairs);
        int16x4x2_t b_i16x4x2 = vld2_s16((short *)b_pairs);
        float32x4_t a_real_f32x4 = vcvt_f32_f16(vreinterpret_f16_s16(a_i16x4x2.val[0]));
        float32x4_t a_imag_f32x4 = vcvt_f32_f16(vreinterpret_f16_s16(a_i16x4x2.val[1]));
        float32x4_t b_real_f32x4 = vcvt_f32_f16(vreinterpret_f16_s16(b_i16x4x2.val[0]));
        float32x4_t b_imag_f32x4 = vcvt_f32_f16(vreinterpret_f16_s16(b_i16x4x2.val[1]));
        sum_real_f32x4 = vfmaq_f32(sum_real_f32x4, a_real_f32x4, b_real_f32x4);
        sum_real_f32x4 = vfmaq_f32(sum_real_f32x4, a_imag_f32x4, b_imag_f32x4);
        sum_imag_f32x4 = vfmaq_f32(sum_imag_f32x4, a_real_f32x4, b_imag_f32x4);
        sum_imag_f32x4 = vfmsq_f32(sum_imag_f32x4, a_imag_f32x4, b_real_f32x4);
        count_pairs -= 4, a_pairs += 4, b_pairs += 4;
    }
    nk_f32c_t tail_result;
    nk_vdot_f16c_serial_(a_pairs, b_pairs, count_pairs, &tail_result);
    result->real = tail_result.real + vaddvq_f32(sum_real_f32x4);
    result->imag = tail_result.imag + vaddvq_f32(sum_imag_f32x4);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_nvfp4_neon(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                          nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_dot_nvfp4x128_state_neon_t state;
    nk_dot_nvfp4x128_operand_neon_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_nvfp4x128_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_neon_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_neon_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_neon_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_neon_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_nvfp4x128_update_neon(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_neon(&state, &state, &state, &state, n, &sums_vec);
    *result = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_mxfp4_neon(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                          nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_i8x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp4x128_neon_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp4x128_neon_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp4x128_neon_(nk_mxfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp4x128_neon_(nk_mxfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_i8x128_update_neon(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, -2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_neon(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_i8x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp6e2m3x128_neon_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_i8x128_update_neon(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, -6);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_neon(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_f32x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e3m2x128_neon_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e3m2x128_neon_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e3m2x128_neon_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp6e3m2x128_neon_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_neon(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_neon(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_f32x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_neon_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_neon_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_neon_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp8e4m3x128_neon_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_neon(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_neon(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_neon_t state;
    nk_dot_ue8m0_f32x128_operand_neon_t a_operand, b_operand;
    nk_dot_ue8m0_init_neon(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_neon_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_neon_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_neon_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp8e5m2x128_neon_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_neon(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_dot_from_wide_f32_neon_(&state, n, 0);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_nvfp4_neon(               //
    nk_nvfp4_cref_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(count, nk_nvfp4_k);
    // Sums dot the run with ones and squares dot it with itself; other strides step one block
    nk_dot_nvfp4x128_state_neon_t sum_state, sumsq_state;
    nk_dot_nvfp4x128_operand_neon_t ones_operand, operand;
    nk_b128_vec_t sums_vec;
    nk_nvfp4x128_ones_neon_(&ones_operand);
    nk_dot_nvfp4x128_init_neon(&sum_state), nk_dot_nvfp4x128_init_neon(&sumsq_state);
    nk_size_t const step_dimensions = stride == 8 ? 128 : 16;
    for (nk_size_t dimensions = 0; dimensions < count; dimensions += step_dimensions) {
        nk_size_t const active_dimensions = count - dimensions < step_dimensions ? count - dimensions : step_dimensions;
        nk_nvfp4_cref_t source;
        source.elements = data->elements + dimensions / 16 * stride;
        source.scales = data->scales + dimensions / 16 * (stride / 8), source.tensor_scale = data->tensor_scale;
        if (active_dimensions == 128) nk_load_nvfp4x128_neon_(source, &operand);
        else nk_partial_load_nvfp4x128_neon_(source, &operand, active_dimensions);
        nk_dot_nvfp4x128_update_neon(&sum_state, operand, ones_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_neon(&sumsq_state, operand, operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_neon(&sum_state, &sumsq_state, &sum_state, &sumsq_state, count, &sums_vec);
    *sum_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], data->tensor_scale, NUMKONG_NULL);
    *sumsq_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], data->tensor_scale, data->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE

#endif // NUMKONG_TARGET_NEON

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEON_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOT_NEON_H
