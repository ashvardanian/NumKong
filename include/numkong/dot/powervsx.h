/**
 *  @file include/numkong/dot/powervsx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated dot products for POWER9 VSX.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_powervsx_instructions Power9 VSX Dot Product Instructions
 *
 *  Key Power9 VSX instructions for dot products:
 *
 *  @verbatim
 *  Intrinsic                        Instruction           POWER9
 *  vec_madd(a, b, c)                XVMADDADP/XVMADDASP   5cy  FMA: a×b+c
 *  vec_msub(a, b, c)                XVMSUBADP/XVMSUBASP   5cy  FMS: a×b−c
 *  vec_msum(a, b, c)                VMSUMUBM/VMSUMMBM     5cy  i8/u8 widen-mul-sum → i32/u32
 *  vec_msum(a, b, c)                VMSUMSHM/VMSUMUHM     5cy  i16/u16 widen-mul-sum → i32/u32
 *  vec_doublee(a)                   XVCVSPDP              3cy  Widen even f32 lanes → f64x2
 *  vec_doubleo(a)                   XVCVSPDP (odd)        3cy  Widen odd f32 lanes → f64x2
 *  vec_unpackh(a)                   VUPKHSB/VUPKHSH       2cy  Sign-extend high: i8→i16/i16→i32
 *  vec_unpackl(a)                   VUPKLSB/VUPKLSH       2cy  Sign-extend low: i8→i16, i16→i32
 *  vec_xor(a, b)                    VXOR/XXLXOR           1cy  Bitwise XOR
 *  vec_xl(offset, address)          LXV                   5cy  Aligned 16-byte load
 *  vec_xl_len(address, length)      LXVL                  5cy  Partial load, zero-fills tail
 *  vec_extract_fp32_from_shorth     XVCVHPSP (high)       5cy  f16x4 → f32x4 from high half
 *  vec_extract_fp32_from_shortl     XVCVHPSP (low)        5cy  f16x4 → f32x4 from low half
 *  vec_popcnt(a)                    VPOPCNTB/H/W/D        2cy  Per-element popcount
 *  vec_sum4s(a, b)                  VSUM4UBS/VSUM4SBS     5cy  Sum groups of 4 bytes → i32/u32
 *  vec_sums(a, b)                   VSUMSWS               5cy  i32x4 horiz sum → i32 in lane 3
 *  @endverbatim
 *
 *  Power9 (POWER ISA 3.0) provides @c vec_xl_len for partial loads that zero-fill unused bytes,
 *  enabling branchless tail handling: zero × anything = zero, so partial vectors contribute no
 *  spurious terms to dot-product accumulators.
 *
 *  @section dot_powervsx_stateful Stateful Streaming Logic
 *
 *  For memory-optimal tiled algorithms, this file defines state structures and force-inlined
 *  @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_f32x2 state for f32 inputs with double-precision accumulation,
 *  - nk_dot_f64x2 state with Dot2 stable dot-products for f64 inputs,
 *  - nk_dot_bf16x8 state for bf16 inputs with f32 accumulation,
 *  - nk_dot_f16x8 state for f16 inputs with f32 accumulation,
 *  - nk_dot_i8x16 state for i8 inputs with i32 accumulation,
 *  - nk_dot_u8x16 state for u8 inputs with u32 accumulation,
 *  - nk_dot_u1x128 state for binary inputs with u64 popcount accumulation.
 */
#ifndef NUMKONG_DOT_POWERVSX_H
#define NUMKONG_DOT_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/types.h"         // `nk_vu8x16_t`
#include "numkong/scalar/serial.h" // `nk_f32_tensor_scaled_serial_`
#include "numkong/cast/powervsx.h" // `nk_e4m3x4_to_f32x4_powervsx_`, `nk_u8x16_to_u32x4x4_powervsx_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

/** Horizontal sum of 4 f32 lanes → scalar f32. */
NUMKONG_INLINE nk_f32_t nk_hsum_f32x4_powervsx_(nk_vf32x4_t values_f32x4) {
    // Rotate by 8 bytes (2 floats) and add → {v[0]+v[2], v[1]+v[3], ...}
    nk_vf32x4_t rotated_f32x4 = vec_sld(values_f32x4, values_f32x4, 8);
    nk_vf32x4_t partial_f32x4 = vec_add(values_f32x4, rotated_f32x4);
    // Rotate by 4 bytes (1 float) and add → {v[0]+v[1]+v[2]+v[3], ...}
    nk_vf32x4_t shifted_f32x4 = vec_sld(partial_f32x4, partial_f32x4, 4);
    nk_vf32x4_t total_f32x4 = vec_add(partial_f32x4, shifted_f32x4);
    return vec_extract(total_f32x4, 0);
}

/** Horizontal sum of 2 f64 lanes → scalar f64 via xxpermdi (1 domain crossing). */
NUMKONG_INLINE nk_f64_t nk_hsum_f64x2_powervsx_(nk_vf64x2_t values_f64x2) {
    nk_vf64x2_t swapped_f64x2 = vec_xxpermdi(values_f64x2, values_f64x2, 2);
    nk_vf64x2_t sum_f64x2 = vec_add(values_f64x2, swapped_f64x2);
    return vec_extract(sum_f64x2, 0);
}

/** Horizontal sum of 4 signed i32 lanes → scalar i32. */
NUMKONG_INLINE nk_i32_t nk_hsum_i32x4_powervsx_(nk_vi32x4_t values_i32x4) {
    // vec_sums reduces i32x4 → i32 in lane 3 of the result
    nk_vi32x4_t zero_i32x4 = vec_splats((nk_i32_t)0);
    nk_vi32x4_t sums_i32x4 = vec_sums(values_i32x4, zero_i32x4);
    return vec_extract(sums_i32x4, 3);
}

/** Horizontal sum of 4 unsigned u32 lanes → scalar u32. */
NUMKONG_INLINE nk_u32_t nk_hsum_u32x4_powervsx_(nk_vu32x4_t values_u32x4) {
    // Rotate by 8 bytes (2 ints) and add → {v[0]+v[2], v[1]+v[3], ...}
    nk_vu32x4_t rotated_u32x4 = vec_sld(values_u32x4, values_u32x4, 8);
    nk_vu32x4_t partial_u32x4 = vec_add(values_u32x4, rotated_u32x4);
    // Rotate by 4 bytes (1 int) and add → {v[0]+v[1]+v[2]+v[3], ...}
    nk_vu32x4_t shifted_u32x4 = vec_sld(partial_u32x4, partial_u32x4, 4);
    nk_vu32x4_t total_u32x4 = vec_add(partial_u32x4, shifted_u32x4);
    return vec_extract(total_u32x4, 0);
}

/** Horizontal sum of 2 unsigned u64 lanes → scalar u64 via xxpermdi. */
NUMKONG_INLINE nk_u64_t nk_hsum_u64x2_powervsx_(nk_vu64x2_t values_u64x2) {
    nk_vu64x2_t swapped_u64x2 = vec_xxpermdi(values_u64x2, values_u64x2, 2);
    nk_vu64x2_t sum_u64x2 = vec_add(values_u64x2, swapped_u64x2);
    return vec_extract(sum_u64x2, 0);
}

/** Compensated horizontal sum of 2 f64 lanes via TwoSum. */
NUMKONG_INLINE nk_f64_t nk_dot_stable_sum_f64x2_powervsx_(nk_vf64x2_t sum_f64x2, nk_vf64x2_t compensation_f64x2) {
    // Zero NaN compensation lanes, which overflow leaves beside infinite sums
    compensation_f64x2 = vec_sel(vec_splats(0.0), compensation_f64x2,
                                 (nk_vu64x2_t)vec_cmpeq(compensation_f64x2, compensation_f64x2));
    // TwoSum merge of sum + compensation (2-wide)
    nk_vf64x2_t tentative_sum_f64x2 = vec_add(sum_f64x2, compensation_f64x2);
    nk_vf64x2_t virtual_addend_f64x2 = vec_sub(tentative_sum_f64x2, sum_f64x2);
    nk_vf64x2_t rounding_error_f64x2 = vec_add(vec_sub(sum_f64x2, vec_sub(tentative_sum_f64x2, virtual_addend_f64x2)),
                                               vec_sub(compensation_f64x2, virtual_addend_f64x2));
    // Scalar TwoSum 2 → 1
    nk_f64_t lower_sum = vec_extract(tentative_sum_f64x2, 0);
    nk_f64_t upper_sum = vec_extract(tentative_sum_f64x2, 1);
    nk_f64_t lower_error = vec_extract(rounding_error_f64x2, 0);
    nk_f64_t upper_error = vec_extract(rounding_error_f64x2, 1);
    nk_f64_t tentative_sum = lower_sum + upper_sum;
    nk_f64_t virtual_addend = tentative_sum - lower_sum;
    nk_f64_t rounding_error = (lower_sum - (tentative_sum - virtual_addend)) + (upper_sum - virtual_addend);
    return nk_f64_compensated_sum_(tentative_sum, lower_error + upper_error + rounding_error);
}

/** Dot2 step, sum += a × b, mirroring @c nk_dot2_f64_serial_: TwoProd through FMA, then TwoSum. */
NUMKONG_INLINE void nk_dot2_f64x2_powervsx_(nk_vf64x2_t *sum_f64x2, nk_vf64x2_t *compensation_f64x2,
                                            nk_vf64x2_t a_f64x2, nk_vf64x2_t b_f64x2) {
    nk_vf64x2_t product_f64x2 = vec_mul(a_f64x2, b_f64x2);
    nk_vf64x2_t product_error_f64x2 = vec_msub(a_f64x2, b_f64x2, product_f64x2);
    nk_vf64x2_t tentative_sum_f64x2 = vec_add(*sum_f64x2, product_f64x2);
    nk_vf64x2_t virtual_addend_f64x2 = vec_sub(tentative_sum_f64x2, *sum_f64x2);
    nk_vf64x2_t sum_error_f64x2 = vec_add(vec_sub(*sum_f64x2, vec_sub(tentative_sum_f64x2, virtual_addend_f64x2)),
                                          vec_sub(product_f64x2, virtual_addend_f64x2));
    *sum_f64x2 = tentative_sum_f64x2;
    *compensation_f64x2 = vec_add(*compensation_f64x2, vec_add(sum_error_f64x2, product_error_f64x2));
}

/**
 *  @brief Running state for 128-bit dot accumulation over f32 scalars on Power VSX.
 *
 *  Processes 2 f32 values at a time, upcasting to f64 for accumulation to avoid
 *  catastrophic cancellation in long reductions.
 */
typedef struct nk_dot_f32x2_state_powervsx_t {
    nk_vf64x2_t sum_f64x2;
} nk_dot_f32x2_state_powervsx_t;

NUMKONG_INLINE void nk_dot_f32x2_init_powervsx(nk_dot_f32x2_state_powervsx_t *state) {
    state->sum_f64x2 = vec_splats((nk_f64_t)0);
}

NUMKONG_INLINE void nk_dot_f32x2_update_powervsx(nk_dot_f32x2_state_powervsx_t *state, nk_b64_vec_t a, nk_b64_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Load 8 bytes (2 f32s) into a vector register, zero-filling the upper 8 bytes
    nk_vf32x4_t a_f32x4 = vec_xl_len((nk_f32_t *)a.f32s, 8);
    nk_vf32x4_t b_f32x4 = vec_xl_len((nk_f32_t *)b.f32s, 8);
    // Widen even lanes (the two f32 values) → f64x2
    nk_vf64x2_t a_f64x2 = vec_doublee(a_f32x4);
    nk_vf64x2_t b_f64x2 = vec_doublee(b_f32x4);
    // Permute to get {lane0, lane2} → {a[0], a[1]} as f64x2
    a_f64x2 = vec_xxpermdi(a_f64x2, vec_doubleo(a_f32x4), 0);
    b_f64x2 = vec_xxpermdi(b_f64x2, vec_doubleo(b_f32x4), 0);
    state->sum_f64x2 = vec_madd(a_f64x2, b_f64x2, state->sum_f64x2);
}

NUMKONG_INLINE void nk_dot_f32x2_finalize_powervsx(                                             //
    nk_dot_f32x2_state_powervsx_t const *state_a, nk_dot_f32x2_state_powervsx_t const *state_b, //
    nk_dot_f32x2_state_powervsx_t const *state_c, nk_dot_f32x2_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    nk_vf64x2_t sum_a_f64x2 = vec_add(state_a->sum_f64x2, vec_xxpermdi(state_a->sum_f64x2, state_a->sum_f64x2, 2));
    nk_vf64x2_t sum_b_f64x2 = vec_add(state_b->sum_f64x2, vec_xxpermdi(state_b->sum_f64x2, state_b->sum_f64x2, 2));
    nk_vf64x2_t sum_c_f64x2 = vec_add(state_c->sum_f64x2, vec_xxpermdi(state_c->sum_f64x2, state_c->sum_f64x2, 2));
    nk_vf64x2_t sum_d_f64x2 = vec_add(state_d->sum_f64x2, vec_xxpermdi(state_d->sum_f64x2, state_d->sum_f64x2, 2));
    result->vf64x2s[0] = vec_xxpermdi(sum_a_f64x2, sum_b_f64x2, 0);
    result->vf64x2s[1] = vec_xxpermdi(sum_c_f64x2, sum_d_f64x2, 0);
}

/**
 *  @brief Running state for 128-bit dot accumulation over f64 scalars on Power VSX.
 *
 *  Uses the Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated dot product.
 */
typedef struct nk_dot_f64x2_state_powervsx_t {
    nk_vf64x2_t sum_f64x2;
    nk_vf64x2_t compensation_f64x2;
} nk_dot_f64x2_state_powervsx_t;

NUMKONG_INLINE void nk_dot_f64x2_init_powervsx(nk_dot_f64x2_state_powervsx_t *state) {
    state->sum_f64x2 = vec_splats((nk_f64_t)0);
    state->compensation_f64x2 = vec_splats((nk_f64_t)0);
}

NUMKONG_INLINE void nk_dot_f64x2_update_powervsx(nk_dot_f64x2_state_powervsx_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_vf64x2_t sum_f64x2 = state->sum_f64x2;
    nk_vf64x2_t compensation_f64x2 = state->compensation_f64x2;
    nk_vf64x2_t a_f64x2 = a.vf64x2;
    nk_vf64x2_t b_f64x2 = b.vf64x2;

    // TwoProd: product = a × b, error = msub(a, b, product) captures rounding error
    nk_vf64x2_t product_f64x2 = vec_mul(a_f64x2, b_f64x2);
    nk_vf64x2_t product_error_f64x2 = vec_msub(a_f64x2, b_f64x2, product_f64x2);

    // TwoSum: (t, q) = TwoSum(sum, product) where t = sum + product rounded, q = error
    nk_vf64x2_t tentative_sum_f64x2 = vec_add(sum_f64x2, product_f64x2);
    nk_vf64x2_t virtual_addend_f64x2 = vec_sub(tentative_sum_f64x2, sum_f64x2);
    nk_vf64x2_t sum_error_f64x2 = vec_add(vec_sub(sum_f64x2, vec_sub(tentative_sum_f64x2, virtual_addend_f64x2)),
                                          vec_sub(product_f64x2, virtual_addend_f64x2));

    // Update: sum = t, compensation += q + r
    state->sum_f64x2 = tentative_sum_f64x2;
    state->compensation_f64x2 = vec_add(compensation_f64x2, vec_add(sum_error_f64x2, product_error_f64x2));
}

NUMKONG_INLINE void nk_dot_f64x2_finalize_powervsx(                                             //
    nk_dot_f64x2_state_powervsx_t const *state_a, nk_dot_f64x2_state_powervsx_t const *state_b, //
    nk_dot_f64x2_state_powervsx_t const *state_c, nk_dot_f64x2_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    // Compensated horizontal reduction preserving Dot2 error tracking per state
    result->f64s[0] = nk_dot_stable_sum_f64x2_powervsx_(state_a->sum_f64x2, state_a->compensation_f64x2);
    result->f64s[1] = nk_dot_stable_sum_f64x2_powervsx_(state_b->sum_f64x2, state_b->compensation_f64x2);
    result->f64s[2] = nk_dot_stable_sum_f64x2_powervsx_(state_c->sum_f64x2, state_c->compensation_f64x2);
    result->f64s[3] = nk_dot_stable_sum_f64x2_powervsx_(state_d->sum_f64x2, state_d->compensation_f64x2);
}

/**
 *  @brief Running state for 128-bit dot accumulation over bf16 scalars on Power VSX.
 *
 *  Processes 8 bf16 values at a time (128 bits), converting to f32 via vec_mergeh/mergel
 *  with zero for accumulation.
 */
typedef struct nk_dot_bf16x8_state_powervsx_t {
    nk_vf32x4_t sum_f32x4;
} nk_dot_bf16x8_state_powervsx_t;

NUMKONG_INLINE void nk_dot_bf16x8_init_powervsx(nk_dot_bf16x8_state_powervsx_t *state) {
    state->sum_f32x4 = vec_splats((nk_f32_t)0);
}

NUMKONG_INLINE void nk_dot_bf16x8_update_powervsx(nk_dot_bf16x8_state_powervsx_t *state, nk_b128_vec_t a,
                                                  nk_b128_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Convert bf16 → f32 inline: merge with zero puts bf16 bits in upper 16 of each f32
    nk_vu16x8_t zero_u16x8 = vec_splats((nk_u16_t)0);
    nk_vu16x8_t a_u16x8 = a.vu16x8;
    nk_vu16x8_t b_u16x8 = b.vu16x8;
    nk_vf32x4_t a_high_f32x4 = (nk_vf32x4_t)vec_mergeh(zero_u16x8, a_u16x8);
    nk_vf32x4_t a_low_f32x4 = (nk_vf32x4_t)vec_mergel(zero_u16x8, a_u16x8);
    nk_vf32x4_t b_high_f32x4 = (nk_vf32x4_t)vec_mergeh(zero_u16x8, b_u16x8);
    nk_vf32x4_t b_low_f32x4 = (nk_vf32x4_t)vec_mergel(zero_u16x8, b_u16x8);
    state->sum_f32x4 = vec_madd(a_high_f32x4, b_high_f32x4, state->sum_f32x4);
    state->sum_f32x4 = vec_madd(a_low_f32x4, b_low_f32x4, state->sum_f32x4);
}

NUMKONG_INLINE void nk_dot_bf16x8_finalize_powervsx(                                              //
    nk_dot_bf16x8_state_powervsx_t const *state_a, nk_dot_bf16x8_state_powervsx_t const *state_b, //
    nk_dot_bf16x8_state_powervsx_t const *state_c, nk_dot_bf16x8_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    nk_vf32x4_t a_f32x4 = state_a->sum_f32x4, b_f32x4 = state_b->sum_f32x4, c_f32x4 = state_c->sum_f32x4,
                d_f32x4 = state_d->sum_f32x4;
    nk_vf32x4_t transpose_ab_low_f32x4 = vec_mergeh(a_f32x4, b_f32x4);
    nk_vf32x4_t transpose_cd_low_f32x4 = vec_mergeh(c_f32x4, d_f32x4);
    nk_vf32x4_t transpose_ab_high_f32x4 = vec_mergel(a_f32x4, b_f32x4);
    nk_vf32x4_t transpose_cd_high_f32x4 = vec_mergel(c_f32x4, d_f32x4);
    nk_vf32x4_t sum_lane0_f32x4 = (nk_vf32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_low_f32x4,
                                                            (nk_vu64x2_t)transpose_cd_low_f32x4, 0);
    nk_vf32x4_t sum_lane1_f32x4 = (nk_vf32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_low_f32x4,
                                                            (nk_vu64x2_t)transpose_cd_low_f32x4, 3);
    nk_vf32x4_t sum_lane2_f32x4 = (nk_vf32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_high_f32x4,
                                                            (nk_vu64x2_t)transpose_cd_high_f32x4, 0);
    nk_vf32x4_t sum_lane3_f32x4 = (nk_vf32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_high_f32x4,
                                                            (nk_vu64x2_t)transpose_cd_high_f32x4, 3);
    result->vf32x4 = vec_add(vec_add(sum_lane0_f32x4, sum_lane1_f32x4), vec_add(sum_lane2_f32x4, sum_lane3_f32x4));
}

/**
 *  @brief Running state for 128-bit dot accumulation over f16 scalars on Power VSX.
 *
 *  Processes 8 f16 values at a time (128 bits), converting to f32 via
 *  vec_extract_fp32_from_shorth/shortl for accumulation.
 */
typedef struct nk_dot_f16x8_state_powervsx_t {
    nk_vf32x4_t sum_f32x4;
} nk_dot_f16x8_state_powervsx_t;

NUMKONG_INLINE void nk_dot_f16x8_init_powervsx(nk_dot_f16x8_state_powervsx_t *state) {
    state->sum_f32x4 = vec_splats((nk_f32_t)0);
}

NUMKONG_INLINE void nk_dot_f16x8_update_powervsx(nk_dot_f16x8_state_powervsx_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Convert f16 → f32 via hardware XVCVHPSP
    nk_vu16x8_t a_u16x8 = a.vu16x8;
    nk_vu16x8_t b_u16x8 = b.vu16x8;
    nk_vf32x4_t a_high_f32x4 = vec_extract_fp32_from_shorth(a_u16x8);
    nk_vf32x4_t a_low_f32x4 = vec_extract_fp32_from_shortl(a_u16x8);
    nk_vf32x4_t b_high_f32x4 = vec_extract_fp32_from_shorth(b_u16x8);
    nk_vf32x4_t b_low_f32x4 = vec_extract_fp32_from_shortl(b_u16x8);
    state->sum_f32x4 = vec_madd(a_high_f32x4, b_high_f32x4, state->sum_f32x4);
    state->sum_f32x4 = vec_madd(a_low_f32x4, b_low_f32x4, state->sum_f32x4);
}

NUMKONG_INLINE void nk_dot_f16x8_finalize_powervsx(                                             //
    nk_dot_f16x8_state_powervsx_t const *state_a, nk_dot_f16x8_state_powervsx_t const *state_b, //
    nk_dot_f16x8_state_powervsx_t const *state_c, nk_dot_f16x8_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    nk_vf32x4_t a_f32x4 = state_a->sum_f32x4, b_f32x4 = state_b->sum_f32x4, c_f32x4 = state_c->sum_f32x4,
                d_f32x4 = state_d->sum_f32x4;
    nk_vf32x4_t transpose_ab_low_f32x4 = vec_mergeh(a_f32x4, b_f32x4);
    nk_vf32x4_t transpose_cd_low_f32x4 = vec_mergeh(c_f32x4, d_f32x4);
    nk_vf32x4_t transpose_ab_high_f32x4 = vec_mergel(a_f32x4, b_f32x4);
    nk_vf32x4_t transpose_cd_high_f32x4 = vec_mergel(c_f32x4, d_f32x4);
    nk_vf32x4_t sum_lane0_f32x4 = (nk_vf32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_low_f32x4,
                                                            (nk_vu64x2_t)transpose_cd_low_f32x4, 0);
    nk_vf32x4_t sum_lane1_f32x4 = (nk_vf32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_low_f32x4,
                                                            (nk_vu64x2_t)transpose_cd_low_f32x4, 3);
    nk_vf32x4_t sum_lane2_f32x4 = (nk_vf32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_high_f32x4,
                                                            (nk_vu64x2_t)transpose_cd_high_f32x4, 0);
    nk_vf32x4_t sum_lane3_f32x4 = (nk_vf32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_high_f32x4,
                                                            (nk_vu64x2_t)transpose_cd_high_f32x4, 3);
    result->vf32x4 = vec_add(vec_add(sum_lane0_f32x4, sum_lane1_f32x4), vec_add(sum_lane2_f32x4, sum_lane3_f32x4));
}

/**
 *  @brief Running state for 128-bit dot accumulation over i8 scalars on Power VSX.
 *
 *  Algebraic transform: a · b = a · (b⊕0x80) − 128 · Σa. Uses VMSUMMBM (i8 × u8 → i32) for the
 *  biased product. Correction is applied at finalize using precomputed column sums from the
 *  compensated macro infrastructure.
 */
typedef struct nk_dot_i8x16_state_powervsx_t {
    nk_vi32x4_t biased_sum_i32x4;
} nk_dot_i8x16_state_powervsx_t;

NUMKONG_INLINE void nk_dot_i8x16_init_powervsx(nk_dot_i8x16_state_powervsx_t *state) {
    state->biased_sum_i32x4 = vec_splats((nk_i32_t)0);
}

NUMKONG_INLINE void nk_dot_i8x16_update_powervsx(nk_dot_i8x16_state_powervsx_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // VMSUMMBM(b, a⊕0x80) = Σ(b_i · (a_i+128)) = a · b + 128 · Σb
    // Swapping operands: b in signed slot, biased a in unsigned slot.
    // Correction −128 · Σb uses precomputed B column sums from the compensated macro.
    nk_vu8x16_t const bias_u8x16 = vec_splats((nk_u8_t)0x80);
    nk_vu8x16_t a_biased_u8x16 = vec_xor(a.vu8x16, bias_u8x16);
    state->biased_sum_i32x4 = vec_msum(b.vi8x16, a_biased_u8x16, state->biased_sum_i32x4);
}

NUMKONG_INLINE void nk_dot_i8x16_finalize_powervsx(                                             //
    nk_dot_i8x16_state_powervsx_t const *state_a, nk_dot_i8x16_state_powervsx_t const *state_b, //
    nk_dot_i8x16_state_powervsx_t const *state_c, nk_dot_i8x16_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions,                                                                 //
    nk_i32_t a_sum, nk_b128_vec_t const *b_sums_vec, nk_b128_vec_t *result_vec) {
    nk_unused_(total_dimensions);
    nk_unused_(a_sum);

    // Transpose-reduce biased products across 4 accumulators → one i32x4
    nk_vi32x4_t a_i32x4 = state_a->biased_sum_i32x4, b_i32x4 = state_b->biased_sum_i32x4,
                c_i32x4 = state_c->biased_sum_i32x4, d_i32x4 = state_d->biased_sum_i32x4;
    nk_vi32x4_t transpose_ab_low_i32x4 = vec_mergeh(a_i32x4, b_i32x4);
    nk_vi32x4_t transpose_cd_low_i32x4 = vec_mergeh(c_i32x4, d_i32x4);
    nk_vi32x4_t transpose_ab_high_i32x4 = vec_mergel(a_i32x4, b_i32x4);
    nk_vi32x4_t transpose_cd_high_i32x4 = vec_mergel(c_i32x4, d_i32x4);
    nk_vi32x4_t sum_lane0_i32x4 = (nk_vi32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_low_i32x4,
                                                            (nk_vu64x2_t)transpose_cd_low_i32x4, 0);
    nk_vi32x4_t sum_lane1_i32x4 = (nk_vi32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_low_i32x4,
                                                            (nk_vu64x2_t)transpose_cd_low_i32x4, 3);
    nk_vi32x4_t sum_lane2_i32x4 = (nk_vi32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_high_i32x4,
                                                            (nk_vu64x2_t)transpose_cd_high_i32x4, 0);
    nk_vi32x4_t sum_lane3_i32x4 = (nk_vi32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_high_i32x4,
                                                            (nk_vu64x2_t)transpose_cd_high_i32x4, 3);
    nk_vi32x4_t biased_i32x4 = vec_add(vec_add(sum_lane0_i32x4, sum_lane1_i32x4),
                                       vec_add(sum_lane2_i32x4, sum_lane3_i32x4));

    // Correction: VMSUMMBM(b, a⊕0x80) = Σ(b_i · (a_i+128)) = a · b + 128 · Σb.
    // So a · b = biased − 128 · Σb. B column sums are precomputed during packing.
    nk_vu32x4_t shift_u32x4 = vec_splats((nk_u32_t)7);
    nk_vi32x4_t correction_i32x4 = (nk_vi32x4_t)vec_sl((nk_vu32x4_t)b_sums_vec->vi32x4, shift_u32x4);
    result_vec->vi32x4 = vec_sub(biased_i32x4, correction_i32x4);
}

/** Running state for i8 column sum precomputation on Power VSX. */
typedef struct nk_sum_i8x16_state_powervsx_t {
    nk_vu32x4_t biased_sum_u32x4;
} nk_sum_i8x16_state_powervsx_t;

NUMKONG_INLINE void nk_sum_i8x16_init_powervsx(nk_sum_i8x16_state_powervsx_t *state) {
    state->biased_sum_u32x4 = vec_splats((nk_u32_t)0);
}

NUMKONG_INLINE void nk_sum_i8x16_update_powervsx(nk_sum_i8x16_state_powervsx_t *state, nk_b128_vec_t values_vec) {
    nk_vu8x16_t const bias_u8x16 = vec_splats((nk_u8_t)0x80);
    nk_vu8x16_t biased_u8x16 = vec_xor(values_vec.vu8x16, bias_u8x16);
    state->biased_sum_u32x4 = vec_sum4s(biased_u8x16, state->biased_sum_u32x4);
}

NUMKONG_INLINE nk_i32_t nk_sum_i8x16_finalize_powervsx(nk_sum_i8x16_state_powervsx_t const *state, nk_size_t count) {
    nk_u32_t biased_sum = nk_hsum_u32x4_powervsx_(state->biased_sum_u32x4);
    return (nk_i32_t)((nk_i64_t)biased_sum - 128 * (nk_i64_t)count);
}

/**
 *  @brief Running state for 128-bit dot accumulation over u8 scalars on Power VSX.
 *
 *  Processes 16 u8 values at a time via vec_msum, accumulating into 4 u32 lanes.
 */
typedef struct nk_dot_u8x16_state_powervsx_t {
    nk_vu32x4_t sum_u32x4;
} nk_dot_u8x16_state_powervsx_t;

NUMKONG_INLINE void nk_dot_u8x16_init_powervsx(nk_dot_u8x16_state_powervsx_t *state) {
    state->sum_u32x4 = vec_splats((nk_u32_t)0);
}

NUMKONG_INLINE void nk_dot_u8x16_update_powervsx(nk_dot_u8x16_state_powervsx_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Unsigned × unsigned multiply-sum: 16 u8 products accumulated into 4 u32 lanes
    nk_vu8x16_t a_u8x16 = a.vu8x16;
    nk_vu8x16_t b_u8x16 = b.vu8x16;
    state->sum_u32x4 = vec_msum(a_u8x16, b_u8x16, state->sum_u32x4);
}

NUMKONG_INLINE void nk_dot_u8x16_finalize_powervsx(                                             //
    nk_dot_u8x16_state_powervsx_t const *state_a, nk_dot_u8x16_state_powervsx_t const *state_b, //
    nk_dot_u8x16_state_powervsx_t const *state_c, nk_dot_u8x16_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    nk_vu32x4_t a_u32x4 = state_a->sum_u32x4, b_u32x4 = state_b->sum_u32x4, c_u32x4 = state_c->sum_u32x4,
                d_u32x4 = state_d->sum_u32x4;
    nk_vu32x4_t transpose_ab_low_u32x4 = vec_mergeh(a_u32x4, b_u32x4);
    nk_vu32x4_t transpose_cd_low_u32x4 = vec_mergeh(c_u32x4, d_u32x4);
    nk_vu32x4_t transpose_ab_high_u32x4 = vec_mergel(a_u32x4, b_u32x4);
    nk_vu32x4_t transpose_cd_high_u32x4 = vec_mergel(c_u32x4, d_u32x4);
    nk_vu32x4_t sum_lane0_u32x4 = (nk_vu32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_low_u32x4,
                                                            (nk_vu64x2_t)transpose_cd_low_u32x4, 0);
    nk_vu32x4_t sum_lane1_u32x4 = (nk_vu32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_low_u32x4,
                                                            (nk_vu64x2_t)transpose_cd_low_u32x4, 3);
    nk_vu32x4_t sum_lane2_u32x4 = (nk_vu32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_high_u32x4,
                                                            (nk_vu64x2_t)transpose_cd_high_u32x4, 0);
    nk_vu32x4_t sum_lane3_u32x4 = (nk_vu32x4_t)vec_xxpermdi((nk_vu64x2_t)transpose_ab_high_u32x4,
                                                            (nk_vu64x2_t)transpose_cd_high_u32x4, 3);
    result->vu32x4 = vec_add(vec_add(sum_lane0_u32x4, sum_lane1_u32x4), vec_add(sum_lane2_u32x4, sum_lane3_u32x4));
}

/**
 *  @brief Running state for 128-bit binary dot accumulation on Power VSX.
 *
 *  Processes 128 bits (16 bytes) at a time via AND + doubleword popcount (vpopcntd),
 *  accumulating bit-match counts into 2 u64 lanes.
 */
typedef struct nk_dot_u1x128_state_powervsx_t {
    nk_vu64x2_t dot_count_u64x2;
} nk_dot_u1x128_state_powervsx_t;

NUMKONG_INLINE void nk_dot_u1x128_init_powervsx(nk_dot_u1x128_state_powervsx_t *state) {
    state->dot_count_u64x2 = vec_splats((nk_u64_t)0);
}

NUMKONG_INLINE void nk_dot_u1x128_update_powervsx(nk_dot_u1x128_state_powervsx_t *state, nk_b128_vec_t a,
                                                  nk_b128_vec_t b, nk_size_t depth_offset,
                                                  nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // AND → doubleword popcount (vpopcntd, 3cy ALU) → vec_add (7cy DP). Simpler data flow than
    // vpopcntb + vec_sum4s, and u64 accumulator holds larger counts
    nk_vu8x16_t a_u8x16 = a.vu8x16;
    nk_vu8x16_t b_u8x16 = b.vu8x16;
    nk_vu8x16_t and_u8x16 = vec_and(a_u8x16, b_u8x16);
    nk_vu64x2_t popcnt_u64x2 = vec_popcnt((nk_vu64x2_t)and_u8x16);
    state->dot_count_u64x2 = vec_add(state->dot_count_u64x2, popcnt_u64x2);
}

NUMKONG_INLINE void nk_dot_u1x128_finalize_powervsx(                                              //
    nk_dot_u1x128_state_powervsx_t const *state_a, nk_dot_u1x128_state_powervsx_t const *state_b, //
    nk_dot_u1x128_state_powervsx_t const *state_c, nk_dot_u1x128_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    nk_vu64x2_t sum_a_u64x2 = vec_add(state_a->dot_count_u64x2,
                                      vec_xxpermdi(state_a->dot_count_u64x2, state_a->dot_count_u64x2, 2));
    nk_vu64x2_t sum_b_u64x2 = vec_add(state_b->dot_count_u64x2,
                                      vec_xxpermdi(state_b->dot_count_u64x2, state_b->dot_count_u64x2, 2));
    nk_vu64x2_t sum_c_u64x2 = vec_add(state_c->dot_count_u64x2,
                                      vec_xxpermdi(state_c->dot_count_u64x2, state_c->dot_count_u64x2, 2));
    nk_vu64x2_t sum_d_u64x2 = vec_add(state_d->dot_count_u64x2,
                                      vec_xxpermdi(state_d->dot_count_u64x2, state_d->dot_count_u64x2, 2));
    nk_vu64x2_t ab_u64x2 = vec_xxpermdi(sum_a_u64x2, sum_b_u64x2, 0);
    nk_vu64x2_t cd_u64x2 = vec_xxpermdi(sum_c_u64x2, sum_d_u64x2, 0);
    result->vu32x4 = vec_pack(ab_u64x2, cd_u64x2);
}

#pragma region Block Scaled Floats

/** Widens 8 UE4M3 scales to F32 of value × 2⁻⁸, exactly, subnormals included.
 *  The NaN code 0x7F, marked as 0xFF first, shifts into an F16 NaN. The scales come out in
 *  the order 0, 2, 1, 3 and 4, 6, 5, 7 that @c nk_dot_nvfp4x128_update_powervsx merges its
 *  block sums in. */
NUMKONG_INLINE void nk_ue4m3x8_to_f32x8_shifted_powervsx_(nk_vu8x16_t scales_u8x16, nk_vf32x4_t *leading_f32x4,
                                                          nk_vf32x4_t *trailing_f32x4) {
    nk_vu8x16_t const merged_order_u8x16 = {0, 2, 1, 3, 4, 6, 5, 7, 8, 8, 8, 8, 8, 8, 8, 8};
    nk_vu8x16_t const codes_u8x16 = vec_and(vec_perm(scales_u8x16, scales_u8x16, merged_order_u8x16),
                                            vec_splats((nk_u8_t)0x7F));
    nk_vu8x16_t const marked_u8x16 = vec_or(codes_u8x16,
                                            (nk_vu8x16_t)vec_cmpeq(codes_u8x16, vec_splats((nk_u8_t)0x7F)));
    nk_vu16x8_t const halves_u16x8 = vec_sl((nk_vu16x8_t)vec_mergeh(marked_u8x16, vec_splats((nk_u8_t)0)),
                                            vec_splats((nk_u16_t)7));
    *leading_f32x4 = vec_extract_fp32_from_shorth(halves_u16x8);
    *trailing_f32x4 = vec_extract_fp32_from_shortl(halves_u16x8);
}

/** 128 NVFP4 values of one planar row: doubled codes as signed bytes, even elements in @c low_i8x16
 *  and odd ones in @c high_i8x16, so words 0-1 of register r hold block 2r and words 2-3 its
 *  successor, and the eight block scales in F32 times 2⁻⁸, in merged order. */
typedef struct nk_dot_nvfp4x128_operand_powervsx_t {
    nk_vi8x16_t low_i8x16[4], high_i8x16[4];
    nk_vf32x4_t scales_f32x4[2];
} nk_dot_nvfp4x128_operand_powervsx_t;

/** Block partials times their scale products, relative to both tensor scales, times 2⁻¹⁴. */
typedef struct nk_dot_nvfp4x128_state_powervsx_t {
    nk_vf32x4_t sum_f32x4;
} nk_dot_nvfp4x128_state_powervsx_t;

/** Lifts 64 code bytes and 8 scale bytes into the operand both loaders fill. */
NUMKONG_INLINE void nk_nvfp4x128_to_operand_powervsx_(nk_vu8x16_t const *codes_u8x16, nk_vu8x16_t scales_u8x16,
                                                      nk_dot_nvfp4x128_operand_powervsx_t *destination) {
    nk_vi8x16_t const lut_i8x16 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    nk_vu8x16_t const nibble_mask_u8x16 = vec_splats((nk_u8_t)0x0F), four_u8x16 = vec_splats((nk_u8_t)4);
    destination->low_i8x16[0] = vec_perm(lut_i8x16, lut_i8x16, vec_and(codes_u8x16[0], nibble_mask_u8x16));
    destination->low_i8x16[1] = vec_perm(lut_i8x16, lut_i8x16, vec_and(codes_u8x16[1], nibble_mask_u8x16));
    destination->low_i8x16[2] = vec_perm(lut_i8x16, lut_i8x16, vec_and(codes_u8x16[2], nibble_mask_u8x16));
    destination->low_i8x16[3] = vec_perm(lut_i8x16, lut_i8x16, vec_and(codes_u8x16[3], nibble_mask_u8x16));
    destination->high_i8x16[0] = vec_perm(lut_i8x16, lut_i8x16, vec_sr(codes_u8x16[0], four_u8x16));
    destination->high_i8x16[1] = vec_perm(lut_i8x16, lut_i8x16, vec_sr(codes_u8x16[1], four_u8x16));
    destination->high_i8x16[2] = vec_perm(lut_i8x16, lut_i8x16, vec_sr(codes_u8x16[2], four_u8x16));
    destination->high_i8x16[3] = vec_perm(lut_i8x16, lut_i8x16, vec_sr(codes_u8x16[3], four_u8x16));
    nk_ue4m3x8_to_f32x8_shifted_powervsx_(scales_u8x16, &destination->scales_f32x4[0], &destination->scales_f32x4[1]);
}

NUMKONG_INLINE void nk_load_nvfp4x128_powervsx_(nk_nvfp4_cref_t source,
                                                nk_dot_nvfp4x128_operand_powervsx_t *destination) {
    nk_u8_t *codes = (nk_u8_t *)source.elements;
    nk_vu8x16_t const codes_u8x16[4] = {vec_xl(0, codes), vec_xl(16, codes), vec_xl(32, codes), vec_xl(48, codes)};
    nk_nvfp4x128_to_operand_powervsx_(codes_u8x16, vec_xl_len((nk_u8_t *)source.scales, 8), destination);
}

/** The first @p dimensions of a step, a multiple of 16; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_nvfp4x128_powervsx_(nk_nvfp4_cref_t source,
                                                        nk_dot_nvfp4x128_operand_powervsx_t *destination,
                                                        nk_size_t dimensions) {
    nk_u8_t *codes = (nk_u8_t *)source.elements;
    nk_size_t const code_bytes = dimensions / 2;
    nk_vu8x16_t const codes_u8x16[4] = {vec_xl_len(codes, code_bytes < 16 ? code_bytes : 16),
                                        vec_xl_len(codes + 16, code_bytes > 32   ? 16
                                                               : code_bytes > 16 ? code_bytes - 16
                                                                                 : 0),
                                        vec_xl_len(codes + 32, code_bytes > 48   ? 16
                                                               : code_bytes > 32 ? code_bytes - 32
                                                                                 : 0),
                                        vec_xl_len(codes + 48, code_bytes > 48 ? code_bytes - 48 : 0)};
    nk_nvfp4x128_to_operand_powervsx_(codes_u8x16, vec_xl_len((nk_u8_t *)source.scales, dimensions / 16), destination);
}

NUMKONG_INLINE void nk_dot_nvfp4x128_init_powervsx(nk_dot_nvfp4x128_state_powervsx_t *state) {
    state->sum_f32x4 = vec_splats(0.0f);
}

/** VMSUMMBM takes unsigned magnitudes on its right, so B's signs move onto A; each word sums four
 *  products of one block, and merging even and odd words leaves blocks 0, 2, 1, 3 and 4, 6, 5, 7
 *  in lane order. */
NUMKONG_INLINE void nk_dot_nvfp4x128_update_powervsx(nk_dot_nvfp4x128_state_powervsx_t *state,
                                                     nk_dot_nvfp4x128_operand_powervsx_t a,
                                                     nk_dot_nvfp4x128_operand_powervsx_t b, nk_size_t depth_offset,
                                                     nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    nk_vi8x16_t const zero_i8x16 = vec_splats((nk_i8_t)0);
    nk_vi32x4_t const zero_i32x4 = vec_splats((nk_i32_t)0);
    nk_vi32x4_t const first_i32x4 = vec_msum(
        vec_sel(a.high_i8x16[0], vec_neg(a.high_i8x16[0]), vec_cmplt(b.high_i8x16[0], zero_i8x16)),
        (nk_vu8x16_t)vec_abs(b.high_i8x16[0]),
        vec_msum(vec_sel(a.low_i8x16[0], vec_neg(a.low_i8x16[0]), vec_cmplt(b.low_i8x16[0], zero_i8x16)),
                 (nk_vu8x16_t)vec_abs(b.low_i8x16[0]), zero_i32x4));
    nk_vi32x4_t const second_i32x4 = vec_msum(
        vec_sel(a.high_i8x16[1], vec_neg(a.high_i8x16[1]), vec_cmplt(b.high_i8x16[1], zero_i8x16)),
        (nk_vu8x16_t)vec_abs(b.high_i8x16[1]),
        vec_msum(vec_sel(a.low_i8x16[1], vec_neg(a.low_i8x16[1]), vec_cmplt(b.low_i8x16[1], zero_i8x16)),
                 (nk_vu8x16_t)vec_abs(b.low_i8x16[1]), zero_i32x4));
    nk_vi32x4_t const third_i32x4 = vec_msum(
        vec_sel(a.high_i8x16[2], vec_neg(a.high_i8x16[2]), vec_cmplt(b.high_i8x16[2], zero_i8x16)),
        (nk_vu8x16_t)vec_abs(b.high_i8x16[2]),
        vec_msum(vec_sel(a.low_i8x16[2], vec_neg(a.low_i8x16[2]), vec_cmplt(b.low_i8x16[2], zero_i8x16)),
                 (nk_vu8x16_t)vec_abs(b.low_i8x16[2]), zero_i32x4));
    nk_vi32x4_t const fourth_i32x4 = vec_msum(
        vec_sel(a.high_i8x16[3], vec_neg(a.high_i8x16[3]), vec_cmplt(b.high_i8x16[3], zero_i8x16)),
        (nk_vu8x16_t)vec_abs(b.high_i8x16[3]),
        vec_msum(vec_sel(a.low_i8x16[3], vec_neg(a.low_i8x16[3]), vec_cmplt(b.low_i8x16[3], zero_i8x16)),
                 (nk_vu8x16_t)vec_abs(b.low_i8x16[3]), zero_i32x4));
    nk_vi32x4_t const leading_i32x4 = vec_add(vec_mergee(first_i32x4, second_i32x4),
                                              vec_mergeo(first_i32x4, second_i32x4));
    nk_vi32x4_t const trailing_i32x4 = vec_add(vec_mergee(third_i32x4, fourth_i32x4),
                                               vec_mergeo(third_i32x4, fourth_i32x4));
    nk_vf32x4_t const sum_f32x4 = vec_madd(vec_ctf(leading_i32x4, 0), vec_mul(a.scales_f32x4[0], b.scales_f32x4[0]),
                                           state->sum_f32x4);
    state->sum_f32x4 = vec_madd(vec_ctf(trailing_i32x4, 0), vec_mul(a.scales_f32x4[1], b.scales_f32x4[1]), sum_f32x4);
}

NUMKONG_INLINE void nk_dot_nvfp4x128_finalize_powervsx(                                                 //
    nk_dot_nvfp4x128_state_powervsx_t const *state_a, nk_dot_nvfp4x128_state_powervsx_t const *state_b, //
    nk_dot_nvfp4x128_state_powervsx_t const *state_c, nk_dot_nvfp4x128_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    // Doubled codes give 4, and scales held at 2⁻⁸ give 2⁻¹⁶: 2¹⁶ / 4
    result->f32s[0] = nk_hsum_f32x4_powervsx_(state_a->sum_f32x4) * 16384.0f;
    result->f32s[1] = nk_hsum_f32x4_powervsx_(state_b->sum_f32x4) * 16384.0f;
    result->f32s[2] = nk_hsum_f32x4_powervsx_(state_c->sum_f32x4) * 16384.0f;
    result->f32s[3] = nk_hsum_f32x4_powervsx_(state_d->sum_f32x4) * 16384.0f;
}

/** Adds a step's squared differences to @p squares_f32x4, with scales in the kit's merged order:
 *  elements are doubled codes under block scales held at 2⁻⁸ and times @p a_factor or @p b_factor,
 *  so the sum is 2⁻¹⁴ of the squares. Blocks whose scaled scales match square their exact integer
 *  code differences times the scale squared; the rest subtract exact F32 elements once. The step
 *  sums apart from the total. */
NUMKONG_INLINE void nk_dot_nvfp4x128_differences_update_powervsx(nk_vf32x4_t *squares_f32x4,
                                                                 nk_dot_nvfp4x128_operand_powervsx_t a,
                                                                 nk_dot_nvfp4x128_operand_powervsx_t b,
                                                                 nk_f32_t a_factor, nk_f32_t b_factor) {
    nk_vf32x4_t const a_scales_f32x4[2] = {vec_mul(a.scales_f32x4[0], vec_splats(a_factor)),
                                           vec_mul(a.scales_f32x4[1], vec_splats(a_factor))};
    nk_vf32x4_t const b_scales_f32x4[2] = {vec_mul(b.scales_f32x4[0], vec_splats(b_factor)),
                                           vec_mul(b.scales_f32x4[1], vec_splats(b_factor))};
    nk_vu32x4_t const first_matched_u32x4 = (nk_vu32x4_t)vec_cmpeq(a_scales_f32x4[0], b_scales_f32x4[0]);
    nk_vu32x4_t const second_matched_u32x4 = (nk_vu32x4_t)vec_cmpeq(a_scales_f32x4[1], b_scales_f32x4[1]);
    nk_u32_t const differing_bits = ~(
        (vec_extract(first_matched_u32x4, 0) & 0x01) | (vec_extract(first_matched_u32x4, 1) & 0x04) |
        (vec_extract(first_matched_u32x4, 2) & 0x02) | (vec_extract(first_matched_u32x4, 3) & 0x08) |
        (vec_extract(second_matched_u32x4, 0) & 0x10) | (vec_extract(second_matched_u32x4, 1) & 0x40) |
        (vec_extract(second_matched_u32x4, 2) & 0x20) | (vec_extract(second_matched_u32x4, 3) & 0x80));
    nk_vi32x4_t code_squares_i32x4[4];
    nk_vi8x16_t low_i8x16, high_i8x16;
    low_i8x16 = vec_abs(vec_sub(a.low_i8x16[0], b.low_i8x16[0])),
    high_i8x16 = vec_abs(vec_sub(a.high_i8x16[0], b.high_i8x16[0]));
    code_squares_i32x4[0] = vec_msum(low_i8x16, (nk_vu8x16_t)low_i8x16,
                                     vec_msum(high_i8x16, (nk_vu8x16_t)high_i8x16, vec_splats((nk_i32_t)0)));
    low_i8x16 = vec_abs(vec_sub(a.low_i8x16[1], b.low_i8x16[1])),
    high_i8x16 = vec_abs(vec_sub(a.high_i8x16[1], b.high_i8x16[1]));
    code_squares_i32x4[1] = vec_msum(low_i8x16, (nk_vu8x16_t)low_i8x16,
                                     vec_msum(high_i8x16, (nk_vu8x16_t)high_i8x16, vec_splats((nk_i32_t)0)));
    low_i8x16 = vec_abs(vec_sub(a.low_i8x16[2], b.low_i8x16[2])),
    high_i8x16 = vec_abs(vec_sub(a.high_i8x16[2], b.high_i8x16[2]));
    code_squares_i32x4[2] = vec_msum(low_i8x16, (nk_vu8x16_t)low_i8x16,
                                     vec_msum(high_i8x16, (nk_vu8x16_t)high_i8x16, vec_splats((nk_i32_t)0)));
    low_i8x16 = vec_abs(vec_sub(a.low_i8x16[3], b.low_i8x16[3])),
    high_i8x16 = vec_abs(vec_sub(a.high_i8x16[3], b.high_i8x16[3]));
    code_squares_i32x4[3] = vec_msum(low_i8x16, (nk_vu8x16_t)low_i8x16,
                                     vec_msum(high_i8x16, (nk_vu8x16_t)high_i8x16, vec_splats((nk_i32_t)0)));
    // Even plus odd lanes give blocks in the merged order 0, 2, 1, 3 that the scales use
    nk_vf32x4_t const first_squares_f32x4 = vec_mul(
        vec_ctf(vec_add(vec_mergee(code_squares_i32x4[0], code_squares_i32x4[1]),
                        vec_mergeo(code_squares_i32x4[0], code_squares_i32x4[1])),
                0),
        vec_mul(a_scales_f32x4[0], a_scales_f32x4[0]));
    nk_vf32x4_t const second_squares_f32x4 = vec_mul(
        vec_ctf(vec_add(vec_mergee(code_squares_i32x4[2], code_squares_i32x4[3]),
                        vec_mergeo(code_squares_i32x4[2], code_squares_i32x4[3])),
                0),
        vec_mul(a_scales_f32x4[1], a_scales_f32x4[1]));
    nk_vf32x4_t step_f32x4 = vec_add((nk_vf32x4_t)vec_and(first_matched_u32x4, (nk_vu32x4_t)first_squares_f32x4),
                                     (nk_vf32x4_t)vec_and(second_matched_u32x4, (nk_vu32x4_t)second_squares_f32x4));
    nk_vf32x4_t a_scale_f32x4, b_scale_f32x4, difference_f32x4;
    nk_vi16x8_t a_i16x8, b_i16x8;
    if (differing_bits & 0x01) {
        a_scale_f32x4 = vec_splat(a_scales_f32x4[0], 0);
        b_scale_f32x4 = vec_splat(b_scales_f32x4[0], 0);
        a_i16x8 = vec_unpackh(a.low_i8x16[0]), b_i16x8 = vec_unpackh(b.low_i8x16[0]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = vec_unpackh(a.high_i8x16[0]), b_i16x8 = vec_unpackh(b.high_i8x16[0]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x02) {
        a_scale_f32x4 = vec_splat(a_scales_f32x4[0], 2);
        b_scale_f32x4 = vec_splat(b_scales_f32x4[0], 2);
        a_i16x8 = vec_unpackl(a.low_i8x16[0]), b_i16x8 = vec_unpackl(b.low_i8x16[0]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = vec_unpackl(a.high_i8x16[0]), b_i16x8 = vec_unpackl(b.high_i8x16[0]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x04) {
        a_scale_f32x4 = vec_splat(a_scales_f32x4[0], 1);
        b_scale_f32x4 = vec_splat(b_scales_f32x4[0], 1);
        a_i16x8 = vec_unpackh(a.low_i8x16[1]), b_i16x8 = vec_unpackh(b.low_i8x16[1]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = vec_unpackh(a.high_i8x16[1]), b_i16x8 = vec_unpackh(b.high_i8x16[1]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x08) {
        a_scale_f32x4 = vec_splat(a_scales_f32x4[0], 3);
        b_scale_f32x4 = vec_splat(b_scales_f32x4[0], 3);
        a_i16x8 = vec_unpackl(a.low_i8x16[1]), b_i16x8 = vec_unpackl(b.low_i8x16[1]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = vec_unpackl(a.high_i8x16[1]), b_i16x8 = vec_unpackl(b.high_i8x16[1]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x10) {
        a_scale_f32x4 = vec_splat(a_scales_f32x4[1], 0);
        b_scale_f32x4 = vec_splat(b_scales_f32x4[1], 0);
        a_i16x8 = vec_unpackh(a.low_i8x16[2]), b_i16x8 = vec_unpackh(b.low_i8x16[2]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = vec_unpackh(a.high_i8x16[2]), b_i16x8 = vec_unpackh(b.high_i8x16[2]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x20) {
        a_scale_f32x4 = vec_splat(a_scales_f32x4[1], 2);
        b_scale_f32x4 = vec_splat(b_scales_f32x4[1], 2);
        a_i16x8 = vec_unpackl(a.low_i8x16[2]), b_i16x8 = vec_unpackl(b.low_i8x16[2]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = vec_unpackl(a.high_i8x16[2]), b_i16x8 = vec_unpackl(b.high_i8x16[2]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x40) {
        a_scale_f32x4 = vec_splat(a_scales_f32x4[1], 1);
        b_scale_f32x4 = vec_splat(b_scales_f32x4[1], 1);
        a_i16x8 = vec_unpackh(a.low_i8x16[3]), b_i16x8 = vec_unpackh(b.low_i8x16[3]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = vec_unpackh(a.high_i8x16[3]), b_i16x8 = vec_unpackh(b.high_i8x16[3]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    if (differing_bits & 0x80) {
        a_scale_f32x4 = vec_splat(a_scales_f32x4[1], 3);
        b_scale_f32x4 = vec_splat(b_scales_f32x4[1], 3);
        a_i16x8 = vec_unpackl(a.low_i8x16[3]), b_i16x8 = vec_unpackl(b.low_i8x16[3]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        a_i16x8 = vec_unpackl(a.high_i8x16[3]), b_i16x8 = vec_unpackl(b.high_i8x16[3]);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackh(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackh(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
        difference_f32x4 = vec_nmsub(vec_ctf(vec_unpackl(b_i16x8), 0), b_scale_f32x4,
                                     vec_mul(vec_ctf(vec_unpackl(a_i16x8), 0), a_scale_f32x4));
        step_f32x4 = vec_madd(difference_f32x4, difference_f32x4, step_f32x4);
    }
    *squares_f32x4 = vec_add(*squares_f32x4, step_f32x4);
}

/** The operand of 128 values of 1 under unit scales, whose dot with a row sums the row. */
NUMKONG_INLINE void nk_nvfp4x128_ones_powervsx_(nk_dot_nvfp4x128_operand_powervsx_t *destination) {
    nk_vi8x16_t const twos_i8x16 = vec_splats((nk_i8_t)2);
    destination->low_i8x16[0] = destination->low_i8x16[1] = destination->low_i8x16[2] = twos_i8x16;
    destination->low_i8x16[3] = destination->high_i8x16[0] = destination->high_i8x16[1] = twos_i8x16;
    destination->high_i8x16[2] = destination->high_i8x16[3] = twos_i8x16;
    destination->scales_f32x4[0] = destination->scales_f32x4[1] = vec_splats(0x1p-8f);
}

/** Lane i is two to the power of lane i of @p exponents_i32x4, each in [−126, 127]. */
NUMKONG_INLINE nk_vf32x4_t nk_f32x4_powers_of_two_powervsx_(nk_vi32x4_t exponents_i32x4) {
    return (nk_vf32x4_t)vec_sl(vec_add(exponents_i32x4, vec_splats((nk_i32_t)127)), vec_splats((nk_u32_t)23));
}

/** Squared norms as mantissas times four to the power of @p halves_i32x4, clamped to [−63, 63]:
 *  normal norms take mantissas in [1, 4), and zeros, NaNs and infinities stay themselves. */
NUMKONG_INLINE nk_vf32x4_t nk_f32x4_split_squares_powervsx_(nk_vf32x4_t squares_f32x4, nk_vi32x4_t *halves_i32x4) {
    nk_vi32x4_t const biased_i32x4 = (nk_vi32x4_t)vec_and(vec_sr((nk_vu32x4_t)squares_f32x4, vec_splats((nk_u32_t)23)),
                                                          vec_splats((nk_u32_t)0xFF));
    nk_vi32x4_t const exponents_i32x4 = vec_sra(vec_sub(biased_i32x4, vec_splats((nk_i32_t)127)),
                                                vec_splats((nk_u32_t)1));
    *halves_i32x4 = vec_max(vec_min(exponents_i32x4, vec_splats((nk_i32_t)63)), vec_splats((nk_i32_t)-63));
    return vec_mul(squares_f32x4, nk_f32x4_powers_of_two_powervsx_(
                                      vec_sub(vec_splats((nk_i32_t)0), vec_add(*halves_i32x4, *halves_i32x4))));
}

/*  Finishers of four relative sums, as on NEON: lane i's dot is values[i] · mantissa ·
 *  2^(row_exponent + column_exponents[i]), and its squared norms are row_norm · 4^row_exponent and
 *  column_norms[i] · 4^column_exponents[i]. */

/** Dot products in three power-of-two steps, so only subnormal results round twice; the norms go
 *  unused. */
NUMKONG_INLINE void nk_dot_f32x4_from_relative_powervsx_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                         nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                         nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_unused_(row_norm), nk_unused_(column_norms);
    nk_vi32x4_t const lowest_i32x4 = vec_splats((nk_i32_t)-126), highest_i32x4 = vec_splats((nk_i32_t)127);
    nk_vi32x4_t exponents_i32x4 = vec_add(vec_xl(0, (nk_i32_t *)column_exponents), vec_splats(row_exponent));
    exponents_i32x4 = vec_max(vec_min(exponents_i32x4, vec_splats((nk_i32_t)381)), vec_splats((nk_i32_t)-378));
    nk_vf32x4_t values_f32x4 = vec_mul(values->vf32x4, vec_splats(mantissa));
    nk_vi32x4_t part_i32x4 = vec_max(vec_min(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values_f32x4 = vec_mul(values_f32x4, nk_f32x4_powers_of_two_powervsx_(part_i32x4));
    exponents_i32x4 = vec_sub(exponents_i32x4, part_i32x4);
    part_i32x4 = vec_max(vec_min(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values_f32x4 = vec_mul(values_f32x4, nk_f32x4_powers_of_two_powervsx_(part_i32x4));
    exponents_i32x4 = vec_sub(exponents_i32x4, part_i32x4);
    part_i32x4 = vec_max(vec_min(exponents_i32x4, highest_i32x4), lowest_i32x4);
    values->vf32x4 = vec_mul(values_f32x4, nk_f32x4_powers_of_two_powervsx_(part_i32x4));
}

/** Angular distances, where the exponents cancel: 0 for two zero vectors, else 1 for a zero dot,
 *  else max(0, 1 − cosine); NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_relative_powervsx_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                             nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                             nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    nk_vf32x4_t const zeros_f32x4 = vec_splats(0.0f), ones_f32x4 = vec_splats(1.0f);
    nk_vf32x4_t const row_norms_f32x4 = vec_splats(row_norm);
    nk_vf32x4_t const column_norms_f32x4 = vec_xl(0, (nk_f32_t *)column_norms);
    nk_vi32x4_t row_halves_i32x4, column_halves_i32x4;
    nk_vf32x4_t const row_mantissas_f32x4 = nk_f32x4_split_squares_powervsx_(row_norms_f32x4, &row_halves_i32x4);
    nk_vf32x4_t const column_mantissas_f32x4 = nk_f32x4_split_squares_powervsx_(column_norms_f32x4,
                                                                                &column_halves_i32x4);
    nk_vf32x4_t const dots_f32x4 = vec_mul(values->vf32x4, vec_splats(mantissa));
    // Over both halves the dot is the cosine times the root of the mantissas' product, at most 4
    nk_vf32x4_t const scaled_f32x4 = vec_mul(
        dots_f32x4, nk_f32x4_powers_of_two_powervsx_(
                        vec_sub(vec_splats((nk_i32_t)0), vec_add(row_halves_i32x4, column_halves_i32x4))));
    nk_vf32x4_t const cosines_f32x4 = vec_div(scaled_f32x4,
                                              vec_sqrt(vec_mul(row_mantissas_f32x4, column_mantissas_f32x4)));
    nk_vf32x4_t const differences_f32x4 = vec_sub(ones_f32x4, cosines_f32x4);
    // NaNs fail every comparison, so they pass the clamp
    nk_vf32x4_t angular_f32x4 = vec_sel(differences_f32x4, zeros_f32x4, vec_cmplt(differences_f32x4, zeros_f32x4));
    angular_f32x4 = vec_sel(angular_f32x4, ones_f32x4, vec_cmpeq(dots_f32x4, zeros_f32x4));
    values->vf32x4 = vec_sel(
        angular_f32x4, zeros_f32x4,
        vec_and(vec_cmpeq(row_norms_f32x4, zeros_f32x4), vec_cmpeq(column_norms_f32x4, zeros_f32x4)));
}

/** Angular distances from relative dots and prepared lines, the inverse square roots of their
 *  squared norms, whose exponents cancel: 0 for two zero vectors, 1 for a zero dot, else one fused
 *  step per cell, clamped at zero; NaNs propagate. */
NUMKONG_INLINE void nk_angular_f32x4_from_prepared_powervsx_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                             nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                             nk_f32_t row_inverse, nk_f32_t const *column_inverses) {
    nk_unused_(row_exponent), nk_unused_(column_exponents);
    nk_vf32x4_t const zeros_f32x4 = vec_splats(0.0f), ones_f32x4 = vec_splats(1.0f);
    nk_vf32x4_t const infinities_f32x4 = vec_splats(NUMKONG_F32_INF);
    nk_vf32x4_t const column_inverses_f32x4 = vec_xl(0, (nk_f32_t *)column_inverses), dots_f32x4 = values->vf32x4;
    nk_vf32x4_t const angular_f32x4 = vec_nmsub(vec_mul(dots_f32x4, vec_splats(mantissa * row_inverse)),
                                                column_inverses_f32x4, ones_f32x4);
    // NaNs fail every comparison, so they pass the clamp
    nk_vf32x4_t const clamped_f32x4 = vec_sel(angular_f32x4, zeros_f32x4, vec_cmplt(angular_f32x4, zeros_f32x4));
    nk_vf32x4_t const zero_dots_f32x4 = vec_sel(ones_f32x4, zeros_f32x4,
                                                vec_and(vec_cmpeq(vec_splats(row_inverse), infinities_f32x4),
                                                        vec_cmpeq(column_inverses_f32x4, infinities_f32x4)));
    values->vf32x4 = vec_sel(clamped_f32x4, zero_dots_f32x4, vec_cmpeq(dots_f32x4, zeros_f32x4));
}

/** Euclidean distances from dots over the leading squared norm's even power of two, clamped
 *  at zero, with the root scaled back by half that power and rounded once. A NaN in any
 *  operand gives NaN. */
NUMKONG_INLINE void nk_euclidean_f32x4_from_relative_powervsx_(nk_b128_vec_t *values, nk_f32_t mantissa,
                                                               nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                               nk_f32_t row_norm, nk_f32_t const *column_norms) {
    nk_vf32x4_t const zeros_f32x4 = vec_splats(0.0f);
    nk_vf32x4_t const row_norms_f32x4 = vec_splats(row_norm);
    nk_vf32x4_t const column_norms_f32x4 = vec_xl(0, (nk_f32_t *)column_norms);
    nk_vi32x4_t row_halves_i32x4, column_halves_i32x4;
    nk_vf32x4_t const row_mantissas_f32x4 = nk_f32x4_split_squares_powervsx_(row_norms_f32x4, &row_halves_i32x4);
    nk_vf32x4_t const column_mantissas_f32x4 = nk_f32x4_split_squares_powervsx_(column_norms_f32x4,
                                                                                &column_halves_i32x4);
    // Squared norms are their mantissas times 2^powers, even powers, and zero norms never lead
    nk_vi32x4_t const lowest_i32x4 = vec_splats((nk_i32_t)-126), floor_i32x4 = vec_splats((nk_i32_t) - (1 << 20));
    nk_vi32x4_t const row_sums_i32x4 = vec_add(vec_splats(row_exponent), row_halves_i32x4);
    nk_vi32x4_t const column_sums_i32x4 = vec_add(vec_xl(0, (nk_i32_t *)column_exponents), column_halves_i32x4);
    nk_vi32x4_t const row_powers_i32x4 = vec_sel(vec_add(row_sums_i32x4, row_sums_i32x4), floor_i32x4,
                                                 vec_cmpeq(row_norms_f32x4, zeros_f32x4));
    nk_vi32x4_t const column_powers_i32x4 = vec_sel(vec_add(column_sums_i32x4, column_sums_i32x4), floor_i32x4,
                                                    vec_cmpeq(column_norms_f32x4, zeros_f32x4));
    nk_vi32x4_t const top_i32x4 = vec_max(row_powers_i32x4, column_powers_i32x4);
    // Each term over 2^top is at most 8, so shifts clamped at 2^-126 only drop negligible bits
    nk_vf32x4_t const row_terms_f32x4 = vec_mul(
        row_mantissas_f32x4,
        nk_f32x4_powers_of_two_powervsx_(vec_max(vec_sub(row_powers_i32x4, top_i32x4), lowest_i32x4)));
    nk_vf32x4_t const column_terms_f32x4 = vec_mul(
        column_mantissas_f32x4,
        nk_f32x4_powers_of_two_powervsx_(vec_max(vec_sub(column_powers_i32x4, top_i32x4), lowest_i32x4)));
    nk_vi32x4_t const mean_powers_i32x4 = vec_sra(vec_add(row_powers_i32x4, column_powers_i32x4),
                                                  vec_splats((nk_u32_t)1));
    nk_vf32x4_t dot_terms_f32x4 = vec_mul(values->vf32x4, vec_splats(2 * mantissa));
    dot_terms_f32x4 = vec_mul(dot_terms_f32x4,
                              nk_f32x4_powers_of_two_powervsx_(
                                  vec_sub(vec_splats((nk_i32_t)0), vec_add(row_halves_i32x4, column_halves_i32x4))));
    dot_terms_f32x4 = vec_mul(dot_terms_f32x4, nk_f32x4_powers_of_two_powervsx_(
                                                   vec_max(vec_sub(mean_powers_i32x4, top_i32x4), lowest_i32x4)));
    nk_vf32x4_t const differences_f32x4 = vec_sub(vec_add(row_terms_f32x4, column_terms_f32x4), dot_terms_f32x4);
    // NaNs fail every comparison, so they pass the clamp
    nk_vf32x4_t const squares_f32x4 = vec_sel(differences_f32x4, zeros_f32x4,
                                              vec_cmplt(differences_f32x4, zeros_f32x4));
    // Nonzero roots lie in 2^-75 … 4, so two powers of two reach every finite result
    nk_vi32x4_t const halves_i32x4 = vec_max(
        vec_min(vec_sra(top_i32x4, vec_splats((nk_u32_t)1)), vec_splats((nk_i32_t)254)), vec_splats((nk_i32_t)-252));
    nk_vi32x4_t const first_i32x4 = vec_max(vec_min(halves_i32x4, vec_splats((nk_i32_t)127)), lowest_i32x4);
    nk_vf32x4_t const roots_f32x4 = vec_mul(vec_sqrt(squares_f32x4), nk_f32x4_powers_of_two_powervsx_(first_i32x4));
    values->vf32x4 = vec_mul(roots_f32x4, nk_f32x4_powers_of_two_powervsx_(vec_sub(halves_i32x4, first_i32x4)));
}

#pragma endregion Block Scaled Floats

#pragma region MX One To One

/*  One-to-one MX kits: four 32-element blocks per step, every element widened exactly to F32, each
 *  block's F32 sum exact for MXFP4 and MXFP6 and rounded for MXFP8, added to lane j as a wide sum:
 *  an F32 sum relative to two to the power of its lane's largest scale-code sum so far. */

/** 128 MX values widened to F32, registers 8j to 8j + 7 in block j, and the four scale codes. */
typedef struct nk_dot_ue8m0_f32x128_operand_powervsx_t {
    nk_vf32x4_t values_f32x4[32];
    nk_vi32x4_t scales_i32x4;
} nk_dot_ue8m0_f32x128_operand_powervsx_t;

/** Lane j sums the partials of the blocks at position j of every step, relative to two to the power
 *  of its exponent, the largest code sum of its nonzero partials, less 254. */
typedef struct nk_dot_ue8m0_state_powervsx_t {
    nk_vf32x4_t sums_f32x4;
    nk_vi32x4_t exponents_i32x4;
} nk_dot_ue8m0_state_powervsx_t;

/** Widens a 128-element MXFP4 step at @p codes, doubled, into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp4x128_to_operand_powervsx_(nk_u8_t const *codes, nk_vu8x16_t scales_u8x16,
                                                      nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    for (nk_size_t block = 0; block != 4; ++block)
        nk_e2m1x32_to_f32x4x8_powervsx_(vec_xl(block * 16, (nk_u8_t *)codes), &destination->values_f32x4[block * 8]);
    destination->scales_i32x4 = (nk_vi32x4_t)nk_u8x4_to_u32x4_powervsx_(scales_u8x16);
}

NUMKONG_INLINE void nk_load_mxfp4x128_powervsx_(nk_mxfp4_cref_t source,
                                                nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_mxfp4x128_to_operand_powervsx_((nk_u8_t const *)source.elements, vec_xl_len((nk_u8_t *)source.scales, 4),
                                      destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp4x128_powervsx_(nk_mxfp4_cref_t source,
                                                        nk_dot_ue8m0_f32x128_operand_powervsx_t *destination,
                                                        nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[4];
    for (nk_size_t block = 0; block != 4; ++block)
        codes_vec[block].vu8x16 = vec_xl_len((nk_u8_t *)source.elements + block * 16, block * 32 < dimensions ? 16 : 0);
    nk_mxfp4x128_to_operand_powervsx_((nk_u8_t const *)codes_vec, vec_xl_len((nk_u8_t *)source.scales, dimensions / 32),
                                      destination);
}

/** Widens a 128-element MXFP6E2M3 step at @p codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp6e2m3x128_to_operand_powervsx_(nk_u8_t const *codes, nk_vu8x16_t scales_u8x16,
                                                          nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_vu32x4_t words_u32x4[4];
    for (nk_size_t chunk = 0; chunk != 8; ++chunk) {
        nk_u8x16_to_u32x4x4_powervsx_(vec_xl(chunk * 16, (nk_u8_t *)codes), words_u32x4);
        for (nk_size_t word = 0; word != 4; ++word)
            destination->values_f32x4[chunk * 4 + word] = nk_e2m3x4_to_f32x4_powervsx_(words_u32x4[word]);
    }
    destination->scales_i32x4 = (nk_vi32x4_t)nk_u8x4_to_u32x4_powervsx_(scales_u8x16);
}

NUMKONG_INLINE void nk_load_mxfp6e2m3x128_powervsx_(nk_mxfp6e2m3_cref_t source,
                                                    nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_mxfp6e2m3x128_to_operand_powervsx_((nk_u8_t const *)source.elements, vec_xl_len((nk_u8_t *)source.scales, 4),
                                          destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp6e2m3x128_powervsx_(nk_mxfp6e2m3_cref_t source,
                                                            nk_dot_ue8m0_f32x128_operand_powervsx_t *destination,
                                                            nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[8];
    for (nk_size_t chunk = 0; chunk != 8; ++chunk)
        codes_vec[chunk].vu8x16 = vec_xl_len((nk_u8_t *)source.elements + chunk * 16, chunk * 16 < dimensions ? 16 : 0);
    nk_mxfp6e2m3x128_to_operand_powervsx_((nk_u8_t const *)codes_vec,
                                          vec_xl_len((nk_u8_t *)source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP6E3M2 step at @p codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp6e3m2x128_to_operand_powervsx_(nk_u8_t const *codes, nk_vu8x16_t scales_u8x16,
                                                          nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_vu32x4_t words_u32x4[4];
    for (nk_size_t chunk = 0; chunk != 8; ++chunk) {
        nk_u8x16_to_u32x4x4_powervsx_(vec_xl(chunk * 16, (nk_u8_t *)codes), words_u32x4);
        for (nk_size_t word = 0; word != 4; ++word)
            destination->values_f32x4[chunk * 4 + word] = nk_e3m2x4_to_f32x4_powervsx_(words_u32x4[word]);
    }
    destination->scales_i32x4 = (nk_vi32x4_t)nk_u8x4_to_u32x4_powervsx_(scales_u8x16);
}

NUMKONG_INLINE void nk_load_mxfp6e3m2x128_powervsx_(nk_mxfp6e3m2_cref_t source,
                                                    nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_mxfp6e3m2x128_to_operand_powervsx_((nk_u8_t const *)source.elements, vec_xl_len((nk_u8_t *)source.scales, 4),
                                          destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp6e3m2x128_powervsx_(nk_mxfp6e3m2_cref_t source,
                                                            nk_dot_ue8m0_f32x128_operand_powervsx_t *destination,
                                                            nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[8];
    for (nk_size_t chunk = 0; chunk != 8; ++chunk)
        codes_vec[chunk].vu8x16 = vec_xl_len((nk_u8_t *)source.elements + chunk * 16, chunk * 16 < dimensions ? 16 : 0);
    nk_mxfp6e3m2x128_to_operand_powervsx_((nk_u8_t const *)codes_vec,
                                          vec_xl_len((nk_u8_t *)source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP8E4M3 step at @p codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp8e4m3x128_to_operand_powervsx_(nk_u8_t const *codes, nk_vu8x16_t scales_u8x16,
                                                          nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_vu32x4_t words_u32x4[4];
    for (nk_size_t chunk = 0; chunk != 8; ++chunk) {
        nk_u8x16_to_u32x4x4_powervsx_(vec_xl(chunk * 16, (nk_u8_t *)codes), words_u32x4);
        for (nk_size_t word = 0; word != 4; ++word)
            destination->values_f32x4[chunk * 4 + word] = nk_e4m3x4_to_f32x4_powervsx_(words_u32x4[word]);
    }
    destination->scales_i32x4 = (nk_vi32x4_t)nk_u8x4_to_u32x4_powervsx_(scales_u8x16);
}

NUMKONG_INLINE void nk_load_mxfp8e4m3x128_powervsx_(nk_mxfp8e4m3_cref_t source,
                                                    nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_mxfp8e4m3x128_to_operand_powervsx_((nk_u8_t const *)source.elements, vec_xl_len((nk_u8_t *)source.scales, 4),
                                          destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp8e4m3x128_powervsx_(nk_mxfp8e4m3_cref_t source,
                                                            nk_dot_ue8m0_f32x128_operand_powervsx_t *destination,
                                                            nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[8];
    for (nk_size_t chunk = 0; chunk != 8; ++chunk)
        codes_vec[chunk].vu8x16 = vec_xl_len((nk_u8_t *)source.elements + chunk * 16, chunk * 16 < dimensions ? 16 : 0);
    nk_mxfp8e4m3x128_to_operand_powervsx_((nk_u8_t const *)codes_vec,
                                          vec_xl_len((nk_u8_t *)source.scales, dimensions / 32), destination);
}

/** Widens a 128-element MXFP8E5M2 step at @p codes into the operand both loaders fill. */
NUMKONG_INLINE void nk_mxfp8e5m2x128_to_operand_powervsx_(nk_u8_t const *codes, nk_vu8x16_t scales_u8x16,
                                                          nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_vu32x4_t words_u32x4[4];
    for (nk_size_t chunk = 0; chunk != 8; ++chunk) {
        nk_u8x16_to_u32x4x4_powervsx_(vec_xl(chunk * 16, (nk_u8_t *)codes), words_u32x4);
        for (nk_size_t word = 0; word != 4; ++word)
            destination->values_f32x4[chunk * 4 + word] = nk_e5m2x4_to_f32x4_powervsx_(words_u32x4[word]);
    }
    destination->scales_i32x4 = (nk_vi32x4_t)nk_u8x4_to_u32x4_powervsx_(scales_u8x16);
}

NUMKONG_INLINE void nk_load_mxfp8e5m2x128_powervsx_(nk_mxfp8e5m2_cref_t source,
                                                    nk_dot_ue8m0_f32x128_operand_powervsx_t *destination) {
    nk_mxfp8e5m2x128_to_operand_powervsx_((nk_u8_t const *)source.elements, vec_xl_len((nk_u8_t *)source.scales, 4),
                                          destination);
}

/** The first @p dimensions of a step, a multiple of 32; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_mxfp8e5m2x128_powervsx_(nk_mxfp8e5m2_cref_t source,
                                                            nk_dot_ue8m0_f32x128_operand_powervsx_t *destination,
                                                            nk_size_t dimensions) {
    nk_b128_vec_t codes_vec[8];
    for (nk_size_t chunk = 0; chunk != 8; ++chunk)
        codes_vec[chunk].vu8x16 = vec_xl_len((nk_u8_t *)source.elements + chunk * 16, chunk * 16 < dimensions ? 16 : 0);
    nk_mxfp8e5m2x128_to_operand_powervsx_((nk_u8_t const *)codes_vec,
                                          vec_xl_len((nk_u8_t *)source.scales, dimensions / 32), destination);
}

NUMKONG_INLINE void nk_dot_ue8m0_init_powervsx(nk_dot_ue8m0_state_powervsx_t *state) {
    state->sums_f32x4 = vec_splats(0.0f), state->exponents_i32x4 = vec_splats((nk_i32_t)0);
}

/** Adds block j's partial in lane j of @p partials_f32x4 at the sum of its scale codes, rescaling
 *  the lane to the larger exponent by powers of two clamped at 2⁻¹²⁶, so each add rounds once:
 *  0x00 codes zero their block, 0xFF codes make it NaN, and zero partials keep the exponent. */
NUMKONG_INLINE void nk_dot_ue8m0_flush_powervsx_(nk_dot_ue8m0_state_powervsx_t *state, nk_vf32x4_t partials_f32x4,
                                                 nk_vi32x4_t a_scales_i32x4, nk_vi32x4_t b_scales_i32x4) {
    nk_vi32x4_t const zero_i32x4 = vec_splats((nk_i32_t)0), lowest_i32x4 = vec_splats((nk_i32_t)-126);
    nk_vi32x4_t const nan_code_i32x4 = vec_splats((nk_i32_t)0xFF);
    nk_vf32x4_t const zero_f32x4 = vec_splats(0.0f);
    partials_f32x4 = vec_sel(partials_f32x4, zero_f32x4,
                             vec_or(vec_cmpeq(a_scales_i32x4, zero_i32x4), vec_cmpeq(b_scales_i32x4, zero_i32x4)));
    partials_f32x4 = vec_sel(
        partials_f32x4, (nk_vf32x4_t)vec_splats((nk_u32_t)0x7FC00000),
        vec_or(vec_cmpeq(a_scales_i32x4, nan_code_i32x4), vec_cmpeq(b_scales_i32x4, nan_code_i32x4)));
    nk_vi32x4_t const exponents_i32x4 = vec_add(a_scales_i32x4, b_scales_i32x4);
    // An empty lane takes the block's exponent, so cancelled blocks never clamp later ones
    nk_vi32x4_t const raised_i32x4 = vec_sel(vec_max(state->exponents_i32x4, exponents_i32x4), exponents_i32x4,
                                             vec_cmpeq(state->sums_f32x4, zero_f32x4));
    nk_vi32x4_t const top_i32x4 = vec_sel(raised_i32x4, state->exponents_i32x4, vec_cmpeq(partials_f32x4, zero_f32x4));
    nk_vf32x4_t const kept_f32x4 = vec_mul(
        state->sums_f32x4, nk_f32x4_powers_of_two_powervsx_(
                               vec_max(vec_min(vec_sub(state->exponents_i32x4, top_i32x4), zero_i32x4), lowest_i32x4)));
    state->sums_f32x4 = vec_madd(partials_f32x4,
                                 nk_f32x4_powers_of_two_powervsx_(
                                     vec_max(vec_min(vec_sub(exponents_i32x4, top_i32x4), zero_i32x4), lowest_i32x4)),
                                 kept_f32x4);
    state->exponents_i32x4 = top_i32x4;
}

/** Lane j of the result sums the four lanes of @p first_f32x4 for j = 0, and so on: even and odd
 *  words merge pairwise, then doublewords. */
NUMKONG_INLINE nk_vf32x4_t nk_f32x4x4_transpose_add_powervsx_(nk_vf32x4_t first_f32x4, nk_vf32x4_t second_f32x4,
                                                              nk_vf32x4_t third_f32x4, nk_vf32x4_t fourth_f32x4) {
    nk_vf32x4_t const leading_f32x4 = vec_add(vec_mergee(first_f32x4, second_f32x4),
                                              vec_mergeo(first_f32x4, second_f32x4));
    nk_vf32x4_t const trailing_f32x4 = vec_add(vec_mergee(third_f32x4, fourth_f32x4),
                                               vec_mergeo(third_f32x4, fourth_f32x4));
    nk_vf32x4_t const leading_sums_f32x4 = vec_add(
        leading_f32x4, (nk_vf32x4_t)vec_mergel((nk_vu64x2_t)leading_f32x4, (nk_vu64x2_t)leading_f32x4));
    nk_vf32x4_t const trailing_sums_f32x4 = vec_add(
        trailing_f32x4, (nk_vf32x4_t)vec_mergel((nk_vu64x2_t)trailing_f32x4, (nk_vu64x2_t)trailing_f32x4));
    return (nk_vf32x4_t)vec_mergeh((nk_vu64x2_t)leading_sums_f32x4, (nk_vu64x2_t)trailing_sums_f32x4);
}

/** Exact F32 products, 8 per lane per block, then a transposing reduction: each block sum is exact
 *  for MXFP4 and MXFP6 and rounds for MXFP8. */
NUMKONG_INLINE void nk_dot_ue8m0_f32x128_update_powervsx(nk_dot_ue8m0_state_powervsx_t *state,
                                                         nk_dot_ue8m0_f32x128_operand_powervsx_t a,
                                                         nk_dot_ue8m0_f32x128_operand_powervsx_t b,
                                                         nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    nk_vf32x4_t first_f32x4 = vec_mul(a.values_f32x4[0], b.values_f32x4[0]);
    nk_vf32x4_t second_f32x4 = vec_mul(a.values_f32x4[8], b.values_f32x4[8]);
    nk_vf32x4_t third_f32x4 = vec_mul(a.values_f32x4[16], b.values_f32x4[16]);
    nk_vf32x4_t fourth_f32x4 = vec_mul(a.values_f32x4[24], b.values_f32x4[24]);
    for (nk_size_t offset = 1; offset != 8; ++offset) {
        first_f32x4 = vec_madd(a.values_f32x4[offset], b.values_f32x4[offset], first_f32x4);
        second_f32x4 = vec_madd(a.values_f32x4[8 + offset], b.values_f32x4[8 + offset], second_f32x4);
        third_f32x4 = vec_madd(a.values_f32x4[16 + offset], b.values_f32x4[16 + offset], third_f32x4);
        fourth_f32x4 = vec_madd(a.values_f32x4[24 + offset], b.values_f32x4[24 + offset], fourth_f32x4);
    }
    nk_dot_ue8m0_flush_powervsx_(
        state, nk_f32x4x4_transpose_add_powervsx_(first_f32x4, second_f32x4, third_f32x4, fourth_f32x4), a.scales_i32x4,
        b.scales_i32x4);
}

/** Each state's lanes added in descending exponent order by the flush's rule, so lanes that cancel
 *  exactly empty the sum before smaller ones join: @p sums gets the sums and @p exponents their
 *  powers of two, the code sums less 254. */
NUMKONG_INLINE void nk_dot_ue8m0_finalize_powervsx(                                             //
    nk_dot_ue8m0_state_powervsx_t const *state_a, nk_dot_ue8m0_state_powervsx_t const *state_b, //
    nk_dot_ue8m0_state_powervsx_t const *state_c, nk_dot_ue8m0_state_powervsx_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *sums, nk_b128_vec_t *exponents) {
    nk_unused_(total_dimensions);
    nk_dot_ue8m0_state_powervsx_t const *states[4] = {state_a, state_b, state_c, state_d};
    for (nk_size_t index = 0; index != 4; ++index) {
        nk_b128_vec_t lane_sums_vec, lane_exponents_vec;
        lane_sums_vec.vf32x4 = states[index]->sums_f32x4, lane_exponents_vec.vi32x4 = states[index]->exponents_i32x4;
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

/** Squared differences of four blocks: both blocks of each lane align to its larger scale code, so
 *  each difference subtracts before it rounds, and the sums of squares join the wide sums at twice
 *  that code; a 0x00 scale reads its block as zeros and 0xFF makes the lane NaN. */
NUMKONG_INLINE void nk_dot_ue8m0_f32x128_differences_update_powervsx(nk_dot_ue8m0_state_powervsx_t *state,
                                                                     nk_dot_ue8m0_f32x128_operand_powervsx_t a,
                                                                     nk_dot_ue8m0_f32x128_operand_powervsx_t b,
                                                                     nk_size_t depth_offset,
                                                                     nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    nk_vi32x4_t const larger_i32x4 = vec_max(a.scales_i32x4, b.scales_i32x4);
    nk_vi32x4_t const lowest_i32x4 = vec_splats((nk_i32_t)-126), zero_i32x4 = vec_splats((nk_i32_t)0);
    nk_vf32x4_t const a_factors_f32x4 = vec_sel(
        nk_f32x4_powers_of_two_powervsx_(vec_max(vec_sub(a.scales_i32x4, larger_i32x4), lowest_i32x4)),
        vec_splats(0.0f), vec_cmpeq(a.scales_i32x4, zero_i32x4));
    nk_vf32x4_t const b_factors_f32x4 = vec_sel(
        nk_f32x4_powers_of_two_powervsx_(vec_max(vec_sub(b.scales_i32x4, larger_i32x4), lowest_i32x4)),
        vec_splats(0.0f), vec_cmpeq(b.scales_i32x4, zero_i32x4));
    nk_vf32x4_t const a_first_factor_f32x4 = vec_splat(a_factors_f32x4, 0);
    nk_vf32x4_t const b_first_factor_f32x4 = vec_splat(b_factors_f32x4, 0);
    nk_vf32x4_t const a_second_factor_f32x4 = vec_splat(a_factors_f32x4, 1);
    nk_vf32x4_t const b_second_factor_f32x4 = vec_splat(b_factors_f32x4, 1);
    nk_vf32x4_t const a_third_factor_f32x4 = vec_splat(a_factors_f32x4, 2);
    nk_vf32x4_t const b_third_factor_f32x4 = vec_splat(b_factors_f32x4, 2);
    nk_vf32x4_t const a_fourth_factor_f32x4 = vec_splat(a_factors_f32x4, 3);
    nk_vf32x4_t const b_fourth_factor_f32x4 = vec_splat(b_factors_f32x4, 3);
    nk_vf32x4_t first_f32x4 = vec_splats(0.0f), second_f32x4 = vec_splats(0.0f);
    nk_vf32x4_t third_f32x4 = vec_splats(0.0f), fourth_f32x4 = vec_splats(0.0f);
    for (nk_size_t offset = 0; offset != 8; ++offset) {
        nk_vf32x4_t const first_difference_f32x4 = vec_nmsub(b.values_f32x4[offset], b_first_factor_f32x4,
                                                             vec_mul(a.values_f32x4[offset], a_first_factor_f32x4));
        first_f32x4 = vec_madd(first_difference_f32x4, first_difference_f32x4, first_f32x4);
        nk_vf32x4_t const second_difference_f32x4 = vec_nmsub(
            b.values_f32x4[8 + offset], b_second_factor_f32x4,
            vec_mul(a.values_f32x4[8 + offset], a_second_factor_f32x4));
        second_f32x4 = vec_madd(second_difference_f32x4, second_difference_f32x4, second_f32x4);
        nk_vf32x4_t const third_difference_f32x4 = vec_nmsub(
            b.values_f32x4[16 + offset], b_third_factor_f32x4,
            vec_mul(a.values_f32x4[16 + offset], a_third_factor_f32x4));
        third_f32x4 = vec_madd(third_difference_f32x4, third_difference_f32x4, third_f32x4);
        nk_vf32x4_t const fourth_difference_f32x4 = vec_nmsub(
            b.values_f32x4[24 + offset], b_fourth_factor_f32x4,
            vec_mul(a.values_f32x4[24 + offset], a_fourth_factor_f32x4));
        fourth_f32x4 = vec_madd(fourth_difference_f32x4, fourth_difference_f32x4, fourth_f32x4);
    }
    nk_dot_ue8m0_flush_powervsx_(
        state, nk_f32x4x4_transpose_add_powervsx_(first_f32x4, second_f32x4, third_f32x4, fourth_f32x4), larger_i32x4,
        larger_i32x4);
}

#pragma endregion MX One To One

#if NUMKONG_TARGET_POWERVSX
#if NUMKONG_FAMILY_DOT

#pragma region F32 and F64 Floats

NUMKONG_API nk_status_t nk_dot_f32_powervsx(nk_f32_t const *a_scalars, nk_f32_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Upcast f32 → f64 for accumulation via vec_doublee (even lanes) and vec_doubleo (odd lanes)
    nk_vf64x2_t sum_even_f64x2 = vec_splats((nk_f64_t)0);
    nk_vf64x2_t sum_odd_f64x2 = vec_splats((nk_f64_t)0);
    nk_vf32x4_t a_f32x4, b_f32x4;
    nk_size_t tail_bytes;

nk_dot_f32_powervsx_cycle:
    if (count_scalars < 4) {
        tail_bytes = count_scalars * sizeof(nk_f32_t);
        a_f32x4 = vec_xl_len((nk_f32_t *)a_scalars, tail_bytes);
        b_f32x4 = vec_xl_len((nk_f32_t *)b_scalars, tail_bytes);
        count_scalars = 0;
    }
    else {
        a_f32x4 = vec_xl(0, a_scalars);
        b_f32x4 = vec_xl(0, b_scalars);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }

    // Widen even/odd f32 lanes → f64x2, then FMA
    nk_vf64x2_t a_even_f64x2 = vec_doublee(a_f32x4);
    nk_vf64x2_t b_even_f64x2 = vec_doublee(b_f32x4);
    nk_vf64x2_t a_odd_f64x2 = vec_doubleo(a_f32x4);
    nk_vf64x2_t b_odd_f64x2 = vec_doubleo(b_f32x4);
    sum_even_f64x2 = vec_madd(a_even_f64x2, b_even_f64x2, sum_even_f64x2);
    sum_odd_f64x2 = vec_madd(a_odd_f64x2, b_odd_f64x2, sum_odd_f64x2);

    if (count_scalars) goto nk_dot_f32_powervsx_cycle;
    // Combine even and odd accumulators → final scalar
    nk_vf64x2_t total_f64x2 = vec_add(sum_even_f64x2, sum_odd_f64x2);
    *result = nk_hsum_f64x2_powervsx_(total_f64x2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64_powervsx(nk_f64_t const *a_scalars, nk_f64_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated dot product
    nk_vf64x2_t sum_f64x2 = vec_splats((nk_f64_t)0);
    nk_vf64x2_t compensation_f64x2 = vec_splats((nk_f64_t)0);
    nk_vf64x2_t a_f64x2, b_f64x2;
    nk_size_t tail_bytes;

nk_dot_f64_powervsx_cycle:
    if (count_scalars < 2) {
        tail_bytes = count_scalars * sizeof(nk_f64_t);
        a_f64x2 = vec_xl_len((nk_f64_t *)a_scalars, tail_bytes);
        b_f64x2 = vec_xl_len((nk_f64_t *)b_scalars, tail_bytes);
        count_scalars = 0;
    }
    else {
        a_f64x2 = vec_xl(0, a_scalars);
        b_f64x2 = vec_xl(0, b_scalars);
        a_scalars += 2, b_scalars += 2, count_scalars -= 2;
    }

    // TwoProd: product = a * b, error = msub(a, b, product) captures rounding error
    nk_vf64x2_t product_f64x2 = vec_mul(a_f64x2, b_f64x2);
    nk_vf64x2_t product_error_f64x2 = vec_msub(a_f64x2, b_f64x2, product_f64x2);
    // TwoSum: (t, q) = TwoSum(sum, product) where t = sum + product rounded, q = error
    nk_vf64x2_t tentative_sum_f64x2 = vec_add(sum_f64x2, product_f64x2);
    nk_vf64x2_t virtual_addend_f64x2 = vec_sub(tentative_sum_f64x2, sum_f64x2);
    nk_vf64x2_t sum_error_f64x2 = vec_add(vec_sub(sum_f64x2, vec_sub(tentative_sum_f64x2, virtual_addend_f64x2)),
                                          vec_sub(product_f64x2, virtual_addend_f64x2));
    // Update: sum = t, compensation += q + r
    sum_f64x2 = tentative_sum_f64x2;
    compensation_f64x2 = vec_add(compensation_f64x2, vec_add(sum_error_f64x2, product_error_f64x2));

    if (count_scalars) goto nk_dot_f64_powervsx_cycle;
    // Compensated horizontal reduction preserving Dot2 error tracking
    *result = nk_dot_stable_sum_f64x2_powervsx_(sum_f64x2, compensation_f64x2);
    return nk_success_k;
}

#pragma endregion F32 and F64 Floats
#pragma region F16 and BF16 Floats

NUMKONG_API nk_status_t nk_dot_bf16_powervsx(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars,
                                             nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // bf16 → f32 via mergeh/mergel with zero: shift 16 bits into f32 upper half
    nk_vu16x8_t zero_u16x8 = vec_splats((nk_u16_t)0);
    nk_vf32x4_t sum_f32x4 = vec_splats((nk_f32_t)0);
    nk_vu16x8_t a_u16x8, b_u16x8;
    nk_size_t tail_bytes;

nk_dot_bf16_powervsx_cycle:
    if (count_scalars < 8) {
        tail_bytes = count_scalars * sizeof(nk_bf16_t);
        a_u16x8 = vec_xl_len((nk_u16_t *)a_scalars, tail_bytes);
        b_u16x8 = vec_xl_len((nk_u16_t *)b_scalars, tail_bytes);
        count_scalars = 0;
    }
    else {
        a_u16x8 = vec_xl(0, (nk_u16_t const *)a_scalars);
        b_u16x8 = vec_xl(0, (nk_u16_t const *)b_scalars);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }

    // Convert bf16 → f32: merge with zero puts bf16 bits in upper 16 of each f32
    nk_vf32x4_t a_high_f32x4 = (nk_vf32x4_t)vec_mergeh(zero_u16x8, a_u16x8);
    nk_vf32x4_t a_low_f32x4 = (nk_vf32x4_t)vec_mergel(zero_u16x8, a_u16x8);
    nk_vf32x4_t b_high_f32x4 = (nk_vf32x4_t)vec_mergeh(zero_u16x8, b_u16x8);
    nk_vf32x4_t b_low_f32x4 = (nk_vf32x4_t)vec_mergel(zero_u16x8, b_u16x8);
    sum_f32x4 = vec_madd(a_high_f32x4, b_high_f32x4, sum_f32x4);
    sum_f32x4 = vec_madd(a_low_f32x4, b_low_f32x4, sum_f32x4);

    if (count_scalars) goto nk_dot_bf16_powervsx_cycle;
    *result = nk_hsum_f32x4_powervsx_(sum_f32x4);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f16_powervsx(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars,
                                            nk_size_t count_scalars, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // f16 → f32 via vec_extract_fp32_from_shorth/shortl (Power9 XVCVHPSP)
    nk_vf32x4_t sum_f32x4 = vec_splats((nk_f32_t)0);
    nk_vu16x8_t a_u16x8, b_u16x8;
    nk_size_t tail_bytes;

nk_dot_f16_powervsx_cycle:
    if (count_scalars < 8) {
        tail_bytes = count_scalars * sizeof(nk_f16_t);
        a_u16x8 = vec_xl_len((nk_u16_t *)a_scalars, tail_bytes);
        b_u16x8 = vec_xl_len((nk_u16_t *)b_scalars, tail_bytes);
        count_scalars = 0;
    }
    else {
        a_u16x8 = vec_xl(0, (nk_u16_t const *)a_scalars);
        b_u16x8 = vec_xl(0, (nk_u16_t const *)b_scalars);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }

    // Convert f16 → f32 via hardware XVCVHPSP
    nk_vf32x4_t a_high_f32x4 = vec_extract_fp32_from_shorth(a_u16x8);
    nk_vf32x4_t a_low_f32x4 = vec_extract_fp32_from_shortl(a_u16x8);
    nk_vf32x4_t b_high_f32x4 = vec_extract_fp32_from_shorth(b_u16x8);
    nk_vf32x4_t b_low_f32x4 = vec_extract_fp32_from_shortl(b_u16x8);
    sum_f32x4 = vec_madd(a_high_f32x4, b_high_f32x4, sum_f32x4);
    sum_f32x4 = vec_madd(a_low_f32x4, b_low_f32x4, sum_f32x4);

    if (count_scalars) goto nk_dot_f16_powervsx_cycle;
    *result = nk_hsum_f32x4_powervsx_(sum_f32x4);
    return nk_success_k;
}

#pragma endregion F16 and BF16 Floats
#pragma region I8 and U8 Integers

NUMKONG_API nk_status_t nk_dot_i8_powervsx(nk_i8_t const *a_scalars, nk_i8_t const *b_scalars, nk_size_t count_scalars,
                                           nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Algebraic transform for i8 × i8 using VMSUMMBM (i8 × u8 → i32):
    //     b' = b ⊕ 0x80  (reinterpret signed as unsigned)
    //     a · b = a · b' − 128 · Σa
    // Σ(a+128) accumulated via VSUM4UBS; correction applied after loop.
    // Tail handling is free: vec_xl_len zero-fills unused lanes.
    //   - Product: 0 × (0⊕0x80) = 0 → no spurious contribution
    //   - Correction: (0⊕0x80) = 128 in sum_a_biased, compensated by count_padded
    nk_vu8x16_t const bias_u8x16 = vec_splats((nk_u8_t)0x80);
    nk_vi32x4_t accumulator_i32x4 = vec_splats((nk_i32_t)0);
    nk_vu32x4_t sum_a_biased_u32x4 = vec_splats((nk_u32_t)0);
    nk_size_t count_padded = nk_size_round_up_to_multiple_(count_scalars, 16);
    nk_vi8x16_t a_i8x16;
    nk_vu8x16_t b_biased_u8x16;
    nk_size_t tail_bytes;

nk_dot_i8_powervsx_cycle:
    if (count_scalars < 16) {
        tail_bytes = count_scalars * sizeof(nk_i8_t);
        a_i8x16 = vec_xl_len((nk_i8_t *)a_scalars, tail_bytes);
        b_biased_u8x16 = vec_xor(vec_xl_len((nk_u8_t *)b_scalars, tail_bytes), bias_u8x16);
        count_scalars = 0;
    }
    else {
        a_i8x16 = vec_xl(0, a_scalars);
        b_biased_u8x16 = vec_xor(vec_xl(0, (nk_u8_t *)b_scalars), bias_u8x16);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }

    // VMSUMMBM: i8 × u8 → i32 (16 products per instruction)
    accumulator_i32x4 = vec_msum(a_i8x16, b_biased_u8x16, accumulator_i32x4);
    // VSUM4UBS: accumulate Σ(a+128) as unsigned (independent chain, good ILP)
    sum_a_biased_u32x4 = vec_sum4s(vec_xor((nk_vu8x16_t)a_i8x16, bias_u8x16), sum_a_biased_u32x4);

    if (count_scalars) goto nk_dot_i8_powervsx_cycle;

    // Correction: a · b = biased_dot − 128 · Σa, which expands to
    // biased_dot − 128 · (Σ(a+128) − 128 · count_padded).
    nk_i32_t biased_dot = nk_hsum_i32x4_powervsx_(accumulator_i32x4);
    nk_i64_t correction = 128LL * (nk_i64_t)nk_hsum_u32x4_powervsx_(sum_a_biased_u32x4) -
                          16384LL * (nk_i64_t)count_padded;
    *result = (nk_i32_t)((nk_i64_t)biased_dot - correction);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u8_powervsx(nk_u8_t const *a_scalars, nk_u8_t const *b_scalars, nk_size_t count_scalars,
                                           nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // vec_msum: multiply u8 × u8 pairs and accumulate 16 products → 4 u32 lanes per call
    nk_vu32x4_t accumulator_u32x4 = vec_splats((nk_u32_t)0);
    nk_vu8x16_t a_u8x16, b_u8x16;
    nk_size_t tail_bytes;

nk_dot_u8_powervsx_cycle:
    if (count_scalars < 16) {
        tail_bytes = count_scalars * sizeof(nk_u8_t);
        a_u8x16 = vec_xl_len((nk_u8_t *)a_scalars, tail_bytes);
        b_u8x16 = vec_xl_len((nk_u8_t *)b_scalars, tail_bytes);
        count_scalars = 0;
    }
    else {
        a_u8x16 = vec_xl(0, a_scalars);
        b_u8x16 = vec_xl(0, b_scalars);
        a_scalars += 16, b_scalars += 16, count_scalars -= 16;
    }

    // Unsigned × unsigned multiply-sum: 16 u8 products accumulated into 4 u32 lanes
    accumulator_u32x4 = vec_msum(a_u8x16, b_u8x16, accumulator_u32x4);

    if (count_scalars) goto nk_dot_u8_powervsx_cycle;
    *result = nk_hsum_u32x4_powervsx_(accumulator_u32x4);
    return nk_success_k;
}

#pragma endregion I8 and U8 Integers
#pragma region Binary

NUMKONG_API nk_status_t nk_dot_u1_powervsx(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n_bits / NUMKONG_BITS_PER_BYTE;
    nk_vu64x2_t accumulator_u64x2 = vec_splats((nk_u64_t)0);
    nk_vu8x16_t a_u8x16, b_u8x16;

nk_dot_u1_powervsx_cycle:
    if (n_bytes < 16) {
        a_u8x16 = vec_xl_len((nk_u8_t *)a, n_bytes);
        b_u8x16 = vec_xl_len((nk_u8_t *)b, n_bytes);
        n_bytes = 0;
    }
    else {
        a_u8x16 = vec_xl(0, (nk_u8_t const *)a);
        b_u8x16 = vec_xl(0, (nk_u8_t const *)b);
        a += 16, b += 16, n_bytes -= 16;
    }

    // AND → doubleword popcount (vpopcntd) → accumulate u64 lanes
    nk_vu8x16_t and_u8x16 = vec_and(a_u8x16, b_u8x16);
    nk_vu64x2_t popcnt_u64x2 = vec_popcnt((nk_vu64x2_t)and_u8x16);
    accumulator_u64x2 = vec_add(accumulator_u64x2, popcnt_u64x2);

    if (n_bytes) goto nk_dot_u1_powervsx_cycle;
    *result = (nk_u32_t)nk_hsum_u64x2_powervsx_(accumulator_u64x2);
    return nk_success_k;
}

#pragma endregion Binary
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_nvfp4_powervsx(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_dot_nvfp4x128_state_powervsx_t state;
    nk_dot_nvfp4x128_operand_powervsx_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_nvfp4x128_init_powervsx(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_powervsx_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_powervsx_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_powervsx_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_powervsx_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_nvfp4x128_update_powervsx(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_powervsx(&state, &state, &state, &state, n, &sums_vec);
    *result = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_mxfp4_powervsx(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_powervsx_t state;
    nk_dot_ue8m0_f32x128_operand_powervsx_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_powervsx(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp4x128_powervsx_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp4x128_powervsx_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp4x128_powervsx_(nk_mxfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp4x128_powervsx_(nk_mxfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_powervsx(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_powervsx(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_powervsx_(&sums_vec, 1, exponents_vec.i32s[0] - 2, lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_powervsx(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_powervsx_t state;
    nk_dot_ue8m0_f32x128_operand_powervsx_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_powervsx(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e2m3x128_powervsx_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e2m3x128_powervsx_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e2m3x128_powervsx_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand,
                                                    active_dimensions);
            nk_partial_load_mxfp6e2m3x128_powervsx_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand,
                                                    active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_powervsx(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_powervsx(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_powervsx_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_powervsx(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_ue8m0_state_powervsx_t state;
    nk_dot_ue8m0_f32x128_operand_powervsx_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_powervsx(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e3m2x128_powervsx_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e3m2x128_powervsx_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e3m2x128_powervsx_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand,
                                                    active_dimensions);
            nk_partial_load_mxfp6e3m2x128_powervsx_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand,
                                                    active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_powervsx(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_powervsx(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_powervsx_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_powervsx(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_powervsx_t state;
    nk_dot_ue8m0_f32x128_operand_powervsx_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_powervsx(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_powervsx_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_powervsx_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_powervsx_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand,
                                                    active_dimensions);
            nk_partial_load_mxfp8e4m3x128_powervsx_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand,
                                                    active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_powervsx(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_powervsx(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_powervsx_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_powervsx(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_powervsx_t state;
    nk_dot_ue8m0_f32x128_operand_powervsx_t a_operand, b_operand;
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_dot_ue8m0_init_powervsx(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_powervsx_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_powervsx_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_powervsx_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand,
                                                    active_dimensions);
            nk_partial_load_mxfp8e5m2x128_powervsx_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand,
                                                    active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_powervsx(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_ue8m0_finalize_powervsx(&state, &state, &state, &state, n, &sums_vec, &exponents_vec);
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_f32x4_from_relative_powervsx_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    *result = sums_vec.f32s[0];
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_nvfp4_powervsx(           //
    nk_nvfp4_cref_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(count, nk_nvfp4_k);
    // Sums dot the run with ones and squares dot it with itself; other strides step one block
    nk_dot_nvfp4x128_state_powervsx_t sum_state, sumsq_state;
    nk_dot_nvfp4x128_operand_powervsx_t ones_operand, operand;
    nk_b128_vec_t sums_vec;
    nk_nvfp4x128_ones_powervsx_(&ones_operand);
    nk_dot_nvfp4x128_init_powervsx(&sum_state), nk_dot_nvfp4x128_init_powervsx(&sumsq_state);
    nk_size_t const step_dimensions = stride == 8 ? 128 : 16;
    for (nk_size_t dimensions = 0; dimensions < count; dimensions += step_dimensions) {
        nk_size_t const active_dimensions = count - dimensions < step_dimensions ? count - dimensions : step_dimensions;
        nk_nvfp4_cref_t source;
        source.elements = data->elements + dimensions / 16 * stride;
        source.scales = data->scales + dimensions / 16 * (stride / 8), source.tensor_scale = data->tensor_scale;
        if (active_dimensions == 128) nk_load_nvfp4x128_powervsx_(source, &operand);
        else nk_partial_load_nvfp4x128_powervsx_(source, &operand, active_dimensions);
        nk_dot_nvfp4x128_update_powervsx(&sum_state, operand, ones_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_powervsx(&sumsq_state, operand, operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_powervsx(&sum_state, &sumsq_state, &sum_state, &sumsq_state, count, &sums_vec);
    *sum_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], data->tensor_scale, NUMKONG_NULL);
    *sumsq_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], data->tensor_scale, data->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE

#endif // NUMKONG_TARGET_POWERVSX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERVSX_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_DOT_POWERVSX_H
