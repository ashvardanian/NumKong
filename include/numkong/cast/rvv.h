/**
 *  @file include/numkong/cast/rvv.h
 *  @author Ash Vardanian
 *  @date January 13, 2026
 *  @brief SIMD-accelerated Type Conversions for RISC-V.
 *
 *  @sa c/numkong/cast.h
 *
 *  SpacemiT K1 and similar chips implement RVA22 profile with base RVV 1.0.
 *  This file provides vectorized type conversions for:
 *  - BF16 ↔ F32 (bit manipulation, no hardware support)
 *  - F16 ↔ F32 (bit manipulation, no hardware support)
 *  - E4M3 ↔ F32 (FP8 format for ML inference)
 *  - E5M2 ↔ F32 (FP8 format for ML training)
 *  - i4/u4 unpacking to i8/u8
 *
 *  Mini-float conversions use sign-symmetric magnitude LUTs: every mini-float format is
 *  sign|magnitude, so we store only the positive-half, magnitude, entries and extract the sign bit
 *  separately. This cuts LUT memory by 50-87% and fixes the E2M3FN NaN bug — E2M3FN has no NaN,
 *  index 31 is +7.5, not NaN.
 *
 *  8-bit formats, e4m3 and e5m2: sign = bit 7, magnitude = bits 6:0, 128 entries. 6-bit formats,
 *  e2m3 and e3m2: sign = bit 5, magnitude = bits 4:0, 32 entries.
 *
 *  @section rvv_cast_instructions Key RVV Cast Instructions
 *
 *  @verbatim
 *  Intrinsic                       Purpose
 *  vzext_vf4_u32m4                 Zero-extend u8 → u32 (4x widening)
 *  vsext_vf4_i32m4                 Sign-extend i8 → i32 (4x widening)
 *  vsll_vx / vsrl_vx               Bit shifts for field extraction
 *  vand_vx                         Bit masking
 *  vor_vv                          Combining bit fields
 *  vfcvt_f_xu_v                    Unsigned int → float
 *  vmseq_vx                        Compare for conditional selection
 *  vmerge_vvm                      Conditional select (blend)
 *  @endverbatim
 */
#ifndef NUMKONG_CAST_RVV_H
#define NUMKONG_CAST_RVV_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVV_

#include "numkong/types.h"
#include "numkong/cast/serial.h" // `nk_cast_elementwise_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

#pragma region Register to Register Helpers

/**
 *  @brief Convert bf16 (m1) to f32 (m2) register-to-register.
 *
 *  BF16 is the upper 16 bits of F32, same sign, exponent, and top 7 mantissa bits. Conversion is
 *  simply: f32_bits = bf16_bits << 16.
 */
NUMKONG_INLINE vfloat32m2_t nk_bf16m1_to_f32m2_rvv_(vuint16m1_t bf16_u16m1, nk_size_t vector_length) {
    vuint32m2_t bits_u32m2 = __riscv_vzext_vf2_u32m2(bf16_u16m1, vector_length);
    bits_u32m2 = __riscv_vsll_vx_u32m2(bits_u32m2, 16, vector_length);
    return __riscv_vreinterpret_v_u32m2_f32m2(bits_u32m2);
}

/**
 *  @brief Convert f32 (m2) to bf16 (m1) register-to-register.
 *
 *  Conversion with round-to-nearest-even (RNE): add (0x7FFF + lsb) to match hardware BF16 behavior.
 */
NUMKONG_INLINE vuint16m1_t nk_f32m2_to_bf16m1_rvv_(vfloat32m2_t f32_f32m2, nk_size_t vector_length) {
    vuint32m2_t bits_u32m2 = __riscv_vreinterpret_v_f32m2_u32m2(f32_f32m2);
    // Extract LSB of result (bit 16) for round-to-nearest-even
    vuint32m2_t lsb_u32m2 = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(bits_u32m2, 16, vector_length), 1,
                                                  vector_length);
    vuint32m2_t rounding_u32m2 = __riscv_vadd_vx_u32m2(lsb_u32m2, 0x7FFF, vector_length);
    vuint32m2_t rounded_u32m2 = __riscv_vadd_vv_u32m2(bits_u32m2, rounding_u32m2, vector_length);
    // NaNs skip rounding, which could carry them into infinity or zero, and keep a quiet payload
    vbool16_t is_nan_b16 = __riscv_vmfne_vv_f32m2_b16(f32_f32m2, f32_f32m2, vector_length);
    rounded_u32m2 = __riscv_vor_vx_u32m2_mu(is_nan_b16, rounded_u32m2, bits_u32m2, 0x00400000, vector_length);
    vuint32m2_t shifted_u32m2 = __riscv_vsrl_vx_u32m2(rounded_u32m2, 16, vector_length);
    return __riscv_vncvt_x_x_w_u16m1(shifted_u32m2, vector_length);
}

/**
 *  @brief Convert f16 (m1) to f32 (m2) register-to-register.
 *
 *  - F16: S EEEEE MMMMMMMMMM, 1 sign, 5 exponent, and 10 mantissa bits, exponent bias 15.
 *  - F32: S EEEEEEEE MMMMMMMMMMMMMMMMMMMMMMM, 1 sign, 8 exponent, and 23 mantissa bits, bias 127.
 *
 *  Uses the Giesen magic-multiply trick: treat the magnitude bits as a denormal f32 and multiply by
 *  2^112 to rebias the exponent. This correctly handles ±zero, denormals, and normals in a single
 *  FP multiply; only inf/NaN needs a fixup compare+merge.
 *
 *  @see Half to float done quick: https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/
 */
NUMKONG_INLINE vfloat32m2_t nk_f16m1_to_f32m2_rvv_(vuint16m1_t f16_u16m1, nk_size_t vector_length) {
    // Widen to 32-bit for manipulation
    vuint32m2_t bits_u32m2 = __riscv_vzext_vf2_u32m2(f16_u16m1, vector_length);
    // Extract sign: (raw >> 15) << 31
    vuint32m2_t sign_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vsrl_vx_u32m2(bits_u32m2, 15, vector_length), 31,
                                                   vector_length);
    // Strip sign, shift magnitude into f32 mantissa position.
    // For a normal f16 with exp E, this places E into the f32 exponent field,
    // creating a tiny f32 whose value is proportional to the f16 magnitude.
    vuint32m2_t nonsign_u32m2 = __riscv_vand_vx_u32m2(bits_u32m2, 0x7FFF, vector_length);
    vuint32m2_t shifted_u32m2 = __riscv_vsll_vx_u32m2(nonsign_u32m2, 13, vector_length);
    // Multiply by 2^112 (= magic 0x77800000 as f32) to rebias the exponent.
    // This single multiply correctly handles zero, denormals, and normals:
    //   zero:     0.0 × 2^112 = 0.0
    //   denormal: (M × 2^-136) × 2^112 = M × 2^-24  (correct f16 denormal value)
    //   normal:   (2^(E-127) × …) × 2^112 = 2^(E-15) × …  (correct rebiased value)
    vfloat32m2_t magic_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
        __riscv_vmv_v_x_u32m2(((nk_u32_t)(254 - 15) << 23), vector_length));
    vfloat32m2_t result_f32m2 = __riscv_vfmul_vv_f32m2(__riscv_vreinterpret_v_u32m2_f32m2(shifted_u32m2), magic_f32m2,
                                                       vector_length);
    // Inf/NaN fixup: the multiply maps f16 exp=31 to a large finite f32.
    // Detect those lanes and force the f32 exponent to 255 (inf/NaN).
    // Threshold 0x47800000 = 2^16; any f16 with exp=31 exceeds it after scaling.
    vfloat32m2_t infnan_threshold_f32m2 = __riscv_vreinterpret_v_u32m2_f32m2(
        __riscv_vmv_v_x_u32m2(((nk_u32_t)(127 + 16) << 23), vector_length));
    vbool16_t is_infnan_b16 = __riscv_vmfge_vv_f32m2_b16(result_f32m2, infnan_threshold_f32m2, vector_length);
    vuint32m2_t result_u32m2 = __riscv_vreinterpret_v_f32m2_u32m2(result_f32m2);
    vuint32m2_t fixed_u32m2 = __riscv_vor_vx_u32m2(result_u32m2, 0x7F800000, vector_length);
    result_u32m2 = __riscv_vmerge_vvm_u32m2(result_u32m2, fixed_u32m2, is_infnan_b16, vector_length);
    // Restore sign
    result_u32m2 = __riscv_vor_vv_u32m2(result_u32m2, sign_u32m2, vector_length);
    return __riscv_vreinterpret_v_u32m2_f32m2(result_u32m2);
}

/**
 *  @brief Convert f32 (m2) to f16 (m1) register-to-register.
 *
 *  Conversion: Rebias exponent from 127 to 15, truncate mantissa from 23 to 10 bits with rounding.
 */
NUMKONG_INLINE vuint16m1_t nk_f32m2_to_f16m1_rvv_(vfloat32m2_t f32_f32m2, nk_size_t vector_length) {
    // Full IEEE-754 f32→f16 with round-to-nearest-even, mirroring nk_f32_to_f16_serial. Each lane's
    // f32 exponent falls in exactly one bucket; per-bucket f16 magnitudes are computed unconditionally
    // and merged by mask. Sign is applied last; the result is narrowed u32m2 → u16m1.
    vuint32m2_t bits_u32m2 = __riscv_vreinterpret_v_f32m2_u32m2(f32_f32m2);
    vuint32m2_t sign_u32m2 = __riscv_vsll_vx_u32m2(__riscv_vsrl_vx_u32m2(bits_u32m2, 31, vector_length), 15,
                                                   vector_length);
    vuint32m2_t exponent_u32m2 = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(bits_u32m2, 23, vector_length), 0xFF,
                                                       vector_length);
    vuint32m2_t mantissa_u32m2 = __riscv_vand_vx_u32m2(bits_u32m2, 0x7FFFFF, vector_length);
    vuint32m2_t zeros_u32m2 = __riscv_vmv_v_x_u32m2(0, vector_length);

    // Exponent buckets: under [ ≤ 102], denormal [103..112], normal [113..142], overflow
    // [143..255], inf/nan [255]. exp==0 falls under "under" but yields 0 there, matching the
    // serial zero case.
    vbool16_t under_b16 = __riscv_vmsleu_vx_u32m2_b16(exponent_u32m2, 102, vector_length);
    vbool16_t denorm_b16 = __riscv_vmand_mm_b16(__riscv_vmsgtu_vx_u32m2_b16(exponent_u32m2, 102, vector_length),
                                                __riscv_vmsleu_vx_u32m2_b16(exponent_u32m2, 112, vector_length),
                                                vector_length);
    vbool16_t normal_b16 = __riscv_vmand_mm_b16(__riscv_vmsgtu_vx_u32m2_b16(exponent_u32m2, 112, vector_length),
                                                __riscv_vmsleu_vx_u32m2_b16(exponent_u32m2, 142, vector_length),
                                                vector_length);
    vbool16_t over_b16 = __riscv_vmsgtu_vx_u32m2_b16(exponent_u32m2, 142, vector_length);
    vbool16_t infnan_b16 = __riscv_vmseq_vx_u32m2_b16(exponent_u32m2, 255, vector_length);

    // Inf/NaN: 0x7C00 | (mant>>13), a NaN quieted keeping its top payload bits, as serial does.
    vuint32m2_t payload_u32m2 = __riscv_vsrl_vx_u32m2(mantissa_u32m2, 13, vector_length);
    vbool16_t nan_b16 = __riscv_vmsne_vx_u32m2_b16(mantissa_u32m2, 0, vector_length);
    payload_u32m2 = __riscv_vmerge_vvm_u32m2(payload_u32m2, __riscv_vor_vx_u32m2(payload_u32m2, 0x200, vector_length),
                                             nan_b16, vector_length);
    vuint32m2_t res_infnan_u32m2 = __riscv_vor_vx_u32m2(payload_u32m2, 0x7C00, vector_length);

    // Underflow: smallest denormal (1) only at exp==102 with nonzero mantissa, else zero.
    vbool16_t under_one_b16 = __riscv_vmand_mm_b16(__riscv_vmseq_vx_u32m2_b16(exponent_u32m2, 102, vector_length),
                                                   __riscv_vmsne_vx_u32m2_b16(mantissa_u32m2, 0, vector_length),
                                                   vector_length);
    vuint32m2_t res_under_u32m2 = __riscv_vmerge_vxm_u32m2(zeros_u32m2, 1, under_one_b16, vector_length);

    // f16 denormal range (exp 103..112): variable right-shift by sa = 126-exp (14..23) with RNE.
    vuint32m2_t sa_u32m2 = __riscv_vrsub_vx_u32m2(exponent_u32m2, 126, vector_length);
    vuint32m2_t sa1_u32m2 = __riscv_vsub_vx_u32m2(sa_u32m2, 1, vector_length);
    vuint32m2_t full_u32m2 = __riscv_vor_vx_u32m2(mantissa_u32m2, 0x800000, vector_length);
    vuint32m2_t dmantissa_u32m2 = __riscv_vsrl_vv_u32m2(full_u32m2, sa_u32m2, vector_length);
    vuint32m2_t d_round_u32m2 = __riscv_vand_vx_u32m2(__riscv_vsrl_vv_u32m2(full_u32m2, sa1_u32m2, vector_length), 1,
                                                      vector_length);
    vuint32m2_t d_stickymask_u32m2 = __riscv_vsub_vx_u32m2(
        __riscv_vsll_vv_u32m2(__riscv_vmv_v_x_u32m2(1, vector_length), sa1_u32m2, vector_length), 1, vector_length);
    vuint32m2_t d_sticky_u32m2 = __riscv_vand_vv_u32m2(full_u32m2, d_stickymask_u32m2, vector_length);
    vbool16_t d_roundup_b16 = __riscv_vmand_mm_b16(
        __riscv_vmsne_vx_u32m2_b16(d_round_u32m2, 0, vector_length),
        __riscv_vmor_mm_b16(
            __riscv_vmsne_vx_u32m2_b16(d_sticky_u32m2, 0, vector_length),
            __riscv_vmsne_vx_u32m2_b16(__riscv_vand_vx_u32m2(dmantissa_u32m2, 1, vector_length), 0, vector_length),
            vector_length),
        vector_length);
    vuint32m2_t res_denorm_u32m2 = __riscv_vadd_vv_u32m2(
        dmantissa_u32m2, __riscv_vmerge_vxm_u32m2(zeros_u32m2, 1, d_roundup_b16, vector_length), vector_length);

    // Normal range (exp 113..142): rebias to exp-112, mantissa >>13 with RNE; carry can push to overflow.
    vuint32m2_t f16_exponent_u32m2 = __riscv_vsub_vx_u32m2(exponent_u32m2, 112, vector_length);
    vuint32m2_t f16_mantissa_u32m2 = __riscv_vsrl_vx_u32m2(mantissa_u32m2, 13, vector_length);
    vuint32m2_t n_round_u32m2 = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(mantissa_u32m2, 12, vector_length), 1,
                                                      vector_length);
    vuint32m2_t n_sticky_u32m2 = __riscv_vand_vx_u32m2(mantissa_u32m2, 0xFFF, vector_length);
    vbool16_t n_roundup_b16 = __riscv_vmand_mm_b16(
        __riscv_vmsne_vx_u32m2_b16(n_round_u32m2, 0, vector_length),
        __riscv_vmor_mm_b16(
            __riscv_vmsne_vx_u32m2_b16(n_sticky_u32m2, 0, vector_length),
            __riscv_vmsne_vx_u32m2_b16(__riscv_vand_vx_u32m2(f16_mantissa_u32m2, 1, vector_length), 0, vector_length),
            vector_length),
        vector_length);
    f16_mantissa_u32m2 = __riscv_vadd_vv_u32m2(
        f16_mantissa_u32m2, __riscv_vmerge_vxm_u32m2(zeros_u32m2, 1, n_roundup_b16, vector_length), vector_length);
    vbool16_t n_carry_b16 = __riscv_vmsgtu_vx_u32m2_b16(f16_mantissa_u32m2, 0x3FF, vector_length);
    f16_mantissa_u32m2 = __riscv_vmerge_vxm_u32m2(f16_mantissa_u32m2, 0, n_carry_b16, vector_length);
    f16_exponent_u32m2 = __riscv_vadd_vv_u32m2(
        f16_exponent_u32m2, __riscv_vmerge_vxm_u32m2(zeros_u32m2, 1, n_carry_b16, vector_length), vector_length);
    vuint32m2_t res_normal_u32m2 = __riscv_vor_vv_u32m2(__riscv_vsll_vx_u32m2(f16_exponent_u32m2, 10, vector_length),
                                                        f16_mantissa_u32m2, vector_length);
    res_normal_u32m2 = __riscv_vmerge_vxm_u32m2(
        res_normal_u32m2, 0x7C00, __riscv_vmsgtu_vx_u32m2_b16(f16_exponent_u32m2, 30, vector_length), vector_length);

    // Merge buckets (default 0 = zero/underflow-to-zero); inf/nan merged last to win over overflow at exp==255.
    vuint32m2_t res_u32m2 = zeros_u32m2;
    res_u32m2 = __riscv_vmerge_vvm_u32m2(res_u32m2, res_under_u32m2, under_b16, vector_length);
    res_u32m2 = __riscv_vmerge_vvm_u32m2(res_u32m2, res_denorm_u32m2, denorm_b16, vector_length);
    res_u32m2 = __riscv_vmerge_vvm_u32m2(res_u32m2, res_normal_u32m2, normal_b16, vector_length);
    res_u32m2 = __riscv_vmerge_vxm_u32m2(res_u32m2, 0x7C00, over_b16, vector_length);
    res_u32m2 = __riscv_vmerge_vvm_u32m2(res_u32m2, res_infnan_u32m2, infnan_b16, vector_length);
    res_u32m2 = __riscv_vor_vv_u32m2(res_u32m2, sign_u32m2, vector_length);
    return __riscv_vncvt_x_x_w_u16m1(res_u32m2, vector_length);
}

/**
 *  @brief Convert e4m3 (m1) to f32 (m4) via a Giesen magic-multiply.
 *
 *  Reinterprets magnitude bits as a tiny f32, then multiplies by 2^(127-bias) to rebias, handling
 *  zero, subnormals, and normals in one vfmul, with a NaN fixup for magnitude 0x7F.
 *
 *  @see Half to float done quick: https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/
 */
NUMKONG_INLINE vfloat32m4_t nk_e4m3m1_to_f32m4_rvv_(vuint8m1_t e4m3_u8m1, nk_size_t vector_length) {
    // Extract sign: (raw & 0x80) → bit 7, shift to bit 31
    vuint32m4_t sign_u32m4 = __riscv_vsll_vx_u32m4(
        __riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(e4m3_u8m1, 0x80, vector_length), vector_length), 24,
        vector_length);
    // Strip sign to get 7-bit magnitude, widen to u32, shift left by 20
    vuint8m1_t nonsign_u8m1 = __riscv_vand_vx_u8m1(e4m3_u8m1, 0x7F, vector_length);
    vuint32m4_t nonsign_u32m4 = __riscv_vzext_vf4_u32m4(nonsign_u8m1, vector_length);
    vuint32m4_t shifted_u32m4 = __riscv_vsll_vx_u32m4(nonsign_u32m4, 20, vector_length);

    // Magic multiply: reinterpret as f32 × 2^120 rebiases from E4M3 (bias=7) to f32 (bias=127).
    vfloat32m4_t magic_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(
        __riscv_vmv_v_x_u32m4(0x7B800000, vector_length)); // 2^120 = (254-7)<<23
    vfloat32m4_t result_f32m4 = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(shifted_u32m4), magic_f32m4,
                                                       vector_length);

    // NaN fixup: masked OR writes sign|0x7FC00000 only into NaN lanes
    vbool8_t is_nan_b8 = __riscv_vmseq_vx_u8m1_b8(nonsign_u8m1, 0x7F, vector_length);
    vuint32m4_t result_u32m4 = __riscv_vor_vx_u32m4_mu(is_nan_b8, __riscv_vreinterpret_v_f32m4_u32m4(result_f32m4),
                                                       sign_u32m4, 0x7FC00000, vector_length);

    // Restore sign
    result_u32m4 = __riscv_vor_vv_u32m4(result_u32m4, sign_u32m4, vector_length);
    return __riscv_vreinterpret_v_u32m4_f32m4(result_u32m4);
}

/**
 *  @brief Convert e5m2 (m1) to f32 (m4) via a Giesen magic-multiply.
 *
 *  Reinterprets magnitude bits as a tiny f32, then multiplies by 2^(127-bias) to rebias, handling
 *  zero, subnormals, and normals in one vfmul, with an inf/NaN fixup for exp=31.
 *
 *  @see Half to float done quick: https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/
 */
NUMKONG_INLINE vfloat32m4_t nk_e5m2m1_to_f32m4_rvv_(vuint8m1_t e5m2_u8m1, nk_size_t vector_length) {
    // Extract sign: (raw & 0x80) → bit 7, shift to bit 31
    vuint32m4_t sign_u32m4 = __riscv_vsll_vx_u32m4(
        __riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(e5m2_u8m1, 0x80, vector_length), vector_length), 24,
        vector_length);
    // Strip sign to get 7-bit magnitude, widen to u32, shift left by 21
    vuint32m4_t nonsign_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(e5m2_u8m1, 0x7F, vector_length),
                                                        vector_length);
    vbool8_t is_nan_b8 = __riscv_vmsgtu_vx_u32m4_b8(nonsign_u32m4, 0x7C, vector_length);
    nonsign_u32m4 = __riscv_vmerge_vxm_u32m4(nonsign_u32m4, 0x7E, is_nan_b8, vector_length);
    vuint32m4_t shifted_u32m4 = __riscv_vsll_vx_u32m4(nonsign_u32m4, 21, vector_length);

    // Magic multiply: reinterpret as f32 × 2^112 rebiases from E5M2 (bias=15) to f32 (bias=127).
    vfloat32m4_t magic_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(
        __riscv_vmv_v_x_u32m4(0x77800000, vector_length)); // 2^112 = (254-15)<<23
    vfloat32m4_t result_f32m4 = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(shifted_u32m4), magic_f32m4,
                                                       vector_length);

    // Inf/NaN fixup: masked OR writes 0x7F800000 only into inf/NaN lanes (nonsign > 123)
    vbool8_t is_infnan_b8 = __riscv_vmsgtu_vx_u32m4_b8(nonsign_u32m4, 123, vector_length);
    vuint32m4_t result_u32m4 = __riscv_vor_vx_u32m4_mu(is_infnan_b8, __riscv_vreinterpret_v_f32m4_u32m4(result_f32m4),
                                                       __riscv_vreinterpret_v_f32m4_u32m4(result_f32m4), 0x7F800000,
                                                       vector_length);

    // Restore sign
    result_u32m4 = __riscv_vor_vv_u32m4(result_u32m4, sign_u32m4, vector_length);
    return __riscv_vreinterpret_v_u32m4_f32m4(result_u32m4);
}

/**
 *  @brief Convert e2m3 (m1) to f32 (m4) via a Giesen magic-multiply.
 *
 *  Reinterprets magnitude bits as a tiny f32, then multiplies by 2^(127-bias) to rebias, handling
 *  zero, subnormals, and normals in one vfmul. No inf/NaN in E2M3FN.
 *
 *  @see Half to float done quick: https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/
 */
NUMKONG_INLINE vfloat32m4_t nk_e2m3m1_to_f32m4_rvv_(vuint8m1_t e2m3_u8m1, nk_size_t vector_length) {
    // Extract sign: bit 5 → bit 31
    vuint32m4_t sign_u32m4 = __riscv_vsll_vx_u32m4(
        __riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(e2m3_u8m1, 0x20, vector_length), vector_length), 26,
        vector_length);
    // Strip sign to get 5-bit magnitude, widen to u32, shift left by 20
    vuint32m4_t nonsign_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(e2m3_u8m1, 0x1F, vector_length),
                                                        vector_length);
    vuint32m4_t shifted_u32m4 = __riscv_vsll_vx_u32m4(nonsign_u32m4, 20, vector_length);

    // Magic multiply: reinterpret as f32 × 2^126 rebiases from E2M3 (bias=1) to f32 (bias=127).
    vfloat32m4_t magic_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(
        __riscv_vmv_v_x_u32m4(0x7E800000, vector_length)); // 2^126 = (254-1)<<23
    vfloat32m4_t result_f32m4 = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(shifted_u32m4), magic_f32m4,
                                                       vector_length);

    // Restore sign (no inf/NaN fixup needed for E2M3FN)
    vuint32m4_t result_u32m4 = __riscv_vor_vv_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(result_f32m4), sign_u32m4,
                                                    vector_length);
    return __riscv_vreinterpret_v_u32m4_f32m4(result_u32m4);
}

/**
 *  @brief Convert e3m2 (m1) to f32 (m4) via a Giesen magic-multiply.
 *
 *  Reinterprets magnitude bits as a tiny f32, then multiplies by 2^(127-bias) to rebias, handling
 *  zero, subnormals, and normals in one vfmul. No inf/NaN in E3M2FN.
 *
 *  @see Half to float done quick: https://fgiesen.wordpress.com/2012/03/28/half-to-float-done-quic/
 */
NUMKONG_INLINE vfloat32m4_t nk_e3m2m1_to_f32m4_rvv_(vuint8m1_t e3m2_u8m1, nk_size_t vector_length) {
    // Extract sign: bit 5 → bit 31
    vuint32m4_t sign_u32m4 = __riscv_vsll_vx_u32m4(
        __riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(e3m2_u8m1, 0x20, vector_length), vector_length), 26,
        vector_length);
    // Strip sign to get 5-bit magnitude, widen to u32, shift left by 21
    vuint32m4_t nonsign_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vand_vx_u8m1(e3m2_u8m1, 0x1F, vector_length),
                                                        vector_length);
    vuint32m4_t shifted_u32m4 = __riscv_vsll_vx_u32m4(nonsign_u32m4, 21, vector_length);

    // Magic multiply: reinterpret as f32 × 2^124 rebiases from E3M2 (bias=3) to f32 (bias=127).
    vfloat32m4_t magic_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(
        __riscv_vmv_v_x_u32m4(0x7D800000, vector_length)); // 2^124 = (254-3)<<23
    vfloat32m4_t result_f32m4 = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(shifted_u32m4), magic_f32m4,
                                                       vector_length);

    // Restore sign (no inf/NaN fixup needed for E3M2FN)
    vuint32m4_t result_u32m4 = __riscv_vor_vv_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(result_f32m4), sign_u32m4,
                                                    vector_length);
    return __riscv_vreinterpret_v_u32m4_f32m4(result_u32m4);
}

/**
 *  @brief Convert e4m3 (m1) to bf16 (m2) via a Giesen magic-multiply.
 *
 *  Magic-multiplies to f32 and truncates to the upper 16 bits, with a NaN fixup for magnitude 0x7F.
 */
NUMKONG_INLINE vuint16m2_t nk_e4m3m1_to_bf16m2_rvv_(vuint8m1_t e4m3_u8m1, nk_size_t vector_length) {
    vuint8m1_t sign_u8m1 = __riscv_vand_vx_u8m1(e4m3_u8m1, 0x80, vector_length);
    vuint8m1_t nonsign_u8m1 = __riscv_vand_vx_u8m1(e4m3_u8m1, 0x7F, vector_length);
    vuint32m4_t nonsign_u32m4 = __riscv_vzext_vf4_u32m4(nonsign_u8m1, vector_length);
    vuint32m4_t shifted_u32m4 = __riscv_vsll_vx_u32m4(nonsign_u32m4, 20, vector_length);
    // Magic multiply: reinterpret as f32 × 2^120
    vfloat32m4_t magic_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(0x7B800000, vector_length));
    vfloat32m4_t result_f32m4 = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(shifted_u32m4), magic_f32m4,
                                                       vector_length);
    // Truncate f32 → bf16 (right shift 16, exact for all e4m3 values)
    vuint16m2_t result_u16m2 = __riscv_vnsrl_wx_u16m2(__riscv_vreinterpret_v_f32m4_u32m4(result_f32m4), 16,
                                                      vector_length);
    // NaN fixup: magnitude 0x7F → bf16 quiet NaN 0x7FC0
    vbool8_t is_nan_b8 = __riscv_vmseq_vx_u8m1_b8(nonsign_u8m1, 0x7F, vector_length);
    result_u16m2 = __riscv_vmerge_vxm_u16m2(result_u16m2, 0x7FC0, is_nan_b8, vector_length);
    // Restore sign: bit 7 → bf16 bit 15 (<<8)
    vuint16m2_t sign_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(sign_u8m1, vector_length), 8, vector_length);
    return __riscv_vor_vv_u16m2(result_u16m2, sign_u16m2, vector_length);
}

/**
 *  @brief Convert e5m2 (m1) to bf16 (m2) via a Giesen magic-multiply.
 *
 *  Magic-multiplies to f32 and truncates to the upper 16 bits, with an inf/NaN fixup.
 */
NUMKONG_INLINE vuint16m2_t nk_e5m2m1_to_bf16m2_rvv_(vuint8m1_t e5m2_u8m1, nk_size_t vector_length) {
    vuint8m1_t sign_u8m1 = __riscv_vand_vx_u8m1(e5m2_u8m1, 0x80, vector_length);
    vuint8m1_t nonsign_u8m1 = __riscv_vand_vx_u8m1(e5m2_u8m1, 0x7F, vector_length);
    vuint32m4_t nonsign_u32m4 = __riscv_vzext_vf4_u32m4(nonsign_u8m1, vector_length);
    vbool8_t is_nan_b8 = __riscv_vmsgtu_vx_u32m4_b8(nonsign_u32m4, 0x7C, vector_length);
    nonsign_u32m4 = __riscv_vmerge_vxm_u32m4(nonsign_u32m4, 0x7E, is_nan_b8, vector_length);
    vuint32m4_t shifted_u32m4 = __riscv_vsll_vx_u32m4(nonsign_u32m4, 21, vector_length);
    // Magic multiply: reinterpret as f32 × 2^112
    vfloat32m4_t magic_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(0x77800000, vector_length));
    vfloat32m4_t result_f32m4 = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(shifted_u32m4), magic_f32m4,
                                                       vector_length);
    // Inf/NaN fixup: masked OR writes 0x7F800000 only into inf/NaN lanes (nonsign > 123)
    vbool8_t is_infnan_b8 = __riscv_vmsgtu_vx_u32m4_b8(nonsign_u32m4, 123, vector_length);
    vuint32m4_t f32_u32m4 = __riscv_vor_vx_u32m4_mu(is_infnan_b8, __riscv_vreinterpret_v_f32m4_u32m4(result_f32m4),
                                                    __riscv_vreinterpret_v_f32m4_u32m4(result_f32m4), 0x7F800000,
                                                    vector_length);
    // Truncate f32 → bf16 (right shift 16, exact for all e5m2 values)
    vuint16m2_t result_u16m2 = __riscv_vnsrl_wx_u16m2(f32_u32m4, 16, vector_length);
    // Restore sign: bit 7 → bf16 bit 15 (<<8)
    vuint16m2_t sign_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(sign_u8m1, vector_length), 8, vector_length);
    return __riscv_vor_vv_u16m2(result_u16m2, sign_u16m2, vector_length);
}

/**
 *  @brief Convert e2m3 (m1) to bf16 (m2) via a Giesen magic-multiply.
 *
 *  Magic-multiplies to f32 and truncates to the upper 16 bits. No inf/NaN in E2M3FN.
 */
NUMKONG_INLINE vuint16m2_t nk_e2m3m1_to_bf16m2_rvv_(vuint8m1_t e2m3_u8m1, nk_size_t vector_length) {
    vuint8m1_t sign_u8m1 = __riscv_vand_vx_u8m1(e2m3_u8m1, 0x20, vector_length);
    vuint8m1_t nonsign_u8m1 = __riscv_vand_vx_u8m1(e2m3_u8m1, 0x1F, vector_length);
    vuint32m4_t nonsign_u32m4 = __riscv_vzext_vf4_u32m4(nonsign_u8m1, vector_length);
    vuint32m4_t shifted_u32m4 = __riscv_vsll_vx_u32m4(nonsign_u32m4, 20, vector_length);
    // Magic multiply: reinterpret as f32 × 2^126
    vfloat32m4_t magic_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(0x7E800000, vector_length));
    vfloat32m4_t result_f32m4 = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(shifted_u32m4), magic_f32m4,
                                                       vector_length);
    // Truncate f32 → bf16 (right shift 16, exact for all e2m3 values)
    vuint16m2_t result_u16m2 = __riscv_vnsrl_wx_u16m2(__riscv_vreinterpret_v_f32m4_u32m4(result_f32m4), 16,
                                                      vector_length);
    // Restore sign: bit 5 → bf16 bit 15 (<<10)
    vuint16m2_t sign_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(sign_u8m1, vector_length), 10,
                                                   vector_length);
    return __riscv_vor_vv_u16m2(result_u16m2, sign_u16m2, vector_length);
}

/**
 *  @brief Convert e3m2 (m1) to bf16 (m2) via a Giesen magic-multiply.
 *
 *  Magic-multiplies to f32 and truncates to the upper 16 bits. No inf/NaN in E3M2FN.
 */
NUMKONG_INLINE vuint16m2_t nk_e3m2m1_to_bf16m2_rvv_(vuint8m1_t e3m2_u8m1, nk_size_t vector_length) {
    vuint8m1_t sign_u8m1 = __riscv_vand_vx_u8m1(e3m2_u8m1, 0x20, vector_length);
    vuint8m1_t nonsign_u8m1 = __riscv_vand_vx_u8m1(e3m2_u8m1, 0x1F, vector_length);
    vuint32m4_t nonsign_u32m4 = __riscv_vzext_vf4_u32m4(nonsign_u8m1, vector_length);
    vuint32m4_t shifted_u32m4 = __riscv_vsll_vx_u32m4(nonsign_u32m4, 21, vector_length);
    // Magic multiply: reinterpret as f32 × 2^124
    vfloat32m4_t magic_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(0x7D800000, vector_length));
    vfloat32m4_t result_f32m4 = __riscv_vfmul_vv_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(shifted_u32m4), magic_f32m4,
                                                       vector_length);
    // Truncate f32 → bf16 (right shift 16, exact for all e3m2 values)
    vuint16m2_t result_u16m2 = __riscv_vnsrl_wx_u16m2(__riscv_vreinterpret_v_f32m4_u32m4(result_f32m4), 16,
                                                      vector_length);
    // Restore sign: bit 5 → bf16 bit 15 (<<10)
    vuint16m2_t sign_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(sign_u8m1, vector_length), 10,
                                                   vector_length);
    return __riscv_vor_vv_u16m2(result_u16m2, sign_u16m2, vector_length);
}

/** Convert e4m3 (m1) to f16 (m2) via a sign-symmetric magnitude LUT: bit 7 → f16 bit 15 (<<8). */
NUMKONG_INLINE vuint16m2_t nk_e4m3m1_to_f16m2_rvv_(vuint8m1_t e4m3_u8m1, nk_size_t vector_length) {
    static nk_u16_t const nk_e4m3_mag_to_f16_lut_[128] = {
        0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u, /* [  0..  7] */
        0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u, /* [  8.. 15] */
        0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u, /* [ 16.. 23] */
        0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u, /* [ 24.. 31] */
        0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u, /* [ 32.. 39] */
        0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u, /* [ 40.. 47] */
        0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u, /* [ 48.. 55] */
        0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u, /* [ 56.. 63] */
        0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, /* [ 64.. 71] */
        0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u, /* [ 72.. 79] */
        0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u, /* [ 80.. 87] */
        0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x4F80u, /* [ 88.. 95] */
        0x5000u, 0x5080u, 0x5100u, 0x5180u, 0x5200u, 0x5280u, 0x5300u, 0x5380u, /* [ 96..103] */
        0x5400u, 0x5480u, 0x5500u, 0x5580u, 0x5600u, 0x5680u, 0x5700u, 0x5780u, /* [104..111] */
        0x5800u, 0x5880u, 0x5900u, 0x5980u, 0x5A00u, 0x5A80u, 0x5B00u, 0x5B80u, /* [112..119] */
        0x5C00u, 0x5C80u, 0x5D00u, 0x5D80u, 0x5E00u, 0x5E80u, 0x5F00u, 0x7E00u  /* [120..127] */
    };
    vuint8m1_t sign_u8m1 = __riscv_vand_vx_u8m1(e4m3_u8m1, 0x80, vector_length);
    vuint8m1_t nonsign_u8m1 = __riscv_vand_vx_u8m1(e4m3_u8m1, 0x7F, vector_length);
    vuint16m2_t offsets_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(nonsign_u8m1, vector_length), 1,
                                                      vector_length);
    vuint16m2_t result_u16m2 = __riscv_vluxei16_v_u16m2(nk_e4m3_mag_to_f16_lut_, offsets_u16m2, vector_length);
    vuint16m2_t sign_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(sign_u8m1, vector_length), 8, vector_length);
    return __riscv_vor_vv_u16m2(result_u16m2, sign_u16m2, vector_length);
}

/** Convert e2m3 (m1) to f16 (m2) via a sign-symmetric magnitude LUT: bit 5 → f16 bit 15 (<<10). */
NUMKONG_INLINE vuint16m2_t nk_e2m3m1_to_f16m2_rvv_(vuint8m1_t e2m3_u8m1, nk_size_t vector_length) {
    static nk_u16_t const nk_e2m3_mag_to_f16_lut_[32] = {
        0x0000u, 0x3000u, 0x3400u, 0x3600u, 0x3800u, 0x3900u, 0x3A00u, 0x3B00u, /* [  0..  7] */
        0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u, /* [  8.. 15] */
        0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, /* [ 16.. 23] */
        0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u  /* [ 24.. 31] */
    };
    vuint8m1_t sign_u8m1 = __riscv_vand_vx_u8m1(e2m3_u8m1, 0x20, vector_length);
    vuint8m1_t nonsign_u8m1 = __riscv_vand_vx_u8m1(e2m3_u8m1, 0x1F, vector_length);
    vuint16m2_t offsets_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(nonsign_u8m1, vector_length), 1,
                                                      vector_length);
    vuint16m2_t result_u16m2 = __riscv_vluxei16_v_u16m2(nk_e2m3_mag_to_f16_lut_, offsets_u16m2, vector_length);
    vuint16m2_t sign_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(sign_u8m1, vector_length), 10,
                                                   vector_length);
    return __riscv_vor_vv_u16m2(result_u16m2, sign_u16m2, vector_length);
}

/** Convert e3m2 (m1) to f16 (m2) via a sign-symmetric magnitude LUT: bit 5 → f16 bit 15 (<<10). */
NUMKONG_INLINE vuint16m2_t nk_e3m2m1_to_f16m2_rvv_(vuint8m1_t e3m2_u8m1, nk_size_t vector_length) {
    static nk_u16_t const nk_e3m2_mag_to_f16_lut_[32] = {
        0x0000u, 0x2C00u, 0x3000u, 0x3200u, 0x3400u, 0x3500u, 0x3600u, 0x3700u, /* [  0..  7] */
        0x3800u, 0x3900u, 0x3A00u, 0x3B00u, 0x3C00u, 0x3D00u, 0x3E00u, 0x3F00u, /* [  8.. 15] */
        0x4000u, 0x4100u, 0x4200u, 0x4300u, 0x4400u, 0x4500u, 0x4600u, 0x4700u, /* [ 16.. 23] */
        0x4800u, 0x4900u, 0x4A00u, 0x4B00u, 0x4C00u, 0x4D00u, 0x4E00u, 0x4F00u  /* [ 24.. 31] */
    };
    vuint8m1_t sign_u8m1 = __riscv_vand_vx_u8m1(e3m2_u8m1, 0x20, vector_length);
    vuint8m1_t nonsign_u8m1 = __riscv_vand_vx_u8m1(e3m2_u8m1, 0x1F, vector_length);
    vuint16m2_t offsets_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(nonsign_u8m1, vector_length), 1,
                                                      vector_length);
    vuint16m2_t result_u16m2 = __riscv_vluxei16_v_u16m2(nk_e3m2_mag_to_f16_lut_, offsets_u16m2, vector_length);
    vuint16m2_t sign_u16m2 = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(sign_u8m1, vector_length), 10,
                                                   vector_length);
    return __riscv_vor_vv_u16m2(result_u16m2, sign_u16m2, vector_length);
}

/** Sign-extends 4-bit codes in the low bits of each byte to I8, as (x ^ 8) − 8. */
NUMKONG_INLINE vint8m1_t nk_i4m1_to_i8m1_rvv_(vuint8m1_t codes_u8m1, nk_size_t vector_length) {
    return __riscv_vsub_vx_i8m1(__riscv_vxor_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(codes_u8m1), 8, vector_length), 8,
                                vector_length);
}

/**
 *  @brief Pack i8 (m2) to i4 (m1) nibbles register-to-register.
 *
 *  Takes the even elements, bound for the low nibbles, and the odd ones, bound for the high
 *  nibbles. Values are clamped to [-8, 7] before packing.
 */
NUMKONG_INLINE vuint8m1_t nk_i8m2_to_i4m1_rvv_(vint8m1_t low_i8m1, vint8m1_t high_i8m1, nk_size_t vector_length) {
    low_i8m1 = __riscv_vmax_vx_i8m1(__riscv_vmin_vx_i8m1(low_i8m1, 7, vector_length), -8, vector_length);
    high_i8m1 = __riscv_vmax_vx_i8m1(__riscv_vmin_vx_i8m1(high_i8m1, 7, vector_length), -8, vector_length);
    vuint8m1_t low_u4m1 = __riscv_vand_vx_u8m1(__riscv_vreinterpret_v_i8m1_u8m1(low_i8m1), 0x0F, vector_length);
    vuint8m1_t high_u8m1 = __riscv_vreinterpret_v_i8m1_u8m1(high_i8m1);
    return __riscv_vor_vv_u8m1(__riscv_vsll_vx_u8m1(high_u8m1, 4, vector_length), low_u4m1, vector_length);
}

/**
 *  @brief Pack u8 (m2) to u4 (m1) nibbles register-to-register.
 *
 *  Takes the even elements, bound for the low nibbles, and the odd ones, bound for the high
 *  nibbles. Values are clamped to [0, 15] before packing.
 */
NUMKONG_INLINE vuint8m1_t nk_u8m2_to_u4m1_rvv_(vuint8m1_t low_u8m1, vuint8m1_t high_u8m1, nk_size_t vector_length) {
    low_u8m1 = __riscv_vminu_vx_u8m1(low_u8m1, 15, vector_length);
    high_u8m1 = __riscv_vminu_vx_u8m1(high_u8m1, 15, vector_length);
    return __riscv_vor_vv_u8m1(__riscv_vsll_vx_u8m1(high_u8m1, 4, vector_length), low_u8m1, vector_length);
}

/**
 *  @brief Convert f32 (m4) to e4m3 (m1) register-to-register.
 *
 *  E4M3FN format: S EEEE MMM, 1 sign bit, 4 exponent bits with bias 7, 3 mantissa bits. Handles
 *  normal, subnormal, overflow, and NaN. Uses RNE mantissa rounding. E4M3FN quirk: exp=15 with
 *  mant=7 is NaN (0x7F), so max finite is 0x7E (exp=15, mant=6).
 */
NUMKONG_INLINE vuint8m1_t nk_f32m4_to_e4m3m1_rvv_(vfloat32m4_t f32_f32m4, nk_size_t vector_length) {
    vuint32m4_t bits_u32m4 = __riscv_vreinterpret_v_f32m4_u32m4(f32_f32m4);
    vuint32m4_t sign_u32m4 = __riscv_vsrl_vx_u32m4(bits_u32m4, 31, vector_length);
    vuint32m4_t abs_u32m4 = __riscv_vand_vx_u32m4(bits_u32m4, 0x7FFFFFFF, vector_length);
    vuint32m4_t f32_exponent_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(bits_u32m4, 23, vector_length), 0xFF,
                                                           vector_length);

    // Round mantissa from 23 to 3 bits using RNE (round to nearest, ties to even)
    vuint32m4_t significand_u32m4 = __riscv_vor_vx_u32m4(__riscv_vand_vx_u32m4(bits_u32m4, 0x007FFFFF, vector_length),
                                                         0x00800000, vector_length);
    vuint32m4_t lsb_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(significand_u32m4, 20, vector_length), 1,
                                                  vector_length);
    vuint32m4_t rounding_bias_u32m4 = __riscv_vadd_vx_u32m4(lsb_u32m4, 0x0007FFFF, vector_length);
    vuint32m4_t rounded_sig_u32m4 = __riscv_vadd_vv_u32m4(significand_u32m4, rounding_bias_u32m4, vector_length);
    vuint32m4_t carry_u32m4 = __riscv_vsrl_vx_u32m4(rounded_sig_u32m4, 24, vector_length);
    vuint32m4_t f32_mantissa_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(rounded_sig_u32m4, 20, vector_length),
                                                           0x07, vector_length);
    // If carry, mantissa becomes 0 (rounded up to next power of 2)
    vbool8_t has_carry_b8 = __riscv_vmsne_vx_u32m4_b8(carry_u32m4, 0, vector_length);
    f32_mantissa_u32m4 = __riscv_vmerge_vxm_u32m4(f32_mantissa_u32m4, 0, has_carry_b8, vector_length);

    // e4m3_exp = f32_exp + carry - 120
    vint32m4_t e4m3_exponent_i32m4 = __riscv_vsub_vx_i32m4(
        __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vadd_vv_u32m4(f32_exponent_u32m4, carry_u32m4, vector_length)), 120,
        vector_length);

    // Detect subnormal (exp <= 0) and overflow (exp > 15)
    vbool8_t is_subnormal_b8 = __riscv_vmsle_vx_i32m4_b8(e4m3_exponent_i32m4, 0, vector_length);
    vbool8_t is_overflow_b8 = __riscv_vmsgt_vx_i32m4_b8(e4m3_exponent_i32m4, 15, vector_length);

    // Normal path: clamp exp to [1,15]
    vint32m4_t clamped_exponent_i32m4 = __riscv_vmax_vx_i32m4(e4m3_exponent_i32m4, 1, vector_length);
    clamped_exponent_i32m4 = __riscv_vmin_vx_i32m4(clamped_exponent_i32m4, 15, vector_length);
    // E4M3FN quirk: exp=15 with mant=7 is NaN, so cap mantissa to 6 when exp=15
    vbool8_t is_max_exponent_b8 = __riscv_vmseq_vx_i32m4_b8(clamped_exponent_i32m4, 15, vector_length);
    vuint32m4_t max_mantissa_u32m4 = __riscv_vmerge_vxm_u32m4(__riscv_vmv_v_x_u32m4(7, vector_length), 6,
                                                              is_max_exponent_b8, vector_length);
    vuint32m4_t normal_mantissa_u32m4 = __riscv_vminu_vv_u32m4(f32_mantissa_u32m4, max_mantissa_u32m4, vector_length);
    // On overflow, saturate to max finite (exp=15, mant=6 = 0x7E with sign)
    normal_mantissa_u32m4 = __riscv_vmerge_vxm_u32m4(normal_mantissa_u32m4, 0x06, is_overflow_b8, vector_length);
    vuint32m4_t normal_u32m4 = __riscv_vor_vv_u32m4(
        __riscv_vsll_vx_u32m4(sign_u32m4, 7, vector_length),
        __riscv_vor_vv_u32m4(
            __riscv_vsll_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(clamped_exponent_i32m4), 3, vector_length),
            normal_mantissa_u32m4, vector_length),
        vector_length);

    // Subnormal path: mantissa = round(|f32| * 512)
    vfloat32m4_t abs_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(abs_u32m4);
    vfloat32m4_t scaled_f32m4 = __riscv_vfmul_vf_f32m4(abs_f32m4, 512.0f, vector_length);
    vint32m4_t subnorm_mantissa_i32m4 = __riscv_vfcvt_x_f_v_i32m4_rm(scaled_f32m4, __RISCV_FRM_RNE, vector_length); // RNE rounding
    // If rounds to 8+, promote to first normal (exp=1, mant=0 = 0x08)
    vbool8_t promotes_b8 = __riscv_vmsgt_vx_i32m4_b8(subnorm_mantissa_i32m4, 7, vector_length);
    subnorm_mantissa_i32m4 = __riscv_vmin_vx_i32m4(subnorm_mantissa_i32m4, 7, vector_length);
    subnorm_mantissa_i32m4 = __riscv_vmax_vx_i32m4(subnorm_mantissa_i32m4, 0, vector_length);
    vuint32m4_t subnorm_u32m4 = __riscv_vor_vv_u32m4(__riscv_vsll_vx_u32m4(sign_u32m4, 7, vector_length),
                                                     __riscv_vreinterpret_v_i32m4_u32m4(subnorm_mantissa_i32m4),
                                                     vector_length);
    vuint32m4_t first_normal_u32m4 = __riscv_vor_vx_u32m4(__riscv_vsll_vx_u32m4(sign_u32m4, 7, vector_length), 0x08,
                                                          vector_length);
    subnorm_u32m4 = __riscv_vmerge_vvm_u32m4(subnorm_u32m4, first_normal_u32m4, promotes_b8, vector_length);

    // Select: subnormal when exp <= 0, else normal
    vuint32m4_t result_u32m4 = __riscv_vmerge_vvm_u32m4(normal_u32m4, subnorm_u32m4, is_subnormal_b8, vector_length);

    // Handle NaN: f32 NaN (abs_bits > 0x7F800000) → e4m3 NaN (sign | 0x7F)
    vbool8_t is_nan_b8 = __riscv_vmsgtu_vx_u32m4_b8(abs_u32m4, 0x7F800000, vector_length);
    vuint32m4_t nan_u32m4 = __riscv_vor_vx_u32m4(__riscv_vsll_vx_u32m4(sign_u32m4, 7, vector_length), 0x7F,
                                                 vector_length);
    result_u32m4 = __riscv_vmerge_vvm_u32m4(result_u32m4, nan_u32m4, is_nan_b8, vector_length);

    // Narrow u32m4 → u16m2 → u8m1
    vuint16m2_t result_u16m2 = __riscv_vncvt_x_x_w_u16m2(result_u32m4, vector_length);
    return __riscv_vncvt_x_x_w_u8m1(result_u16m2, vector_length);
}

/**
 *  @brief Convert f32 (m4) to e5m2 (m1) register-to-register.
 *
 *  E5M2 format: S EEEEE MM, 1 sign bit, 5 exponent bits with bias 15, 2 mantissa bits. Handles
 *  normal, subnormal, overflow to infinity, and NaN. Uses RNE mantissa rounding.
 */
NUMKONG_INLINE vuint8m1_t nk_f32m4_to_e5m2m1_rvv_(vfloat32m4_t f32_f32m4, nk_size_t vector_length) {
    vuint32m4_t bits_u32m4 = __riscv_vreinterpret_v_f32m4_u32m4(f32_f32m4);
    vuint32m4_t sign_u32m4 = __riscv_vsrl_vx_u32m4(bits_u32m4, 31, vector_length);
    vuint32m4_t abs_u32m4 = __riscv_vand_vx_u32m4(bits_u32m4, 0x7FFFFFFF, vector_length);
    vuint32m4_t f32_exponent_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(bits_u32m4, 23, vector_length), 0xFF,
                                                           vector_length);

    // Round mantissa from 23 to 2 bits using RNE
    vuint32m4_t significand_u32m4 = __riscv_vor_vx_u32m4(__riscv_vand_vx_u32m4(bits_u32m4, 0x007FFFFF, vector_length),
                                                         0x00800000, vector_length);
    vuint32m4_t lsb_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(significand_u32m4, 21, vector_length), 1,
                                                  vector_length);
    vuint32m4_t rounding_bias_u32m4 = __riscv_vadd_vx_u32m4(lsb_u32m4, 0x000FFFFF, vector_length);
    vuint32m4_t rounded_sig_u32m4 = __riscv_vadd_vv_u32m4(significand_u32m4, rounding_bias_u32m4, vector_length);
    vuint32m4_t carry_u32m4 = __riscv_vsrl_vx_u32m4(rounded_sig_u32m4, 24, vector_length);
    vuint32m4_t f32_mantissa_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(rounded_sig_u32m4, 21, vector_length),
                                                           0x03, vector_length);
    vbool8_t has_carry_b8 = __riscv_vmsne_vx_u32m4_b8(carry_u32m4, 0, vector_length);
    f32_mantissa_u32m4 = __riscv_vmerge_vxm_u32m4(f32_mantissa_u32m4, 0, has_carry_b8, vector_length);

    // e5m2_exp = f32_exp + carry - 112
    vint32m4_t e5m2_exponent_i32m4 = __riscv_vsub_vx_i32m4(
        __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vadd_vv_u32m4(f32_exponent_u32m4, carry_u32m4, vector_length)), 112,
        vector_length);

    // Detect subnormal (exp <= 0) and overflow (exp ≥ 31, where only infinity and NaN live)
    vbool8_t is_subnormal_b8 = __riscv_vmsle_vx_i32m4_b8(e5m2_exponent_i32m4, 0, vector_length);
    vbool8_t is_overflow_b8 = __riscv_vmsgt_vx_i32m4_b8(e5m2_exponent_i32m4, 30, vector_length);

    // Normal path: clamp exp to [1,31], on overflow return infinity (exp=31, mant=0)
    vint32m4_t clamped_exponent_i32m4 = __riscv_vmax_vx_i32m4(e5m2_exponent_i32m4, 1, vector_length);
    clamped_exponent_i32m4 = __riscv_vmin_vx_i32m4(clamped_exponent_i32m4, 31, vector_length);
    vuint32m4_t normal_mantissa_u32m4 = __riscv_vmerge_vxm_u32m4(f32_mantissa_u32m4, 0, is_overflow_b8, vector_length);
    vuint32m4_t normal_u32m4 = __riscv_vor_vv_u32m4(
        __riscv_vsll_vx_u32m4(sign_u32m4, 7, vector_length),
        __riscv_vor_vv_u32m4(
            __riscv_vsll_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(clamped_exponent_i32m4), 2, vector_length),
            normal_mantissa_u32m4, vector_length),
        vector_length);

    // Subnormal path: mantissa = round(|f32| * 65536)
    vfloat32m4_t abs_f32m4 = __riscv_vreinterpret_v_u32m4_f32m4(abs_u32m4);
    vfloat32m4_t scaled_f32m4 = __riscv_vfmul_vf_f32m4(abs_f32m4, 65536.0f, vector_length);
    vint32m4_t subnorm_mantissa_i32m4 = __riscv_vfcvt_x_f_v_i32m4_rm(scaled_f32m4, __RISCV_FRM_RNE, vector_length);
    vbool8_t promotes_b8 = __riscv_vmsgt_vx_i32m4_b8(subnorm_mantissa_i32m4, 3, vector_length);
    subnorm_mantissa_i32m4 = __riscv_vmin_vx_i32m4(subnorm_mantissa_i32m4, 3, vector_length);
    subnorm_mantissa_i32m4 = __riscv_vmax_vx_i32m4(subnorm_mantissa_i32m4, 0, vector_length);
    vuint32m4_t subnorm_u32m4 = __riscv_vor_vv_u32m4(__riscv_vsll_vx_u32m4(sign_u32m4, 7, vector_length),
                                                     __riscv_vreinterpret_v_i32m4_u32m4(subnorm_mantissa_i32m4),
                                                     vector_length);
    vuint32m4_t first_normal_u32m4 = __riscv_vor_vx_u32m4(__riscv_vsll_vx_u32m4(sign_u32m4, 7, vector_length), 0x04,
                                                          vector_length);
    subnorm_u32m4 = __riscv_vmerge_vvm_u32m4(subnorm_u32m4, first_normal_u32m4, promotes_b8, vector_length);

    // Select: subnormal when exp <= 0, else normal
    vuint32m4_t result_u32m4 = __riscv_vmerge_vvm_u32m4(normal_u32m4, subnorm_u32m4, is_subnormal_b8, vector_length);

    // Handle NaN: f32 NaN (abs_bits > 0x7F800000) → e5m2 NaN (sign | 0x7D)
    vbool8_t is_nan_b8 = __riscv_vmsgtu_vx_u32m4_b8(abs_u32m4, 0x7F800000, vector_length);
    vuint32m4_t nan_u32m4 = __riscv_vor_vx_u32m4(__riscv_vsll_vx_u32m4(sign_u32m4, 7, vector_length), 0x7D,
                                                 vector_length);
    result_u32m4 = __riscv_vmerge_vvm_u32m4(result_u32m4, nan_u32m4, is_nan_b8, vector_length);

    // Narrow u32m4 → u16m2 → u8m1
    vuint16m2_t result_u16m2 = __riscv_vncvt_x_x_w_u16m2(result_u32m4, vector_length);
    return __riscv_vncvt_x_x_w_u8m1(result_u16m2, vector_length);
}

/**
 *  @brief Convert f32 (m4) to e2m3 (m1) register-to-register.
 *
 *  E2M3FN format: S EE MMM, 1 sign bit, 2 exponent bits with bias 1, 3 mantissa bits, no infinity
 *  or NaN. Uses RNE mantissa rounding and saturates at 7.5, infinities and NaN included, keeping
 *  the sign as serial does.
 */
NUMKONG_INLINE vuint8m1_t nk_f32m4_to_e2m3m1_rvv_(vfloat32m4_t f32_f32m4, nk_size_t vector_length) {
    vuint32m4_t bits_u32m4 = __riscv_vreinterpret_v_f32m4_u32m4(f32_f32m4);
    vuint32m4_t sign_u32m4 = __riscv_vsll_vx_u32m4(__riscv_vsrl_vx_u32m4(bits_u32m4, 31, vector_length), 5,
                                                   vector_length);
    vuint32m4_t f32_exponent_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(bits_u32m4, 23, vector_length), 0xFF,
                                                           vector_length);

    // Round mantissa from 23 to 3 bits using RNE, a carry leaving the 3 kept bits zero
    vuint32m4_t significand_u32m4 = __riscv_vor_vx_u32m4(__riscv_vand_vx_u32m4(bits_u32m4, 0x007FFFFF, vector_length),
                                                         0x00800000, vector_length);
    vuint32m4_t lsb_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(significand_u32m4, 20, vector_length), 1,
                                                  vector_length);
    vuint32m4_t rounded_sig_u32m4 = __riscv_vadd_vv_u32m4(
        significand_u32m4, __riscv_vadd_vx_u32m4(lsb_u32m4, 0x0007FFFF, vector_length), vector_length);
    vuint32m4_t carry_u32m4 = __riscv_vsrl_vx_u32m4(rounded_sig_u32m4, 24, vector_length);
    vuint32m4_t mantissa_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(rounded_sig_u32m4, 20, vector_length),
                                                       0x07, vector_length);

    // e2m3_exp = f32_exp + carry - 126, subnormal at or below 0, past 7.5 above 3
    vint32m4_t e2m3_exponent_i32m4 = __riscv_vsub_vx_i32m4(
        __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vadd_vv_u32m4(f32_exponent_u32m4, carry_u32m4, vector_length)), 126,
        vector_length);
    vbool8_t is_subnormal_b8 = __riscv_vmsle_vx_i32m4_b8(e2m3_exponent_i32m4, 0, vector_length);
    vbool8_t is_overflow_b8 = __riscv_vmsgt_vx_i32m4_b8(e2m3_exponent_i32m4, 3, vector_length);
    vuint32m4_t normal_u32m4 = __riscv_vor_vv_u32m4(
        __riscv_vsll_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(e2m3_exponent_i32m4), 3, vector_length),
        mantissa_u32m4, vector_length);
    normal_u32m4 = __riscv_vmerge_vxm_u32m4(normal_u32m4, 0x1F, is_overflow_b8, vector_length);

    // Subnormal path: mantissa = round(|f32| * 8), a round up to 8 being the first normal
    vfloat32m4_t abs_f32m4 = __riscv_vfabs_v_f32m4(f32_f32m4, vector_length);
    vint32m4_t subnorm_i32m4 = __riscv_vfcvt_x_f_v_i32m4_rm(__riscv_vfmul_vf_f32m4(abs_f32m4, 8.0f, vector_length),
                                                            __RISCV_FRM_RNE, vector_length);
    vuint32m4_t result_u32m4 = __riscv_vmerge_vvm_u32m4(normal_u32m4, __riscv_vreinterpret_v_i32m4_u32m4(subnorm_i32m4),
                                                        is_subnormal_b8, vector_length);
    result_u32m4 = __riscv_vor_vv_u32m4(result_u32m4, sign_u32m4, vector_length);

    // Narrow u32m4 → u16m2 → u8m1
    vuint16m2_t result_u16m2 = __riscv_vncvt_x_x_w_u16m2(result_u32m4, vector_length);
    return __riscv_vncvt_x_x_w_u8m1(result_u16m2, vector_length);
}

/**
 *  @brief Convert f32 (m4) to e3m2 (m1) register-to-register.
 *
 *  E3M2FN format: S EEE MM, 1 sign bit, 3 exponent bits with bias 3, 2 mantissa bits, no infinity
 *  or NaN. Uses RNE mantissa rounding and saturates at 28, infinities and NaN included, keeping
 *  the sign as serial does.
 */
NUMKONG_INLINE vuint8m1_t nk_f32m4_to_e3m2m1_rvv_(vfloat32m4_t f32_f32m4, nk_size_t vector_length) {
    vuint32m4_t bits_u32m4 = __riscv_vreinterpret_v_f32m4_u32m4(f32_f32m4);
    vuint32m4_t sign_u32m4 = __riscv_vsll_vx_u32m4(__riscv_vsrl_vx_u32m4(bits_u32m4, 31, vector_length), 5,
                                                   vector_length);
    vuint32m4_t f32_exponent_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(bits_u32m4, 23, vector_length), 0xFF,
                                                           vector_length);

    // Round mantissa from 23 to 2 bits using RNE, a carry leaving the 2 kept bits zero
    vuint32m4_t significand_u32m4 = __riscv_vor_vx_u32m4(__riscv_vand_vx_u32m4(bits_u32m4, 0x007FFFFF, vector_length),
                                                         0x00800000, vector_length);
    vuint32m4_t lsb_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(significand_u32m4, 21, vector_length), 1,
                                                  vector_length);
    vuint32m4_t rounded_sig_u32m4 = __riscv_vadd_vv_u32m4(
        significand_u32m4, __riscv_vadd_vx_u32m4(lsb_u32m4, 0x000FFFFF, vector_length), vector_length);
    vuint32m4_t carry_u32m4 = __riscv_vsrl_vx_u32m4(rounded_sig_u32m4, 24, vector_length);
    vuint32m4_t mantissa_u32m4 = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(rounded_sig_u32m4, 21, vector_length),
                                                       0x03, vector_length);

    // e3m2_exp = f32_exp + carry - 124, subnormal at or below 0, past 28 above 7
    vint32m4_t e3m2_exponent_i32m4 = __riscv_vsub_vx_i32m4(
        __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vadd_vv_u32m4(f32_exponent_u32m4, carry_u32m4, vector_length)), 124,
        vector_length);
    vbool8_t is_subnormal_b8 = __riscv_vmsle_vx_i32m4_b8(e3m2_exponent_i32m4, 0, vector_length);
    vbool8_t is_overflow_b8 = __riscv_vmsgt_vx_i32m4_b8(e3m2_exponent_i32m4, 7, vector_length);
    vuint32m4_t normal_u32m4 = __riscv_vor_vv_u32m4(
        __riscv_vsll_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(e3m2_exponent_i32m4), 2, vector_length),
        mantissa_u32m4, vector_length);
    normal_u32m4 = __riscv_vmerge_vxm_u32m4(normal_u32m4, 0x1F, is_overflow_b8, vector_length);

    // Subnormal path: mantissa = round(|f32| * 16), a round up to 4 being the first normal
    vfloat32m4_t abs_f32m4 = __riscv_vfabs_v_f32m4(f32_f32m4, vector_length);
    vint32m4_t subnorm_i32m4 = __riscv_vfcvt_x_f_v_i32m4_rm(__riscv_vfmul_vf_f32m4(abs_f32m4, 16.0f, vector_length),
                                                            __RISCV_FRM_RNE, vector_length);
    vuint32m4_t result_u32m4 = __riscv_vmerge_vvm_u32m4(normal_u32m4, __riscv_vreinterpret_v_i32m4_u32m4(subnorm_i32m4),
                                                        is_subnormal_b8, vector_length);
    result_u32m4 = __riscv_vor_vv_u32m4(result_u32m4, sign_u32m4, vector_length);

    // Narrow u32m4 → u16m2 → u8m1
    vuint16m2_t result_u16m2 = __riscv_vncvt_x_x_w_u16m2(result_u32m4, vector_length);
    return __riscv_vncvt_x_x_w_u8m1(result_u16m2, vector_length);
}

/**
 *  @brief Convert f32 (m4) to i8 (m1) register-to-register.
 *
 *  Rounds to nearest even and saturates to [-128, 127], NaN to 0, as serial does.
 */
NUMKONG_INLINE vint8m1_t nk_f32m4_to_i8m1_rvv_(vfloat32m4_t f32_f32m4, nk_size_t vector_length) {
    vbool8_t is_nan_b8 = __riscv_vmfne_vv_f32m4_b8(f32_f32m4, f32_f32m4, vector_length);
    vfloat32m4_t clamped_f32m4 = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(f32_f32m4, -128.0f, vector_length),
                                                        127.0f, vector_length);
    vint32m4_t result_i32m4 = __riscv_vfcvt_x_f_v_i32m4_rm(clamped_f32m4, __RISCV_FRM_RNE, vector_length);
    result_i32m4 = __riscv_vmerge_vxm_i32m4(result_i32m4, 0, is_nan_b8, vector_length);
    return __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(result_i32m4, vector_length), vector_length);
}

/** Converts E2M1 codes in the low nibble of each byte to F32 by gathering their doubled values from
 *  a table, then restores the sign the table drops from negative zero. */
NUMKONG_INLINE vfloat32m4_t nk_e2m1m1_to_f32m4_rvv_(vuint8m1_t e2m1_u8m1, nk_size_t vector_length) {
    static nk_i8_t const doubled_lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vint8m1_t const doubled_i8m1 = __riscv_vrgather_vv_i8m1(__riscv_vle8_v_i8m1(doubled_lut, 16), e2m1_u8m1,
                                                            vector_length);
    vfloat32m4_t const values_f32m4 = __riscv_vfmul_vf_f32m4(
        __riscv_vfcvt_f_x_v_f32m4(__riscv_vsext_vf4_i32m4(doubled_i8m1, vector_length), vector_length), 0.5f,
        vector_length);
    vbool8_t const negative_b8 = __riscv_vmsgtu_vx_u8m1_b8(e2m1_u8m1, 7, vector_length);
    return __riscv_vfsgnj_vf_f32m4_mu(negative_b8, values_f32m4, values_f32m4, -1.0f, vector_length);
}

/** Converts F32 to E2M1 codes in the low nibble of each byte, rounding to nearest even, saturating
 *  at ±6, NaN to ±6 with its sign. */
NUMKONG_INLINE vuint8m1_t nk_f32m4_to_e2m1m1_rvv_(vfloat32m4_t f32_f32m4, nk_size_t vector_length) {
    vfloat32m4_t const magnitude_f32m4 = __riscv_vfabs_v_f32m4(f32_f32m4, vector_length);
    vuint8m1_t codes_u8m1 = __riscv_vmv_v_x_u8m1(0, vector_length);
    // Midpoints at 0.25, 1.25, 2.5 and 5 round down to an even code, at 0.75, 1.75 and 3.5 up
    codes_u8m1 = __riscv_vadd_vx_u8m1_mu(__riscv_vmfgt_vf_f32m4_b8(magnitude_f32m4, 0.25f, vector_length), codes_u8m1,
                                         codes_u8m1, 1, vector_length);
    codes_u8m1 = __riscv_vadd_vx_u8m1_mu(__riscv_vmfge_vf_f32m4_b8(magnitude_f32m4, 0.75f, vector_length), codes_u8m1,
                                         codes_u8m1, 1, vector_length);
    codes_u8m1 = __riscv_vadd_vx_u8m1_mu(__riscv_vmfgt_vf_f32m4_b8(magnitude_f32m4, 1.25f, vector_length), codes_u8m1,
                                         codes_u8m1, 1, vector_length);
    codes_u8m1 = __riscv_vadd_vx_u8m1_mu(__riscv_vmfge_vf_f32m4_b8(magnitude_f32m4, 1.75f, vector_length), codes_u8m1,
                                         codes_u8m1, 1, vector_length);
    codes_u8m1 = __riscv_vadd_vx_u8m1_mu(__riscv_vmfgt_vf_f32m4_b8(magnitude_f32m4, 2.5f, vector_length), codes_u8m1,
                                         codes_u8m1, 1, vector_length);
    codes_u8m1 = __riscv_vadd_vx_u8m1_mu(__riscv_vmfge_vf_f32m4_b8(magnitude_f32m4, 3.5f, vector_length), codes_u8m1,
                                         codes_u8m1, 1, vector_length);
    codes_u8m1 = __riscv_vadd_vx_u8m1_mu(__riscv_vmfgt_vf_f32m4_b8(magnitude_f32m4, 5.0f, vector_length), codes_u8m1,
                                         codes_u8m1, 1, vector_length);
    codes_u8m1 = __riscv_vmerge_vxm_u8m1(codes_u8m1, 7, __riscv_vmfne_vv_f32m4_b8(f32_f32m4, f32_f32m4, vector_length),
                                         vector_length);
    vbool8_t const negative_b8 = __riscv_vmsgtu_vx_u32m4_b8(__riscv_vreinterpret_v_f32m4_u32m4(f32_f32m4), 0x7FFFFFFF,
                                                            vector_length);
    return __riscv_vor_vx_u8m1_mu(negative_b8, codes_u8m1, codes_u8m1, 0x08, vector_length);
}

#pragma endregion Register to Register Helpers

#pragma region Unified Cast Dispatcher

/** The largest magnitude among @p block_count values, a NaN if any is one. */
NUMKONG_INLINE nk_f32_t nk_block_amax_f32_rvv_(nk_f32_t const *block, nk_size_t block_count) {
    // Magnitude bits order as their values, with every NaN above infinity
    vuint32m1_t amax_u32m1 = __riscv_vmv_v_x_u32m1(0, 1);
    for (nk_size_t vector_length; block_count > 0; block_count -= vector_length, block += vector_length) {
        vector_length = __riscv_vsetvl_e32m8(block_count);
        vuint32m8_t bits_u32m8 = __riscv_vle32_v_u32m8((nk_u32_t const *)block, vector_length);
        amax_u32m1 = __riscv_vredmaxu_vs_u32m8_u32m1(__riscv_vand_vx_u32m8(bits_u32m8, 0x7FFFFFFF, vector_length),
                                                     amax_u32m1, vector_length);
    }
    nk_fui32_t amax;
    amax.u = __riscv_vmv_x_s_u32m1_u32(amax_u32m1);
    return amax.f;
}

/** Picks the UE8M0 @p scale of one MX block of @p count values from their amax and @p element_max,
 *  and returns the reciprocal of that scale, zero for a zero or NaN scale. */
NUMKONG_INLINE nk_f32_t nk_f32_block_to_ue8m0_rvv_(nk_f32_t const *values, nk_size_t count, nk_f32_t element_max,
                                                   nk_u8_t *scale) {
    nk_f32_t effective_scale;
    *scale = nk_f32_block_amax_to_ue8m0_serial_(nk_block_amax_f32_rvv_(values, count), element_max);
    nk_ue8m0_to_f32_serial_(scale, &effective_scale);
    return effective_scale > 0 ? 1.0f / effective_scale : 0.0f;
}

/** Multiplies @p values_f32m4 by @p multiplier and clamps finite lanes to @p limit in magnitude,
 *  while NaN and infinities stay. */
NUMKONG_INLINE vfloat32m4_t nk_f32m4_saturate_rvv_(vfloat32m4_t values_f32m4, nk_f32_t multiplier, nk_f32_t limit,
                                                   nk_size_t vector_length) {
    vfloat32m4_t const scaled_f32m4 = __riscv_vfmul_vf_f32m4(values_f32m4, multiplier, vector_length);
    vuint32m4_t const magnitude_u32m4 = __riscv_vand_vx_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(scaled_f32m4),
                                                              0x7FFFFFFF, vector_length);
    vbool8_t const finite_b8 = __riscv_vmsltu_vx_u32m4_b8(magnitude_u32m4, 0x7F800000, vector_length);
    vfloat32m4_t const lowered_f32m4 = __riscv_vfmin_vf_f32m4_mu(finite_b8, scaled_f32m4, scaled_f32m4, limit,
                                                                 vector_length);
    return __riscv_vfmax_vf_f32m4_mu(finite_b8, lowered_f32m4, lowered_f32m4, -limit, vector_length);
}

/** Decodes @p count E2M1 values, a whole number of @p pairs, into @p values times @p multiplier. */
NUMKONG_INLINE void nk_e2m1x2_to_f32_scaled_rvv_(nk_e2m1x2_t const *pairs, nk_size_t count, nk_f32_t multiplier,
                                                 nk_f32_t *values) {
    nk_u8_t const *bytes = (nk_u8_t const *)pairs;
    for (nk_size_t vector_length, remaining = count / 2; remaining > 0;
         remaining -= vector_length, bytes += vector_length, values += 2 * vector_length) {
        vector_length = __riscv_vsetvl_e8m1(remaining);
        vuint8m1_t const bytes_u8m1 = __riscv_vle8_v_u8m1(bytes, vector_length);
        vfloat32m4_t const low_f32m4 = nk_e2m1m1_to_f32m4_rvv_(__riscv_vand_vx_u8m1(bytes_u8m1, 0x0F, vector_length),
                                                               vector_length);
        vfloat32m4_t const high_f32m4 = nk_e2m1m1_to_f32m4_rvv_(__riscv_vsrl_vx_u8m1(bytes_u8m1, 4, vector_length),
                                                                vector_length);
        __riscv_vsse32_v_f32m4(values, 8, __riscv_vfmul_vf_f32m4(low_f32m4, multiplier, vector_length), vector_length);
        __riscv_vsse32_v_f32m4(values + 1, 8, __riscv_vfmul_vf_f32m4(high_f32m4, multiplier, vector_length),
                               vector_length);
    }
}

/** Encodes @p count @p values, a whole number of pairs, times @p multiplier as E2M1 @p pairs. */
NUMKONG_INLINE void nk_f32_to_e2m1x2_scaled_rvv_(nk_f32_t const *values, nk_size_t count, nk_f32_t multiplier,
                                                 nk_e2m1x2_t *pairs) {
    nk_u8_t *bytes = (nk_u8_t *)pairs;
    for (nk_size_t vector_length, remaining = count / 2; remaining > 0;
         remaining -= vector_length, bytes += vector_length, values += 2 * vector_length) {
        vector_length = __riscv_vsetvl_e32m4(remaining);
        vfloat32m4_t const low_f32m4 = __riscv_vfmul_vf_f32m4(__riscv_vlse32_v_f32m4(values, 8, vector_length),
                                                              multiplier, vector_length);
        vfloat32m4_t const high_f32m4 = __riscv_vfmul_vf_f32m4(__riscv_vlse32_v_f32m4(values + 1, 8, vector_length),
                                                               multiplier, vector_length);
        vuint8m1_t const high_u8m1 = __riscv_vsll_vx_u8m1(nk_f32m4_to_e2m1m1_rvv_(high_f32m4, vector_length), 4,
                                                          vector_length);
        __riscv_vse8_v_u8m1(
            bytes, __riscv_vor_vv_u8m1(nk_f32m4_to_e2m1m1_rvv_(low_f32m4, vector_length), high_u8m1, vector_length),
            vector_length);
    }
}

NUMKONG_INLINE void nk_nvfp4_codes_to_f32_rvv_(void const *codes, nk_u8_t const *scales, nk_f32_t tensor_scale,
                                               nk_size_t start, nk_size_t valid, nk_f32_t *values) {
    nk_e2m1x2_t const *pairs = (nk_e2m1x2_t const *)codes + start / 2;
    scales += start / 16;
    for (nk_size_t block = 0; block < valid; block += 16) {
        nk_f32_t multiplier;
        nk_ue4m3_to_f32_serial_(scales + block / 16, &multiplier);
        nk_e2m1x2_to_f32_scaled_rvv_(pairs + block / 2, valid - block < 16 ? valid - block : 16,
                                     multiplier * tensor_scale, values + block);
    }
}

NUMKONG_INLINE void nk_f32_to_nvfp4_codes_rvv_(nk_f32_t const *values, nk_size_t start, nk_size_t valid, void *codes,
                                               nk_u8_t *scales, nk_f32_t tensor_scale) {
    nk_e2m1x2_t *pairs = (nk_e2m1x2_t *)codes + start / 2;
    scales += start / 16;
    for (nk_size_t block = 0; block < valid; block += 16) {
        nk_size_t const block_count = valid - block < 16 ? valid - block : 16;
        nk_f32_t const target = nk_block_amax_f32_rvv_(values + block, block_count) / 6.0f /
                                (tensor_scale != 0.0f ? tensor_scale : 1.0f);
        nk_f32_t effective_scale;
        nk_f32_to_ue4m3_serial_(&target, scales + block / 16);
        nk_ue4m3_to_f32_serial_(scales + block / 16, &effective_scale);
        effective_scale *= tensor_scale;
        nk_f32_to_e2m1x2_scaled_rvv_(values + block, block_count, effective_scale > 0 ? 1.0f / effective_scale : 0.0f,
                                     pairs + block / 2);
    }
}

NUMKONG_INLINE void nk_mxfp4_codes_to_f32_rvv_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                               nk_size_t valid, nk_f32_t *values) {
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    nk_e2m1x2_to_f32_scaled_rvv_((nk_e2m1x2_t const *)codes + start / 2, valid, multiplier, values);
}

NUMKONG_INLINE void nk_f32_to_mxfp4_codes_rvv_(nk_f32_t const *values, nk_size_t start, nk_size_t valid, void *codes,
                                               nk_u8_t *scales) {
    nk_f32_to_e2m1x2_scaled_rvv_(values, valid, nk_f32_block_to_ue8m0_rvv_(values, valid, 6.0f, scales + start / 32),
                                 (nk_e2m1x2_t *)codes + start / 2);
}

NUMKONG_INLINE void nk_mxfp6e2m3_codes_to_f32_rvv_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                   nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, elements += vector_length, values += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(valid);
        vfloat32m4_t values_f32m4 = nk_e2m3m1_to_f32m4_rvv_(__riscv_vle8_v_u8m1(elements, vector_length),
                                                            vector_length);
        __riscv_vse32_v_f32m4(values, __riscv_vfmul_vf_f32m4(values_f32m4, multiplier, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_f32_to_mxfp6e2m3_codes_rvv_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                   void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_rvv_(values, valid, 7.5f, scales + start / 32);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, values += vector_length, elements += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(valid);
        vfloat32m4_t saturated_f32m4 = nk_f32m4_saturate_rvv_(__riscv_vle32_v_f32m4(values, vector_length), multiplier,
                                                              7.5f, vector_length);
        __riscv_vse8_v_u8m1(elements, nk_f32m4_to_e2m3m1_rvv_(saturated_f32m4, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_mxfp6e3m2_codes_to_f32_rvv_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                   nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, elements += vector_length, values += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(valid);
        vfloat32m4_t values_f32m4 = nk_e3m2m1_to_f32m4_rvv_(__riscv_vle8_v_u8m1(elements, vector_length),
                                                            vector_length);
        __riscv_vse32_v_f32m4(values, __riscv_vfmul_vf_f32m4(values_f32m4, multiplier, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_f32_to_mxfp6e3m2_codes_rvv_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                   void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_rvv_(values, valid, 28.0f, scales + start / 32);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, values += vector_length, elements += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(valid);
        vfloat32m4_t saturated_f32m4 = nk_f32m4_saturate_rvv_(__riscv_vle32_v_f32m4(values, vector_length), multiplier,
                                                              28.0f, vector_length);
        __riscv_vse8_v_u8m1(elements, nk_f32m4_to_e3m2m1_rvv_(saturated_f32m4, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_mxfp8e4m3_codes_to_f32_rvv_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                   nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, elements += vector_length, values += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(valid);
        vfloat32m4_t values_f32m4 = nk_e4m3m1_to_f32m4_rvv_(__riscv_vle8_v_u8m1(elements, vector_length),
                                                            vector_length);
        __riscv_vse32_v_f32m4(values, __riscv_vfmul_vf_f32m4(values_f32m4, multiplier, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_f32_to_mxfp8e4m3_codes_rvv_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                   void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_rvv_(values, valid, 448.0f, scales + start / 32);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, values += vector_length, elements += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(valid);
        vfloat32m4_t saturated_f32m4 = nk_f32m4_saturate_rvv_(__riscv_vle32_v_f32m4(values, vector_length), multiplier,
                                                              448.0f, vector_length);
        __riscv_vse8_v_u8m1(elements, nk_f32m4_to_e4m3m1_rvv_(saturated_f32m4, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_mxfp8e5m2_codes_to_f32_rvv_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                   nk_size_t valid, nk_f32_t *values) {
    nk_u8_t const *elements = (nk_u8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, elements += vector_length, values += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(valid);
        vfloat32m4_t values_f32m4 = nk_e5m2m1_to_f32m4_rvv_(__riscv_vle8_v_u8m1(elements, vector_length),
                                                            vector_length);
        __riscv_vse32_v_f32m4(values, __riscv_vfmul_vf_f32m4(values_f32m4, multiplier, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_f32_to_mxfp8e5m2_codes_rvv_(nk_f32_t const *values, nk_size_t start, nk_size_t valid,
                                                   void *codes, nk_u8_t *scales) {
    nk_u8_t *elements = (nk_u8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_rvv_(values, valid, 57344.0f, scales + start / 32);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, values += vector_length, elements += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(valid);
        vfloat32m4_t saturated_f32m4 = nk_f32m4_saturate_rvv_(__riscv_vle32_v_f32m4(values, vector_length), multiplier,
                                                              57344.0f, vector_length);
        __riscv_vse8_v_u8m1(elements, nk_f32m4_to_e5m2m1_rvv_(saturated_f32m4, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_mxint8_codes_to_f32_rvv_(void const *codes, nk_u8_t const *scales, nk_size_t start,
                                                nk_size_t valid, nk_f32_t *values) {
    nk_i8_t const *elements = (nk_i8_t const *)codes + start;
    nk_f32_t multiplier;
    nk_ue8m0_to_f32_serial_(scales + start / 32, &multiplier);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, elements += vector_length, values += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(valid);
        vfloat32m4_t values_f32m4 = __riscv_vfcvt_f_x_v_f32m4(
            __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(elements, vector_length), vector_length), vector_length);
        __riscv_vse32_v_f32m4(values, __riscv_vfmul_vf_f32m4(values_f32m4, multiplier, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_f32_to_mxint8_codes_rvv_(nk_f32_t const *values, nk_size_t start, nk_size_t valid, void *codes,
                                                nk_u8_t *scales) {
    nk_i8_t *elements = (nk_i8_t *)codes + start;
    nk_f32_t const multiplier = nk_f32_block_to_ue8m0_rvv_(values, valid, 127.0f, scales + start / 32);
    for (nk_size_t vector_length; valid > 0;
         valid -= vector_length, values += vector_length, elements += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(valid);
        vfloat32m4_t saturated_f32m4 = nk_f32m4_saturate_rvv_(__riscv_vle32_v_f32m4(values, vector_length), multiplier,
                                                              127.0f, vector_length);
        __riscv_vse8_v_i8m1(elements, nk_f32m4_to_i8m1_rvv_(saturated_f32m4, vector_length), vector_length);
    }
}

#if NUMKONG_TARGET_RVV
NUMKONG_API void nk_nvfp4_to_f32x16_rvv(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest) {
    nk_nvfp4_codes_to_f32_rvv_(src->elements_, &src->scale_, tensor_scale, 0, 16, dest);
}

NUMKONG_API void nk_f32x16_to_nvfp4_rvv(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest) {
    nk_f32_to_nvfp4_codes_rvv_(src, 0, 16, dest->elements_, &dest->scale_, tensor_scale);
}

NUMKONG_API void nk_mxfp4_to_f32x32_rvv(nk_mxfp4_t const *src, nk_f32_t *dest) {
    nk_mxfp4_codes_to_f32_rvv_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp4_rvv(nk_f32_t const *src, nk_mxfp4_t *dest) {
    nk_f32_to_mxfp4_codes_rvv_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp6e2m3_to_f32x32_rvv(nk_mxfp6e2m3_t const *src, nk_f32_t *dest) {
    nk_mxfp6e2m3_codes_to_f32_rvv_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e2m3_rvv(nk_f32_t const *src, nk_mxfp6e2m3_t *dest) {
    nk_f32_to_mxfp6e2m3_codes_rvv_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp6e3m2_to_f32x32_rvv(nk_mxfp6e3m2_t const *src, nk_f32_t *dest) {
    nk_mxfp6e3m2_codes_to_f32_rvv_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e3m2_rvv(nk_f32_t const *src, nk_mxfp6e3m2_t *dest) {
    nk_f32_to_mxfp6e3m2_codes_rvv_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp8e4m3_to_f32x32_rvv(nk_mxfp8e4m3_t const *src, nk_f32_t *dest) {
    nk_mxfp8e4m3_codes_to_f32_rvv_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e4m3_rvv(nk_f32_t const *src, nk_mxfp8e4m3_t *dest) {
    nk_f32_to_mxfp8e4m3_codes_rvv_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxfp8e5m2_to_f32x32_rvv(nk_mxfp8e5m2_t const *src, nk_f32_t *dest) {
    nk_mxfp8e5m2_codes_to_f32_rvv_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e5m2_rvv(nk_f32_t const *src, nk_mxfp8e5m2_t *dest) {
    nk_f32_to_mxfp8e5m2_codes_rvv_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API void nk_mxint8_to_f32x32_rvv(nk_mxint8_t const *src, nk_f32_t *dest) {
    nk_mxint8_codes_to_f32_rvv_(src->elements_, &src->scale_, 0, 32, dest);
}

NUMKONG_API void nk_f32x32_to_mxint8_rvv(nk_f32_t const *src, nk_mxint8_t *dest) {
    nk_f32_to_mxint8_codes_rvv_(src, 0, 32, dest->elements_, &dest->scale_);
}

NUMKONG_API nk_status_t nk_cast_rvv(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                    nk_size_t count, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    // bf16 → f32
    if (from_dtype == nk_bf16_k && to_dtype == nk_f32_k) {
        nk_bf16_t const *source = (nk_bf16_t const *)from;
        nk_f32_t *destination = (nk_f32_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e16m1(count);
            vuint16m1_t bf16_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)source, vector_length);
            vfloat32m2_t f32_f32m2 = nk_bf16m1_to_f32m2_rvv_(bf16_u16m1, vector_length);
            __riscv_vse32_v_f32m2(destination, f32_f32m2, vector_length);
        }
        return nk_success_k;
    }

    // f32 → bf16
    if (from_dtype == nk_f32_k && to_dtype == nk_bf16_k) {
        nk_f32_t const *source = (nk_f32_t const *)from;
        nk_bf16_t *destination = (nk_bf16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e32m2(count);
            vfloat32m2_t f32_f32m2 = __riscv_vle32_v_f32m2(source, vector_length);
            vuint16m1_t bf16_u16m1 = nk_f32m2_to_bf16m1_rvv_(f32_f32m2, vector_length);
            __riscv_vse16_v_u16m1((nk_u16_t *)destination, bf16_u16m1, vector_length);
        }
        return nk_success_k;
    }

    // f16 → f32
    if (from_dtype == nk_f16_k && to_dtype == nk_f32_k) {
        nk_f16_t const *source = (nk_f16_t const *)from;
        nk_f32_t *destination = (nk_f32_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e16m1(count);
            vuint16m1_t f16_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)source, vector_length);
            vfloat32m2_t f32_f32m2 = nk_f16m1_to_f32m2_rvv_(f16_u16m1, vector_length);
            __riscv_vse32_v_f32m2(destination, f32_f32m2, vector_length);
        }
        return nk_success_k;
    }

    // f32 → f16
    if (from_dtype == nk_f32_k && to_dtype == nk_f16_k) {
        nk_f32_t const *source = (nk_f32_t const *)from;
        nk_f16_t *destination = (nk_f16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e32m2(count);
            vfloat32m2_t f32_f32m2 = __riscv_vle32_v_f32m2(source, vector_length);
            vuint16m1_t f16_u16m1 = nk_f32m2_to_f16m1_rvv_(f32_f32m2, vector_length);
            __riscv_vse16_v_u16m1((nk_u16_t *)destination, f16_u16m1, vector_length);
        }
        return nk_success_k;
    }

    // e4m3 → f32
    if (from_dtype == nk_e4m3_k && to_dtype == nk_f32_k) {
        nk_e4m3_t const *source = (nk_e4m3_t const *)from;
        nk_f32_t *destination = (nk_f32_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e4m3_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vfloat32m4_t f32_f32m4 = nk_e4m3m1_to_f32m4_rvv_(e4m3_u8m1, vector_length);
            __riscv_vse32_v_f32m4(destination, f32_f32m4, vector_length);
        }
        return nk_success_k;
    }

    // e5m2 → f32
    if (from_dtype == nk_e5m2_k && to_dtype == nk_f32_k) {
        nk_e5m2_t const *source = (nk_e5m2_t const *)from;
        nk_f32_t *destination = (nk_f32_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e5m2_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vfloat32m4_t f32_f32m4 = nk_e5m2m1_to_f32m4_rvv_(e5m2_u8m1, vector_length);
            __riscv_vse32_v_f32m4(destination, f32_f32m4, vector_length);
        }
        return nk_success_k;
    }

    // e2m3 → f32
    if (from_dtype == nk_e2m3_k && to_dtype == nk_f32_k) {
        nk_e2m3_t const *source = (nk_e2m3_t const *)from;
        nk_f32_t *destination = (nk_f32_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e2m3_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vfloat32m4_t f32_f32m4 = nk_e2m3m1_to_f32m4_rvv_(e2m3_u8m1, vector_length);
            __riscv_vse32_v_f32m4(destination, f32_f32m4, vector_length);
        }
        return nk_success_k;
    }

    // e3m2 → f32
    if (from_dtype == nk_e3m2_k && to_dtype == nk_f32_k) {
        nk_e3m2_t const *source = (nk_e3m2_t const *)from;
        nk_f32_t *destination = (nk_f32_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e3m2_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vfloat32m4_t f32_f32m4 = nk_e3m2m1_to_f32m4_rvv_(e3m2_u8m1, vector_length);
            __riscv_vse32_v_f32m4(destination, f32_f32m4, vector_length);
        }
        return nk_success_k;
    }

    // e4m3 → bf16
    if (from_dtype == nk_e4m3_k && to_dtype == nk_bf16_k) {
        nk_e4m3_t const *source = (nk_e4m3_t const *)from;
        nk_bf16_t *destination = (nk_bf16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e4m3_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vuint16m2_t bf16_u16m2 = nk_e4m3m1_to_bf16m2_rvv_(e4m3_u8m1, vector_length);
            __riscv_vse16_v_u16m2((nk_u16_t *)destination, bf16_u16m2, vector_length);
        }
        return nk_success_k;
    }

    // e5m2 → bf16
    if (from_dtype == nk_e5m2_k && to_dtype == nk_bf16_k) {
        nk_e5m2_t const *source = (nk_e5m2_t const *)from;
        nk_bf16_t *destination = (nk_bf16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e5m2_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vuint16m2_t bf16_u16m2 = nk_e5m2m1_to_bf16m2_rvv_(e5m2_u8m1, vector_length);
            __riscv_vse16_v_u16m2((nk_u16_t *)destination, bf16_u16m2, vector_length);
        }
        return nk_success_k;
    }

    // e2m3 → bf16
    if (from_dtype == nk_e2m3_k && to_dtype == nk_bf16_k) {
        nk_e2m3_t const *source = (nk_e2m3_t const *)from;
        nk_bf16_t *destination = (nk_bf16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e2m3_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vuint16m2_t bf16_u16m2 = nk_e2m3m1_to_bf16m2_rvv_(e2m3_u8m1, vector_length);
            __riscv_vse16_v_u16m2((nk_u16_t *)destination, bf16_u16m2, vector_length);
        }
        return nk_success_k;
    }

    // e3m2 → bf16
    if (from_dtype == nk_e3m2_k && to_dtype == nk_bf16_k) {
        nk_e3m2_t const *source = (nk_e3m2_t const *)from;
        nk_bf16_t *destination = (nk_bf16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e3m2_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vuint16m2_t bf16_u16m2 = nk_e3m2m1_to_bf16m2_rvv_(e3m2_u8m1, vector_length);
            __riscv_vse16_v_u16m2((nk_u16_t *)destination, bf16_u16m2, vector_length);
        }
        return nk_success_k;
    }

    // e4m3 → f16
    if (from_dtype == nk_e4m3_k && to_dtype == nk_f16_k) {
        nk_e4m3_t const *source = (nk_e4m3_t const *)from;
        nk_f16_t *destination = (nk_f16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e4m3_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vuint16m2_t f16_u16m2 = nk_e4m3m1_to_f16m2_rvv_(e4m3_u8m1, vector_length);
            __riscv_vse16_v_u16m2((nk_u16_t *)destination, f16_u16m2, vector_length);
        }
        return nk_success_k;
    }

    // e2m3 → f16
    if (from_dtype == nk_e2m3_k && to_dtype == nk_f16_k) {
        nk_e2m3_t const *source = (nk_e2m3_t const *)from;
        nk_f16_t *destination = (nk_f16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e2m3_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vuint16m2_t f16_u16m2 = nk_e2m3m1_to_f16m2_rvv_(e2m3_u8m1, vector_length);
            __riscv_vse16_v_u16m2((nk_u16_t *)destination, f16_u16m2, vector_length);
        }
        return nk_success_k;
    }

    // e3m2 → f16
    if (from_dtype == nk_e3m2_k && to_dtype == nk_f16_k) {
        nk_e3m2_t const *source = (nk_e3m2_t const *)from;
        nk_f16_t *destination = (nk_f16_t *)to;
        for (nk_size_t vector_length; count > 0;
             count -= vector_length, source += vector_length, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(count);
            vuint8m1_t e3m2_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vuint16m2_t f16_u16m2 = nk_e3m2m1_to_f16m2_rvv_(e3m2_u8m1, vector_length);
            __riscv_vse16_v_u16m2((nk_u16_t *)destination, f16_u16m2, vector_length);
        }
        return nk_success_k;
    }

    // i4 → i8
    if (from_dtype == nk_i4_k && to_dtype == nk_i8_k) {
        nk_i4x2_t const *source = (nk_i4x2_t const *)from;
        nk_i8_t *destination = (nk_i8_t *)to;
        nk_size_t n_bytes = count / NUMKONG_NIBBLES_PER_BYTE;
        for (nk_size_t vector_length; n_bytes > 0;
             n_bytes -= vector_length, source += vector_length, destination += vector_length * 2) {
            vector_length = __riscv_vsetvl_e8m1(n_bytes);
            vuint8m1_t packed_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            vuint8m1_t low_u8m1 = __riscv_vand_vx_u8m1(packed_u8m1, 0x0F, vector_length);
            vuint8m1_t high_u8m1 = __riscv_vsrl_vx_u8m1(packed_u8m1, 4, vector_length);
            __riscv_vsse8_v_i8m1(destination, 2, nk_i4m1_to_i8m1_rvv_(low_u8m1, vector_length), vector_length);
            __riscv_vsse8_v_i8m1(destination + 1, 2, nk_i4m1_to_i8m1_rvv_(high_u8m1, vector_length), vector_length);
        }
        return nk_success_k;
    }

    // u4 → u8
    if (from_dtype == nk_u4_k && to_dtype == nk_u8_k) {
        nk_u4x2_t const *source = (nk_u4x2_t const *)from;
        nk_u8_t *destination = (nk_u8_t *)to;
        nk_size_t n_bytes = count / NUMKONG_NIBBLES_PER_BYTE;
        for (nk_size_t vector_length; n_bytes > 0;
             n_bytes -= vector_length, source += vector_length, destination += vector_length * 2) {
            vector_length = __riscv_vsetvl_e8m1(n_bytes);
            vuint8m1_t packed_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)source, vector_length);
            __riscv_vsse8_v_u8m1(destination, 2, __riscv_vand_vx_u8m1(packed_u8m1, 0x0F, vector_length), vector_length);
            __riscv_vsse8_v_u8m1(destination + 1, 2, __riscv_vsrl_vx_u8m1(packed_u8m1, 4, vector_length),
                                 vector_length);
        }
        return nk_success_k;
    }

    // i8 → i4
    if (from_dtype == nk_i8_k && to_dtype == nk_i4_k) {
        nk_i8_t const *source = (nk_i8_t const *)from;
        nk_i4x2_t *destination = (nk_i4x2_t *)to;
        nk_size_t n_bytes = count / NUMKONG_NIBBLES_PER_BYTE;
        for (nk_size_t vector_length; n_bytes > 0;
             n_bytes -= vector_length, source += vector_length * 2, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(n_bytes);
            vint8m1_t low_i8m1 = __riscv_vlse8_v_i8m1(source, 2, vector_length);
            vint8m1_t high_i8m1 = __riscv_vlse8_v_i8m1(source + 1, 2, vector_length);
            vuint8m1_t packed_u8m1 = nk_i8m2_to_i4m1_rvv_(low_i8m1, high_i8m1, vector_length);
            __riscv_vse8_v_u8m1((nk_u8_t *)destination, packed_u8m1, vector_length);
        }
        return nk_success_k;
    }

    // u8 → u4
    if (from_dtype == nk_u8_k && to_dtype == nk_u4_k) {
        nk_u8_t const *source = (nk_u8_t const *)from;
        nk_u4x2_t *destination = (nk_u4x2_t *)to;
        nk_size_t n_bytes = count / NUMKONG_NIBBLES_PER_BYTE;
        for (nk_size_t vector_length; n_bytes > 0;
             n_bytes -= vector_length, source += vector_length * 2, destination += vector_length) {
            vector_length = __riscv_vsetvl_e8m1(n_bytes);
            vuint8m1_t low_u8m1 = __riscv_vlse8_v_u8m1(source, 2, vector_length);
            vuint8m1_t high_u8m1 = __riscv_vlse8_v_u8m1(source + 1, 2, vector_length);
            vuint8m1_t packed_u8m1 = nk_u8m2_to_u4m1_rvv_(low_u8m1, high_u8m1, vector_length);
            __riscv_vse8_v_u8m1((nk_u8_t *)destination, packed_u8m1, vector_length);
        }
        return nk_success_k;
    }

    // Fallback to serial for unimplemented conversions
    if (!nk_dtype_is_block_scaled(from_dtype) && !nk_dtype_is_block_scaled(to_dtype)) {
        nk_cast_elementwise_serial_(from, from_dtype, count, to, to_dtype);
        return nk_success_k;
    }
    nk_cast_operand_t const source = nk_cast_operand_serial_(from_dtype, from),
                            target = nk_cast_operand_serial_(to_dtype, to);
    nk_f32_t const from_tensor_scale = source.tensor_scale != NUMKONG_NULL ? *source.tensor_scale : 1.0f;
    nk_f32_t to_tensor_scale = target.tensor_scale != NUMKONG_NULL ? *target.tensor_scale : 1.0f;
    nk_f32_t values[32], tensor_amax = 0.0f;
    // A zero NVFP4 tensor scale is derived first: the source amax over E2M1's 6 times UE4M3's 448
    for (int measuring = to_tensor_scale == 0.0f; measuring >= 0; --measuring) {
        for (nk_size_t start = 0; start < count; start += 32) {
            nk_size_t const valid = count - start < 32 ? count - start : 32;
            switch (from_dtype) {
            case nk_nvfp4_k:
                nk_nvfp4_codes_to_f32_rvv_(source.codes, source.scales, from_tensor_scale, start, valid, values);
                break;
            case nk_mxfp4_k: nk_mxfp4_codes_to_f32_rvv_(source.codes, source.scales, start, valid, values); break;
            case nk_mxfp6e2m3_k:
                nk_mxfp6e2m3_codes_to_f32_rvv_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp6e3m2_k:
                nk_mxfp6e3m2_codes_to_f32_rvv_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e4m3_k:
                nk_mxfp8e4m3_codes_to_f32_rvv_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxfp8e5m2_k:
                nk_mxfp8e5m2_codes_to_f32_rvv_(source.codes, source.scales, start, valid, values);
                break;
            case nk_mxint8_k: nk_mxint8_codes_to_f32_rvv_(source.codes, source.scales, start, valid, values); break;
            default:
                nk_cast_elementwise_serial_(
                    (nk_u8_t const *)from + start * nk_dtype_bits(from_dtype) / NUMKONG_BITS_PER_BYTE, from_dtype,
                    valid, values, nk_f32_k);
                break;
            }
            if (measuring) {
                tensor_amax = nk_tensor_amax_f32_serial_(values, valid, tensor_amax);
                continue;
            }
            switch (to_dtype) {
            case nk_nvfp4_k:
                nk_f32_to_nvfp4_codes_rvv_(values, start, valid, target.codes, target.scales, to_tensor_scale);
                break;
            case nk_mxfp4_k: nk_f32_to_mxfp4_codes_rvv_(values, start, valid, target.codes, target.scales); break;
            case nk_mxfp6e2m3_k:
                nk_f32_to_mxfp6e2m3_codes_rvv_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp6e3m2_k:
                nk_f32_to_mxfp6e3m2_codes_rvv_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp8e4m3_k:
                nk_f32_to_mxfp8e4m3_codes_rvv_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxfp8e5m2_k:
                nk_f32_to_mxfp8e5m2_codes_rvv_(values, start, valid, target.codes, target.scales);
                break;
            case nk_mxint8_k: nk_f32_to_mxint8_codes_rvv_(values, start, valid, target.codes, target.scales); break;
            default:
                nk_cast_elementwise_serial_(values, nk_f32_k, valid,
                                            (nk_u8_t *)to + start * nk_dtype_bits(to_dtype) / NUMKONG_BITS_PER_BYTE,
                                            to_dtype);
                break;
            }
        }
        if (measuring) to_tensor_scale = *target.tensor_scale = tensor_amax > 0 ? tensor_amax / (6.0f * 448.0f) : 1.0f;
    }
    return nk_success_k;
}
#endif // NUMKONG_TARGET_RVV

#pragma endregion Unified Cast Dispatcher

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVV_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_CAST_RVV_H
