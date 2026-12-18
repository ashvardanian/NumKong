/**
 *  @file include/numkong/dot/rvv.h
 *  @author Ash Vardanian
 *  @date January 5, 2026
 *  @brief SIMD-accelerated dot products for RISC-V.
 *
 *  @sa c/numkong/dot.h
 *
 *  SpacemiT K1 and similar chips implement base RVV 1.0 without half-precision extensions.
 *  RVV uses vector length agnostic programming where:
 *  - <tt>vsetvl_e*m*(n)</tt> sets VL = min(n, VLMAX) and returns actual VL
 *  - Loads/stores with VL automatically handle partial vectors (tail elements)
 *  - No explicit masking needed for simple reductions
 *
 *  This file contains base RVV 1.0 operations (i8, u8, f32, f64).
 *  For f16 (Zvfh) see rvvhalf.h, for bf16 (Zvfbfwma) see rvvbf16.h.
 *
 *  Widening operations:
 *  - i8 ⨯ i8 → i16 via vwmul, then i16 reduction → i32 via vwredsum
 *  - f32 ⨯ f32 → f64 via vfwmul (for precision, like Skylake)
 */
#ifndef NUMKONG_DOT_RVV_H
#define NUMKONG_DOT_RVV_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVV_

#include "numkong/types.h"         // `nk_u8_t`
#include "numkong/cast/rvv.h"      // `nk_e4m3m1_to_f32m4_rvv_`
#include "numkong/set/rvv.h"       // `nk_popcount_u8m4_rvv_`
#include "numkong/scalar/serial.h" // `nk_f32_tensor_scaled_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

/**
 *  @brief Compensated horizontal sum of RVV f64m1 lanes via TwoSum tree reduction.
 *
 *  Uses vslidedown to extract the upper half at each tree level (same pattern as
 *  nk_reduce_vsaddu_u64m1_rvv_ in reduce/rvv.h). Tail lanes beyond vector_length are zero
 *  from the initial vfmv_v_f, so they are harmless in the reduction.
 */
NUMKONG_INLINE nk_f64_t nk_dot_stable_sum_f64m1_rvv_(vfloat64m1_t sum_f64m1, vfloat64m1_t compensation_f64m1) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m1();
    // Zero NaN compensation lanes, which overflow leaves beside infinite sums
    compensation_f64m1 = __riscv_vfmerge_vfm_f64m1(
        compensation_f64m1, 0.0, __riscv_vmfne_vv_f64m1_b64(compensation_f64m1, compensation_f64m1, max_vector_length),
        max_vector_length);
    // Stage 0: TwoSum merge of sum + compensation
    vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_f64m1, compensation_f64m1, max_vector_length);
    vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_f64m1, max_vector_length);
    vfloat64m1_t accumulated_error_f64m1 = __riscv_vfadd_vv_f64m1(
        __riscv_vfsub_vv_f64m1(sum_f64m1,
                               __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, max_vector_length),
                               max_vector_length),
        __riscv_vfsub_vv_f64m1(compensation_f64m1, virtual_addend_f64m1, max_vector_length), max_vector_length);
    // Tree reduction: TwoSum halving at each level
    for (nk_size_t half = max_vector_length / 2; half > 0; half >>= 1) {
        vfloat64m1_t upper_sum_f64m1 = __riscv_vslidedown_vx_f64m1(tentative_sum_f64m1, half, max_vector_length);
        vfloat64m1_t upper_error_f64m1 = __riscv_vslidedown_vx_f64m1(accumulated_error_f64m1, half, max_vector_length);
        vfloat64m1_t halved_tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(tentative_sum_f64m1, upper_sum_f64m1,
                                                                         max_vector_length);
        vfloat64m1_t halved_virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(halved_tentative_sum_f64m1,
                                                                          tentative_sum_f64m1, max_vector_length);
        vfloat64m1_t rounding_error_f64m1 = __riscv_vfadd_vv_f64m1(
            __riscv_vfsub_vv_f64m1(
                tentative_sum_f64m1,
                __riscv_vfsub_vv_f64m1(halved_tentative_sum_f64m1, halved_virtual_addend_f64m1, max_vector_length),
                max_vector_length),
            __riscv_vfsub_vv_f64m1(upper_sum_f64m1, halved_virtual_addend_f64m1, max_vector_length), max_vector_length);
        tentative_sum_f64m1 = halved_tentative_sum_f64m1;
        accumulated_error_f64m1 = __riscv_vfadd_vv_f64m1(
            __riscv_vfadd_vv_f64m1(accumulated_error_f64m1, upper_error_f64m1, max_vector_length), rounding_error_f64m1,
            max_vector_length);
    }
    return nk_f64_compensated_sum_(__riscv_vfmv_f_s_f64m1_f64(tentative_sum_f64m1),
                                   __riscv_vfmv_f_s_f64m1_f64(accumulated_error_f64m1));
}

/** Dot2 step over the first @p vector_length lanes, sum += a × b, mirroring @c nk_dot2_f64_serial_:
 *  TwoProd through FMA, then TwoSum, leaving the lanes past them undisturbed. */
NUMKONG_INLINE void nk_dot2_f64m1_rvv_(vfloat64m1_t *sum_f64m1, vfloat64m1_t *compensation_f64m1, vfloat64m1_t a_f64m1,
                                       vfloat64m1_t b_f64m1, nk_size_t vector_length) {
    vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_f64m1, b_f64m1, vector_length);
    vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_f64m1, b_f64m1, vector_length);
    vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(*sum_f64m1, product_f64m1, vector_length);
    vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, *sum_f64m1, vector_length);
    vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
        __riscv_vfsub_vv_f64m1(*sum_f64m1,
                               __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                               vector_length),
        __riscv_vfsub_vv_f64m1(product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
    *sum_f64m1 = __riscv_vslideup_vx_f64m1_tu(*sum_f64m1, tentative_sum_f64m1, 0, vector_length);
    *compensation_f64m1 = __riscv_vfadd_vv_f64m1_tu(
        *compensation_f64m1, *compensation_f64m1,
        __riscv_vfadd_vv_f64m1(sum_error_f64m1, product_error_f64m1, vector_length), vector_length);
}

/** Dot2 step over the first @p vector_length lanes of an LMUL=4 group, sum += a × b, as @c
 *  nk_dot2_f64m1_rvv_ does in one register, for kernels that also call the LMUL=4 trigonometry; the
 *  lanes past them are left undefined. */
NUMKONG_INLINE void nk_dot2_f64m4_rvv_(vfloat64m4_t *sum_f64m4, vfloat64m4_t *compensation_f64m4, vfloat64m4_t a_f64m4,
                                       vfloat64m4_t b_f64m4, nk_size_t vector_length) {
    vfloat64m4_t product_f64m4 = __riscv_vfmul_vv_f64m4(a_f64m4, b_f64m4, vector_length);
    vfloat64m4_t product_error_f64m4 = __riscv_vfmsac_vv_f64m4(product_f64m4, a_f64m4, b_f64m4, vector_length);
    vfloat64m4_t tentative_sum_f64m4 = __riscv_vfadd_vv_f64m4(*sum_f64m4, product_f64m4, vector_length);
    vfloat64m4_t virtual_addend_f64m4 = __riscv_vfsub_vv_f64m4(tentative_sum_f64m4, *sum_f64m4, vector_length);
    vfloat64m4_t sum_error_f64m4 = __riscv_vfadd_vv_f64m4(
        __riscv_vfsub_vv_f64m4(*sum_f64m4,
                               __riscv_vfsub_vv_f64m4(tentative_sum_f64m4, virtual_addend_f64m4, vector_length),
                               vector_length),
        __riscv_vfsub_vv_f64m4(product_f64m4, virtual_addend_f64m4, vector_length), vector_length);
    *sum_f64m4 = tentative_sum_f64m4;
    *compensation_f64m4 = __riscv_vfadd_vv_f64m4(
        *compensation_f64m4, __riscv_vfadd_vv_f64m4(sum_error_f64m4, product_error_f64m4, vector_length),
        vector_length);
}

/** Dot product of @p count_scalars F64 pairs with Dot2 (Ogita-Rump-Oishi) compensation. */
NUMKONG_INLINE nk_f64_t nk_dot2_f64_rvv_(nk_f64_t const *a_scalars, nk_f64_t const *b_scalars,
                                         nk_size_t count_scalars) {
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t sum_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    vfloat64m1_t compensation_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e64m1(count_scalars);
        vfloat64m1_t a_f64m1 = __riscv_vle64_v_f64m1(a_scalars, vector_length);
        vfloat64m1_t b_f64m1 = __riscv_vle64_v_f64m1(b_scalars, vector_length);
        // TwoProd: product = a*b, product_error = fma(a,b,-product)
        vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_f64m1, b_f64m1, vector_length);
        vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_f64m1, b_f64m1, vector_length);
        // TwoSum: tentative_sum = sum + product
        vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_f64m1, product_f64m1, vector_length);
        vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_f64m1, vector_length);
        vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
            __riscv_vfsub_vv_f64m1(sum_f64m1,
                                   __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                   vector_length),
            __riscv_vfsub_vv_f64m1(product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
        // Tail-undisturbed updates: preserve zero tails across partial iterations
        sum_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_f64m1, tentative_sum_f64m1, 0, vector_length);
        vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, product_error_f64m1, vector_length);
        compensation_f64m1 = __riscv_vfadd_vv_f64m1_tu(compensation_f64m1, compensation_f64m1, total_error_f64m1,
                                                       vector_length);
    }
    return nk_dot_stable_sum_f64m1_rvv_(sum_f64m1, compensation_f64m1);
}

#pragma region Block Scaled Floats

/** Widens UE4M3 scales of @p count blocks, @p stride bytes apart, to F32 of value × 2⁻⁸.
 *  The seven value bits under the F32 sign are value × 2⁻¹²⁰, exact for subnormals too, so one
 *  exact multiply by 2¹¹² lands them; the NaN code 0x7F stays NaN. */
NUMKONG_INLINE vfloat32m4_t nk_ue4m3m1_to_f32m4_shifted_rvv_(nk_u8_t const *scales, nk_size_t stride, nk_size_t count) {
    vuint32m4_t const codes_u32m4 = __riscv_vand_vx_u32m4(
        __riscv_vzext_vf4_u32m4(__riscv_vlse8_v_u8m1(scales, (nk_ssize_t)stride, count), count), 0x7F, count);
    vfloat32m4_t const scales_f32m4 = __riscv_vfmul_vf_f32m4(
        __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vsll_vx_u32m4(codes_u32m4, 20, count)), 0x1p112f, count);
    vbool8_t const nan_b8 = __riscv_vmseq_vx_u32m4_b8(codes_u32m4, 0x7F, count);
    return __riscv_vfmerge_vfm_f32m4(scales_f32m4, nk_f32_nan_(), nan_b8, count);
}

/** Doubled E2M1 values of one code byte per block, the low nibble's and the high nibble's. */
NUMKONG_INLINE void nk_e2m1m1_to_i8m1x2_rvv_(vuint8m1_t codes_u8m1, vint8m1_t lut_i8m1, vint8m1_t *low_i8m1,
                                             vint8m1_t *high_i8m1, nk_size_t count) {
    *low_i8m1 = __riscv_vrgather_vv_i8m1(lut_i8m1, __riscv_vand_vx_u8m1(codes_u8m1, 0x0F, count), count);
    *high_i8m1 = __riscv_vrgather_vv_i8m1(lut_i8m1, __riscv_vsrl_vx_u8m1(codes_u8m1, 4, count), count);
}

#if NUMKONG_TARGET_RVV

/** Adds one code byte of every block, of both rows, to the block partials of their dot and squares:
 *  at most 16 doubled products of 144 per block, so the partials stay exact in i16. */
NUMKONG_INLINE void nk_nvfp4_byte_products_rvv_(vuint8m1_t a_codes_u8m1, vuint8m1_t b_codes_u8m1, vint8m1_t lut_i8m1,
                                                vint16m2_t *ab_i16m2, vint16m2_t *aa_i16m2, vint16m2_t *bb_i16m2,
                                                nk_size_t count) {
    vint8m1_t a_low_i8m1, a_high_i8m1, b_low_i8m1, b_high_i8m1;
    nk_e2m1m1_to_i8m1x2_rvv_(a_codes_u8m1, lut_i8m1, &a_low_i8m1, &a_high_i8m1, count);
    nk_e2m1m1_to_i8m1x2_rvv_(b_codes_u8m1, lut_i8m1, &b_low_i8m1, &b_high_i8m1, count);
    *ab_i16m2 = __riscv_vwmacc_vv_i16m2(*ab_i16m2, a_low_i8m1, b_low_i8m1, count);
    *ab_i16m2 = __riscv_vwmacc_vv_i16m2(*ab_i16m2, a_high_i8m1, b_high_i8m1, count);
    *aa_i16m2 = __riscv_vwmacc_vv_i16m2(*aa_i16m2, a_low_i8m1, a_low_i8m1, count);
    *aa_i16m2 = __riscv_vwmacc_vv_i16m2(*aa_i16m2, a_high_i8m1, a_high_i8m1, count);
    *bb_i16m2 = __riscv_vwmacc_vv_i16m2(*bb_i16m2, b_low_i8m1, b_low_i8m1, count);
    *bb_i16m2 = __riscv_vwmacc_vv_i16m2(*bb_i16m2, b_high_i8m1, b_high_i8m1, count);
}

/** One pass over two NVFP4 rows of @p blocks blocks, one lane per block: segment loads put byte k
 *  of every block in register k, exact i16 block partials convert to F32 exactly, and their
 *  products with the exact scale products are exact, so only the F32 sums round. Writes the dot and
 *  both squared norms relative to the tensor scales. */
NUMKONG_INLINE void nk_dot_nvfp4_with_norms_rvv_(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t blocks,
                                                 nk_f32_t *ab, nk_f32_t *aa, nk_f32_t *bb) {
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vint8m1_t const lut_i8m1 = __riscv_vle8_v_i8m1(lut_data, 16);
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t ab_f32m4 = __riscv_vfmv_v_f_f32m4(0, max_vector_length);
    vfloat32m4_t aa_f32m4 = __riscv_vfmv_v_f_f32m4(0, max_vector_length);
    vfloat32m4_t bb_f32m4 = __riscv_vfmv_v_f_f32m4(0, max_vector_length);
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vint16m2_t ab_i16m2 = __riscv_vmv_v_x_i16m2(0, count), aa_i16m2 = ab_i16m2, bb_i16m2 = ab_i16m2;
        nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8, 8, count),
                                    __riscv_vlse8_v_u8m1(b_codes + block * 8, 8, count), lut_i8m1, &ab_i16m2, &aa_i16m2,
                                    &bb_i16m2, count);
        nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 1, 8, count),
                                    __riscv_vlse8_v_u8m1(b_codes + block * 8 + 1, 8, count), lut_i8m1, &ab_i16m2,
                                    &aa_i16m2, &bb_i16m2, count);
        nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 2, 8, count),
                                    __riscv_vlse8_v_u8m1(b_codes + block * 8 + 2, 8, count), lut_i8m1, &ab_i16m2,
                                    &aa_i16m2, &bb_i16m2, count);
        nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 3, 8, count),
                                    __riscv_vlse8_v_u8m1(b_codes + block * 8 + 3, 8, count), lut_i8m1, &ab_i16m2,
                                    &aa_i16m2, &bb_i16m2, count);
        nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 4, 8, count),
                                    __riscv_vlse8_v_u8m1(b_codes + block * 8 + 4, 8, count), lut_i8m1, &ab_i16m2,
                                    &aa_i16m2, &bb_i16m2, count);
        nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 5, 8, count),
                                    __riscv_vlse8_v_u8m1(b_codes + block * 8 + 5, 8, count), lut_i8m1, &ab_i16m2,
                                    &aa_i16m2, &bb_i16m2, count);
        nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 6, 8, count),
                                    __riscv_vlse8_v_u8m1(b_codes + block * 8 + 6, 8, count), lut_i8m1, &ab_i16m2,
                                    &aa_i16m2, &bb_i16m2, count);
        nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 7, 8, count),
                                    __riscv_vlse8_v_u8m1(b_codes + block * 8 + 7, 8, count), lut_i8m1, &ab_i16m2,
                                    &aa_i16m2, &bb_i16m2, count);
        vfloat32m4_t const a_scales_f32m4 = nk_ue4m3m1_to_f32m4_shifted_rvv_(a_scales + block, 1, count);
        vfloat32m4_t const b_scales_f32m4 = nk_ue4m3m1_to_f32m4_shifted_rvv_(b_scales + block, 1, count);
        ab_f32m4 = __riscv_vfmacc_vv_f32m4_tu(ab_f32m4, __riscv_vfwcvt_f_x_v_f32m4(ab_i16m2, count),
                                              __riscv_vfmul_vv_f32m4(a_scales_f32m4, b_scales_f32m4, count), count);
        aa_f32m4 = __riscv_vfmacc_vv_f32m4_tu(aa_f32m4, __riscv_vfwcvt_f_x_v_f32m4(aa_i16m2, count),
                                              __riscv_vfmul_vv_f32m4(a_scales_f32m4, a_scales_f32m4, count), count);
        bb_f32m4 = __riscv_vfmacc_vv_f32m4_tu(bb_f32m4, __riscv_vfwcvt_f_x_v_f32m4(bb_i16m2, count),
                                              __riscv_vfmul_vv_f32m4(b_scales_f32m4, b_scales_f32m4, count), count);
    }
    vfloat32m1_t const zero_f32m1 = __riscv_vfmv_v_f_f32m1(0, 1);
    // Doubled codes give 4, and scales held at 2⁻⁸ give 2⁻¹⁶: 2¹⁶ / 4
    *ab = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(ab_f32m4, zero_f32m1, max_vector_length)) *
          16384.0f;
    *aa = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(aa_f32m4, zero_f32m1, max_vector_length)) *
          16384.0f;
    *bb = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(bb_f32m4, zero_f32m1, max_vector_length)) *
          16384.0f;
}

/** Adds one doubled element of every block, of both rows, times its block's scale, to the blocks'
 *  squared differences: each product is exact in F32 and each difference rounds once. */
NUMKONG_INLINE vfloat32m4_t nk_nvfp4_squared_differences_step_rvv_(vfloat32m4_t squares_f32m4, vint8m1_t a_i8m1,
                                                                   vint8m1_t b_i8m1, vfloat32m4_t a_scales_f32m4,
                                                                   vfloat32m4_t b_scales_f32m4, nk_size_t count) {
    vfloat32m4_t const a_f32m4 = __riscv_vfwcvt_f_x_v_f32m4(__riscv_vsext_vf2_i16m2(a_i8m1, count), count);
    vfloat32m4_t const b_f32m4 = __riscv_vfwcvt_f_x_v_f32m4(__riscv_vsext_vf2_i16m2(b_i8m1, count), count);
    vfloat32m4_t const difference_f32m4 = __riscv_vfnmsac_vv_f32m4(
        __riscv_vfmul_vv_f32m4(a_f32m4, a_scales_f32m4, count), b_scales_f32m4, b_f32m4, count);
    return __riscv_vfmacc_vv_f32m4_tu(squares_f32m4, difference_f32m4, difference_f32m4, count);
}

/** The squared differences of two NVFP4 rows, one lane per block, subtracting before squaring, in
 *  @p squares. Returns zero when their tensor scales leave the folding window of
 *  @c nk_nvfp4_difference_factors_. */
NUMKONG_INLINE int nk_nvfp4_squared_differences_rvv_(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                     nk_f32_t *squares) {
    nk_f32_t a_factor, b_factor;
    nk_nvfp4_difference_t const mode = nk_nvfp4_difference_factors_(a->tensor_scale, b->tensor_scale, &a_factor,
                                                                    &b_factor);
    if (mode == nk_nvfp4_difference_three_dot_k) return 0;
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vint8m1_t const lut_i8m1 = __riscv_vle8_v_i8m1(lut_data, 16);
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 16;
    vfloat32m4_t squares_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes);
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t const a_scales_f32m4 = __riscv_vfmul_vf_f32m4(
            nk_ue4m3m1_to_f32m4_shifted_rvv_(a_scales + block, 1, count), a_factor, count);
        vfloat32m4_t const b_scales_f32m4 = __riscv_vfmul_vf_f32m4(
            nk_ue4m3m1_to_f32m4_shifted_rvv_(b_scales + block, 1, count), b_factor, count);
        vint8m1_t a_low_i8m1, a_high_i8m1, b_low_i8m1, b_high_i8m1;
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8, 8, count), lut_i8m1, &a_low_i8m1,
                                 &a_high_i8m1, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8, 8, count), lut_i8m1, &b_low_i8m1,
                                 &b_high_i8m1, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_low_i8m1, b_low_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_high_i8m1, b_high_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 1, 8, count), lut_i8m1, &a_low_i8m1,
                                 &a_high_i8m1, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8 + 1, 8, count), lut_i8m1, &b_low_i8m1,
                                 &b_high_i8m1, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_low_i8m1, b_low_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_high_i8m1, b_high_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 2, 8, count), lut_i8m1, &a_low_i8m1,
                                 &a_high_i8m1, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8 + 2, 8, count), lut_i8m1, &b_low_i8m1,
                                 &b_high_i8m1, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_low_i8m1, b_low_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_high_i8m1, b_high_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 3, 8, count), lut_i8m1, &a_low_i8m1,
                                 &a_high_i8m1, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8 + 3, 8, count), lut_i8m1, &b_low_i8m1,
                                 &b_high_i8m1, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_low_i8m1, b_low_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_high_i8m1, b_high_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 4, 8, count), lut_i8m1, &a_low_i8m1,
                                 &a_high_i8m1, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8 + 4, 8, count), lut_i8m1, &b_low_i8m1,
                                 &b_high_i8m1, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_low_i8m1, b_low_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_high_i8m1, b_high_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 5, 8, count), lut_i8m1, &a_low_i8m1,
                                 &a_high_i8m1, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8 + 5, 8, count), lut_i8m1, &b_low_i8m1,
                                 &b_high_i8m1, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_low_i8m1, b_low_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_high_i8m1, b_high_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 6, 8, count), lut_i8m1, &a_low_i8m1,
                                 &a_high_i8m1, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8 + 6, 8, count), lut_i8m1, &b_low_i8m1,
                                 &b_high_i8m1, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_low_i8m1, b_low_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_high_i8m1, b_high_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 8 + 7, 8, count), lut_i8m1, &a_low_i8m1,
                                 &a_high_i8m1, count);
        nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 8 + 7, 8, count), lut_i8m1, &b_low_i8m1,
                                 &b_high_i8m1, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_low_i8m1, b_low_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
        squares_f32m4 = nk_nvfp4_squared_differences_step_rvv_(squares_f32m4, a_high_i8m1, b_high_i8m1, a_scales_f32m4,
                                                               b_scales_f32m4, count);
    }
    vfloat32m1_t const zero_f32m1 = __riscv_vfmv_v_f_f32m1(0, 1);
    // Elements held at 2⁻⁷ of their values square to 2⁻¹⁴ of theirs
    nk_f32_t const sum =
        __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(squares_f32m4, zero_f32m1, lanes)) * 16384.0f;
    *squares = mode == nk_nvfp4_difference_equal_k ? nk_f32_tensor_scaled_serial_(sum, a->tensor_scale, a->tensor_scale)
                                                   : sum;
    return mode;
}

/** Adds one code byte of every block to the block sums and sums of squares, both exact in i16. */
NUMKONG_INLINE void nk_nvfp4_byte_moments_rvv_(vuint8m1_t codes_u8m1, vint8m1_t lut_i8m1, vint16m2_t *sum_i16m2,
                                               vint16m2_t *sumsq_i16m2, nk_size_t count) {
    vint8m1_t low_i8m1, high_i8m1;
    nk_e2m1m1_to_i8m1x2_rvv_(codes_u8m1, lut_i8m1, &low_i8m1, &high_i8m1, count);
    *sum_i16m2 = __riscv_vwadd_wv_i16m2(__riscv_vwadd_wv_i16m2(*sum_i16m2, low_i8m1, count), high_i8m1, count);
    *sumsq_i16m2 = __riscv_vwmacc_vv_i16m2(*sumsq_i16m2, low_i8m1, low_i8m1, count);
    *sumsq_i16m2 = __riscv_vwmacc_vv_i16m2(*sumsq_i16m2, high_i8m1, high_i8m1, count);
}

#pragma endregion Block Scaled Floats

/*  One-to-one MX kits, one lane per block: each block's partial is an exact integer for MXFP4, an
 *  exact F32 sum for MXFP6 and a rounded one for MXFP8, added to its lane as a wide sum: an F32 sum
 *  relative to two to the power of the lane's largest scale-code sum so far. */
#pragma region MX One To One

/** Lanes of two to the power of @p exponents_i32m4, each in [−126, 127]. */
NUMKONG_INLINE vfloat32m4_t nk_f32m4_powers_of_two_rvv_(vint32m4_t exponents_i32m4, nk_size_t count) {
    return __riscv_vreinterpret_v_i32m4_f32m4(
        __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(exponents_i32m4, 127, count), 23, count));
}

/** @p value times two to the power of @p exponent in three clamped steps, so only subnormal results
 *  round twice. */
NUMKONG_INLINE nk_f32_t nk_f32_times_power_of_two_rvv_(nk_f32_t value, nk_i32_t exponent) {
    exponent = exponent < -378 ? -378 : exponent > 381 ? 381 : exponent;
    for (int step = 0; step != 3; ++step) {
        nk_i32_t const part = exponent < -126 ? -126 : exponent > 127 ? 127 : exponent;
        value *= __riscv_vfmv_f_s_f32m4_f32(nk_f32m4_powers_of_two_rvv_(__riscv_vmv_s_x_i32m4(part, 1), 1));
        exponent -= part;
    }
    return value;
}

/** Adds the first @p count blocks' partials at the sums of their scale codes to the wide sums,
 *  rescaling each lane to the larger exponent by powers of two clamped at 2⁻¹²⁶, so each add rounds
 *  once: 0x00 codes zero their block, 0xFF codes make it NaN, and zero partials keep the exponent.
 *  Lanes past @p count stay as they are. */
NUMKONG_INLINE void nk_dot_ue8m0_flush_rvv_(vfloat32m4_t *sums_f32m4, vint32m4_t *exponents_i32m4,
                                            vfloat32m4_t partials_f32m4, vuint32m4_t a_scales_u32m4,
                                            vuint32m4_t b_scales_u32m4, nk_size_t count) {
    vbool8_t const zeroed_b8 = __riscv_vmor_mm_b8(__riscv_vmseq_vx_u32m4_b8(a_scales_u32m4, 0, count),
                                                  __riscv_vmseq_vx_u32m4_b8(b_scales_u32m4, 0, count), count);
    vbool8_t const undefined_b8 = __riscv_vmor_mm_b8(__riscv_vmseq_vx_u32m4_b8(a_scales_u32m4, 0xFF, count),
                                                     __riscv_vmseq_vx_u32m4_b8(b_scales_u32m4, 0xFF, count), count);
    partials_f32m4 = __riscv_vfmerge_vfm_f32m4(partials_f32m4, 0, zeroed_b8, count);
    partials_f32m4 = __riscv_vfmerge_vfm_f32m4(partials_f32m4, nk_f32_nan_(), undefined_b8, count);
    vint32m4_t const codes_i32m4 = __riscv_vreinterpret_v_u32m4_i32m4(
        __riscv_vadd_vv_u32m4(a_scales_u32m4, b_scales_u32m4, count));
    // An empty lane takes the block's exponent, so cancelled blocks never clamp later ones
    vint32m4_t const raised_i32m4 = __riscv_vmerge_vvm_i32m4(
        __riscv_vmax_vv_i32m4(*exponents_i32m4, codes_i32m4, count), codes_i32m4,
        __riscv_vmfeq_vf_f32m4_b8(*sums_f32m4, 0, count), count);
    vint32m4_t const top_i32m4 = __riscv_vmerge_vvm_i32m4(raised_i32m4, *exponents_i32m4,
                                                          __riscv_vmfeq_vf_f32m4_b8(partials_f32m4, 0, count), count);
    vfloat32m4_t const kept_f32m4 = __riscv_vfmul_vv_f32m4(
        *sums_f32m4,
        nk_f32m4_powers_of_two_rvv_(
            __riscv_vmax_vx_i32m4(
                __riscv_vmin_vx_i32m4(__riscv_vsub_vv_i32m4(*exponents_i32m4, top_i32m4, count), 0, count), -126,
                count),
            count),
        count);
    vfloat32m4_t const next_sums_f32m4 = __riscv_vfmacc_vv_f32m4(
        kept_f32m4, partials_f32m4,
        nk_f32m4_powers_of_two_rvv_(
            __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(__riscv_vsub_vv_i32m4(codes_i32m4, top_i32m4, count), 0, count),
                                  -126, count),
            count),
        count);
    *sums_f32m4 = __riscv_vmv_v_v_f32m4_tu(*sums_f32m4, next_sums_f32m4, count);
    *exponents_i32m4 = __riscv_vmv_v_v_i32m4_tu(*exponents_i32m4, top_i32m4, count);
}

/** The wide sums' lanes added by descending exponent level, so lanes that cancel exactly drop out
 *  before smaller ones join: returns the sum, and @p exponent gets the code sum less 254. */
NUMKONG_INLINE nk_f32_t nk_dot_ue8m0_reduce_rvv_(vfloat32m4_t sums_f32m4, vint32m4_t exponents_i32m4,
                                                 nk_i32_t *exponent) {
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4();
    vfloat32m1_t const zero_f32m1 = __riscv_vfmv_v_f_f32m1(0, 1);
    vint32m1_t const lowest_i32m1 = __riscv_vmv_v_x_i32m1(-1, 1);
    vbool8_t live_b8 = __riscv_vmfne_vf_f32m4_b8(sums_f32m4, 0, lanes);
    while (__riscv_vcpop_m_b8(live_b8, lanes)) {
        nk_i32_t const top = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m4_i32m1(
            __riscv_vmerge_vxm_i32m4(exponents_i32m4, -1, __riscv_vmnot_m_b8(live_b8, lanes), lanes), lowest_i32m1,
            lanes));
        vbool8_t const level_b8 = __riscv_vmand_mm_b8(live_b8, __riscv_vmseq_vx_i32m4_b8(exponents_i32m4, top, lanes),
                                                      lanes);
        vbool8_t const rest_b8 = __riscv_vmandn_mm_b8(live_b8, level_b8, lanes);
        nk_f32_t const level = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
            __riscv_vfmerge_vfm_f32m4(sums_f32m4, 0, __riscv_vmnot_m_b8(level_b8, lanes), lanes), zero_f32m1, lanes));
        if (level == 0 && __riscv_vcpop_m_b8(rest_b8, lanes)) {
            live_b8 = rest_b8;
            continue;
        }
        vfloat32m4_t const scaled_f32m4 = __riscv_vfmul_vv_f32m4(
            sums_f32m4,
            nk_f32m4_powers_of_two_rvv_(
                __riscv_vmax_vx_i32m4(
                    __riscv_vmin_vx_i32m4(__riscv_vsub_vx_i32m4(exponents_i32m4, top, lanes), 0, lanes), -126, lanes),
                lanes),
            lanes);
        nk_f32_t const rest = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
            __riscv_vfmerge_vfm_f32m4(scaled_f32m4, 0, __riscv_vmnot_m_b8(rest_b8, lanes), lanes), zero_f32m1, lanes));
        *exponent = top - 254;
        return level + rest;
    }
    *exponent = -254;
    return 0;
}

/** Adds the products of one element of every block, of both rows, to their dot and squares. */
NUMKONG_INLINE void nk_ue8m0_f32_products_rvv_(vfloat32m4_t a_f32m4, vfloat32m4_t b_f32m4, vfloat32m4_t *ab_f32m4,
                                               vfloat32m4_t *aa_f32m4, vfloat32m4_t *bb_f32m4, nk_size_t count) {
    *ab_f32m4 = __riscv_vfmacc_vv_f32m4(*ab_f32m4, a_f32m4, b_f32m4, count);
    *aa_f32m4 = __riscv_vfmacc_vv_f32m4(*aa_f32m4, a_f32m4, a_f32m4, count);
    *bb_f32m4 = __riscv_vfmacc_vv_f32m4(*bb_f32m4, b_f32m4, b_f32m4, count);
}

/**
 *  @brief One pass over two rows of @p n dimensions, one lane per block: their dot and both
 *      squared norms, each a sum with its power of two.
 *
 *  @note MXFP4 sums doubled codes exactly in i16 lanes, so its exponents drop by 2.
 */
NUMKONG_INLINE void nk_dot_mxfp4_with_norms_rvv_(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                 nk_f32_t *sums, nk_i32_t *exponents) {
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vint8m1_t const lut_i8m1 = __riscv_vle8_v_i8m1(lut_data, 16);
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t ab_sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes), aa_sums_f32m4 = ab_sums_f32m4;
    vfloat32m4_t bb_sums_f32m4 = ab_sums_f32m4;
    vint32m4_t ab_exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes), aa_exponents_i32m4 = ab_exponents_i32m4;
    vint32m4_t bb_exponents_i32m4 = ab_exponents_i32m4;
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vint16m2_t ab_i16m2 = __riscv_vmv_v_x_i16m2(0, count), aa_i16m2 = ab_i16m2, bb_i16m2 = ab_i16m2;
        for (nk_size_t offset = 0; offset != 16; ++offset)
            nk_nvfp4_byte_products_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 16 + offset, 16, count),
                                        __riscv_vlse8_v_u8m1(b_codes + block * 16 + offset, 16, count), lut_i8m1,
                                        &ab_i16m2, &aa_i16m2, &bb_i16m2, count);
        vfloat32m4_t const ab_f32m4 = __riscv_vfwcvt_f_x_v_f32m4(ab_i16m2, count);
        vfloat32m4_t const aa_f32m4 = __riscv_vfwcvt_f_x_v_f32m4(aa_i16m2, count);
        vfloat32m4_t const bb_f32m4 = __riscv_vfwcvt_f_x_v_f32m4(bb_i16m2, count);
        vuint32m4_t const a_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(a_scales + block, count), count);
        vuint32m4_t const b_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(b_scales + block, count), count);
        nk_dot_ue8m0_flush_rvv_(&ab_sums_f32m4, &ab_exponents_i32m4, ab_f32m4, a_scales_u32m4, b_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&aa_sums_f32m4, &aa_exponents_i32m4, aa_f32m4, a_scales_u32m4, a_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&bb_sums_f32m4, &bb_exponents_i32m4, bb_f32m4, b_scales_u32m4, b_scales_u32m4, count);
    }
    sums[0] = nk_dot_ue8m0_reduce_rvv_(ab_sums_f32m4, ab_exponents_i32m4, &exponents[0]);
    sums[1] = nk_dot_ue8m0_reduce_rvv_(aa_sums_f32m4, aa_exponents_i32m4, &exponents[1]);
    sums[2] = nk_dot_ue8m0_reduce_rvv_(bb_sums_f32m4, bb_exponents_i32m4, &exponents[2]);
    exponents[0] -= 2, exponents[1] -= 2, exponents[2] -= 2;
}

/** @copydoc nk_dot_mxfp4_with_norms_rvv_ */
NUMKONG_INLINE void nk_dot_mxfp6e2m3_with_norms_rvv_(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *sums, nk_i32_t *exponents) {
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t ab_sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes), aa_sums_f32m4 = ab_sums_f32m4;
    vfloat32m4_t bb_sums_f32m4 = ab_sums_f32m4;
    vint32m4_t ab_exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes), aa_exponents_i32m4 = ab_exponents_i32m4;
    vint32m4_t bb_exponents_i32m4 = ab_exponents_i32m4;
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t ab_f32m4 = __riscv_vfmv_v_f_f32m4(0, count), aa_f32m4 = ab_f32m4, bb_f32m4 = ab_f32m4;
        for (nk_size_t offset = 0; offset != 32; ++offset)
            nk_ue8m0_f32_products_rvv_(
                nk_e2m3m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 32 + offset, 32, count), count),
                nk_e2m3m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 32 + offset, 32, count), count),
                &ab_f32m4, &aa_f32m4, &bb_f32m4, count);
        vuint32m4_t const a_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(a_scales + block, count), count);
        vuint32m4_t const b_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(b_scales + block, count), count);
        nk_dot_ue8m0_flush_rvv_(&ab_sums_f32m4, &ab_exponents_i32m4, ab_f32m4, a_scales_u32m4, b_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&aa_sums_f32m4, &aa_exponents_i32m4, aa_f32m4, a_scales_u32m4, a_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&bb_sums_f32m4, &bb_exponents_i32m4, bb_f32m4, b_scales_u32m4, b_scales_u32m4, count);
    }
    sums[0] = nk_dot_ue8m0_reduce_rvv_(ab_sums_f32m4, ab_exponents_i32m4, &exponents[0]);
    sums[1] = nk_dot_ue8m0_reduce_rvv_(aa_sums_f32m4, aa_exponents_i32m4, &exponents[1]);
    sums[2] = nk_dot_ue8m0_reduce_rvv_(bb_sums_f32m4, bb_exponents_i32m4, &exponents[2]);
}

/** @copydoc nk_dot_mxfp4_with_norms_rvv_ */
NUMKONG_INLINE void nk_dot_mxfp6e3m2_with_norms_rvv_(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *sums, nk_i32_t *exponents) {
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t ab_sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes), aa_sums_f32m4 = ab_sums_f32m4;
    vfloat32m4_t bb_sums_f32m4 = ab_sums_f32m4;
    vint32m4_t ab_exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes), aa_exponents_i32m4 = ab_exponents_i32m4;
    vint32m4_t bb_exponents_i32m4 = ab_exponents_i32m4;
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t ab_f32m4 = __riscv_vfmv_v_f_f32m4(0, count), aa_f32m4 = ab_f32m4, bb_f32m4 = ab_f32m4;
        for (nk_size_t offset = 0; offset != 32; ++offset)
            nk_ue8m0_f32_products_rvv_(
                nk_e3m2m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 32 + offset, 32, count), count),
                nk_e3m2m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 32 + offset, 32, count), count),
                &ab_f32m4, &aa_f32m4, &bb_f32m4, count);
        vuint32m4_t const a_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(a_scales + block, count), count);
        vuint32m4_t const b_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(b_scales + block, count), count);
        nk_dot_ue8m0_flush_rvv_(&ab_sums_f32m4, &ab_exponents_i32m4, ab_f32m4, a_scales_u32m4, b_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&aa_sums_f32m4, &aa_exponents_i32m4, aa_f32m4, a_scales_u32m4, a_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&bb_sums_f32m4, &bb_exponents_i32m4, bb_f32m4, b_scales_u32m4, b_scales_u32m4, count);
    }
    sums[0] = nk_dot_ue8m0_reduce_rvv_(ab_sums_f32m4, ab_exponents_i32m4, &exponents[0]);
    sums[1] = nk_dot_ue8m0_reduce_rvv_(aa_sums_f32m4, aa_exponents_i32m4, &exponents[1]);
    sums[2] = nk_dot_ue8m0_reduce_rvv_(bb_sums_f32m4, bb_exponents_i32m4, &exponents[2]);
}

/** @copydoc nk_dot_mxfp4_with_norms_rvv_ */
NUMKONG_INLINE void nk_dot_mxfp8e4m3_with_norms_rvv_(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *sums, nk_i32_t *exponents) {
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t ab_sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes), aa_sums_f32m4 = ab_sums_f32m4;
    vfloat32m4_t bb_sums_f32m4 = ab_sums_f32m4;
    vint32m4_t ab_exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes), aa_exponents_i32m4 = ab_exponents_i32m4;
    vint32m4_t bb_exponents_i32m4 = ab_exponents_i32m4;
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t ab_f32m4 = __riscv_vfmv_v_f_f32m4(0, count), aa_f32m4 = ab_f32m4, bb_f32m4 = ab_f32m4;
        for (nk_size_t offset = 0; offset != 32; ++offset)
            nk_ue8m0_f32_products_rvv_(
                nk_e4m3m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 32 + offset, 32, count), count),
                nk_e4m3m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 32 + offset, 32, count), count),
                &ab_f32m4, &aa_f32m4, &bb_f32m4, count);
        vuint32m4_t const a_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(a_scales + block, count), count);
        vuint32m4_t const b_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(b_scales + block, count), count);
        nk_dot_ue8m0_flush_rvv_(&ab_sums_f32m4, &ab_exponents_i32m4, ab_f32m4, a_scales_u32m4, b_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&aa_sums_f32m4, &aa_exponents_i32m4, aa_f32m4, a_scales_u32m4, a_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&bb_sums_f32m4, &bb_exponents_i32m4, bb_f32m4, b_scales_u32m4, b_scales_u32m4, count);
    }
    sums[0] = nk_dot_ue8m0_reduce_rvv_(ab_sums_f32m4, ab_exponents_i32m4, &exponents[0]);
    sums[1] = nk_dot_ue8m0_reduce_rvv_(aa_sums_f32m4, aa_exponents_i32m4, &exponents[1]);
    sums[2] = nk_dot_ue8m0_reduce_rvv_(bb_sums_f32m4, bb_exponents_i32m4, &exponents[2]);
}

/** @copydoc nk_dot_mxfp4_with_norms_rvv_ */
NUMKONG_INLINE void nk_dot_mxfp8e5m2_with_norms_rvv_(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *sums, nk_i32_t *exponents) {
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t ab_sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes), aa_sums_f32m4 = ab_sums_f32m4;
    vfloat32m4_t bb_sums_f32m4 = ab_sums_f32m4;
    vint32m4_t ab_exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes), aa_exponents_i32m4 = ab_exponents_i32m4;
    vint32m4_t bb_exponents_i32m4 = ab_exponents_i32m4;
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t ab_f32m4 = __riscv_vfmv_v_f_f32m4(0, count), aa_f32m4 = ab_f32m4, bb_f32m4 = ab_f32m4;
        for (nk_size_t offset = 0; offset != 32; ++offset)
            nk_ue8m0_f32_products_rvv_(
                nk_e5m2m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 32 + offset, 32, count), count),
                nk_e5m2m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 32 + offset, 32, count), count),
                &ab_f32m4, &aa_f32m4, &bb_f32m4, count);
        vuint32m4_t const a_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(a_scales + block, count), count);
        vuint32m4_t const b_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(b_scales + block, count), count);
        nk_dot_ue8m0_flush_rvv_(&ab_sums_f32m4, &ab_exponents_i32m4, ab_f32m4, a_scales_u32m4, b_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&aa_sums_f32m4, &aa_exponents_i32m4, aa_f32m4, a_scales_u32m4, a_scales_u32m4, count);
        nk_dot_ue8m0_flush_rvv_(&bb_sums_f32m4, &bb_exponents_i32m4, bb_f32m4, b_scales_u32m4, b_scales_u32m4, count);
    }
    sums[0] = nk_dot_ue8m0_reduce_rvv_(ab_sums_f32m4, ab_exponents_i32m4, &exponents[0]);
    sums[1] = nk_dot_ue8m0_reduce_rvv_(aa_sums_f32m4, aa_exponents_i32m4, &exponents[1]);
    sums[2] = nk_dot_ue8m0_reduce_rvv_(bb_sums_f32m4, bb_exponents_i32m4, &exponents[2]);
}

/** Adds one element of every block of both rows, aligned by @p a_factors_f32m4 and
 *  @p b_factors_f32m4, to the blocks' sums of squared differences: each difference subtracts
 *  before it rounds. */
NUMKONG_INLINE vfloat32m4_t nk_ue8m0_f32_squared_differences_rvv_(vfloat32m4_t squares_f32m4, vfloat32m4_t a_f32m4,
                                                                  vfloat32m4_t b_f32m4, vfloat32m4_t a_factors_f32m4,
                                                                  vfloat32m4_t b_factors_f32m4, nk_size_t count) {
    vfloat32m4_t const difference_f32m4 = __riscv_vfnmsac_vv_f32m4(
        __riscv_vfmul_vv_f32m4(a_f32m4, a_factors_f32m4, count), b_factors_f32m4, b_f32m4, count);
    return __riscv_vfmacc_vv_f32m4(squares_f32m4, difference_f32m4, difference_f32m4, count);
}

/** Loads @p count scale codes of both rows and returns their lane-wise larger code: each factor
 *  output gets two to the power of its own code less the larger one. */
NUMKONG_INLINE vuint32m4_t nk_ue8m0_alignment_factors_rvv_(nk_u8_t const *a_scales, nk_u8_t const *b_scales,
                                                           nk_size_t count, vfloat32m4_t *a_factors_f32m4,
                                                           vfloat32m4_t *b_factors_f32m4) {
    vuint32m4_t const a_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(a_scales, count), count);
    vuint32m4_t const b_scales_u32m4 = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(b_scales, count), count);
    vuint32m4_t const larger_u32m4 = __riscv_vmaxu_vv_u32m4(a_scales_u32m4, b_scales_u32m4, count);
    vint32m4_t const larger_i32m4 = __riscv_vreinterpret_v_u32m4_i32m4(larger_u32m4);
    // A 0x00 scale reads its block as zeros; shifts past 2⁻¹²⁶ clamp
    *a_factors_f32m4 = __riscv_vfmerge_vfm_f32m4(
        nk_f32m4_powers_of_two_rvv_(
            __riscv_vmax_vx_i32m4(
                __riscv_vsub_vv_i32m4(__riscv_vreinterpret_v_u32m4_i32m4(a_scales_u32m4), larger_i32m4, count), -126,
                count),
            count),
        0, __riscv_vmseq_vx_u32m4_b8(a_scales_u32m4, 0, count), count);
    *b_factors_f32m4 = __riscv_vfmerge_vfm_f32m4(
        nk_f32m4_powers_of_two_rvv_(
            __riscv_vmax_vx_i32m4(
                __riscv_vsub_vv_i32m4(__riscv_vreinterpret_v_u32m4_i32m4(b_scales_u32m4), larger_i32m4, count), -126,
                count),
            count),
        0, __riscv_vmseq_vx_u32m4_b8(b_scales_u32m4, 0, count), count);
    return larger_u32m4;
}

/**
 *  @brief The squared differences of two rows, one lane per block: each lane's blocks align to its
 *      larger scale code before subtracting. Returns the sum and sets @p exponent to its power of
 *      two, which is even.
 *
 *  @note MXFP4 widens doubled codes, so its exponent drops by 2.
 */
NUMKONG_INLINE nk_f32_t nk_mxfp4_squared_differences_rvv_(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b,
                                                          nk_size_t n, nk_i32_t *exponent) {
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vint8m1_t const lut_i8m1 = __riscv_vle8_v_i8m1(lut_data, 16);
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes);
    vint32m4_t exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes);
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t a_factors_f32m4, b_factors_f32m4;
        vuint32m4_t const larger_u32m4 = nk_ue8m0_alignment_factors_rvv_(a_scales + block, b_scales + block, count,
                                                                         &a_factors_f32m4, &b_factors_f32m4);
        vfloat32m4_t squares_f32m4 = __riscv_vfmv_v_f_f32m4(0, count);
        for (nk_size_t offset = 0; offset != 16; ++offset) {
            vint8m1_t a_low_i8m1, a_high_i8m1, b_low_i8m1, b_high_i8m1;
            nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 16 + offset, 16, count), lut_i8m1,
                                     &a_low_i8m1, &a_high_i8m1, count);
            nk_e2m1m1_to_i8m1x2_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 16 + offset, 16, count), lut_i8m1,
                                     &b_low_i8m1, &b_high_i8m1, count);
            squares_f32m4 = nk_ue8m0_f32_squared_differences_rvv_(
                squares_f32m4, __riscv_vfwcvt_f_x_v_f32m4(__riscv_vsext_vf2_i16m2(a_low_i8m1, count), count),
                __riscv_vfwcvt_f_x_v_f32m4(__riscv_vsext_vf2_i16m2(b_low_i8m1, count), count), a_factors_f32m4,
                b_factors_f32m4, count);
            squares_f32m4 = nk_ue8m0_f32_squared_differences_rvv_(
                squares_f32m4, __riscv_vfwcvt_f_x_v_f32m4(__riscv_vsext_vf2_i16m2(a_high_i8m1, count), count),
                __riscv_vfwcvt_f_x_v_f32m4(__riscv_vsext_vf2_i16m2(b_high_i8m1, count), count), a_factors_f32m4,
                b_factors_f32m4, count);
        }
        nk_dot_ue8m0_flush_rvv_(&sums_f32m4, &exponents_i32m4, squares_f32m4, larger_u32m4, larger_u32m4, count);
    }
    nk_f32_t const sum = nk_dot_ue8m0_reduce_rvv_(sums_f32m4, exponents_i32m4, exponent);
    *exponent -= 2;
    return sum;
}

/** @copydoc nk_mxfp4_squared_differences_rvv_ */
NUMKONG_INLINE nk_f32_t nk_mxfp6e2m3_squared_differences_rvv_(nk_mxfp6e2m3_cref_t const *a,
                                                              nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                                              nk_i32_t *exponent) {
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes);
    vint32m4_t exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes);
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t a_factors_f32m4, b_factors_f32m4;
        vuint32m4_t const larger_u32m4 = nk_ue8m0_alignment_factors_rvv_(a_scales + block, b_scales + block, count,
                                                                         &a_factors_f32m4, &b_factors_f32m4);
        vfloat32m4_t squares_f32m4 = __riscv_vfmv_v_f_f32m4(0, count);
        for (nk_size_t offset = 0; offset != 32; ++offset)
            squares_f32m4 = nk_ue8m0_f32_squared_differences_rvv_(
                squares_f32m4,
                nk_e2m3m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 32 + offset, 32, count), count),
                nk_e2m3m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 32 + offset, 32, count), count),
                a_factors_f32m4, b_factors_f32m4, count);
        nk_dot_ue8m0_flush_rvv_(&sums_f32m4, &exponents_i32m4, squares_f32m4, larger_u32m4, larger_u32m4, count);
    }
    return nk_dot_ue8m0_reduce_rvv_(sums_f32m4, exponents_i32m4, exponent);
}

/** @copydoc nk_mxfp4_squared_differences_rvv_ */
NUMKONG_INLINE nk_f32_t nk_mxfp6e3m2_squared_differences_rvv_(nk_mxfp6e3m2_cref_t const *a,
                                                              nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                                              nk_i32_t *exponent) {
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes);
    vint32m4_t exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes);
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t a_factors_f32m4, b_factors_f32m4;
        vuint32m4_t const larger_u32m4 = nk_ue8m0_alignment_factors_rvv_(a_scales + block, b_scales + block, count,
                                                                         &a_factors_f32m4, &b_factors_f32m4);
        vfloat32m4_t squares_f32m4 = __riscv_vfmv_v_f_f32m4(0, count);
        for (nk_size_t offset = 0; offset != 32; ++offset)
            squares_f32m4 = nk_ue8m0_f32_squared_differences_rvv_(
                squares_f32m4,
                nk_e3m2m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 32 + offset, 32, count), count),
                nk_e3m2m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 32 + offset, 32, count), count),
                a_factors_f32m4, b_factors_f32m4, count);
        nk_dot_ue8m0_flush_rvv_(&sums_f32m4, &exponents_i32m4, squares_f32m4, larger_u32m4, larger_u32m4, count);
    }
    return nk_dot_ue8m0_reduce_rvv_(sums_f32m4, exponents_i32m4, exponent);
}

/** @copydoc nk_mxfp4_squared_differences_rvv_ */
NUMKONG_INLINE nk_f32_t nk_mxfp8e4m3_squared_differences_rvv_(nk_mxfp8e4m3_cref_t const *a,
                                                              nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                                              nk_i32_t *exponent) {
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes);
    vint32m4_t exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes);
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t a_factors_f32m4, b_factors_f32m4;
        vuint32m4_t const larger_u32m4 = nk_ue8m0_alignment_factors_rvv_(a_scales + block, b_scales + block, count,
                                                                         &a_factors_f32m4, &b_factors_f32m4);
        vfloat32m4_t squares_f32m4 = __riscv_vfmv_v_f_f32m4(0, count);
        for (nk_size_t offset = 0; offset != 32; ++offset)
            squares_f32m4 = nk_ue8m0_f32_squared_differences_rvv_(
                squares_f32m4,
                nk_e4m3m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 32 + offset, 32, count), count),
                nk_e4m3m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 32 + offset, 32, count), count),
                a_factors_f32m4, b_factors_f32m4, count);
        nk_dot_ue8m0_flush_rvv_(&sums_f32m4, &exponents_i32m4, squares_f32m4, larger_u32m4, larger_u32m4, count);
    }
    return nk_dot_ue8m0_reduce_rvv_(sums_f32m4, exponents_i32m4, exponent);
}

/** @copydoc nk_mxfp4_squared_differences_rvv_ */
NUMKONG_INLINE nk_f32_t nk_mxfp8e5m2_squared_differences_rvv_(nk_mxfp8e5m2_cref_t const *a,
                                                              nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                                              nk_i32_t *exponent) {
    nk_u8_t const *a_codes = (nk_u8_t const *)a->elements, *b_codes = (nk_u8_t const *)b->elements;
    nk_u8_t const *a_scales = (nk_u8_t const *)a->scales, *b_scales = (nk_u8_t const *)b->scales;
    nk_size_t const lanes = __riscv_vsetvlmax_e32m4(), blocks = n / 32;
    vfloat32m4_t sums_f32m4 = __riscv_vfmv_v_f_f32m4(0, lanes);
    vint32m4_t exponents_i32m4 = __riscv_vmv_v_x_i32m4(0, lanes);
    for (nk_size_t count, block = 0; block < blocks; block += count) {
        count = __riscv_vsetvl_e8m1(blocks - block);
        vfloat32m4_t a_factors_f32m4, b_factors_f32m4;
        vuint32m4_t const larger_u32m4 = nk_ue8m0_alignment_factors_rvv_(a_scales + block, b_scales + block, count,
                                                                         &a_factors_f32m4, &b_factors_f32m4);
        vfloat32m4_t squares_f32m4 = __riscv_vfmv_v_f_f32m4(0, count);
        for (nk_size_t offset = 0; offset != 32; ++offset)
            squares_f32m4 = nk_ue8m0_f32_squared_differences_rvv_(
                squares_f32m4,
                nk_e5m2m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(a_codes + block * 32 + offset, 32, count), count),
                nk_e5m2m1_to_f32m4_rvv_(__riscv_vlse8_v_u8m1(b_codes + block * 32 + offset, 32, count), count),
                a_factors_f32m4, b_factors_f32m4, count);
        nk_dot_ue8m0_flush_rvv_(&sums_f32m4, &exponents_i32m4, squares_f32m4, larger_u32m4, larger_u32m4, count);
    }
    return nk_dot_ue8m0_reduce_rvv_(sums_f32m4, exponents_i32m4, exponent);
}

#pragma endregion MX One To One

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_i8_rvv(nk_i8_t const *a_scalars, nk_i8_t const *b_scalars, nk_size_t count_scalars,
                                      nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vint32m4_t sum_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(count_scalars);
        vint8m1_t a_i8m1 = __riscv_vle8_v_i8m1(a_scalars, vector_length);
        vint8m1_t b_i8m1 = __riscv_vle8_v_i8m1(b_scalars, vector_length);
        // Widening multiply: i8 ⨯ i8 → i16
        vint16m2_t ab_i16m2 = __riscv_vwmul_vv_i16m2(a_i8m1, b_i8m1, vector_length);
        // Per-lane widening accumulate: i32 += i16
        sum_i32m4 = __riscv_vwadd_wv_i32m4_tu(sum_i32m4, sum_i32m4, ab_i16m2, vector_length);
    }
    // Single horizontal reduction at the end
    vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, max_vector_length);
    *result = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(sum_i32m4, zero_i32m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u8_rvv(nk_u8_t const *a_scalars, nk_u8_t const *b_scalars, nk_size_t count_scalars,
                                      nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vuint32m4_t sum_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(count_scalars);
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1(a_scalars, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1(b_scalars, vector_length);
        // Widening multiply: u8 ⨯ u8 → u16
        vuint16m2_t ab_u16m2 = __riscv_vwmulu_vv_u16m2(a_u8m1, b_u8m1, vector_length);
        // Per-lane widening accumulate: u32 += u16
        sum_u32m4 = __riscv_vwaddu_wv_u32m4_tu(sum_u32m4, sum_u32m4, ab_u16m2, vector_length);
    }
    // Single horizontal reduction at the end
    vuint32m1_t zero_u32m1 = __riscv_vmv_v_x_u32m1(0, max_vector_length);
    *result = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m4_u32m1(sum_u32m4, zero_u32m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f32_rvv(nk_f32_t const *a_scalars, nk_f32_t const *b_scalars, nk_size_t count_scalars,
                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m2();
    vfloat64m2_t sum_f64m2 = __riscv_vfmv_v_f_f64m2(0.0, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e32m1(count_scalars);
        vfloat32m1_t a_f32m1 = __riscv_vle32_v_f32m1(a_scalars, vector_length);
        vfloat32m1_t b_f32m1 = __riscv_vle32_v_f32m1(b_scalars, vector_length);
        // Widening FMA: f64 += f32 ⨯ f32, per-lane accumulation
        sum_f64m2 = __riscv_vfwmacc_vv_f64m2_tu(sum_f64m2, a_f32m1, b_f32m1, vector_length);
    }
    // Single horizontal reduction at the end
    vfloat64m1_t zero_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    *result = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m2_f64m1(sum_f64m2, zero_f64m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64_rvv(nk_f64_t const *a_scalars, nk_f64_t const *b_scalars, nk_size_t count_scalars,
                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    *result = nk_dot2_f64_rvv_(a_scalars, b_scalars, count_scalars);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f16_rvv(nk_f16_t const *a_scalars, nk_f16_t const *b_scalars, nk_size_t count_scalars,
                                       nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t sum_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(count_scalars);

        // Load f16 as u16 bits and convert to f32 via helper
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a_scalars, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)b_scalars, vector_length);
        vfloat32m2_t a_f32m2 = nk_f16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        vfloat32m2_t b_f32m2 = nk_f16m1_to_f32m2_rvv_(b_u16m1, vector_length);

        // Per-lane FMA accumulation
        sum_f32m2 = __riscv_vfmacc_vv_f32m2_tu(sum_f32m2, a_f32m2, b_f32m2, vector_length);
    }
    // Single horizontal reduction at the end
    vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, max_vector_length);
    *result = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sum_f32m2, zero_f32m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_bf16_rvv(nk_bf16_t const *a_scalars, nk_bf16_t const *b_scalars, nk_size_t count_scalars,
                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t sum_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e16m1(count_scalars);

        // Load bf16 as u16 and convert to f32 via helper
        vuint16m1_t a_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)a_scalars, vector_length);
        vuint16m1_t b_u16m1 = __riscv_vle16_v_u16m1((nk_u16_t const *)b_scalars, vector_length);
        vfloat32m2_t a_f32m2 = nk_bf16m1_to_f32m2_rvv_(a_u16m1, vector_length);
        vfloat32m2_t b_f32m2 = nk_bf16m1_to_f32m2_rvv_(b_u16m1, vector_length);

        // Per-lane FMA accumulation
        sum_f32m2 = __riscv_vfmacc_vv_f32m2_tu(sum_f32m2, a_f32m2, b_f32m2, vector_length);
    }
    // Single horizontal reduction at the end
    vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, max_vector_length);
    *result = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sum_f32m2, zero_f32m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e4m3_rvv(nk_e4m3_t const *a_scalars, nk_e4m3_t const *b_scalars, nk_size_t count_scalars,
                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t sum_f32m4 = __riscv_vfmv_v_f_f32m4(0.0f, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(count_scalars);

        // Load e4m3 as u8 and convert to f32 via helper
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a_scalars, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b_scalars, vector_length);
        vfloat32m4_t a_f32m4 = nk_e4m3m1_to_f32m4_rvv_(a_u8m1, vector_length);
        vfloat32m4_t b_f32m4 = nk_e4m3m1_to_f32m4_rvv_(b_u8m1, vector_length);

        // Per-lane FMA accumulation
        sum_f32m4 = __riscv_vfmacc_vv_f32m4_tu(sum_f32m4, a_f32m4, b_f32m4, vector_length);
    }
    // Single horizontal reduction at the end
    vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, max_vector_length);
    *result = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum_f32m4, zero_f32m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_rvv(nk_e5m2_t const *a_scalars, nk_e5m2_t const *b_scalars, nk_size_t count_scalars,
                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t sum_f32m4 = __riscv_vfmv_v_f_f32m4(0.0f, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(count_scalars);

        // Load e5m2 as u8 and convert to f32 via helper
        vuint8m1_t a_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a_scalars, vector_length);
        vuint8m1_t b_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b_scalars, vector_length);
        vfloat32m4_t a_f32m4 = nk_e5m2m1_to_f32m4_rvv_(a_u8m1, vector_length);
        vfloat32m4_t b_f32m4 = nk_e5m2m1_to_f32m4_rvv_(b_u8m1, vector_length);

        // Per-lane FMA accumulation
        sum_f32m4 = __riscv_vfmacc_vv_f32m4_tu(sum_f32m4, a_f32m4, b_f32m4, vector_length);
    }
    // Single horizontal reduction at the end
    vfloat32m1_t zero_f32m1 = __riscv_vfmv_v_f_f32m1(0.0f, max_vector_length);
    *result = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum_f32m4, zero_f32m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e2m3_rvv(nk_e2m3_t const *a_scalars, nk_e2m3_t const *b_scalars, nk_size_t count_scalars,
                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Integer dot product for e2m3 using byte gather LUT + widening multiply.
    // Every e2m3 value × 16 is an exact integer in [-120, +120].
    // Result = i32_dot / 256.0f (exact, no rounding error).
    static nk_u8_t const lut_magnitude[32] = {0,  2,  4,  6,  8,  10, 12, 14, 16, 18, 20, 22, 24, 26,  28,  30,
                                              32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120};

    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vint32m4_t sum_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(count_scalars);
        vuint8m1_t a_e2m3_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a_scalars, vector_length);
        vuint8m1_t b_e2m3_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b_scalars, vector_length);

        // Magnitude extraction + byte gather LUT
        vuint8m1_t a_magnitude_u8m1 = __riscv_vand_vx_u8m1(a_e2m3_u8m1, 0x1F, vector_length);
        vuint8m1_t b_magnitude_u8m1 = __riscv_vand_vx_u8m1(b_e2m3_u8m1, 0x1F, vector_length);
        vuint8m1_t a_unsigned_u8m1 = __riscv_vluxei8_v_u8m1(lut_magnitude, a_magnitude_u8m1, vector_length);
        vuint8m1_t b_unsigned_u8m1 = __riscv_vluxei8_v_u8m1(lut_magnitude, b_magnitude_u8m1, vector_length);

        // Combined sign + conditional negate
        vuint8m1_t sign_combined_u8m1 = __riscv_vand_vx_u8m1(
            __riscv_vxor_vv_u8m1(a_e2m3_u8m1, b_e2m3_u8m1, vector_length), 0x20, vector_length);
        vbool8_t negate_mask_b8 = __riscv_vmsne_vx_u8m1_b8(sign_combined_u8m1, 0, vector_length);
        vint8m1_t b_positive_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(b_unsigned_u8m1);
        vint8m1_t b_negated_i8m1 = __riscv_vneg_v_i8m1(b_positive_i8m1, vector_length);
        vint8m1_t b_signed_i8m1 = __riscv_vmerge_vvm_i8m1(b_positive_i8m1, b_negated_i8m1, negate_mask_b8,
                                                          vector_length);

        // Widening multiply: i8 × i8 → i16, then accumulate: i32 += i16
        vint8m1_t a_signed_i8m1 = __riscv_vreinterpret_v_u8m1_i8m1(a_unsigned_u8m1);
        vint16m2_t products_i16m2 = __riscv_vwmul_vv_i16m2(a_signed_i8m1, b_signed_i8m1, vector_length);
        sum_i32m4 = __riscv_vwadd_wv_i32m4_tu(sum_i32m4, sum_i32m4, products_i16m2, vector_length);
    }
    vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, max_vector_length);
    nk_i32_t sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(sum_i32m4, zero_i32m1, max_vector_length));
    *result = (nk_f32_t)sum / 256.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e2m1_rvv(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Every e2m1 value × 2 is an exact integer in [-12, +12]; `n` counts nibbles.
    static nk_i8_t const lut_doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    nk_u8_t const *a_bytes = (nk_u8_t const *)a, *b_bytes = (nk_u8_t const *)b;
    nk_size_t const full_bytes = n / NUMKONG_NIBBLES_PER_BYTE;

    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vint32m4_t sum_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
    for (nk_size_t vector_length, offset = 0; offset < full_bytes; offset += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(full_bytes - offset);
        vuint8m1_t a_packed_u8m1 = __riscv_vle8_v_u8m1(a_bytes + offset, vector_length);
        vuint8m1_t b_packed_u8m1 = __riscv_vle8_v_u8m1(b_bytes + offset, vector_length);

        vint8m1_t a_high_i8m1 = __riscv_vluxei8_v_i8m1(
            lut_doubled, __riscv_vsrl_vx_u8m1(a_packed_u8m1, 4, vector_length), vector_length);
        vint8m1_t b_high_i8m1 = __riscv_vluxei8_v_i8m1(
            lut_doubled, __riscv_vsrl_vx_u8m1(b_packed_u8m1, 4, vector_length), vector_length);
        vint8m1_t a_low_i8m1 = __riscv_vluxei8_v_i8m1(
            lut_doubled, __riscv_vand_vx_u8m1(a_packed_u8m1, 0x0F, vector_length), vector_length);
        vint8m1_t b_low_i8m1 = __riscv_vluxei8_v_i8m1(
            lut_doubled, __riscv_vand_vx_u8m1(b_packed_u8m1, 0x0F, vector_length), vector_length);

        vint16m2_t high_i16m2 = __riscv_vwmul_vv_i16m2(a_high_i8m1, b_high_i8m1, vector_length);
        vint16m2_t low_i16m2 = __riscv_vwmul_vv_i16m2(a_low_i8m1, b_low_i8m1, vector_length);
        sum_i32m4 = __riscv_vwadd_wv_i32m4_tu(sum_i32m4, sum_i32m4, high_i16m2, vector_length);
        sum_i32m4 = __riscv_vwadd_wv_i32m4_tu(sum_i32m4, sum_i32m4, low_i16m2, vector_length);
    }
    vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, max_vector_length);
    nk_i32_t sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(sum_i32m4, zero_i32m1, max_vector_length));
    *result = (nk_f32_t)sum * 0.25f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_e3m2_rvv(nk_e3m2_t const *a_scalars, nk_e3m2_t const *b_scalars, nk_size_t count_scalars,
                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Integer dot product for e3m2 using i16 gather LUT + widening multiply.
    // Every e3m2 value × 16 is an exact integer, but magnitudes reach 448, requiring i16.
    // Result = i32_dot / 256.0f (exact, no rounding error).
    static nk_u16_t const lut_magnitude[32] = {0,  1,  2,  3,  4,  5,  6,  7,   8,   10,  12,  14,  16,  20,  24,  28,
                                               32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448};

    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vint32m4_t sum_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
    for (nk_size_t vector_length; count_scalars > 0;
         count_scalars -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(count_scalars);
        vuint8m1_t a_e3m2_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a_scalars, vector_length);
        vuint8m1_t b_e3m2_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b_scalars, vector_length);

        // Magnitude extraction: lower 5 bits as u16 byte offsets for gather
        vuint8m1_t a_mag_u8m1 = __riscv_vand_vx_u8m1(a_e3m2_u8m1, 0x1F, vector_length);
        vuint8m1_t b_mag_u8m1 = __riscv_vand_vx_u8m1(b_e3m2_u8m1, 0x1F, vector_length);
        vuint16m2_t a_index_u16m2 = __riscv_vzext_vf2_u16m2(a_mag_u8m1, vector_length);
        vuint16m2_t b_index_u16m2 = __riscv_vzext_vf2_u16m2(b_mag_u8m1, vector_length);

        // Gather from i16 LUT: byte offsets = index × 2
        vuint16m2_t a_byte_offsets_u16m2 = __riscv_vsll_vx_u16m2(a_index_u16m2, 1, vector_length);
        vuint16m2_t b_byte_offsets_u16m2 = __riscv_vsll_vx_u16m2(b_index_u16m2, 1, vector_length);
        vuint16m2_t a_unsigned_u16m2 = __riscv_vluxei16_v_u16m2(lut_magnitude, a_byte_offsets_u16m2, vector_length);
        vuint16m2_t b_unsigned_u16m2 = __riscv_vluxei16_v_u16m2(lut_magnitude, b_byte_offsets_u16m2, vector_length);

        // Extract sign bits and apply conditional negate
        vuint8m1_t a_sign_u8m1 = __riscv_vand_vx_u8m1(a_e3m2_u8m1, 0x20, vector_length);
        vuint8m1_t b_sign_u8m1 = __riscv_vand_vx_u8m1(b_e3m2_u8m1, 0x20, vector_length);
        vbool8_t a_negate_b8 = __riscv_vmsne_vx_u8m1_b8(a_sign_u8m1, 0, vector_length);
        vbool8_t b_negate_b8 = __riscv_vmsne_vx_u8m1_b8(b_sign_u8m1, 0, vector_length);

        vint16m2_t a_signed_i16m2 = __riscv_vreinterpret_v_u16m2_i16m2(a_unsigned_u16m2);
        a_signed_i16m2 = __riscv_vneg_v_i16m2_mu(a_negate_b8, a_signed_i16m2, a_signed_i16m2, vector_length);

        vint16m2_t b_signed_i16m2 = __riscv_vreinterpret_v_u16m2_i16m2(b_unsigned_u16m2);
        b_signed_i16m2 = __riscv_vneg_v_i16m2_mu(b_negate_b8, b_signed_i16m2, b_signed_i16m2, vector_length);

        // Widening multiply-accumulate: i16 × i16 → i32
        sum_i32m4 = __riscv_vwmacc_vv_i32m4_tu(sum_i32m4, a_signed_i16m2, b_signed_i16m2, vector_length);
    }
    vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, max_vector_length);
    nk_i32_t sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(sum_i32m4, zero_i32m1, max_vector_length));
    *result = (nk_f32_t)sum / 256.0f;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_i4_rvv(nk_i4x2_t const *a_scalars, nk_i4x2_t const *b_scalars,
                                      nk_size_t count_dimensions, nk_i32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_full_bytes = count_dimensions / NUMKONG_NIBBLES_PER_BYTE;

    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vint32m4_t sum_i32m4 = __riscv_vmv_v_x_i32m4(0, max_vector_length);
    for (nk_size_t vector_length; n_full_bytes > 0;
         n_full_bytes -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n_full_bytes);

        vuint8m1_t a_packed_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a_scalars, vector_length);
        vuint8m1_t b_packed_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b_scalars, vector_length);

        vuint8m1_t a_high_u8m1 = __riscv_vsrl_vx_u8m1(a_packed_u8m1, 4, vector_length);
        vuint8m1_t b_high_u8m1 = __riscv_vsrl_vx_u8m1(b_packed_u8m1, 4, vector_length);
        vuint8m1_t a_low_u8m1 = __riscv_vand_vx_u8m1(a_packed_u8m1, 0x0F, vector_length);
        vuint8m1_t b_low_u8m1 = __riscv_vand_vx_u8m1(b_packed_u8m1, 0x0F, vector_length);

        // Sign extend 4-bit to 8-bit: (x ^ 8) - 8
        vint8m1_t a_high_i8m1 = __riscv_vsub_vx_i8m1(
            __riscv_vxor_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(a_high_u8m1), 8, vector_length), 8, vector_length);
        vint8m1_t b_high_i8m1 = __riscv_vsub_vx_i8m1(
            __riscv_vxor_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(b_high_u8m1), 8, vector_length), 8, vector_length);
        vint8m1_t a_low_i8m1 = __riscv_vsub_vx_i8m1(
            __riscv_vxor_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(a_low_u8m1), 8, vector_length), 8, vector_length);
        vint8m1_t b_low_i8m1 = __riscv_vsub_vx_i8m1(
            __riscv_vxor_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(b_low_u8m1), 8, vector_length), 8, vector_length);

        // Widening multiply: i8 ⨯ i8 → i16
        vint16m2_t ab_high_i16m2 = __riscv_vwmul_vv_i16m2(a_high_i8m1, b_high_i8m1, vector_length);
        vint16m2_t ab_low_i16m2 = __riscv_vwmul_vv_i16m2(a_low_i8m1, b_low_i8m1, vector_length);

        // Per-lane widening accumulate: i32 += i16
        sum_i32m4 = __riscv_vwadd_wv_i32m4_tu(sum_i32m4, sum_i32m4, ab_high_i16m2, vector_length);
        sum_i32m4 = __riscv_vwadd_wv_i32m4_tu(sum_i32m4, sum_i32m4, ab_low_i16m2, vector_length);
    }
    // Single horizontal reduction at the end
    vint32m1_t zero_i32m1 = __riscv_vmv_v_x_i32m1(0, max_vector_length);
    *result = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(sum_i32m4, zero_i32m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u4_rvv(nk_u4x2_t const *a_scalars, nk_u4x2_t const *b_scalars,
                                      nk_size_t count_dimensions, nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_full_bytes = count_dimensions / NUMKONG_NIBBLES_PER_BYTE;

    nk_size_t max_vector_length = __riscv_vsetvlmax_e32m4();
    vuint32m4_t sum_u32m4 = __riscv_vmv_v_x_u32m4(0, max_vector_length);
    for (nk_size_t vector_length; n_full_bytes > 0;
         n_full_bytes -= vector_length, a_scalars += vector_length, b_scalars += vector_length) {
        vector_length = __riscv_vsetvl_e8m1(n_full_bytes);

        vuint8m1_t a_packed_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)a_scalars, vector_length);
        vuint8m1_t b_packed_u8m1 = __riscv_vle8_v_u8m1((nk_u8_t const *)b_scalars, vector_length);

        vuint8m1_t a_high_u8m1 = __riscv_vsrl_vx_u8m1(a_packed_u8m1, 4, vector_length);
        vuint8m1_t b_high_u8m1 = __riscv_vsrl_vx_u8m1(b_packed_u8m1, 4, vector_length);
        vuint8m1_t a_low_u8m1 = __riscv_vand_vx_u8m1(a_packed_u8m1, 0x0F, vector_length);
        vuint8m1_t b_low_u8m1 = __riscv_vand_vx_u8m1(b_packed_u8m1, 0x0F, vector_length);

        // Widening multiply: u8 ⨯ u8 → u16
        vuint16m2_t ab_high_u16m2 = __riscv_vwmulu_vv_u16m2(a_high_u8m1, b_high_u8m1, vector_length);
        vuint16m2_t ab_low_u16m2 = __riscv_vwmulu_vv_u16m2(a_low_u8m1, b_low_u8m1, vector_length);

        // Per-lane widening accumulate: u32 += u16
        sum_u32m4 = __riscv_vwaddu_wv_u32m4_tu(sum_u32m4, sum_u32m4, ab_high_u16m2, vector_length);
        sum_u32m4 = __riscv_vwaddu_wv_u32m4_tu(sum_u32m4, sum_u32m4, ab_low_u16m2, vector_length);
    }
    // Single horizontal reduction at the end
    vuint32m1_t zero_u32m1 = __riscv_vmv_v_x_u32m1(0, max_vector_length);
    *result = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m4_u32m1(sum_u32m4, zero_u32m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u1_rvv(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t count_bytes = n_bits / NUMKONG_BITS_PER_BYTE;

    vuint32m1_t sum_u32m1 = __riscv_vmv_v_x_u32m1(0, 1);
    nk_size_t const max_vector_length = __riscv_vsetvlmax_e8m4();

    nk_size_t i = 0;
    while (i < count_bytes) {
        // U8 lanes hold 31 strips of popcounts, up to 8 per byte, before they must drain
        vuint8m4_t lanes_u8m4 = __riscv_vmv_v_x_u8m4(0, max_vector_length);
        for (unsigned strip = 0; strip != 31 && i < count_bytes; ++strip) {
            nk_size_t const vector_length = __riscv_vsetvl_e8m4(count_bytes - i);

            // Load and AND to find shared bits (dot product of binary vectors)
            vuint8m4_t a_u8m4 = __riscv_vle8_v_u8m4(a + i, vector_length);
            vuint8m4_t b_u8m4 = __riscv_vle8_v_u8m4(b + i, vector_length);
            vuint8m4_t and_u8m4 = __riscv_vand_vv_u8m4(a_u8m4, b_u8m4, vector_length);

            // Popcount each byte using arithmetic SWAR
            vuint8m4_t popcount_u8m4 = nk_popcount_u8m4_rvv_(and_u8m4, vector_length);

            lanes_u8m4 = __riscv_vadd_vv_u8m4_tu(lanes_u8m4, lanes_u8m4, popcount_u8m4, vector_length);
            i += vector_length;
        }
        vuint16m8_t lanes_u16m8 = __riscv_vwaddu_vx_u16m8(lanes_u8m4, 0, max_vector_length);
        sum_u32m1 = __riscv_vwredsumu_vs_u16m8_u32m1(lanes_u16m8, sum_u32m1, max_vector_length);
    }

    *result = __riscv_vmv_x_s_u32m1_u32(sum_u32m1);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f32c_rvv(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                        nk_f64c_t *results, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const *a_f32 = (nk_f32_t const *)a_pairs;
    nk_f32_t const *b_f32 = (nk_f32_t const *)b_pairs;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m2();
    vfloat64m2_t sum_real_f64m2 = __riscv_vfmv_v_f_f64m2(0.0, max_vector_length);
    vfloat64m2_t sum_imag_f64m2 = __riscv_vfmv_v_f_f64m2(0.0, max_vector_length);
    for (nk_size_t vector_length; count_pairs > 0;
         count_pairs -= vector_length, a_f32 += vector_length * 2, b_f32 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e32m1(count_pairs);
        vfloat32m1_t a_real_f32m1 = __riscv_vlse32_v_f32m1(a_f32, 2 * sizeof(nk_f32_t), vector_length);
        vfloat32m1_t a_imag_f32m1 = __riscv_vlse32_v_f32m1(a_f32 + 1, 2 * sizeof(nk_f32_t), vector_length);
        vfloat32m1_t b_real_f32m1 = __riscv_vlse32_v_f32m1(b_f32, 2 * sizeof(nk_f32_t), vector_length);
        vfloat32m1_t b_imag_f32m1 = __riscv_vlse32_v_f32m1(b_f32 + 1, 2 * sizeof(nk_f32_t), vector_length);
        // real += a_real * b_real - a_imag * b_imag
        sum_real_f64m2 = __riscv_vfwmacc_vv_f64m2_tu(sum_real_f64m2, a_real_f32m1, b_real_f32m1, vector_length);
        sum_real_f64m2 = __riscv_vfwnmsac_vv_f64m2_tu(sum_real_f64m2, a_imag_f32m1, b_imag_f32m1, vector_length);
        // imag += a_real * b_imag + a_imag * b_real
        sum_imag_f64m2 = __riscv_vfwmacc_vv_f64m2_tu(sum_imag_f64m2, a_real_f32m1, b_imag_f32m1, vector_length);
        sum_imag_f64m2 = __riscv_vfwmacc_vv_f64m2_tu(sum_imag_f64m2, a_imag_f32m1, b_real_f32m1, vector_length);
    }
    vfloat64m1_t zero_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    results->real = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredusum_vs_f64m2_f64m1(sum_real_f64m2, zero_f64m1, max_vector_length));
    results->imag = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredusum_vs_f64m2_f64m1(sum_imag_f64m2, zero_f64m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f32c_rvv(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                         nk_f64c_t *results, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t const *a_f32 = (nk_f32_t const *)a_pairs;
    nk_f32_t const *b_f32 = (nk_f32_t const *)b_pairs;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m2();
    vfloat64m2_t sum_real_f64m2 = __riscv_vfmv_v_f_f64m2(0.0, max_vector_length);
    vfloat64m2_t sum_imag_f64m2 = __riscv_vfmv_v_f_f64m2(0.0, max_vector_length);
    for (nk_size_t vector_length; count_pairs > 0;
         count_pairs -= vector_length, a_f32 += vector_length * 2, b_f32 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e32m1(count_pairs);
        vfloat32m1_t a_real_f32m1 = __riscv_vlse32_v_f32m1(a_f32, 2 * sizeof(nk_f32_t), vector_length);
        vfloat32m1_t a_imag_f32m1 = __riscv_vlse32_v_f32m1(a_f32 + 1, 2 * sizeof(nk_f32_t), vector_length);
        vfloat32m1_t b_real_f32m1 = __riscv_vlse32_v_f32m1(b_f32, 2 * sizeof(nk_f32_t), vector_length);
        vfloat32m1_t b_imag_f32m1 = __riscv_vlse32_v_f32m1(b_f32 + 1, 2 * sizeof(nk_f32_t), vector_length);
        // Conjugate dot: real += a_real * b_real + a_imag * b_imag
        sum_real_f64m2 = __riscv_vfwmacc_vv_f64m2_tu(sum_real_f64m2, a_real_f32m1, b_real_f32m1, vector_length);
        sum_real_f64m2 = __riscv_vfwmacc_vv_f64m2_tu(sum_real_f64m2, a_imag_f32m1, b_imag_f32m1, vector_length);
        // Conjugate dot: imag += a_real * b_imag - a_imag * b_real
        sum_imag_f64m2 = __riscv_vfwmacc_vv_f64m2_tu(sum_imag_f64m2, a_real_f32m1, b_imag_f32m1, vector_length);
        sum_imag_f64m2 = __riscv_vfwnmsac_vv_f64m2_tu(sum_imag_f64m2, a_imag_f32m1, b_real_f32m1, vector_length);
    }
    vfloat64m1_t zero_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    results->real = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredusum_vs_f64m2_f64m1(sum_real_f64m2, zero_f64m1, max_vector_length));
    results->imag = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredusum_vs_f64m2_f64m1(sum_imag_f64m2, zero_f64m1, max_vector_length));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64c_rvv(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                        nk_f64c_t *results, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 (Ogita-Rump-Oishi) compensated complex dot product
    nk_f64_t const *a_f64 = (nk_f64_t const *)a_pairs;
    nk_f64_t const *b_f64 = (nk_f64_t const *)b_pairs;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t sum_real_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    vfloat64m1_t comp_real_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    vfloat64m1_t sum_imag_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    vfloat64m1_t comp_imag_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    for (nk_size_t vector_length; count_pairs > 0;
         count_pairs -= vector_length, a_f64 += vector_length * 2, b_f64 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e64m1(count_pairs);
        vfloat64m1_t a_real_f64m1 = __riscv_vlse64_v_f64m1(a_f64, 2 * sizeof(nk_f64_t), vector_length);
        vfloat64m1_t a_imag_f64m1 = __riscv_vlse64_v_f64m1(a_f64 + 1, 2 * sizeof(nk_f64_t), vector_length);
        vfloat64m1_t b_real_f64m1 = __riscv_vlse64_v_f64m1(b_f64, 2 * sizeof(nk_f64_t), vector_length);
        vfloat64m1_t b_imag_f64m1 = __riscv_vlse64_v_f64m1(b_f64 + 1, 2 * sizeof(nk_f64_t), vector_length);
        // TwoProd+TwoSum: sum_real += a_real * b_real
        {
            vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_real_f64m1, b_real_f64m1, vector_length);
            vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_real_f64m1, b_real_f64m1,
                                                                       vector_length);
            vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_real_f64m1, product_f64m1, vector_length);
            vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_real_f64m1,
                                                                       vector_length);
            vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
                __riscv_vfsub_vv_f64m1(sum_real_f64m1,
                                       __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                       vector_length),
                __riscv_vfsub_vv_f64m1(product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
            sum_real_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_real_f64m1, tentative_sum_f64m1, 0, vector_length);
            vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, product_error_f64m1,
                                                                    vector_length);
            comp_real_f64m1 = __riscv_vfadd_vv_f64m1_tu(comp_real_f64m1, comp_real_f64m1, total_error_f64m1,
                                                        vector_length);
        }
        // TwoProd+TwoSum: sum_real -= a_imag * b_imag
        {
            vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_imag_f64m1, b_imag_f64m1, vector_length);
            vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_imag_f64m1, b_imag_f64m1,
                                                                       vector_length);
            vfloat64m1_t neg_product_f64m1 = __riscv_vfneg_v_f64m1(product_f64m1, vector_length);
            vfloat64m1_t neg_product_error_f64m1 = __riscv_vfneg_v_f64m1(product_error_f64m1, vector_length);
            vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_real_f64m1, neg_product_f64m1, vector_length);
            vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_real_f64m1,
                                                                       vector_length);
            vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
                __riscv_vfsub_vv_f64m1(sum_real_f64m1,
                                       __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                       vector_length),
                __riscv_vfsub_vv_f64m1(neg_product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
            sum_real_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_real_f64m1, tentative_sum_f64m1, 0, vector_length);
            vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, neg_product_error_f64m1,
                                                                    vector_length);
            comp_real_f64m1 = __riscv_vfadd_vv_f64m1_tu(comp_real_f64m1, comp_real_f64m1, total_error_f64m1,
                                                        vector_length);
        }
        // TwoProd+TwoSum: sum_imag += a_real * b_imag
        {
            vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_real_f64m1, b_imag_f64m1, vector_length);
            vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_real_f64m1, b_imag_f64m1,
                                                                       vector_length);
            vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_imag_f64m1, product_f64m1, vector_length);
            vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_imag_f64m1,
                                                                       vector_length);
            vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
                __riscv_vfsub_vv_f64m1(sum_imag_f64m1,
                                       __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                       vector_length),
                __riscv_vfsub_vv_f64m1(product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
            sum_imag_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_imag_f64m1, tentative_sum_f64m1, 0, vector_length);
            vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, product_error_f64m1,
                                                                    vector_length);
            comp_imag_f64m1 = __riscv_vfadd_vv_f64m1_tu(comp_imag_f64m1, comp_imag_f64m1, total_error_f64m1,
                                                        vector_length);
        }
        // TwoProd+TwoSum: sum_imag += a_imag * b_real
        {
            vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_imag_f64m1, b_real_f64m1, vector_length);
            vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_imag_f64m1, b_real_f64m1,
                                                                       vector_length);
            vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_imag_f64m1, product_f64m1, vector_length);
            vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_imag_f64m1,
                                                                       vector_length);
            vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
                __riscv_vfsub_vv_f64m1(sum_imag_f64m1,
                                       __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                       vector_length),
                __riscv_vfsub_vv_f64m1(product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
            sum_imag_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_imag_f64m1, tentative_sum_f64m1, 0, vector_length);
            vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, product_error_f64m1,
                                                                    vector_length);
            comp_imag_f64m1 = __riscv_vfadd_vv_f64m1_tu(comp_imag_f64m1, comp_imag_f64m1, total_error_f64m1,
                                                        vector_length);
        }
    }
    results->real = nk_dot_stable_sum_f64m1_rvv_(sum_real_f64m1, comp_real_f64m1);
    results->imag = nk_dot_stable_sum_f64m1_rvv_(sum_imag_f64m1, comp_imag_f64m1);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f64c_rvv(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                         nk_f64c_t *results, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Dot2 (Ogita-Rump-Oishi) compensated conjugate complex dot product
    nk_f64_t const *a_f64 = (nk_f64_t const *)a_pairs;
    nk_f64_t const *b_f64 = (nk_f64_t const *)b_pairs;
    nk_size_t max_vector_length = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t sum_real_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    vfloat64m1_t comp_real_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    vfloat64m1_t sum_imag_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    vfloat64m1_t comp_imag_f64m1 = __riscv_vfmv_v_f_f64m1(0.0, max_vector_length);
    for (nk_size_t vector_length; count_pairs > 0;
         count_pairs -= vector_length, a_f64 += vector_length * 2, b_f64 += vector_length * 2) {
        vector_length = __riscv_vsetvl_e64m1(count_pairs);
        vfloat64m1_t a_real_f64m1 = __riscv_vlse64_v_f64m1(a_f64, 2 * sizeof(nk_f64_t), vector_length);
        vfloat64m1_t a_imag_f64m1 = __riscv_vlse64_v_f64m1(a_f64 + 1, 2 * sizeof(nk_f64_t), vector_length);
        vfloat64m1_t b_real_f64m1 = __riscv_vlse64_v_f64m1(b_f64, 2 * sizeof(nk_f64_t), vector_length);
        vfloat64m1_t b_imag_f64m1 = __riscv_vlse64_v_f64m1(b_f64 + 1, 2 * sizeof(nk_f64_t), vector_length);
        // TwoProd+TwoSum: sum_real += a_real * b_real
        {
            vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_real_f64m1, b_real_f64m1, vector_length);
            vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_real_f64m1, b_real_f64m1,
                                                                       vector_length);
            vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_real_f64m1, product_f64m1, vector_length);
            vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_real_f64m1,
                                                                       vector_length);
            vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
                __riscv_vfsub_vv_f64m1(sum_real_f64m1,
                                       __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                       vector_length),
                __riscv_vfsub_vv_f64m1(product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
            sum_real_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_real_f64m1, tentative_sum_f64m1, 0, vector_length);
            vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, product_error_f64m1,
                                                                    vector_length);
            comp_real_f64m1 = __riscv_vfadd_vv_f64m1_tu(comp_real_f64m1, comp_real_f64m1, total_error_f64m1,
                                                        vector_length);
        }
        // TwoProd+TwoSum: sum_real += a_imag * b_imag (conjugate: + instead of -)
        {
            vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_imag_f64m1, b_imag_f64m1, vector_length);
            vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_imag_f64m1, b_imag_f64m1,
                                                                       vector_length);
            vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_real_f64m1, product_f64m1, vector_length);
            vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_real_f64m1,
                                                                       vector_length);
            vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
                __riscv_vfsub_vv_f64m1(sum_real_f64m1,
                                       __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                       vector_length),
                __riscv_vfsub_vv_f64m1(product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
            sum_real_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_real_f64m1, tentative_sum_f64m1, 0, vector_length);
            vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, product_error_f64m1,
                                                                    vector_length);
            comp_real_f64m1 = __riscv_vfadd_vv_f64m1_tu(comp_real_f64m1, comp_real_f64m1, total_error_f64m1,
                                                        vector_length);
        }
        // TwoProd+TwoSum: sum_imag += a_real * b_imag
        {
            vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_real_f64m1, b_imag_f64m1, vector_length);
            vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_real_f64m1, b_imag_f64m1,
                                                                       vector_length);
            vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_imag_f64m1, product_f64m1, vector_length);
            vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_imag_f64m1,
                                                                       vector_length);
            vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
                __riscv_vfsub_vv_f64m1(sum_imag_f64m1,
                                       __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                       vector_length),
                __riscv_vfsub_vv_f64m1(product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
            sum_imag_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_imag_f64m1, tentative_sum_f64m1, 0, vector_length);
            vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, product_error_f64m1,
                                                                    vector_length);
            comp_imag_f64m1 = __riscv_vfadd_vv_f64m1_tu(comp_imag_f64m1, comp_imag_f64m1, total_error_f64m1,
                                                        vector_length);
        }
        // TwoProd+TwoSum: sum_imag -= a_imag * b_real (conjugate: - instead of +)
        {
            vfloat64m1_t product_f64m1 = __riscv_vfmul_vv_f64m1(a_imag_f64m1, b_real_f64m1, vector_length);
            vfloat64m1_t product_error_f64m1 = __riscv_vfmsac_vv_f64m1(product_f64m1, a_imag_f64m1, b_real_f64m1,
                                                                       vector_length);
            vfloat64m1_t neg_product_f64m1 = __riscv_vfneg_v_f64m1(product_f64m1, vector_length);
            vfloat64m1_t neg_product_error_f64m1 = __riscv_vfneg_v_f64m1(product_error_f64m1, vector_length);
            vfloat64m1_t tentative_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_imag_f64m1, neg_product_f64m1, vector_length);
            vfloat64m1_t virtual_addend_f64m1 = __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, sum_imag_f64m1,
                                                                       vector_length);
            vfloat64m1_t sum_error_f64m1 = __riscv_vfadd_vv_f64m1(
                __riscv_vfsub_vv_f64m1(sum_imag_f64m1,
                                       __riscv_vfsub_vv_f64m1(tentative_sum_f64m1, virtual_addend_f64m1, vector_length),
                                       vector_length),
                __riscv_vfsub_vv_f64m1(neg_product_f64m1, virtual_addend_f64m1, vector_length), vector_length);
            sum_imag_f64m1 = __riscv_vslideup_vx_f64m1_tu(sum_imag_f64m1, tentative_sum_f64m1, 0, vector_length);
            vfloat64m1_t total_error_f64m1 = __riscv_vfadd_vv_f64m1(sum_error_f64m1, neg_product_error_f64m1,
                                                                    vector_length);
            comp_imag_f64m1 = __riscv_vfadd_vv_f64m1_tu(comp_imag_f64m1, comp_imag_f64m1, total_error_f64m1,
                                                        vector_length);
        }
    }
    results->real = nk_dot_stable_sum_f64m1_rvv_(sum_real_f64m1, comp_real_f64m1);
    results->imag = nk_dot_stable_sum_f64m1_rvv_(sum_imag_f64m1, comp_imag_f64m1);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT
#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_nvfp4_rvv(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                         nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_f32_t ab, aa, bb;
    nk_dot_nvfp4_with_norms_rvv_(a, b, n / 16, &ab, &aa, &bb);
    *result = nk_f32_tensor_scaled_serial_(ab, a->tensor_scale, b->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_mxfp4_rvv(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                         nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_f32_t sums[3];
    nk_i32_t exponents[3];
    nk_dot_mxfp4_with_norms_rvv_(a, b, n, sums, exponents);
    *result = nk_f32_times_power_of_two_rvv_(sums[0], exponents[0]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_rvv(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_f32_t sums[3];
    nk_i32_t exponents[3];
    nk_dot_mxfp6e2m3_with_norms_rvv_(a, b, n, sums, exponents);
    *result = nk_f32_times_power_of_two_rvv_(sums[0], exponents[0]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_rvv(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_f32_t sums[3];
    nk_i32_t exponents[3];
    nk_dot_mxfp6e3m2_with_norms_rvv_(a, b, n, sums, exponents);
    *result = nk_f32_times_power_of_two_rvv_(sums[0], exponents[0]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_rvv(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_f32_t sums[3];
    nk_i32_t exponents[3];
    nk_dot_mxfp8e4m3_with_norms_rvv_(a, b, n, sums, exponents);
    *result = nk_f32_times_power_of_two_rvv_(sums[0], exponents[0]);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_rvv(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_f32_t sums[3];
    nk_i32_t exponents[3];
    nk_dot_mxfp8e5m2_with_norms_rvv_(a, b, n, sums, exponents);
    *result = nk_f32_times_power_of_two_rvv_(sums[0], exponents[0]);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_nvfp4_rvv(                //
    nk_nvfp4_cref_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(count, nk_nvfp4_k);
    // One lane per block, its codes and scale read by strided segment and element loads
    static nk_i8_t const lut_data[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vint8m1_t const lut_i8m1 = __riscv_vle8_v_i8m1(lut_data, 16);
    nk_u8_t const *codes = (nk_u8_t const *)data->elements, *scales = (nk_u8_t const *)data->scales;
    nk_size_t const blocks = count / 16, max_vector_length = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t sum_f32m4 = __riscv_vfmv_v_f_f32m4(0, max_vector_length);
    vfloat32m4_t sumsq_f32m4 = __riscv_vfmv_v_f_f32m4(0, max_vector_length);
    for (nk_size_t block_count, block = 0; block < blocks; block += block_count) {
        block_count = __riscv_vsetvl_e8m1(blocks - block);
        vint16m2_t sum_i16m2 = __riscv_vmv_v_x_i16m2(0, block_count), sumsq_i16m2 = sum_i16m2;
        nk_nvfp4_byte_moments_rvv_(__riscv_vlse8_v_u8m1(codes + block * stride, (nk_ssize_t)stride, block_count),
                                   lut_i8m1, &sum_i16m2, &sumsq_i16m2, block_count);
        nk_nvfp4_byte_moments_rvv_(__riscv_vlse8_v_u8m1(codes + block * stride + 1, (nk_ssize_t)stride, block_count),
                                   lut_i8m1, &sum_i16m2, &sumsq_i16m2, block_count);
        nk_nvfp4_byte_moments_rvv_(__riscv_vlse8_v_u8m1(codes + block * stride + 2, (nk_ssize_t)stride, block_count),
                                   lut_i8m1, &sum_i16m2, &sumsq_i16m2, block_count);
        nk_nvfp4_byte_moments_rvv_(__riscv_vlse8_v_u8m1(codes + block * stride + 3, (nk_ssize_t)stride, block_count),
                                   lut_i8m1, &sum_i16m2, &sumsq_i16m2, block_count);
        nk_nvfp4_byte_moments_rvv_(__riscv_vlse8_v_u8m1(codes + block * stride + 4, (nk_ssize_t)stride, block_count),
                                   lut_i8m1, &sum_i16m2, &sumsq_i16m2, block_count);
        nk_nvfp4_byte_moments_rvv_(__riscv_vlse8_v_u8m1(codes + block * stride + 5, (nk_ssize_t)stride, block_count),
                                   lut_i8m1, &sum_i16m2, &sumsq_i16m2, block_count);
        nk_nvfp4_byte_moments_rvv_(__riscv_vlse8_v_u8m1(codes + block * stride + 6, (nk_ssize_t)stride, block_count),
                                   lut_i8m1, &sum_i16m2, &sumsq_i16m2, block_count);
        nk_nvfp4_byte_moments_rvv_(__riscv_vlse8_v_u8m1(codes + block * stride + 7, (nk_ssize_t)stride, block_count),
                                   lut_i8m1, &sum_i16m2, &sumsq_i16m2, block_count);
        vfloat32m4_t const scales_f32m4 = nk_ue4m3m1_to_f32m4_shifted_rvv_(scales + block * (stride / 8), stride / 8,
                                                                           block_count);
        sum_f32m4 = __riscv_vfmacc_vv_f32m4_tu(sum_f32m4, __riscv_vfwcvt_f_x_v_f32m4(sum_i16m2, block_count),
                                               scales_f32m4, block_count);
        sumsq_f32m4 = __riscv_vfmacc_vv_f32m4_tu(sumsq_f32m4, __riscv_vfwcvt_f_x_v_f32m4(sumsq_i16m2, block_count),
                                                 __riscv_vfmul_vv_f32m4(scales_f32m4, scales_f32m4, block_count),
                                                 block_count);
    }
    vfloat32m1_t const zero_f32m1 = __riscv_vfmv_v_f_f32m1(0, 1);
    // Sums: doubled codes give 2 and scales held at 2⁻⁸; squares: 4 and 2⁻¹⁶
    nk_f32_t const sum =
        __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum_f32m4, zero_f32m1, max_vector_length)) * 128.0f;
    nk_f32_t const sumsq = __riscv_vfmv_f_s_f32m1_f32(
                               __riscv_vfredusum_vs_f32m4_f32m1(sumsq_f32m4, zero_f32m1, max_vector_length)) *
                           16384.0f;
    *sum_ptr = nk_f32_tensor_scaled_serial_(sum, data->tensor_scale, NUMKONG_NULL);
    *sumsq_ptr = nk_f32_tensor_scaled_serial_(sumsq, data->tensor_scale, data->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE

#endif // NUMKONG_TARGET_RVV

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
#endif // NUMKONG_DOT_RVV_H
