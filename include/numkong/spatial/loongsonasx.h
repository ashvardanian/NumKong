/**
 *  @file include/numkong/spatial/loongsonasx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated spatial similarity measures for LoongArch LASX, 256-bit.
 *
 *  @sa c/numkong/spatial.h
 *
 *  @section spatial_loongsonasx_instructions Key LASX Spatial Instructions
 *
 *  LASX provides 256-bit SIMD operations using __m256i as the universal vector type, and all
 *  intrinsics are prefixed with __lasx_. Float operations reinterpret __m256i as f32x8 or f64x4.
 *  Integer widening multiply-accumulate chains handle i8/u8 distances.
 *
 *  For F32 spatial distances, upcasting to F64 and downcasting back is faster than stable summation
 *  algorithms. For F64 angular we use the Dot2 algorithm, Ogita-Rump-Oishi, 2005, for the
 *  cross-product accumulation, while self-products use simple FMA since all terms are non-negative
 *  and don't suffer from cancellation.
 */
#ifndef NUMKONG_SPATIAL_LOONGSONASX_H
#define NUMKONG_SPATIAL_LOONGSONASX_H

#if NUMKONG_ARCH_LOONGARCH64_
#if NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_

#include "numkong/types.h"              // `nk_u32_t`
#include "numkong/spatial/serial.h"     // `nk_euclidean_recompute_f64_serial_`
#include "numkong/dot/loongsonasx.h"    // `nk_dot_stable_sum_f64x4_loongsonasx_`
#include "numkong/cast/loongsonasx.h"   // `nk_f16x8_to_f32x8_loongsonasx_`
#include "numkong/scalar/loongsonasx.h" // `nk_rsqrt_f32_loongsonasx_`, `nk_sqrt_f64_loongsonasx_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

#pragma region Angular Normalize Helpers

NUMKONG_INLINE nk_f64_t nk_angular_normalize_f64_loongsonasx_(nk_f64_t ab, nk_f64_t a2, nk_f64_t b2) {
    if (a2 == 0 && b2 == 0) return 0;
    else if (ab == 0) return 1;
    nk_f64_t result = 1 - ab / (nk_sqrt_f64_loongsonasx_(a2) * nk_sqrt_f64_loongsonasx_(b2));
    return result < 0 ? 0 : result;
}

NUMKONG_INLINE nk_f32_t nk_angular_normalize_i32_loongsonasx_(nk_i32_t ab, nk_u32_t a2, nk_u32_t b2) {
    if (a2 == 0 && b2 == 0) return 0;
    else if (ab == 0) return 1;
    nk_f32_t result = 1.0f -
                      (nk_f32_t)ab * nk_rsqrt_f32_loongsonasx_((nk_f32_t)a2) * nk_rsqrt_f32_loongsonasx_((nk_f32_t)b2);
    return result < 0 ? 0 : result;
}

#pragma endregion Angular Normalize Helpers

#pragma region Vectorized From Dot Helpers

/** Square root of 4 floats, clamping negatives from rounding to zero and keeping NaN, which
 *  @c __lsx_vfmax_s would replace (LSX 128-bit). */
NUMKONG_INLINE __m128 nk_sqrt_f32x4_loongsonasx_(__m128 x_f32x4) {
    __m128i const negative_i32x4 = __lsx_vfcmp_clt_s(x_f32x4, (__m128)__lsx_vreplgr2vr_w(0));
    return __lsx_vfsqrt_s((__m128)__lsx_vandn_v(negative_i32x4, (__m128i)x_f32x4));
}

/**
 *  @brief Angular from_dot for 4 pairs (LSX 128-bit f32), with the rules of the serial variant.
 *
 *  @verbatim
 *      1 − dot × rsqrt(query_sumsq) × rsqrt(target_sumsq)
 *  @endverbatim
 */
NUMKONG_INLINE void nk_angular_through_f32_from_dot_loongsonasx_(nk_b128_vec_t const *dots_vec, nk_f32_t query_sumsq,
                                                                 nk_b128_vec_t const *target_sumsqs_vec,
                                                                 nk_b128_vec_t *result_vec) {
    __m128 const zero_f32x4 = (__m128)__lsx_vreplgr2vr_w(0), one_f32x4 = nk_xvreplgr2vr_s_128_loongsonasx_(1.0f);
    __m128 const dots_f32x4 = dots_vec->xmm_ps, target_sumsqs_f32x4 = target_sumsqs_vec->xmm_ps;
    __m128 const query_sumsq_f32x4 = nk_xvreplgr2vr_s_128_loongsonasx_(query_sumsq);
    __m128 const rsqrt_f32x4 = __lsx_vfmul_s(__lsx_vfrsqrt_s(query_sumsq_f32x4), __lsx_vfrsqrt_s(target_sumsqs_f32x4));
    __m128 const unclipped_f32x4 = __lsx_vfsub_s(one_f32x4, __lsx_vfmul_s(dots_f32x4, rsqrt_f32x4));
    // Unlike `__lsx_vfmax_s`, the compare keeps NaN
    __m128 const angular_f32x4 = (__m128)__lsx_vandn_v(__lsx_vfcmp_clt_s(unclipped_f32x4, zero_f32x4),
                                                       (__m128i)unclipped_f32x4);
    __m128i const unit_i32x4 = __lsx_vor_v(__lsx_vfcmp_ceq_s(dots_f32x4, zero_f32x4),
                                           __lsx_vor_v(__lsx_vfcmp_ceq_s(query_sumsq_f32x4, zero_f32x4),
                                                       __lsx_vfcmp_ceq_s(target_sumsqs_f32x4, zero_f32x4)));
    __m128i result_i32x4 = __lsx_vbitsel_v((__m128i)angular_f32x4, (__m128i)one_f32x4, unit_i32x4);
    result_i32x4 = __lsx_vandn_v(__lsx_vfcmp_ceq_s(__lsx_vfadd_s(query_sumsq_f32x4, target_sumsqs_f32x4), zero_f32x4),
                                 result_i32x4);
    // A NaN dot outranks the zero-norm cases
    result_i32x4 = __lsx_vbitsel_v(result_i32x4, (__m128i)dots_f32x4, __lsx_vfcmp_cun_s(dots_f32x4, dots_f32x4));
    result_vec->xmm_ps = (__m128)result_i32x4;
}

/**
 *  @brief Euclidean from_dot for 4 pairs (LSX 128-bit f32).
 *
 *  @verbatim
 *      √(query_sumsq + target_sumsq − 2 × dot)
 *  @endverbatim
 */
NUMKONG_INLINE void nk_euclidean_through_f32_from_dot_loongsonasx_(nk_b128_vec_t const *dots_vec, nk_f32_t query_sumsq,
                                                                   nk_b128_vec_t const *target_sumsqs_vec,
                                                                   nk_b128_vec_t *result_vec) {
    __m128 dots_f32x4 = dots_vec->xmm_ps;
    __m128 query_sumsq_f32x4 = nk_xvreplgr2vr_s_128_loongsonasx_(query_sumsq);
    __m128 sum_sq_f32x4 = __lsx_vfadd_s(query_sumsq_f32x4, target_sumsqs_vec->xmm_ps);
    __m128 two_f32x4 = nk_xvreplgr2vr_s_128_loongsonasx_(2.0f);
    // dist_sq = sum_sq − 2 × dots = -(2 × dots − sum_sq)
    __m128 dist_sq_f32x4 = __lsx_vfnmsub_s(two_f32x4, dots_f32x4, sum_sq_f32x4);
    result_vec->xmm_ps = nk_sqrt_f32x4_loongsonasx_(dist_sq_f32x4);
}

/**
 *  @brief Angular from_dot for native f64, over 4 pairs (LASX 256-bit), with the rules of
 *      the serial variant.
 *
 *  @verbatim
 *      1 − dot / (√query_sumsq × √target_sumsq)
 *  @endverbatim
 */
NUMKONG_INLINE void nk_angular_through_f64_from_dot_loongsonasx_(nk_b256_vec_t const *dots_vec, nk_f64_t query_sumsq,
                                                                 nk_b256_vec_t const *target_sumsqs_vec,
                                                                 nk_b256_vec_t *result_vec) {
    __m256d const zero_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0), one_f64x4 = nk_xvfreplgr2vr_d_loongsonasx_(1.0);
    __m256d const dots_f64x4 = dots_vec->ymm_pd, target_sumsqs_f64x4 = target_sumsqs_vec->ymm_pd;
    __m256d const query_sumsq_f64x4 = nk_xvfreplgr2vr_d_loongsonasx_(query_sumsq);
    __m256d const norm_f64x4 = __lasx_xvfmul_d(__lasx_xvfsqrt_d(query_sumsq_f64x4),
                                               __lasx_xvfsqrt_d(target_sumsqs_f64x4));
    __m256d const unclipped_f64x4 = __lasx_xvfsub_d(one_f64x4, __lasx_xvfdiv_d(dots_f64x4, norm_f64x4));
    // Unlike `__lasx_xvfmax_d`, the compare keeps NaN
    __m256d const angular_f64x4 = (__m256d)__lasx_xvandn_v(__lasx_xvfcmp_clt_d(unclipped_f64x4, zero_f64x4),
                                                           (__m256i)unclipped_f64x4);
    __m256i const unit_i64x4 = __lasx_xvor_v(__lasx_xvfcmp_ceq_d(dots_f64x4, zero_f64x4),
                                             __lasx_xvor_v(__lasx_xvfcmp_ceq_d(query_sumsq_f64x4, zero_f64x4),
                                                           __lasx_xvfcmp_ceq_d(target_sumsqs_f64x4, zero_f64x4)));
    __m256i result_i64x4 = __lasx_xvbitsel_v((__m256i)angular_f64x4, (__m256i)one_f64x4, unit_i64x4);
    result_i64x4 = __lasx_xvandn_v(
        __lasx_xvfcmp_ceq_d(__lasx_xvfadd_d(query_sumsq_f64x4, target_sumsqs_f64x4), zero_f64x4), result_i64x4);
    // A NaN dot outranks the zero-norm cases
    result_i64x4 = __lasx_xvbitsel_v(result_i64x4, (__m256i)dots_f64x4, __lasx_xvfcmp_cun_d(dots_f64x4, dots_f64x4));
    result_vec->ymm_pd = (__m256d)result_i64x4;
}

/**
 *  @brief Euclidean from_dot for native f64, over 4 pairs (LASX 256-bit).
 *
 *  @verbatim
 *      √(query_sumsq + target_sumsq − 2 × dot)
 *  @endverbatim
 */
NUMKONG_INLINE void nk_euclidean_through_f64_from_dot_loongsonasx_(nk_b256_vec_t const *dots_vec, nk_f64_t query_sumsq,
                                                                   nk_b256_vec_t const *target_sumsqs_vec,
                                                                   nk_b256_vec_t *result_vec) {
    __m256d dots_f64x4 = dots_vec->ymm_pd;
    __m256d query_sumsq_f64x4 = nk_xvfreplgr2vr_d_loongsonasx_(query_sumsq);
    __m256d sum_sq_f64x4 = __lasx_xvfadd_d(query_sumsq_f64x4, target_sumsqs_vec->ymm_pd);
    __m256d two_f64x4 = nk_xvfreplgr2vr_d_loongsonasx_(2.0);
    // dist_sq = sum_sq − 2 × dots = -(2 × dots − sum_sq)
    __m256d dist_sq_f64x4 = __lasx_xvfnmsub_d(two_f64x4, dots_f64x4, sum_sq_f64x4);
    // Unlike `__lasx_xvfmax_d`, the compare keeps NaN
    __m256i const negative_i64x4 = __lasx_xvfcmp_clt_d(dist_sq_f64x4, (__m256d)__lasx_xvreplgr2vr_d(0));
    result_vec->ymm_pd = __lasx_xvfsqrt_d((__m256d)__lasx_xvandn_v(negative_i64x4, (__m256i)dist_sq_f64x4));
}

/** Rounds 4 exact u64 lanes, given as lanes {0, 2} and {1, 3}, into f32 lanes in order within 2
 *  roundings: each 32-bit word converts once, and the high word joins the low one in one FMA. */
NUMKONG_INLINE __m128 nk_u64x4_to_f32x4_loongsonasx_(__m128i even_u64x2, __m128i odd_u64x2) {
    // Picking the words packs lanes {0, 2} low and {1, 3} high, which the shuffle interleaves
    __m128 const low_f32x4 = __lsx_vffint_s_wu(__lsx_vpickev_w(odd_u64x2, even_u64x2));
    __m128 const high_f32x4 = __lsx_vffint_s_wu(__lsx_vpickod_w(odd_u64x2, even_u64x2));
    __m128 const swapped_f32x4 = __lsx_vfmadd_s(high_f32x4, nk_xvreplgr2vr_s_128_loongsonasx_(4294967296.0f),
                                                low_f32x4);
    return (__m128)__lsx_vshuf4i_w((__m128i)swapped_f32x4, 0b11011000);
}

/** Angular from_dot for 4 i32 dots and u32 norms (LSX 128-bit). @c vmulwev/vmulwod make ab and
 *  d² exact in 64 bits, the gap ab − d² rounds into f32, and FMA keeps the rest in f32. */
NUMKONG_INLINE void nk_angular_through_i32_from_dot_loongsonasx_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                                 nk_b128_vec_t const *target_sumsqs_vec,
                                                                 nk_b128_vec_t *result_vec) {
    __m128i const dots_i32x4 = dots_vec->xmm, targets_u32x4 = target_sumsqs_vec->xmm;
    __m128i const query_u32x4 = __lsx_vreplgr2vr_w((int)query_sumsq);
    __m128 const one_f32x4 = nk_xvreplgr2vr_s_128_loongsonasx_(1.0f);
    __m128i const product_even_u64x2 = __lsx_vmulwev_d_wu(targets_u32x4, query_u32x4);
    __m128i const product_odd_u64x2 = __lsx_vmulwod_d_wu(targets_u32x4, query_u32x4);
    // Cauchy–Schwarz keeps the gap non-negative
    __m128 const gap_f32x4 = nk_u64x4_to_f32x4_loongsonasx_(
        __lsx_vsub_d(product_even_u64x2, __lsx_vmulwev_d_w(dots_i32x4, dots_i32x4)),
        __lsx_vsub_d(product_odd_u64x2, __lsx_vmulwod_d_w(dots_i32x4, dots_i32x4)));
    __m128 const product_f32x4 = nk_u64x4_to_f32x4_loongsonasx_(product_even_u64x2, product_odd_u64x2);
    __m128 const dots_f32x4 = __lsx_vffint_s_w(dots_i32x4);
    __m128 const norm_f32x4 = __lsx_vfsqrt_s(product_f32x4);
    // A positive dot takes (ab − d²) / (ab + d × s), any other 1 + |d| / s
    __m128i const nonpositive_i32x4 = __lsx_vslei_w(dots_i32x4, 0);
    __m128i const numerator_i32x4 = __lsx_vbitsel_v((__m128i)gap_f32x4, __lsx_vbitrevi_w((__m128i)dots_f32x4, 31),
                                                    nonpositive_i32x4);
    __m128i const denominator_i32x4 = __lsx_vbitsel_v((__m128i)__lsx_vfmadd_s(dots_f32x4, norm_f32x4, product_f32x4),
                                                      (__m128i)norm_f32x4, nonpositive_i32x4);
    __m128 const angular_f32x4 = __lsx_vfadd_s(__lsx_vfdiv_s((__m128)numerator_i32x4, (__m128)denominator_i32x4),
                                               (__m128)__lsx_vand_v(nonpositive_i32x4, (__m128i)one_f32x4));
    // A zero norm gives 1, and two zero norms give 0
    __m128i const target_zero_i32x4 = __lsx_vseqi_w(targets_u32x4, 0);
    __m128i const query_zero_i32x4 = __lsx_vseqi_w(query_u32x4, 0);
    __m128i const result_i32x4 = __lsx_vbitsel_v((__m128i)angular_f32x4, (__m128i)one_f32x4,
                                                 __lsx_vor_v(target_zero_i32x4, query_zero_i32x4));
    result_vec->xmm = __lsx_vandn_v(__lsx_vand_v(target_zero_i32x4, query_zero_i32x4), result_i32x4);
}

/** Euclidean from_dot for 4 i32 dots and u32 norms (LSX 128-bit). @c vaddwev/vaddwod make the
 *  34-bit q + t − 2d exact in 64 bits, rounding once in fewer ops than 16-bit halves would. */
NUMKONG_INLINE void nk_euclidean_through_i32_from_dot_loongsonasx_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                                   nk_b128_vec_t const *target_sumsqs_vec,
                                                                   nk_b128_vec_t *result_vec) {
    __m128i const dots_i32x4 = dots_vec->xmm, targets_u32x4 = target_sumsqs_vec->xmm;
    __m128i const query_u32x4 = __lsx_vreplgr2vr_w((int)query_sumsq);
    __m128i const distance_sq_even_i64x2 = __lsx_vsub_d(__lsx_vaddwev_d_wu(targets_u32x4, query_u32x4),
                                                        __lsx_vaddwev_d_w(dots_i32x4, dots_i32x4));
    __m128i const distance_sq_odd_i64x2 = __lsx_vsub_d(__lsx_vaddwod_d_wu(targets_u32x4, query_u32x4),
                                                       __lsx_vaddwod_d_w(dots_i32x4, dots_i32x4));
    // The conversion packs lanes {0, 2} low and {1, 3} high, which the shuffle interleaves
    __m128i const distance_sq_f32x4 = __lsx_vshuf4i_w(
        (__m128i)__lsx_vffint_s_l(distance_sq_odd_i64x2, distance_sq_even_i64x2), 0b11011000);
    result_vec->xmm_ps = __lsx_vfsqrt_s((__m128)distance_sq_f32x4);
}

/** Angular from_dot for 4 u32 dots and norms (LSX 128-bit). @c vmulwev/vmulwod make ab and d²
 *  exact in 64 bits, the gap ab − d² rounds into f32, and FMA keeps the rest in f32. */
NUMKONG_INLINE void nk_angular_through_u32_from_dot_loongsonasx_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                                 nk_b128_vec_t const *target_sumsqs_vec,
                                                                 nk_b128_vec_t *result_vec) {
    __m128i const dots_u32x4 = dots_vec->xmm, targets_u32x4 = target_sumsqs_vec->xmm;
    __m128i const query_u32x4 = __lsx_vreplgr2vr_w((int)query_sumsq);
    __m128i const product_even_u64x2 = __lsx_vmulwev_d_wu(targets_u32x4, query_u32x4);
    __m128i const product_odd_u64x2 = __lsx_vmulwod_d_wu(targets_u32x4, query_u32x4);
    // Cauchy–Schwarz keeps the gap non-negative
    __m128 const gap_f32x4 = nk_u64x4_to_f32x4_loongsonasx_(
        __lsx_vsub_d(product_even_u64x2, __lsx_vmulwev_d_wu(dots_u32x4, dots_u32x4)),
        __lsx_vsub_d(product_odd_u64x2, __lsx_vmulwod_d_wu(dots_u32x4, dots_u32x4)));
    __m128 const product_f32x4 = nk_u64x4_to_f32x4_loongsonasx_(product_even_u64x2, product_odd_u64x2);
    __m128 const norm_f32x4 = __lsx_vfsqrt_s(product_f32x4);
    // (ab − d²) / (ab + d × s) keeps the small angles that 1 − d / s cancels
    __m128 const angular_f32x4 = __lsx_vfdiv_s(
        gap_f32x4, __lsx_vfmadd_s(__lsx_vffint_s_wu(dots_u32x4), norm_f32x4, product_f32x4));
    // A zero norm or a zero dot gives 1, and two zero norms give 0
    __m128i const target_zero_i32x4 = __lsx_vseqi_w(targets_u32x4, 0);
    __m128i const query_zero_i32x4 = __lsx_vseqi_w(query_u32x4, 0);
    __m128i const unit_i32x4 = __lsx_vor_v(__lsx_vseqi_w(dots_u32x4, 0),
                                           __lsx_vor_v(target_zero_i32x4, query_zero_i32x4));
    __m128i const result_i32x4 = __lsx_vbitsel_v((__m128i)angular_f32x4,
                                                 (__m128i)nk_xvreplgr2vr_s_128_loongsonasx_(1.0f), unit_i32x4);
    result_vec->xmm = __lsx_vandn_v(__lsx_vand_v(target_zero_i32x4, query_zero_i32x4), result_i32x4);
}

/** Euclidean from_dot for 4 u32 dots and norms (LSX 128-bit). @c vaddwev/vaddwod make the 33-bit
 *  q + t − 2d exact in 64 bits, rounding once in fewer ops than 16-bit halves would. */
NUMKONG_INLINE void nk_euclidean_through_u32_from_dot_loongsonasx_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                                   nk_b128_vec_t const *target_sumsqs_vec,
                                                                   nk_b128_vec_t *result_vec) {
    __m128i const dots_u32x4 = dots_vec->xmm, targets_u32x4 = target_sumsqs_vec->xmm;
    __m128i const query_u32x4 = __lsx_vreplgr2vr_w((int)query_sumsq);
    __m128i const distance_sq_even_i64x2 = __lsx_vsub_d(__lsx_vaddwev_d_wu(targets_u32x4, query_u32x4),
                                                        __lsx_vaddwev_d_wu(dots_u32x4, dots_u32x4));
    __m128i const distance_sq_odd_i64x2 = __lsx_vsub_d(__lsx_vaddwod_d_wu(targets_u32x4, query_u32x4),
                                                       __lsx_vaddwod_d_wu(dots_u32x4, dots_u32x4));
    // The conversion packs lanes {0, 2} low and {1, 3} high, which the shuffle interleaves
    __m128i const distance_sq_f32x4 = __lsx_vshuf4i_w(
        (__m128i)__lsx_vffint_s_l(distance_sq_odd_i64x2, distance_sq_even_i64x2), 0b11011000);
    result_vec->xmm_ps = __lsx_vfsqrt_s((__m128)distance_sq_f32x4);
}

#pragma endregion Vectorized From Dot Helpers

#pragma region I8 and U8 Integers

NUMKONG_INLINE void nk_squared_distance_i8_loongsonasx_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n,
                                                        nk_u32_t *result) {
    __m256i sum_i32x8 = __lasx_xvreplgr2vr_w(0);
    __m256i a_i8x32, b_i8x32;

nk_sqeuclidean_i8_loongsonasx_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_loongsonasx_(a, &a_vec, n);
        nk_partial_load_b8x32_loongsonasx_(b, &b_vec, n);
        a_i8x32 = a_vec.ymm;
        b_i8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_i8x32 = __lasx_xvld(a, 0);
        b_i8x32 = __lasx_xvld(b, 0);
        a += 32, b += 32, n -= 32;
    }
    __m256i diff_even_i16x16 = __lasx_xvsubwev_h_b(a_i8x32, b_i8x32);
    __m256i diff_odd_i16x16 = __lasx_xvsubwod_h_b(a_i8x32, b_i8x32);
    sum_i32x8 = __lasx_xvmaddwev_w_h(sum_i32x8, diff_even_i16x16, diff_even_i16x16);
    sum_i32x8 = __lasx_xvmaddwod_w_h(sum_i32x8, diff_even_i16x16, diff_even_i16x16);
    sum_i32x8 = __lasx_xvmaddwev_w_h(sum_i32x8, diff_odd_i16x16, diff_odd_i16x16);
    sum_i32x8 = __lasx_xvmaddwod_w_h(sum_i32x8, diff_odd_i16x16, diff_odd_i16x16);

    if (n) goto nk_sqeuclidean_i8_loongsonasx_cycle;

    nk_u32_t sum = (nk_u32_t)nk_reduce_add_i32x8_loongsonasx_(sum_i32x8);
    *result = sum;
}

NUMKONG_INLINE void nk_squared_distance_u8_loongsonasx_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n,
                                                        nk_u32_t *result) {
    __m256i sum_i32x8 = __lasx_xvreplgr2vr_w(0);
    __m256i zeros_i8x32 = __lasx_xvreplgr2vr_b(0);
    __m256i a_u8x32, b_u8x32;

nk_sqeuclidean_u8_loongsonasx_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_loongsonasx_(a, &a_vec, n);
        nk_partial_load_b8x32_loongsonasx_(b, &b_vec, n);
        a_u8x32 = a_vec.ymm;
        b_u8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_u8x32 = __lasx_xvld(a, 0);
        b_u8x32 = __lasx_xvld(b, 0);
        a += 32, b += 32, n -= 32;
    }
    __m256i a_low_u16x16 = __lasx_xvilvl_b(zeros_i8x32, a_u8x32);
    __m256i a_high_u16x16 = __lasx_xvilvh_b(zeros_i8x32, a_u8x32);
    __m256i b_low_u16x16 = __lasx_xvilvl_b(zeros_i8x32, b_u8x32);
    __m256i b_high_u16x16 = __lasx_xvilvh_b(zeros_i8x32, b_u8x32);
    __m256i diff_low_i16x16 = __lasx_xvsub_h(a_low_u16x16, b_low_u16x16);
    __m256i diff_high_i16x16 = __lasx_xvsub_h(a_high_u16x16, b_high_u16x16);
    __m256i sq_ev_low_i32x8 = __lasx_xvmulwev_w_h(diff_low_i16x16, diff_low_i16x16);
    __m256i sq_od_low_i32x8 = __lasx_xvmulwod_w_h(diff_low_i16x16, diff_low_i16x16);
    __m256i sq_ev_high_i32x8 = __lasx_xvmulwev_w_h(diff_high_i16x16, diff_high_i16x16);
    __m256i sq_od_high_i32x8 = __lasx_xvmulwod_w_h(diff_high_i16x16, diff_high_i16x16);
    sum_i32x8 = __lasx_xvadd_w(sum_i32x8, __lasx_xvadd_w(sq_ev_low_i32x8, sq_od_low_i32x8));
    sum_i32x8 = __lasx_xvadd_w(sum_i32x8, __lasx_xvadd_w(sq_ev_high_i32x8, sq_od_high_i32x8));

    if (n) goto nk_sqeuclidean_u8_loongsonasx_cycle;

    nk_u32_t sum = (nk_u32_t)nk_reduce_add_i32x8_loongsonasx_(sum_i32x8);
    *result = sum;
}

#pragma endregion I8 and U8 Integers

#pragma region F32 and F64 Floats

NUMKONG_INLINE void nk_squared_distance_f32_loongsonasx_(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                         nk_f64_t *result) {
    __m256d sum_low_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256d sum_high_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256i a_f32x8, b_f32x8;

nk_sqeuclidean_f32_loongsonasx_cycle:
    if (n < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b32x8_loongsonasx_(a, &a_vec, n);
        nk_partial_load_b32x8_loongsonasx_(b, &b_vec, n);
        a_f32x8 = a_vec.ymm;
        b_f32x8 = b_vec.ymm;
        n = 0;
    }
    else {
        a_f32x8 = __lasx_xvld(a, 0);
        b_f32x8 = __lasx_xvld(b, 0);
        a += 8, b += 8, n -= 8;
    }
    __m256d a_low_f64x4 = __lasx_xvfcvtl_d_s((__m256)a_f32x8);
    __m256d b_low_f64x4 = __lasx_xvfcvtl_d_s((__m256)b_f32x8);
    __m256d a_high_f64x4 = __lasx_xvfcvth_d_s((__m256)a_f32x8);
    __m256d b_high_f64x4 = __lasx_xvfcvth_d_s((__m256)b_f32x8);
    __m256d diff_low_f64x4 = __lasx_xvfsub_d(a_low_f64x4, b_low_f64x4);
    __m256d diff_high_f64x4 = __lasx_xvfsub_d(a_high_f64x4, b_high_f64x4);
    sum_low_f64x4 = __lasx_xvfmadd_d(diff_low_f64x4, diff_low_f64x4, sum_low_f64x4);
    sum_high_f64x4 = __lasx_xvfmadd_d(diff_high_f64x4, diff_high_f64x4, sum_high_f64x4);

    if (n) goto nk_sqeuclidean_f32_loongsonasx_cycle;

    __m256d combined_f64x4 = __lasx_xvfadd_d(sum_low_f64x4, sum_high_f64x4);
    nk_f64_t sum = nk_reduce_add_f64x4_loongsonasx_(combined_f64x4);
    *result = sum;
}

NUMKONG_INLINE void nk_squared_distance_f64_loongsonasx_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                         nk_f64_t *result) {
    __m256d sum_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0), compensation_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256d a_f64x4, b_f64x4;

nk_sqeuclidean_f64_loongsonasx_cycle:
    if (n < 4) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_loongsonasx_(a, &a_vec, n * sizeof(nk_f64_t));
        nk_partial_load_b8x32_loongsonasx_(b, &b_vec, n * sizeof(nk_f64_t));
        a_f64x4 = (__m256d)a_vec.ymm;
        b_f64x4 = (__m256d)b_vec.ymm;
        n = 0;
    }
    else {
        a_f64x4 = (__m256d)__lasx_xvld(a, 0);
        b_f64x4 = (__m256d)__lasx_xvld(b, 0);
        a += 4, b += 4, n -= 4;
    }
    __m256d diff_f64x4 = __lasx_xvfsub_d(a_f64x4, b_f64x4);
    nk_dot2_f64x4_loongsonasx_(&sum_f64x4, &compensation_f64x4, diff_f64x4, diff_f64x4);
    if (n) goto nk_sqeuclidean_f64_loongsonasx_cycle;

    *result = nk_dot_stable_sum_f64x4_loongsonasx_(sum_f64x4, compensation_f64x4);
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

NUMKONG_INLINE nk_f32_t nk_angular_normalize_f32_loongsonasx_(nk_f32_t ab, nk_f32_t a2, nk_f32_t b2) {
    if (a2 == 0.0f && b2 == 0.0f) return 0.0f;
    else if (ab == 0.0f) return 1.0f;
    nk_f32_t result = 1.0f - ab * nk_rsqrt_f32_loongsonasx_(a2) * nk_rsqrt_f32_loongsonasx_(b2);
    return result < 0.0f ? 0.0f : result;
}

/** Horizontal sum of 8 × f32 lanes in a 256-bit LASX register. */
NUMKONG_INLINE nk_f32_t nk_reduce_add_f32x8_loongsonasx_(__m256 sum_f32x8) {
    // Add high 128-bit lane to low 128-bit lane
    __m256 high_f32x4 = (__m256)__lasx_xvpermi_q((__m256i)sum_f32x8, (__m256i)sum_f32x8, 0x11);
    __m256 sum_f32x4 = __lasx_xvfadd_s(sum_f32x8, high_f32x4);
    __m256 swapped_f32x4 = (__m256)__lasx_xvshuf4i_w((__m256i)sum_f32x4, 0b01001110);
    __m256 reduced_f32x4 = __lasx_xvfadd_s(sum_f32x4, swapped_f32x4);
    __m256 swapped_f32x2 = (__m256)__lasx_xvshuf4i_w((__m256i)reduced_f32x4, 0b10110001);
    __m256 reduced_f32x2 = __lasx_xvfadd_s(reduced_f32x4, swapped_f32x2);
    nk_fui32_t c;
    c.u = (nk_u32_t)__lasx_xvpickve2gr_w((__m256i)reduced_f32x2, 0);
    return c.f;
}

NUMKONG_INLINE void nk_squared_distance_bf16_loongsonasx_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                          nk_f32_t *result) {
    __m256 sum_f32x8 = (__m256)__lasx_xvreplgr2vr_w(0);
    __m256i mask_high_u32x8 = __lasx_xvreplgr2vr_w((int)0xFFFF0000);
    __m256i a_bf16x16, b_bf16x16;

nk_sqeuclidean_bf16_loongsonasx_cycle:
    if (n < 16) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b16x16_loongsonasx_(a, &a_vec, n);
        nk_partial_load_b16x16_loongsonasx_(b, &b_vec, n);
        a_bf16x16 = a_vec.ymm;
        b_bf16x16 = b_vec.ymm;
        n = 0;
    }
    else {
        a_bf16x16 = __lasx_xvld(a, 0);
        b_bf16x16 = __lasx_xvld(b, 0);
        a += 16, b += 16, n -= 16;
    }
    __m256 a_even_f32x8 = (__m256)__lasx_xvslli_w(a_bf16x16, 16);
    __m256 b_even_f32x8 = (__m256)__lasx_xvslli_w(b_bf16x16, 16);
    __m256 diff_even_f32x8 = __lasx_xvfsub_s(a_even_f32x8, b_even_f32x8);
    sum_f32x8 = __lasx_xvfmadd_s(diff_even_f32x8, diff_even_f32x8, sum_f32x8);
    __m256 a_odd_f32x8 = (__m256)__lasx_xvand_v(a_bf16x16, mask_high_u32x8);
    __m256 b_odd_f32x8 = (__m256)__lasx_xvand_v(b_bf16x16, mask_high_u32x8);
    __m256 diff_odd_f32x8 = __lasx_xvfsub_s(a_odd_f32x8, b_odd_f32x8);
    sum_f32x8 = __lasx_xvfmadd_s(diff_odd_f32x8, diff_odd_f32x8, sum_f32x8);

    if (n) goto nk_sqeuclidean_bf16_loongsonasx_cycle;

    nk_f32_t sum = nk_reduce_add_f32x8_loongsonasx_(sum_f32x8);
    *result = sum;
}

NUMKONG_INLINE void nk_squared_distance_f16_loongsonasx_(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                         nk_f32_t *result) {
    __m256 sum_f32x8 = (__m256)__lasx_xvreplgr2vr_w(0);
    __m128i a_f16x8, b_f16x8;

nk_sqeuclidean_f16_loongsonasx_cycle:
    if (n < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_loongsonasx_(a, &a_vec, n * sizeof(nk_f16_t));
        nk_partial_load_b8x16_loongsonasx_(b, &b_vec, n * sizeof(nk_f16_t));
        a_f16x8 = a_vec.xmm;
        b_f16x8 = b_vec.xmm;
        n = 0;
    }
    else {
        a_f16x8 = __lsx_vld(a, 0);
        b_f16x8 = __lsx_vld(b, 0);
        a += 8, b += 8, n -= 8;
    }
    __m256 a_f32x8 = (__m256)nk_f16x8_to_f32x8_loongsonasx_(a_f16x8);
    __m256 b_f32x8 = (__m256)nk_f16x8_to_f32x8_loongsonasx_(b_f16x8);
    __m256 diff_f32x8 = __lasx_xvfsub_s(a_f32x8, b_f32x8);
    sum_f32x8 = __lasx_xvfmadd_s(diff_f32x8, diff_f32x8, sum_f32x8);
    if (n) goto nk_sqeuclidean_f16_loongsonasx_cycle;

    *result = nk_reduce_add_f32x8_loongsonasx_(sum_f32x8);
}

#pragma endregion F16 and BF16 Floats

#if NUMKONG_TARGET_LOONGSONASX
#if NUMKONG_FAMILY_SPATIAL

#pragma region I8 and U8 Integers

NUMKONG_API nk_status_t nk_sqeuclidean_i8_loongsonasx(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *result,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_i8_loongsonasx_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_i8_loongsonasx(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq_u32;
    nk_squared_distance_i8_loongsonasx_(a, b, n, &distance_sq_u32);
    nk_f32_t distance_sq = (nk_f32_t)distance_sq_u32;
    *result = distance_sq < 0 ? 0 : nk_sqrt_f32_loongsonasx_(distance_sq);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_i8_loongsonasx(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256i dot_i32x8 = __lasx_xvreplgr2vr_w(0);
    __m256i a_sq_i32x8 = __lasx_xvreplgr2vr_w(0);
    __m256i b_sq_i32x8 = __lasx_xvreplgr2vr_w(0);
    __m256i a_i8x32, b_i8x32;

nk_angular_i8_loongsonasx_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_loongsonasx_(a, &a_vec, n);
        nk_partial_load_b8x32_loongsonasx_(b, &b_vec, n);
        a_i8x32 = a_vec.ymm;
        b_i8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_i8x32 = __lasx_xvld(a, 0);
        b_i8x32 = __lasx_xvld(b, 0);
        a += 32, b += 32, n -= 32;
    }
    // dot(a, b), widened before pairing, as two −128 × −128 products overflow i16
    __m256i ab_even_i16x16 = __lasx_xvmulwev_h_b(a_i8x32, b_i8x32);
    __m256i ab_odd_i16x16 = __lasx_xvmulwod_h_b(a_i8x32, b_i8x32);
    dot_i32x8 = __lasx_xvadd_w(dot_i32x8, __lasx_xvaddwev_w_h(ab_even_i16x16, ab_odd_i16x16));
    dot_i32x8 = __lasx_xvadd_w(dot_i32x8, __lasx_xvaddwod_w_h(ab_even_i16x16, ab_odd_i16x16));
    // Two squares pair to at most 32768, which only fits u16, so the norms widen as unsigned
    __m256i aa_u16x16 = __lasx_xvreplgr2vr_h(0);
    aa_u16x16 = __lasx_xvmaddwev_h_b(aa_u16x16, a_i8x32, a_i8x32);
    aa_u16x16 = __lasx_xvmaddwod_h_b(aa_u16x16, a_i8x32, a_i8x32);
    a_sq_i32x8 = __lasx_xvadd_w(a_sq_i32x8, __lasx_xvhaddw_wu_hu(aa_u16x16, aa_u16x16));
    __m256i bb_u16x16 = __lasx_xvreplgr2vr_h(0);
    bb_u16x16 = __lasx_xvmaddwev_h_b(bb_u16x16, b_i8x32, b_i8x32);
    bb_u16x16 = __lasx_xvmaddwod_h_b(bb_u16x16, b_i8x32, b_i8x32);
    b_sq_i32x8 = __lasx_xvadd_w(b_sq_i32x8, __lasx_xvhaddw_wu_hu(bb_u16x16, bb_u16x16));

    if (n) goto nk_angular_i8_loongsonasx_cycle;

    nk_i32_t dot = nk_reduce_add_i32x8_loongsonasx_(dot_i32x8);
    nk_u32_t a_sq = (nk_u32_t)nk_reduce_add_i32x8_loongsonasx_(a_sq_i32x8);
    nk_u32_t b_sq = (nk_u32_t)nk_reduce_add_i32x8_loongsonasx_(b_sq_i32x8);
    *result = nk_angular_normalize_i32_loongsonasx_(dot, a_sq, b_sq);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_u8_loongsonasx(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_u8_loongsonasx_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_u8_loongsonasx(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq_u32;
    nk_squared_distance_u8_loongsonasx_(a, b, n, &distance_sq_u32);
    nk_f32_t distance_sq = (nk_f32_t)distance_sq_u32;
    *result = distance_sq < 0 ? 0 : nk_sqrt_f32_loongsonasx_(distance_sq);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_u8_loongsonasx(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256i dot_i32x8 = __lasx_xvreplgr2vr_w(0);
    __m256i a_sq_i32x8 = __lasx_xvreplgr2vr_w(0);
    __m256i b_sq_i32x8 = __lasx_xvreplgr2vr_w(0);
    __m256i zeros_i8x32 = __lasx_xvreplgr2vr_b(0);
    __m256i a_u8x32, b_u8x32;

nk_angular_u8_loongsonasx_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_loongsonasx_(a, &a_vec, n);
        nk_partial_load_b8x32_loongsonasx_(b, &b_vec, n);
        a_u8x32 = a_vec.ymm;
        b_u8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_u8x32 = __lasx_xvld(a, 0);
        b_u8x32 = __lasx_xvld(b, 0);
        a += 32, b += 32, n -= 32;
    }
    __m256i a_low_u16x16 = __lasx_xvilvl_b(zeros_i8x32, a_u8x32);
    __m256i a_high_u16x16 = __lasx_xvilvh_b(zeros_i8x32, a_u8x32);
    __m256i b_low_u16x16 = __lasx_xvilvl_b(zeros_i8x32, b_u8x32);
    __m256i b_high_u16x16 = __lasx_xvilvh_b(zeros_i8x32, b_u8x32);
    // dot(a, b)
    __m256i ab_ev_low_i32x8 = __lasx_xvmulwev_w_h(a_low_u16x16, b_low_u16x16);
    __m256i ab_od_low_i32x8 = __lasx_xvmulwod_w_h(a_low_u16x16, b_low_u16x16);
    __m256i ab_ev_high_i32x8 = __lasx_xvmulwev_w_h(a_high_u16x16, b_high_u16x16);
    __m256i ab_od_high_i32x8 = __lasx_xvmulwod_w_h(a_high_u16x16, b_high_u16x16);
    dot_i32x8 = __lasx_xvadd_w(dot_i32x8, __lasx_xvadd_w(ab_ev_low_i32x8, ab_od_low_i32x8));
    dot_i32x8 = __lasx_xvadd_w(dot_i32x8, __lasx_xvadd_w(ab_ev_high_i32x8, ab_od_high_i32x8));
    // norm_sq(a)
    __m256i aa_ev_low_i32x8 = __lasx_xvmulwev_w_h(a_low_u16x16, a_low_u16x16);
    __m256i aa_od_low_i32x8 = __lasx_xvmulwod_w_h(a_low_u16x16, a_low_u16x16);
    __m256i aa_ev_high_i32x8 = __lasx_xvmulwev_w_h(a_high_u16x16, a_high_u16x16);
    __m256i aa_od_high_i32x8 = __lasx_xvmulwod_w_h(a_high_u16x16, a_high_u16x16);
    a_sq_i32x8 = __lasx_xvadd_w(a_sq_i32x8, __lasx_xvadd_w(aa_ev_low_i32x8, aa_od_low_i32x8));
    a_sq_i32x8 = __lasx_xvadd_w(a_sq_i32x8, __lasx_xvadd_w(aa_ev_high_i32x8, aa_od_high_i32x8));
    // norm_sq(b)
    __m256i bb_ev_low_i32x8 = __lasx_xvmulwev_w_h(b_low_u16x16, b_low_u16x16);
    __m256i bb_od_low_i32x8 = __lasx_xvmulwod_w_h(b_low_u16x16, b_low_u16x16);
    __m256i bb_ev_high_i32x8 = __lasx_xvmulwev_w_h(b_high_u16x16, b_high_u16x16);
    __m256i bb_od_high_i32x8 = __lasx_xvmulwod_w_h(b_high_u16x16, b_high_u16x16);
    b_sq_i32x8 = __lasx_xvadd_w(b_sq_i32x8, __lasx_xvadd_w(bb_ev_low_i32x8, bb_od_low_i32x8));
    b_sq_i32x8 = __lasx_xvadd_w(b_sq_i32x8, __lasx_xvadd_w(bb_ev_high_i32x8, bb_od_high_i32x8));

    if (n) goto nk_angular_u8_loongsonasx_cycle;

    nk_i32_t dot = nk_reduce_add_i32x8_loongsonasx_(dot_i32x8);
    nk_u32_t a_sq = (nk_u32_t)nk_reduce_add_i32x8_loongsonasx_(a_sq_i32x8);
    nk_u32_t b_sq = (nk_u32_t)nk_reduce_add_i32x8_loongsonasx_(b_sq_i32x8);
    *result = nk_angular_normalize_i32_loongsonasx_(dot, a_sq, b_sq);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_u1_loongsonasx(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n,
                                                      nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n / NUMKONG_BITS_PER_BYTE;
    __m256i differences_u64x4 = __lasx_xvreplgr2vr_d(0);
    nk_b256_vec_t a_vec, b_vec;

nk_sqeuclidean_u1_loongsonasx_cycle:
    if (n_bytes < 32) {
        nk_partial_load_b8x32_loongsonasx_(a, &a_vec, n_bytes);
        nk_partial_load_b8x32_loongsonasx_(b, &b_vec, n_bytes);
        n_bytes = 0;
    }
    else {
        nk_load_b256_loongsonasx_(a, &a_vec);
        nk_load_b256_loongsonasx_(b, &b_vec);
        a += 32, b += 32, n_bytes -= 32;
    }
    differences_u64x4 = __lasx_xvadd_d(differences_u64x4, __lasx_xvpcnt_d(__lasx_xvxor_v(a_vec.ymm, b_vec.ymm)));
    if (n_bytes) goto nk_sqeuclidean_u1_loongsonasx_cycle;

    nk_b256_vec_t differences_vec;
    differences_vec.ymm = differences_u64x4;
    *result = (nk_u32_t)(differences_vec.u64s[0] + differences_vec.u64s[1] + differences_vec.u64s[2] +
                         differences_vec.u64s[3]);
    return nk_success_k;
}

#pragma endregion I8 and U8 Integers

#pragma region F32 and F64 Floats

NUMKONG_API nk_status_t nk_sqeuclidean_f32_loongsonasx(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f32_loongsonasx_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f32_loongsonasx(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f32_loongsonasx_(a, b, n, result);
    *result = nk_sqrt_f64_loongsonasx_(*result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f32_loongsonasx(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256d dot_low_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256d dot_high_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256d a_sq_low_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256d a_sq_high_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256d b_sq_low_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256d b_sq_high_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0);
    __m256i a_f32x8, b_f32x8;

nk_angular_f32_loongsonasx_cycle:
    if (n < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b32x8_loongsonasx_(a, &a_vec, n);
        nk_partial_load_b32x8_loongsonasx_(b, &b_vec, n);
        a_f32x8 = a_vec.ymm;
        b_f32x8 = b_vec.ymm;
        n = 0;
    }
    else {
        a_f32x8 = __lasx_xvld(a, 0);
        b_f32x8 = __lasx_xvld(b, 0);
        a += 8, b += 8, n -= 8;
    }
    __m256d a_low_f64x4 = __lasx_xvfcvtl_d_s((__m256)a_f32x8);
    __m256d b_low_f64x4 = __lasx_xvfcvtl_d_s((__m256)b_f32x8);
    __m256d a_high_f64x4 = __lasx_xvfcvth_d_s((__m256)a_f32x8);
    __m256d b_high_f64x4 = __lasx_xvfcvth_d_s((__m256)b_f32x8);
    dot_low_f64x4 = __lasx_xvfmadd_d(a_low_f64x4, b_low_f64x4, dot_low_f64x4);
    dot_high_f64x4 = __lasx_xvfmadd_d(a_high_f64x4, b_high_f64x4, dot_high_f64x4);
    a_sq_low_f64x4 = __lasx_xvfmadd_d(a_low_f64x4, a_low_f64x4, a_sq_low_f64x4);
    a_sq_high_f64x4 = __lasx_xvfmadd_d(a_high_f64x4, a_high_f64x4, a_sq_high_f64x4);
    b_sq_low_f64x4 = __lasx_xvfmadd_d(b_low_f64x4, b_low_f64x4, b_sq_low_f64x4);
    b_sq_high_f64x4 = __lasx_xvfmadd_d(b_high_f64x4, b_high_f64x4, b_sq_high_f64x4);

    if (n) goto nk_angular_f32_loongsonasx_cycle;

    nk_f64_t dot = nk_reduce_add_f64x4_loongsonasx_(__lasx_xvfadd_d(dot_low_f64x4, dot_high_f64x4));
    nk_f64_t a_sq = nk_reduce_add_f64x4_loongsonasx_(__lasx_xvfadd_d(a_sq_low_f64x4, a_sq_high_f64x4));
    nk_f64_t b_sq = nk_reduce_add_f64x4_loongsonasx_(__lasx_xvfadd_d(b_sq_low_f64x4, b_sq_high_f64x4));
    *result = nk_angular_normalize_f64_loongsonasx_(dot, a_sq, b_sq);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_f64_loongsonasx(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f64_loongsonasx_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f64_loongsonasx(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t distance_sq;
    nk_squared_distance_f64_loongsonasx_(a, b, n, &distance_sq);
    *result = nk_euclidean_recompute_f64_serial_(a, b, n, nk_sqrt_f64_loongsonasx_(distance_sq));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f64_loongsonasx(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256d dot_sum_f64x4 = (__m256d)__lasx_xvreplgr2vr_d(0), dot_compensation_f64x4 = dot_sum_f64x4;
    __m256d a_norm_sq_f64x4 = dot_sum_f64x4, a_compensation_f64x4 = dot_sum_f64x4;
    __m256d b_norm_sq_f64x4 = dot_sum_f64x4, b_compensation_f64x4 = dot_sum_f64x4;
    __m256d a_f64x4, b_f64x4;

nk_angular_f64_loongsonasx_cycle:
    if (n < 4) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_loongsonasx_(a, &a_vec, n * sizeof(nk_f64_t));
        nk_partial_load_b8x32_loongsonasx_(b, &b_vec, n * sizeof(nk_f64_t));
        a_f64x4 = (__m256d)a_vec.ymm;
        b_f64x4 = (__m256d)b_vec.ymm;
        n = 0;
    }
    else {
        a_f64x4 = (__m256d)__lasx_xvld(a, 0);
        b_f64x4 = (__m256d)__lasx_xvld(b, 0);
        a += 4, b += 4, n -= 4;
    }
    nk_dot2_f64x4_loongsonasx_(&dot_sum_f64x4, &dot_compensation_f64x4, a_f64x4, b_f64x4);
    nk_dot2_f64x4_loongsonasx_(&a_norm_sq_f64x4, &a_compensation_f64x4, a_f64x4, a_f64x4);
    nk_dot2_f64x4_loongsonasx_(&b_norm_sq_f64x4, &b_compensation_f64x4, b_f64x4, b_f64x4);
    if (n) goto nk_angular_f64_loongsonasx_cycle;

    nk_f64_t dot = nk_dot_stable_sum_f64x4_loongsonasx_(dot_sum_f64x4, dot_compensation_f64x4);
    nk_f64_t a_sq = nk_dot_stable_sum_f64x4_loongsonasx_(a_norm_sq_f64x4, a_compensation_f64x4);
    nk_f64_t b_sq = nk_dot_stable_sum_f64x4_loongsonasx_(b_norm_sq_f64x4, b_compensation_f64x4);
    *result = nk_angular_normalize_f64_loongsonasx_(dot, a_sq, b_sq);
    return nk_success_k;
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

NUMKONG_API nk_status_t nk_sqeuclidean_bf16_loongsonasx(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_bf16_loongsonasx_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_bf16_loongsonasx(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t distance_sq;
    nk_squared_distance_bf16_loongsonasx_(a, b, n, &distance_sq);
    *result = nk_euclidean_recompute_bf16_serial_(a, b, n, nk_sqrt_f32_loongsonasx_(distance_sq));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_bf16_loongsonasx(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 dot_f32x8 = (__m256)__lasx_xvreplgr2vr_w(0);
    __m256 a_sq_f32x8 = (__m256)__lasx_xvreplgr2vr_w(0);
    __m256 b_sq_f32x8 = (__m256)__lasx_xvreplgr2vr_w(0);
    __m256i mask_high_u32x8 = __lasx_xvreplgr2vr_w((int)0xFFFF0000);
    nk_bf16_t const *a_row = a, *b_row = b;
    nk_size_t const depth = n;
    __m256i a_bf16x16, b_bf16x16;

nk_angular_bf16_loongsonasx_cycle:
    if (n < 16) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b16x16_loongsonasx_(a, &a_vec, n);
        nk_partial_load_b16x16_loongsonasx_(b, &b_vec, n);
        a_bf16x16 = a_vec.ymm;
        b_bf16x16 = b_vec.ymm;
        n = 0;
    }
    else {
        a_bf16x16 = __lasx_xvld(a, 0);
        b_bf16x16 = __lasx_xvld(b, 0);
        a += 16, b += 16, n -= 16;
    }
    __m256 a_even_f32x8 = (__m256)__lasx_xvslli_w(a_bf16x16, 16);
    __m256 b_even_f32x8 = (__m256)__lasx_xvslli_w(b_bf16x16, 16);
    dot_f32x8 = __lasx_xvfmadd_s(a_even_f32x8, b_even_f32x8, dot_f32x8);
    a_sq_f32x8 = __lasx_xvfmadd_s(a_even_f32x8, a_even_f32x8, a_sq_f32x8);
    b_sq_f32x8 = __lasx_xvfmadd_s(b_even_f32x8, b_even_f32x8, b_sq_f32x8);
    __m256 a_odd_f32x8 = (__m256)__lasx_xvand_v(a_bf16x16, mask_high_u32x8);
    __m256 b_odd_f32x8 = (__m256)__lasx_xvand_v(b_bf16x16, mask_high_u32x8);
    dot_f32x8 = __lasx_xvfmadd_s(a_odd_f32x8, b_odd_f32x8, dot_f32x8);
    a_sq_f32x8 = __lasx_xvfmadd_s(a_odd_f32x8, a_odd_f32x8, a_sq_f32x8);
    b_sq_f32x8 = __lasx_xvfmadd_s(b_odd_f32x8, b_odd_f32x8, b_sq_f32x8);

    if (n) goto nk_angular_bf16_loongsonasx_cycle;

    nk_f32_t dot = nk_reduce_add_f32x8_loongsonasx_(dot_f32x8);
    nk_f32_t a_sq = nk_reduce_add_f32x8_loongsonasx_(a_sq_f32x8);
    nk_f32_t b_sq = nk_reduce_add_f32x8_loongsonasx_(b_sq_f32x8);
    *result = nk_angular_recompute_bf16_serial_(a_row, b_row, depth, a_sq, b_sq,
                                                nk_angular_normalize_f32_loongsonasx_(dot, a_sq, b_sq));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_f16_loongsonasx(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f16_loongsonasx_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f16_loongsonasx(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f16_loongsonasx_(a, b, n, result);
    *result = *result < 0 ? 0 : nk_sqrt_f32_loongsonasx_(*result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f16_loongsonasx(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 dot_f32x8 = (__m256)__lasx_xvreplgr2vr_w(0);
    __m256 a_sq_f32x8 = (__m256)__lasx_xvreplgr2vr_w(0);
    __m256 b_sq_f32x8 = (__m256)__lasx_xvreplgr2vr_w(0);
    __m128i a_f16x8, b_f16x8;

nk_angular_f16_loongsonasx_cycle:
    if (n < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_loongsonasx_(a, &a_vec, n * sizeof(nk_f16_t));
        nk_partial_load_b8x16_loongsonasx_(b, &b_vec, n * sizeof(nk_f16_t));
        a_f16x8 = a_vec.xmm;
        b_f16x8 = b_vec.xmm;
        n = 0;
    }
    else {
        a_f16x8 = __lsx_vld(a, 0);
        b_f16x8 = __lsx_vld(b, 0);
        a += 8, b += 8, n -= 8;
    }
    __m256 a_f32x8 = (__m256)nk_f16x8_to_f32x8_loongsonasx_(a_f16x8);
    __m256 b_f32x8 = (__m256)nk_f16x8_to_f32x8_loongsonasx_(b_f16x8);
    dot_f32x8 = __lasx_xvfmadd_s(a_f32x8, b_f32x8, dot_f32x8);
    a_sq_f32x8 = __lasx_xvfmadd_s(a_f32x8, a_f32x8, a_sq_f32x8);
    b_sq_f32x8 = __lasx_xvfmadd_s(b_f32x8, b_f32x8, b_sq_f32x8);
    if (n) goto nk_angular_f16_loongsonasx_cycle;

    nk_f32_t dot = nk_reduce_add_f32x8_loongsonasx_(dot_f32x8);
    nk_f32_t a_sq = nk_reduce_add_f32x8_loongsonasx_(a_sq_f32x8);
    nk_f32_t b_sq = nk_reduce_add_f32x8_loongsonasx_(b_sq_f32x8);
    *result = nk_angular_normalize_f32_loongsonasx_(dot, a_sq, b_sq);
    return nk_success_k;
}

#pragma endregion F16 and BF16 Floats

#endif // NUMKONG_FAMILY_SPATIAL
#endif // NUMKONG_TARGET_LOONGSONASX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_
#endif // NUMKONG_ARCH_LOONGARCH64_
#endif // NUMKONG_SPATIAL_LOONGSONASX_H
