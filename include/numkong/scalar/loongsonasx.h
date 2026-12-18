/**
 *  @file include/numkong/scalar/loongsonasx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated scalar math helpers for LoongArch LASX.
 *
 *  @sa c/numkong/scalar.h
 *
 *  LASX provides @c xvfrsqrt, a full-precision reciprocal sqrt, and @c xvfsqrt, a full-precision
 *  sqrt, so no Newton-Raphson refinement is needed. Broadcast goes via @c xvreplgr2vr and
 *  extraction via @c xvpickve2gr, with no memory round-trips.
 */
#ifndef NUMKONG_SCALAR_LOONGSONASX_H
#define NUMKONG_SCALAR_LOONGSONASX_H

#if NUMKONG_ARCH_LOONGARCH64_
#if NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_

#include "numkong/types.h" // `nk_f32_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

/** Broadcast f32 scalar into all 4 lanes of a 128-bit register (GCC/Clang portable). */
NUMKONG_INLINE __m128 nk_xvreplgr2vr_s_128_loongsonasx_(float x) {
    nk_fui32_t c;
    c.f = x;
    return (__m128)__lsx_vreplgr2vr_w((int)c.u);
}

/** Broadcast f32 scalar into all 8 lanes of a 256-bit register (GCC/Clang portable). */
NUMKONG_INLINE __m256 nk_xvfreplgr2vr_s_loongsonasx_(float x) {
    nk_fui32_t c;
    c.f = x;
    return (__m256)__lasx_xvreplgr2vr_w((int)c.u);
}

/** Broadcast f64 scalar into all 4 lanes of a 256-bit register (GCC/Clang portable). */
NUMKONG_INLINE __m256d nk_xvfreplgr2vr_d_loongsonasx_(double x) {
    nk_fui64_t c;
    c.f = x;
    return (__m256d)__lasx_xvreplgr2vr_d((long long)c.u);
}

/** Reciprocal square root of @p x in the first lane of a full-precision @c xvfrsqrt.s. */
NUMKONG_INLINE nk_f32_t nk_rsqrt_f32_loongsonasx_(nk_f32_t x) {
    __m256 x_f32x8 = nk_xvfreplgr2vr_s_loongsonasx_(x);
    __m256 result_f32x8 = __lasx_xvfrsqrt_s(x_f32x8);
    nk_fui32_t c;
    c.u = (nk_u32_t)__lasx_xvpickve2gr_w((__m256i)result_f32x8, 0);
    return c.f;
}

/** Square root of @p x in the first lane of @c xvfsqrt.s. */
NUMKONG_INLINE nk_f32_t nk_sqrt_f32_loongsonasx_(nk_f32_t x) {
    __m256 x_f32x8 = nk_xvfreplgr2vr_s_loongsonasx_(x);
    __m256 result_f32x8 = __lasx_xvfsqrt_s(x_f32x8);
    nk_fui32_t c;
    c.u = (nk_u32_t)__lasx_xvpickve2gr_w((__m256i)result_f32x8, 0);
    return c.f;
}

/** Square root of @p x in the first lane of @c xvfsqrt.d. */
NUMKONG_INLINE nk_f64_t nk_sqrt_f64_loongsonasx_(nk_f64_t x) {
    __m256d x_f64x4 = nk_xvfreplgr2vr_d_loongsonasx_(x);
    __m256d result_f64x4 = __lasx_xvfsqrt_d(x_f64x4);
    nk_fui64_t c;
    c.u = (nk_u64_t)__lasx_xvpickve2gr_du((__m256i)result_f64x4, 0);
    return c.f;
}

#if NUMKONG_TARGET_LOONGSONASX
NUMKONG_API nk_f32_t nk_f32_rsqrt_loongsonasx(nk_f32_t x) { return nk_rsqrt_f32_loongsonasx_(x); }

NUMKONG_API nk_f32_t nk_f32_sqrt_loongsonasx(nk_f32_t x) { return x <= 0 ? 0 : nk_sqrt_f32_loongsonasx_(x); }

NUMKONG_API nk_f64_t nk_f64_sqrt_loongsonasx(nk_f64_t x) { return nk_sqrt_f64_loongsonasx_(x); }

NUMKONG_API nk_f64_t nk_f64_rsqrt_loongsonasx(nk_f64_t x) { return 1.0 / nk_sqrt_f64_loongsonasx_(x); }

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
#endif // NUMKONG_SCALAR_LOONGSONASX_H
