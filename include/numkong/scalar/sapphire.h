/**
 *  @file include/numkong/scalar/sapphire.h
 *  @author Ash Vardanian
 *  @date March 1, 2026
 *  @brief SIMD-accelerated scalar math helpers for Sapphire Rapids.
 *
 *  @sa c/numkong/scalar.h
 *
 *  Provides native AVX-512 FP16 scalar ordering via @c VCOMISH.
 */
#ifndef NUMKONG_SCALAR_SAPPHIRE_H
#define NUMKONG_SCALAR_SAPPHIRE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SAPPHIRE_

#include "numkong/types.h" // `nk_f16_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_SAPPHIRE // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512fp16,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512fp16", "f16c", "fma", "bmi", "bmi2")
#endif

NUMKONG_API int nk_f16_order_sapphire(nk_f16_t a, nk_f16_t b) {
    nk_fui16_t a_fui, b_fui;
    a_fui.f = a, b_fui.f = b;
    __m128h a_f16x8 = _mm_castsi128_ph(_mm_cvtsi32_si128(a_fui.u));
    __m128h b_f16x8 = _mm_castsi128_ph(_mm_cvtsi32_si128(b_fui.u));
    return _mm_comigt_sh(a_f16x8, b_f16x8) - _mm_comilt_sh(a_f16x8, b_f16x8);
}
NUMKONG_API nk_f16_t nk_f16_sqrt_sapphire(nk_f16_t x) {
    nk_fui16_t x_fui, out_fui;
    x_fui.f = x;
    __m128h x_f16x8 = _mm_castsi128_ph(_mm_cvtsi32_si128(x_fui.u));
    out_fui.u = (nk_u16_t)_mm_cvtsi128_si32(_mm_castph_si128(_mm_sqrt_sh(x_f16x8, x_f16x8)));
    return out_fui.f;
}
NUMKONG_API nk_f16_t nk_f16_rsqrt_sapphire(nk_f16_t x) {
    nk_fui16_t x_fui, out_fui;
    x_fui.f = x;
    __m128h x_f16x8 = _mm_castsi128_ph(_mm_cvtsi32_si128(x_fui.u));
    out_fui.u = (nk_u16_t)_mm_cvtsi128_si32(_mm_castph_si128(_mm_rsqrt_sh(x_f16x8, x_f16x8)));
    return out_fui.f;
}
NUMKONG_API nk_f16_t nk_f16_fma_sapphire(nk_f16_t a, nk_f16_t b, nk_f16_t c) {
    nk_fui16_t a_fui, b_fui, c_fui, out_fui;
    a_fui.f = a, b_fui.f = b, c_fui.f = c;
    __m128h a_f16x8 = _mm_castsi128_ph(_mm_cvtsi32_si128(a_fui.u));
    __m128h b_f16x8 = _mm_castsi128_ph(_mm_cvtsi32_si128(b_fui.u));
    __m128h c_f16x8 = _mm_castsi128_ph(_mm_cvtsi32_si128(c_fui.u));
    out_fui.u = (nk_u16_t)_mm_cvtsi128_si32(_mm_castph_si128(_mm_fmadd_sh(a_f16x8, b_f16x8, c_f16x8)));
    return out_fui.f;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SAPPHIRE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SAPPHIRE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SCALAR_SAPPHIRE_H
