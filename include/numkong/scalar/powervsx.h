/**
 *  @file include/numkong/scalar/powervsx.h
 *  @author Ash Vardanian
 *  @date March 24, 2026
 *  @brief SIMD-accelerated scalar math helpers for Power VSX.
 *
 *  @sa c/numkong/scalar.h
 *
 *  @section scalars_powervsx_instructions Key Power VSX Scalar Instructions
 *
 *  @verbatim
 *  Instruction     Description                  Latency
 *  xssqrtsp        Scalar √ (f32)               26cy
 *  xssqrtdp        Scalar √ (f64)               33cy
 *  xsrsqrtesp      Scalar 1/√ estimate (f32)    6cy
 *  xsrsqrtedp      Scalar 1/√ estimate (f64)    6cy
 *  xsmaddadp       Scalar FMA (f64)             5cy
 *  xsmaddasp       Scalar FMA (f32)             5cy
 *  @endverbatim
 */
#ifndef NUMKONG_SCALAR_POWERVSX_H
#define NUMKONG_SCALAR_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/types.h" // `nk_f32_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

NUMKONG_INLINE nk_f32_t nk_sqrt_f32_powervsx_(nk_f32_t x) {
    nk_f32_t result;
    __asm__("xssqrtsp %0, %1" : "=f"(result) : "f"(x));
    return result;
}

NUMKONG_INLINE nk_f64_t nk_sqrt_f64_powervsx_(nk_f64_t x) {
    nk_f64_t result;
    __asm__("xssqrtdp %0, %1" : "=d"(result) : "d"(x));
    return result;
}

/** Reciprocal square root: the hardware estimate refined by two Newton steps. */
NUMKONG_INLINE nk_f32_t nk_rsqrt_f32_powervsx_(nk_f32_t x) {
    nk_fui32_t conv;
    conv.f = x;
    nk_u32_t const result_mask = (nk_u32_t)0 - (conv.u != 0x7F800000u);
    int const subnormal = conv.u - 1 < 0x007FFFFFu;
    x = (x == NUMKONG_F32_INF ? 1.0f : x) * (subnormal ? 0x1p24f : 1.0f);
    // xsrsqrtesp → ~12-bit estimate, then 2 Newton→Raphson iterations → ~24-bit precision
    nk_f32_t r;
    __asm__("xsrsqrtesp %0, %1" : "=f"(r) : "f"(x));
    // Newton→Raphson: r = r * (3 - x * r * r) / 2
    nk_f32_t half_x = x * 0.5f;
    nk_f32_t three_half = 1.5f;
    r = r * (three_half - half_x * r * r);
    r = r * (three_half - half_x * r * r);
    conv.f = subnormal ? 0x1p12f : 1.0f;
    conv.u &= result_mask;
    return r * conv.f;
}

/** Reciprocal square root: the hardware estimate refined by three Newton steps. */
NUMKONG_INLINE nk_f64_t nk_rsqrt_f64_powervsx_(nk_f64_t x) {
    nk_fui64_t conv;
    conv.f = x;
    nk_u64_t const result_mask = (nk_u64_t)0 - (conv.u != 0x7FF0000000000000ULL);
    int const subnormal = conv.u - 1 < 0x000FFFFFFFFFFFFFULL;
    x = (x == NUMKONG_F64_INF ? 1.0 : x) * (subnormal ? 0x1p54 : 1.0);
    // xsrsqrtedp → ~14-bit estimate, then 3 Newton→Raphson iterations → ~48-bit precision
    nk_f64_t r;
    __asm__("xsrsqrtedp %0, %1" : "=d"(r) : "d"(x));
    // Newton→Raphson: r = r * (3 - x * r * r) / 2
    nk_f64_t half_x = x * 0.5;
    nk_f64_t three_half = 1.5;
    r = r * (three_half - half_x * r * r);
    r = r * (three_half - half_x * r * r);
    r = r * (three_half - half_x * r * r);
    conv.f = subnormal ? 0x1p27 : 1.0;
    conv.u &= result_mask;
    return r * conv.f;
}

#if NUMKONG_TARGET_POWERVSX

NUMKONG_API nk_f32_t nk_f32_sqrt_powervsx(nk_f32_t x) { return nk_sqrt_f32_powervsx_(x); }
NUMKONG_API nk_f64_t nk_f64_sqrt_powervsx(nk_f64_t x) { return nk_sqrt_f64_powervsx_(x); }
NUMKONG_API nk_f32_t nk_f32_rsqrt_powervsx(nk_f32_t x) { return nk_rsqrt_f32_powervsx_(x); }
NUMKONG_API nk_f64_t nk_f64_rsqrt_powervsx(nk_f64_t x) { return nk_rsqrt_f64_powervsx_(x); }
NUMKONG_API nk_f32_t nk_f32_fma_powervsx(nk_f32_t a, nk_f32_t b, nk_f32_t c) {
    // xsmaddasp: result = a * b + c (scalar f32 FMA)
    nk_f32_t r = c;
    __asm__("xsmaddasp %0, %1, %2" : "+f"(r) : "f"(a), "f"(b));
    return r;
}
NUMKONG_API nk_f64_t nk_f64_fma_powervsx(nk_f64_t a, nk_f64_t b, nk_f64_t c) {
    // xsmaddadp: result = a * b + c (scalar f64 FMA)
    nk_f64_t r = c;
    __asm__("xsmaddadp %0, %1, %2" : "+d"(r) : "d"(a), "d"(b));
    return r;
}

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
#endif // NUMKONG_SCALAR_POWERVSX_H
