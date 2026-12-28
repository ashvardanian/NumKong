/**
 *  @file c/numkong/probability.h
 *  @author Ash Vardanian
 *  @date October 20, 2023
 *  @brief SIMD-accelerated similarity measures for probability distributions.
 *
 *  Signatures are BLAS-minimal by design: each independent dimension appears exactly once, and
 *  no argument repeats a size that another argument carries.
 *
 *  Contains following similarity measures:
 *
 *  - Kullback-Leibler Divergence
 *  - Jensen-Shannon Distance
 *
 *  For dtypes:
 *
 *  - 64-bit floating point numbers → 64-bit
 *  - 32-bit floating point numbers → 64-bit
 *  - 16-bit floating point numbers → 32-bit
 *  - 16-bit brain-floating point numbers → 32-bit
 *
 *  Precision policy:
 *
 *  - Every term's ratio and logarithm are computed in the input's own type, which preserves the
 *    fast approximations and SIMD throughput, or in @c f32 for @c f16 and @c bf16 inputs, which
 *    have no logarithm of their own: @c nk_probability_term_dtype.
 *  - The horizontal reduction over the terms runs one tier wider: in @c f32 for @c f16 and @c bf16
 *    inputs, in @c f64 for @c f32 inputs, and in compensated @c f64 for @c f64 inputs.
 *  - Results are exposed in the reduction's type, so public @c f32 results are @c f64.
 *  - Both operands of every ratio are clamped to at least ε, which is
 *    @c NUMKONG_F32_DIVISION_EPSILON or @c NUMKONG_F64_DIVISION_EPSILON, so terms at or above ε
 *    follow the exact formula.
 *
 *  For hardware architectures:
 *
 *  - Arm: NEON
 *  - x86: Haswell, Skylake
 *  - RISC-V: RVV
 *
 *  @section probability_x86_instructions Relevant x86 Instructions
 *
 *  KL/JS divergence requires log2(x) which decomposes into exponent extraction (VGETEXP) plus
 *  mantissa polynomial (using VGETMANT + FMA chain). This approach is faster than scalar log()
 *  calls. Division (for p/q ratio) uses either VDIVPS directly or VRCP14PS with Newton-Raphson
 *  refinement when ~14-bit precision suffices. Genoa's VGETEXP/VGETMANT are 25% faster than Ice.
 *
 *  @verbatim
 *  Intrinsic          Instruction                  Icelake           Genoa
 *  _mm512_getexp_ps   VGETEXPPS (ZMM, ZMM)         4cy @ p0          3cy @ p23
 *  _mm512_getexp_pd   VGETEXPPD (ZMM, ZMM)         4cy @ p0          3cy @ p23
 *  _mm512_getmant_ps  VGETMANTPS (ZMM, ZMM, I8)    4cy @ p0          3cy @ p23
 *  _mm512_getmant_pd  VGETMANTPD (ZMM, ZMM, I8)    4cy @ p0          3cy @ p23
 *  _mm512_rcp14_ps    VRCP14PS (ZMM, ZMM)          7cy @ p0+p0+p05   5cy @ p01
 *  _mm512_div_ps      VDIVPS (ZMM, ZMM, ZMM)       17cy @ p0+p0+p05  11cy @ p01
 *  _mm512_fmadd_ps    VFMADD231PS (ZMM, ZMM, ZMM)  4cy @ p0          4cy @ p01
 *  @endverbatim
 *
 *  @section probability_arm_instructions Relevant ARM NEON/SVE Instructions
 *
 *  ARM lacks direct exponent/mantissa extraction, so log2 uses integer reinterpretation of the
 *  float bits followed by polynomial refinement. FRECPE provides ~8-bit reciprocal approximation
 *  for division, refined with FRECPS Newton-Raphson steps to ~22-bit precision.
 *
 *  @verbatim
 *  Intrinsic    Instruction   M1 Firestorm  Graviton 3   Graviton 4
 *  vfmaq_f32    FMLA.S (vec)  4cy @ V0123   4cy @ V0123  4cy @ V0123
 *  vrecpeq_f32  FRECPE.S      3cy @ V02     3cy @ V02    3cy @ V02
 *  vrecpsq_f32  FRECPS.S      4cy @ V0123   4cy @ V0123  4cy @ V0123
 *  @endverbatim
 *
 *  @section probability_references References
 *
 *  @see x86 intrinsics: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html
 *  @see Arm intrinsics: https://developer.arm.com/architectures/instruction-sets/intrinsics/
 *
 */
#ifndef NUMKONG_PROBABILITY_H
#define NUMKONG_PROBABILITY_H

#include "numkong/capabilities.h" // `nk_capability_t`, `nk_status_t`

#if defined(__cplusplus)
extern "C" {
#endif

/**
 *  @brief Kullback-Leibler divergence between two discrete probability distributions.
 *
 *  @param[in] a The first discrete probability distribution.
 *  @param[in] b The second discrete probability distribution.
 *  @param[in] n The number of elements in the distributions.
 *  @param[out] result The output divergence value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The distributions are assumed to be normalized.
 *
 *  @note The output divergence value is non-negative.
 *  @note The output divergence is zero, within its error bound, for two identical distributions.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_kullbackleibler_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                    nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Kullback-Leibler divergence between two discrete probability distributions.
 *
 *  @param[in] a The first discrete probability distribution.
 *  @param[in] b The second discrete probability distribution.
 *  @param[in] n The number of elements in the distributions.
 *  @param[out] result The output divergence value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The distributions are assumed to be normalized.
 *
 *  @note The output divergence value is non-negative.
 *  @note The output divergence is zero, within its error bound, for two identical distributions.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_kullbackleibler_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_capability_t capabilities,
                                                     nk_stream_t stream);

/**
 *  @brief Kullback-Leibler divergence between two discrete probability distributions.
 *
 *  @param[in] a The first discrete probability distribution.
 *  @param[in] b The second discrete probability distribution.
 *  @param[in] n The number of elements in the distributions.
 *  @param[out] result The output divergence value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The distributions are assumed to be normalized.
 *
 *  @note The output divergence value is non-negative.
 *  @note The output divergence is zero, within its error bound, for two identical distributions.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_kullbackleibler_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Kullback-Leibler divergence between two discrete probability distributions.
 *
 *  @param[in] a The first discrete probability distribution.
 *  @param[in] b The second discrete probability distribution.
 *  @param[in] n The number of elements in the distributions.
 *  @param[out] result The output divergence value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The distributions are assumed to be normalized.
 *
 *  @note The output divergence value is non-negative.
 *  @note The output divergence is zero, within its error bound, for two identical distributions.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_kullbackleibler_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Jensen-Shannon distance between two discrete probability distributions.
 *
 *  @param[in] a The first discrete probability distribution.
 *  @param[in] b The second discrete probability distribution.
 *  @param[in] n The number of elements in the distributions.
 *  @param[out] result The output distance value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The distributions are assumed to be normalized.
 *
 *  @note The output distance value is non-negative.
 *  @note The output distance is zero, within its error bound, for two identical distributions.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_jensenshannon_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Jensen-Shannon distance between two discrete probability distributions.
 *
 *  @param[in] a The first discrete probability distribution.
 *  @param[in] b The second discrete probability distribution.
 *  @param[in] n The number of elements in the distributions.
 *  @param[out] result The output distance value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The distributions are assumed to be normalized.
 *
 *  @note The output distance value is non-negative.
 *  @note The output distance is zero, within its error bound, for two identical distributions.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_jensenshannon_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                   nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Jensen-Shannon distance between two discrete probability distributions.
 *
 *  @param[in] a The first discrete probability distribution.
 *  @param[in] b The second discrete probability distribution.
 *  @param[in] n The number of elements in the distributions.
 *  @param[out] result The output distance value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The distributions are assumed to be normalized.
 *
 *  @note The output distance value is non-negative.
 *  @note The output distance is zero, within its error bound, for two identical distributions.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_jensenshannon_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                  nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Jensen-Shannon distance between two discrete probability distributions.
 *
 *  @param[in] a The first discrete probability distribution.
 *  @param[in] b The second discrete probability distribution.
 *  @param[in] n The number of elements in the distributions.
 *  @param[out] result The output distance value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The distributions are assumed to be normalized.
 *
 *  @note The output distance value is non-negative.
 *  @note The output distance is zero, within its error bound, for two identical distributions.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_jensenshannon_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                  nk_capability_t capabilities, nk_stream_t stream);

/** @copydoc nk_kullbackleibler_f64_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                      nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f64_best */
NUMKONG_API nk_status_t nk_jensenshannon_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f32_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f32_serial(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                      nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f32_best */
NUMKONG_API nk_status_t nk_jensenshannon_f32_serial(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f16_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f16_serial(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f16_best */
NUMKONG_API nk_status_t nk_jensenshannon_f16_serial(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                    nk_stream_t stream);
/** @copydoc nk_kullbackleibler_bf16_best */
NUMKONG_API nk_status_t nk_kullbackleibler_bf16_serial(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_bf16_best */
NUMKONG_API nk_status_t nk_jensenshannon_bf16_serial(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream);

#if NUMKONG_TARGET_NEON
/** @copydoc nk_kullbackleibler_f32_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f32_neon(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_stream_t stream);
/** @copydoc nk_jensenshannon_f32_best */
NUMKONG_API nk_status_t nk_jensenshannon_f32_neon(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f64_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f64_neon(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_stream_t stream);
/** @copydoc nk_jensenshannon_f64_best */
NUMKONG_API nk_status_t nk_jensenshannon_f64_neon(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f16_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                    nk_stream_t stream);
/** @copydoc nk_jensenshannon_f16_best */
NUMKONG_API nk_status_t nk_jensenshannon_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_HASWELL
/** @copydoc nk_kullbackleibler_f32_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f32_best */
NUMKONG_API nk_status_t nk_jensenshannon_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f64_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f64_best */
NUMKONG_API nk_status_t nk_jensenshannon_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f16_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f16_best */
NUMKONG_API nk_status_t nk_jensenshannon_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
/** @copydoc nk_kullbackleibler_f64_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f64_best */
NUMKONG_API nk_status_t nk_jensenshannon_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f32_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f32_best */
NUMKONG_API nk_status_t nk_jensenshannon_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f16_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f16_skylake(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_f16_best */
NUMKONG_API nk_status_t nk_jensenshannon_f16_skylake(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_RVV
/** @copydoc nk_kullbackleibler_f32_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_jensenshannon_f32_best */
NUMKONG_API nk_status_t nk_jensenshannon_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f64_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_jensenshannon_f64_best */
NUMKONG_API nk_status_t nk_jensenshannon_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_kullbackleibler_f16_best */
NUMKONG_API nk_status_t nk_kullbackleibler_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_jensenshannon_f16_best */
NUMKONG_API nk_status_t nk_jensenshannon_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_kullbackleibler_bf16_best */
NUMKONG_API nk_status_t nk_kullbackleibler_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_jensenshannon_bf16_best */
NUMKONG_API nk_status_t nk_jensenshannon_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream);
#endif // NUMKONG_TARGET_RVV

/** Returns the output dtype for probability measures (Kullback-Leibler, Jensen-Shannon). */
NUMKONG_INLINE nk_dtype_t nk_probability_output_dtype(nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64_k: return nk_f64_k;
    case nk_f32_k: return nk_f64_k;
    case nk_f16_k: return nk_f32_k;
    case nk_bf16_k: return nk_f32_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the type the ratio and logarithm of every term are computed in. */
NUMKONG_INLINE nk_dtype_t nk_probability_term_dtype(nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64_k: return nk_f64_k;
    case nk_f32_k: return nk_f32_k;
    case nk_f16_k: return nk_f32_k;
    case nk_bf16_k: return nk_f32_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the error bound of divergences over @p count probabilities: each term rounds up to 4
 *  times in its own type, through the mean, the ratio, its logarithm and the product, while the
 *  Jensen-Shannon distance sums 2 terms per probability in the output type and rounds its root. */
NUMKONG_INLINE nk_error_bound_t nk_probability_error_bound(nk_dtype_t dtype, nk_size_t count) {
    nk_f64_t const term_unit = nk_accumulation_error_bound(nk_probability_term_dtype(dtype));
    nk_f64_t const sum_unit = nk_accumulation_error_bound(nk_probability_output_dtype(dtype));
    nk_error_bound_t const bound = {sum_unit, nk_error_gamma_(4, term_unit) + nk_error_gamma_(2.0 * count, sum_unit),
                                    0};
    return bound;
}

/**
 *  @brief Finds the probability kernel of @p kind for @p dtype, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] dtype The input type the kernel reads.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when no capability in @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k
 *  - @c nk_missing_library_k Header-only.
 */
NUMKONG_API nk_status_t nk_probability_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype,
                                                   nk_capability_t capabilities, nk_kernel_punned_t *kernel,
                                                   nk_capability_t *capability);

#if defined(__cplusplus)
} // extern "C"
#endif

#if NUMKONG_HEADER_ONLY
#include "numkong/probability/serial.h"  // `nk_kullbackleibler_f64_serial`
#include "numkong/probability/neon.h"    // `nk_kullbackleibler_f32_neon`
#include "numkong/probability/haswell.h" // `nk_kullbackleibler_f16_haswell`
#include "numkong/probability/skylake.h" // `nk_kullbackleibler_f32_skylake`
#include "numkong/probability/rvv.h"     // `nk_kullbackleibler_f32_rvv`

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_API nk_status_t nk_kullbackleibler_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_kullbackleibler_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_kullbackleibler_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_capability_t capabilities,
                                                     nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                   nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_kullbackleibler_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_probability_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype,
                                                   nk_capability_t capabilities, nk_kernel_punned_t *kernel,
                                                   nk_capability_t *capability) {
    nk_unused_(kind), nk_unused_(dtype), nk_unused_(capabilities);
    *kernel = (nk_kernel_punned_t)NUMKONG_NULL, *capability = 0;
    return nk_missing_library_k;
}

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_HEADER_ONLY

#endif
