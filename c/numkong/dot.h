/**
 *  @file c/numkong/dot.h
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief SIMD-accelerated dot products for real and complex numbers.
 *
 *  Signatures are BLAS-minimal by design: each independent dimension appears exactly once, and
 *  no argument repeats a size that another argument carries.
 *
 *  Contains:
 *
 *  - Dot Product for Real and Complex vectors
 *  - Conjugate Dot Product for Complex vectors
 *
 *  For dtypes:
 *
 *  - f64: 64-bit IEEE floating point numbers → 64-bit floats
 *  - f32: 32-bit IEEE floating point numbers → 64-bit floats
 *  - f16: 16-bit IEEE floating point numbers → 32-bit floats
 *  - bf16: 16-bit brain floating point numbers → 32-bit floats
 *  - e4m3: 8-bit e4m3 floating point numbers → 32-bit floats
 *  - e5m2: 8-bit e5m2 floating point numbers → 32-bit floats
 *  - e2m3: 8-bit e2m3 floating point numbers (MX) → 32-bit floats
 *  - e3m2: 8-bit e3m2 floating point numbers (MX) → 32-bit floats
 *  - e2m1: 4-bit e2m1 floating point numbers (packed pairs) → 32-bit floats
 *  - i8: 8-bit signed integers → 32-bit signed integers
 *  - u8: 8-bit unsigned integers → 32-bit unsigned integers
 *  - i4: 4-bit signed integers (packed nibble pairs) → 32-bit signed integers
 *  - u4: 4-bit unsigned integers (packed nibble pairs) → 32-bit unsigned integers
 *  - u1: 1-bit binary (packed octets) → 32-bit unsigned integers
 *  - block-scaled NVFP4, MXFP4, MXFP6 (E2M3, E3M2) and MXFP8 (E4M3, E5M2) → 32-bit floats
 *
 *  Complex dot product variants:
 *
 *  - f64c: 64-bit complex pairs → 64-bit complex
 *  - f32c: 32-bit complex pairs → 64-bit complex
 *  - f16c: 16-bit complex pairs → 32-bit complex
 *  - bf16c: 16-bit brain complex pairs → 32-bit complex
 *
 *  For hardware architectures:
 *
 *  - Arm: NEON, NEON+SDOT, NEON+FHM, NEON+BF16, NEON+FP8, SVE, SVE+SDOT, SVE+F16, SVE+BF16
 *  - x86: Haswell, Skylake, Ice Lake, Genoa, Alder Lake, Sierra Forest, Diamond Rapids
 *  - RISC-V: RVV, RVV+BF16, RVV+HALF, RVV+BB
 *  - WASM: V128, V128Relaxed
 *  - Power: VSX
 *  - LoongArch: LASX
 *
 *  @section dot_numerical_stability Numerical Stability
 *
 *  - f64: Dot2/Ogita-Rump-Oishi style compensated summation across serial and SIMD stateful paths.
 *  - f32: public outputs widen to f64/f64c. Arithmetic widens before the first lossy reduction
 *    step.
 *  - bf16/f16: Promoted to f32 accumulator.
 *  - e5m2/e4m3: Promoted to f32.
 *  - i8: i32 result, exact through a depth of 131,071.
 *  - i4: i32 result, exact for even depths through 33,554,430.
 *  - u8: u32 result, exact through a depth of 66,051.
 *  - u4: u32 result, exact for even depths through 19,088,742.
 *  - u1: Popcount of AND into u32, exact for whole bytes through 4,294,967,288 bits.
 *  - Deeper i8 and u8 sums wrap modulo 2³² on every tier.
 *  - Complex: Components accumulated independently; same guarantees as real counterpart.
 *
 *  @section dot_streaming_api Streaming API
 *
 *  For compile-time dispatch and vector-at-a-time accumulation, we provide streaming helpers that
 *  accept two @c nk_b512_vec_t blocks and update a running sum for non-complex dot products. The
 *  <tt>\<count\></tt> suffix reflects how many scalars of that type fit in a 512-bit block. The helpers
 *  are exposed per scalar type as:
 *
 *  - the state type, named by the scalar type, the count and the ISA suffix, like
 *    @c nk_dot_f32x8_state_loongsonasx_t
 *  - the init, like @c nk_dot_f32x8_init_loongsonasx
 *  - the update, like @c nk_dot_f32x8_update_loongsonasx
 *  - the finalize, like @c nk_dot_f32x8_finalize_loongsonasx
 *
 *  @section dot_x86_instructions Relevant x86 Instructions
 *
 *  Floating-point dot products use FMA, VFMADD231PS/PD, for sum += aᵢ × bᵢ accumulation. Integer i8
 *  dot products use VPMADDUBSW, u8 × i8 → i16, plus VPMADDWD, i16 × 1 → i32, on Haswell, or the
 *  newer VNNI instructions VPDPBUSD/VPDPWSSD on Ice Lake+ for direct u8 × i8 → i32. BF16 dot
 *  products via VDPBF16PS are Genoa-only, accumulating bf16 pairs directly to f32. Genoa shows 40%
 *  faster integer multiply-add than Ice Lake, 3c vs 5c.
 *
 *  @verbatim
 *  Intrinsic             Instruction                  Haswell    Icelake    Genoa
 *  _mm256_fmadd_ps       VFMADD231PS (YMM, YMM, YMM)  5cy @ p01  4cy @ p01  4cy @ p01
 *  _mm256_fmadd_pd       VFMADD231PD (YMM, YMM, YMM)  5cy @ p01  4cy @ p01  4cy @ p01
 *  _mm256_maddubs_epi16  VPMADDUBSW (YMM, YMM, YMM)   5cy @ p0   5cy @ p01  3cy @ p01
 *  _mm256_madd_epi16     VPMADDWD (YMM, YMM, YMM)     5cy @ p0   5cy @ p01  3cy @ p01
 *  _mm256_dpbusd_epi32   VPDPBUSD (YMM, YMM, YMM)     n/a        5cy @ p01  4cy @ p01
 *  _mm512_dpwssd_epi32   VPDPWSSD (ZMM, ZMM, ZMM)     n/a        5cy @ p0   4cy @ p01
 *  _mm512_dpbf16_ps      VDPBF16PS (ZMM, ZMM, ZMM)    n/a        n/a        6cy @ p01
 *  @endverbatim
 *
 *  @section arm_neon_instructions Relevant ARM NEON Instructions
 *
 *  NEON integer dot products use SDOT/UDOT (ARMv8.2 dotprod) for direct i8 × i8 → i32 or u8 × u8 →
 *  u32 accumulation - 4x faster than the multiply-add sequence on older cores. BFDOT (ARMv8.6 bf16)
 *  provides native bf16 dot products on Graviton 3+. Complex dot products use LD2 for deinterleaved
 *  loads of real/imag pairs, though its L01+V throughput can bottleneck on memory-bound workloads.
 *
 *  @verbatim
 *  Intrinsic    Instruction   M1 Firestorm  Graviton 3   Graviton 4
 *  vfmaq_f32    FMLA.S (vec)  4cy @ V0123   4cy @ V0123  4cy @ V0123
 *  vfmaq_f64    FMLA.D (vec)  4cy @ V0123   4cy @ V0123  4cy @ V0123
 *  vdotq_s32    SDOT (vec)    3cy @ V0123   3cy @ V0123  3cy @ V0123
 *  vdotq_u32    UDOT (vec)    3cy @ V0123   3cy @ V0123  3cy @ V0123
 *  vbfdotq_f32  BFDOT (vec)   N/A           4cy @ V0123  5cy @ V0123
 *  vld2q_f32    LD2 (Q-form)  5cy @ L01+V   8cy @ L01+V  8cy @ L01+V
 *  @endverbatim
 *
 *  @section arm_sve_instructions Relevant ARM SVE Instructions
 *
 *  SVE implementations use predicated FMA (svmla_f32_x) with WHILELT for tail masking, avoiding
 *  scalar cleanup loops. FADDV performs horizontal reduction; notably 45% faster on Graviton 4 (6c)
 *  than Graviton 3 (11c). SVE complex dot products use svld2 for structure loads.
 *
 *  @verbatim
 *  Intrinsic      Instruction  Graviton 3    Graviton 4
 *  svmla_f32_x    FMLA (pred)  4cy @ V0123   4cy @ V0123
 *  svmls_f32_x    FMLS (pred)  4cy @ V0123   4cy @ V0123
 *  svwhilelt_b32  WHILELT      3cy @ M0      3cy @ M0
 *  svld2_f32      LD2 (SVE)    8cy @ L01+V   8cy @ L01+V
 *  svaddv_f32     FADDV        11cy @ V0123  6cy @ V0123
 *  @endverbatim
 *
 *  @section complex_instructions Complex Number Optimizations
 *
 *  Standard complex multiplication subtracts for the real part. Instead of subtracting FMA variants
 *  for every element, we accumulate real and imaginary products positively and flip the sign bits
 *  with a single bitwise XOR before the final horizontal reduction. Delaying the sign flip this way
 *  doubles the throughput on older x86 architectures like Haswell by maximizing FMA unit
 *  utilization and shortening execution dependency chains.
 *
 *  @section dot_references References
 *
 *  @see x86 intrinsics: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html
 *  @see Arm intrinsics: https://developer.arm.com/architectures/instruction-sets/intrinsics/
 *
 */
#ifndef NUMKONG_DOT_H
#define NUMKONG_DOT_H

#include "numkong/capabilities.h" // `nk_capability_t`, `nk_status_t`

#if defined(__cplusplus)
extern "C" {
#endif

/**
 *  @brief Dot product computing the sum of elementwise products between two vectors.
 *
 *  @param[in] a The first vector.
 *  @param[in] b The second vector.
 *  @param[in] n Counts dimensions, a multiple of the values per byte.
 *  @param[out] result The output dot product value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @note The output value can be negative.
 *
 *  @note The output value is zero if and only if the two vectors are orthogonal.
 *  @note Defined for floating-point, integer, and binary data types.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_dot_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                        nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                        nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_i4_best(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_u4_best(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Dot product of two binary vectors, the number of bit positions both set.
 *
 *  @param[in] a The first vector.
 *  @param[in] b The second vector.
 *  @param[in] n_bits Counts dimensions in bits, a multiple of the bits per byte.
 *  @param[out] result The output dot product value.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_dot_u1_best(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_e2m1_best(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @copydoc nk_dot_f32_best
 *  @note An NVFP4 row is its E2M1 codes, then its UE4M3 block scales; @p n is a multiple of 16.
 */
NUMKONG_API nk_status_t nk_dot_nvfp4_best(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                          nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @copydoc nk_dot_f32_best
 *  @note An MX row is its element codes, then one UE8M0 scale per 32; @p n is a multiple of 32.
 */
NUMKONG_API nk_status_t nk_dot_mxfp4_best(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                          nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_best(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_best(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_best(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_best(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Complex dot product computing the sum of elementwise products between
 *      two complex vectors.
 *
 *  @param[in] a_pairs The first complex vector.
 *  @param[in] b_pairs The second complex vector.
 *  @param[in] count_pairs The number of complex pairs in the vectors.
 *  @param[out] result The output complex value as {real, imag}.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_dot_f32c_best(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                         nk_f64c_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f64c_best(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                         nk_f64c_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f16c_best(nk_f16c_t const *a_pairs, nk_f16c_t const *b_pairs, nk_size_t count_pairs,
                                         nk_f32c_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_bf16c_best(nk_bf16c_t const *a_pairs, nk_bf16c_t const *b_pairs, nk_size_t count_pairs,
                                          nk_f32c_t *result, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Complex conjugate dot product between two complex vectors.
 *
 *  @param[in] a_pairs The first complex vector.
 *  @param[in] b_pairs The second complex vector.
 *  @param[in] count_pairs The number of complex pairs in the vectors.
 *  @param[out] result The output complex value as {real, imag}.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_vdot_f32c_best(nk_f32c_t const *a_pairs, nk_f32c_t const *b_pairs, nk_size_t count_pairs,
                                          nk_f64c_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f64c_best(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                          nk_f64c_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f16c_best(nk_f16c_t const *a_pairs, nk_f16c_t const *b_pairs, nk_size_t count_pairs,
                                          nk_f32c_t *result, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_bf16c_best(nk_bf16c_t const *a_pairs, nk_bf16c_t const *b_pairs, nk_size_t count_pairs,
                                           nk_f32c_t *result, nk_capability_t capabilities, nk_stream_t stream);

/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_f64c_best */
NUMKONG_API nk_status_t nk_dot_f64c_serial(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_vdot_f64c_best */
NUMKONG_API nk_status_t nk_vdot_f64c_serial(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                            nk_stream_t stream);

/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_serial(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f32c_serial(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f32c_serial(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                            nk_stream_t stream);

/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_serial(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_f16c_best */
NUMKONG_API nk_status_t nk_dot_f16c_serial(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_vdot_f16c_best */
NUMKONG_API nk_status_t nk_vdot_f16c_serial(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                            nk_stream_t stream);

/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_serial(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_bf16c_best */
NUMKONG_API nk_status_t nk_dot_bf16c_serial(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_vdot_bf16c_best */
NUMKONG_API nk_status_t nk_vdot_bf16c_serial(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_serial(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_serial(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_i4_best */
NUMKONG_API nk_status_t nk_dot_i4_serial(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_u4_best */
NUMKONG_API nk_status_t nk_dot_u4_serial(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_u1_best */
NUMKONG_API nk_status_t nk_dot_u1_serial(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                         nk_stream_t stream);

/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_serial(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_serial(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_serial(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e2m1_best */
NUMKONG_API nk_status_t nk_dot_e2m1_serial(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_serial(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_serial(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                            nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp4_serial(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                            nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_serial(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_serial(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_serial(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_serial(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream);

#if NUMKONG_TARGET_NEON
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_neon(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f32c_neon(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f32c_neon(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                          nk_stream_t stream);

/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_neon(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_f64c_best */
NUMKONG_API nk_status_t nk_dot_f64c_neon(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_vdot_f64c_best */
NUMKONG_API nk_status_t nk_vdot_f64c_neon(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                          nk_stream_t stream);

/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_neon(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_stream_t stream);

/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_stream_t stream);

/** @copydoc nk_dot_u1_best */
NUMKONG_API nk_status_t nk_dot_u1_neon(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                       nk_stream_t stream);

/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_stream_t stream);

/** @copydoc nk_dot_f16c_best */
NUMKONG_API nk_status_t nk_dot_f16c_neon(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_vdot_f16c_best */
NUMKONG_API nk_status_t nk_vdot_f16c_neon(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_neon(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                          nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp4_neon(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                          nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_neon(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_neon(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_neon(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_neon(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONFHM
/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_neonfhm(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_neonfhm(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_neonfhm(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_neonfhm(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_neonfhm(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_f16c_best */
NUMKONG_API nk_status_t nk_dot_f16c_neonfhm(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_vdot_f16c_best */
NUMKONG_API nk_status_t nk_vdot_f16c_neonfhm(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                             nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONSDOT
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_neonsdot(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_neonsdot(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_i4_best */
NUMKONG_API nk_status_t nk_dot_i4_neonsdot(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_u4_best */
NUMKONG_API nk_status_t nk_dot_u4_neonsdot(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_neonsdot(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_dot_e2m1_best */
NUMKONG_API nk_status_t nk_dot_e2m1_neonsdot(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_neonsdot(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_neonsdot(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp4_neonsdot(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_neonsdot(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_SVESDOT
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_svesdot(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_svesdot(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                          nk_stream_t stream);
#endif // NUMKONG_TARGET_SVESDOT

#if NUMKONG_TARGET_NEONBFDOT
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_neonbfdot(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_neonbfdot(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_neonbfdot(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_dot_bf16c_best */
NUMKONG_API nk_status_t nk_dot_bf16c_neonbfdot(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_vdot_bf16c_best */
NUMKONG_API nk_status_t nk_vdot_bf16c_neonbfdot(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n,
                                                nk_f32c_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONFP8
/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_neonfp8(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_neonfp8(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_neonfp8(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_neonfp8(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_SVE
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_sve(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                       nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f32c_sve(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f32c_sve(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_sve(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                       nk_stream_t stream);
/** @copydoc nk_dot_f64c_best */
NUMKONG_API nk_status_t nk_dot_f64c_sve(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_vdot_f64c_best */
NUMKONG_API nk_status_t nk_vdot_f64c_sve(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                         nk_stream_t stream);
#endif // NUMKONG_TARGET_SVE

#if NUMKONG_TARGET_SVEHALF
/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_svehalf(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_f16c_best */
NUMKONG_API nk_status_t nk_dot_f16c_svehalf(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_vdot_f16c_best */
NUMKONG_API nk_status_t nk_vdot_f16c_svehalf(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                             nk_stream_t stream);
#endif // NUMKONG_TARGET_SVEHALF

#if NUMKONG_TARGET_SVEBFDOT
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_svebfdot(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
#endif // NUMKONG_TARGET_SVEBFDOT

#if NUMKONG_TARGET_HASWELL
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f32c_haswell(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f32c_haswell(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_dot_f64c_best */
NUMKONG_API nk_status_t nk_dot_f64c_haswell(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_vdot_f64c_best */
NUMKONG_API nk_status_t nk_vdot_f64c_haswell(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_f16c_best */
NUMKONG_API nk_status_t nk_dot_f16c_haswell(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_vdot_f16c_best */
NUMKONG_API nk_status_t nk_vdot_f16c_haswell(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_haswell(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_bf16c_best */
NUMKONG_API nk_status_t nk_dot_bf16c_haswell(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_vdot_bf16c_best */
NUMKONG_API nk_status_t nk_vdot_bf16c_haswell(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                              nk_stream_t stream);

/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_haswell(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e2m1_best */
NUMKONG_API nk_status_t nk_dot_e2m1_haswell(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_haswell(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);

/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_haswell(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_haswell(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_i4_best */
NUMKONG_API nk_status_t nk_dot_i4_haswell(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_u4_best */
NUMKONG_API nk_status_t nk_dot_u4_haswell(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_u1_best */
NUMKONG_API nk_status_t nk_dot_u1_haswell(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_haswell(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp4_haswell(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_haswell(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_haswell(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_haswell(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_haswell(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                 nk_size_t n, nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_f64c_best */
NUMKONG_API nk_status_t nk_dot_f64c_skylake(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_vdot_f64c_best */
NUMKONG_API nk_status_t nk_vdot_f64c_skylake(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f32c_skylake(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f32c_skylake(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_skylake(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_skylake(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);

/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_skylake(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_skylake(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_skylake(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e2m1_best */
NUMKONG_API nk_status_t nk_dot_e2m1_skylake(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_skylake(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);

/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_skylake(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_skylake(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_skylake(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_icelake(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_icelake(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i4_icelake(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u4_icelake(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_icelake(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_icelake(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_u1_best */
NUMKONG_API nk_status_t nk_dot_u1_icelake(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_icelake(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_icelake(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_GENOA
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_genoa(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_bf16c_best */
NUMKONG_API nk_status_t nk_dot_bf16c_genoa(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_vdot_bf16c_best */
NUMKONG_API nk_status_t nk_vdot_bf16c_genoa(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                            nk_stream_t stream);

/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_genoa(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                          nk_stream_t stream);
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_DIAMOND
/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_diamond(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_diamond(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_diamond(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_diamond(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_ALDER
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_alder(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_alder(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_alder(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                          nk_stream_t stream);
/** @copydoc nk_dot_e2m1_best */
NUMKONG_API nk_status_t nk_dot_e2m1_alder(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                          nk_stream_t stream);
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_SIERRA
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_sierra(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_sierra(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_sierra(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e2m1_best */
NUMKONG_API nk_status_t nk_dot_e2m1_sierra(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_sierra(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                            nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_RVV
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                       nk_stream_t stream);
/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                       nk_stream_t stream);
/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                       nk_stream_t stream);
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_rvv(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                      nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_rvv(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                      nk_stream_t stream);
/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_rvv(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_rvv(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_rvv(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_e2m1_best */
NUMKONG_API nk_status_t nk_dot_e2m1_rvv(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_rvv(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_dot_i4_best */
NUMKONG_API nk_status_t nk_dot_i4_rvv(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                      nk_stream_t stream);
/** @copydoc nk_dot_u4_best */
NUMKONG_API nk_status_t nk_dot_u4_rvv(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                      nk_stream_t stream);
/** @copydoc nk_dot_u1_best */
NUMKONG_API nk_status_t nk_dot_u1_rvv(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                      nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f32c_rvv(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f32c_rvv(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_f64c_best */
NUMKONG_API nk_status_t nk_dot_f64c_rvv(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                        nk_stream_t stream);
/** @copydoc nk_vdot_f64c_best */
NUMKONG_API nk_status_t nk_vdot_f64c_rvv(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_rvv(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                         nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp4_rvv(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                         nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_rvv(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_rvv(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_rvv(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_rvv(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                             nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_RVVHALF
/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_rvvhalf(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_rvvhalf(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_rvvhalf(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
#endif // NUMKONG_TARGET_RVVHALF

#if NUMKONG_TARGET_RVVBF16
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_rvvbf16(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e4m3_best */
NUMKONG_API nk_status_t nk_dot_e4m3_rvvbf16(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_e5m2_best */
NUMKONG_API nk_status_t nk_dot_e5m2_rvvbf16(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
#endif // NUMKONG_TARGET_RVVBF16

#if NUMKONG_TARGET_RVVBB
/** @copydoc nk_dot_u1_best */
NUMKONG_API nk_status_t nk_dot_u1_rvvbb(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                        nk_stream_t stream);
#endif // NUMKONG_TARGET_RVVBB

#if NUMKONG_TARGET_V128
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_v128(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_stream_t stream);
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_v128(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                       nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_v128(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                       nk_stream_t stream);
/** @copydoc nk_dot_u1_best */
NUMKONG_API nk_status_t nk_dot_u1_v128(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                       nk_stream_t stream);
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128RELAXED
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_v128relaxed(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_v128relaxed(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_v128relaxed(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_v128relaxed(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_v128relaxed(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_dot_e2m3_best */
NUMKONG_API nk_status_t nk_dot_e2m3_v128relaxed(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_dot_e2m1_best */
NUMKONG_API nk_status_t nk_dot_e2m1_v128relaxed(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_e3m2_best */
NUMKONG_API nk_status_t nk_dot_e3m2_v128relaxed(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_e4m3_v128relaxed(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_e5m2_v128relaxed(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_dot_i4_best */
NUMKONG_API nk_status_t nk_dot_i4_v128relaxed(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_dot_u4_best */
NUMKONG_API nk_status_t nk_dot_u4_v128relaxed(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_dot_f32c_best */
NUMKONG_API nk_status_t nk_dot_f32c_v128relaxed(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_vdot_f32c_best */
NUMKONG_API nk_status_t nk_vdot_f32c_v128relaxed(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_dot_f64c_best */
NUMKONG_API nk_status_t nk_dot_f64c_v128relaxed(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_vdot_f64c_best */
NUMKONG_API nk_status_t nk_vdot_f64c_v128relaxed(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_v128relaxed(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                 nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp4_v128relaxed(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                 nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_v128relaxed(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_v128relaxed(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_v128relaxed(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_v128relaxed(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_powervsx(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_powervsx(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_powervsx(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_powervsx(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_powervsx(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_powervsx(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_u1_best */
NUMKONG_API nk_status_t nk_dot_u1_powervsx(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_dot_nvfp4_best */
NUMKONG_API nk_status_t nk_dot_nvfp4_powervsx(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp4_best */
NUMKONG_API nk_status_t nk_dot_mxfp4_powervsx(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_powervsx(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_powervsx(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_powervsx(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_dot_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_powervsx(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                  nk_size_t n, nk_f32_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_LOONGSONASX
/** @copydoc nk_dot_f32_best */
NUMKONG_API nk_status_t nk_dot_f32_loongsonasx(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_dot_f64_best */
NUMKONG_API nk_status_t nk_dot_f64_loongsonasx(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_dot_f16_best */
NUMKONG_API nk_status_t nk_dot_f16_loongsonasx(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_dot_bf16_best */
NUMKONG_API nk_status_t nk_dot_bf16_loongsonasx(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_dot_i8_best */
NUMKONG_API nk_status_t nk_dot_i8_loongsonasx(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_dot_u8_best */
NUMKONG_API nk_status_t nk_dot_u8_loongsonasx(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                              nk_stream_t stream);
#endif // NUMKONG_TARGET_LOONGSONASX

/** Returns the output dtype for dot products. */
NUMKONG_INLINE nk_dtype_t nk_dot_output_dtype(nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64_k: return nk_f64_k;
    case nk_f32_k: return nk_f64_k;
    case nk_f16_k: return nk_f32_k;
    case nk_bf16_k: return nk_f32_k;
    case nk_e4m3_k: return nk_f32_k;
    case nk_e5m2_k: return nk_f32_k;
    case nk_e2m3_k: return nk_f32_k;
    case nk_e2m1_k: return nk_f32_k;
    case nk_nvfp4_k:
    case nk_mxfp4_k:
    case nk_mxfp6e2m3_k:
    case nk_mxfp6e3m2_k:
    case nk_mxfp8e4m3_k:
    case nk_mxfp8e5m2_k: return nk_f32_k;
    case nk_e3m2_k: return nk_f32_k;
    case nk_f64c_k: return nk_f64c_k;
    case nk_f32c_k: return nk_f64c_k;
    case nk_f16c_k: return nk_f32c_k;
    case nk_bf16c_k: return nk_f32c_k;
    case nk_i8_k: return nk_i32_k;
    case nk_u8_k: return nk_u32_k;
    case nk_i4_k: return nk_i32_k;
    case nk_u4_k: return nk_u32_k;
    case nk_u1_k: return nk_u32_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the error bound of dot products over @p depth values, per @c nk_accumulation_error_bound
 *  of their output: Dot2 sums the products of F64 inputs and rounds once more at the end, while the
 *  rest round each product and sum it plainly. A complex part sums two products per value. */
NUMKONG_INLINE nk_error_bound_t nk_dot_error_bound(nk_dtype_t dtype, nk_size_t depth) {
    nk_f64_t const unit = nk_accumulation_error_bound(nk_dot_output_dtype(dtype));
    nk_f64_t const terms = nk_dtype_family(dtype) == nk_dtype_family_complex_float_k ? 2.0 * depth : depth;
    nk_f64_t const gamma = nk_error_gamma_(terms, unit);
    nk_error_bound_t const compensated = {unit, gamma * gamma, 0}, plain = {0, nk_error_gamma_(terms + 1.0, unit), 0};
    return dtype == nk_f64_k || dtype == nk_f64c_k ? compensated : plain;
}

/**
 *  @brief Finds the dot product kernel of @p kind for @p dtype, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] dtype The input type the kernel reads.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when none of @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k
 *  - @c nk_missing_library_k Header-only.
 */
NUMKONG_API nk_status_t nk_dot_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                           nk_kernel_punned_t *kernel, nk_capability_t *capability);

#if defined(__cplusplus)
} // extern "C"
#endif

#if NUMKONG_HEADER_ONLY
#include "numkong/dot/serial.h"      // `nk_dot_e2m1_serial`
#include "numkong/dot/neon.h"        // `nk_dot_f32_neon`
#include "numkong/dot/neonsdot.h"    // `nk_dot_i8_neonsdot`
#include "numkong/dot/neonfhm.h"     // `nk_dot_f16_neonfhm`
#include "numkong/dot/neonbfdot.h"   // `nk_dot_bf16_neonbfdot`
#include "numkong/dot/neonfp8.h"     // `nk_dot_e4m3_neonfp8`
#include "numkong/dot/sve.h"         // `nk_dot_f32_sve`
#include "numkong/dot/svehalf.h"     // `nk_dot_f16_svehalf`
#include "numkong/dot/svebfdot.h"    // `nk_dot_bf16_svebfdot`
#include "numkong/dot/svesdot.h"     // `nk_dot_i8_svesdot`
#include "numkong/dot/haswell.h"     // `nk_dot_f32_haswell`
#include "numkong/dot/skylake.h"     // `nk_dot_f32_skylake`
#include "numkong/dot/icelake.h"     // `nk_dot_i8_icelake`
#include "numkong/dot/genoa.h"       // `nk_dot_bf16_genoa`
#include "numkong/dot/diamond.h"     // `nk_dot_e4m3_diamond`
#include "numkong/dot/alder.h"       // `nk_dot_i8_alder`
#include "numkong/dot/sierra.h"      // `nk_dot_i8_sierra`
#include "numkong/dot/rvv.h"         // `nk_dot_i8_rvv`
#include "numkong/dot/rvvbb.h"       // `nk_dot_u1_rvvbb`
#include "numkong/dot/rvvhalf.h"     // `nk_dot_f16_rvvhalf`
#include "numkong/dot/rvvbf16.h"     // `nk_dot_bf16_rvvbf16`
#include "numkong/dot/powervsx.h"    // `nk_dot_f32_powervsx`
#include "numkong/dot/v128.h"        // `nk_dot_bf16_v128`
#include "numkong/dot/v128relaxed.h" // `nk_dot_f32_v128relaxed`
#include "numkong/dot/loongsonasx.h" // `nk_dot_f32_loongsonasx`

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_API nk_status_t nk_dot_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_vdot_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                          nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_vdot_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result,
                                          nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_bf16c_best(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                          nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_vdot_bf16c_best(nk_bf16c_t const *a, nk_bf16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_f16c_best(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_vdot_f16c_best(nk_f16c_t const *a, nk_f16c_t const *b, nk_size_t n, nk_f32c_t *result,
                                          nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                        nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                        nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                        nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_e2m1_best(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_nvfp4_best(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                          nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp4_best(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                          nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_best(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_best(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_best(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_best(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                              nk_f32_t *result, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_i4_best(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_u4_best(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_u1_best(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n, nk_u32_t *result,
                                       nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_dot_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                           nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_unused_(kind), nk_unused_(dtype), nk_unused_(capabilities);
    *kernel = NUMKONG_NULL, *capability = 0;
    return nk_missing_library_k;
}

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_HEADER_ONLY

#endif
